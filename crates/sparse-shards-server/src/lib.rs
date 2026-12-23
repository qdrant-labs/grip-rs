//! A server for a packed shard index that lives on object storage.
//!
//! Startup: the header file is read from the object store once, saved in the cache folder and
//! kept in memory for good. Queries: the summaries in the header rank the shards, the blocks
//! of the best shards are read from the object store (or from a local disk cache with a size
//! limit and the LRU rule), and the documents of those shards are scored exactly.

pub mod cache;
pub mod engine;
pub mod fetch;
pub mod http;
pub mod store;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use object_store::{ObjectStore, path::Path};
use sparse_shards::format::{HEADERS_FILE, Header, SHARDS_FILE};

use cache::BlockCache;
use engine::{Engine, Selection};
use fetch::{Fetcher, FetcherConfig};

pub struct ServerConfig {
    /// Folder for the saved header file and the shard cache file.
    pub cache_dir: PathBuf,
    /// Size of the shard cache on disk. The header file is not counted.
    pub max_shards_mb: u64,
    pub max_in_flight: usize,
    pub max_blocks_per_request: usize,
    /// Wait before every read, in milliseconds (0 for none). For a local folder that stands in
    /// for object storage.
    pub simulate_latency_ms: u64,
    pub default_selection: Selection,
}

/// Reads the header, prepares the cache and returns a ready engine.
pub async fn start(store: Arc<dyn ObjectStore>, cfg: &ServerConfig) -> Result<Arc<Engine>, String> {
    std::fs::create_dir_all(&cfg.cache_dir)
        .map_err(|e| format!("cannot create {}: {e}", cfg.cache_dir.display()))?;

    let t = Instant::now();
    let header_bytes = store
        .get(&Path::from(HEADERS_FILE))
        .await
        .map_err(|e| format!("cannot read {HEADERS_FILE}: {e}"))?
        .bytes()
        .await
        .map_err(|e| format!("cannot read {HEADERS_FILE}: {e}"))?;
    // The header stays on local disk for as long as the server runs. It is not in the LRU cache.
    let saved = cfg.cache_dir.join(HEADERS_FILE);
    let tmp = cfg.cache_dir.join(format!("{HEADERS_FILE}.tmp"));
    std::fs::write(&tmp, &header_bytes)
        .and_then(|_| std::fs::rename(&tmp, &saved))
        .map_err(|e| format!("cannot save the header in {}: {e}", saved.display()))?;
    let header = Header::decode(&header_bytes)?;
    log::info!(
        "header: {} bytes, {} shards, {} documents, read and decoded in {:.1?}",
        header_bytes.len(),
        header.n_shards(),
        header.n_docs,
        t.elapsed()
    );

    let shard_path = Path::from(SHARDS_FILE);
    let meta = store
        .head(&shard_path)
        .await
        .map_err(|e| format!("cannot find {SHARDS_FILE}: {e}"))?;
    if meta.size as u64 != header.shard_file_size {
        return Err(format!(
            "{SHARDS_FILE} has {} bytes but the header says {}: the two files do not belong together",
            meta.size, header.shard_file_size
        ));
    }

    let cache = Arc::new(
        BlockCache::create(
            &cfg.cache_dir.join("shards.cache"),
            cfg.max_shards_mb * 1024 * 1024,
            header.block_size as usize,
        )
        .map_err(|e| format!("cannot create the shard cache: {e}"))?,
    );
    let fetcher = Fetcher::new(
        store,
        shard_path,
        cache,
        FetcherConfig {
            block_size: header.block_size as usize,
            file_size: header.shard_file_size,
            max_in_flight: cfg.max_in_flight,
            max_blocks_per_request: cfg.max_blocks_per_request,
            simulate_latency_ms: cfg.simulate_latency_ms,
        },
    );
    let t = Instant::now();
    let engine = Engine::new(header, fetcher, cfg.default_selection);
    log::info!("summary index built in {:.1?}", t.elapsed());
    Ok(Arc::new(engine))
}

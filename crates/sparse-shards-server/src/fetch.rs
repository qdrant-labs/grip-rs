//! Gets blocks of the shard file: from the disk cache when possible, otherwise from object
//! storage.
//!
//! Misses are handled like the backend we model:
//! - Blocks are read in ranges. Blocks that sit next to each other in the file go in one request,
//!   up to `max_blocks_per_request` blocks. Requests go out in increasing file order.
//! - At most `max_in_flight` requests run at once, over all queries. The rest wait.
//! - If another query already fetches a block, we wait for that fetch and send no request
//!   (piggybacking).

use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use futures::stream::{FuturesUnordered, StreamExt};
use object_store::{ObjectStore, path::Path};
use tokio::sync::{Semaphore, watch};

use crate::cache::BlockCache;

type Shared = Option<Result<Bytes, String>>;

#[derive(Debug, Clone, Copy)]
pub struct FetcherConfig {
    pub block_size: usize,
    pub file_size: u64,
    pub max_in_flight: usize,
    pub max_blocks_per_request: usize,
    /// Wait before every read, in milliseconds. Models the latency of object storage when the
    /// source is a local folder. 0 adds nothing.
    pub simulate_latency_ms: u64,
}

/// What one call to `get_blocks` did.
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct FetchReport {
    pub blocks_needed: usize,
    pub blocks_from_cache: usize,
    /// Blocks that another query was already fetching.
    pub blocks_piggybacked: usize,
    pub blocks_fetched: usize,
    pub requests: usize,
    pub bytes_fetched: u64,
    /// `ceil(requests / max_in_flight)`: how many rounds of parallel reads the requests need.
    pub waves: usize,
}

#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct FetchTotals {
    pub requests: u64,
    pub bytes_fetched: u64,
    pub blocks_fetched: u64,
    pub blocks_piggybacked: u64,
}

pub struct Fetcher {
    store: Arc<dyn ObjectStore>,
    path: Path,
    cache: Arc<BlockCache>,
    cfg: FetcherConfig,
    permits: Semaphore,
    inflight: Mutex<HashMap<u64, watch::Receiver<Shared>>>,
    requests: AtomicU64,
    bytes: AtomicU64,
    blocks: AtomicU64,
    piggybacked: AtomicU64,
}

/// Removes our blocks from the in-flight table when the fetch ends, whatever the way it ends.
struct InflightGuard {
    fetcher: Arc<Fetcher>,
    blocks: Vec<u64>,
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        let mut m = self.fetcher.inflight.lock().unwrap();
        for b in &self.blocks {
            m.remove(b);
        }
    }
}

impl Fetcher {
    pub fn new(
        store: Arc<dyn ObjectStore>,
        path: Path,
        cache: Arc<BlockCache>,
        cfg: FetcherConfig,
    ) -> Arc<Self> {
        Arc::new(Self {
            store,
            path,
            cache,
            permits: Semaphore::new(cfg.max_in_flight),
            cfg,
            inflight: Mutex::new(HashMap::new()),
            requests: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            blocks: AtomicU64::new(0),
            piggybacked: AtomicU64::new(0),
        })
    }

    pub fn cache_stats(&self) -> crate::cache::CacheStats {
        self.cache.stats()
    }

    pub fn totals(&self) -> FetchTotals {
        FetchTotals {
            requests: self.requests.load(Ordering::Relaxed),
            bytes_fetched: self.bytes.load(Ordering::Relaxed),
            blocks_fetched: self.blocks.load(Ordering::Relaxed),
            blocks_piggybacked: self.piggybacked.load(Ordering::Relaxed),
        }
    }

    /// Returns the bytes of every block in `needed`. `needed` must hold no duplicates.
    pub async fn get_blocks(
        self: &Arc<Self>,
        needed: Vec<u64>,
    ) -> Result<(HashMap<u64, Bytes>, FetchReport), String> {
        let mut report = FetchReport {
            blocks_needed: needed.len(),
            ..Default::default()
        };

        let cache = self.cache.clone();
        let (hits, missing) = tokio::task::spawn_blocking(move || cache.get_many(&needed))
            .await
            .map_err(|e| format!("cache read task failed: {e}"))?
            .map_err(|e| format!("cannot read the cache file: {e}"))?;
        report.blocks_from_cache = hits.len();
        let mut out: HashMap<u64, Bytes> = hits.into_iter().collect();
        if missing.is_empty() {
            return Ok((out, report));
        }

        // Claim the blocks nobody fetches yet. Wait for the others.
        let mut owned: Vec<(u64, watch::Sender<Shared>)> = Vec::new();
        let mut waiting: Vec<(u64, watch::Receiver<Shared>)> = Vec::new();
        {
            let mut m = self.inflight.lock().unwrap();
            for b in missing {
                if let Some(rx) = m.get(&b) {
                    waiting.push((b, rx.clone()));
                } else {
                    let (tx, rx) = watch::channel(None);
                    m.insert(b, rx);
                    owned.push((b, tx));
                }
            }
        }
        report.blocks_piggybacked = waiting.len();
        self.piggybacked
            .fetch_add(waiting.len() as u64, Ordering::Relaxed);

        // The fetch runs in its own task, so it finishes (and tells the waiters) even if this
        // query is dropped, for example because the client went away.
        let handle = if owned.is_empty() {
            None
        } else {
            let me = self.clone();
            Some(tokio::spawn(async move { me.fetch_owned(owned).await }))
        };

        for (b, mut rx) in waiting {
            let value = rx
                .wait_for(|v| v.is_some())
                .await
                .map_err(|_| "the fetch of a shared block was cancelled".to_string())?
                .clone()
                .expect("wait_for returned a value");
            out.insert(b, value?);
        }
        if let Some(h) = handle {
            let (blocks, requests, bytes) =
                h.await.map_err(|e| format!("fetch task failed: {e}"))??;
            report.blocks_fetched = blocks.len();
            report.requests = requests;
            report.bytes_fetched = bytes;
            out.extend(blocks);
        }
        report.waves = report.requests.div_ceil(self.cfg.max_in_flight);
        Ok((out, report))
    }

    async fn fetch_owned(
        self: Arc<Self>,
        mut owned: Vec<(u64, watch::Sender<Shared>)>,
    ) -> Result<(Vec<(u64, Bytes)>, usize, u64), String> {
        owned.sort_by_key(|(b, _)| *b);
        let _guard = InflightGuard {
            fetcher: self.clone(),
            blocks: owned.iter().map(|(b, _)| *b).collect(),
        };
        let runs = split_runs(
            &owned.iter().map(|(b, _)| *b).collect::<Vec<u64>>(),
            self.cfg.max_blocks_per_request,
        );
        let senders: HashMap<u64, watch::Sender<Shared>> = owned.into_iter().collect();

        // The semaphore hands out permits in the order of asking, so requests start in
        // increasing file order.
        let mut pending = FuturesUnordered::new();
        for run in runs.iter().cloned() {
            let me = self.clone();
            pending.push(async move {
                let _permit = me
                    .permits
                    .acquire()
                    .await
                    .expect("semaphore is never closed");
                let res = me.fetch_run(run.clone()).await;
                (run, res)
            });
        }

        let mut blocks_out: Vec<(u64, Bytes)> = Vec::new();
        let mut total_bytes = 0u64;
        let mut first_error: Option<String> = None;
        while let Some((run, res)) = pending.next().await {
            match res {
                Ok(parts) => {
                    total_bytes += parts.iter().map(|p| p.1.len() as u64).sum::<u64>();
                    let for_cache = parts.clone();
                    let cache = self.cache.clone();
                    let cached = tokio::task::spawn_blocking(move || {
                        for (b, data) in &for_cache {
                            cache.insert(*b, data)?;
                        }
                        std::io::Result::Ok(())
                    })
                    .await;
                    // A cache that cannot be written is not a reason to fail the query.
                    match cached {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => log::warn!("cannot write blocks {run:?} to the cache: {e}"),
                        Err(e) => log::warn!("cache write task failed: {e}"),
                    }
                    for (b, data) in parts {
                        if let Some(tx) = senders.get(&b) {
                            let _ = tx.send(Some(Ok(data.clone())));
                        }
                        blocks_out.push((b, data));
                    }
                }
                Err(e) => {
                    for b in run {
                        if let Some(tx) = senders.get(&b) {
                            let _ = tx.send(Some(Err(e.clone())));
                        }
                    }
                    first_error.get_or_insert(e);
                }
            }
        }
        match first_error {
            Some(e) => Err(e),
            None => Ok((blocks_out, runs.len(), total_bytes)),
        }
    }

    /// One request: reads the blocks of `run` and cuts the answer into blocks.
    async fn fetch_run(&self, run: Vec<u64>) -> Result<Vec<(u64, Bytes)>, String> {
        let bs = self.cfg.block_size as u64;
        let start = run[0] * bs;
        let end = ((run[run.len() - 1] + 1) * bs).min(self.cfg.file_size);
        if start >= end {
            return Err(format!(
                "blocks {}..{} lie past the end of the file",
                run[0],
                run[run.len() - 1]
            ));
        }
        let range: Range<u64> = start..end;
        if self.cfg.simulate_latency_ms > 0 {
            tokio::time::sleep(std::time::Duration::from_millis(
                self.cfg.simulate_latency_ms,
            ))
            .await;
        }
        let data = self
            .store
            .get_range(&self.path, range)
            .await
            .map_err(|e| format!("object store read failed: {e}"))?;
        if data.len() as u64 != end - start {
            return Err(format!(
                "object store returned {} bytes, expected {}",
                data.len(),
                end - start
            ));
        }
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(data.len() as u64, Ordering::Relaxed);
        self.blocks.fetch_add(run.len() as u64, Ordering::Relaxed);
        Ok(run
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let from = i * self.cfg.block_size;
                let to = (from + self.cfg.block_size).min(data.len());
                (*b, data.slice(from..to))
            })
            .collect())
    }
}

/// Cuts sorted, distinct block numbers into runs of consecutive blocks, at most `max_len` long.
pub fn split_runs(sorted_blocks: &[u64], max_len: usize) -> Vec<Vec<u64>> {
    let mut runs: Vec<Vec<u64>> = Vec::new();
    for b in sorted_blocks {
        match runs.last_mut() {
            Some(run) if run.len() < max_len && *run.last().unwrap() + 1 == *b => run.push(*b),
            _ => runs.push(vec![*b]),
        }
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_split_at_gaps_and_at_the_limit() {
        let runs = split_runs(&[1, 2, 3, 7, 8, 20], 2);
        assert_eq!(runs, vec![vec![1, 2], vec![3], vec![7, 8], vec![20]]);
        assert!(split_runs(&[], 4).is_empty());
    }
}

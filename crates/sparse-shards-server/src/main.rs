use std::path::PathBuf;
use std::sync::Arc;

use actix_web::{App, HttpServer, web};
use clap::Parser;
use sparse_shards_server::engine::Selection;
use sparse_shards_server::{ServerConfig, http, start, store::open_store};

#[derive(Parser)]
#[command(
    name = "sparse-shards-server",
    about = "Search server over a packed shard index on object storage"
)]
struct Args {
    /// Where `headers.bin` and `shards.bin` are: `s3://bucket/prefix` (credentials, region and
    /// endpoint from the AWS_* environment variables) or a local folder
    #[arg(long)]
    source: String,
    /// Folder on the server disk for the saved header and the shard cache
    #[arg(long)]
    cache_dir: PathBuf,
    /// Size of the shard cache on disk, in MiB. Least recently used blocks are evicted.
    /// The header is kept apart and not counted.
    #[arg(long, default_value_t = 1024)]
    max_shards_mb: u64,
    /// Shards fetched for each query (used unless `--alpha` is given)
    #[arg(long, default_value_t = 256)]
    p: usize,
    /// Fetch the shards that score at least this share of the best shard's score, instead of a
    /// fixed number. Needs `--p-min` and `--p-max`.
    #[arg(long, requires_all = ["p_min", "p_max"])]
    alpha: Option<f32>,
    #[arg(long)]
    p_min: Option<usize>,
    #[arg(long)]
    p_max: Option<usize>,
    /// Most requests to object storage in flight at once, over all queries
    #[arg(long, default_value_t = 256)]
    max_in_flight: usize,
    /// Most blocks in one request (merged reads of neighbouring blocks)
    #[arg(long, default_value_t = 64)]
    max_blocks_per_request: usize,
    /// Wait this long before every read (milliseconds). To model object storage on a local folder.
    #[arg(long, default_value_t = 0)]
    simulate_latency_ms: u64,
    #[arg(long, default_value = "127.0.0.1:8080")]
    bind: String,
}

#[actix_web::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args = Args::parse();

    let default_selection = match (args.alpha, args.p_min, args.p_max) {
        (Some(alpha), Some(p_min), Some(p_max)) => {
            if p_min > p_max || p_max == 0 || !(0.0..=1.0).contains(&alpha) {
                return Err("need 0 <= alpha <= 1 and 1 <= p_min <= p_max".into());
            }
            Selection::ByScore {
                alpha,
                p_min,
                p_max,
            }
        }
        _ => Selection::Fixed(args.p),
    };
    if args.max_in_flight == 0 || args.max_blocks_per_request == 0 {
        return Err("--max-in-flight and --max-blocks-per-request must be at least 1".into());
    }

    let store = open_store(&args.source)?;
    let engine = start(
        store,
        &ServerConfig {
            cache_dir: args.cache_dir,
            max_shards_mb: args.max_shards_mb,
            max_in_flight: args.max_in_flight,
            max_blocks_per_request: args.max_blocks_per_request,
            simulate_latency_ms: args.simulate_latency_ms,
            default_selection,
        },
    )
    .await?;
    log::info!(
        "listening on {} (default selection: {:?})",
        args.bind,
        default_selection
    );

    let data = web::Data::new(Arc::clone(&engine));
    HttpServer::new(move || {
        App::new()
            .app_data(data.clone())
            .app_data(web::JsonConfig::default().limit(1 << 20))
            .configure(http::configure)
    })
    .bind(&args.bind)?
    .run()
    .await?;
    Ok(())
}

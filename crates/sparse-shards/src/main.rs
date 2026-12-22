use std::{
    error::Error,
    fs::File,
    io::{BufReader, Read},
    path::{Path, PathBuf},
    time::Instant,
};

use clap::{Args, Parser, Subcommand};
use sparse_shards::{
    SparseVector,
    shards::{ShardOrdering, ShardSelectionStrategy},
};

#[derive(Parser)]
#[command(
    name = "sparse-shards",
    about = "Shard-and-route index for approximate sparse vector search on object storage"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Offline check of shard routing: recall allowed by the best P shards (no index is built)
    Shards(ShardsArgs),
}

fn read_u32(reader: &mut impl Read) -> Result<u32, String> {
    let mut b = [0_u8; 4];
    reader
        .read_exact(&mut b)
        .map_err(|e| format!("cannot read the file: {e}"))?;
    Ok(u32::from_le_bytes(b))
}

/// Reads the Seismic binary format: a `u32` count, then for each vector a `u32`
/// length, that many `u32` term ids, and that many `f32` values (little endian).
/// The id of a vector is its position in the file.
/// The file is streamed, and reading stops after `limit` vectors.
fn read_seismic_bin(path: &Path, limit: Option<usize>) -> Result<Vec<SparseVector>, String> {
    let file = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let n = read_u32(&mut reader)? as usize;
    let n = limit.map_or(n, |l| l.min(n));
    let mut vectors = Vec::with_capacity(n);
    // ids and values are stored one after the other, so one read gets both
    let mut buf: Vec<u8> = Vec::new();
    for _ in 0..n {
        let len = read_u32(&mut reader)? as usize;
        buf.resize(len * 8, 0);
        reader
            .read_exact(&mut buf)
            .map_err(|e| format!("cannot read the file: {e}"))?;
        let indices: Vec<u32> = buf[..len * 4]
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let values: Vec<f32> = buf[len * 4..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        vectors.push(SparseVector::new(indices, values)?);
    }
    Ok(vectors)
}

#[derive(Args)]
struct ShardsArgs {
    /// Path to the documents file (Seismic binary format)
    #[arg(long)]
    documents: PathBuf,
    /// Path to the queries file (Seismic binary format)
    #[arg(long)]
    queries: PathBuf,
    /// Use only the first N documents
    #[arg(long)]
    n_documents: Option<usize>,
    /// Use only the first N queries
    #[arg(long)]
    n_queries: Option<usize>,
    /// Vocabulary size
    #[arg(long)]
    vocab_size: usize,
    /// Numbers of shards to try, separated by commas
    #[arg(long, value_delimiter = ',', default_value = "100")]
    shard_count: Vec<usize>,
    /// Numbers of shards each document goes to to try, separated by commas
    #[arg(long, value_delimiter = ',', default_value = "1")]
    replicas: Vec<usize>,
    /// Numbers of terms kept in a shard summary to try, separated by commas
    #[arg(long, value_delimiter = ',', default_value = "500")]
    keep_m: Vec<usize>,
    /// Size of the exact result set to find
    #[arg(long, default_value_t = 10)]
    top_k: usize,
    /// Values of P (shards fetched per query), separated by commas
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "1,2,4,8,16,32",
        conflicts_with = "score_smart"
    )]
    p_list: Vec<usize>,
    /// Smart shard selection instead of a fixed P: alpha|p_min|p_max triples, separated by commas
    /// (quote the value, `|` is a shell pipe). Replaces --p-list.
    #[arg(long, value_delimiter = ',')]
    score_smart: Vec<String>,
    /// Summary kinds to test, separated by commas: leaders, term-sum, best-term
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "leaders,term-sum,best-term"
    )]
    strategies: Vec<String>,
    /// How to rescale term-sum and best-term summaries, separated by commas: none, averaging, norm.
    /// Each strategy runs once for each adapter. `leaders` ignores it.
    #[arg(long, value_delimiter = ',', default_value = "none")]
    adapters: Vec<String>,
    /// Seed of the random generators
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Folder where the document-to-shard assignment is saved and reused. A file is only reused if
    /// the documents file name, number of documents, shard count, replicas and seed all match.
    /// Delete the file to force a rebuild. Without this option nothing is saved.
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    /// Ordering strategy for the shards ('random', 'greedy_similarity', 'split_recursive_{k}_{min_dim}', 'top_term')
    #[arg(long, default_value_t = ShardOrdering::Random)]
    ordering: ShardOrdering,
    /// Numbers of heaviest terms kept on documents and leaders when assigning, separated by commas.
    /// 0 keeps all terms. Summaries always use the full documents.
    #[arg(long, value_delimiter = ',', default_value = "0")]
    assign_prune_n: Vec<usize>,
}

fn run_shards(args: ShardsArgs) -> Result<(), Box<dyn Error>> {
    use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
    use sparse_shards::cache::{AssignmentKey, load_assignment, save_assignment};
    use sparse_shards::shards::{
        Adapter, CentroidStrategy, assign_shards, build_centroids, describe_shards, route_recall,
    };

    let docs = read_seismic_bin(&args.documents, args.n_documents)?;
    let queries = read_seismic_bin(&args.queries, args.n_queries)?;
    eprintln!("read {} documents, {} queries", docs.len(), queries.len());
    let k = args.top_k;

    let t = Instant::now();
    let truth: Vec<Vec<u32>> = queries
        .par_iter()
        .map(|q| {
            let mut exact: Vec<(f32, u32)> = docs
                .iter()
                .enumerate()
                .map(|(i, d)| (q.dot(d), i as u32))
                .collect();
            if exact.len() > k {
                exact.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0));
                exact.truncate(k);
            }
            exact.into_iter().map(|e| e.1).collect()
        })
        .collect();
    eprintln!("exact results computed in {:.1?}", t.elapsed());

    // (label, strategy) for every run. `leaders` has no weights to rescale, so it runs once.
    let mut runs: Vec<(String, CentroidStrategy)> = Vec::new();
    for name in &args.strategies {
        if name == "leaders" {
            runs.push((name.clone(), CentroidStrategy::Leaders));
            continue;
        }
        for &keep_m in &args.keep_m {
            for adapter_name in &args.adapters {
                let adapter = match adapter_name.as_str() {
                    "none" => Adapter::None,
                    "averaging" => Adapter::Averaging,
                    "norm" => Adapter::Norm,
                    other => return Err(format!("unknown adapter: {other}").into()),
                };
                let adapter = Some(adapter);
                let strategy = match name.as_str() {
                    "term-sum" => CentroidStrategy::TermSum {
                        keep_m,
                        vocab_size: args.vocab_size,
                        adapter,
                    },
                    "best-term" => CentroidStrategy::BestTerm {
                        keep_m,
                        vocab_size: args.vocab_size,
                        adapter,
                    },
                    other => return Err(format!("unknown strategy: {other}").into()),
                };
                runs.push((format!("{name} + {adapter_name}, m: {keep_m}"), strategy));
            }
        }
    }

    for &shard_count in &args.shard_count {
        for &replicas in &args.replicas {
            for &prune_n in &args.assign_prune_n {
                // The assignment does not depend on the summary strategy: do it once.
                println!(
                    "\n=== assigning documents: shards: {shard_count}, replicas: {replicas}, prune: {prune_n} ==="
                );
                let t = Instant::now();
                let key = AssignmentKey {
                    n_docs: docs.len() as u64,
                    count: shard_count as u64,
                    replicas: replicas as u64,
                    prune_n: prune_n as u64,
                    seed: args.seed,
                };
                let cache_path = args.cache_dir.as_ref().map(|dir| {
                    let stem = args
                        .documents
                        .file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "documents".to_string());
                    dir.join(format!(
                        "{stem}-n{}-s{shard_count}-r{replicas}-p{prune_n}-seed{}.assign",
                        docs.len(),
                        args.seed
                    ))
                });
                let cached = match &cache_path {
                    Some(p) => load_assignment(p, key)?,
                    None => None,
                };
                let (members, leader_points) = match cached {
                    Some(a) => {
                        describe_shards(&a.members, docs.len(), a.fallback);
                        eprintln!("assignment loaded from {}", cache_path.unwrap().display());
                        (a.members, a.leader_points)
                    }
                    None => {
                        let (members, leader_points, fallback) = assign_shards(
                            &docs,
                            shard_count,
                            replicas,
                            args.seed,
                            args.vocab_size,
                            (prune_n > 0).then_some(prune_n),
                        )?;
                        if let Some(p) = &cache_path {
                            save_assignment(p, key, &members, &leader_points, fallback)?;
                            eprintln!("assignment saved to {}", p.display());
                        }
                        (members, leader_points)
                    }
                };
                eprintln!("assignment ready in {:.1?}", t.elapsed());
                for (name, strategy) in &runs {
                    println!(
                        "\n=== summary: {name}, shards: {shard_count}, replicas: {replicas}, prune: {prune_n}, ordering {} ===",
                        args.ordering
                    );
                    let t = Instant::now();
                    let centroids = build_centroids(
                        strategy.clone(),
                        shard_count,
                        &leader_points,
                        &docs,
                        &members,
                    );
                    eprintln!("summaries built in {:.1?}", t.elapsed());
                    let selection_strategy = if args.score_smart.is_empty() {
                        ShardSelectionStrategy::from_p_list(args.p_list.clone())
                    } else {
                        ShardSelectionStrategy::from_score_smart_params_string(
                            args.score_smart.clone(),
                        )?
                    };
                    route_recall(
                        &queries,
                        &truth,
                        &members,
                        centroids,
                        selection_strategy,
                        k,
                        &docs,
                        Some(args.seed),
                        args.ordering,
                        args.vocab_size,
                    );
                }
            }
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    match Cli::parse().command {
        Command::Shards(args) => run_shards(args),
    }
}

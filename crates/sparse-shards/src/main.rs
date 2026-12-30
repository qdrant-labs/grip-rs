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
    /// Build the packed index (`headers.bin` and `shards.bin`) that `sparse-shards-server` reads
    Pack(PackArgs),
}

#[derive(Args)]
struct PackArgs {
    /// Path to the documents file (Seismic binary format)
    #[arg(long)]
    documents: PathBuf,
    /// Use only the first N documents
    #[arg(long)]
    n_documents: Option<usize>,
    /// Vocabulary size
    #[arg(long)]
    vocab_size: usize,
    /// Folder that receives `headers.bin` and `shards.bin`
    #[arg(long)]
    out_dir: PathBuf,
    /// Number of shards
    #[arg(long)]
    shard_count: usize,
    /// Number of shards each document goes to
    #[arg(long, default_value_t = 1)]
    replicas: usize,
    /// Summary kind: leaders, term-sum, best-term
    #[arg(long, default_value = "term-sum")]
    strategy: String,
    /// Number of terms kept in a shard summary
    #[arg(long, default_value_t = 100)]
    keep_m: usize,
    /// How to rescale term-sum and best-term summaries: none, averaging, norm
    #[arg(long, default_value = "averaging")]
    adapter: String,
    /// Terms kept on documents and leaders when assigning. 0 keeps all terms.
    #[arg(long, default_value_t = 0)]
    assign_prune_n: usize,
    /// Ordering strategy for the shards ('random', 'greedy_similarity', 'recursive_split_{k}_{min_size}', 'top_term')
    #[arg(long, default_value_t = ShardOrdering::Random)]
    ordering: ShardOrdering,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Folder where the document-to-shard assignment is saved and reused (see `shards --cache-dir`)
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    /// Refinement after the assignment: `none`, or `p_max;max_size;margin` (quote it). Applied
    /// before the layout, so it reaches `shards.bin`. Not saved in the cache. Needs term-sum.
    #[arg(long, default_value = "none")]
    refine: String,
    /// How documents find their leader: `none` (score every leader), or
    /// `group_fraction;top_groups;oversampling;group_keep_m` (quote it): two-stage, which groups
    /// the leaders and only scores the leaders of the best groups. Example: `0.01;4;3;64`.
    #[arg(long, default_value = "none")]
    two_stage: String,
    /// How many refinement passes to run (each one rebuilds the summaries)
    #[arg(long, default_value_t = 1)]
    refine_passes: usize,
    /// Copy this share of the documents (the worst fitting ones) into their best other shard,
    /// after the refinement passes. For example 0.05 copies 5% of the documents. Needs --refine.
    #[arg(long)]
    copy_budget: Option<f32>,
}

fn run_pack(args: PackArgs) -> Result<(), Box<dyn Error>> {
    use sparse_shards::cache::{AssignmentKey, assignment_file_name};
    use sparse_shards::pack::{PackConfig, pack};
    use sparse_shards::shards::{Adapter, CentroidStrategy, RefinementStrategy};
    use sparse_shards::two_stage_build::AssignmentMode;

    let refine = args.refine.parse::<RefinementStrategy>()?;
    let assignment = args.two_stage.parse::<AssignmentMode>()?;
    let docs = read_seismic_bin(&args.documents, args.n_documents)?;
    eprintln!("read {} documents", docs.len());
    let adapter = Some(match args.adapter.as_str() {
        "none" => Adapter::None,
        "averaging" => Adapter::Averaging,
        "norm" => Adapter::Norm,
        other => return Err(format!("unknown adapter: {other}").into()),
    });
    let strategy = match args.strategy.as_str() {
        "leaders" => CentroidStrategy::Leaders,
        "term-sum" => CentroidStrategy::TermSum {
            keep_m: args.keep_m,
            vocab_size: args.vocab_size,
            adapter,
        },
        "best-term" => CentroidStrategy::BestTerm {
            keep_m: args.keep_m,
            vocab_size: args.vocab_size,
            adapter,
        },
        other => return Err(format!("unknown strategy: {other}").into()),
    };
    let assignment_cache = args.cache_dir.as_ref().map(|dir| {
        let stem = args
            .documents
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "documents".to_string());
        let key = AssignmentKey {
            n_docs: docs.len() as u64,
            count: args.shard_count as u64,
            replicas: args.replicas as u64,
            prune_n: args.assign_prune_n as u64,
            seed: args.seed,
        };
        let stem = format!("{stem}{}", assignment.cache_suffix());
        dir.join(assignment_file_name(&stem, key))
    });
    let cfg = PackConfig {
        shard_count: args.shard_count,
        replicas: args.replicas,
        prune_n: args.assign_prune_n,
        seed: args.seed,
        vocab_size: args.vocab_size,
        strategy,
        ordering: args.ordering,
        assignment_cache,
        assignment,
        refine,
        refine_passes: args.refine_passes,
        copy_budget: args.copy_budget,
        out_dir: args.out_dir,
    };
    pack(&docs, &cfg)?;
    Ok(())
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
    /// Also print where the true neighbours sit in the routing order (a diagnostic)
    #[arg(long)]
    rank_report: bool,
    /// Values of P (shards fetched per query), separated by commas
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "1,2,4,8,16,32",
        conflicts_with_all = ["score_smart", "smart_rounds"]
    )]
    p_list: Vec<usize>,
    /// Smart shard selection instead of a fixed P: alpha|p_min|p_max triples, separated by commas
    /// (quote the value, `|` is a shell pipe). Replaces --p-list.
    #[arg(long, value_delimiter = ',')]
    score_smart: Vec<String>,
    /// Fetch shards in rounds: t|round_size|max_rounds triples, separated by commas (quote the
    /// value). After each round, stop if fewer than t of the best top-k documents came from it.
    /// Replaces --p-list.
    #[arg(long, value_delimiter = ',', conflicts_with = "score_smart")]
    smart_rounds: Vec<String>,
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
    /// Refinement after the assignment, separated by commas: `none`, or `p_max;max_size;margin`
    /// (quote the value, `;` is a shell separator). Moves documents to a better fitting shard,
    /// then rebuilds the summaries. Not saved in the assignment cache. Needs term-sum summaries.
    #[arg(long, value_delimiter = ',', default_value = "none")]
    refine: Vec<String>,
    /// How documents find their leader: `none` (score every leader), or
    /// `group_fraction;top_groups;oversampling;group_keep_m` (quote it): two-stage, which groups
    /// the leaders and only scores the leaders of the best groups. Example: `0.01;4;3;64`.
    /// The assignment is cached under its own file name.
    #[arg(long, default_value = "none")]
    two_stage: String,
    /// How many refinement passes to run (each one rebuilds the summaries). Used with --refine.
    #[arg(long, default_value_t = 1)]
    refine_passes: usize,
    /// Copy this share of the documents (the worst fitting ones) into their best other shard,
    /// after the refinement passes, separated by commas (0.05 copies 5%). Each budget runs once
    /// for each --refine entry. Needs --refine.
    #[arg(long, value_delimiter = ',')]
    copy_budget: Vec<f32>,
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
    use sparse_shards::cache::{
        AssignmentKey, assignment_file_name, load_assignment, save_assignment,
    };
    use sparse_shards::shards::{
        Adapter, CentroidStrategy, RefinementStrategy, build_centroids, describe_shards,
        neighbour_rank_report, refine_and_rebuild, route_recall,
    };
    use sparse_shards::two_stage_build::{AssignmentMode, assign_documents};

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

    let assignment_mode = args.two_stage.parse::<AssignmentMode>()?;
    let refinements = args
        .refine
        .iter()
        .map(|r| r.parse::<RefinementStrategy>().map(|p| (r.clone(), p)))
        .collect::<Result<Vec<(String, RefinementStrategy)>, String>>()?;
    // every refinement setting, with and without each copy budget
    let copy_budgets: Vec<Option<f32>> = if args.copy_budget.is_empty() {
        vec![None]
    } else {
        args.copy_budget.iter().map(|b| Some(*b)).collect()
    };
    let variants = refinements
        .iter()
        .flat_map(|(n, r)| copy_budgets.iter().map(move |c| (n, r, *c)))
        .collect::<Vec<(&String, &RefinementStrategy, Option<f32>)>>();

    for &shard_count in &args.shard_count {
        for &replicas in &args.replicas {
            for &prune_n in &args.assign_prune_n {
                // The assignment does not depend on the summary strategy: do it once.
                println!(
                    "\n=== assigning documents: shards: {shard_count}, replicas: {replicas}, prune: {prune_n}, assignment: {assignment_mode} ==="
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
                    let stem = format!("{stem}{}", assignment_mode.cache_suffix());
                    dir.join(assignment_file_name(&stem, key))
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
                        let (members, leader_points, fallback) = assign_documents(
                            &assignment_mode,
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
                    for (refine_name, refine, copy_budget) in &variants {
                        if !matches!(refine, RefinementStrategy::None)
                            && matches!(strategy, CentroidStrategy::Leaders)
                        {
                            eprintln!(
                                "skipping refinement {refine_name} for {name}: leaders summaries do not depend on the members"
                            );
                            continue;
                        }
                        if copy_budget.is_some() && matches!(refine, RefinementStrategy::None) {
                            eprintln!(
                                "skipping copy budget for refine none: it needs refinement settings"
                            );
                            continue;
                        }
                        println!(
                            "\n=== summary: {name}, shards: {shard_count}, replicas: {replicas}, prune: {prune_n}, refine: {refine}, passes: {}, copy budget: {copy_budget:?}, ordering {} ===",
                            args.refine_passes, args.ordering
                        );
                        let t = Instant::now();
                        let centroids = build_centroids(
                            strategy.clone(),
                            shard_count,
                            &leader_points,
                            &docs,
                            &members,
                        );
                        // The refinement changes a copy, so the next run starts from the same assignment.
                        let mut members = members.clone();
                        let centroids = refine_and_rebuild(
                            refine,
                            strategy.clone(),
                            shard_count,
                            &leader_points,
                            &docs,
                            &mut members,
                            centroids,
                            args.vocab_size,
                            args.refine_passes,
                            *copy_budget,
                        )?;
                        eprintln!("summaries built in {:.1?}", t.elapsed());
                        let selection_strategy = if !args.smart_rounds.is_empty() {
                            ShardSelectionStrategy::from_smart_rounds_params_strings(
                                args.smart_rounds.clone(),
                            )?
                        } else if args.score_smart.is_empty() {
                            ShardSelectionStrategy::from_p_list(args.p_list.clone())
                        } else {
                            ShardSelectionStrategy::from_score_smart_params_string(
                                args.score_smart.clone(),
                            )?
                        };
                        if args.rank_report {
                            neighbour_rank_report(
                                &queries,
                                &truth,
                                &members,
                                centroids.clone(),
                                k,
                                &docs,
                                &leader_points,
                                args.vocab_size,
                            );
                        }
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
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    match Cli::parse().command {
        Command::Shards(args) => run_shards(args),
        Command::Pack(args) => run_pack(args),
    }
}

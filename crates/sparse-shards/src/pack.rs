//! Builds the packed index (see `format.rs`) from a set of documents.

use std::path::PathBuf;
use std::time::Instant;

use grip_rs::SparseVector;

use crate::cache::{AssignmentKey, load_assignment, save_assignment};
use crate::format::write_index;
use crate::shards::{
    CentroidStrategy, RefinementStrategy, ShardOrdering, build_centroids, compute_layout,
    compute_shard_bytes, describe_shards, refine_and_rebuild,
};
use crate::two_stage_build::{AssignmentMode, assign_documents};

pub struct PackConfig {
    pub shard_count: usize,
    pub replicas: usize,
    /// Terms kept per document and leader when assigning. 0 keeps all terms.
    pub prune_n: usize,
    pub seed: u64,
    pub vocab_size: usize,
    pub strategy: CentroidStrategy,
    pub ordering: ShardOrdering,
    /// Where the assignment is saved and reused. `None` means no cache.
    pub assignment_cache: Option<PathBuf>,
    /// Applied after the assignment and before the layout. Never cached.
    /// How documents are assigned to shards. The cache file name (`assignment_cache`) has to
    /// include `AssignmentMode::cache_suffix`.
    pub assignment: AssignmentMode,
    pub refine: RefinementStrategy,
    /// Number of refinement passes (each one rebuilds the summaries).
    pub refine_passes: usize,
    /// Share of documents copied into their best other shard after the passes. Never cached.
    pub copy_budget: Option<f32>,
    pub out_dir: PathBuf,
}

pub fn pack(docs: &[SparseVector], cfg: &PackConfig) -> Result<(), String> {
    let key = AssignmentKey {
        n_docs: docs.len() as u64,
        count: cfg.shard_count as u64,
        replicas: cfg.replicas as u64,
        prune_n: cfg.prune_n as u64,
        seed: cfg.seed,
    };
    let t = Instant::now();
    let cached = match &cfg.assignment_cache {
        Some(p) => load_assignment(p, key)?,
        None => None,
    };
    let (mut members, leader_points) = match cached {
        Some(a) => {
            describe_shards(&a.members, docs.len(), a.fallback);
            eprintln!("assignment loaded in {:.1?}", t.elapsed());
            (a.members, a.leader_points)
        }
        None => {
            let (members, leader_points, fallback) = assign_documents(
                &cfg.assignment,
                docs,
                cfg.shard_count,
                cfg.replicas,
                cfg.seed,
                cfg.vocab_size,
                (cfg.prune_n > 0).then_some(cfg.prune_n),
            )?;
            if let Some(p) = &cfg.assignment_cache {
                save_assignment(p, key, &members, &leader_points, fallback)
                    .map_err(|e| e.to_string())?;
            }
            eprintln!("documents assigned in {:.1?}", t.elapsed());
            (members, leader_points)
        }
    };

    let t = Instant::now();
    let centroids = build_centroids(
        cfg.strategy.clone(),
        cfg.shard_count,
        &leader_points,
        docs,
        &members,
    );
    let centroids = refine_and_rebuild(
        &cfg.refine,
        cfg.strategy.clone(),
        cfg.shard_count,
        &leader_points,
        docs,
        &mut members,
        centroids,
        cfg.vocab_size,
        cfg.refine_passes,
        cfg.copy_budget,
    )?;
    eprintln!("summaries built in {:.1?}", t.elapsed());

    let t = Instant::now();
    let shard_bytes = compute_shard_bytes(centroids.clone(), &members, docs);
    let (order, positions, full_size) = compute_layout(
        cfg.ordering,
        centroids.clone(),
        &members,
        &shard_bytes,
        Some(cfg.seed),
    )?;
    eprintln!("shards ordered ({}) in {:.1?}", cfg.ordering, t.elapsed());

    let t = Instant::now();
    write_index(
        &cfg.out_dir,
        docs,
        &members,
        centroids.get_centroids(),
        &order,
        &positions,
        cfg.vocab_size,
    )?;
    eprintln!(
        "index written to {} in {:.1?}: shard file {} bytes",
        cfg.out_dir.display(),
        t.elapsed(),
        full_size
    );
    Ok(())
}

// leaders      = random sample of K documents, pruned to 32 terms
// group_heads  = random sample of G leaders
//
// for each leader L:
//     group_of[L] = best group head for L
//
// for each group g:
//     group_summary[g] = sum of its leaders, keep heaviest 64 terms, rescale
//     leader_index[g]  = inverted index over its leaders
//
// group_index = inverted index over all group summaries
//
// for each document d (in parallel):
//     best_groups = top T groups by score(d, group_index)
//     pool = empty
//     for g in best_groups:
//         add score(d, leader_index[g]) to pool
//     leader = best entry in pool
//     if pool is empty:
//         try the next T groups, then the hash fallback

use std::{
    fmt::Display,
    str::FromStr,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use grip_rs::SparseVector;
use rand::{SeedableRng, rngs::StdRng};
use rayon::iter::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};

use crate::{
    shards::{
        Adapter, BestTermCentroids, CentroidStrategy, Centroids, LeaderCentroids, TermSumCentroids,
        assign_shards, describe_shards, score_shards,
    },
    util::{
        DynIndexable, InvertedIndex, build_inverted_index, compute_hash, prune_vector,
        random_sample,
    },
};

/// How the documents are assigned to shards.
#[derive(Clone, Debug)]
pub enum AssignmentMode {
    /// Every document is scored against every leader (`assign_shards`).
    Plain,
    /// Leaders are put in groups; a document only looks at the leaders of its best groups.
    TwoStage {
        /// Groups as a share of the number of shards (0.01 = one group per 100 shards)
        group_fraction: f32,
        /// Groups every document looks into, at least
        top_groups: usize,
        /// The ranked list of groups is `top_groups * oversampling` long (used when the first
        /// groups hold no matching leader)
        oversampling: usize,
        /// Terms kept in a group summary
        group_keep_m: usize,
    },
}

impl FromStr for AssignmentMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s == "none" {
            return Ok(Self::Plain);
        }
        let parts = s.split(';').collect::<Vec<&str>>();
        if parts.len() != 4 {
            return Err(format!(
                "two-stage needs group_fraction;top_groups;oversampling;group_keep_m, got {} components",
                parts.len()
            ));
        }
        let group_fraction: f32 = parts[0]
            .parse()
            .map_err(|_| format!("Could not parse {} to f32", parts[0]))?;
        let usize_at = |i: usize| -> Result<usize, String> {
            parts[i]
                .parse()
                .map_err(|_| format!("Could not parse {} to usize", parts[i]))
        };
        let (top_groups, oversampling, group_keep_m) = (usize_at(1)?, usize_at(2)?, usize_at(3)?);
        if !(group_fraction > 0.0 && group_fraction <= 1.0) {
            return Err("group_fraction must be in (0, 1]".to_string());
        }
        if top_groups < 1 || oversampling < 1 || group_keep_m < 1 {
            return Err("top_groups, oversampling and group_keep_m must be 1 or more".to_string());
        }
        Ok(Self::TwoStage {
            group_fraction,
            top_groups,
            oversampling,
            group_keep_m,
        })
    }
}

impl Display for AssignmentMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Plain => write!(f, "plain"),
            Self::TwoStage {
                group_fraction,
                top_groups,
                oversampling,
                group_keep_m,
            } => write!(
                f,
                "two-stage (group_fraction = {group_fraction}, top_groups = {top_groups}, oversampling = {oversampling}, group_keep_m = {group_keep_m})"
            ),
        }
    }
}

impl AssignmentMode {
    /// Added to the document file name of the assignment cache. Empty for the plain mode, so the
    /// existing cache files keep their names. The two-stage settings are not part of the cache
    /// key, so they have to be part of the name.
    pub fn cache_suffix(&self) -> String {
        match self {
            Self::Plain => String::new(),
            Self::TwoStage {
                group_fraction,
                top_groups,
                oversampling,
                group_keep_m,
            } => format!("-ts{group_fraction}_{top_groups}_{oversampling}_{group_keep_m}"),
        }
    }
}

/// Assigns the documents with the chosen mode. Returns the members of each shard, the leader
/// document ids and how many documents were placed by the hash fallback.
pub fn assign_documents(
    mode: &AssignmentMode,
    vectors: &[SparseVector],
    count: usize,
    replication_factor: usize,
    seed: u64,
    vocab_size: usize,
    prune_n: Option<usize>,
) -> Result<(Vec<Vec<u32>>, Vec<u32>, usize), String> {
    match mode {
        AssignmentMode::Plain => assign_shards(
            vectors,
            count,
            replication_factor,
            seed,
            vocab_size,
            prune_n,
        ),
        AssignmentMode::TwoStage {
            group_fraction,
            top_groups,
            oversampling,
            group_keep_m,
        } => {
            if replication_factor < 1 {
                return Err("replication_factor has to be 1 or more".to_string());
            }
            if (count as f32 * group_fraction).round() < 1.0 {
                return Err(format!(
                    "group_fraction {group_fraction} gives no group for {count} shards"
                ));
            }
            let result = two_stage_shards_index_build(
                vectors,
                count,
                *group_fraction,
                replication_factor,
                seed,
                vocab_size,
                prune_n,
                prune_n,
                CentroidStrategy::TermSum {
                    keep_m: *group_keep_m,
                    vocab_size,
                    adapter: Some(Adapter::Averaging),
                },
                *top_groups,
                *oversampling,
            )?;
            describe_shards(&result.0, vectors.len(), result.2);
            Ok(result)
        }
    }
}

pub fn two_stage_shards_index_build(
    vectors: &[SparseVector],
    count: usize,
    group_fraction: f32,
    replication_factor: usize,
    seed: u64,
    vocab_size: usize,
    prune_stage_1: Option<usize>,
    prune_stage_2: Option<usize>,
    centroid_strategy: CentroidStrategy,
    top_groups: usize,
    oversampling_factor: usize,
) -> Result<(Vec<Vec<u32>>, Vec<u32>, usize), String> {
    if group_fraction <= 0.0 {
        return Err("Group fraction cannot be negative or 0".to_string());
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let points = (0..vectors.len()).map(|v| v as u32).collect::<Vec<u32>>();
    let leader_points = random_sample(&points, count, &mut rng);
    let groups_n: usize = (count as f32 * group_fraction).round() as usize;
    let group_leaders = random_sample(&leader_points, groups_n, &mut rng);
    let prune_1 = prune_stage_1.unwrap_or(0);
    let prune_2 = prune_stage_2.unwrap_or(0);
    let group_index = build_inverted_index(
        &group_leaders
            .par_iter()
            .map_init(
                || Vec::new(),
                |scratch, p| {
                    let leader = &vectors[*p as usize];
                    let pruned = prune_vector(&leader.indices, &leader.values, prune_1, scratch);
                    pruned.to_vec()
                },
            )
            .collect::<Vec<Vec<(u32, f32)>>>(),
        &(0..group_leaders.len())
            .map(|v| v as u32)
            .collect::<Vec<u32>>(),
        vocab_size,
    );
    let fallback = AtomicUsize::new(0);
    let group_of = leader_points
        .par_iter()
        .map_init(
            || (vec![0.0; groups_n], Vec::new(), Vec::new()),
            |(score_pool, scored, prune_scratch), l| {
                let leader = &vectors[*l as usize];
                let pruned = prune_vector(&leader.indices, &leader.values, prune_1, prune_scratch);
                for (term, w) in pruned.dyn_pairs() {
                    let (idxs, weights) = group_index.get(term);
                    for (leader, leader_w) in idxs.iter().zip(weights.iter()) {
                        if score_pool[*leader as usize] == 0.0 {
                            scored.push(*leader as usize);
                        }
                        score_pool[*leader as usize] += *w * *leader_w;
                    }
                }
                let targets = if scored.len() == 0 {
                    fallback.fetch_add(1, Ordering::Relaxed);
                    vec![(compute_hash(l) as usize % groups_n) as u32]
                } else {
                    let best = scored.iter().fold(scored[0], |init, new| {
                        if score_pool[*new] > score_pool[init] {
                            *new
                        } else {
                            init
                        }
                    });
                    vec![best as u32]
                };
                for i in scored.iter() {
                    score_pool[*i] = 0.0;
                }
                scored.clear();
                targets
            },
        )
        .collect::<Vec<Vec<u32>>>();
    let mut group_leader_numbers = vec![vec![]; groups_n]; // the shard ids (for the final answer)
    let mut group_doc_ids = vec![vec![]; groups_n]; // the vectors (for summaries and indexes)
    for (leader_number, groups) in group_of.iter().enumerate() {
        for g in groups {
            group_leader_numbers[*g as usize].push(leader_number as u32);
            group_doc_ids[*g as usize].push(leader_points[leader_number]);
        }
    }
    let biggest_group = group_leader_numbers.iter().fold(0, |a, b| a.max(b.len()));
    {
        let mut sizes = group_leader_numbers
            .iter()
            .map(|g| g.len())
            .collect::<Vec<usize>>();
        sizes.sort_unstable();
        eprintln!(
            "groups: {groups_n}, leaders per group min/median/max: {} / {} / {}, empty groups: {}",
            sizes[0],
            sizes[sizes.len() / 2],
            sizes[sizes.len() - 1],
            sizes.iter().filter(|s| **s == 0).count()
        );
    }
    let leader_indices: Vec<InvertedIndex> = group_doc_ids
        .par_iter()
        .map_init(
            || Vec::new(),
            |scratch, l| {
                let v = l
                    .iter()
                    .map(|i| {
                        let v = &vectors[*i as usize];
                        let pruned = prune_vector(&v.indices, &v.values, prune_2, scratch);
                        let p = pruned.to_vec();
                        scratch.clear();
                        p
                    })
                    .collect::<Vec<Vec<(u32, f32)>>>();
                build_inverted_index(
                    &v,
                    &(0..l.len()).map(|i| i as u32).collect::<Vec<u32>>(),
                    vocab_size,
                )
            },
        )
        .collect();
    let group_centroids: Arc<dyn Centroids> = match centroid_strategy {
        CentroidStrategy::Leaders => {
            let mut centroids = LeaderCentroids {
                centroids: Vec::with_capacity(count),
            };
            centroids.load_centroids(&group_leaders, vectors, &group_doc_ids);
            Arc::new(centroids)
        }
        CentroidStrategy::BestTerm {
            keep_m,
            vocab_size,
            adapter,
        } => {
            let mut centroids = BestTermCentroids {
                centroids: Vec::with_capacity(count),
                keep_m,
                vocab_size,
                adapter,
            };
            centroids.load_centroids(&group_leaders, vectors, &group_doc_ids);
            Arc::new(centroids)
        }
        CentroidStrategy::TermSum {
            keep_m,
            vocab_size,
            adapter,
        } => {
            let mut centroids = TermSumCentroids {
                centroids: Vec::with_capacity(count),
                keep_m,
                vocab_size,
                adapter,
            };
            centroids.load_centroids(&group_leaders, vectors, &group_doc_ids);
            Arc::new(centroids)
        }
    };
    let group_centroid_vectors = group_centroids.get_centroids();
    let group_index = build_inverted_index(
        &group_centroid_vectors
            .par_iter()
            .map_init(
                || Vec::new(),
                |scratch, p| {
                    let pruned = prune_vector(&p.indices, &p.values, prune_2, scratch);
                    pruned.to_vec()
                },
            )
            .collect::<Vec<Vec<(u32, f32)>>>(),
        &(0..groups_n).map(|v| v as u32).collect::<Vec<u32>>(),
        vocab_size,
    );

    let shard_fallback = AtomicUsize::new(0);
    let shards_of = vectors
        .par_iter()
        .enumerate()
        .map_init(
            || {
                (
                    vec![0.0; groups_n],
                    vec![0.0; biggest_group],
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::with_capacity(top_groups * replication_factor),
                )
            },
            |(
                scores_groups,
                scores_leaders,
                touched_leaders,
                touched_groups,
                prune_scratch,
                pool,
            ),
             (i, d)| {
                let pruned = prune_vector(&d.indices, &d.values, prune_2, prune_scratch);
                let best_group = score_shards(
                    &pruned,
                    &group_index,
                    touched_groups,
                    scores_groups,
                    top_groups * oversampling_factor,
                );
                let mut visited: usize = 0;
                for (g, _) in &best_group {
                    let idx = &leader_indices[*g as usize];
                    let top_leaders = score_shards(
                        &pruned,
                        &idx,
                        touched_leaders,
                        scores_leaders,
                        replication_factor,
                    );
                    let leader_numbers = top_leaders
                        .iter()
                        .map(|(i, v)| (group_leader_numbers[*g as usize][*i as usize], *v))
                        .collect::<Vec<(u32, f32)>>();
                    pool.extend_from_slice(&leader_numbers);
                    visited += 1;
                    if visited >= top_groups && !pool.is_empty() {
                        break;
                    }
                }
                if pool.is_empty() {
                    shard_fallback.fetch_add(1, Ordering::Relaxed);
                    return vec![(compute_hash(&i) as usize % count) as u32];
                }
                pool.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                if pool.len() > replication_factor {
                    pool.truncate(replication_factor);
                }
                let v = pool.iter().copied().map(|v| v.0).collect::<Vec<u32>>();
                pool.clear();
                v
            },
        )
        .collect::<Vec<Vec<u32>>>();

    let mut final_members = vec![vec![]; count];
    for (i, v) in shards_of.iter().enumerate() {
        for s in v {
            final_members[*s as usize].push(i as u32);
        }
    }

    Ok((
        final_members,
        leader_points,
        shard_fallback.load(Ordering::Relaxed),
    ))
}

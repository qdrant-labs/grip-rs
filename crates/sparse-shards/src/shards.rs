use std::{
    collections::HashSet,
    fmt::Display,
    str::FromStr,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use rand::{RngExt, SeedableRng, rngs::StdRng};
use rayon::iter::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};

use crate::{
    SparseVector,
    util::{InvertedIndex, build_inverted_index, compute_hash, pop_random, random_sample},
};

pub const MAX_BLOCKS_PER_REQUEST: usize = 64;

/// Assigns the documents to shards and builds the summaries in one call.
pub fn shard(
    vectors: &[SparseVector],
    count: usize,
    replication_factor: usize,
    centroid_strategy: CentroidStrategy,
    seed: u64,
    vocab_size: usize,
) -> Result<(Vec<Vec<u32>>, Arc<dyn Centroids>), String> {
    let (members, leader_points, _fallback) =
        assign_shards(vectors, count, replication_factor, seed, vocab_size)?;
    let c = build_centroids(centroid_strategy, count, &leader_points, vectors, &members);
    Ok((members, c))
}

/// Step 1 of `shard`: picks the leaders and assigns each document to its best leaders.
/// It does not depend on the summary strategy, so the caller can run it once and build
/// several kinds of summaries from the same result.
/// Returns the members of each shard, the leader document ids, and how many documents were
/// placed by the hash fallback.
pub fn assign_shards(
    vectors: &[SparseVector],
    count: usize,
    replication_factor: usize,
    seed: u64,
    vocab_size: usize,
) -> Result<(Vec<Vec<u32>>, Vec<u32>, usize), String> {
    if replication_factor < 1 {
        return Err("replication_factor has to be 1 or more".to_string());
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let points = vectors
        .iter()
        .enumerate()
        .map(|(i, _)| i as u32)
        .collect::<Vec<u32>>();
    let leader_points = random_sample(&points, count, &mut rng);
    let leaders = leader_points
        .iter()
        .map(|i| &vectors[*i as usize])
        .collect::<Vec<&SparseVector>>();
    let leader_ids = (0..count).map(|i| i as u32).collect::<Vec<u32>>();
    let leader_index = build_inverted_index(&leaders, &leader_ids, vocab_size);
    let mut members = vec![vec![]; count];
    let fallback = AtomicUsize::new(0);
    let target_leaders = points
        .par_iter()
        .map_init(
            || (vec![0.0; count], vec![]),
            |(score_pool, scored), p| {
                let v = &vectors[*p as usize];
                for (term, w) in v.indices.iter().zip(v.values.iter()) {
                    let (idxs, weights) = leader_index.get(term);
                    for (leader, leader_w) in idxs.iter().zip(weights.iter()) {
                        if score_pool[*leader as usize] == 0.0 {
                            scored.push(*leader as usize);
                        }
                        score_pool[*leader as usize] += *w * *leader_w;
                    }
                }
                let targets = if scored.len() == 0 {
                    fallback.fetch_add(1, Ordering::Relaxed);
                    vec![(compute_hash(p) as usize % count) as u32]
                } else if replication_factor == 1 {
                    let best = scored.iter().fold(scored[0], |init, new| {
                        if score_pool[*new] > score_pool[init] {
                            *new
                        } else {
                            init
                        }
                    });
                    vec![best as u32]
                } else {
                    let mut non_zero = scored
                        .iter()
                        .map(|i| (*i, score_pool[*i]))
                        .collect::<Vec<(usize, f32)>>();
                    if non_zero.len() > replication_factor {
                        non_zero
                            .select_nth_unstable_by(replication_factor, |a, b| b.1.total_cmp(&a.1));
                        non_zero.truncate(replication_factor);
                        non_zero.iter().map(|(i, _)| *i as u32).collect()
                    } else {
                        non_zero.iter().map(|(i, _)| *i as u32).collect()
                    }
                };
                for i in scored.iter() {
                    score_pool[*i] = 0.0;
                }
                scored.clear();
                targets
            },
        )
        .collect::<Vec<Vec<u32>>>();
    for (d, targets) in target_leaders.iter().enumerate() {
        for s in targets {
            members[*s as usize].push(d as u32);
        }
    }

    let fallback = fallback.load(Ordering::Relaxed);
    describe_shards(&members, vectors.len(), fallback);

    Ok((members, leader_points, fallback))
}

/// Step 2 of `shard`: builds the summary of every shard.
pub fn build_centroids(
    centroid_strategy: CentroidStrategy,
    count: usize,
    leader_points: &[u32],
    vectors: &[SparseVector],
    members: &[Vec<u32>],
) -> Arc<dyn Centroids> {
    match centroid_strategy {
        CentroidStrategy::Leaders => {
            let mut centroids = LeaderCentroids {
                centroids: Vec::with_capacity(count),
            };
            centroids.load_centroids(leader_points, vectors, members);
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
            centroids.load_centroids(leader_points, vectors, members);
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
            centroids.load_centroids(leader_points, vectors, members);
            Arc::new(centroids)
        }
    }
}

/// Prints how the documents are spread over the shards.
pub fn describe_shards(members: &[Vec<u32>], n_docs: usize, fallback: usize) {
    let mut sizes = members.iter().map(|m| m.len()).collect::<Vec<usize>>();
    sizes.sort_unstable();
    let total: usize = sizes.iter().sum();
    let empty = sizes.iter().filter(|s| **s == 0).count();
    println!(
        "Shards: {}\n\tsize min/median/max: {} / {} / {}\n\tempty shards: {}\n\tmemberships per document: {:.2}\n\tdocuments with no term in common with any leader (hashed): {} ({:.3}%)",
        sizes.len(),
        sizes.first().copied().unwrap_or(0),
        sizes.get(sizes.len() / 2).copied().unwrap_or(0),
        sizes.last().copied().unwrap_or(0),
        empty,
        total as f32 / n_docs.max(1) as f32,
        fallback,
        100.0 * fallback as f32 / n_docs.max(1) as f32
    );
}

pub fn score_shards(
    query: &SparseVector,
    shard_centroids: &InvertedIndex,
    count: usize,
) -> Vec<(u32, f32)> {
    let mut scores = vec![0.0; count];
    for (qt, qw) in query.indices.iter().zip(query.values.iter()) {
        let (idxs, weights) = shard_centroids.get(qt);
        for (leader, w) in idxs.iter().zip(weights.iter()) {
            scores[*leader as usize] += *w * *qw;
        }
    }
    let mut mapped = scores
        .iter()
        .enumerate()
        .map(|(i, s)| (i as u32, *s))
        .collect::<Vec<(u32, f32)>>();
    mapped.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    mapped
}

pub fn build_inverted_index_owned(
    vectors: &[SparseVector],
    points: &[u32],
    vocab_size: usize,
) -> InvertedIndex {
    let mut counts = vec![0; vocab_size];
    for p in points.iter() {
        let v = &vectors[*p as usize];
        for idx in v.indices.iter() {
            counts[*idx as usize] += 1;
        }
    }
    let mut offsets: Vec<usize> = vec![0; vocab_size + 1];
    for t in 0..vocab_size {
        offsets[t + 1] = offsets[t] + counts[t];
    }
    let mut next = offsets.iter().copied().collect::<Vec<usize>>();
    let mut idxs: Vec<u32> = vec![0; offsets[vocab_size]];
    let mut weights: Vec<f32> = vec![0.0; offsets[vocab_size]];
    for p in points.iter() {
        let v = &vectors[*p as usize];
        for (term, w) in v.indices.iter().zip(v.values.iter()) {
            idxs[next[*term as usize]] = *p;
            weights[next[*term as usize]] = *w;
            next[*term as usize] += 1;
        }
    }

    InvertedIndex {
        offsets,
        idxs,
        weights,
    }
}

pub trait Centroids {
    fn load_centroids(&mut self, leaders: &[u32], vectors: &[SparseVector], members: &[Vec<u32>]);
    fn get_centroids(&self) -> &[SparseVector];
}

pub struct LeaderCentroids {
    pub centroids: Vec<SparseVector>,
}

impl Centroids for LeaderCentroids {
    fn load_centroids(&mut self, leaders: &[u32], vectors: &[SparseVector], _members: &[Vec<u32>]) {
        for leader in leaders.iter() {
            self.centroids.push(vectors[*leader as usize].clone());
        }
    }

    fn get_centroids(&self) -> &[SparseVector] {
        &self.centroids
    }
}

pub struct TermSumCentroids {
    pub centroids: Vec<SparseVector>,
    pub keep_m: usize,
    pub vocab_size: usize,
    pub adapter: Option<Adapter>,
}

impl Centroids for TermSumCentroids {
    fn load_centroids(&mut self, _leaders: &[u32], vectors: &[SparseVector], members: &[Vec<u32>]) {
        self.centroids = members
            .par_iter()
            .map_init(
                || (vec![0.0; self.vocab_size], vec![]),
                |(total, scored), member| {
                    for d in member {
                        let v = &vectors[*d as usize];
                        for (t, w) in v.indices.iter().zip(v.values.iter()) {
                            if total[*t as usize] == 0.0 {
                                scored.push(*t);
                            }
                            total[*t as usize] += *w;
                        }
                    }
                    let mut nnz = scored
                        .iter()
                        .map(|i| (*i, total[*i as usize]))
                        .collect::<Vec<(u32, f32)>>();
                    if nnz.len() > self.keep_m {
                        nnz.select_nth_unstable_by(self.keep_m, |a, b| b.1.total_cmp(&a.1));
                        nnz.truncate(self.keep_m);
                    }
                    match self.adapter.as_ref().unwrap_or(&Adapter::None) {
                        Adapter::None => {}
                        Adapter::Norm => {
                            let length = nnz.iter().map(|(_, s)| (*s).powi(2)).sum::<f32>().sqrt();
                            if length > 0.0 {
                                for n in nnz.iter_mut() {
                                    n.1 /= length;
                                }
                            }
                        }
                        Adapter::Averaging => {
                            for n in nnz.iter_mut() {
                                n.1 /= member.len() as f32;
                            }
                        }
                    }
                    let svec = SparseVector::new(
                        nnz.iter().map(|(i, _)| *i).collect(),
                        nnz.iter().map(|(_, f)| *f as f32).collect(),
                    )
                    .expect("Loading this vector should never be a problem");
                    for i in scored.iter() {
                        total[*i as usize] = 0.0;
                    }
                    scored.clear();
                    svec
                },
            )
            .collect::<Vec<SparseVector>>();
    }

    fn get_centroids(&self) -> &[SparseVector] {
        &self.centroids
    }
}

pub struct BestTermCentroids {
    pub centroids: Vec<SparseVector>,
    pub keep_m: usize,
    pub vocab_size: usize,
    pub adapter: Option<Adapter>,
}

impl Centroids for BestTermCentroids {
    fn load_centroids(&mut self, _leaders: &[u32], vectors: &[SparseVector], members: &[Vec<u32>]) {
        self.centroids = members.par_iter().map_init(|| (vec![0.0_f32; self.vocab_size], vec![]), |(best, scored), member| {
            for d in member {
                let v = &vectors[*d as usize];
                for (t, w) in v.indices.iter().zip(v.values.iter()) {
                    if best[*t as usize] == 0.0 {
                        scored.push(*t);
                    }
                    best[*t as usize] = best[*t as usize].max(*w);
                }
            }
            let mut nnz =scored
                .iter()
                .map(|i| (*i, best[*i as usize]))
                .collect::<Vec<(u32, f32)>>();
            if nnz.len() > self.keep_m {
                nnz.select_nth_unstable_by(self.keep_m, |a, b| b.1.total_cmp(&a.1));
                nnz.truncate(self.keep_m);
            }
            match self.adapter.as_ref().unwrap_or(&Adapter::None) {
                Adapter::None => {}
                Adapter::Norm => {
                    let length = nnz.iter().map(|(_, s)| (*s).powi(2)).sum::<f32>().sqrt();
                    if length > 0.0 {
                        for n in nnz.iter_mut() {
                            n.1 /= length;
                        }
                    }
                }
                Adapter::Averaging => {
                    eprintln!(
                        "WARNING: Averaging is not a supported strategy with BesTerm centroids, it is ignored."
                    );
                }
            }
            let svec = SparseVector::new(
                nnz.iter().map(|(i, _)| *i as u32).collect(),
                nnz.iter().map(|(_, f)| *f as f32).collect(),
            )
            .expect("Loading this vector should never be a problem");
            best.fill(0.0);
            svec
        }).collect::<Vec<SparseVector>>();
    }

    fn get_centroids(&self) -> &[SparseVector] {
        &self.centroids
    }
}

#[derive(Clone)]
pub enum Adapter {
    None,
    Averaging,
    Norm,
}

#[derive(Clone)]
pub enum CentroidStrategy {
    Leaders,
    TermSum {
        keep_m: usize,
        vocab_size: usize,
        adapter: Option<Adapter>,
    },
    BestTerm {
        keep_m: usize,
        vocab_size: usize,
        adapter: Option<Adapter>,
    },
}

#[derive(Debug, Clone, Copy)]
pub enum ShardOrdering {
    Random,
    GreedySimilarity,
    TopTerm,
    RecursiveSplit { k: usize, min_size: usize },
}

impl FromStr for ShardOrdering {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "random" => Ok(Self::Random),
            "greedy_similarity" => Ok(Self::GreedySimilarity),
            "top_term" => Ok(Self::TopTerm),
            _ => {
                if s.starts_with("recursive_split_") {
                    let parts = s.split("_").collect::<Vec<&str>>();
                    if parts.len() != 4 {
                        return Err(format!(
                            "recursive_split requires exactly two other `_`-separated numbers, got: {s}"
                        ));
                    }
                    let k: usize = parts[2].parse().map_err(|_| {
                        format!(
                            "The element after `recursive_split_` should be a number, got: {}",
                            parts[2]
                        )
                    })?;
                    let min_size: usize = parts[3].parse().map_err(|_| {
                        format!(
                            "The element after `recursive_split_{k}_` should be a number, got: {}",
                            parts[3]
                        )
                    })?;
                    return Ok(Self::RecursiveSplit { k, min_size });
                }
                Err(format!("Unsupported shard ordering strategy: {s}"))
            }
        }
    }
}

impl Display for ShardOrdering {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::GreedySimilarity => write!(f, "greedy_similarity"),
            Self::Random => write!(f, "random"),
            Self::RecursiveSplit { k, min_size } => {
                write!(f, "recursive_split (k={k}, min_size={min_size})")
            }
            Self::TopTerm => write!(f, "top_term"),
        }
    }
}

impl Default for ShardOrdering {
    fn default() -> Self {
        Self::Random
    }
}

pub fn route_recall(
    queries: &[SparseVector],
    truth: &[Vec<u32>],
    members: &[Vec<u32>],
    centroids: Arc<dyn Centroids>,
    p_list: Vec<usize>,
    top_k: usize,
    vectors: &[SparseVector],
    seed: Option<u64>,
    shard_ordering: ShardOrdering,
    vocab_size: usize,
) {
    let mut shards_of = vec![vec![]; vectors.len()];
    for (i, m) in members.iter().enumerate() {
        for p in m {
            shards_of[*p as usize].push(i);
        }
    }
    let shard_bytes = compute_shard_bytes(centroids.clone(), members, vectors);
    let (positions, full_size) = match shard_ordering {
        ShardOrdering::Random => {
            let positions = lay_shards(
                &(0..members.len()).map(|u| u as u32).collect::<Vec<u32>>(),
                &shard_bytes,
            );
            positions
        }
        ShardOrdering::TopTerm => {
            let order = order_by_top_term(centroids.clone());
            let positions = lay_shards(&order, &shard_bytes);
            positions
        }
        ShardOrdering::RecursiveSplit { k, min_size } => {
            if seed.is_none() {
                eprintln!(
                    "Seed cannot be None if 'greedy_similarity' strategy is selected for shard ordering"
                );
                return;
            }
            let shard_ids: Vec<u32> = members.iter().enumerate().map(|(i, _)| i as u32).collect();
            let order =
                order_recursive(centroids.clone(), shard_ids, k, min_size, seed.unwrap(), 0);
            let positions = lay_shards(&order, &shard_bytes);
            positions
        }
        ShardOrdering::GreedySimilarity => {
            if seed.is_none() {
                eprintln!(
                    "Seed cannot be None if 'greedy_similarity' strategy is selected for shard ordering"
                );
                return;
            }
            let order = order_shards(centroids.clone(), seed.unwrap());
            let positions = lay_shards(&order, &shard_bytes);
            positions
        }
    };
    println!("Full expected size for shards: {full_size}");
    let shard_centroids = centroids.get_centroids();
    let shards_count = shard_centroids.len();
    let idx = build_inverted_index_owned(
        shard_centroids,
        &(0..shard_centroids.len())
            .map(|i| i as u32)
            .collect::<Vec<u32>>(),
        vocab_size,
    );
    let results = queries
        .par_iter()
        .enumerate()
        .map(|(qid, q)| {
            let order = score_shards(q, &idx, shards_count);
            let mut found: Vec<usize> = vec![0; p_list.len()];
            let mut nodes: Vec<usize> = vec![0; p_list.len()];
            let mut blocks: Vec<usize> = vec![0; p_list.len()];
            let mut requests: Vec<usize> = vec![0; p_list.len()];
            for (p_i, p) in p_list.iter().enumerate() {
                let fetched = order
                    .iter()
                    .take(*p)
                    .filter(|(_, s)| *s > 0.0)
                    .map(|(d, _)| *d)
                    .collect::<Vec<u32>>();
                for d in truth[qid].iter().take(top_k) {
                    let d_shards = &shards_of[*d as usize];
                    if fetched.iter().any(|f| d_shards.contains(&(*f as usize))) {
                        found[p_i] += 1;
                    }
                }
                for s in &fetched {
                    nodes[p_i] += members[*s as usize].len();
                }
                let mut touched = touched_blocks(&fetched, &positions, &shard_bytes);
                blocks[p_i] = touched.len();
                requests[p_i] = count_requests(&mut touched);
            }
            (found, nodes, blocks, requests)
        })
        .collect::<Vec<(Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>)>>();
    for (pi, p) in p_list.iter().enumerate() {
        let mut total_found = 0;
        let mut total_nodes = 0;
        let mut total_blocks = 0;
        let mut total_requests = 0;
        for r in &results {
            total_found += r.0[pi];
            total_nodes += r.1[pi];
            total_blocks += r.2[pi];
            total_requests += r.3[pi];
        }
        println!(
            "Fetching {} shards\nRecall@{}: {}\nTotal nodes per query: {}\nTotal blocks per query: {}\nTotal requests per query: {}",
            *p,
            top_k,
            total_found as f32 / (queries.len() * top_k) as f32,
            total_nodes as f32 / queries.len() as f32,
            total_blocks as f32 / queries.len() as f32,
            total_requests as f32 / queries.len() as f32,
        );
    }
}

pub fn order_shards(centroids: Arc<dyn Centroids>, seed: u64) -> Vec<u32> {
    let vectors = centroids.get_centroids();
    let mut all_shards = (0..vectors.len()).collect::<Vec<usize>>();
    let mut rng = StdRng::seed_from_u64(seed);
    let first = pop_random(&mut all_shards, &mut rng);
    let mut placed = Vec::with_capacity(all_shards.len());
    placed.push(first);
    while all_shards.len() > 0 {
        let last = placed.last().unwrap();
        let last_v = &vectors[*last];
        let mut max_score = f32::MIN;
        let mut current_max: Option<usize> = None;
        let mut current_max_idx: Option<usize> = None;
        for (i, other) in all_shards.iter().enumerate() {
            let other_v = &vectors[*other];
            let d = other_v.dot(last_v);
            if d > max_score {
                max_score = d;
                current_max = Some(*other);
                current_max_idx = Some(i);
            }
        }
        all_shards.remove(current_max_idx.unwrap());
        placed.push(current_max.unwrap());
    }

    placed.iter().map(|v| *v as u32).collect()
}

pub fn compute_shard_bytes(
    centroids: Arc<dyn Centroids>,
    members: &[Vec<u32>],
    vectors: &[SparseVector],
) -> Vec<usize> {
    // The summaries live in the header, not in the shard file, so they are not counted here.
    // A shard is: a 4-byte count, then for each document a 4-byte global id,
    // a 4-byte length and its terms (4 bytes id + 4 bytes value each).
    let _ = &centroids;
    let mut sizes: Vec<usize> = vec![0; members.len()];
    for (i, m) in members.iter().enumerate() {
        sizes[i] += 4;
        for v in m {
            sizes[i] += 4 + 4 + vectors[*v as usize].bytes_size();
        }
    }
    sizes
}

pub fn lay_shards(order: &[u32], shard_bytes: &[usize]) -> (Vec<usize>, usize) {
    let mut positions = vec![0; order.len()];
    let mut offset: usize = 0;

    for s in order {
        positions[*s as usize] = offset;
        offset += shard_bytes[*s as usize];
    }

    (positions, offset)
}

pub fn touched_blocks(chosen: &[u32], positions: &[usize], shard_bytes: &[usize]) -> Vec<u64> {
    let mut touched = HashSet::<u64>::new();
    for s in chosen {
        let first = positions[*s as usize] / 16384;
        let last = (positions[*s as usize] + shard_bytes[*s as usize] - 1) / 16384;
        for i in first..=last {
            touched.insert(u64::try_from(i).expect("Should convert to u64"));
        }
    }
    touched.iter().map(|u| *u).collect()
}

pub fn count_requests(touched: &mut Vec<u64>) -> usize {
    let mut requests: usize = 0;
    let mut run_len: usize = 0;
    let mut previous: Option<u64> = None;
    touched.sort();
    for t in touched {
        let start_new =
            previous.is_none() || *t != previous.unwrap() + 1 || run_len == MAX_BLOCKS_PER_REQUEST;
        if start_new {
            run_len = 0;
            requests += 1;
        }
        previous = Some(*t);
        run_len += 1;
    }
    requests
}

pub fn order_by_top_term(centroids: Arc<dyn Centroids>) -> Vec<u32> {
    let vectors = centroids.get_centroids();
    let mut top_term = vec![0; vectors.len()];
    for (i, v) in vectors.iter().enumerate() {
        let mut indices: Vec<(usize, u32)> = v
            .indices
            .iter()
            .enumerate()
            .map(|(i, idx)| (i, *idx))
            .collect();
        indices.sort_unstable_by(|a, b| v.values[b.0].total_cmp(&v.values[a.0]));
        // Empty summary: no terms, so put the shard at the end of the order.
        top_term[i] = indices.first().map(|t| t.1).unwrap_or(u32::MAX);
    }
    let mut with_ids = top_term
        .iter()
        .enumerate()
        .map(|(i, val)| (i as u32, *val))
        .collect::<Vec<(u32, u32)>>();
    with_ids.sort_unstable_by(|a, b| a.1.cmp(&b.1));
    with_ids.iter().map(|(i, _)| *i).collect()
}

pub fn order_recursive(
    centroids: Arc<dyn Centroids>,
    shard_ids: Vec<u32>,
    k: usize,
    min_size: usize,
    seed: u64,
    depth: u64,
) -> Vec<u32> {
    let vectors = centroids.get_centroids();
    if shard_ids.len() < min_size {
        return shard_ids;
    }
    let mut rng = StdRng::seed_from_u64(seed + depth);
    let anchors = random_sample(&shard_ids, k, &mut rng);
    let mut groups: Vec<Vec<u32>> = vec![vec![]; k];
    for s in shard_ids.iter() {
        let mut scores = vec![f32::NEG_INFINITY; anchors.len()];
        let mut is_anchor = false;
        for (i, a) in anchors.iter().enumerate() {
            if *a != *s {
                scores[i] = vectors[*s as usize].dot(&vectors[*a as usize]);
            } else {
                groups[i].push(*s);
                is_anchor = true;
                break;
            }
        }
        if !is_anchor {
            let best_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let tied: Vec<usize> = scores
                .iter()
                .enumerate()
                .filter(|(_, v)| **v == best_score)
                .map(|(i, _)| i)
                .collect();
            let best = tied[rng.random_range::<usize, _>(..tied.len())];
            groups[best].push(*s);
        }
    }
    if groups.iter().any(|g| g.len() == shard_ids.len()) {
        return shard_ids;
    }
    let mut results: Vec<u32> = vec![];
    for g in groups {
        results.extend(order_recursive(
            centroids.clone(),
            g,
            k,
            min_size,
            seed,
            depth + 1,
        ));
    }

    results
}

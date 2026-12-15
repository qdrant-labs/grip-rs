use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use rand::{SeedableRng, rngs::StdRng};
use rayon::iter::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};

use crate::{
    SparseVector,
    util::{build_inverted_index, compute_hash, pop_random, random_sample},
};

pub fn shard(
    vectors: &[SparseVector],
    count: usize,
    replication_factor: usize,
    centroid_strategy: CentroidStrategy,
    seed: u64,
) -> Result<(Vec<Vec<u32>>, Arc<dyn Centroids>), String> {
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
    let leader_index = build_inverted_index(&leaders, &leader_ids);
    let mut members = vec![vec![]; count];
    let fallback = AtomicUsize::new(0);
    let target_leaders = points
        .par_iter()
        .map_init(
            || vec![0.0; count],
            |score_pool, p| {
                let mut scored = false;
                let v = &vectors[*p as usize];
                for (term, w) in v.indices.iter().zip(v.values.iter()) {
                    let ls = leader_index.get(term);
                    if let Some(postings) = ls {
                        for (leader, leader_w) in postings {
                            score_pool[*leader as usize] += *w * *leader_w;
                            scored = true;
                        }
                    }
                }
                let targets = if !scored {
                    fallback.fetch_add(1, Ordering::Relaxed);
                    vec![(compute_hash(p) as usize % count) as u32]
                } else {
                    let mut non_zero = score_pool
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| **s > 0.0)
                        .map(|(i, s)| (i, *s))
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
                score_pool.fill(0.0);
                targets
            },
        )
        .collect::<Vec<Vec<u32>>>();
    for (d, targets) in target_leaders.iter().enumerate() {
        for s in targets {
            members[*s as usize].push(d as u32);
        }
    }

    describe_shards(&members, vectors.len(), fallback.load(Ordering::Relaxed));

    let c: Arc<dyn Centroids> = match centroid_strategy {
        CentroidStrategy::Leaders => {
            let mut centroids = LeaderCentroids {
                centroids: Vec::with_capacity(count),
            };
            centroids.load_centroids(&leader_points, vectors, &members);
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
            centroids.load_centroids(&leader_points, vectors, &members);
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
            centroids.load_centroids(&leader_points, vectors, &members);
            Arc::new(centroids)
        }
    };

    Ok((members, c))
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
    shard_centroids: &HashMap<u32, Vec<(u32, f32)>>,
    count: usize,
) -> Vec<(u32, f32)> {
    let mut scores = vec![0.0; count];
    for (qt, qw) in query.indices.iter().zip(query.values.iter()) {
        let ls = shard_centroids.get(qt);
        if let Some(postings) = ls {
            for (leader, w) in postings {
                scores[*leader as usize] += *w * *qw;
            }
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
) -> HashMap<u32, Vec<(u32, f32)>> {
    let mut postings: HashMap<u32, Vec<(u32, f32)>> = HashMap::new();

    for (i, v) in points.iter().zip(vectors) {
        for (term, value) in v.indices.iter().zip(v.values.iter()) {
            postings
                .entry(*term)
                .and_modify(|e| e.push((*i, *value)))
                .or_insert(vec![(*i, *value)]);
        }
    }

    postings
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
        let mut total: Vec<f32> = vec![0.0; self.vocab_size];
        for member in members {
            for d in member {
                let v = &vectors[*d as usize];
                for (t, w) in v.indices.iter().zip(v.values.iter()) {
                    total[*t as usize] += *w;
                }
            }
            let mut nnz = total
                .iter()
                .enumerate()
                .filter(|(_, t)| **t > 0.0)
                .map(|(i, t)| (i, *t))
                .collect::<Vec<(usize, f32)>>();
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
            let vec = SparseVector::new(
                nnz.iter().map(|(i, _)| *i as u32).collect(),
                nnz.iter().map(|(_, f)| *f as f32).collect(),
            )
            .expect("Loading this vector should never be a problem");
            self.centroids.push(vec);
            total.fill(0.0);
        }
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
        let mut best: Vec<f32> = vec![0.0; self.vocab_size];
        for member in members {
            for d in member {
                let v = &vectors[*d as usize];
                for (t, w) in v.indices.iter().zip(v.values.iter()) {
                    best[*t as usize] = best[*t as usize].max(*w);
                }
            }
            let mut nnz = best
                .iter()
                .enumerate()
                .filter(|(_, t)| **t > 0.0)
                .map(|(i, t)| (i, *t))
                .collect::<Vec<(usize, f32)>>();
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
            let vec = SparseVector::new(
                nnz.iter().map(|(i, _)| *i as u32).collect(),
                nnz.iter().map(|(_, f)| *f as f32).collect(),
            )
            .expect("Loading this vector should never be a problem");
            self.centroids.push(vec);
            best.fill(0.0);
        }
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

pub fn route_recall(
    queries: &[SparseVector],
    truth: &[Vec<u32>],
    members: &[Vec<u32>],
    centroids: Arc<dyn Centroids>,
    p_list: Vec<usize>,
    top_k: usize,
    vectors: &[SparseVector],
) {
    let mut shards_of = vec![vec![]; vectors.len()];
    for (i, m) in members.iter().enumerate() {
        for p in m {
            shards_of[*p as usize].push(i);
        }
    }
    let shard_centroids = centroids.get_centroids();
    let shards_count = shard_centroids.len();
    let idx = build_inverted_index_owned(
        shard_centroids,
        &(0..shard_centroids.len())
            .map(|i| i as u32)
            .collect::<Vec<u32>>(),
    );
    let results = queries
        .par_iter()
        .enumerate()
        .map(|(qid, q)| {
            let order = score_shards(q, &idx, shards_count);
            let mut found: Vec<usize> = vec![0; p_list.len()];
            let mut nodes: Vec<usize> = vec![0; p_list.len()];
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
            }
            (found, nodes)
        })
        .collect::<Vec<(Vec<usize>, Vec<usize>)>>();
    for (pi, p) in p_list.iter().enumerate() {
        let mut total_found = 0;
        let mut total_nodes = 0;
        for r in &results {
            total_found += r.0[pi];
            total_nodes += r.1[pi];
        }
        println!(
            "Fetching {} shards\nRecall@{}: {}\nTotal nodes per query: {}",
            *p,
            top_k,
            total_found as f32 / (queries.len() * top_k) as f32,
            total_nodes as f32 / queries.len() as f32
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

    all_shards.iter().map(|v| *v as u32).collect()
}

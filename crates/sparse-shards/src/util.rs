//! Small helpers, copied from `grip-rs` so that this crate does not depend on its graph code.

use std::hash::{DefaultHasher, Hash, Hasher};

use grip_rs::SparseVector;
use rand::prelude::*;

pub fn random_sample<T: Clone, R: Rng + ?Sized>(
    pool: &[T],
    size: usize,
    mut rng: &mut R,
) -> Vec<T> {
    let sampled = pool
        .choose_iter(&mut rng)
        .unwrap()
        .take(size)
        .map(|t| t.clone())
        .collect::<Vec<T>>();
    sampled
}

pub struct InvertedIndex {
    pub offsets: Vec<usize>,
    pub idxs: Vec<u32>,
    pub weights: Vec<f32>,
}

impl InvertedIndex {
    pub fn get(&self, term: &u32) -> (&[u32], &[f32]) {
        let start = self.offsets[*term as usize];
        let end = self.offsets[(*term + 1) as usize];
        (&self.idxs[start..end], &self.weights[start..end])
    }
}

pub trait Indexable {
    fn iter_indices(&self) -> impl Iterator<Item = &u32> + '_;
    fn iter_pairs(&self) -> impl Iterator<Item = (&u32, &f32)> + '_;
}

impl Indexable for &SparseVector {
    fn iter_indices(&self) -> impl Iterator<Item = &u32> + '_ {
        self.indices.iter()
    }

    fn iter_pairs(&self) -> impl Iterator<Item = (&u32, &f32)> + '_ {
        self.indices.iter().zip(self.values.iter())
    }
}

impl Indexable for SparseVector {
    fn iter_indices(&self) -> impl Iterator<Item = &u32> + '_ {
        self.indices.iter()
    }

    fn iter_pairs(&self) -> impl Iterator<Item = (&u32, &f32)> + '_ {
        self.indices.iter().zip(self.values.iter())
    }
}

pub type IndexValuePairs = Vec<(u32, f32)>;
pub type IndexValueSlice = [(u32, f32)];

impl Indexable for &IndexValuePairs {
    fn iter_indices(&self) -> impl Iterator<Item = &u32> + '_ {
        self.iter().map(|i| &i.0)
    }

    fn iter_pairs(&self) -> impl Iterator<Item = (&u32, &f32)> + '_ {
        self.iter().map(|i| (&i.0, &i.1))
    }
}

impl Indexable for IndexValuePairs {
    fn iter_indices(&self) -> impl Iterator<Item = &u32> + '_ {
        self.iter().map(|i| &i.0)
    }

    fn iter_pairs(&self) -> impl Iterator<Item = (&u32, &f32)> + '_ {
        self.iter().map(|i| (&i.0, &i.1))
    }
}

impl Indexable for &IndexValueSlice {
    fn iter_indices(&self) -> impl Iterator<Item = &u32> + '_ {
        self.iter().map(|i| &i.0)
    }

    fn iter_pairs(&self) -> impl Iterator<Item = (&u32, &f32)> + '_ {
        self.iter().map(|i| (&i.0, &i.1))
    }
}

pub trait DynIndexable {
    fn dyn_indices(&self) -> Box<dyn Iterator<Item = &u32> + '_>;
    fn dyn_pairs(&self) -> Box<dyn Iterator<Item = (&u32, &f32)> + '_>;
}

impl<T: Indexable> DynIndexable for T {
    fn dyn_indices(&self) -> Box<dyn Iterator<Item = &u32> + '_> {
        Box::new(self.iter_indices())
    }

    fn dyn_pairs(&self) -> Box<dyn Iterator<Item = (&u32, &f32)> + '_> {
        Box::new(self.iter_pairs())
    }
}

pub fn build_inverted_index<T: Indexable>(
    vectors: &[T],
    points: &[u32],
    vocab_size: usize,
) -> InvertedIndex {
    let mut counts = vec![0; vocab_size];
    for p in points.iter() {
        let v = &vectors[*p as usize];
        for idx in v.iter_indices() {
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
        for (term, w) in v.iter_pairs() {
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

pub fn compute_hash<T: Hash>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

pub fn pop_random<T, R: Rng + ?Sized>(pool: &mut Vec<T>, rng: &mut R) -> T {
    let idx = rng.random_range::<usize, _>(..pool.len());
    pool.remove(idx)
}

pub fn prune_vector<'a>(
    indices: &'a [u32],
    values: &'a [f32],
    n_dims: usize,
    scratch: &'a mut Vec<(u32, f32)>,
) -> &'a [(u32, f32)] {
    scratch.clear();
    scratch.extend(indices.iter().copied().zip(values.iter().copied()));
    if n_dims > 0 && n_dims < scratch.len() {
        scratch.select_nth_unstable_by(n_dims, |a, b| b.1.total_cmp(&a.1));
        scratch.truncate(n_dims);
    }
    scratch
}

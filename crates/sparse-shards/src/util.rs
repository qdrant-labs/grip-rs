//! Small helpers, copied from `grip-rs` so that this crate does not depend on its graph code.

use std::{
    collections::HashMap,
    hash::{DefaultHasher, Hash, Hasher},
};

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

pub fn build_inverted_index(
    vectors: &[&SparseVector],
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

pub fn compute_hash<T: Hash>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

pub fn pop_random<T, R: Rng + ?Sized>(pool: &mut Vec<T>, rng: &mut R) -> T {
    let idx = rng.random_range::<usize, _>(..pool.len());
    pool.remove(idx)
}

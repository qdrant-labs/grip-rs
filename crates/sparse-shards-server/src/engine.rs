//! Answers queries: rank the shards with the summaries, get their blocks, score the documents.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use bytes::Bytes;
use grip_rs::SparseVector;
use serde::Serialize;
use sparse_shards::format::{Header, for_each_doc};
use sparse_shards::shards::{choose_scores, score_shards};
use sparse_shards::util::{InvertedIndex, build_inverted_index};

use crate::fetch::{FetchReport, Fetcher};

/// How many shards a query fetches.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Selection {
    /// The best `P` shards.
    Fixed(usize),
    /// Shards scoring at least `alpha` times the best score: at least `p_min`, at most `p_max`.
    ByScore {
        alpha: f32,
        p_min: usize,
        p_max: usize,
    },
}

impl Selection {
    fn p_max(&self) -> usize {
        match self {
            Selection::Fixed(p) => *p,
            Selection::ByScore { p_max, .. } => *p_max,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Hit {
    pub id: u32,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchStats {
    pub shards_selected: usize,
    pub documents_scored: usize,
    pub route_ms: f64,
    pub fetch_ms: f64,
    pub score_ms: f64,
    pub total_ms: f64,
    #[serde(flatten)]
    pub fetch: FetchReport,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchOutput {
    pub hits: Vec<Hit>,
    pub stats: SearchStats,
}

struct Scratch {
    scores: Vec<f32>,
    touched: Vec<u32>,
}

pub struct Engine {
    header: Arc<Header>,
    index: Arc<InvertedIndex>,
    fetcher: Arc<Fetcher>,
    default_selection: Selection,
    scratch: Arc<Mutex<Vec<Scratch>>>,
    queries: std::sync::atomic::AtomicU64,
}

impl Engine {
    pub fn new(header: Header, fetcher: Arc<Fetcher>, default_selection: Selection) -> Self {
        let ids: Vec<u32> = (0..header.n_shards() as u32).collect();
        let index = build_inverted_index(&header.summaries, &ids, header.vocab_size as usize);
        Self {
            header: Arc::new(header),
            index: Arc::new(index),
            fetcher,
            default_selection,
            scratch: Arc::new(Mutex::new(Vec::new())),
            queries: Default::default(),
        }
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn fetcher(&self) -> &Arc<Fetcher> {
        &self.fetcher
    }

    pub fn default_selection(&self) -> Selection {
        self.default_selection
    }

    pub fn queries_served(&self) -> u64 {
        self.queries.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub async fn search(
        self: &Arc<Self>,
        query: SparseVector,
        top_k: usize,
        selection: Option<Selection>,
    ) -> Result<SearchOutput, String> {
        let start = Instant::now();
        let selection = selection.unwrap_or(self.default_selection);
        let n_shards = self.header.n_shards();
        let query = Arc::new(query);

        // 1. Rank the shards with the summaries.
        let me = self.clone();
        let q = query.clone();
        let selected: Vec<u32> = tokio::task::spawn_blocking(move || {
            let mut scratch = me.scratch.lock().unwrap().pop().unwrap_or_else(|| Scratch {
                scores: vec![0.0; n_shards],
                touched: Vec::new(),
            });
            let order = score_shards(
                &*q,
                &me.index,
                &mut scratch.touched,
                &mut scratch.scores,
                selection.p_max(),
            );
            me.scratch.lock().unwrap().push(scratch);
            match selection {
                Selection::Fixed(p) => order
                    .iter()
                    .take(p)
                    .filter(|(_, s)| *s > 0.0)
                    .map(|(id, _)| *id)
                    .collect(),
                Selection::ByScore {
                    alpha,
                    p_min,
                    p_max,
                } => choose_scores(&order, alpha, p_min, p_max),
            }
        })
        .await
        .map_err(|e| format!("routing task failed: {e}"))?;
        let route_ms = start.elapsed().as_secs_f64() * 1e3;

        // 2. Find the blocks these shards cover, and get them.
        let bs = self.header.block_size as u64;
        let mut needed: Vec<u64> = Vec::new();
        for s in &selected {
            let e = self.header.directory[*s as usize];
            let first = e.offset / bs;
            let last = (e.offset + e.len as u64 - 1) / bs;
            needed.extend(first..=last);
        }
        needed.sort_unstable();
        needed.dedup();
        let t = Instant::now();
        let (blocks, fetch) = self.fetcher.get_blocks(needed).await?;
        let fetch_ms = t.elapsed().as_secs_f64() * 1e3;

        // 3. Score the documents of the shards exactly.
        let t = Instant::now();
        let me = self.clone();
        let sel = selected.clone();
        let (hits, documents_scored) = tokio::task::spawn_blocking(move || {
            score_documents(&me.header, &blocks, &sel, &query, top_k)
        })
        .await
        .map_err(|e| format!("scoring task failed: {e}"))??;
        let score_ms = t.elapsed().as_secs_f64() * 1e3;

        self.queries
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(SearchOutput {
            hits,
            stats: SearchStats {
                shards_selected: selected.len(),
                documents_scored,
                route_ms,
                fetch_ms,
                score_ms,
                total_ms: start.elapsed().as_secs_f64() * 1e3,
                fetch,
            },
        })
    }
}

/// Scores every document of `shards` and returns the best `top_k`. A document that sits in
/// several shards (replicas) is returned once.
fn score_documents(
    header: &Header,
    blocks: &HashMap<u64, Bytes>,
    shards: &[u32],
    query: &SparseVector,
    top_k: usize,
) -> Result<(Vec<Hit>, usize), String> {
    let bs = header.block_size as u64;
    let mut scored: Vec<(f32, u32)> = Vec::new();
    let mut joined: Vec<u8> = Vec::new();
    for s in shards {
        let e = header.directory[*s as usize];
        let (start, end) = (e.offset, e.offset + e.len as u64);
        let (first, last) = (start / bs, (end - 1) / bs);
        let block = |b: u64| -> Result<&Bytes, String> {
            blocks
                .get(&b)
                .ok_or_else(|| format!("block {b} was not fetched"))
        };
        let bytes: &[u8] = if first == last {
            let data = block(first)?;
            let from = (start - first * bs) as usize;
            data.get(from..from + e.len as usize)
                .ok_or("a block is shorter than expected")?
        } else {
            joined.clear();
            for b in first..=last {
                let data = block(b)?;
                let from = if b == first {
                    (start - b * bs) as usize
                } else {
                    0
                };
                let to = if b == last {
                    (end - b * bs) as usize
                } else {
                    data.len()
                };
                joined.extend_from_slice(
                    data.get(from..to)
                        .ok_or("a block is shorter than expected")?,
                );
            }
            &joined
        };
        for_each_doc(bytes, |d| scored.push((d.dot(query), d.id)))?;
    }
    let n = scored.len();
    scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut seen = std::collections::HashSet::new();
    let hits = scored
        .into_iter()
        .filter(|(_, id)| seen.insert(*id))
        .take(top_k)
        .map(|(score, id)| Hit { id, score })
        .collect();
    Ok((hits, n))
}

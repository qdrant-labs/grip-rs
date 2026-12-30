//! End to end: pack a small random index, serve it from a local folder that stands in for
//! object storage, and check the answers, the cache and the reads.

use std::path::Path;
use std::sync::Arc;

use grip_rs::SparseVector;
use sparse_shards::pack::{PackConfig, pack};
use sparse_shards::shards::{Adapter, CentroidStrategy, RefinementStrategy, ShardOrdering};
use sparse_shards::two_stage_build::AssignmentMode;
use sparse_shards_server::engine::{Engine, Selection};
use sparse_shards_server::store::open_store;
use sparse_shards_server::{ServerConfig, start};

const VOCAB: usize = 400;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// Random documents where some terms are much more common than others.
fn random_vectors(n: usize, terms: usize, seed: u64) -> Vec<SparseVector> {
    let mut rng = Lcg(seed);
    (0..n)
        .map(|_| {
            let mut idx: Vec<u32> = (0..terms)
                .map(|_| {
                    let a = rng.next() % VOCAB as u64;
                    let b = rng.next() % VOCAB as u64;
                    a.min(b) as u32
                })
                .collect();
            idx.sort_unstable();
            idx.dedup();
            let values = idx
                .iter()
                .map(|_| 0.1 + (rng.next() % 1000) as f32 / 1000.0)
                .collect();
            SparseVector::new(idx, values).unwrap()
        })
        .collect()
}

fn build_index(dir: &Path, docs: &[SparseVector], shards: usize) {
    build_index_refined(
        dir,
        docs,
        shards,
        AssignmentMode::Plain,
        RefinementStrategy::None,
        1,
        None,
    );
}

fn build_index_refined(
    dir: &Path,
    docs: &[SparseVector],
    shards: usize,
    assignment: AssignmentMode,
    refine: RefinementStrategy,
    refine_passes: usize,
    copy_budget: Option<f32>,
) {
    pack(
        docs,
        &PackConfig {
            shard_count: shards,
            replicas: 1,
            prune_n: 0,
            seed: 7,
            vocab_size: VOCAB,
            // Keep every term in the summaries, so a shard scores above zero whenever one of
            // its documents shares a term with the query.
            strategy: CentroidStrategy::TermSum {
                keep_m: VOCAB,
                vocab_size: VOCAB,
                adapter: Some(Adapter::Averaging),
            },
            ordering: ShardOrdering::TopTerm,
            assignment_cache: None,
            assignment,
            refine,
            refine_passes,
            copy_budget,
            out_dir: dir.to_path_buf(),
        },
    )
    .unwrap();
}

fn exact(docs: &[SparseVector], q: &SparseVector, k: usize) -> Vec<(u32, f32)> {
    let mut all: Vec<(f32, u32)> = docs
        .iter()
        .enumerate()
        .map(|(i, d)| (q.dot(d), i as u32))
        .collect();
    all.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    all.into_iter()
        .filter(|(s, _)| *s > 0.0)
        .take(k)
        .map(|(s, i)| (i, s))
        .collect()
}

async fn serve(
    index: &Path,
    cache: &Path,
    mb: u64,
    latency_ms: u64,
    sel: Selection,
) -> Arc<Engine> {
    let store = open_store(index.to_str().unwrap()).unwrap();
    start(
        store,
        &ServerConfig {
            cache_dir: cache.to_path_buf(),
            max_shards_mb: mb,
            max_in_flight: 256,
            max_blocks_per_request: 64,
            simulate_latency_ms: latency_ms,
            default_selection: sel,
        },
    )
    .await
    .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn fetching_every_shard_gives_the_exact_answer() {
    let docs = random_vectors(3000, 25, 1);
    let queries = random_vectors(20, 8, 2);
    let (index, cache) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    build_index(index.path(), &docs, 150);
    let engine = serve(index.path(), cache.path(), 64, 0, Selection::Fixed(150)).await;
    // the header was saved on the server disk
    assert!(cache.path().join("headers.bin").exists());
    for q in queries {
        let want = exact(&docs, &q, 10);
        let got = engine.search(q, 10, None).await.unwrap();
        let got: Vec<(u32, f32)> = got.hits.iter().map(|h| (h.id, h.score)).collect();
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert!((g.1 - w.1).abs() < 1e-4, "score {g:?} vs {w:?}");
        }
        assert_eq!(
            got.iter().map(|g| g.0).collect::<Vec<_>>(),
            want.iter().map(|w| w.0).collect::<Vec<_>>()
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_refined_index_with_copies_is_still_exact() {
    // Refinement moves documents and the copy step puts some documents in two shards.
    // Fetching every shard must still give the exact answer, with no document twice.
    let docs = random_vectors(3000, 25, 11);
    let queries = random_vectors(20, 8, 12);
    let (index, cache) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    build_index_refined(
        index.path(),
        &docs,
        150,
        AssignmentMode::Plain,
        RefinementStrategy::Reassign {
            p_max: 8,
            max_size: 60,
            margin: 0.05,
            prune_n: 0,
        },
        2,
        Some(0.1),
    );
    let engine = serve(index.path(), cache.path(), 64, 0, Selection::Fixed(150)).await;
    for q in queries {
        let want = exact(&docs, &q, 10);
        let got = engine.search(q, 10, None).await.unwrap();
        let ids: Vec<u32> = got.hits.iter().map(|h| h.id).collect();
        let mut unique = ids.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(
            unique.len(),
            ids.len(),
            "a copied document appeared twice: {ids:?}"
        );
        assert_eq!(ids, want.iter().map(|w| w.0).collect::<Vec<_>>());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_two_stage_assignment_is_still_exact() {
    // Every document must land in some shard, so fetching every shard gives the exact answer.
    let docs = random_vectors(3000, 25, 13);
    let queries = random_vectors(20, 8, 14);
    let (index, cache) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    build_index_refined(
        index.path(),
        &docs,
        150,
        AssignmentMode::TwoStage {
            group_fraction: 0.1,
            top_groups: 2,
            oversampling: 3,
            group_keep_m: 16,
        },
        RefinementStrategy::None,
        1,
        None,
    );
    let engine = serve(index.path(), cache.path(), 64, 0, Selection::Fixed(150)).await;
    for q in queries {
        let want = exact(&docs, &q, 10);
        let got = engine.search(q, 10, None).await.unwrap();
        let ids: Vec<u32> = got.hits.iter().map(|h| h.id).collect();
        assert_eq!(ids, want.iter().map(|w| w.0).collect::<Vec<_>>());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn second_query_is_served_from_the_cache() {
    let docs = random_vectors(3000, 25, 3);
    let q = random_vectors(1, 8, 4).remove(0);
    let (index, cache) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    build_index(index.path(), &docs, 150);
    let engine = serve(index.path(), cache.path(), 64, 0, Selection::Fixed(40)).await;

    let first = engine.search(q.clone(), 10, None).await.unwrap();
    assert!(first.stats.fetch.requests > 0);
    assert_eq!(first.stats.fetch.blocks_from_cache, 0);
    let second = engine.search(q, 10, None).await.unwrap();
    assert_eq!(second.stats.fetch.requests, 0);
    assert_eq!(
        second.stats.fetch.blocks_from_cache,
        second.stats.fetch.blocks_needed
    );
    assert_eq!(
        first.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
        second.hits.iter().map(|h| h.id).collect::<Vec<_>>()
    );
    let totals = engine.fetcher().totals();
    assert_eq!(totals.requests as usize, first.stats.fetch.requests);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_small_cache_evicts_and_stays_correct() {
    // about 6 MB of shards, a cache of 1 MB
    let docs = random_vectors(20000, 40, 5);
    let queries = random_vectors(30, 8, 6);
    let (index, cache) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    build_index(index.path(), &docs, 1000);
    let small = serve(index.path(), cache.path(), 1, 0, Selection::Fixed(300)).await;
    let big_cache = tempfile::tempdir().unwrap();
    let big = serve(
        index.path(),
        big_cache.path(),
        256,
        0,
        Selection::Fixed(300),
    )
    .await;
    for q in queries {
        let a = small.search(q.clone(), 10, None).await.unwrap();
        let b = big.search(q, 10, None).await.unwrap();
        assert_eq!(
            a.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
            b.hits.iter().map(|h| h.id).collect::<Vec<_>>(),
            "the cache size must not change the answer"
        );
    }
    let stats = small.fetcher().cache_stats();
    assert!(
        stats.evictions > 0,
        "a 1 MB cache must have evicted: {stats:?}"
    );
    assert!(stats.used_blocks <= stats.capacity_blocks);
    assert_eq!(stats.capacity_blocks, 64);
    assert_eq!(big.fetcher().cache_stats().evictions, 0);
    let cache_file = std::fs::metadata(cache.path().join("shards.cache"))
        .unwrap()
        .len();
    assert_eq!(
        cache_file,
        1024 * 1024,
        "the cache file never grows past the limit"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn concurrent_queries_share_the_reads() {
    let docs = random_vectors(3000, 25, 7);
    let q = random_vectors(1, 8, 8).remove(0);
    let (index, cache) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    build_index(index.path(), &docs, 150);
    // every read takes 50 ms, so the six queries overlap
    let engine = serve(index.path(), cache.path(), 64, 50, Selection::Fixed(60)).await;

    let alone = {
        let other = tempfile::tempdir().unwrap();
        let e = serve(index.path(), other.path(), 64, 0, Selection::Fixed(60)).await;
        e.search(q.clone(), 10, None)
            .await
            .unwrap()
            .stats
            .fetch
            .requests
    };
    let mut tasks = Vec::new();
    for _ in 0..6 {
        let (e, q) = (engine.clone(), q.clone());
        tasks.push(tokio::spawn(
            async move { e.search(q, 10, None).await.unwrap() },
        ));
    }
    let mut piggybacked = 0;
    let mut ids = None;
    for t in tasks {
        let out = t.await.unwrap();
        piggybacked += out.stats.fetch.blocks_piggybacked;
        let these: Vec<u32> = out.hits.iter().map(|h| h.id).collect();
        assert_eq!(*ids.get_or_insert(these.clone()), these);
    }
    assert!(
        piggybacked > 0,
        "queries that overlap in time must share reads"
    );
    assert_eq!(
        engine.fetcher().totals().requests as usize,
        alone,
        "one query's worth of requests"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn latency_applies_per_wave_not_per_request() {
    let docs = random_vectors(3000, 25, 9);
    let q = random_vectors(1, 8, 10).remove(0);
    let (index, cache) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    build_index(index.path(), &docs, 150);
    // at most 2 blocks a request, so that one query needs many requests
    let store = open_store(index.path().to_str().unwrap()).unwrap();
    let engine = start(
        store,
        &ServerConfig {
            cache_dir: cache.path().to_path_buf(),
            max_shards_mb: 64,
            max_in_flight: 256,
            max_blocks_per_request: 2,
            simulate_latency_ms: 100,
            default_selection: Selection::Fixed(100),
        },
    )
    .await
    .unwrap();
    let out = engine.search(q, 10, None).await.unwrap();
    assert!(out.stats.fetch.requests > 3);
    assert_eq!(out.stats.fetch.waves, 1);
    // all requests of one wave run in parallel: about one latency, not one per request
    assert!(
        out.stats.fetch_ms < 100.0 * 3.0,
        "fetch took {} ms",
        out.stats.fetch_ms
    );
    assert!(out.stats.fetch_ms >= 100.0);
}

#[tokio::test(flavor = "multi_thread")]
async fn selection_by_score_runs() {
    let docs = random_vectors(3000, 25, 11);
    let q = random_vectors(1, 8, 12).remove(0);
    let (index, cache) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    build_index(index.path(), &docs, 150);
    let sel = Selection::ByScore {
        alpha: 0.3,
        p_min: 10,
        p_max: 60,
    };
    let engine = serve(index.path(), cache.path(), 64, 0, sel).await;
    let out = engine.search(q.clone(), 10, None).await.unwrap();
    assert!((10..=60).contains(&out.stats.shards_selected));
    let fixed = engine
        .search(q, 10, Some(Selection::Fixed(5)))
        .await
        .unwrap();
    assert_eq!(fixed.stats.shards_selected, 5);
}

#[tokio::test(flavor = "multi_thread")]
async fn files_that_do_not_belong_together_are_refused() {
    let docs = random_vectors(500, 20, 13);
    let (index, cache) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    build_index(index.path(), &docs, 30);
    let shards = index.path().join("shards.bin");
    let len = std::fs::metadata(&shards).unwrap().len();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&shards)
        .unwrap()
        .set_len(len - 10)
        .unwrap();
    let store = open_store(index.path().to_str().unwrap()).unwrap();
    let cfg = ServerConfig {
        cache_dir: cache.path().to_path_buf(),
        max_shards_mb: 1,
        max_in_flight: 256,
        max_blocks_per_request: 64,
        simulate_latency_ms: 0,
        default_selection: Selection::Fixed(10),
    };
    let err = start(store, &cfg).await.err().expect("must fail");
    assert!(err.contains("do not belong together"), "{err}");
}

#[actix_web::test]
async fn http_search_and_stats() {
    use actix_web::{App, test, web};
    let docs = random_vectors(1000, 20, 14);
    let (index, cache) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    build_index(index.path(), &docs, 60);
    let engine = serve(index.path(), cache.path(), 64, 0, Selection::Fixed(60)).await;
    let app = test::init_service(
        App::new()
            .app_data(web::Data::new(engine))
            .configure(sparse_shards_server::http::configure),
    )
    .await;

    let q = random_vectors(1, 8, 15).remove(0);
    let body = serde_json::json!({"indices": q.indices, "values": q.values, "top_k": 5});
    let resp = test::call_service(
        &app,
        test::TestRequest::post()
            .uri("/search")
            .set_json(&body)
            .to_request(),
    )
    .await;
    assert_eq!(resp.status(), 200);
    let v: serde_json::Value = test::read_body_json(resp).await;
    assert_eq!(v["hits"].as_array().unwrap().len(), 5);
    assert!(v["stats"]["requests"].as_u64().unwrap() > 0);
    let want = exact(&docs, &q, 5);
    assert_eq!(v["hits"][0]["id"].as_u64().unwrap() as u32, want[0].0);

    // a term outside the vocabulary, mixed modes and a bad top_k are refused
    for bad in [
        serde_json::json!({"indices": [VOCAB], "values": [1.0]}),
        serde_json::json!({"indices": [1], "values": [1.0], "p": 5, "alpha": 0.5}),
        serde_json::json!({"indices": [1], "values": [1.0], "top_k": 0}),
        serde_json::json!({"indices": [1, 2], "values": [1.0]}),
    ] {
        let resp = test::call_service(
            &app,
            test::TestRequest::post()
                .uri("/search")
                .set_json(&bad)
                .to_request(),
        )
        .await;
        assert_eq!(resp.status(), 400, "{bad}");
    }

    let resp = test::call_service(&app, test::TestRequest::get().uri("/stats").to_request()).await;
    let v: serde_json::Value = test::read_body_json(resp).await;
    assert_eq!(v["queries"], 1);
    assert_eq!(v["shards"], 60);
    let resp = test::call_service(&app, test::TestRequest::get().uri("/health").to_request()).await;
    assert_eq!(resp.status(), 200);
}

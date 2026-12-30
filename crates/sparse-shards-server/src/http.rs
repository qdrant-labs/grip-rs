//! The HTTP API.
//!
//! - `POST /search`  `{"indices": [...], "values": [...], "top_k": 10}`, plus optionally
//!   `"p": 256` (fixed P) or `"alpha": 0.3, "p_min": 256, "p_max": 1024` (select by score).
//! - `GET /stats`    totals since startup: cache, reads from object storage, queries.
//! - `GET /health`

use std::sync::Arc;

use actix_web::{HttpResponse, Responder, get, post, web};
use grip_rs::SparseVector;
use serde::{Deserialize, Serialize};

use crate::cache::CacheStats;
use crate::engine::{Engine, Selection};
use crate::fetch::FetchTotals;

#[derive(Deserialize)]
pub struct SearchRequest {
    pub indices: Vec<u32>,
    pub values: Vec<f32>,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    pub p: Option<usize>,
    pub alpha: Option<f32>,
    pub p_min: Option<usize>,
    pub p_max: Option<usize>,
}

fn default_top_k() -> usize {
    10
}

const MAX_TOP_K: usize = 1000;

#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

fn bad_request(msg: impl Into<String>) -> HttpResponse {
    HttpResponse::BadRequest().json(ErrorBody { error: msg.into() })
}

impl SearchRequest {
    fn selection(&self, default: Selection) -> Result<Option<Selection>, String> {
        match (self.p, self.alpha, self.p_min, self.p_max) {
            (None, None, None, None) => Ok(None),
            (Some(p), None, None, None) => {
                if p == 0 {
                    return Err("p must be at least 1".into());
                }
                Ok(Some(Selection::Fixed(p)))
            }
            (None, alpha, p_min, p_max) => {
                // Missing values come from the server default, if that is a score rule.
                let (da, dmin, dmax) = match default {
                    Selection::ByScore {
                        alpha,
                        p_min,
                        p_max,
                    } => (Some(alpha), Some(p_min), Some(p_max)),
                    Selection::Fixed(_) => (None, None, None),
                };
                let alpha = alpha.or(da).ok_or("alpha is missing")?;
                let p_min = p_min.or(dmin).ok_or("p_min is missing")?;
                let p_max = p_max.or(dmax).ok_or("p_max is missing")?;
                if p_max == 0 || p_min > p_max || !(0.0..=1.0).contains(&alpha) {
                    return Err("need 0 <= alpha <= 1 and 1 <= p_min <= p_max".into());
                }
                Ok(Some(Selection::ByScore {
                    alpha,
                    p_min,
                    p_max,
                }))
            }
            _ => Err("use either `p`, or `alpha` with `p_min` and `p_max`, not both".into()),
        }
    }
}

#[post("/search")]
async fn search(engine: web::Data<Arc<Engine>>, req: web::Json<SearchRequest>) -> impl Responder {
    let req = req.into_inner();
    if req.top_k == 0 || req.top_k > MAX_TOP_K {
        return bad_request(format!("top_k must be between 1 and {MAX_TOP_K}"));
    }
    let vocab = engine.header().vocab_size;
    if let Some(t) = req.indices.iter().find(|t| **t >= vocab) {
        return bad_request(format!("term {t} is outside the vocabulary (size {vocab})"));
    }
    let selection = match req.selection(engine.default_selection()) {
        Ok(s) => s,
        Err(e) => return bad_request(e),
    };
    let query = match SparseVector::new(req.indices, req.values) {
        Ok(q) => q,
        Err(e) => return bad_request(e),
    };
    match engine.search(query, req.top_k, selection).await {
        Ok(out) => HttpResponse::Ok().json(out),
        Err(e) => {
            log::error!("search failed: {e}");
            HttpResponse::BadGateway().json(ErrorBody { error: e })
        }
    }
}

#[derive(Serialize)]
struct StatsBody {
    queries: u64,
    shards: usize,
    documents: u64,
    cache: CacheStats,
    object_store: FetchTotals,
}

#[get("/stats")]
async fn stats(engine: web::Data<Arc<Engine>>) -> impl Responder {
    HttpResponse::Ok().json(StatsBody {
        queries: engine.queries_served(),
        shards: engine.header().n_shards(),
        documents: engine.header().n_docs,
        cache: engine.fetcher().cache_stats(),
        object_store: engine.fetcher().totals(),
    })
}

#[get("/health")]
async fn health() -> impl Responder {
    HttpResponse::Ok().body("ok")
}

pub fn configure(cfg: &mut web::ServiceConfig) {
    cfg.service(search).service(stats).service(health);
}

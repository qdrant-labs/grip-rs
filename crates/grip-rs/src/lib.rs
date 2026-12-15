use std::{
    fs,
    io::{self, Write},
    path::Path,
    sync::Mutex,
};

use crate::{
    disk::{decode_sparse_sketches, write_vectors},
    hashprune::{Reservoir, insert_in_reservoir, make_projection, make_sketch},
    leaf::build_leaf_edges,
    partition::partition,
    robustprune::{MAX_GRAPH_DEGREE, robust_prune},
    seeding::{SeedVecs, build_seed_list, encode_seed_vecs, read_seed_vec_from_bytes},
    timing::{CpuClock, Phases},
    tombstone::Tombstones,
};
use half::bf16;
use rayon::prelude::*;

mod cleanup;
pub mod compact;
pub mod delta;
pub mod disk;
pub mod hashprune;
pub mod healer;
pub mod leaf;
pub mod pages;
pub mod partition;
pub mod robustprune;
mod search;
pub mod seeding;
mod timing;
pub mod tombstone;
mod types;

pub use cleanup::*;
pub use search::*;
pub use types::*;

pub type IndexBuildOutput = Result<
    (
        Vec<u32>,
        SeedVecs,
        Vec<f32>,
        Vec<QuantizedSparseVector>,
        f32,
    ),
    String,
>;

struct Scratch {
    visited: Visited,
    dense: Vec<u8>,
    dense_prune: Vec<f32>,
}

impl Scratch {
    fn new(vocab_size: usize, n_docs: usize) -> Self {
        Self {
            visited: Visited {
                counter: 0,
                visited: vec![0_u32; n_docs],
            },
            dense: vec![0_u8; vocab_size],
            dense_prune: vec![0_f32; vocab_size],
        }
    }
}

fn refine(
    graph: &[u32],
    vectors: &[SparseVector],
    sketches: &[QuantizedSparseVector],
    seeds: &SeedVecs,
    term_max: &Vec<f32>,
    params: &BuildParams,
    scale: f32,
) -> Result<Vec<u32>, String> {
    let capacity: usize = sketches.iter().map(|v| v.len()).sum();

    let mut offsets: Vec<usize> = sketches
        .iter()
        .scan(0, |running, v| {
            let start = *running;
            *running += v.len();
            Some(start)
        })
        .collect();

    offsets.push(capacity);

    let mut indices = Vec::with_capacity(capacity);
    let mut values = Vec::with_capacity(capacity);

    for v in sketches {
        indices.extend_from_slice(&v.indices);
        values.extend_from_slice(&v.values);
    }

    let vectors_and_sketches = &VectorsAndSketches {
        offsets,
        indices,
        values,
        scale,
    };

    // built once, not for every point
    let borrowed_vectors = vectors.iter().collect::<Vec<&SparseVector>>();

    let mut graph_new = vec![u32::MAX; vectors.len() * MAX_GRAPH_DEGREE];
    graph_new
        .par_chunks_mut(MAX_GRAPH_DEGREE)
        .enumerate()
        .try_for_each_init(
            || Scratch::new(params.vocab_size, sketches.len()),
            |scratch, (p, row)| -> Result<(), String> {
                let me = p as u32;

                // the beam search reads the query from `dense`,
                // and resets it before returning
                for (t, w) in sketches[p].indices.iter().zip(sketches[p].values.iter()) {
                    scratch.dense[*t as usize] = *w;
                }

                // skip the padding of the row
                let neighbours: Vec<u32> = graph[p * MAX_GRAPH_DEGREE..(p + 1) * MAX_GRAPH_DEGREE]
                    .iter()
                    .copied()
                    .filter(|&nb| nb != u32::MAX)
                    .collect();

                let mut by_impact = sketches[p].clone();
                let mut starts = compute_entry_points(
                    &mut by_impact,
                    seeds,
                    term_max,
                    params.refinement_query_dims.unwrap(),
                );
                starts.extend_from_slice(&neighbours);
                // the point itself is not a start
                // (the beam search sorts and dedups the starts)
                starts.retain(|&s| s != me);

                let mut found = vec![];
                #[cfg(not(feature = "partitioning"))]
                {
                    found = run_beam_search(
                        &sketches[p],
                        &mut scratch.visited,
                        &mut starts,
                        vectors_and_sketches,
                        &mut scratch.dense,
                        graph,
                        params.refinement_ef.unwrap(),
                        params.refinement_patience.unwrap(),
                        &Tombstones::with_capacity(0),
                    )?
                }
                #[cfg(feature = "partitioning")]
                {
                    let (f, _, _, _) = run_beam_search(
                        &sketches[p],
                        &mut scratch.visited,
                        &mut starts,
                        vectors_and_sketches,
                        &mut scratch.dense,
                        graph,
                        params.refinement_ef.unwrap(),
                        params.refinement_patience.unwrap(),
                        &Tombstones::with_capacity(0),
                        &[],
                        1,
                    )?;
                    found = f;
                }

                let mut pool = found.iter().map(|v| v.1).collect::<Vec<u32>>();
                pool.extend_from_slice(&neighbours);
                // dedup only removes equal neighbours, so sort first
                pool.sort_unstable();
                pool.dedup();
                // a point is not its own neighbour
                pool.retain(|&id| id != me);

                let exact_scores = pool
                    .iter()
                    .map(|id| {
                        let score = vectors[p].dot(&vectors[*id as usize]);
                        (*id, score)
                    })
                    .collect::<Vec<(u32, f32)>>();
                let pruned = robust_prune::<f32>(
                    exact_scores,
                    params.robust_prune_alpha,
                    &borrowed_vectors,
                    &mut scratch.dense_prune,
                );
                row.copy_from_slice(&pruned);
                Ok(())
            },
        )?;

    Ok(graph_new)
}

pub fn build_index(vectors: &[SparseVector], params: BuildParams) -> IndexBuildOutput {
    let mut phases = Phases::new("build_index");

    let w = make_projection(params.vocab_size, params.m, params.seed);
    let sketches = vectors
        .par_iter()
        .map(|v| make_sketch(&v, &w, params.m))
        .collect::<Vec<Vec<f32>>>();

    let borrowed_sketches = sketches
        .iter()
        .map(|v| v.as_slice())
        .collect::<Vec<&[f32]>>();

    let reservoirs = (0..vectors.len())
        .map(|_| Mutex::new(Reservoir::default()))
        .collect::<Vec<Mutex<Reservoir>>>();

    let borrowed_vectors = vectors.iter().collect::<Vec<&SparseVector>>();
    phases.mark("projection, sketches and reservoirs");

    let leaves = partition(
        &borrowed_vectors,
        &(0..vectors.len()).map(|i| i as u32).collect::<Vec<u32>>(),
        0,
        params.seed,
        params.fanouts,
    );
    phases.mark("partition");
    phases.note(|| {
        let largest = leaves.iter().map(|l| l.len()).max().unwrap_or(0);
        let memberships: usize = leaves.iter().map(|l| l.len()).sum();
        format!(
            "{} leaves, {memberships} memberships, largest leaf {largest} (its score matrix is {} MiB)",
            leaves.len(),
            largest * largest * 4 / (1 << 20),
        )
    });

    #[cfg(feature = "partitioning")]
    {
        let home_leaves: Vec<u32> = compute_home_leaves(&leaves, vectors.len());
        phases.mark("home leaves");
        save_home_leaves(home_leaves, "leaves.bin").map_err(|e| e.to_string())?;
    }

    // these add up the time of all threads, so they can exceed the wall time
    let scoring_clock = CpuClock::default();
    let insert_clock = CpuClock::default();

    leaves
        .par_iter()
        .map(|leaf| {
            let edges = scoring_clock.time(|| {
                let mut scores = vec![0.0_f32; leaf.len() * leaf.len()];
                let mut triples = Vec::with_capacity(leaf.len());
                build_leaf_edges(
                    leaf,
                    params.leaf_k,
                    &mut scores,
                    &borrowed_vectors,
                    &mut triples,
                )
            });
            insert_clock.time(|| -> Result<(), String> {
                for (src, dst, score) in edges {
                    let mut res = reservoirs[src as usize].lock().map_err(|e| e.to_string())?;
                    insert_in_reservoir(
                        &mut res,
                        src,
                        dst,
                        bf16::from_f32(score),
                        &borrowed_sketches,
                        params.m,
                    )
                    .map_err(|e| e.to_string())?;
                    drop(res);
                }
                Ok(())
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    phases.mark("leaf scoring and reservoir inserts");
    phases.note(|| {
        format!(
            "thread time, summed over all threads: leaf scoring {:.1}s, reservoir inserts {:.1}s",
            scoring_clock.seconds(),
            insert_clock.seconds()
        )
    });

    let mut graph = vec![0u32; vectors.len() * MAX_GRAPH_DEGREE];

    graph
        .par_chunks_mut(MAX_GRAPH_DEGREE)
        .enumerate()
        .try_for_each_init(
            || vec![0_f32; params.vocab_size],
            |dense, (p, row)| -> Result<(), String> {
                let candidates = reservoirs[p].lock().map_err(|e| e.to_string())?;
                let kept = robust_prune::<half::bf16>(
                    candidates.slots.iter().map(|s| (s.id, s.score)).collect(),
                    params.robust_prune_alpha,
                    &borrowed_vectors,
                    dense,
                );
                row.copy_from_slice(&kept); // panics if kept.len() != MAX_GRAPH_DEGREE
                Ok(())
            },
        )?;
    phases.mark("robust prune");

    let (seeds, term_max) = build_seed_list(
        &borrowed_vectors,
        params.entrypoint_seeds,
        params.vocab_size,
    );
    phases.mark("seed lists");

    let max_w = borrowed_vectors
        .par_iter()
        .map(|v| v.values.iter().copied().fold(f32::MIN, f32::max))
        .reduce(|| f32::MIN, f32::max);
    let scale = max_w / 255_f32;

    let routing_sketches = borrowed_vectors
        .par_iter()
        .map(|v| make_routing_sketch(v, params.sketch_size, scale))
        .collect::<Result<Vec<QuantizedSparseVector>, String>>()?;
    phases.mark("routing sketches");

    if params.refine {
        graph = refine(
            &graph,
            vectors,
            &routing_sketches,
            &seeds,
            &term_max,
            &params,
            scale,
        )?;

        phases.mark("refine");
    }

    Ok((graph, seeds, term_max, routing_sketches, scale))
}

#[cfg(feature = "partitioning")]
pub fn compute_home_leaves(leaves: &[Vec<u32>], n: usize) -> Vec<u32> {
    let mut home = vec![None; n];
    for (i, leaf) in leaves.iter().enumerate() {
        for p in leaf {
            if home[*p as usize].is_none() {
                home[*p as usize] = Some(u32::try_from(i).expect("Should convert to u32"));
            }
        }
    }

    home.iter().map(|n| n.unwrap()).collect::<Vec<u32>>()
}

pub fn save_vectors_and_sketches(
    vectors: Vec<SparseVector>,
    sketches: Vec<QuantizedSparseVector>,
    scale: f32,
    dest_vectors: impl AsRef<Path>,
    dest_sketches: impl AsRef<Path>,
) -> io::Result<()> {
    let mut phases = Phases::new("save_vectors_and_sketches");
    let mut out = io::BufWriter::new(fs::File::create(dest_vectors)?);
    write_vectors(
        &mut out,
        &vectors.iter().collect::<Vec<&SparseVector>>(),
        4,
        None,
    )?;
    out.flush()?;
    phases.mark("write vectors");
    let mut out = io::BufWriter::new(fs::File::create(dest_sketches)?);
    write_vectors(
        &mut out,
        &sketches.iter().collect::<Vec<&QuantizedSparseVector>>(),
        1,
        Some(scale),
    )?;
    out.flush()?;
    phases.mark("write sketches");
    Ok(())
}

#[cfg(feature = "partitioning")]
pub fn save_home_leaves(home_leaves: Vec<u32>, dst: impl AsRef<Path>) -> io::Result<()> {
    let mut buf = io::BufWriter::new(fs::File::create(dst)?);
    for l in home_leaves {
        buf.write_all(&l.to_le_bytes())?;
    }

    buf.flush()?;

    Ok(())
}

#[cfg(feature = "partitioning")]
pub fn load_home_leaves(src: impl AsRef<Path>) -> io::Result<Vec<u32>> {
    let mut home_leaves: Vec<u32> = vec![];
    let content = fs::read(src)?;
    for b in content.chunks_exact(4) {
        let l = u32::from_le_bytes(b.try_into().expect("Should convert to [u8; 4]"));
        home_leaves.push(l);
    }

    Ok(home_leaves)
}

#[cfg(feature = "partitioning")]
pub fn compute_pages(
    src_leaves: impl AsRef<Path>,
    src_idx: impl AsRef<Path>,
    vocab_size: usize,
    target: usize,
    min_size: usize,
    passes: usize,
    seed: u64,
) -> io::Result<()> {
    let mut phases = Phases::new("compute_pages");
    let mut page_of = load_home_leaves(src_leaves)?;
    phases.mark("loaded leaves");
    let idx_output = read_index(src_idx, vocab_size)?;
    phases.mark("read index");
    let mut sizes = pages::compute_page_sizes(&page_of);
    phases.mark("computed sizes");
    pages::describe_pages("start", &page_of, &sizes, min_size);
    let (in_start, in_list) = pages::find_reverse_links(&idx_output.graph, page_of.len());
    phases.mark("found reverse links");
    pages::merge_pages(
        &idx_output.graph,
        &mut page_of,
        &mut sizes,
        target,
        min_size,
    );
    phases.mark("merged pages");
    pages::describe_pages("after merge", &page_of, &sizes, min_size);
    pages::improve(
        &idx_output.graph,
        &in_start,
        &in_list,
        &mut page_of,
        &mut sizes,
        target,
        passes,
        seed,
    );
    phases.mark("improved");
    pages::describe_pages("after improve", &page_of, &sizes, min_size);
    // improve drains pages and never merges them back, so merge once more
    pages::merge_pages(
        &idx_output.graph,
        &mut page_of,
        &mut sizes,
        target,
        min_size,
    );
    phases.mark("merged pages again");
    pages::describe_pages("after second merge", &page_of, &sizes, min_size);
    println!(
        "Cut ratio after second merge: {}",
        pages::cut_ratio(&idx_output.graph, &page_of, page_of.len())
    );
    save_home_leaves(page_of, "leaves-improved.bin")?;

    Ok(())
}

pub fn read_sketches(src: impl AsRef<Path>) -> Result<VectorsAndSketches, String> {
    let content = fs::read(src).map_err(|e| e.to_string())?;
    let (offsets, indices, values, scale) = decode_sparse_sketches(&content, None, false)?;
    Ok(VectorsAndSketches {
        offsets,
        indices,
        values,
        scale,
    })
}

pub fn save_index(
    graph: Vec<u32>,
    seeds: SeedVecs,
    term_max: Vec<f32>,
    dest: impl AsRef<Path>,
) -> io::Result<()> {
    let mut phases = Phases::new("save_index");
    let encoded_seeds = encode_seed_vecs(&seeds);
    let lengths = &[graph.len() * 4, term_max.len() * 8, seeds.len()];
    let mut encoded: Vec<u8> = vec![];
    for l in lengths {
        encoded.extend_from_slice(
            &u64::try_from(*l)
                .expect("Should convert to u32")
                .to_le_bytes(),
        );
    }
    for g in graph {
        encoded.extend_from_slice(&g.to_le_bytes());
    }
    for (k, v) in term_max.iter().enumerate() {
        encoded.extend_from_slice(
            &u32::try_from(k)
                .expect("Should convert to u32")
                .to_le_bytes(),
        );
        encoded.extend_from_slice(&v.to_le_bytes());
    }
    encoded.extend_from_slice(&encoded_seeds);
    phases.mark("encode graph, term max and seeds");

    let written = fs::write(dest, encoded);
    phases.mark("write index");
    written
}

pub fn read_index(src: impl AsRef<Path>, vocab_size: usize) -> io::Result<IndexOutput> {
    let content = fs::read(src)?;

    let lengths = &[
        u64::from_le_bytes(content[0..8].try_into().expect("Should convert to [u8; 8]")),
        u64::from_le_bytes(
            content[8..16]
                .try_into()
                .expect("Should convert to [u8; 8]"),
        ),
        u64::from_le_bytes(
            content[16..24]
                .try_into()
                .expect("Should convert to [u8; 4]"),
        ),
    ];

    let graph_bytes = &content[24..24 + lengths[0] as usize];
    let mut graph: Vec<u32> = Vec::with_capacity(vocab_size);

    for b in graph_bytes.chunks_exact(4) {
        graph.push(u32::from_le_bytes(
            b.try_into().expect("Should convert to [u8; 4]"),
        ));
    }

    let term_max_bytes =
        &content[24 + lengths[0] as usize..24 + lengths[0] as usize + lengths[1] as usize];
    let mut term_max: Vec<f32> = vec![0_f32; vocab_size];

    for be in term_max_bytes.chunks_exact(8) {
        let k = &be[0..4];
        let v = &be[4..8];
        let ku = u32::from_le_bytes(k.try_into().expect("Should convert to [u8; 4]"));
        let vf = f32::from_le_bytes(v.try_into().expect("Should convert to [u8; 4]"));
        term_max[ku as usize] = vf;
    }

    let seeds_bytes = &content[24 + lengths[0] as usize + lengths[1] as usize..];
    let mut seeds: SeedVecs = vec![vec![]; vocab_size];

    for i in 0..lengths[2] {
        let (k, v) = read_seed_vec_from_bytes(seeds_bytes, i as usize);
        seeds[k as usize] = v;
    }

    Ok(IndexOutput::new(graph, seeds, term_max))
}

// function build_index(vectors, params):
//     W = make_projection(vocab_size, params.m, seed)
//     sketches = parallel map make_sketch over vectors
//     reservoirs = one empty reservoir for each point
//
//     leaves = partition(all point ids, depth = 0)
//
//     parallel for leaf in leaves:
//         for (src, dst, score) in build_leaf_edges(leaf, params.k):
//             lock(reservoirs[src])
//             insert(reservoirs[src], src, dst, sketches, params.cap)
//             unlock(reservoirs[src])
//
//     graph = new fixed-degree graph with MAX_DEGREE = 64
//     parallel for p in all points:
//         candidates = reservoirs[p].slots
//         graph[p] = robust_prune(p, candidates, params.alpha, MAX_DEGREE)
//
//     seeds = build_seed_lists(vectors, SEEDS_PER_TERM)
//
//     if params.refine:
//         parallel for p in all points:
//             found = beam_search_graph(graph, vectors[p], entry_points(vectors[p], seeds))
//             graph[p] = robust_prune(p, found + graph[p], params.alpha, MAX_DEGREE)
//
//     return graph, seeds

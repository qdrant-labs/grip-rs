use std::collections::HashMap;

use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

pub const MAX_PAGE_MERGE_REPS: usize = 10;

pub fn cut_ratio(graph: &[u32], page_of: &[u32], n: usize) -> f32 {
    let mut cut: usize = 0;
    let mut total: usize = 0;
    for p in 0..n {
        for nb in graph[p * 64..(p + 1) * 64].iter() {
            if *nb != u32::MAX {
                total += 1;
                if page_of[p] != page_of[*nb as usize] {
                    cut += 1;
                }
            }
        }
    }

    cut as f32 / total as f32
}

pub fn find_reverse_links(graph: &[u32], n: usize) -> (Vec<u32>, Vec<u32>) {
    let mut in_count = vec![0; n];
    for p in 0..n {
        for nb in graph[p * 64..(p + 1) * 64].iter() {
            if *nb != u32::MAX {
                in_count[*nb as usize] += 1;
            }
        }
    }
    let mut in_start: Vec<u32> = Vec::with_capacity(n + 1);
    in_start.push(0);
    for p in 0..n {
        in_start.push(in_count[p] + in_start[p]);
    }
    let mut in_list = vec![0; in_start[n] as usize];
    let mut fill = in_start.clone();
    for p in 0..n {
        for nb in graph[p * 64..(p + 1) * 64].iter() {
            if *nb != u32::MAX {
                in_list[fill[*nb as usize] as usize] = p as u32;
                fill[*nb as usize] += 1;
            }
        }
    }
    return (in_start, in_list);
}

pub fn compute_page_sizes(page_of: &[u32]) -> Vec<usize> {
    let num_pages = page_of.iter().max().unwrap() + 1;
    let mut sizes: Vec<usize> = vec![0; num_pages as usize];
    for p in 0..page_of.len() {
        sizes[page_of[p] as usize] += 1;
    }
    sizes
}

/// Prints how big the pages really are, counted from `page_of`.
/// It also reports how many pages the `sizes` array gets wrong: after
/// `merge_pages` and `improve` this should be 0.
pub fn describe_pages(label: &str, page_of: &[u32], sizes: &[usize], min_size: usize) {
    let real = compute_page_sizes(page_of);
    let wrong = (0..sizes.len())
        .filter(|&k| real.get(k).copied().unwrap_or(0) != sizes[k])
        .count();
    let mut non_empty: Vec<usize> = real.iter().copied().filter(|s| *s > 0).collect();
    non_empty.sort_unstable();
    let below = non_empty.iter().filter(|s| **s < min_size).count();
    println!(
        "[{label}] pages: {}, size min {} / median {} / max {}, pages below min_size: {}, pages where sizes disagrees with page_of: {}",
        non_empty.len(),
        non_empty[0],
        non_empty[non_empty.len() / 2],
        non_empty[non_empty.len() - 1],
        below,
        wrong
    );
}

pub fn merge_pages(
    graph: &[u32],
    page_of: &mut [u32],
    sizes: &mut [usize],
    target: usize,
    min_size: usize,
) {
    let mut rep = 0;
    let n = page_of.len();
    let mut members: Vec<Vec<u32>> = vec![vec![]; sizes.len()];
    for (p, pg) in page_of.iter().enumerate() {
        members[*pg as usize].push(p as u32);
    }
    while rep < MAX_PAGE_MERGE_REPS {
        let small = sizes
            .iter()
            .enumerate()
            .filter(|(_, s)| **s > 0 && **s < min_size)
            .map(|(i, _)| i)
            .collect::<Vec<usize>>();
        if small.is_empty() {
            break;
        }
        let is_small = sizes
            .iter()
            .map(|s| *s > 0 && *s < min_size)
            .collect::<Vec<bool>>();
        let mut between: Vec<HashMap<usize, usize>> = vec![HashMap::new(); sizes.len()];
        for p in 0..n {
            for nb in graph[p * 64..(p + 1) * 64].iter() {
                if *nb != u32::MAX {
                    let a = page_of[p] as usize;
                    let b = page_of[*nb as usize] as usize;
                    if a != b && (is_small[a] || is_small[b]) {
                        between[a].entry(b).and_modify(|e| *e += 1).or_insert(1);
                        between[b].entry(a).and_modify(|e| *e += 1).or_insert(1);
                    }
                }
            }
        }
        for k in small {
            if sizes[k] == 0 {
                continue;
            }
            let mut best = None;
            let mut best_count: usize = 0;
            for (j, count) in between[k].iter() {
                if sizes[*j] > 0 && sizes[*j] + sizes[k] <= target && *count > best_count {
                    best = Some(*j);
                    best_count = *count;
                }
            }
            if best.is_none() {
                let mut cur_min = usize::MAX;
                for j in 0..sizes.len() {
                    if j != k && sizes[k] + sizes[j] <= target && sizes[j] > 0 && sizes[j] < cur_min
                    {
                        best = Some(j);
                        cur_min = sizes[j];
                    }
                }
            }
            // no space for k, leave it alone
            if best.is_none() {
                continue;
            }
            let b = best.unwrap();
            let moved = std::mem::take(&mut members[k]);
            for member in &moved {
                page_of[*member as usize] = u32::try_from(b).expect("Should convert to u32");
            }
            members[b].extend(moved);
            sizes[b] += sizes[k];
            sizes[k] = 0;
        }
        rep += 1;
    }
}

pub fn improve(
    graph: &[u32],
    in_start: &[u32],
    in_list: &[u32],
    page_of: &mut [u32],
    sizes: &mut [usize],
    target: usize,
    passes: usize,
    seed: u64,
) {
    let n = page_of.len();
    let mut order = (0..n).collect::<Vec<usize>>();
    let mut rng = StdRng::seed_from_u64(seed);
    for pass in 0..passes {
        let mut moves = 0;
        order.shuffle(&mut rng);
        for p in &order {
            let mut count: HashMap<u32, usize> = HashMap::new();
            for nb in graph[*p * 64..(*p + 1) * 64].iter() {
                if *nb != u32::MAX {
                    count
                        .entry(page_of[*nb as usize])
                        .and_modify(|e| *e += 1)
                        .or_insert(1);
                }
            }
            for nb in in_list[in_start[*p] as usize..in_start[*p + 1] as usize].iter() {
                if *nb != u32::MAX {
                    count
                        .entry(page_of[*nb as usize])
                        .and_modify(|e| *e += 1)
                        .or_insert(1);
                }
            }
            let here = page_of[*p];
            let mut best = here;
            let mut best_count = *(count.get(&here).unwrap_or(&0));
            for (k, c) in count.iter() {
                if *c > best_count && sizes[*k as usize] < target {
                    best = *k;
                    best_count = *c;
                }
            }
            if best != here {
                sizes[here as usize] -= 1;
                sizes[best as usize] += 1;
                page_of[*p] = best;
                moves += 1;
            }
        }
        #[cfg(feature = "performance-timing")]
        {
            println!(
                "Pass: {pass}; Moved: {moves}; Cut ratio: {}",
                cut_ratio(graph, page_of, n)
            );
        }
        if moves < n / 100 {
            break;
        }
    }
}

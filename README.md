# grip-rs

Rust implementation of [GRIP](https://arxiv.org/pdf/2610.30425), a variation of [PiPNN](https://arxiv.org/pdf/2602.21247) for approximate nearest neighbor search over **sparse vectors** (for example SPLADE-style learned sparse embeddings).

GRIP builds a proximity graph by partitioning the collection into overlapping groups, building small local graphs inside each group, and merging the edges with HashPrune and RobustPrune. At query time it walks the graph starting from entry points picked from the query's heaviest terms, then rescores the best candidates against full-precision vectors.

The index is **mutable**. You can insert new documents and delete existing ones while the index is in use. Inserts go to a small in-memory side index (the *delta*) and deletes mark documents with *tombstones*. Both are logged to disk, so they survive a restart. A background cleanup later heals the graph around deleted nodes and compacts everything into a new index version.

The repository is a Cargo workspace with two crates:

| Crate | What it is |
| --- | --- |
| [`grip-rs`](crates/grip-rs) | The library, plus an optional `grip-index` CLI to build indexes, search them, and add or delete documents |
| [`grip-server`](crates/grip-server) | A small [Actix](https://actix.rs) HTTP server that loads a built index, serves search requests, accepts inserts and deletes, and runs the background cleanup |

> **Note:** this is a research project. It is not published on crates.io and will not be.

## Installation

Install straight from Git with Cargo:

```bash
# the index builder / search CLI (binary: grip-index)
cargo install --git https://github.com/AstraBert/grip-rs grip-rs --features cli

# the HTTP search server (binary: grip-server)
cargo install --git https://github.com/AstraBert/grip-rs grip-server
```

To use the library in your own project, add it as a Git dependency:

```toml
[dependencies]
grip-rs = { git = "https://github.com/AstraBert/grip-rs" }
```

## Usage

### 1. Build an index

Documents and queries use the Seismic binary format (little endian): a `u32` vector count, then for each vector a `u32` length `n`, `n` `u32` term ids, and `n` `f32` values. A vector's id is its position in the file.

```bash
grip-index build \
  --documents documents.bin \
  --output-dir my-index \
  --vocab-size 30522
```

The output directory is the **base directory** of the index. The build writes `index.bin`, `vectors.bin` and `sketches.bin` to its `v0` folder. Every later cleanup writes a new version (`v1`, `v2`, ...) next to it, and the highest version is the one that gets served. Pass the base directory (not `v0`) to all the other commands. Useful options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--n-documents` | all | Index only the first N documents |
| `--vocab-size` | max term id + 1 | Size of the vocabulary |
| `--m` | 12 | Number of HashPrune hash bits (max 16) |
| `--leaf-k` | 8 | Neighbors each point keeps inside a leaf |
| `--alpha` | 1.0 | RobustPrune alpha |
| `--entrypoint-seeds` | 64 | Seed documents stored per term |
| `--sketch-size` | 80 | Components kept in each document's routing sketch |
| `--fanout-depth0` / `--fanout-depth1` | 10 / 3 | Partition fanout at depth 0 and 1 |
| `--refine` | off | Run a refinement pass (search each point in the graph and prune the results) |
| `--refinement-query-dims`, `--refinement-ef`, `--refinement-patience` | 2 / 100 / 20 | Refinement search settings (require `--refine`) |
| `--seed` | 42 | Random seed |

Build phase timings and peak memory are printed to stderr (the `performance-timing` feature, on by default).

### 2. Search from the CLI

```bash
grip-index search \
  --index-dir my-index \
  --queries queries.bin \
  --vocab-size 30522 \
  --top-k 10 \
  --recall          # optional: compare against exact search (slow, small collections only)
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--top-k` | 10 | Results per query |
| `--ef` | 100 | Size of the result set during the graph walk (at least `top_k`) |
| `--patience` | 20 | Stop after this many expansions without improvement |
| `--max-query-dims` | 2 | Number of query terms used to pick entry points |
| `--rescore-factor` | 5 | Rescore `top_k x rescore_factor` candidates with full-precision vectors |
| `--n-queries` | all | Use only the first N queries |
| `--output` | none | Write results as `query<TAB>document<TAB>score` |

Note that `--vocab-size` is required for search, and must match the one used at build time.

### 3. Add and delete documents from the CLI

```bash
# add documents (Seismic binary format) to the delta, without rebuilding
grip-index update --index-dir my-index --documents new_documents.bin --vocab-size 30522

# mark documents as deleted (comma-separated ids)
grip-index delete --index-dir my-index --ids 12,7,903 --vocab-size 30522
```

`update` accepts `--n-documents` to add only the first N documents of the file. The two commands check all their input first, so a bad id or a term outside the vocabulary does not leave a half-applied change. The delta holds at most 50,000 documents: `update` refuses a batch that does not fit.

The CLI does not run the cleanup. Only `grip-server` does.

#### Document ids

A document built into the index has the id of its position in the documents file. New documents get the next ids in order (`n`, `n+1`, ...). These **external ids never change**, also after a cleanup removes deleted documents and renumbers the internal positions. Every id you see in a search result, an API response, or a `--output` file is an external id.

### 4. Serve the index over HTTP

```bash
grip-server --index-dir my-index --vocab-size 30522 --port 7433
```

`--index-dir` is the base directory: the server loads its latest version and deletes leftover `.tmp` folders from a cleanup that did not finish. Options: `--host` (default `127.0.0.1`), `--port` (default `7433`), `--num-workers` (default `4`), `--log-level` (`error`, `warn`, `info`, `debug`), and the cleanup options described [below](#background-cleanup).

Endpoints:

| Endpoint | What it does |
| --- | --- |
| `GET /health` | Liveness check |
| `GET /info` | Returns `vocab_size`, `num_documents` (indexed plus inserted, deleted ones included until a cleanup), `scale` and `deleted_ratio` |
| `POST /search` | Runs a search |
| `POST /points` | Inserts a document |
| `DELETE /points/{id}` | Deletes one document |
| `DELETE /batch/points` | Deletes several documents |

#### Search

```bash
curl -X POST http://localhost:7433/search \
  -H 'Content-Type: application/json' \
  -d '{
    "vector": {"indices": [101, 2054, 3020], "values": [0.8, 1.2, 0.4]},
    "top_k": 10,
    "ef": 100
  }'
```

`vector` is required. `top_k` (10), `ef` (100), `patience` (20), `max_query_dims` (2) and `rescore_factor` (5) are optional, with the defaults shown in parentheses. `ef` is capped at 500 and `top_k` at 100. The response has the form:

```json
{"ids": [12, 7, 903], "scores": [14.2, 13.9, 12.1], "search_time": 0.6, "total_time": 0.7}
```

Times are in milliseconds. Deleted documents never appear in the results, and inserted documents are searchable right away.

#### Insert

```bash
curl -X POST http://localhost:7433/points \
  -H 'Content-Type: application/json' \
  -d '{"indices": [101, 2054, 3020], "values": [0.8, 1.2, 0.4]}'
```

Returns `201` with `{"external_id": 1000000}`. Status `400` means a term is outside the vocabulary or the vector is invalid. Status `507` means the delta is full (50,000 documents): wait for the cleanup to make room.

#### Delete

```bash
curl -X DELETE http://localhost:7433/points/12

curl -X DELETE http://localhost:7433/batch/points \
  -H 'Content-Type: application/json' \
  -d '{"ids": [12, 7, 903]}'
```

Both return `202` if at least one document was newly deleted, `204` if all of them were already deleted, and `404` if an id does not exist. The batch is checked before it is applied: with one unknown id, nothing is deleted.

#### Background cleanup

Every 10 seconds the server checks whether a cleanup is due: when half of the documents are deleted (`deleted_ratio` of 0.5 or more), or when the delta is full. A cleanup runs in the background, in three steps:

1. **Heal** the graph around deleted nodes, so that they do not cut paths between live nodes.
2. **Compact** the live documents, the inserted documents and the healed graph into a new version folder (`vN+1.tmp`).
3. Take a short write lock to copy the inserts and deletes that arrived in the meantime, rename the folder to `vN+1`, and swap it in.

Searches keep running during the first two steps. The cleanup options, all prefixed with `--cleanup-`:

| Option | Default | Meaning |
| --- | --- | --- |
| `alpha` | 1.0 | RobustPrune alpha |
| `max-dfs` | 1000 | Most nodes the healer visits around a deleted node |
| `max-border-length` | 2000 | Largest border the healer collects around a deleted node |
| `sketch-size` | 80 | Components kept in the routing sketch of an inserted document |
| `ef` / `patience` / `max-query-dims` | 100 / 20 / 2 | Search settings used to link an inserted document into the graph |
| `entrypoint-seeds` | 64 | Seed documents stored per term |
| `threads` | half of the cores | Threads dedicated to the cleanup |

## Scripts

The `scripts/` directory holds helpers for benchmarking:

- `prepare_nq.py`: prepares Natural Questions data with several sparse models (`splade`, `slideon`, `sparseup`, `granite`) into the Seismic format.
- `test_server.py`, `bench_server.py`: smoke-test and benchmark a running `grip-server`.
- `sweep.sh`, `sweep_nq.sh`: parameter sweeps over `ef`, `rescore_factor`, `patience` and `max_query_dims`.
- `check_deletions.py`, `check_updates.py`, `check_cleanup.py`: correctness checks of deletes, inserts and the background cleanup against a real server (recall versus exact search, restart durability, no failed searches during a cleanup).
- `bench_cleanup.py`: measures what a cleanup costs concurrent searches.

The Python scripts are [uv](https://docs.astral.sh/uv/) scripts: run them directly (e.g. `./scripts/bench_server.py --help`).

Benchmark outputs live in `results/`.

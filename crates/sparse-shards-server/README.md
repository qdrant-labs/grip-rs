# sparse-shards-server

Searches a packed shard index that lives on object storage (S3). A query reads only the few shards it needs.

## How it works

```
object storage                         server disk                 server memory
  headers.bin  --- read at startup --> headers.bin (kept)  ------> shard summaries
  shards.bin   --- read on demand ---> shards.cache (LRU, max_shards_mb)
```

- **Startup.** The server reads `headers.bin` once, saves it in `--cache-dir`, and keeps the shard summaries in memory. The header is never evicted and is not counted in `--max-shards-mb`.
- **Query.** The summaries rank the shards. The server picks the best `P` shards (or uses the score rule). It works out which 16 KiB blocks of `shards.bin` they cover, and takes them from the disk cache or reads them from object storage. Then it scores the documents of those shards exactly.
- **Reads.** Blocks that sit next to each other go in one request (up to `--max-blocks-per-request`). At most `--max-in-flight` requests run at once, over all queries. If another query already reads a block, the server waits for that read.
- **Cache.** One file of `--max-shards-mb` MiB, cut into block slots. When it is full, the least recently used block is replaced. The cache starts empty at every start.

## Run it

```
# 1. build the index (headers.bin and shards.bin)
sparse-shards pack --documents docs.bin --vocab-size 31000 --out-dir idx \
  --shard-count 100000 --assign-prune-n 32 --ordering recursive_split_8_64 \
  --cache-dir shard-cache \
  --refine "16;40;0.1;32" --refine-passes 2

# 2. upload both files
aws s3 cp idx/ s3://my-bucket/my-index/ --recursive

# 3. serve (credentials, region, endpoint: the usual AWS_* variables)
sparse-shards-server --source s3://my-bucket/my-index --cache-dir /var/cache/shards \
  --max-shards-mb 4096 --p 256 --bind 0.0.0.0:8080
```

To try it without S3, use a local folder as the source: `--source idx --simulate-latency-ms 23`.

## API

- `POST /search` with `{"indices": [...], "values": [...], "top_k": 10}`. Optional: `"p": 256`, or `"alpha": 0.3, "p_min": 256, "p_max": 1024`. The answer has `hits` and `stats` (shards, blocks from cache, blocks read, requests, waves, time spent routing, fetching and scoring).
- `GET /stats` has totals since startup: cache hits, misses, evictions, requests and bytes read from object storage.
- `GET /health`

## Tests

`cargo test -p sparse-shards-server` packs a random index and checks exact answers, the cache, eviction, shared reads and the API on a local folder.

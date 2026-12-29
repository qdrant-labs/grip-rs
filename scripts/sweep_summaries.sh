#!/usr/bin/env bash
# Sweep of the shard summary settings (idea A): the number of terms kept per summary (keep_m)
# and the weight rescaling (adapter), with and without refinement.
#
# It runs one `sparse-shards shards` call. The document assignment is made once (or loaded from
# the cache); then every (adapter, keep_m) pair runs once per --refine entry:
#   none                       the plain assignment
#   16;40;0.1;32 (2 passes)    the refined layout (p_max;max_size;margin;prune_n)
# The refinement is redone for every pair, because it scores against that pair's summaries.
#
# Usage: ./scripts/sweep_summaries.sh <documents.bin> <queries.bin> <vocab-size> [200k|1m] [extra args]
# Example: ./scripts/sweep_summaries.sh data/documents.bin data/queries.bin 30522 200k
#
# Environment variables (optional):
#   KEEP_M     values of keep_m, separated by commas   (default 50,100,200,400)
#   ADAPTERS   adapters, separated by commas           (default none,averaging,norm)
#   REFINE     --refine entries, separated by commas   (default "none,16;40;0.1;32")
#   PASSES     refinement passes                       (default 2)
#   P_LIST     values of P to report                   (default 256,512,1024)
#
# Time: at 200k every pair takes about a minute with refinement. At 1m every pair takes about
# 5 minutes with refinement, so the default sweep (12 pairs) takes over an hour. Run 200k first.
set -euo pipefail
cd "$(dirname "$0")/.."

documents="${1:?usage: sweep_summaries.sh <documents.bin> <queries.bin> <vocab-size> [200k|1m] [extra args]}"
queries="${2:?missing <queries.bin>}"
vocab_size="${3:?missing <vocab-size>}"
scale="${4:-200k}"
shift $(( $# < 4 ? $# : 4 ))

case "$scale" in
  200k) n_documents=200000;  n_queries=200; shard_count=30000 ;;
  1m)   n_documents=1000000; n_queries=500; shard_count=100000 ;;
  *) echo "scale must be 200k or 1m, got: $scale" >&2; exit 1 ;;
esac

keep_m="${KEEP_M:-50,100,200,400}"
adapters="${ADAPTERS:-none,averaging,norm}"
refine="${REFINE:-none,16;40;0.1;32}"
passes="${PASSES:-2}"
p_list="${P_LIST:-256,512,1024}"

mkdir -p shards-all.log shard-cache
log="shards-all.log/summary-sweep-${scale}.log"
echo "writing the log to $log"

# `$refine` holds `;`, so it is quoted. Extra arguments go last, so they can override defaults
# that are not lists (for example --top-k).
cargo run --release -p sparse-shards -- shards \
  --documents "$documents" \
  --queries "$queries" \
  --n-documents "$n_documents" \
  --n-queries "$n_queries" \
  --vocab-size "$vocab_size" \
  --shard-count "$shard_count" \
  --assign-prune-n 32 \
  --strategies term-sum \
  --adapters "$adapters" \
  --keep-m "$keep_m" \
  --ordering recursive_split_8_64 \
  --cache-dir shard-cache \
  --refine "$refine" \
  --refine-passes "$passes" \
  --p-list "$p_list" \
  "$@" 2>&1 | tee "$log"

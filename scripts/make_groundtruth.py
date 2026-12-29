#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "scipy>=1.13"]
# ///
"""Exact top-k neighbours of the first M queries among the first N documents.

Use it for an index built from a prefix of a document file (for example the first 200000
documents). The ground truth that ships with the full collection does not fit such an
index, because the true neighbours inside a subset are different documents.

Input: Seismic binary files (a u32 count, then for each vector a u32 length n, n u32 term
ids and n f32 values). A document id is its position in the file, as in `pack`.

Output: a TSV with one line per neighbour: query, document, rank (starting at 1), score.
Ties are broken by the smaller document id. This is the format that bench_shards_server.py
and bench_server.py read with --groundtruth.
"""

import argparse
import mmap
import struct
import time
from pathlib import Path

import numpy as np
from scipy import sparse


def read_vectors(path: Path, limit: int) -> sparse.csr_matrix:
    """First `limit` vectors of a Seismic binary file, as a CSR matrix (rows are vectors)."""
    indptr = [0]
    indices, values = [], []
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        (total,) = struct.unpack_from("<I", buf, 0)
        n = min(total, limit)
        pos = 4
        for _ in range(n):
            (length,) = struct.unpack_from("<I", buf, pos)
            pos += 4
            indices.append(np.frombuffer(buf, dtype="<u4", count=length, offset=pos))
            pos += 4 * length
            values.append(np.frombuffer(buf, dtype="<f4", count=length, offset=pos))
            pos += 4 * length
            indptr.append(indptr[-1] + length)
        all_indices = np.concatenate(indices).astype(np.int64)
        all_values = np.concatenate(values).astype(np.float32)
        # The pieces are views into the file. Drop them so the file can be closed.
        indices.clear()
        values.clear()
    vocab = int(all_indices.max()) + 1
    return sparse.csr_matrix((all_values, all_indices, np.array(indptr)), shape=(n, vocab))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--documents", type=Path, default=Path("hf-bucket/documents-2M.bin"))
    p.add_argument("--queries", type=Path, default=Path("hf-bucket/queries.bin"))
    p.add_argument("--n-documents", type=int, required=True, help="use the first N documents (the same N you packed)")
    p.add_argument("--n-queries", type=int, default=200)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--batch", type=int, default=20, help="queries scored at once (more is faster, uses more memory)")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()

    t = time.perf_counter()
    docs = read_vectors(a.documents, a.n_documents)
    queries = read_vectors(a.queries, a.n_queries)
    print(f"read {docs.shape[0]} documents and {queries.shape[0]} queries in {time.perf_counter() - t:.1f} s")
    if docs.shape[0] < a.n_documents:
        print(f"warning: the file has only {docs.shape[0]} documents")

    # Queries and documents must use the same term space.
    vocab = max(docs.shape[1], queries.shape[1])
    docs = sparse.csr_matrix((docs.data, docs.indices, docs.indptr), shape=(docs.shape[0], vocab))
    queries = sparse.csr_matrix((queries.data, queries.indices, queries.indptr), shape=(queries.shape[0], vocab))
    docs_t = docs.T.tocsr()

    k = a.top_k
    lines = []
    t = time.perf_counter()
    for start in range(0, queries.shape[0], a.batch):
        scores = (queries[start : start + a.batch] @ docs_t).toarray()  # batch x n_docs
        for row in range(scores.shape[0]):
            s = scores[row]
            # Take extra candidates so ties at the border are resolved by document id.
            cand = np.argpartition(-s, min(4 * k, len(s) - 1))[: 4 * k]
            order = np.lexsort((cand, -s[cand]))[:k]
            for rank, i in enumerate(cand[order], start=1):
                lines.append(f"{start + row}\t{int(i)}\t{rank}\t{float(s[i])}\n")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text("".join(lines))
    print(f"wrote {len(lines)} lines to {a.output} in {time.perf_counter() - t:.1f} s")


if __name__ == "__main__":
    main()

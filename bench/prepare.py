"""Turn the downloaded parquet files into base vectors, held-out queries and exact top-100."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pyarrow.parquet as pq

from bench.common import DATA

COLUMN = "text-embedding-3-large-1536-embedding"


def load_embeddings(limit: int) -> np.ndarray:
    files = sorted((DATA / "raw" / "data").glob("train-*.parquet"))
    if not files:
        raise SystemExit("No parquet files under data/raw/data. Run the download first.")
    parts: list[np.ndarray] = []
    total = 0
    for f in files:
        col = pq.read_table(f, columns=[COLUMN]).column(COLUMN).combine_chunks()
        flat = col.values.to_numpy(zero_copy_only=False).astype(np.float32)
        arr = flat.reshape(len(col), -1)
        parts.append(arr)
        total += len(arr)
        print(f"{f.name}: {len(arr)} rows (total {total})", flush=True)
        if total >= limit:
            break
    return np.concatenate(parts)[:limit]


def exact_topk(base: np.ndarray, queries: np.ndarray, k: int, block: int = 100) -> np.ndarray:
    """Exact cosine top-k (vectors are unit length, so cosine order = dot order)."""
    out = np.empty((len(queries), k), dtype=np.int64)
    for s in range(0, len(queries), block):
        sims = queries[s:s + block] @ base.T
        part = np.argpartition(-sims, k, axis=1)[:, :k]
        order = np.take_along_axis(sims, part, axis=1).argsort(axis=1)[:, ::-1]
        out[s:s + block] = np.take_along_axis(part, order, axis=1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=500_000)
    ap.add_argument("--queries", type=int, default=1_000)
    ap.add_argument("--k", type=int, default=100)
    args = ap.parse_args()

    emb = load_embeddings(args.rows)
    norms = np.linalg.norm(emb, axis=1)
    print(f"norm min/mean/max: {norms.min():.4f} {norms.mean():.4f} {norms.max():.4f}")
    emb /= norms[:, None]

    # The last rows become queries and are not loaded into the table.
    base, queries = emb[: -args.queries], emb[-args.queries:]
    gt = exact_topk(base, queries, args.k)

    np.save(DATA / "base.npy", base)
    np.save(DATA / "queries.npy", queries)
    np.save(DATA / "gt.npy", gt)
    meta = {"base_rows": len(base), "queries": len(queries), "dim": base.shape[1], "gt_k": args.k,
            "source": "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M",
            "input_norm_min": float(norms.min()), "input_norm_max": float(norms.max())}
    (DATA / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

# pgvector vs pg_vectorsearch

Recall and latency of pgvector (HNSW, HNSW on halfvec, IVFFlat) and pg_vectorsearch 0.3.0 (PRISM) on
499,000 OpenAI `text-embedding-3-large` vectors (1536 dims), inside one PostgreSQL 18 container.

![card](assets/pgvector-vs-pg-vectorsearch-card.png)

## Results (recall@10 = 0.95, one client, warm cache)

| Setup | Index build | Index size | p50 |
|:--|--:|--:|--:|
| pgvector HNSW (m=16, ef_construction=64) | 4 min 10 s | 3.8 GB | 8.1 ms |
| pgvector HNSW on halfvec | 3 min 15 s | 1.9 GB | 6.2 ms |
| pgvector IVFFlat (lists=500) | 1 min 36 s | 3.8 GB | 86.8 ms |
| pgvector table + PRISM index | 3 min 35 s | 211 MB | 2.3 ms |
| pg_vectorsearch vec32 + PRISM | 1 min 45 s | 211 MB | 2.1 ms |

Full sweeps: `results/results.json`. Buffer check: `results/buffers.json`.

## Limits

- Docker VM: 10 CPUs, 7.8 GB RAM, `shared_buffers = 1.5GB`. HNSW is partly memory-bound here: even the
  1.9 GB halfvec index reads about 8% of the pages a query touches from outside shared_buffers. PRISM reads none.
- One client. No concurrency, filtered queries, inserts or updates.
- Latency is measured at the client (includes the Docker port forward).
- The PRISM build on the pgvector table is about 2x slower than on `vec32 STORAGE PLAIN`. pgvector's
  default column storage puts 6 KB vectors in TOAST; I did not confirm that this is the cause.
- pg_vectorsearch is alpha.

## Run

```bash
docker build -t pgvbench:pg18 docker
uv sync
uv run python -m bench.prepare     # needs the first 13 parquet files of the dataset in data/raw/data
uv run python -m bench.load
uv run python -m bench.run
uv run python -m bench.buffers
uv run python -m bench.card
uv run pytest -q
```

Dataset: [Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M](https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M) (MIT).

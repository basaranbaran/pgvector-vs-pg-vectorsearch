"""Check where query time goes: shared-buffer hits vs reads, per index, at recall ~0.95."""

from __future__ import annotations

import json
import re

import numpy as np

from bench.common import DATA, RESULTS, connect, start_container, vector_literal

CASES = [
    ("hnsw_halfvec",
     "CREATE INDEX bench_idx ON t_vector USING hnsw ((embedding::halfvec(1536)) halfvec_cosine_ops) WITH (m = 16, ef_construction = 64)",
     "SET hnsw.ef_search = 80",
     "SELECT id FROM t_vector ORDER BY (embedding::halfvec(1536)) <=> %s::halfvec(1536) LIMIT 10"),
    ("prism_native",
     "CREATE INDEX bench_idx ON t_vec32 USING prism (embedding vec32_cosine_ops)",
     "SET prism.nprobe = 32",
     "SELECT id FROM t_vec32 ORDER BY embedding <=> %s::vec32 LIMIT 10"),
]


def main(n: int = 200) -> None:
    start_container()
    lits = [vector_literal(q) for q in np.load(DATA / "queries.npy")[:n]]
    out = {}
    with connect() as conn:
        conn.execute("SET maintenance_work_mem = '4GB'")
        conn.execute("SET max_parallel_maintenance_workers = 8")
        for key, ddl, guc, sql in CASES:
            conn.execute("DROP INDEX IF EXISTS bench_idx")
            conn.execute(ddl)
            conn.execute(guc)
            for lit in lits:  # warm-up
                conn.execute(sql, (lit,)).fetchall()
            hit = read = 0
            exec_ms = []
            for lit in lits:
                plan = "\n".join(r[0] for r in conn.execute("EXPLAIN (ANALYZE, BUFFERS) " + sql, (lit,)).fetchall())
                m = re.search(r"Buffers: shared hit=(\d+)(?: read=(\d+))?", plan)
                hit += int(m.group(1)); read += int(m.group(2) or 0)
                exec_ms.append(float(re.search(r"Execution Time: ([\d.]+) ms", plan).group(1)))
            out[key] = {"avg_shared_hit": hit / n, "avg_shared_read": read / n,
                        "server_exec_p50_ms": float(np.median(exec_ms))}
            print(key, out[key], flush=True)
        conn.execute("DROP INDEX IF EXISTS bench_idx")
    (RESULTS / "buffers.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

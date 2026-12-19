"""Build each index in turn, then sweep its main query-time knob and measure recall and latency.

Only one vector index exists at a time, so the planner cannot pick a different one.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from bench.common import DATA, RESULTS, connect, latency_stats, recall_at_k, start_container, vector_literal

K = 10
OUT = RESULTS / "results.json"


@dataclass(frozen=True)
class Config:
    key: str
    label: str
    table: str
    cast: str
    index_sql: str
    guc: str
    values: list[int] = field(default_factory=list)
    column: str = "embedding"


CONFIGS: list[Config] = [
    Config(
        key="prism_native", label="pg_vectorsearch: vec32 + PRISM",
        table="t_vec32", cast="vec32",
        index_sql="CREATE INDEX bench_idx ON t_vec32 USING prism (embedding vec32_cosine_ops)",
        guc="prism.nprobe", values=[0, 8, 16, 32, 64, 128],
    ),
    Config(
        key="prism_on_pgvector", label="pgvector table + PRISM index",
        table="t_vector", cast="vector",
        index_sql="CREATE INDEX bench_idx ON t_vector USING prism (embedding vec32_cosine_ops)",
        guc="prism.nprobe", values=[0, 8, 16, 32, 64, 128],
    ),
    Config(
        key="ivfflat", label="pgvector: IVFFlat",
        table="t_vector", cast="vector",
        index_sql="CREATE INDEX bench_idx ON t_vector USING ivfflat (embedding vector_cosine_ops) WITH (lists = 500)",
        guc="ivfflat.probes", values=[5, 10, 20, 40, 80],
    ),
    Config(
        key="hnsw", label="pgvector: HNSW",
        table="t_vector", cast="vector",
        index_sql=("CREATE INDEX bench_idx ON t_vector USING hnsw (embedding vector_cosine_ops) "
                   "WITH (m = 16, ef_construction = 64)"),
        guc="hnsw.ef_search", values=[20, 40, 80, 160, 320],
    ),
    Config(
        key="hnsw_halfvec", label="pgvector: HNSW on halfvec",
        table="t_vector", cast="halfvec(1536)", column="(embedding::halfvec(1536))",
        index_sql=("CREATE INDEX bench_idx ON t_vector USING hnsw ((embedding::halfvec(1536)) halfvec_cosine_ops) "
                   "WITH (m = 16, ef_construction = 64)"),
        guc="hnsw.ef_search", values=[20, 40, 80, 160, 320],
    ),
]


def run_queries(conn, sql: str, literals: list[str]) -> tuple[list[list[int]], list[float]]:
    found: list[list[int]] = []
    ms: list[float] = []
    with conn.cursor() as cur:
        for lit in literals:
            t0 = time.perf_counter()
            cur.execute(sql, (lit,), prepare=True)
            rows = cur.fetchall()
            ms.append((time.perf_counter() - t0) * 1000.0)
            found.append([r[0] for r in rows])
    return found, ms


def bench_config(cfg: Config, literals: list[str], gt: np.ndarray) -> dict:
    notices: list[str] = []
    with connect() as conn:
        conn.add_notice_handler(lambda d: notices.append(d.message_primary))
        conn.execute("DROP INDEX IF EXISTS bench_idx")
        conn.execute("SET maintenance_work_mem = '4GB'")
        conn.execute("SET max_parallel_maintenance_workers = 8")
        print(f"[{cfg.key}] building index ...", flush=True)
        t0 = time.monotonic()
        conn.execute(cfg.index_sql)
        build_s = time.monotonic() - t0
        conn.execute(f"ANALYZE {cfg.table}")
        index_bytes = conn.execute("SELECT pg_relation_size('bench_idx')").fetchone()[0]
        table_bytes = conn.execute(f"SELECT pg_table_size('{cfg.table}')").fetchone()[0]
        print(f"[{cfg.key}] built in {build_s:.1f}s, index {index_bytes / 2**30:.2f} GiB", flush=True)

        settings = None
        if cfg.guc.startswith("prism."):
            try:
                rows = conn.execute("SELECT * FROM prism_index_settings('bench_idx')").fetchall()
                settings = [list(map(str, r)) for r in rows]
            except Exception as e:  # noqa: BLE001 - informational only
                settings = [f"unavailable: {e}"]

        sql = f"SELECT id FROM {cfg.table} ORDER BY {cfg.column} <=> %s::{cfg.cast} LIMIT {K}"
        plan = "\n".join(r[0] for r in conn.execute(f"EXPLAIN (COSTS OFF) {sql}", (literals[0],)).fetchall())
        if "bench_idx" not in plan:
            raise RuntimeError(f"{cfg.key}: planner does not use the index:\n{plan}")

        # Warm the caches once at the widest setting, untimed.
        conn.execute(f"SET {cfg.guc} = {max(cfg.values)}")
        run_queries(conn, sql, literals)

        sweep = []
        for v in cfg.values:
            conn.execute(f"SET {cfg.guc} = {v}")
            found, ms = run_queries(conn, sql, literals)
            point = {"setting": v, "recall_at_10": recall_at_k(found, gt, K), **latency_stats(ms)}
            sweep.append(point)
            print(f"[{cfg.key}] {cfg.guc}={v}: recall@10={point['recall_at_10']:.4f} "
                  f"p50={point['p50_ms']:.2f}ms p95={point['p95_ms']:.2f}ms", flush=True)
        conn.execute("DROP INDEX bench_idx")

    return {**asdict(cfg), "build_s": build_s, "index_bytes": index_bytes, "table_bytes": table_bytes,
            "plan": plan, "build_notices": notices, "prism_settings": settings, "sweep": sweep}


def environment() -> dict:
    with connect() as conn:
        versions = dict(conn.execute(
            "SELECT extname, extversion FROM pg_extension WHERE extname IN ('vector','pg_vectorsearch')").fetchall())
        pg = conn.execute("SHOW server_version").fetchone()[0]
    info = subprocess.run(["docker", "info", "--format", "{{.NCPU}} {{.MemTotal}}"],
                          capture_output=True, text=True).stdout.split()
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout
    return {"postgres": pg, "extensions": versions, "docker_cpus": int(info[0]),
            "docker_mem_gib": round(int(info[1]) / 2**30, 1), "host": chip.strip(),
            "host_os": platform.platform(), "k": K}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="config keys to run (default: all)")
    ap.add_argument("--queries", type=int, default=1000)
    args = ap.parse_args()

    start_container()
    queries = np.load(DATA / "queries.npy")[: args.queries]
    gt = np.load(DATA / "gt.npy")[: args.queries]
    literals = [vector_literal(q) for q in queries]

    results = json.loads(OUT.read_text()) if OUT.exists() else {"configs": {}}
    results["environment"] = environment()
    results["dataset"] = json.loads((DATA / "meta.json").read_text())
    for cfg in CONFIGS:
        if args.only and cfg.key not in args.only:
            continue
        results["configs"][cfg.key] = bench_config(cfg, literals, gt)
        RESULTS.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(results, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

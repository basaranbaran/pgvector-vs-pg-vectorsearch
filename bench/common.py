"""Shared helpers: paths, the Postgres container, binary COPY encoding and metrics."""

from __future__ import annotations

import os
import struct
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import psycopg

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

IMAGE = "pgvbench:pg18"
CONTAINER = "pgvbench"
VOLUME = "pgvbench-data"
PORT = int(os.environ.get("PGVBENCH_PORT", "55432"))
# Throwaway local container; the password never leaves this machine.
PASSWORD = os.environ.get("PGVBENCH_PASSWORD", "bench")
DSN = f"host=127.0.0.1 port={PORT} user=postgres password={PASSWORD} dbname=postgres"

COPY_HEADER = b"PGCOPY\n\xff\r\n\x00" + struct.pack(">ii", 0, 0)
COPY_TRAILER = struct.pack(">h", -1)


def docker(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *args], check=check, capture_output=True, text=True)


def start_container() -> None:
    """Start the benchmark container (idempotent) and wait for Postgres."""
    running = docker("ps", "-q", "-f", f"name=^{CONTAINER}$").stdout.strip()
    if not running:
        exists = docker("ps", "-aq", "-f", f"name=^{CONTAINER}$").stdout.strip()
        if exists:
            docker("start", CONTAINER)
        else:
            docker(
                "run", "-d", "--name", CONTAINER,
                "-p", f"127.0.0.1:{PORT}:5432",
                "--shm-size=5g",
                "-e", f"POSTGRES_PASSWORD={PASSWORD}",
                "-v", f"{VOLUME}:/var/lib/postgresql",
                IMAGE,
            )
    deadline = time.monotonic() + 120
    while True:
        try:
            with psycopg.connect(DSN, connect_timeout=3) as conn:
                conn.execute("SELECT 1")
            return
        except psycopg.OperationalError:
            if time.monotonic() > deadline:
                raise
            time.sleep(1)


def restart_container() -> None:
    """Restart Postgres so every index starts from the same cold state."""
    docker("restart", CONTAINER)
    start_container()


def connect() -> psycopg.Connection:
    return psycopg.connect(DSN, autocommit=True)


def encode_copy_rows(ids: np.ndarray, vectors: np.ndarray) -> bytes:
    """Encode (bigint id, vector) rows in Postgres binary COPY format.

    The payload is pgvector's binary send/recv layout: int16 dim, int16 unused, float4[dim].
    """
    n, dim = vectors.shape
    row = np.dtype([
        ("nfields", ">i2"), ("id_len", ">i4"), ("id", ">i8"),
        ("vec_len", ">i4"), ("dim", ">i2"), ("unused", ">i2"),
        ("v", ">f4", (dim,)),
    ])
    out = np.empty(n, dtype=row)
    out["nfields"] = 2
    out["id_len"] = 8
    out["id"] = ids
    out["vec_len"] = 4 + 4 * dim
    out["dim"] = dim
    out["unused"] = 0
    out["v"] = vectors
    return out.tobytes()


def iter_copy_stream(ids: np.ndarray, vectors: np.ndarray, chunk: int = 5000) -> Iterator[bytes]:
    yield COPY_HEADER
    for start in range(0, len(ids), chunk):
        yield encode_copy_rows(ids[start:start + chunk], vectors[start:start + chunk])
    yield COPY_TRAILER


def vector_literal(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in v.tolist()) + "]"


def recall_at_k(found: list[list[int]], truth: np.ndarray, k: int) -> float:
    """Mean fraction of the true top-k ids present in each returned list."""
    hits = 0
    for got, exact in zip(found, truth, strict=True):
        hits += len(set(got[:k]) & set(exact[:k].tolist()))
    return hits / (k * len(found))


def latency_stats(ms: list[float]) -> dict[str, float]:
    a = np.asarray(ms, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "mean_ms": float(a.mean()),
        "qps_1client": float(1000.0 / a.mean()),
    }

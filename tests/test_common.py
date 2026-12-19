import struct

import numpy as np

from bench.common import COPY_HEADER, encode_copy_rows, latency_stats, recall_at_k, vector_literal
from bench.prepare import exact_topk


def test_copy_row_layout() -> None:
    vecs = np.array([[1.0, -2.5, 0.25]], dtype=np.float32)
    raw = encode_copy_rows(np.array([42]), vecs)
    nfields, id_len, id_, vec_len, dim, unused = struct.unpack(">hiqihh", raw[:22])
    assert (nfields, id_len, id_, vec_len, dim, unused) == (2, 8, 42, 16, 3, 0)
    assert struct.unpack(">3f", raw[22:]) == (1.0, -2.5, 0.25)
    assert COPY_HEADER.startswith(b"PGCOPY\n\xff\r\n\x00") and len(COPY_HEADER) == 19


def test_recall_at_k() -> None:
    truth = np.array([[1, 2, 3], [4, 5, 6]])
    assert recall_at_k([[1, 2, 3], [4, 9, 8]], truth, 3) == 4 / 6


def test_exact_topk_matches_bruteforce() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(size=(500, 16)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    q = base[:7] + 0.01
    got = exact_topk(base, q, 5, block=3)
    want = np.argsort(-(q @ base.T), axis=1)[:, :5]
    assert (got == want).all()


def test_latency_stats_and_literal() -> None:
    s = latency_stats([1.0, 2.0, 3.0, 4.0])
    assert s["p50_ms"] == 2.5 and abs(s["qps_1client"] - 400.0) < 1e-9
    assert vector_literal(np.array([0.5, -1.0], dtype=np.float32)) == "[0.5,-1]"

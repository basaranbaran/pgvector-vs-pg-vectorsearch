"""Load the base vectors into two tables.

t_vector: a plain pgvector table, default column storage, as most existing apps have it.
t_vec32:  pg_vectorsearch's own vec32 type with STORAGE PLAIN, as its README recommends.
"""

from __future__ import annotations

import time

import numpy as np

from bench.common import DATA, connect, iter_copy_stream, start_container


def main() -> None:
    base = np.load(DATA / "base.npy", mmap_mode="r")
    n, dim = base.shape
    ids = np.arange(n, dtype=np.int64)
    start_container()
    with connect() as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute("CREATE EXTENSION IF NOT EXISTS pg_vectorsearch")
        conn.execute("DROP TABLE IF EXISTS t_vector, t_vec32")
        conn.execute(f"CREATE TABLE t_vector (id bigint PRIMARY KEY, embedding vector({dim}))")
        conn.execute(f"CREATE TABLE t_vec32 (id bigint PRIMARY KEY, embedding vec32({dim}) STORAGE PLAIN)")

        t0 = time.monotonic()
        with conn.cursor() as cur, cur.copy("COPY t_vector (id, embedding) FROM STDIN (FORMAT BINARY)") as cp:
            for i, block in enumerate(iter_copy_stream(ids, np.asarray(base))):
                cp.write(block)
                if i % 20 == 0:
                    print(f"t_vector: ~{min(i * 5000, n)} rows", flush=True)
        print(f"t_vector loaded in {time.monotonic() - t0:.0f}s")

        t0 = time.monotonic()
        conn.execute("INSERT INTO t_vec32 SELECT id, embedding::vec32 FROM t_vector")
        print(f"t_vec32 loaded in {time.monotonic() - t0:.0f}s")

        conn.execute("VACUUM (ANALYZE) t_vector")
        conn.execute("VACUUM (ANALYZE) t_vec32")
        for t in ("t_vector", "t_vec32"):
            rows, size = conn.execute(
                f"SELECT count(*), pg_size_pretty(pg_table_size('{t}')) FROM {t}").fetchone()
            print(f"{t}: {rows} rows, table+toast {size}")
        # Sanity check: the stored vector equals the source vector.
        got = conn.execute("SELECT embedding::text FROM t_vector WHERE id = 7").fetchone()[0]
        stored = np.array([float(x) for x in got.strip("[]").split(",")], dtype=np.float32)
        assert np.allclose(stored, base[7], atol=1e-6), "COPY round trip mismatch"
        # vec32 prints only 6 significant digits, so compare the stored bytes instead of text.
        diff = conn.execute(
            "SELECT count(*) FROM t_vector v JOIN t_vec32 w USING (id) "
            "WHERE vector_send(v.embedding) <> vector_send(w.embedding::vector)").fetchone()[0]
        assert diff == 0, f"{diff} vec32 rows differ from vector"
        print("round trip ok")


if __name__ == "__main__":
    main()

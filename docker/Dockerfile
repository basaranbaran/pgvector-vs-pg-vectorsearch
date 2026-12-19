# PostgreSQL 18 with pgvector (from the base image) and pg_vectorsearch v0.3.0 built from source.
FROM pgvector/pgvector:pg18

ARG PGVS_REF=v0.3.0

RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        build-essential ca-certificates git meson ninja-build pkg-config \
        postgresql-server-dev-18 libopenblas-dev; \
    git clone --depth 1 --branch "${PGVS_REF}" https://github.com/timescale/pg_vectorsearch.git /tmp/pgvs; \
    cd /tmp/pgvs; \
    make install PG_CONFIG=/usr/lib/postgresql/18/bin/pg_config; \
    cd /; rm -rf /tmp/pgvs; \
    apt-get purge -y --auto-remove build-essential git meson ninja-build pkg-config postgresql-server-dev-18; \
    rm -rf /var/lib/apt/lists/*

COPY postgresql.conf /etc/postgresql/postgresql.conf
CMD ["postgres", "-c", "config_file=/etc/postgresql/postgresql.conf"]

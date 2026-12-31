"""Persistence for the fixed, public CPU demonstration."""
import json
import os
import logging
from contextlib import contextmanager


SNAPSHOT_KEY = "autofuse:cpu:v2"


def training_configs():
    """Cover both thread counts across the seven native operations."""
    from app.tuning.search import generate_configs

    for operation in ("add", "subtract", "multiply", "relu", "absolute", "reduce_sum", "matmul"):
        sizes = range(8, 129, 8) if operation == "matmul" else (
            128, 256, 512, 768, 1024, 1536, 2048, 3072,
            4096, 6144, 8192, 12288, 16384, 24576, 32768, 65536,
        )
        for size in sizes:
            yield from generate_configs(operation, size, 2)


@contextmanager
def database():
    import certifi
    import psycopg

    with psycopg.connect(
        os.environ["DATABASE_URL"], sslmode="verify-full",
        sslrootcert=certifi.where(), connect_timeout=10, prepare_threshold=None,
    ) as connection:
        yield connection.cursor()


def cache():
    from redis import Redis

    url = os.getenv("REDIS_URL") or os.environ["KV_URL"]
    return Redis.from_url(url, socket_timeout=3, socket_connect_timeout=3)


def recent_runs(limit, observations=()):
    """Keep the last 100 measured configurations separate from training data."""
    key = "autofuse:runs:v1"
    with cache() as client:
        with client.pipeline() as pipe:
            if observations:
                pipe.lpush(key, *(json.dumps(record) for record in observations))
                pipe.ltrim(key, 0, 99)
            pipe.lrange(key, 0, limit - 1)
            return [json.loads(row) for row in pipe.execute()[-1]]


def readiness():
    checks = {}
    try:
        with database() as cursor:
            cursor.execute("SELECT 1")
            checks["database"] = cursor.fetchone()[0] == 1
    except Exception as error:
        logging.warning("Postgres readiness failed: %s", type(error).__name__)
        checks["database"] = False
    try:
        with cache() as client:
            checks["redis"] = client.ping()
    except Exception as error:
        logging.warning("Redis readiness failed: %s", type(error).__name__)
        checks["redis"] = False
    return {"status": "ok" if all(checks.values()) else "degraded", "checks": checks}


def snapshot(build):
    """Serialize initialization across cold starts, storing one model per version."""
    from app.tuning import dataset, model

    paths = (dataset.DATASET_PATH, model.METADATA_PATH, model.MODEL_PATH)
    if model.MODEL_PATH.exists():
        return False
    if not os.getenv("DATABASE_URL"):
        build()
        return True
    key = SNAPSHOT_KEY
    payload = None
    try:
        with cache() as client:
            payload = client.get(key)
    except Exception:
        pass  # PostgreSQL remains authoritative when Redis is unavailable.
    trained = False
    if not payload:
        with database() as cursor:
            cursor.execute("SELECT pg_advisory_xact_lock(508121)")
            cursor.execute("CREATE TABLE IF NOT EXISTS autofuse_snapshots (id text PRIMARY KEY, payload text NOT NULL)")
            cursor.execute("SELECT payload FROM autofuse_snapshots WHERE id = %s", (key,))
            row = cursor.fetchone()
            if row:
                payload = row[0]
            else:
                build()
                payload = json.dumps([path.read_text() for path in paths])
                cursor.execute("INSERT INTO autofuse_snapshots VALUES (%s, %s)", (key, payload))
                trained = True
        try:
            with cache() as client:
                client.setex(key, 3600, payload)
        except Exception:
            pass
    if not trained:
        for path, content in zip(paths, json.loads(payload), strict=True):
            path.write_text(content)
    return trained

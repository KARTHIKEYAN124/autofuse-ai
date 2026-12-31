CREATE TABLE IF NOT EXISTS benchmark_observations (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    operation VARCHAR(64) NOT NULL,
    backend VARCHAR(32) NOT NULL,
    workload_size INTEGER NOT NULL CHECK (workload_size > 0),
    threads INTEGER NOT NULL CHECK (threads > 0),
    tile_size INTEGER NOT NULL CHECK (tile_size > 0),
    median_seconds DOUBLE PRECISION NOT NULL CHECK (median_seconds > 0),
    samples JSONB NOT NULL,
    numerically_validated BOOLEAN NOT NULL,
    record JSONB NOT NULL
);

CREATE INDEX IF NOT EXISTS benchmark_observations_created_at_idx
    ON benchmark_observations(created_at DESC);

CREATE TABLE IF NOT EXISTS api_identities (
    id BIGSERIAL PRIMARY KEY,
    key_hash VARCHAR(128) NOT NULL UNIQUE,
    role VARCHAR(32) NOT NULL DEFAULT 'demo',
    active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

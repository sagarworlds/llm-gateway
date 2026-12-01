-- One row per metered request. Timestamps are Unix milliseconds (UTC) so that
-- range filters are plain integer comparisons.
CREATE TABLE usage_records (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    client            TEXT    NOT NULL,
    provider          TEXT    NOT NULL,
    model             TEXT    NOT NULL,
    prompt_tokens     INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    cost_usd          REAL    NOT NULL,
    cache_hit         INTEGER NOT NULL DEFAULT 0,
    latency_ms        INTEGER NOT NULL,
    at_ms             INTEGER NOT NULL
);

CREATE INDEX idx_usage_records_at ON usage_records (at_ms);
CREATE INDEX idx_usage_records_client_at ON usage_records (client, at_ms);

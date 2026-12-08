-- The spyre-dashboard Defects page's GitHub issue snapshot. A periodic spyre-frameworks Jenkins job
-- (on an agent that reaches the internal GitHub) reads the issues with the page's own
-- GraphQL queries and writes these tables; the dashboard reads only them (spyre-dashboard design
-- docs/designs/0001-defects-from-clickhouse). Written by spyre-dashboard backend/scripts/sync_defects.py,
-- not by this package, so there is no schema.py model.

-- One row per issue version: the job re-writes an issue whenever it sees it, and the newest synced_at
-- wins. is_deleted = 1 hides an issue that was transferred, deleted, or whose repo left the config.
-- Rows hold the normalized, un-enriched issue: the page's phase and severity rules stay in the dashboard.
CREATE TABLE IF NOT EXISTS defects_issues
(
    host             LowCardinality(String),           -- the GitHub host the issue lives on
    owner            LowCardinality(String),
    repo             LowCardinality(String),
    number           UInt32,
    title            String,
    url              String,
    state            LowCardinality(String),           -- OPEN | CLOSED
    created_at       DateTime64(3, 'UTC'),
    updated_at       DateTime64(3, 'UTC'),             -- GitHub updatedAt
    author           String DEFAULT '',
    assignees        Array(String),
    labels           Array(String),
    milestone        String DEFAULT '',
    issue_type       String DEFAULT '',
    blocked_by_count UInt16 DEFAULT 0,
    blocking_count   UInt16 DEFAULT 0,
    linked_prs       String DEFAULT '[]',              -- JSON list of the linked PR dicts the page renders
    is_deleted       UInt8 DEFAULT 0,
    synced_at        DateTime64(3, 'UTC'),             -- version: when the job wrote the row
    sync_run_id      UUID,
    audit_uuid       UUID DEFAULT generateUUIDv7(),
    audit_timestamp  DateTime64(3) DEFAULT now64(3),

    CONSTRAINT chk_state CHECK state IN ('OPEN', 'CLOSED')
)
ENGINE = ReplacingMergeTree(synced_at, is_deleted)
ORDER BY (host, owner, repo, number);

-- One row per repo per job run: the page's freshness, its per-repo errors, and the next run's cursor.
CREATE TABLE IF NOT EXISTS defects_sync_runs
(
    sync_run_id      UUID,
    started_at       DateTime64(3, 'UTC'),
    finished_at      DateTime64(3, 'UTC'),
    host             LowCardinality(String),
    owner            LowCardinality(String),
    repo             LowCardinality(String),
    mode             LowCardinality(String),           -- full | incremental
    status           LowCardinality(String),           -- ok | error
    error            String DEFAULT '',                -- HTTP status and a short message; never a token
    since_cursor     Nullable(DateTime64(3, 'UTC')),   -- filterBy.since this run used
    max_updated_at   Nullable(DateTime64(3, 'UTC')),   -- the next run's cursor (advances only on ok)
    issues_seen      UInt32 DEFAULT 0,
    rows_written     UInt32 DEFAULT 0,
    tombstones       UInt32 DEFAULT 0,
    graphql_calls    UInt16 DEFAULT 0,
    auth_source      LowCardinality(String) DEFAULT '', -- app | pat | token
    job_url          String DEFAULT '',                -- the Jenkins build
    audit_uuid       UUID DEFAULT generateUUIDv7(),
    audit_timestamp  DateTime64(3) DEFAULT now64(3),

    CONSTRAINT chk_mode CHECK mode IN ('full', 'incremental'),
    CONSTRAINT chk_status CHECK status IN ('ok', 'error')
)
ENGINE = MergeTree()
ORDER BY (owner, repo, started_at)
TTL toDateTime(started_at) + INTERVAL 90 DAY;

-- The page's trend points, one per job run (it replaces a Redis list that a flush lost).
CREATE TABLE IF NOT EXISTS defects_history
(
    taken_at         DateTime64(3, 'UTC'),
    programme_id     LowCardinality(String),           -- the programme id in defects_repos.yaml, e.g. spyre-2.0
    point            String,                           -- JSON, as the dashboard's build_history_point() returns it
    sync_run_id      UUID,
    audit_uuid       UUID DEFAULT generateUUIDv7(),
    audit_timestamp  DateTime64(3) DEFAULT now64(3)
)
ENGINE = MergeTree()
ORDER BY (programme_id, taken_at);

-- Per repo: the latest run, and the last run that succeeded (the data's age on the page).
CREATE VIEW IF NOT EXISTS v_defects_repo_freshness AS
SELECT
    host,
    owner,
    repo,
    argMax(status, started_at)                   AS last_status,
    argMax(error, started_at)                    AS last_error,
    argMax(job_url, started_at)                  AS last_job_url,
    max(started_at)                              AS last_started_at,
    maxIf(finished_at, status = 'ok')            AS last_ok_at,
    maxIf(finished_at, status = 'ok' AND mode = 'full') AS last_ok_full_at,
    argMaxIf(max_updated_at, finished_at, status = 'ok') AS cursor
FROM defects_sync_runs
GROUP BY host, owner, repo;

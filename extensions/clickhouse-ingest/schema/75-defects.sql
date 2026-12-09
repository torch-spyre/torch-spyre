-- The spyre-dashboard Defects page's GitHub issues. A periodic spyre-frameworks Jenkins job (on an agent
-- that reaches the internal GitHub) reads them with the page's own GraphQL queries and writes these tables;
-- the dashboard reads only the two views (spyre-dashboard design docs/designs/0001-defects-from-clickhouse).
-- Written by spyre-dashboard backend/scripts/sync_defects.py, not by this package, so there is no schema.py
-- model. The model follows the dashboard team's prototype: every version of an issue is kept, and a row is
-- written only when the issue's content_hash changes.

-- One row per observed version of an issue.
CREATE TABLE IF NOT EXISTS defect_issue_versions
(
    host             LowCardinality(String),               -- the GitHub host the issue lives on
    repo_full        String,                               -- owner/name
    number           UInt32,
    observed_at      DateTime64(3, 'UTC'),                 -- when the job saw this version
    content_hash     String,                               -- hash of the fields below; unchanged = no new row
    state            LowCardinality(String),               -- OPEN | CLOSED | DELETED (transferred, deleted, or repo left the config)
    title            String,
    url              String,
    author           String DEFAULT '',
    assignees        Array(String),
    labels           Array(String),
    milestone        String DEFAULT '',
    issue_type       LowCardinality(String) DEFAULT '',
    blocked_by_count UInt16 DEFAULT 0,
    blocking_count   UInt16 DEFAULT 0,
    linked_prs       String DEFAULT '[]',                  -- JSON list of the linked PR dicts the page renders
    created_at       Nullable(DateTime64(3, 'UTC')),
    updated_at       Nullable(DateTime64(3, 'UTC')),       -- GitHub updatedAt
    ingest_run       String DEFAULT '',                    -- defect_ingest_runs.run_id
    props            Map(LowCardinality(String), String),  -- extension bag for later fields
    audit_uuid       UUID DEFAULT generateUUIDv7(),
    audit_timestamp  DateTime64(3) DEFAULT now64(3),

    CONSTRAINT chk_defect_state CHECK state IN ('OPEN', 'CLOSED', 'DELETED'),
    CONSTRAINT chk_defect_number CHECK number > 0
)
ENGINE = ReplacingMergeTree(observed_at)
ORDER BY (host, repo_full, number, observed_at);

-- One row per repo per job run: the page's freshness, its per-repo errors, and the next run's since.
CREATE TABLE IF NOT EXISTS defect_ingest_runs
(
    run_id           String,
    started_at       DateTime64(3, 'UTC'),
    finished_at      DateTime64(3, 'UTC'),
    host             LowCardinality(String),
    repo_full        String,
    status           LowCardinality(String),               -- ok | error
    error            String DEFAULT '',                    -- HTTP status and a short message; never a token
    since            Nullable(DateTime64(3, 'UTC')),       -- filterBy.since used; NULL = full load
    fetched          UInt32 DEFAULT 0,                     -- issues GitHub returned
    changed          UInt32 DEFAULT 0,                     -- versions written
    job_url          String DEFAULT '',                    -- the Jenkins build
    audit_uuid       UUID DEFAULT generateUUIDv7(),
    audit_timestamp  DateTime64(3) DEFAULT now64(3),

    CONSTRAINT chk_defect_run_status CHECK status IN ('ok', 'error')
)
ENGINE = ReplacingMergeTree(finished_at)
ORDER BY (host, repo_full, started_at, run_id);

-- The newest version of each issue, with when it was first seen, last changed, and how many versions it has.
CREATE VIEW IF NOT EXISTS v_defect_issues_current AS
SELECT
    host,
    repo_full,
    number,
    argMax(content_hash, observed_at)     AS content_hash,
    argMax(state, observed_at)            AS state,
    argMax(title, observed_at)            AS title,
    argMax(url, observed_at)              AS url,
    argMax(author, observed_at)           AS author,
    argMax(assignees, observed_at)        AS assignees,
    argMax(labels, observed_at)           AS labels,
    argMax(milestone, observed_at)        AS milestone,
    argMax(issue_type, observed_at)       AS issue_type,
    argMax(blocked_by_count, observed_at) AS blocked_by_count,
    argMax(blocking_count, observed_at)   AS blocking_count,
    argMax(linked_prs, observed_at)       AS linked_prs,
    argMax(created_at, observed_at)       AS created_at,
    argMax(updated_at, observed_at)       AS updated_at,
    min(observed_at)                      AS first_seen_at,
    max(observed_at)                      AS last_changed_at,
    count()                               AS versions
FROM defect_issue_versions
GROUP BY host, repo_full, number;

-- Per repo: the latest run, the last ok run (the data's age on the page), and the last ok full load.
CREATE VIEW IF NOT EXISTS v_defect_ingest_status AS
SELECT
    host,
    repo_full,
    maxIf(started_at, status = 'ok')                    AS last_ok_at,
    maxIf(started_at, status = 'ok' AND since IS NULL)  AS last_ok_full_at,
    max(started_at)                                     AS last_attempt_at,
    argMax(status, started_at)                          AS last_status,
    argMax(error, started_at)                           AS last_error,
    argMax(job_url, started_at)                         AS last_job_url
FROM defect_ingest_runs
GROUP BY host, repo_full;

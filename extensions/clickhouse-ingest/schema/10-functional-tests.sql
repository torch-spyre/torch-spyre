-- Functional-test results, schema v2 -- a clean break from v1's test_runs/test_cases/run_properties
-- (and hf_/si_ mirrors). Rationale for every decision: docs/clickhouse_v2_functional_tests_schema.md
--
-- Bag-column convention, uniform with 20-artifacts.sql: `props` = Map, open-ended, never in a
-- key; `tags` = Array, a SET. test_cases.tags are the identity tags (hashed); run-context tags
-- (identity.RUN_CONTEXT_TAG_NAMESPACES: arch, tier, cadence) live on test_case_runs.tags instead.

CREATE TABLE IF NOT EXISTS test_cases
(
    ts           DateTime DEFAULT now(),

    -- uuid5 over (component, classname, name, sorted(identity tags)) -- derived, so one test
    -- reconciles across runs, arches and tiers; re-tagging mints a new id, so trend queries group
    -- on the plain triple, never test_case_id.
    test_case_id UUID,

    component    LowCardinality(String),
    classname    String,
    name         String,

    -- Replaces the run_properties EAV table. Array, not Map: a namespace (e.g. testtype) repeats.
    tags         Array(LowCardinality(String)),
    audit_uuid      UUID DEFAULT generateUUIDv7(),
    audit_timestamp DateTime64(3) DEFAULT now64(3),


    CONSTRAINT chk_component CHECK component != '',
    CONSTRAINT chk_name      CHECK name != ''
)
ENGINE = MergeTree()
ORDER BY (component, test_case_id);


CREATE TABLE IF NOT EXISTS test_case_runs
(
    ts           DateTime DEFAULT now(),

    -- run_id is uuid5 over (source, external_run_id, arch, test_type) -- derived, no cross-job threading.
    run_id      UUID,
    test_case_id UUID,

    -- Denormalized: a test_case_id hash input and the leading sort key for per-component pruning.
    component    LowCardinality(String),

    status       LowCardinality(String),
    duration_s   Float32,
    fail_message String DEFAULT '',

    -- Per-execution incidentals; run-scoped data belongs on artifact_results, test-scoped on test_cases.tags.
    props        Map(LowCardinality(String), String),
    -- Run-context tags this execution carried (testtype__<tier>, platform__<arch>): tier
    -- membership is a fact of the run, and a shared test_case_id row cannot hold every tier's set.
    tags         Array(LowCardinality(String)),
    -- Numbers the test recorded as `metric.<name>` JUnit properties (latency, cpu time, scores).
    -- Per execution, so on the run row; strings go to props as `result.<name>`.
    measurements Map(LowCardinality(String), Float64),
    audit_uuid      UUID DEFAULT generateUUIDv7(),
    audit_timestamp DateTime64(3) DEFAULT now64(3),


    -- The sort key prunes a run_id-only lookup to parts, not granules; this measured a 5-6x
    -- row-read cut (docs/clickhouse_v2_views.md). Relies on one run belonging to one component.
    INDEX idx_run_id run_id TYPE bloom_filter(0.01) GRANULARITY 1,

    CONSTRAINT chk_status CHECK status IN
        ('passed','failed','error','skipped','xfail','xpass')
)
ENGINE = MergeTree()
-- Monthly parts are for retention (cheap DROP PARTITION); the ORDER BY prefix already prunes.
PARTITION BY toYYYYMM(ts)
ORDER BY (component, run_id, test_case_id);


-- Per-run case counters, maintained on insert -- computing them inline scanned ~213M rows/day on
-- prod. SummingMergeTree because a sharded run arrives as many XMLs in separate inserts.
CREATE TABLE IF NOT EXISTS run_case_counters
(
    run_id      UUID,
    component   LowCardinality(String),
    total_tests UInt64,
    passed      UInt64,
    failed      UInt64,
    errors      UInt64,
    skipped     UInt64,
    -- Split from failed/passed: an xfail is an expected failure.
    xfail       UInt64,
    xpass       UInt64,
    -- Of `passed`: an earlier attempt failed (retry, rerun or pytest-rerunfailures) and was replaced.
    recovered   UInt64
)
ENGINE = SummingMergeTree()
ORDER BY (run_id, component);

CREATE MATERIALIZED VIEW IF NOT EXISTS run_case_counters_mv TO run_case_counters AS
SELECT
    run_id,
    component,
    count()                        AS total_tests,
    countIf(status = 'passed')     AS passed,
    countIf(status = 'failed')     AS failed,
    countIf(status = 'error')      AS errors,
    countIf(status = 'skipped')    AS skipped,
    countIf(status = 'xfail')      AS xfail,
    countIf(status = 'xpass')      AS xpass,
    countIf(status = 'passed' AND (props['result.prior_status'] IN ('failed', 'error')
            OR toUInt32OrZero(props['result.reruns']) > 0)) AS recovered
FROM test_case_runs
GROUP BY run_id, component;

-- The MV fires on INSERT only; migrations/002 backfills rows written before it existed. Every
-- INSERT into run_case_counters names its columns, so adding one never breaks an older insert.


-- Distinct tests executed per component-month; read with uniqExactMerge, and the first and last run
-- ts with minMerge/maxMerge. Set and min/max states, so a repeated or overlapping insert (a rerun, a
-- backfill beside the MV) only merges and never double counts.
CREATE TABLE IF NOT EXISTS test_executed_monthly
(
    component LowCardinality(String),
    month     Date,
    tests     AggregateFunction(uniqExact, UUID),
    first_ts  AggregateFunction(min, DateTime),
    last_ts   AggregateFunction(max, DateTime)
)
ENGINE = AggregatingMergeTree()
ORDER BY (component, month);

CREATE MATERIALIZED VIEW IF NOT EXISTS test_executed_monthly_mv TO test_executed_monthly AS
SELECT
    component,
    toStartOfMonth(ts)          AS month,
    uniqExactState(test_case_id) AS tests,
    minState(ts)                AS first_ts,
    maxState(ts)                AS last_ts
FROM test_case_runs
GROUP BY component, month;

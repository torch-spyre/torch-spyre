-- Events of a cross-repo CI relay: a dispatch received, a gate rejection, a build stage reached, a result reported.
-- Written by .github/scripts/ingest_pytorch_dispatch.py for pytorch/pytorch's relay (CRCR, relay = 'pytorch'); not
-- PyTorch-specific, so another relay writes here under its own `relay` name.
-- Append-only, one row per event: a stage report never replaces the previous one, and a re-run of the relay workflow
-- (gha_run_attempt) keeps every attempt. The latest state per delivery and job is v_ci_relay_state.
-- Public data only: no PR title, no login and no raw payload. URLs are not stored; they follow from upstream_repo,
-- pr_number and run_key.
-- run_key is the key spyre_v2.pipeline_runs gives the relay's GitHub Actions workflow run,
-- 'gha:<owner>/<repo>/<run_id>#<attempt>' (gha_runs.run_key), so the run's duration, queue time and result join
-- there and its jobs join on pipeline_runs.parent_run_key. '' when the event came from no workflow run.
-- stage and progress carry no CHECK, so the vocabulary can grow without a migration. Today: stage '' (the dispatch
-- itself) | rejected | torch_build | torch_spyre_build | running_tests | completed; progress '' | in_progress |
-- completed | rejected.
-- The result columns are filled on a completed event from its result payload and are NULL on every other event;
-- payload keys without a column go to props as 'result.<key>'.
-- received_at is when the writer recorded the event; updated_at is the version of the state it reports, equal to
-- received_at for live rows and kept from the legacy row by the backfill (maintenance/backfill-ci-relay-events.sql).
CREATE TABLE IF NOT EXISTS ci_relay_events
(
    delivery_id         String,                              -- the relay's delivery id; '<event>-<run_id>' for a scheduled or manual run
    relay               LowCardinality(String),              -- pytorch
    event_type          LowCardinality(String) DEFAULT '',   -- pull_request | push | schedule | workflow_dispatch
    action              LowCardinality(String) DEFAULT '',   -- the upstream payload's action
    pr_event            LowCardinality(String) DEFAULT '',   -- opened | new_commit | reopened | closed | merged | <action>
    upstream_repo       LowCardinality(String) DEFAULT '',   -- owner/name of the repo that sent the dispatch
    pr_number           UInt32 DEFAULT 0,
    pr_base_ref         LowCardinality(String) DEFAULT '',
    pr_head_sha         String DEFAULT '',

    gha_run_id          UInt64 DEFAULT 0,
    gha_run_attempt     UInt16 DEFAULT 1,
    run_key             String DEFAULT '',
    job_name            LowCardinality(String) DEFAULT '',   -- '' for the dispatch itself; build_and_test
    stage               LowCardinality(String) DEFAULT '',
    progress            LowCardinality(String) DEFAULT '',

    pytorch_sha         String DEFAULT '',                   -- the upstream commit built
    torch_spyre_sha     String DEFAULT '',

    tests_total         Nullable(UInt32),
    tests_passed        Nullable(UInt32),
    tests_failed        Nullable(UInt32),
    tests_errors        Nullable(UInt32),
    tests_skipped       Nullable(UInt32),
    tests_xfailed       Nullable(UInt32),
    tests_xpassed       Nullable(UInt32),
    conclusion          LowCardinality(String) DEFAULT '',   -- success | failure on a completed event
    pytorch_build_s     Nullable(UInt32),
    torch_spyre_build_s Nullable(UInt32),
    tests_s             Nullable(UInt32),

    props               Map(LowCardinality(String), String), -- source (live | legacy_v1), writer, result.<key>
    received_at         DateTime64(3, 'UTC') DEFAULT now64(3),
    updated_at          DateTime64(3, 'UTC') DEFAULT now64(3),
    audit_uuid          UUID DEFAULT generateUUIDv7(),
    audit_timestamp     DateTime64(3) DEFAULT now64(3),

    CONSTRAINT chk_delivery CHECK delivery_id != '',
    CONSTRAINT chk_relay    CHECK match(relay, '^[a-z][a-z0-9_-]{0,31}$'),
    CONSTRAINT chk_attempt  CHECK gha_run_attempt >= 1,
    CONSTRAINT chk_run_key  CHECK run_key = '' OR startsWith(run_key, 'gha:')
)
ENGINE = MergeTree()
ORDER BY (delivery_id, job_name, received_at);


-- The latest event per relay, delivery and job: argMax over (updated_at, audit_timestamp), no FINAL. A re-run's newest
-- attempt wins. The Nullable result columns are read through a tuple so a NULL of the newest event is kept, not
-- skipped for an older attempt's value. first_received_at is the job's first event, attempts the attempts seen.
CREATE VIEW IF NOT EXISTS v_ci_relay_state AS
SELECT
    e.relay                                                               AS relay,
    e.delivery_id                                                         AS delivery_id,
    e.job_name                                                            AS job_name,
    argMax(e.event_type,      (e.updated_at, e.audit_timestamp))          AS event_type,
    argMax(e.action,          (e.updated_at, e.audit_timestamp))          AS action,
    argMax(e.pr_event,        (e.updated_at, e.audit_timestamp))          AS pr_event,
    argMax(e.upstream_repo,   (e.updated_at, e.audit_timestamp))          AS upstream_repo,
    argMax(e.pr_number,       (e.updated_at, e.audit_timestamp))          AS pr_number,
    argMax(e.pr_base_ref,     (e.updated_at, e.audit_timestamp))          AS pr_base_ref,
    argMax(e.pr_head_sha,     (e.updated_at, e.audit_timestamp))          AS pr_head_sha,
    argMax(e.gha_run_id,      (e.updated_at, e.audit_timestamp))          AS gha_run_id,
    argMax(e.gha_run_attempt, (e.updated_at, e.audit_timestamp))          AS gha_run_attempt,
    argMax(e.run_key,         (e.updated_at, e.audit_timestamp))          AS run_key,
    argMax(e.stage,           (e.updated_at, e.audit_timestamp))          AS stage,
    argMax(e.progress,        (e.updated_at, e.audit_timestamp))          AS progress,
    argMax(e.pytorch_sha,     (e.updated_at, e.audit_timestamp))          AS pytorch_sha,
    argMax(e.torch_spyre_sha, (e.updated_at, e.audit_timestamp))          AS torch_spyre_sha,
    argMax(e.conclusion,      (e.updated_at, e.audit_timestamp))          AS conclusion,
    argMax(tuple(e.tests_total),         (e.updated_at, e.audit_timestamp)).1 AS tests_total,
    argMax(tuple(e.tests_passed),        (e.updated_at, e.audit_timestamp)).1 AS tests_passed,
    argMax(tuple(e.tests_failed),        (e.updated_at, e.audit_timestamp)).1 AS tests_failed,
    argMax(tuple(e.tests_errors),        (e.updated_at, e.audit_timestamp)).1 AS tests_errors,
    argMax(tuple(e.tests_skipped),       (e.updated_at, e.audit_timestamp)).1 AS tests_skipped,
    argMax(tuple(e.tests_xfailed),       (e.updated_at, e.audit_timestamp)).1 AS tests_xfailed,
    argMax(tuple(e.tests_xpassed),       (e.updated_at, e.audit_timestamp)).1 AS tests_xpassed,
    argMax(tuple(e.pytorch_build_s),     (e.updated_at, e.audit_timestamp)).1 AS pytorch_build_s,
    argMax(tuple(e.torch_spyre_build_s), (e.updated_at, e.audit_timestamp)).1 AS torch_spyre_build_s,
    argMax(tuple(e.tests_s),             (e.updated_at, e.audit_timestamp)).1 AS tests_s,
    min(e.received_at)                                                    AS first_received_at,
    max(e.updated_at)                                                     AS updated_at,
    uniqExact(e.gha_run_attempt)                                          AS attempts,
    count()                                                               AS events
FROM ci_relay_events AS e  -- qualified: the aliases above would shadow the columns
GROUP BY e.relay, e.delivery_id, e.job_name;


-- Deliveries per relay and ISO week (Monday, UTC) of their first event. dispatches counts the relay's own deliveries;
-- scheduled and manual count the nightly runs this repo starts itself (no relay payload), so they never inflate the
-- relay's volume. rejected: the build gate turned the delivery down; built: it reached a build stage.
CREATE VIEW IF NOT EXISTS v_crcr_dispatch_weekly AS
SELECT
    relay,
    toMonday(first_at, 'UTC')                                         AS week,
    countIf(event_type NOT IN ('schedule', 'workflow_dispatch'))      AS dispatches,
    countIf(event_type = 'pull_request')                              AS pr_dispatches,
    countIf(event_type = 'push')                                      AS push_dispatches,
    countIf(pr_event = 'opened')                                      AS opened,
    countIf(pr_event = 'new_commit')                                  AS new_commit,
    countIf(pr_event = 'reopened')                                    AS reopened,
    countIf(pr_event = 'closed')                                      AS closed,
    countIf(pr_event = 'merged')                                      AS merged,
    countIf(event_type = 'schedule')                                  AS scheduled,
    countIf(event_type = 'workflow_dispatch')                         AS manual,
    countIf(rejected = 1)                                             AS rejected,
    countIf(built = 1)                                                AS built
FROM
(
    SELECT r.relay AS relay, r.delivery_id AS delivery_id,
           min(r.received_at)                                                       AS first_at,
           argMin(r.event_type, (r.received_at, r.audit_timestamp))                 AS event_type,
           argMaxIf(r.pr_event, (r.updated_at, r.audit_timestamp), r.pr_event != '') AS pr_event,
           max(r.stage = 'rejected')                                                AS rejected,
           max(r.stage IN ('torch_build', 'torch_spyre_build', 'running_tests', 'completed')) AS built
    FROM ci_relay_events AS r
    GROUP BY r.relay, r.delivery_id
)
GROUP BY relay, week;


-- Completed results per relay and ISO week of the result: the newest completed event per delivery and job, so a
-- re-run counts once, with its latest attempt. Minutes run from the delivery's first event (the dispatch, or the first
-- stage of a run with no dispatch) to the result. Median: quantileExactInclusive (the mean of the two middle values on
-- an even count); p90: the lower-rank value at index int(0.9 * (n - 1)) of the sorted minutes, as in 92. A week with no
-- rows has no row.
CREATE VIEW IF NOT EXISTS v_crcr_results_weekly AS
SELECT
    relay,
    toMonday(completed_at, 'UTC')                                     AS week,
    count()                                                           AS results,
    countIf(conclusion = 'success')                                   AS succeeded,
    countIf(conclusion = 'failure')                                   AS failed,
    countIf(conclusion NOT IN ('success', 'failure'))                 AS other,
    countIf(event_type NOT IN ('schedule', 'workflow_dispatch'))      AS from_dispatches,
    countIf(event_type = 'schedule')                                  AS from_schedule,
    quantileExactInclusive(0.5)(minutes)                              AS result_min_median,
    arraySort(groupArray(minutes))[toUInt32(0.9 * (count() - 1)) + 1] AS result_min_p90,
    quantileExactInclusive(0.5)(ifNull(tests_total, 0))               AS tests_total_median,
    sum(ifNull(tests_failed, 0))                                      AS tests_failed_sum
FROM
(
    SELECT c.relay AS relay, c.delivery_id AS delivery_id, c.completed_at AS completed_at, c.conclusion AS conclusion,
           c.tests_total AS tests_total, c.tests_failed AS tests_failed, d.event_type AS event_type,
           greatest(dateDiff('millisecond', d.first_at, c.completed_at), 0) / 60000. AS minutes
    FROM
    (
        SELECT r.relay AS relay, r.delivery_id AS delivery_id, r.job_name AS job_name,
               max(r.received_at)                                             AS completed_at,
               argMax(r.conclusion, (r.updated_at, r.audit_timestamp))        AS conclusion,
               argMax(tuple(r.tests_total), (r.updated_at, r.audit_timestamp)).1  AS tests_total,
               argMax(tuple(r.tests_failed), (r.updated_at, r.audit_timestamp)).1 AS tests_failed
        FROM ci_relay_events AS r
        WHERE r.stage = 'completed'
        GROUP BY r.relay, r.delivery_id, r.job_name
    ) AS c
    INNER JOIN
    (
        SELECT r.relay AS relay, r.delivery_id AS delivery_id, min(r.received_at) AS first_at,
               argMin(r.event_type, (r.received_at, r.audit_timestamp)) AS event_type
        FROM ci_relay_events AS r
        GROUP BY r.relay, r.delivery_id
    ) AS d ON c.relay = d.relay AND c.delivery_id = d.delivery_id
)
GROUP BY relay, week;


-- Upstream PRs merged to main per relay and month (UTC) of the merge dispatch, and how far their builds got. A PR is
-- counted once per month however many merge dispatches it sent; built, completed and succeeded count PRs whose merge
-- delivery reached that point (any job, latest attempt).
CREATE VIEW IF NOT EXISTS v_crcr_merged_to_main_monthly AS
SELECT
    relay,
    upstream_repo,
    toStartOfMonth(merged_at, 'UTC')                                  AS month,
    uniqExact(pr_number)                                              AS merged_to_main,
    uniqExactIf(pr_number, built = 1)                                 AS built,
    uniqExactIf(pr_number, completed = 1)                             AS completed,
    uniqExactIf(pr_number, succeeded = 1)                             AS succeeded,
    uniqExactIf(pr_number, rejected = 1)                              AS rejected
FROM
(
    SELECT r.relay AS relay, r.delivery_id AS delivery_id,
           argMaxIf(r.upstream_repo, (r.updated_at, r.audit_timestamp), r.upstream_repo != '') AS upstream_repo,
           argMaxIf(r.pr_number, (r.updated_at, r.audit_timestamp), r.pr_number != 0)         AS pr_number,
           min(r.received_at)                                                                  AS merged_at,
           max(r.stage IN ('torch_build', 'torch_spyre_build', 'running_tests', 'completed'))  AS built,
           max(r.stage = 'completed')                                                          AS completed,
           argMaxIf(r.conclusion, (r.updated_at, r.audit_timestamp), r.stage = 'completed') = 'success' AS succeeded,
           max(r.stage = 'rejected')                                                           AS rejected
    FROM ci_relay_events AS r
    GROUP BY r.relay, r.delivery_id
    HAVING max(r.pr_event = 'merged' AND r.pr_base_ref = 'main') = 1
)
GROUP BY relay, upstream_repo, month;


-- The newest completed result per relay, upstream PR and head SHA, for triage automation that would otherwise ask the
-- GitHub API. pytorch_sha is the commit actually built: for a merge it is the base branch's head, not pr_head_sha.
CREATE VIEW IF NOT EXISTS v_crcr_pr_latest AS
SELECT
    e.relay                                                               AS relay,
    e.upstream_repo                                                       AS upstream_repo,
    e.pr_number                                                           AS pr_number,
    e.pr_head_sha                                                         AS pr_head_sha,
    argMax(e.delivery_id,     (e.updated_at, e.audit_timestamp))          AS delivery_id,
    argMax(e.job_name,        (e.updated_at, e.audit_timestamp))          AS job_name,
    argMax(e.run_key,         (e.updated_at, e.audit_timestamp))          AS run_key,
    argMax(e.pr_event,        (e.updated_at, e.audit_timestamp))          AS pr_event,
    argMax(e.pr_base_ref,     (e.updated_at, e.audit_timestamp))          AS pr_base_ref,
    argMax(e.pytorch_sha,     (e.updated_at, e.audit_timestamp))          AS pytorch_sha,
    argMax(e.torch_spyre_sha, (e.updated_at, e.audit_timestamp))          AS torch_spyre_sha,
    argMax(e.conclusion,      (e.updated_at, e.audit_timestamp))          AS conclusion,
    argMax(tuple(e.tests_total),  (e.updated_at, e.audit_timestamp)).1    AS tests_total,
    argMax(tuple(e.tests_failed), (e.updated_at, e.audit_timestamp)).1    AS tests_failed,
    argMax(tuple(e.tests_errors), (e.updated_at, e.audit_timestamp)).1    AS tests_errors,
    max(e.received_at)                                                    AS completed_at,
    count()                                                               AS results
FROM ci_relay_events AS e  -- qualified: the aliases above would shadow the columns
WHERE e.stage = 'completed' AND e.pr_number != 0
GROUP BY e.relay, e.upstream_repo, e.pr_number, e.pr_head_sha;

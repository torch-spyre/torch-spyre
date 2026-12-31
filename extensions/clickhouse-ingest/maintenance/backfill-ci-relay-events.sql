-- One-off: copy the legacy CRCR rows (v1 pytorch_ci_dispatches, on the dev server) into ci_relay_events.
-- Not a migration: the source is another server, read through the `crcr_legacy` named collection (host, port, user,
-- password, database of the dev server; created once by an admin, so no query text carries the password). Use
-- remote() instead of remoteSecure() when the collection's port is a plain one.
-- Run against the v2 database as a login with INSERT and SELECT on ci_relay_events, SELECT on the view and
-- NAMED COLLECTION access to crcr_legacy:
--     clickhouse client --database spyre_v2 --multiquery < maintenance/backfill-ci-relay-events.sql
-- Safe to repeat: a (delivery_id, job_name) already backfilled is skipped.
--
-- The legacy table is a ReplacingMergeTree on (delivery_id, job_name), so only the newest stage of each job survives:
-- one event per (delivery_id, job_name), its newest version (LIMIT 1 BY, so unmerged parts do not double it). Mapping:
-- run_key from gha_run_id with attempt 1 (the legacy table has no attempt) and the repo named in gha_run_link; the
-- typed result columns parsed from result_payload; pr_title, sender_login, raw_payload, pr_html_url, gha_run_link and
-- pr_head_ref are left out; props['source'] = 'legacy_v1'.
INSERT INTO ci_relay_events
(
    delivery_id, relay, event_type, action, pr_event, upstream_repo, pr_number, pr_base_ref, pr_head_sha,
    gha_run_id, gha_run_attempt, run_key, job_name, stage, progress, pytorch_sha, torch_spyre_sha,
    tests_total, tests_passed, tests_failed, tests_errors, tests_skipped, tests_xfailed, tests_xpassed,
    conclusion, pytorch_build_s, torch_spyre_build_s, tests_s, props, received_at, updated_at
)
SELECT
    l.delivery_id,
    'pytorch',
    l.event_type,
    l.action,
    l.pr_event,
    if(l.repo_full_name = '', 'pytorch/pytorch', l.repo_full_name),
    l.pr_number,
    l.pr_base_ref,
    l.pr_head_sha,
    l.gha_run_id,
    1,
    if(l.gha_run_id = 0 OR run_repo = '', '', concat('gha:', run_repo, '/', toString(l.gha_run_id), '#1')),
    l.job_name,
    l.stage,
    l.progress,
    l.pytorch_sha,
    l.torch_spyre_sha,
    JSONExtract(l.result_payload, 'total', 'Nullable(UInt32)'),
    JSONExtract(l.result_payload, 'passed', 'Nullable(UInt32)'),
    JSONExtract(l.result_payload, 'failed', 'Nullable(UInt32)'),
    JSONExtract(l.result_payload, 'errors', 'Nullable(UInt32)'),
    JSONExtract(l.result_payload, 'skipped', 'Nullable(UInt32)'),
    JSONExtract(l.result_payload, 'xfailed', 'Nullable(UInt32)'),
    JSONExtract(l.result_payload, 'xpassed', 'Nullable(UInt32)'),
    JSONExtractString(l.result_payload, 'conclusion'),
    JSONExtract(l.result_payload, 'pytorch_build_seconds', 'Nullable(UInt32)'),
    JSONExtract(l.result_payload, 'torch_spyre_build_seconds', 'Nullable(UInt32)'),
    JSONExtract(l.result_payload, 'tests_seconds', 'Nullable(UInt32)'),
    map('source', 'legacy_v1'),
    toDateTime64(l.received_at, 3, 'UTC'),
    toDateTime64(l.updated_at, 3, 'UTC')
FROM
(
    SELECT *, regexpExtract(gha_run_link, 'github\\.com/([^/]+/[^/]+)/actions/', 1) AS run_repo
    FROM remoteSecure(crcr_legacy, table = 'pytorch_ci_dispatches')
    WHERE delivery_id != ''
    ORDER BY delivery_id, job_name, updated_at DESC, received_at DESC
    LIMIT 1 BY delivery_id, job_name
) AS l
WHERE (l.delivery_id, l.job_name) NOT IN (
    SELECT delivery_id, job_name FROM ci_relay_events WHERE props['source'] = 'legacy_v1'
);

-- The check: rows per ISO week of received_at, legacy (one per delivery and job) against backfilled. Any row returned
-- is a week that differs; an empty result is a backfill that reproduces the legacy weekly totals.
SELECT
    week,
    legacy_rows,
    backfilled_rows,
    legacy_deliveries,
    backfilled_deliveries
FROM
(
    SELECT toMonday(toDateTime64(received_at, 3, 'UTC'), 'UTC') AS week,
           count() AS legacy_rows, uniqExact(delivery_id) AS legacy_deliveries
    FROM
    (
        SELECT delivery_id, received_at
        FROM remoteSecure(crcr_legacy, table = 'pytorch_ci_dispatches')
        WHERE delivery_id != ''
        ORDER BY delivery_id, job_name, updated_at DESC, received_at DESC
        LIMIT 1 BY delivery_id, job_name
    )
    GROUP BY week
) AS legacy
FULL OUTER JOIN
(
    SELECT toMonday(received_at, 'UTC') AS week,
           count() AS backfilled_rows, uniqExact(delivery_id) AS backfilled_deliveries
    FROM ci_relay_events
    WHERE props['source'] = 'legacy_v1'
    GROUP BY week
) AS backfilled USING (week)
WHERE legacy_rows != backfilled_rows OR legacy_deliveries != backfilled_deliveries
ORDER BY week;

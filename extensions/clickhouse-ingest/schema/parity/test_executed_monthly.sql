-- Read-only parity query: distinct tests and first/last run ts per component for one month, from
-- test_executed_monthly beside a direct read of test_case_runs; every row should have equal = 1.
-- Parameter: {month:Date} the month's first day.
--   clickhouse-client --param_month=2026-01-01 < test_executed_monthly.sql
-- The direct side reads the whole month of test_case_runs; run it off-peak on a large month.
SELECT
    if(a.component = '', d.component, a.component) AS component,
    a.tests                      AS aggregate_tests,
    d.tests                      AS direct_tests,
    a.first_ts                   AS aggregate_first_ts,
    d.first_ts                   AS direct_first_ts,
    a.last_ts                    AS aggregate_last_ts,
    d.last_ts                    AS direct_last_ts,
    a.tests = d.tests AND a.first_ts = d.first_ts AND a.last_ts = d.last_ts AS equal
FROM
(
    SELECT component, uniqExactMerge(tests) AS tests, minMerge(first_ts) AS first_ts, maxMerge(last_ts) AS last_ts
    FROM test_executed_monthly
    WHERE month = {month:Date}
    GROUP BY component
) AS a
FULL JOIN
(
    SELECT component, uniqExact(test_case_id) AS tests, min(ts) AS first_ts, max(ts) AS last_ts
    FROM test_case_runs
    WHERE ts >= {month:Date} AND ts < addMonths({month:Date}, 1)
    GROUP BY component
) AS d USING (component)
ORDER BY component;

-- RERUNNABLE
-- Fills test_executed_monthly from rows written before test_executed_monthly_mv existed. Set states of
-- the same ids only merge, so no cutoff is needed and a rerun, or rows the MV also saw, change no count.
-- One pass over four columns of test_case_runs; the group-by spills to disk past the byte cap instead of
-- holding the whole distinct (component, month, test) set in memory.
INSERT INTO test_executed_monthly (component, month, tests, first_ts, last_ts)
SELECT
    component,
    toStartOfMonth(ts),
    uniqExactState(test_case_id),
    minState(ts),
    maxState(ts)
FROM test_case_runs
GROUP BY component, toStartOfMonth(ts)
SETTINGS max_bytes_before_external_group_by = 4000000000;

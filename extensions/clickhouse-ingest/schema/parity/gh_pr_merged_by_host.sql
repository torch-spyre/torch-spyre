-- Read-only parity query: merged PRs per host and month with the author split, from v_gh_pr_merged_monthly, to diff
-- against a hand-run snapshot's merged_by_host after `gh_prs backfill --from <month>`.
-- Parameters (ClickHouse query parameters): {from_month:Date} first month included (a 1st), {to_month:Date} last month included.
--   clickhouse-client --param_from_month=2025-11-01 --param_to_month=2026-03-01 --multiquery < gh_pr_merged_by_host.sql
-- Counts only: nothing here is a snapshot figure. Compare per (host, month): merged, then merged_human vs merged_bot
-- (+ merged_agent, merged_ghost if the snapshot's bot bucket folds them in). merged_human_promotion /
-- merged_human_backport let a human count that excludes promotions or backports be derived. Any repo missing from the
-- collector's config, or any second still listed in v_gh_pr_open_truncations, explains a shortfall.
SELECT
    host,
    month,
    sum(merged)           AS merged,
    sum(merged_human)     AS merged_human,
    sum(merged_bot)       AS merged_bot,
    sum(merged_agent)     AS merged_agent,
    sum(merged_ghost)     AS merged_ghost,
    sum(merged_human_promotion) AS merged_human_promotion,
    sum(merged_human_backport)  AS merged_human_backport,
    count()               AS repos
FROM v_gh_pr_merged_monthly
WHERE month >= {from_month:Date} AND month <= {to_month:Date}
GROUP BY host, month
ORDER BY host, month;

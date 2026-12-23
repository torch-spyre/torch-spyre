-- Read-only parity query: per host and month, the figures a dashboard snapshot's merged_by_host rows carry
-- ({month 'YYYY-MM', merged, tt_merge_h_median, tt_merge_h_p90}), to diff after `gh_prs backfill --from <month>`.
-- Parameters: {from_month:Date} first month included (a 1st), {to_month:Date} last month included.
--   clickhouse-client --param_from_month=2025-11-01 --param_to_month=2026-03-01 < gh_pr_merged_by_host.sql
-- The snapshot excludes bot and service accounts and counts agent-opened PRs under a person's account. UNCONFIRMED: it
-- most likely matches merged_excl_bot (agent PRs stay in); merged_excl_bot_ghost is the stricter alternative. Compare
-- both, and the human-cut timings (human = no agent, no ghost, so they may differ slightly). Counts only: no snapshot
-- figure is stored here. A shortfall can come from a repo missing in the collector config or from seconds still
-- listed in v_gh_pr_open_truncations.
SELECT
    m.host                                  AS host,
    formatDateTime(m.month, '%Y-%m')        AS month,
    m.merged                                AS merged,
    m.merged - m.merged_bot                 AS merged_excl_bot,
    m.merged - m.merged_bot - m.merged_ghost AS merged_excl_bot_ghost,
    m.merged_human                          AS merged_human,
    m.merged_agent                          AS merged_agent,
    v.ttm_h_median_human                    AS tt_merge_h_median,
    v.ttm_h_p90_human                       AS tt_merge_h_p90
FROM
(
    SELECT host, month, sum(merged) AS merged, sum(merged_bot) AS merged_bot, sum(merged_ghost) AS merged_ghost,
           sum(merged_human) AS merged_human, sum(merged_agent) AS merged_agent
    FROM v_gh_pr_merged_monthly
    WHERE month >= {from_month:Date} AND month <= {to_month:Date}
    GROUP BY host, month
) AS m
LEFT JOIN v_gh_pr_velocity_monthly AS v ON v.host = m.host AND v.month = m.month
ORDER BY m.host, m.month;

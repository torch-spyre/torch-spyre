-- More readers over gh_pull_requests (92). New view names, not replacements: the server rejects CREATE OR REPLACE VIEW.
-- Same newest-version-per-PR rule as v_gh_pr_merged_monthly: argMax over (updated_at, fetched_at), no FINAL.

-- PRs per repo and creation month, whatever their state now. The splits mirror v_gh_pr_merged_monthly.
CREATE VIEW IF NOT EXISTS v_gh_pr_created_monthly AS
SELECT
    host,
    repo_id,
    argMax(pr_repo, row_fetched)                       AS repo,
    toStartOfMonth(created_at, 'UTC')                  AS month,
    count()                                            AS created,
    countIf(author_kind = 'human')                     AS created_human,
    countIf(author_kind = 'bot')                       AS created_bot,
    countIf(author_kind = 'agent')                     AS created_agent,
    countIf(author_kind = 'ghost')                     AS created_ghost,
    countIf(head_ref_kind = 'promotion')               AS created_promotion,
    countIf(head_ref_kind = 'backport')                AS created_backport,
    countIf(is_revert = 1)                             AS created_revert,
    countIf(author_kind = 'human' AND head_ref_kind = 'promotion') AS created_human_promotion,
    countIf(author_kind = 'human' AND head_ref_kind = 'backport')  AS created_human_backport,
    groupUniqArray(rules_version)                      AS rules_versions
FROM
(
    SELECT host, repo_id, number,
           argMax(repo, (updated_at, fetched_at))          AS pr_repo,
           max(fetched_at)                                 AS row_fetched,
           argMax(created_at, (updated_at, fetched_at))    AS created_at,
           argMax(author_kind, (updated_at, fetched_at))   AS author_kind,
           argMax(head_ref_kind, (updated_at, fetched_at)) AS head_ref_kind,
           argMax(is_revert, (updated_at, fetched_at))     AS is_revert,
           argMax(rules_version, (updated_at, fetched_at)) AS rules_version
    FROM gh_pull_requests
    GROUP BY host, repo_id, number
)
GROUP BY host, repo_id, month;


-- Hours from creation to first review per host and month of creation, over PRs that have a first_review_at (any state).
-- first_review_at is approximate (first 20 reviews only; see 92). Median: quantileExactInclusive, the mean of the two
-- middle values on an even count. p90: the lower-rank value at index int(0.9 * (n - 1)) of the sorted hours. A cut with
-- no rows reads nan. Cuts: all, and human-authored only. A PR whose first_review_at precedes created_at (clock
-- or data error) is left out, so no duration is negative.
CREATE VIEW IF NOT EXISTS v_gh_pr_first_review_monthly AS
SELECT
    host,
    month,
    count()                                            AS reviewed,
    countIf(author_kind = 'human')                     AS reviewed_human,
    quantileExactInclusive(0.5)(h)                                       AS ttfr_h_median_all,
    if(count() = 0, nan, arraySort(groupArray(h))[toUInt32(0.9 * (count() - 1)) + 1]) AS ttfr_h_p90_all,
    quantileExactInclusiveIf(0.5)(h, author_kind = 'human')              AS ttfr_h_median_human,
    if(countIf(author_kind = 'human') = 0, nan,
       arraySort(groupArrayIf(h, author_kind = 'human'))[toUInt32(0.9 * (countIf(author_kind = 'human') - 1)) + 1])
                                                                         AS ttfr_h_p90_human,
    groupUniqArray(rules_version)                      AS rules_versions
FROM
(
    SELECT host, toStartOfMonth(created_at, 'UTC') AS month, author_kind, rules_version,
           dateDiff('second', created_at, assumeNotNull(first_review_at)) / 3600. AS h
    FROM
    (
        SELECT host, repo_id, number,
               argMax(created_at, (updated_at, fetched_at))       AS created_at,
               argMax(first_review_at, (updated_at, fetched_at))  AS first_review_at,
               argMax(author_kind, (updated_at, fetched_at))      AS author_kind,
               argMax(rules_version, (updated_at, fetched_at))    AS rules_version
        FROM gh_pull_requests
        GROUP BY host, repo_id, number
    )
    WHERE first_review_at IS NOT NULL AND first_review_at >= created_at
)
GROUP BY host, month;

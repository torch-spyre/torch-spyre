-- Pull requests of the tracked component repos, one row per PR, written by the gh-prs collector.
-- Privacy: no title and no login is stored; author_key is a salted hash, only good for telling authors apart.
-- Classification (author_kind, head_ref_kind, is_revert) is done at ingest by the collector's config rules and
-- stamped with rules_version, so a rule change is auditable and re-derivable by re-fetching.
-- A PR is identified by (host, repo_id, number); repo_id is the repository's immutable GraphQL node id, so a rename
-- or transfer changes only the `repo` attribute and never splits a repo's history.
-- ReplacingMergeTree(updated_at) keeps merges cheap, but readers never rely on it: the views take the newest version
-- per PR with argMax over (updated_at, fetched_at), so an older view of a PR never wins and, on a tie, the later fetch does.
-- Reviews: review_count is GitHub's total over all reviewers and states. human_review_count and first_review_at cover only
-- the first 20 reviews GitHub returns (oldest-first is assumed, not documented by GitHub) and count only reviews by
-- another, non-bot account in APPROVED / CHANGES_REQUESTED / COMMENTED: DISMISSED and PENDING reviews and reviews with a
-- deleted (null) author are excluded. Both are approximate (lower bound / maybe-not-earliest) when
-- props['reviews_truncated'] = '1'.
-- closing_issue_refs lists the first 10 issues the PR closes as '<repo node id>#<number>' (names of other repos, which
-- may be private, are never stored); props['closing_refs_truncated'] = '1' when there were more and
-- props['closing_refs_unresolved'] = '1' when a reference had no readable repository (it is left out).
CREATE TABLE IF NOT EXISTS gh_pull_requests
(
    host            LowCardinality(String),                  -- github.com | a GitHub Enterprise host
    repo_id         String,                                  -- immutable GraphQL node id of the repository
    repo            String,                                  -- owner/name when read; an attribute, not part of the key
    number          UInt32,
    author_kind     LowCardinality(String),                  -- human | bot | agent | ghost (deleted account)
    author_key      String DEFAULT '',                       -- host-scoped HMAC of the login; '' for a ghost
    state           LowCardinality(String),                  -- open | closed | merged
    is_draft        UInt8 DEFAULT 0,
    base_ref_kind   LowCardinality(String),                  -- promotion_base | backport_base | other; the branch name is not stored
    head_ref_kind   LowCardinality(String),                  -- promotion | backport | feature | other
    created_at      DateTime64(3, 'UTC'),
    merged_at       Nullable(DateTime64(3, 'UTC')),
    closed_at       Nullable(DateTime64(3, 'UTC')),
    first_review_at Nullable(DateTime64(3, 'UTC')),
    additions       Nullable(UInt32),
    deletions       Nullable(UInt32),
    is_revert       UInt8 DEFAULT 0,
    is_cross_repo   UInt8 DEFAULT 0,
    review_count    UInt32 DEFAULT 0,                        -- all reviews, any reviewer or state
    human_review_count UInt32 DEFAULT 0,                     -- the reviews first_review_at is drawn from
    closing_issue_refs Array(String),                        -- '<repo node id>#<number>'
    updated_at      DateTime64(3, 'UTC'),                    -- the PR's own updatedAt: the version and the watermark
    fetched_at      DateTime64(3, 'UTC'),
    rules_version   LowCardinality(String),
    props           Map(LowCardinality(String), String),
    audit_uuid      UUID DEFAULT generateUUIDv7(),
    audit_timestamp DateTime64(3) DEFAULT now64(3),

    CONSTRAINT chk_host          CHECK host != '' AND repo_id != '' AND repo != '' AND number != 0,
    CONSTRAINT chk_author_kind   CHECK author_kind IN ('human', 'bot', 'agent', 'ghost'),
    CONSTRAINT chk_state         CHECK state IN ('open', 'closed', 'merged'),
    CONSTRAINT chk_base_ref_kind CHECK base_ref_kind IN ('promotion_base', 'backport_base', 'other'),
    CONSTRAINT chk_head_ref_kind CHECK head_ref_kind IN ('promotion', 'backport', 'feature', 'other'),
    CONSTRAINT chk_merged        CHECK (state = 'merged') = (merged_at IS NOT NULL),
    CONSTRAINT chk_open          CHECK state != 'open' OR closed_at IS NULL,
    CONSTRAINT chk_rules_version CHECK rules_version != ''
)
ENGINE = ReplacingMergeTree(updated_at)
ORDER BY (host, repo_id, number);


-- One row per repo, entity (pr | issue) and collector run. state: ok | unreadable (the readability probe failed) |
-- partial (a failure after the probe, or a failed insert (error_class write_failed): the rows written are real, the
-- window is not complete) | error (count_mismatch) | truncated (one or more seconds GitHub search cannot list: skipped,
-- listed in props.truncated_seconds as '<ISO second>:<PR count>', and cut out of later polls' windows) |
-- skipped_rate_stop (the run stopped at the rate reserve before this repo; readable=0 there means "not confirmed
-- this run"). issue_count is GitHub's own count and is NULL when none was obtained: an unreadable or failed repo is a
-- missing figure, never a zero (GitHub search answers 0 for a repo the token cannot see).
-- The next poll starts at max(window_to) of this repo's poll rows in state ok or truncated, minus the overlap;
-- partial, error, unreadable and skipped rows, and any reconcile or backfill row, never move it.
-- needs_reconcile=1 marks a row that left something unread; it is a property of that row only, so read
-- v_gh_pr_open_truncations for what is still open. A reconcile cuts the still-open seconds out of its windows
-- and ends ok with them unread (props cut_seconds); only a backfill covering a second closes it.
CREATE TABLE IF NOT EXISTS gh_fetch_status
(
    host            LowCardinality(String),
    repo_id         String DEFAULT '',                       -- '' only when no id was obtained (unreadable, skipped_rate_stop)
    repo            String,                                  -- owner/name as read
    entity          LowCardinality(String) DEFAULT 'pr',     -- pr | issue
    fetched_at      DateTime64(3, 'UTC'),
    mode            LowCardinality(String) DEFAULT 'poll',   -- poll | reconcile | backfill
    state           LowCardinality(String) DEFAULT 'ok',
    readable        UInt8,
    http_status     UInt16 DEFAULT 0,                        -- 0 when no response came back
    issue_count     Nullable(UInt32),
    rows_written    UInt32 DEFAULT 0,
    window_from     Nullable(DateTime64(3, 'UTC')),          -- updatedAt window the run covered
    window_to       Nullable(DateTime64(3, 'UTC')),
    error_class     LowCardinality(String) DEFAULT '',       -- '' | not_found | auth | rate_limit | server | network | client | count_mismatch | truncated
    needs_reconcile UInt8 DEFAULT 0,
    props           Map(LowCardinality(String), String),     -- dup_prs, stored_drift, truncated_seconds, cut_seconds, skipped_truncated, write_error
    audit_uuid      UUID DEFAULT generateUUIDv7(),
    audit_timestamp DateTime64(3) DEFAULT now64(3),

    CONSTRAINT chk_host      CHECK host != '' AND repo != '',
    CONSTRAINT chk_entity    CHECK entity IN ('pr', 'issue'),
    CONSTRAINT chk_repo_id   CHECK repo_id != '' OR state IN ('unreadable', 'skipped_rate_stop'),
    CONSTRAINT chk_mode      CHECK mode IN ('poll', 'reconcile', 'backfill'),
    CONSTRAINT chk_state     CHECK state IN ('ok', 'unreadable', 'partial', 'error', 'truncated', 'skipped_rate_stop'),
    CONSTRAINT chk_readable  CHECK readable IN (0, 1) AND needs_reconcile IN (0, 1),
    CONSTRAINT chk_error     CHECK error_class IN ('', 'not_found', 'auth', 'rate_limit', 'server', 'network', 'client', 'count_mismatch', 'truncated', 'write_failed'),
    CONSTRAINT chk_ok        CHECK state != 'ok' OR (readable = 1 AND error_class = '' AND issue_count IS NOT NULL AND needs_reconcile = 0),
    CONSTRAINT chk_unreadable CHECK state NOT IN ('unreadable', 'skipped_rate_stop')
                                  OR (readable = 0 AND issue_count IS NULL AND rows_written = 0 AND error_class != ''),
    CONSTRAINT chk_partial   CHECK state != 'partial' OR (readable = 1 AND issue_count IS NULL AND error_class != '' AND needs_reconcile = 1),
    CONSTRAINT chk_failed    CHECK state NOT IN ('error', 'truncated')
                                  OR (readable = 1 AND error_class != '' AND needs_reconcile = 1 AND issue_count IS NOT NULL),
    CONSTRAINT chk_skipped   CHECK state != 'skipped_rate_stop' OR (window_from IS NULL AND window_to IS NULL),
    CONSTRAINT chk_ok_window CHECK state != 'ok' OR rows_written = 0 OR window_from IS NOT NULL
)
ENGINE = MergeTree()
ORDER BY (host, repo_id, entity, fetched_at);


-- Merged PRs per repo and month. The rules (exclude bots, exclude promotions) are the reader's: each is a column, and
-- the *_human_* crosses let a reader subtract them (humans excluding promotions = merged_human - merged_human_promotion).
CREATE VIEW IF NOT EXISTS v_gh_pr_merged_monthly AS
SELECT
    host,
    repo_id,
    argMax(pr_repo, row_fetched)                       AS repo,
    toStartOfMonth(assumeNotNull(merged_at), 'UTC')    AS month,
    count()                                            AS merged,
    countIf(author_kind = 'human')                     AS merged_human,
    countIf(author_kind = 'bot')                       AS merged_bot,
    countIf(author_kind = 'agent')                     AS merged_agent,
    countIf(author_kind = 'ghost')                     AS merged_ghost,
    countIf(head_ref_kind = 'promotion')               AS merged_promotion,
    countIf(head_ref_kind = 'backport')                AS merged_backport,
    countIf(is_revert = 1)                             AS merged_revert,
    countIf(author_kind = 'human' AND head_ref_kind = 'promotion') AS merged_human_promotion,
    countIf(author_kind = 'human' AND head_ref_kind = 'backport')  AS merged_human_backport,
    groupUniqArray(rules_version)                      AS rules_versions
FROM
(
    SELECT host, repo_id, number,
           argMax(repo, (updated_at, fetched_at))          AS pr_repo,
           max(fetched_at)                                 AS row_fetched,
           argMax(state, (updated_at, fetched_at))         AS state,
           argMax(merged_at, (updated_at, fetched_at))     AS merged_at,
           argMax(author_kind, (updated_at, fetched_at))   AS author_kind,
           argMax(head_ref_kind, (updated_at, fetched_at)) AS head_ref_kind,
           argMax(is_revert, (updated_at, fetched_at))     AS is_revert,
           argMax(rules_version, (updated_at, fetched_at)) AS rules_version
    FROM gh_pull_requests
    GROUP BY host, repo_id, number
)
WHERE state = 'merged'
GROUP BY host, repo_id, month;


-- Merged PRs and hours from creation to merge per host and month. A per-host median cannot be built from per-repo
-- medians, so both come from the rows. Median: quantileExactInclusive, the mean of the two middle values on an even
-- count (statistics.median). p90: the lower-rank value at index int(0.9 * (n - 1)) of the sorted hours, no
-- interpolation. A cut with no rows reads nan. Each
-- median/p90 pair is one named cut: the cuts a reader may want cannot be derived from each other.
CREATE VIEW IF NOT EXISTS v_gh_pr_velocity_monthly AS
SELECT
    host,
    month,
    count()                                            AS merged,
    countIf(author_kind = 'human')                     AS merged_human,
    countIf(author_kind = 'bot')                       AS merged_bot,
    countIf(author_kind = 'agent')                     AS merged_agent,
    countIf(author_kind = 'ghost')                     AS merged_ghost,
    countIf(head_ref_kind = 'promotion')               AS merged_promotion,
    countIf(head_ref_kind = 'backport')                AS merged_backport,
    countIf(is_revert = 1)                             AS merged_revert,
    countIf(author_kind = 'human' AND head_ref_kind = 'promotion') AS merged_human_promotion,
    countIf(author_kind = 'human' AND head_ref_kind = 'backport')  AS merged_human_backport,
    quantileExactInclusive(0.5)(h)                                       AS ttm_h_median_all,
    if(count() = 0, nan, arraySort(groupArray(h))[toUInt32(0.9 * (count() - 1)) + 1]) AS ttm_h_p90_all,
    quantileExactInclusiveIf(0.5)(h, author_kind = 'human')              AS ttm_h_median_human,
    if(countIf(author_kind = 'human') = 0, nan,
       arraySort(groupArrayIf(h, author_kind = 'human'))[toUInt32(0.9 * (countIf(author_kind = 'human') - 1)) + 1])
                                                                         AS ttm_h_p90_human,
    quantileExactInclusiveIf(0.5)(h, author_kind = 'human' AND head_ref_kind != 'promotion')
                                                                         AS ttm_h_median_human_excl_promotion,
    if(countIf(author_kind = 'human' AND head_ref_kind != 'promotion') = 0, nan,
       arraySort(groupArrayIf(h, author_kind = 'human' AND head_ref_kind != 'promotion'))
           [toUInt32(0.9 * (countIf(author_kind = 'human' AND head_ref_kind != 'promotion') - 1)) + 1])
                                                                         AS ttm_h_p90_human_excl_promotion,
    groupUniqArray(rules_version)                      AS rules_versions
FROM
(
    SELECT host, toStartOfMonth(assumeNotNull(merged_at), 'UTC') AS month, author_kind, head_ref_kind, is_revert,
           rules_version, dateDiff('second', created_at, assumeNotNull(merged_at)) / 3600. AS h
    FROM
    (
        SELECT host, repo_id, number,
               argMax(state, (updated_at, fetched_at))         AS state,
               argMax(created_at, (updated_at, fetched_at))    AS created_at,
               argMax(merged_at, (updated_at, fetched_at))     AS merged_at,
               argMax(author_kind, (updated_at, fetched_at))   AS author_kind,
               argMax(head_ref_kind, (updated_at, fetched_at)) AS head_ref_kind,
               argMax(is_revert, (updated_at, fetched_at))     AS is_revert,
               argMax(rules_version, (updated_at, fetched_at)) AS rules_version
        FROM gh_pull_requests
        GROUP BY host, repo_id, number
    )
    WHERE state = 'merged'
)
GROUP BY host, month;


-- Seconds a run could not list (truncated) that no later backfill, or reconcile that read them, has finished ok.
-- A reconcile cuts a still-open second out of its windows (props cut_seconds) and ends ok without reading it, so
-- it never closes one; a covering run that meets the second again records it again. Order is by the server's
-- audit_timestamp, not the collector's clock (fetched_at), which may step back or repeat.
CREATE VIEW IF NOT EXISTS v_gh_pr_open_truncations AS
SELECT
    t.host                                   AS host,
    t.repo_id                                AS repo_id,
    argMax(t.repo, t.recorded_at)            AS repo,
    t.sec                                    AS sec,
    max(t.pr_count)                          AS pr_count,
    min(t.recorded_at)                       AS first_recorded_at
FROM
(
    SELECT host, repo_id, repo, audit_timestamp AS recorded_at,
           parseDateTimeBestEffort(substring(item, 1, 20), 'UTC') AS sec,
           toUInt32OrZero(substring(item, 22))                    AS pr_count
    FROM gh_fetch_status
    ARRAY JOIN splitByChar(',', props['truncated_seconds']) AS item
    WHERE entity = 'pr' AND state = 'truncated' AND item != ''
) AS t
LEFT JOIN
(
    SELECT host, repo_id,
           groupArray((ifNull(window_from, toDateTime64(0, 3, 'UTC')), ifNull(window_to, toDateTime64(0, 3, 'UTC')), audit_timestamp,
                arrayMap(s -> parseDateTimeBestEffort(s, 'UTC'), arrayFilter(s -> s != '', splitByChar(',', props['cut_seconds']))))) AS covers
    FROM gh_fetch_status
    WHERE entity = 'pr' AND state = 'ok' AND mode IN ('reconcile', 'backfill')
    GROUP BY host, repo_id
) AS c USING (host, repo_id)
WHERE NOT arrayExists(x -> x.3 >= t.recorded_at AND x.1 <= t.sec AND x.2 >= t.sec AND NOT has(x.4, t.sec), c.covers)
GROUP BY t.host, t.repo_id, t.sec;

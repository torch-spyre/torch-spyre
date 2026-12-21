-- Typed facts nobody can measure from CI (catalogue, projections, published figures, chip inputs, gaps, notes).
-- Append-only: a change is a new row, approval is a row in curated_fact_decisions. Never charted as measured.
-- `actor` is a client-supplied name. Only a writer that authenticates the user (the dashboard) may set
-- actor_verified; rows from the CLI are unverified, so approver != proposer is only as strong as the writer's actor.
-- slot = '<kind>|' + escaped subject, series, metric + a hash of dims (see facts.compute_slot).
CREATE TABLE IF NOT EXISTS curated_fact_events
(
    fact_id         UUID,                                    -- one version of a fact; the writer generates it
    ts              DateTime64(3, 'UTC') DEFAULT now64(3),
    kind            LowCardinality(String),                  -- must be an active row of curated_fact_kinds, else the views drop it
    subject         String,
    series          LowCardinality(String) DEFAULT '',       -- platform / backend / curve
    metric          LowCardinality(String) DEFAULT '',
    slot            String,                                  -- identity shared by every version of one fact
    round_id        String DEFAULT '',                       -- one source-document revision or import batch
    dims            Map(LowCardinality(String), String),     -- shape: input_len, output_len, concurrency, precision, tp
    attrs           Map(LowCardinality(String), String),     -- kind-specific scalars
    items           Array(String),                           -- aliases, benchmark names
    value           Nullable(Float64),                       -- NULL = not supplied, never 0 for unknown
    unit            LowCardinality(String) DEFAULT '',
    text            String DEFAULT '',
    status          LowCardinality(String) DEFAULT '',
    evidence_class  LowCardinality(String),
    margin_pct      Nullable(Float32),
    as_of           Date,                                    -- when the fact was true or stated; outranks decision time
    valid_from      Nullable(Date),
    valid_to        Nullable(Date),
    review_by       Nullable(Date),
    source_kind     LowCardinality(String),
    source_title    String DEFAULT '',
    source_url      String DEFAULT '',
    source_doc      String DEFAULT '',
    source_page     String DEFAULT '',
    source_locator  String DEFAULT '',                       -- table, figure or cell inside the page
    source_digest   String DEFAULT '',                       -- sha256 of the document revision read
    retrieved_at    Nullable(DateTime64(3, 'UTC')),
    owner           String,
    supersedes      Nullable(UUID),                          -- informational lineage; the views never follow it
    actor           String,                                  -- proposer, as named by the writer
    actor_kind      LowCardinality(String) DEFAULT 'human',
    actor_verified  Bool DEFAULT false,                      -- set only by a writer that authenticated the actor
    reason          String DEFAULT '',
    props           Map(LowCardinality(String), String),
    audit_uuid      UUID DEFAULT generateUUIDv7(),
    audit_timestamp DateTime64(3) DEFAULT now64(3),

    CONSTRAINT chk_class      CHECK evidence_class IN ('derived', 'reported', 'published', 'estimate', 'gap'),
    CONSTRAINT chk_estimate   CHECK evidence_class != 'estimate' OR margin_pct IS NOT NULL,
    CONSTRAINT chk_published  CHECK evidence_class != 'published' OR (match(source_url, '[^[:space:]]') AND retrieved_at IS NOT NULL),
    CONSTRAINT chk_source     CHECK source_kind IN ('document', 'announcement', 'public_page', 'meeting', 'derived', 'import'),
    CONSTRAINT chk_kind       CHECK match(kind, '^[a-z][a-z0-9_]{1,31}$'),
    CONSTRAINT chk_owner      CHECK match(owner, '[^[:space:]]'),
    CONSTRAINT chk_actor      CHECK match(actor, '[^[:space:]]'),
    CONSTRAINT chk_actor_kind CHECK actor_kind IN ('human', 'anonymous', 'agent', 'service'),
    CONSTRAINT chk_slot       CHECK match(slot, '[^[:space:]]') AND startsWith(slot, concat(kind, '|')),
    CONSTRAINT chk_fact       CHECK fact_id != toUUID('00000000-0000-0000-0000-000000000000'),
    CONSTRAINT chk_value      CHECK value IS NULL OR (isFinite(value) AND value >= 0),
    CONSTRAINT chk_margin     CHECK margin_pct IS NULL OR (isFinite(margin_pct) AND margin_pct >= 0),
    CONSTRAINT chk_as_of      CHECK as_of >= toDate('2000-01-01') AND as_of <= today() + 1,
    CONSTRAINT chk_validity   CHECK valid_from IS NULL OR valid_to IS NULL OR valid_to >= valid_from
)
ENGINE = MergeTree()
ORDER BY (kind, slot, ts, fact_id);

-- approve | reject | retract per fact version; the newest decision per fact wins, so a later approve
-- overrides an earlier reject at this level (the CLI refuses it). The views ignore an approval of an
-- import or service round unless a human made it.
CREATE TABLE IF NOT EXISTS curated_fact_decisions
(
    decision_id     UUID,
    ts              DateTime64(3, 'UTC') DEFAULT now64(3),
    fact_id         UUID,
    decision        LowCardinality(String),
    decided_by      String,                                  -- as named by the writer; see actor_verified
    actor_kind      LowCardinality(String) DEFAULT 'human',
    actor_verified  Bool DEFAULT false,
    self_approved   Bool DEFAULT false,                      -- decided_by is the proposer; needs a reason
    reason          String DEFAULT '',
    props           Map(LowCardinality(String), String),
    audit_uuid      UUID DEFAULT generateUUIDv7(),
    audit_timestamp DateTime64(3) DEFAULT now64(3),

    CONSTRAINT chk_decision   CHECK decision IN ('approve', 'reject', 'retract'),
    CONSTRAINT chk_by         CHECK match(decided_by, '[^[:space:]]'),
    CONSTRAINT chk_actor_kind CHECK actor_kind IN ('human', 'anonymous', 'agent', 'service'),
    CONSTRAINT chk_self       CHECK NOT self_approved OR match(reason, '[^[:space:]]'),
    CONSTRAINT chk_retract    CHECK decision = 'approve' OR match(reason, '[^[:space:]]'),
    CONSTRAINT chk_decision_id CHECK decision_id != toUUID('00000000-0000-0000-0000-000000000000')
)
ENGINE = MergeTree()
ORDER BY (fact_id, ts, decision_id);

-- The allowed kinds. A new kind is a row here, not a migration; the newest row per kind wins.
CREATE TABLE IF NOT EXISTS curated_fact_kinds
(
    ts               DateTime64(3, 'UTC') DEFAULT now64(3),
    kind             LowCardinality(String),
    description      String DEFAULT '',
    value_required   Bool DEFAULT false,
    ignores_validity Bool DEFAULT false,                     -- valid_from/valid_to do not hide a version (dated notes)
    required_attrs   Array(String),
    required_dims    Array(String),
    active           Bool DEFAULT true,
    actor            String,
    actor_verified   Bool DEFAULT false,
    audit_uuid       UUID DEFAULT generateUUIDv7(),
    audit_timestamp  DateTime64(3) DEFAULT now64(3),

    CONSTRAINT chk_kind  CHECK match(kind, '^[a-z][a-z0-9_]{1,31}$'),
    CONSTRAINT chk_actor CHECK match(actor, '[^[:space:]]')
)
ENGINE = MergeTree()
ORDER BY (kind, ts);

-- Every registered kind, newest row. approved_versions counts approved versions; hidden_versions is
-- how many of them the views hide because the kind is inactive.
CREATE VIEW IF NOT EXISTS v_curated_fact_kinds AS
SELECT
    g.kind AS kind, g.description AS description, g.value_required AS value_required,
    g.ignores_validity AS ignores_validity, g.required_attrs AS required_attrs,
    g.required_dims AS required_dims, g.active AS active,
    ifNull(c.approved_versions, 0) AS approved_versions,
    if(g.active, 0, ifNull(c.approved_versions, 0)) AS hidden_versions
FROM
(
    SELECT
        k.kind                                AS kind,
        argMax(k.description, k.ts)           AS description,
        argMax(k.value_required, k.ts)        AS value_required,
        argMax(k.ignores_validity, k.ts)      AS ignores_validity,
        argMax(k.required_attrs, k.ts)        AS required_attrs,
        argMax(k.required_dims, k.ts)         AS required_dims,
        argMax(k.active, k.ts)                AS active
    FROM curated_fact_kinds AS k  -- qualified: the aliases would shadow the columns
    GROUP BY k.kind
) AS g
LEFT JOIN
(
    SELECT e.kind AS kind, count() AS approved_versions
    FROM curated_fact_events AS e
    INNER JOIN
    (
        SELECT x.fact_id AS fact_id, argMax(x.decision, (x.ts, x.decision_id)) AS decision
        FROM curated_fact_decisions AS x
        GROUP BY x.fact_id
    ) AS d ON d.fact_id = e.fact_id
    WHERE d.decision = 'approve'
    GROUP BY e.kind
) AS c ON c.kind = g.kind;

-- Every version of an active kind with its newest decision ('' = pending). The joined columns are
-- ifNull-wrapped so the view is the same under join_use_nulls 0 and 1.
-- An approval of an import or service round by a non-human is ignored (approval_ignored) and stays pending.
-- self_approved also holds when the decider is the proposer, compared trimmed and case-insensitively.
CREATE VIEW IF NOT EXISTS v_curated_fact_state AS
SELECT
    s.* EXCEPT (raw_decision, raw_by, raw_kind, raw_verified, raw_self, raw_reason, raw_at),
    raw_decision = 'approve' AND (s.source_kind = 'import' OR s.actor_kind = 'service') AND raw_kind != 'human' AS approval_ignored,
    if(approval_ignored, '', raw_decision)                       AS decision,
    raw_by                                                       AS decided_by,
    raw_kind                                                     AS decider_kind,
    decision = 'approve' AND raw_verified                        AS approved_by_verified,
    if(decision = '', NULL, raw_at)                              AS decided_at,
    decision != '' AND (raw_self OR lower(trim(BOTH ' ' FROM raw_by)) = lower(trim(BOTH ' ' FROM s.actor))) AS self_approved,
    raw_reason                                                   AS decision_reason,
    s.kind IN (SELECT kind FROM v_curated_fact_kinds WHERE ignores_validity) AS ignores_validity,
    NOT ignores_validity AND s.valid_to IS NOT NULL AND s.valid_to < today()   AS expired,
    NOT ignores_validity AND s.valid_from IS NOT NULL AND s.valid_from > today() AS not_yet_valid,
    dateDiff('day', s.as_of, today())                            AS age_days,
    s.review_by IS NOT NULL AND s.review_by < today()            AS review_overdue
FROM
(
    SELECT
        f.*,
        ifNull(d.decision, '')        AS raw_decision,
        ifNull(d.decided_by, '')      AS raw_by,
        ifNull(d.actor_kind, '')      AS raw_kind,
        ifNull(d.actor_verified, false) AS raw_verified,
        ifNull(d.self_approved, false) AS raw_self,
        ifNull(d.reason, '')          AS raw_reason,
        d.decided_at                  AS raw_at
    FROM curated_fact_events AS f
    LEFT JOIN
    (
        SELECT
            x.fact_id                                      AS fact_id,
            argMax(x.decision, (x.ts, x.decision_id))      AS decision,
            argMax(x.decided_by, (x.ts, x.decision_id))    AS decided_by,
            argMax(x.actor_kind, (x.ts, x.decision_id))    AS actor_kind,
            argMax(x.actor_verified, (x.ts, x.decision_id)) AS actor_verified,
            argMax(x.self_approved, (x.ts, x.decision_id)) AS self_approved,
            argMax(x.reason, (x.ts, x.decision_id))        AS reason,
            max(x.ts)                                      AS decided_at
        FROM curated_fact_decisions AS x
        GROUP BY x.fact_id
    ) AS d ON d.fact_id = f.fact_id
    WHERE f.kind IN (SELECT kind FROM v_curated_fact_kinds WHERE active)
) AS s;

-- The fact in force per slot: its newest approved version, ordered by as_of, then decision time, ts and
-- fact_id. A version not yet valid is skipped (the older one stays until it starts); an expired newest
-- version leaves the slot empty rather than reviving an older one. revealed_by_retract: a newer version
-- of the slot was retracted, so this older approved version is showing again.
CREATE VIEW IF NOT EXISTS v_curated_facts AS
SELECT w.*, ifNull(r.retracted_as_of > w.as_of, false) AS revealed_by_retract
FROM
(
    SELECT *
    FROM
    (
        SELECT *
        FROM v_curated_fact_state
        WHERE decision = 'approve' AND NOT not_yet_valid
        ORDER BY kind, slot, as_of DESC, decided_at DESC, ts DESC, fact_id DESC
        LIMIT 1 BY kind, slot
    )
    WHERE NOT expired
) AS w
LEFT JOIN
(
    SELECT t.kind AS kind, t.slot AS slot, max(t.as_of) AS retracted_as_of
    FROM v_curated_fact_state AS t
    WHERE t.decision = 'retract'
    GROUP BY t.kind, t.slot
) AS r ON r.kind = w.kind AND r.slot = w.slot;

-- Then vs now: every approved or retracted version of every slot.
CREATE VIEW IF NOT EXISTS v_curated_fact_history AS
SELECT *, if(decision = 'approve', 'approved', 'retracted') AS status
FROM v_curated_fact_state
WHERE decision IN ('approve', 'retract');

-- Awaiting a decision: the approver's queue. Never read by a page.
CREATE VIEW IF NOT EXISTS v_curated_fact_pending AS
SELECT * FROM v_curated_fact_state WHERE decision = '';

-- Versions the views cannot show because their kind is unregistered or inactive.
CREATE VIEW IF NOT EXISTS v_curated_fact_orphans AS
SELECT
    f.fact_id AS fact_id, f.kind AS kind, f.slot AS slot, f.subject AS subject, f.as_of AS as_of,
    ifNull(d.decision, '') AS decision,
    if(f.kind IN (SELECT kind FROM v_curated_fact_kinds), 'inactive', 'unregistered') AS reason
FROM curated_fact_events AS f
LEFT JOIN
(
    SELECT x.fact_id AS fact_id, argMax(x.decision, (x.ts, x.decision_id)) AS decision
    FROM curated_fact_decisions AS x
    GROUP BY x.fact_id
) AS d ON d.fact_id = f.fact_id
WHERE f.kind NOT IN (SELECT kind FROM v_curated_fact_kinds WHERE active);

CREATE VIEW IF NOT EXISTS v_curated_projection AS
SELECT
    subject AS model, series AS platform, metric, value, unit, margin_pct, round_id,
    toUInt32OrNull(dims['input_len'])   AS input_len,
    toUInt32OrNull(dims['output_len'])  AS output_len,
    toUInt32OrNull(dims['concurrency']) AS concurrency,
    dims['precision']                   AS precision,
    evidence_class, as_of, source_title, source_url, source_doc, source_page, owner,
    decided_by AS approved_by, decided_at AS approved_at, approved_by_verified, self_approved, revealed_by_retract, review_overdue, supersedes
FROM v_curated_facts
WHERE kind = 'projection';

CREATE VIEW IF NOT EXISTS v_curated_published AS
SELECT
    subject AS model, series AS accelerator, metric, value, unit,
    toUInt32OrNull(dims['input_len'])   AS input_len,
    toUInt32OrNull(dims['output_len'])  AS output_len,
    toUInt32OrNull(dims['concurrency']) AS concurrency,
    dims['precision']                   AS precision,
    attrs['comparability']              AS comparability,
    text AS conditions,
    evidence_class, as_of, retrieved_at, source_title, source_url, owner,
    decided_by AS approved_by, decided_at AS approved_at, approved_by_verified, self_approved, revealed_by_retract, review_overdue
FROM v_curated_facts
WHERE kind = 'published_figure';

CREATE VIEW IF NOT EXISTS v_curated_models AS
SELECT
    subject AS model_slug,
    attrs['display_name'] AS display_name,
    attrs['category']     AS category,
    attrs['model_type']   AS model_type,
    attrs['moe'] = '1'    AS moe,
    toFloat64OrNull(attrs['params_total_b'])  AS params_total_b,
    toFloat64OrNull(attrs['params_active_b']) AS params_active_b,
    items                 AS aliases,
    status AS catalog_status,
    evidence_class, as_of, source_title, source_url, owner,
    decided_by AS approved_by, decided_at AS approved_at, approved_by_verified, self_approved, revealed_by_retract, review_overdue
FROM v_curated_facts
WHERE kind = 'model';

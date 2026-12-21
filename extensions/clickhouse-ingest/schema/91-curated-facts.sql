-- Typed facts nobody can measure from CI (catalogue, projections, published figures, chip inputs, gaps, notes).
-- Append-only: a change is a new row, approval is a row in curated_fact_decisions. Never charted as measured.
-- Written by the CLI (`facts`) and the dashboard with the upload writer's login (INSERT only).
CREATE TABLE IF NOT EXISTS curated_fact_events
(
    fact_id         UUID,                                    -- one version of a fact; the writer generates it so it can print it
    ts              DateTime64(3, 'UTC') DEFAULT now64(3),
    kind            LowCardinality(String),                  -- must be registered in curated_fact_kinds (the views drop others)
    subject         String,                                  -- model slug, chip id, kpi key, gap id, chart id
    series          LowCardinality(String) DEFAULT '',       -- platform / backend / curve
    metric          LowCardinality(String) DEFAULT '',
    slot            String,                                  -- writer-computed identity: versions of one fact share it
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
    as_of           Date,                                    -- when the fact was true or stated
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
    supersedes      Nullable(UUID),
    actor           String,                                  -- verified login of the proposer
    actor_kind      LowCardinality(String) DEFAULT 'human',
    reason          String DEFAULT '',
    props           Map(LowCardinality(String), String),
    audit_uuid      UUID DEFAULT generateUUIDv7(),
    audit_timestamp DateTime64(3) DEFAULT now64(3),

    CONSTRAINT chk_class      CHECK evidence_class IN ('derived', 'reported', 'published', 'estimate', 'gap'),
    CONSTRAINT chk_estimate   CHECK evidence_class != 'estimate' OR margin_pct IS NOT NULL,
    CONSTRAINT chk_published  CHECK evidence_class != 'published' OR (source_url != '' AND retrieved_at IS NOT NULL),
    CONSTRAINT chk_source     CHECK source_kind IN ('document', 'announcement', 'public_page', 'meeting', 'derived', 'import'),
    CONSTRAINT chk_kind       CHECK match(kind, '^[a-z][a-z0-9_]{1,31}$'),
    CONSTRAINT chk_owner      CHECK owner != '',
    CONSTRAINT chk_actor      CHECK actor != '',
    CONSTRAINT chk_actor_kind CHECK actor_kind IN ('human', 'anonymous', 'agent', 'service'),
    CONSTRAINT chk_slot       CHECK slot != '',
    CONSTRAINT chk_fact       CHECK fact_id != toUUID('00000000-0000-0000-0000-000000000000')
)
ENGINE = MergeTree()
ORDER BY (kind, slot, ts, fact_id);

-- approve | reject | retract per fact version; the newest decision per fact wins.
CREATE TABLE IF NOT EXISTS curated_fact_decisions
(
    decision_id     UUID,
    ts              DateTime64(3, 'UTC') DEFAULT now64(3),
    fact_id         UUID,
    decision        LowCardinality(String),
    decided_by      String,
    actor_kind      LowCardinality(String) DEFAULT 'human',
    self_approved   Bool DEFAULT false,                      -- decided_by is the proposer; needs a reason
    reason          String DEFAULT '',
    props           Map(LowCardinality(String), String),
    audit_uuid      UUID DEFAULT generateUUIDv7(),
    audit_timestamp DateTime64(3) DEFAULT now64(3),

    CONSTRAINT chk_decision   CHECK decision IN ('approve', 'reject', 'retract'),
    CONSTRAINT chk_by         CHECK decided_by != '',
    CONSTRAINT chk_actor_kind CHECK actor_kind IN ('human', 'anonymous', 'agent', 'service'),
    CONSTRAINT chk_self       CHECK NOT self_approved OR reason != '',
    CONSTRAINT chk_retract    CHECK decision = 'approve' OR reason != '',
    CONSTRAINT chk_decision_id CHECK decision_id != toUUID('00000000-0000-0000-0000-000000000000')
)
ENGINE = MergeTree()
ORDER BY (fact_id, ts, decision_id);

-- The allowed kinds. A new kind is a row here, not a migration; the newest row per kind wins.
CREATE TABLE IF NOT EXISTS curated_fact_kinds
(
    ts              DateTime64(3, 'UTC') DEFAULT now64(3),
    kind            LowCardinality(String),
    description     String DEFAULT '',
    value_required  Bool DEFAULT false,
    required_attrs  Array(String),
    required_dims   Array(String),
    active          Bool DEFAULT true,
    actor           String,
    audit_uuid      UUID DEFAULT generateUUIDv7(),
    audit_timestamp DateTime64(3) DEFAULT now64(3),

    CONSTRAINT chk_kind  CHECK match(kind, '^[a-z][a-z0-9_]{1,31}$'),
    CONSTRAINT chk_actor CHECK actor != ''
)
ENGINE = MergeTree()
ORDER BY (kind, ts);

CREATE VIEW IF NOT EXISTS v_curated_fact_kinds AS
SELECT
    k.kind                                        AS kind,
    argMax(k.description, k.ts)                   AS description,
    argMax(k.value_required, k.ts)                AS value_required,
    argMax(k.required_attrs, k.ts)                AS required_attrs,
    argMax(k.required_dims, k.ts)                 AS required_dims,
    argMax(k.active, k.ts)                        AS active
FROM curated_fact_kinds AS k  -- qualified: the aliases above would shadow the columns
GROUP BY k.kind
HAVING active;

-- Every version of a registered kind with its newest decision ('' = still pending).
-- self_approved also holds when the decider is the proposer, whatever flag the writer sent.
CREATE VIEW IF NOT EXISTS v_curated_fact_state AS
SELECT
    f.*,
    d.decision                                    AS decision,
    d.decided_by                                  AS decided_by,
    if(d.decision = '', NULL, d.decided_at)       AS decided_at,
    d.decision != '' AND (d.self_approved OR d.decided_by = f.actor) AS self_approved,
    d.decision_reason                             AS decision_reason,
    dateDiff('day', f.as_of, today())             AS age_days,
    f.review_by IS NOT NULL AND f.review_by < today() AS review_overdue
FROM curated_fact_events AS f
LEFT JOIN
(
    SELECT
        x.fact_id                                 AS fact_id,
        argMax(x.decision, (x.ts, x.decision_id))      AS decision,
        argMax(x.decided_by, (x.ts, x.decision_id))    AS decided_by,
        argMax(x.self_approved, (x.ts, x.decision_id)) AS self_approved,
        argMax(x.reason, (x.ts, x.decision_id))        AS decision_reason,
        max(x.ts)                                      AS decided_at
    FROM curated_fact_decisions AS x
    GROUP BY x.fact_id
) AS d ON d.fact_id = f.fact_id
WHERE f.kind IN (SELECT kind FROM v_curated_fact_kinds);

-- The fact in force per slot: its newest approved version (as_of, then decision time). A retracted
-- or rejected version is out, so retracting the newest one lets the previous approved version show.
CREATE VIEW IF NOT EXISTS v_curated_facts AS
SELECT *
FROM v_curated_fact_state
WHERE decision = 'approve' AND (valid_to IS NULL OR valid_to >= today() OR kind = 'note')
ORDER BY kind, slot, as_of DESC, decided_at DESC, ts DESC
LIMIT 1 BY kind, slot;

-- Then vs now: every approved version of every slot.
CREATE VIEW IF NOT EXISTS v_curated_fact_history AS
SELECT * FROM v_curated_fact_state WHERE decision = 'approve';

-- Awaiting a decision: the approver's queue. Never read by a page.
CREATE VIEW IF NOT EXISTS v_curated_fact_pending AS
SELECT * FROM v_curated_fact_state WHERE decision = '';

CREATE VIEW IF NOT EXISTS v_curated_projection AS
SELECT
    subject AS model, series AS platform, metric, value, unit, margin_pct, round_id,
    toUInt32OrNull(dims['input_len'])   AS input_len,
    toUInt32OrNull(dims['output_len'])  AS output_len,
    toUInt32OrNull(dims['concurrency']) AS concurrency,
    dims['precision']                   AS precision,
    evidence_class, as_of, source_title, source_url, source_doc, source_page, owner,
    decided_by AS approved_by, decided_at AS approved_at, self_approved, review_overdue, supersedes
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
    decided_by AS approved_by, decided_at AS approved_at, self_approved, review_overdue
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
    decided_by AS approved_by, decided_at AS approved_at, self_approved, review_overdue
FROM v_curated_facts
WHERE kind = 'model';

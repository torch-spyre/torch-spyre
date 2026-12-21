-- Typed facts nobody can measure from CI (catalogue, projections, published figures, chip inputs, gaps, notes).
-- Append-only: a change is a new row, approval is a row in curated_fact_decisions. Never charted as measured.
--
-- Trust model. `actor` and `decided_by` are names the writer asserts. The database records WHO WROTE the row in
-- writer_login (MATERIALIZED currentUser(), so no INSERT can set it) and the views call a row `verified` only when
-- that login is an active 'dashboard' row of curated_fact_trusted_writers. Real enforcement needs the grants in the
-- PR: only the dashboard login is a trusted writer, and only an admin role may INSERT into that table.
-- Ordering uses server_ts / row_seq (MATERIALIZED), never the client ts. content_digest is computed by the server over
-- the content, actor, round and lineage; an approval counts only for the exact content it names. The FIRST row per
-- fact_id is the version; later rows with the same fact_id are ignored and listed in v_curated_fact_conflicts, so a
-- change is a new fact_id. v_curated_facts shows only versions approved by a trusted human dashboard writer.
CREATE TABLE IF NOT EXISTS curated_fact_events
(
    fact_id         UUID,                                    -- one version of a fact; a re-inserted fact_id keeps only its newest row
    ts              DateTime64(3, 'UTC') DEFAULT now64(3),   -- client time, informational only
    kind            LowCardinality(String),                  -- must be an active row of curated_fact_kinds, else the views drop it
    subject         String,
    series          LowCardinality(String) DEFAULT '',       -- platform / backend / curve
    metric          LowCardinality(String) DEFAULT '',
    slot            String,                                  -- recomputed from kind, subject, series, metric, dims_key by chk_slot
    dims_key        String,                                  -- sorted key=value pairs of dims joined by char(31)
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
    actor           String,                                  -- proposer, as asserted by the writer
    actor_kind      LowCardinality(String) DEFAULT 'human',
    reason          String DEFAULT '',
    props           Map(LowCardinality(String), String),
    audit_uuid      UUID DEFAULT generateUUIDv7(),
    audit_timestamp DateTime64(3) DEFAULT now64(3),
    writer_login    String MATERIALIZED currentUser(),
    server_ts       DateTime64(3, 'UTC') MATERIALIZED now64(3),
    row_seq         UInt64 MATERIALIZED toUnixTimestamp64Nano(now64(9)),
    content_digest  String MATERIALIZED lower(hex(SHA256(toJSONString(tuple(
        kind, slot, subject, series, metric, arrayMap(k -> (k, dims[k]), arraySort(mapKeys(dims))),
        arrayMap(k -> (k, attrs[k]), arraySort(mapKeys(attrs))), items,
        value, unit, text, status, evidence_class, margin_pct, as_of, valid_from, valid_to, review_by, source_kind,
        source_title, source_url, source_doc, source_page, source_locator, source_digest, retrieved_at, owner,
        actor, actor_kind, round_id, supersedes))))),

    CONSTRAINT chk_class      CHECK evidence_class IN ('derived', 'reported', 'published', 'estimate', 'gap'),
    CONSTRAINT chk_estimate   CHECK evidence_class != 'estimate' OR margin_pct IS NOT NULL,
    CONSTRAINT chk_published  CHECK evidence_class != 'published' OR (match(source_url, '[^[:space:]]') AND retrieved_at IS NOT NULL),
    CONSTRAINT chk_source     CHECK source_kind IN ('document', 'announcement', 'public_page', 'meeting', 'derived', 'import'),
    CONSTRAINT chk_kind       CHECK match(kind, '^[a-z][a-z0-9_]{1,31}$'),
    CONSTRAINT chk_owner      CHECK match(owner, '[^[:space:]]'),
    CONSTRAINT chk_actor      CHECK match(actor, '^[a-z0-9._@+-]{1,128}$'),
    CONSTRAINT chk_actor_kind CHECK actor_kind IN ('human', 'anonymous', 'agent', 'service'),
    CONSTRAINT chk_dims_chars CHECK NOT arrayExists(x -> match(x, '[=|[:cntrl:]]'), arrayConcat(mapKeys(dims), mapValues(dims))),
    CONSTRAINT chk_nfc        CHECK normalizeUTF8NFC(subject) = subject AND normalizeUTF8NFC(series) = series AND normalizeUTF8NFC(metric) = metric,
    CONSTRAINT chk_dims_key   CHECK dims_key = arrayStringConcat(arrayMap(k -> concat(k, '=', dims[k]), arraySort(mapKeys(dims))), char(31)),
    CONSTRAINT chk_slot       CHECK slot = concat(kind, '|', replaceAll(replaceAll(subject, '%', '%25'), '|', '%7C'), '|',
                                                  replaceAll(replaceAll(series, '%', '%25'), '|', '%7C'), '|',
                                                  replaceAll(replaceAll(metric, '%', '%25'), '|', '%7C'), '|',
                                                  substring(lower(hex(SHA256(dims_key))), 1, 12)),
    CONSTRAINT chk_fact       CHECK fact_id != toUUID('00000000-0000-0000-0000-000000000000'),
    CONSTRAINT chk_value      CHECK value IS NULL OR (isFinite(value) AND value >= 0),
    CONSTRAINT chk_margin     CHECK margin_pct IS NULL OR (isFinite(margin_pct) AND margin_pct >= 0),
    CONSTRAINT chk_as_of      CHECK as_of >= toDate('2000-01-01') AND as_of <= today() + 1,
    CONSTRAINT chk_validity   CHECK valid_from IS NULL OR valid_to IS NULL OR valid_to >= valid_from,
    CONSTRAINT chk_ts         CHECK ts BETWEEN now64(3) - INTERVAL 1 DAY AND now64(3) + INTERVAL 1 DAY
)
ENGINE = MergeTree()
ORDER BY (kind, slot, row_seq, fact_id);

-- approve | reject | retract per fact version. An approval names the content_digest it approved and counts only
-- while the version still has that digest. The newest decision wins, except that a reject or retract by a
-- trusted human writer is final for that version (propose a new version to change it).
CREATE TABLE IF NOT EXISTS curated_fact_decisions
(
    decision_id     UUID,
    ts              DateTime64(3, 'UTC') DEFAULT now64(3),   -- client time, informational only
    fact_id         UUID,
    decision        LowCardinality(String),
    decided_by      String,                                  -- as asserted by the writer
    actor_kind      LowCardinality(String) DEFAULT 'human',
    approved_digest String DEFAULT '',                       -- content_digest of the version the decider saw
    self_approved   Bool DEFAULT false,                      -- informational; the views derive it from the names
    reason          String DEFAULT '',
    props           Map(LowCardinality(String), String),
    audit_uuid      UUID DEFAULT generateUUIDv7(),
    audit_timestamp DateTime64(3) DEFAULT now64(3),
    writer_login    String MATERIALIZED currentUser(),
    server_ts       DateTime64(3, 'UTC') MATERIALIZED now64(3),
    row_seq         UInt64 MATERIALIZED toUnixTimestamp64Nano(now64(9)),

    CONSTRAINT chk_decision   CHECK decision IN ('approve', 'reject', 'retract'),
    CONSTRAINT chk_by         CHECK match(decided_by, '^[a-z0-9._@+-]{1,128}$'),
    CONSTRAINT chk_actor_kind CHECK actor_kind IN ('human', 'anonymous', 'agent', 'service'),
    CONSTRAINT chk_digest     CHECK decision != 'approve' OR match(approved_digest, '^[0-9a-f]{64}$'),
    CONSTRAINT chk_self       CHECK NOT self_approved OR match(reason, '[^[:space:]]'),
    CONSTRAINT chk_retract    CHECK decision = 'approve' OR match(reason, '[^[:space:]]'),
    CONSTRAINT chk_decision_id CHECK decision_id != toUUID('00000000-0000-0000-0000-000000000000'),
    CONSTRAINT chk_ts         CHECK ts BETWEEN now64(3) - INTERVAL 1 DAY AND now64(3) + INTERVAL 1 DAY
)
ENGINE = MergeTree()
ORDER BY (fact_id, row_seq, decision_id);

-- The allowed kinds. A new kind is a row here, not a migration; the newest row per kind wins.
CREATE TABLE IF NOT EXISTS curated_fact_kinds
(
    ts               DateTime64(3, 'UTC') DEFAULT now64(3),  -- client time, informational only
    kind             LowCardinality(String),
    description      String DEFAULT '',
    value_required   Bool DEFAULT false,
    ignores_validity Bool DEFAULT false,                     -- valid_from/valid_to do not hide a version (dated notes)
    required_attrs   Array(String),
    required_dims    Array(String),
    active           Bool DEFAULT true,
    actor            String,
    audit_uuid       UUID DEFAULT generateUUIDv7(),
    audit_timestamp  DateTime64(3) DEFAULT now64(3),
    writer_login     String MATERIALIZED currentUser(),
    server_ts        DateTime64(3, 'UTC') MATERIALIZED now64(3),
    row_seq          UInt64 MATERIALIZED toUnixTimestamp64Nano(now64(9)),

    CONSTRAINT chk_kind  CHECK match(kind, '^[a-z][a-z0-9_]{1,31}$'),
    CONSTRAINT chk_actor CHECK match(actor, '^[a-z0-9._@+-]{1,128}$'),
    CONSTRAINT chk_ts    CHECK ts BETWEEN now64(3) - INTERVAL 1 DAY AND now64(3) + INTERVAL 1 DAY
)
ENGINE = MergeTree()
ORDER BY (kind, row_seq);

-- Logins whose rows count as verified. Trust is read now, not at write time: deactivating a login un-verifies its
-- past rows. INSERT on this table belongs to an admin role only, one row per statement (row_seq orders statements).
CREATE TABLE IF NOT EXISTS curated_fact_trusted_writers
(
    login           String,
    role            LowCardinality(String),                  -- dashboard (authenticates its users) | service | cli (never trusted)
    active          Bool DEFAULT true,
    added_by        String,
    added_at        DateTime64(3, 'UTC') DEFAULT now64(3),
    audit_uuid      UUID DEFAULT generateUUIDv7(),
    audit_timestamp DateTime64(3) DEFAULT now64(3),
    server_ts       DateTime64(3, 'UTC') MATERIALIZED now64(3),
    row_seq         UInt64 MATERIALIZED toUnixTimestamp64Nano(now64(9)),

    CONSTRAINT chk_role  CHECK role IN ('dashboard', 'service', 'cli'),
    CONSTRAINT chk_login CHECK match(login, '[^[:space:]]'),
    CONSTRAINT chk_added CHECK match(added_by, '^[a-z0-9._@+-]{1,128}$')
)
ENGINE = MergeTree()
ORDER BY (login, row_seq);

CREATE VIEW IF NOT EXISTS v_curated_fact_trusted_writers AS
SELECT w.login AS login, argMax(w.role, (w.row_seq, w.audit_uuid)) AS role, argMax(w.active, (w.row_seq, w.audit_uuid)) AS active
FROM curated_fact_trusted_writers AS w  -- qualified: the aliases would shadow the columns
GROUP BY w.login;

CREATE VIEW IF NOT EXISTS v_curated_fact_kind_defs AS
SELECT
    k.kind                                                    AS kind,
    argMax(k.description, (k.row_seq, k.audit_uuid))        AS description,
    argMax(k.value_required, (k.row_seq, k.audit_uuid))     AS value_required,
    argMax(k.ignores_validity, (k.row_seq, k.audit_uuid))   AS ignores_validity,
    argMax(k.required_attrs, (k.row_seq, k.audit_uuid))     AS required_attrs,
    argMax(k.required_dims, (k.row_seq, k.audit_uuid))      AS required_dims,
    argMax(k.active, (k.row_seq, k.audit_uuid))             AS active
FROM curated_fact_kinds AS k
GROUP BY k.kind;

-- One row per fact_id: the FIRST row written is the version. A later row with the same fact_id is ignored, so a
-- re-insert can neither replace the content an approval named nor reset its actor, round or lineage.
CREATE VIEW IF NOT EXISTS v_curated_fact_versions AS
SELECT e.*, e.writer_login AS writer_login, e.server_ts AS server_ts, e.row_seq AS row_seq, e.content_digest AS content_digest
FROM curated_fact_events AS e
ORDER BY e.fact_id, e.row_seq ASC, e.audit_uuid ASC
LIMIT 1 BY e.fact_id;

-- Later rows that reuse a fact_id with different content: ignored by every view, listed here.
CREATE VIEW IF NOT EXISTS v_curated_fact_conflicts AS
SELECT e.fact_id AS fact_id, e.kind AS kind, e.slot AS slot, e.writer_login AS writer_login, e.server_ts AS server_ts,
       e.content_digest AS ignored_digest, v.content_digest AS version_digest, v.writer_login AS version_writer
FROM curated_fact_events AS e
INNER JOIN v_curated_fact_versions AS v ON v.fact_id = e.fact_id
WHERE e.content_digest != v.content_digest;

-- Per version: the decision in force. A trusted decision always outranks an untrusted one whatever the time, then
-- the newest wins; a reject or retract by a trusted human is final for the version.
CREATE VIEW IF NOT EXISTS v_curated_fact_decision_state AS
SELECT
    y.fact_id AS fact_id,
    max(y.is_stop) AS stopped,
    if(stopped, argMaxIf(y.decision, y.k, y.is_stop), argMax(y.decision, y.k))               AS decision,
    if(stopped, argMaxIf(y.decided_by, y.k, y.is_stop), argMax(y.decided_by, y.k))           AS decided_by,
    if(stopped, argMaxIf(y.actor_kind, y.k, y.is_stop), argMax(y.actor_kind, y.k))           AS decider_kind,
    if(stopped, argMaxIf(y.reason, y.k, y.is_stop), argMax(y.reason, y.k))                   AS reason,
    if(stopped, argMaxIf(y.approved_digest, y.k, y.is_stop), argMax(y.approved_digest, y.k)) AS approved_digest,
    if(stopped, argMaxIf(y.trusted, y.k, y.is_stop), argMax(y.trusted, y.k))                 AS trusted,
    if(stopped, argMaxIf(y.server_ts, y.k, y.is_stop), argMax(y.server_ts, y.k))             AS decided_at
FROM
(
    SELECT
        x.fact_id AS fact_id, x.decision AS decision, x.decided_by AS decided_by, x.actor_kind AS actor_kind,
        x.reason AS reason, x.approved_digest AS approved_digest, x.server_ts AS server_ts,
        x.writer_login IN (SELECT login FROM v_curated_fact_trusted_writers WHERE active AND role = 'dashboard') AS trusted,
        tuple(trusted, x.row_seq, x.decision_id) AS k,
        x.decision IN ('reject', 'retract') AND trusted AND x.actor_kind = 'human' AS is_stop
    FROM curated_fact_decisions AS x
) AS y
GROUP BY y.fact_id;

-- Every version of every kind with its decision in force ('' = pending). The joined columns are ifNull-wrapped so
-- the view is the same under join_use_nulls 0 and 1. An approval is ignored (ignored_because) unless:
--   its digest is the version's current content_digest (else content_changed);
--   it is a human decision written by a trusted dashboard login (else needs_trusted_approval);
--   a self-approval (decider is the proposer) also has a reason (else self_needs_reason).
-- An ignored approval leaves the version pending. approved_any: the approval names the current content, whoever
-- wrote it (v_curated_facts_unverified, for dev and preview only).
CREATE VIEW IF NOT EXISTS v_curated_fact_state_all AS
SELECT
    s.* EXCEPT (r_decision, r_by, r_kind, r_reason, r_digest, r_trusted, r_at),
    r_decision != '' AND r_decision = 'approve' AND ignored_because != '' AS approval_ignored,
    multiIf(
        r_decision != 'approve', '',
        r_digest != s.content_digest, 'content_changed',
        NOT (r_trusted AND r_kind = 'human'), 'needs_trusted_approval',
        r_by = s.actor AND NOT match(r_reason, '[^[:space:]]'), 'self_needs_reason',
        '') AS ignored_because,
    r_decision = 'approve' AND r_digest = s.content_digest         AS approved_any,
    ifNull(r_at, toDateTime64(0, 3, 'UTC'))                      AS any_decided_at,
    if(approval_ignored, '', r_decision)                         AS decision,
    r_by                                                         AS decided_by,
    r_kind                                                       AS decider_kind,
    decision = 'approve' AND r_trusted                           AS approved_by_verified,
    if(decision = '', NULL, r_at)                                AS decided_at,
    decision = 'approve' AND r_by = s.actor                      AS self_approved,
    r_reason                                                     AS decision_reason,
    s.kind IN (SELECT kind FROM v_curated_fact_kind_defs WHERE ignores_validity) AS ignores_validity,
    NOT ignores_validity AND s.valid_to IS NOT NULL AND s.valid_to < today()     AS expired,
    NOT ignores_validity AND s.valid_from IS NOT NULL AND s.valid_from > today() AS not_yet_valid,
    dateDiff('day', s.as_of, today())                            AS age_days,
    s.review_by IS NOT NULL AND s.review_by < today()            AS review_overdue
FROM
(
    SELECT
        f.*,
        f.writer_login IN (SELECT login FROM v_curated_fact_trusted_writers WHERE active AND role = 'dashboard') AS verified,
        ifNull(d.decision, '')         AS r_decision,
        ifNull(d.decided_by, '')       AS r_by,
        ifNull(d.decider_kind, '')     AS r_kind,
        ifNull(d.reason, '')           AS r_reason,
        ifNull(d.approved_digest, '')  AS r_digest,
        ifNull(d.trusted, false)       AS r_trusted,
        d.decided_at                   AS r_at
    FROM v_curated_fact_versions AS f
    LEFT JOIN v_curated_fact_decision_state AS d ON d.fact_id = f.fact_id
) AS s;

-- The newest approved version per slot (as_of, then decision time, server_ts, fact_id), over every kind. A version
-- not yet valid is skipped (the older one stays until it starts); an expired newest version leaves the slot empty.
CREATE VIEW IF NOT EXISTS v_curated_fact_in_force AS
SELECT *
FROM
(
    SELECT *
    FROM v_curated_fact_state_all
    WHERE decision = 'approve' AND NOT not_yet_valid
    ORDER BY kind, slot, as_of DESC, decided_at DESC, server_ts DESC, fact_id DESC
    LIMIT 1 BY kind, slot
)
WHERE NOT expired;

-- Everything approved by anyone, over every kind: not for production pages.
CREATE VIEW IF NOT EXISTS v_curated_fact_in_force_any AS
SELECT *
FROM
(
    SELECT *
    FROM v_curated_fact_state_all
    WHERE approved_any AND NOT not_yet_valid
    ORDER BY kind, slot, as_of DESC, any_decided_at DESC, server_ts DESC, fact_id DESC
    LIMIT 1 BY kind, slot
)
WHERE NOT expired;

-- Dev and preview only: the in-force version per slot whoever approved it. Never read by a production page.
CREATE VIEW IF NOT EXISTS v_curated_facts_unverified AS
SELECT * FROM v_curated_fact_in_force_any
WHERE kind IN (SELECT kind FROM v_curated_fact_kind_defs WHERE active);

-- Every registered kind, newest row. approved_versions counts the versions in force (not superseded ones);
-- hidden_versions is how many of them the views hide because the kind is inactive.
CREATE VIEW IF NOT EXISTS v_curated_fact_kinds AS
SELECT
    g.kind AS kind, g.description AS description, g.value_required AS value_required,
    g.ignores_validity AS ignores_validity, g.required_attrs AS required_attrs,
    g.required_dims AS required_dims, g.active AS active,
    ifNull(c.approved_versions, 0) AS approved_versions,
    if(g.active, 0, ifNull(c.approved_versions, 0)) AS hidden_versions
FROM v_curated_fact_kind_defs AS g
LEFT JOIN
(
    SELECT t.kind AS kind, count() AS approved_versions
    FROM v_curated_fact_in_force AS t
    GROUP BY t.kind
) AS c ON c.kind = g.kind;

-- Versions of an active kind.
CREATE VIEW IF NOT EXISTS v_curated_fact_state AS
SELECT * FROM v_curated_fact_state_all
WHERE kind IN (SELECT kind FROM v_curated_fact_kind_defs WHERE active);

-- The fact in force per slot, with revealed_by_retract: a newer version of the slot was retracted, so this older
-- approved version is showing again.
CREATE VIEW IF NOT EXISTS v_curated_facts AS
SELECT w.*, ifNull(r.retracted_as_of > w.as_of, false) AS revealed_by_retract
FROM
(
    SELECT * FROM v_curated_fact_in_force
    WHERE kind IN (SELECT kind FROM v_curated_fact_kind_defs WHERE active)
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

-- Awaiting a decision (or holding an ignored approval): the approver's queue. Never read by a page.
CREATE VIEW IF NOT EXISTS v_curated_fact_pending AS
SELECT * FROM v_curated_fact_state WHERE decision = '';

-- Versions the views cannot show because their kind is unregistered or inactive.
CREATE VIEW IF NOT EXISTS v_curated_fact_orphans AS
SELECT
    fact_id, kind, slot, subject, as_of, decision,
    if(kind IN (SELECT kind FROM v_curated_fact_kind_defs), 'inactive', 'unregistered') AS reason
FROM v_curated_fact_state_all
WHERE kind NOT IN (SELECT kind FROM v_curated_fact_kind_defs WHERE active);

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

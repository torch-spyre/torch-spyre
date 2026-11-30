-- Who owns a ClickHouse login and where its credential is used, one row per login, rewritten on every
-- edit; the row with the greatest `version` wins, so read it through FINAL. Holds names and ids of
-- where a secret lives (a GitHub secret name, a Jenkins credential id, a Secret name), never a secret.
CREATE TABLE IF NOT EXISTS login_catalog
(
    login        String,
    version      DateTime64(3, 'UTC'), -- writer-supplied, strictly increasing per login
    owner        String DEFAULT '',
    criticality  LowCardinality(String) DEFAULT 'unset',
    consumers    String DEFAULT '[]',  -- JSON [{"kind": ..., "ref": ..., "note": ...}, ...]
    rotation_due Nullable(Date),
    notes        String DEFAULT '',
    updated_by   String,
    CONSTRAINT chk_criticality CHECK criticality IN ('unset', 'low', 'medium', 'high', 'critical')
)
ENGINE = ReplacingMergeTree(version)
ORDER BY login;

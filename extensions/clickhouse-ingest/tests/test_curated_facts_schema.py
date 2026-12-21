# Copyright 2026 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""curated_fact_* tables are append-only; v_curated_facts is the newest approved version per slot."""

import json

import pytest
from spyre_clickhouse_ingest.apply_schema import SCHEMA_DIR, SchemaApplier

NIL = "00000000-0000-0000-0000-000000000000"


@pytest.fixture
def chdb_session():
    session = pytest.importorskip("chdb.session")
    s = session.Session()
    for stmt in SchemaApplier.statements(
        (SCHEMA_DIR / "91-curated-facts.sql").read_text()
    ):
        s.query(stmt)
    for kind, value_required, ignores in (
        ("projection", 1, 0),
        ("published_figure", 1, 0),
        ("model", 0, 0),
        ("note", 0, 1),
    ):
        s.query(
            "INSERT INTO curated_fact_kinds (kind, value_required, ignores_validity, actor) VALUES "
            f"('{kind}', {value_required}, {ignores}, 'admin@example.com')"
        )
    yield s
    s.close()


def _fact(n, **over):
    row = {
        "fact_id": f"018f0000-0000-7000-8000-00000000000{n}",
        "ts": f"2026-12-0{n} 00:00:00",
        "kind": "projection",
        "subject": "model-a",
        "series": "platform-a",
        "metric": "tput",
        "slot": "projection|model-a|platform-a|tput|x",
        "value": 100.0 * n,
        "unit": "tok/s",
        "evidence_class": "reported",
        "as_of": f"2026-12-0{n}",
        "source_kind": "document",
        "owner": "owner-a",
        "actor": "amy@example.com",
    }
    return {**row, **over}


def _decision(n, fact, decision="approve", **over):
    row = {
        "decision_id": f"018f0000-0000-7000-9000-00000000000{n}",
        "ts": f"2026-12-1{n} 00:00:00",
        "fact_id": f"018f0000-0000-7000-8000-00000000000{fact}",
        "decision": decision,
        "decided_by": "bob@example.com",
    }
    return {**row, **over}


def _insert(s, table, row):
    s.query(f"INSERT INTO {table} FORMAT JSONEachRow\n" + json.dumps(row))


def _rows(s, sql):
    raw = s.query(sql, "JSONEachRow").data()
    raw = raw.decode() if isinstance(raw, bytes) else raw
    return [json.loads(line) for line in raw.splitlines()]


@pytest.mark.parametrize(
    "bad",
    [
        {"evidence_class": "measured"},
        {"evidence_class": "estimate"},
        {"evidence_class": "estimate", "margin_pct": None},
        {"evidence_class": "published", "source_url": ""},
        {"evidence_class": "published", "source_url": "https://example.com/a"},
        {"source_kind": "hearsay"},
        {"owner": ""},
        {"actor": ""},
        {"actor_kind": "root"},
        {"slot": ""},
        {"fact_id": NIL},
        {"kind": "Bad Kind"},
        {"owner": "  "},
        {"actor": "\t"},
        {"slot": " "},
        {"slot": "note|a|||x"},
        {
            "evidence_class": "published",
            "source_url": " ",
            "retrieved_at": "2026-12-02 00:00:00",
        },
        {"as_of": "1999-12-31"},
        {"as_of": "2099-01-01"},
        {"valid_from": "2026-12-05", "valid_to": "2026-12-01"},
        {"value": -1},
        {"evidence_class": "estimate", "margin_pct": -5},
    ],
)
def test_an_event_that_breaks_a_rule_is_rejected(chdb_session, bad):
    with pytest.raises(Exception, match="VIOLATED_CONSTRAINT|violated"):
        _insert(chdb_session, "curated_fact_events", _fact(1, **bad))


def test_estimate_and_published_rows_that_meet_their_rules_are_accepted(chdb_session):
    s = chdb_session
    _insert(
        s, "curated_fact_events", _fact(1, evidence_class="estimate", margin_pct=15)
    )
    _insert(
        s,
        "curated_fact_events",
        _fact(
            2,
            evidence_class="published",
            source_url="https://example.com/a",
            retrieved_at="2026-12-02 00:00:00",
        ),
    )
    assert _rows(s, "SELECT count() AS n FROM curated_fact_events") == [{"n": 2}]


@pytest.mark.parametrize(
    "bad",
    [
        {"decision": "maybe"},
        {"decided_by": ""},
        {"self_approved": True},
        {"decision": "retract"},
        {"decision": "reject"},
        {"decision_id": NIL},
        {"decided_by": "  "},
        {"decision": "retract", "reason": "  "},
        {"self_approved": True, "reason": " "},
    ],
)
def test_a_decision_that_breaks_a_rule_is_rejected(chdb_session, bad):
    with pytest.raises(Exception, match="VIOLATED_CONSTRAINT|violated"):
        _insert(chdb_session, "curated_fact_decisions", _decision(1, 1, **bad))


def test_a_pending_proposal_is_not_in_force(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    assert _rows(s, "SELECT * FROM v_curated_facts") == []
    pending = _rows(s, "SELECT fact_id, decision FROM v_curated_fact_pending")
    assert [p["decision"] for p in pending] == [""]


def test_the_newest_approved_version_wins_and_older_ones_stay_in_history(chdb_session):
    s = chdb_session
    for n in (1, 2, 3):
        _insert(s, "curated_fact_events", _fact(n))
    _insert(s, "curated_fact_decisions", _decision(1, 1))
    _insert(s, "curated_fact_decisions", _decision(2, 2))
    got = _rows(s, "SELECT value FROM v_curated_facts")
    assert got == [{"value": 200.0}]  # version 3 is still pending
    hist = _rows(s, "SELECT value FROM v_curated_fact_history ORDER BY as_of")
    assert [h["value"] for h in hist] == [100.0, 200.0]
    assert _rows(s, "SELECT revealed_by_retract AS r FROM v_curated_facts") == [
        {"r": False}
    ]


def test_retracting_the_newest_version_reveals_the_previous_approved_one(chdb_session):
    s = chdb_session
    for n in (1, 2):
        _insert(s, "curated_fact_events", _fact(n))
    _insert(s, "curated_fact_decisions", _decision(1, 1))
    _insert(s, "curated_fact_decisions", _decision(2, 2))
    _insert(s, "curated_fact_decisions", _decision(3, 2, "retract", reason="typo"))
    got = _rows(s, "SELECT value, revealed_by_retract AS r FROM v_curated_facts")
    assert got == [{"value": 100.0, "r": True}]
    hist = _rows(s, "SELECT value, status FROM v_curated_fact_history ORDER BY value")
    assert hist == [
        {"value": 100.0, "status": "approved"},
        {"value": 200.0, "status": "retracted"},
    ]
    _insert(
        s, "curated_fact_decisions", _decision(4, 1, "retract", reason="wrong source")
    )
    assert _rows(s, "SELECT * FROM v_curated_facts") == []


def test_a_rejected_version_never_shows(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    _insert(s, "curated_fact_decisions", _decision(1, 1, "reject", reason="no source"))
    assert _rows(s, "SELECT * FROM v_curated_facts") == []
    assert _rows(s, "SELECT * FROM v_curated_fact_pending") == []


def test_the_newest_decision_per_version_wins(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    _insert(s, "curated_fact_decisions", _decision(1, 1, "reject", reason="no source"))
    _insert(s, "curated_fact_decisions", _decision(2, 1))
    assert len(_rows(s, "SELECT * FROM v_curated_facts")) == 1


def test_slots_are_independent(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    _insert(
        s,
        "curated_fact_events",
        _fact(2, slot="projection|model-b|platform-a|tput|x", subject="model-b"),
    )
    _insert(s, "curated_fact_decisions", _decision(1, 1))
    _insert(s, "curated_fact_decisions", _decision(2, 2))
    got = _rows(s, "SELECT subject FROM v_curated_facts ORDER BY subject")
    assert [g["subject"] for g in got] == ["model-a", "model-b"]


def test_self_approval_is_visible_even_without_the_flag(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    _insert(
        s, "curated_fact_events", _fact(2, slot="projection|model-b|platform-a|tput|x")
    )
    _insert(s, "curated_fact_decisions", _decision(1, 1, decided_by="amy@example.com"))
    _insert(
        s,
        "curated_fact_decisions",
        _decision(
            2,
            2,
            decided_by="amy@example.com",
            self_approved=True,
            reason="owner absent",
        ),
    )
    got = _rows(
        s, "SELECT fact_id, self_approved FROM v_curated_facts ORDER BY fact_id"
    )
    assert [g["self_approved"] for g in got] == [True, True]


def test_an_independent_approval_is_not_self_approved(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    _insert(s, "curated_fact_decisions", _decision(1, 1))
    assert _rows(s, "SELECT self_approved, decided_by FROM v_curated_facts") == [
        {"self_approved": False, "decided_by": "bob@example.com"}
    ]


def test_a_kind_that_is_not_registered_is_invisible_until_registered(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1, kind="widget", slot="widget|a|||x"))
    _insert(s, "curated_fact_decisions", _decision(1, 1))
    assert _rows(s, "SELECT * FROM v_curated_facts") == []
    s.query(
        "INSERT INTO curated_fact_kinds (kind, actor) VALUES ('widget', 'admin@example.com')"
    )
    assert len(_rows(s, "SELECT * FROM v_curated_facts")) == 1
    s.query(
        "INSERT INTO curated_fact_kinds (kind, active, actor, ts) VALUES ('widget', 0, 'admin@example.com', now64(3) + 1)"
    )
    assert _rows(s, "SELECT * FROM v_curated_facts") == []


def test_review_overdue_flag(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1, review_by="2026-01-01"))
    _insert(
        s,
        "curated_fact_events",
        _fact(2, slot="projection|model-b|platform-a|tput|x", review_by="2099-01-01"),
    )
    _insert(s, "curated_fact_decisions", _decision(1, 1))
    _insert(s, "curated_fact_decisions", _decision(2, 2))
    got = _rows(s, "SELECT review_overdue FROM v_curated_facts ORDER BY fact_id")
    assert [g["review_overdue"] for g in got] == [True, False]


def test_typed_views_cast_their_kind(chdb_session):
    s = chdb_session
    _insert(
        s,
        "curated_fact_events",
        _fact(
            1,
            dims={"input_len": "128", "output_len": "64", "concurrency": "4"},
            margin_pct=10,
            evidence_class="estimate",
        ),
    )
    _insert(
        s,
        "curated_fact_events",
        _fact(
            2,
            kind="published_figure",
            slot="published_figure|model-a|acc-a|tput|x",
            series="acc-a",
            evidence_class="published",
            source_url="https://example.com/a",
            retrieved_at="2026-12-02 00:00:00",
            attrs={"comparability": "exact"},
        ),
    )
    _insert(
        s,
        "curated_fact_events",
        _fact(
            3,
            kind="model",
            slot="model|model-a|||x",
            value=None,
            attrs={
                "category": "dense",
                "model_type": "decoder",
                "moe": "0",
                "params_total_b": "7",
            },
            items=["model-a-instruct"],
        ),
    )
    for n in (1, 2, 3):
        _insert(s, "curated_fact_decisions", _decision(n, n))
    proj = _rows(
        s,
        "SELECT model, platform, input_len, concurrency, margin_pct FROM v_curated_projection",
    )
    assert proj == [
        {
            "model": "model-a",
            "platform": "platform-a",
            "input_len": 128,
            "concurrency": 4,
            "margin_pct": 10.0,
        }
    ]
    pub = _rows(s, "SELECT accelerator, comparability FROM v_curated_published")
    assert pub == [{"accelerator": "acc-a", "comparability": "exact"}]
    mod = _rows(
        s, "SELECT category, moe, params_total_b, aliases FROM v_curated_models"
    )
    assert mod == [
        {
            "category": "dense",
            "moe": False,
            "params_total_b": 7.0,
            "aliases": ["model-a-instruct"],
        }
    ]


def _approve(s, *facts):
    for n in facts:
        _insert(s, "curated_fact_decisions", _decision(n, n))


def test_a_kind_that_ignores_validity_shows_past_valid_to_others_expire(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1, valid_to="2026-12-02"))
    _insert(
        s,
        "curated_fact_events",
        _fact(2, kind="note", slot="note|inc|||x", valid_to="2026-12-02"),
    )
    _approve(s, 1, 2)
    assert [r["kind"] for r in _rows(s, "SELECT kind FROM v_curated_facts")] == ["note"]
    flags = _rows(s, "SELECT kind, expired FROM v_curated_fact_state ORDER BY kind")
    assert flags == [
        {"kind": "note", "expired": False},
        {"kind": "projection", "expired": True},
    ]


def test_ignoring_validity_is_a_kind_setting_not_a_name(chdb_session):
    s = chdb_session
    s.query(
        "INSERT INTO curated_fact_kinds (kind, ignores_validity, actor) VALUES ('bulletin', 1, 'a')"
    )
    _insert(
        s,
        "curated_fact_events",
        _fact(1, kind="bulletin", slot="bulletin|x|||x", valid_to="2026-12-02"),
    )
    _approve(s, 1)
    assert len(_rows(s, "SELECT * FROM v_curated_facts")) == 1


def test_an_expired_newest_version_does_not_revive_the_older_one(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    _insert(s, "curated_fact_events", _fact(2, valid_to="2026-12-03"))
    _approve(s, 1, 2)
    assert _rows(s, "SELECT * FROM v_curated_facts") == []


def test_a_future_valid_from_waits_and_the_older_version_stays_until_then(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    _insert(s, "curated_fact_events", _fact(2, valid_from="2099-01-01"))
    _approve(s, 1, 2)
    assert _rows(s, "SELECT value FROM v_curated_facts") == [{"value": 100.0}]
    flags = _rows(
        s, "SELECT not_yet_valid AS n FROM v_curated_fact_state ORDER BY value"
    )
    assert flags == [{"n": False}, {"n": True}]


def test_equal_timestamps_resolve_deterministically_by_fact_id(chdb_session):
    s = chdb_session
    for n in (1, 2):
        _insert(
            s,
            "curated_fact_events",
            _fact(n, ts="2026-12-01 00:00:00", as_of="2026-12-01"),
        )
        _insert(s, "curated_fact_decisions", _decision(n, n, ts="2026-12-10 00:00:00"))
    for _ in range(3):
        assert _rows(s, "SELECT value FROM v_curated_facts") == [{"value": 200.0}]


def test_as_of_outranks_a_later_decision(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1, as_of="2026-12-09"))
    _insert(s, "curated_fact_events", _fact(2, as_of="2026-12-05"))
    _insert(s, "curated_fact_decisions", _decision(1, 1, ts="2026-12-10 00:00:00"))
    _insert(s, "curated_fact_decisions", _decision(2, 2, ts="2026-12-15 00:00:00"))
    assert _rows(s, "SELECT value FROM v_curated_facts") == [{"value": 100.0}]


def test_deactivating_a_kind_is_visible_as_orphans_not_silent(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    _insert(s, "curated_fact_events", _fact(2, kind="widget", slot="widget|a|||x"))
    _approve(s, 1, 2)
    s.query(
        "INSERT INTO curated_fact_kinds (kind, active, actor, ts) VALUES ('projection', 0, 'a', now64(3) + 1)"
    )
    assert _rows(s, "SELECT * FROM v_curated_facts") == []
    orphans = _rows(
        s, "SELECT kind, decision, reason FROM v_curated_fact_orphans ORDER BY kind"
    )
    assert orphans == [
        {"kind": "projection", "decision": "approve", "reason": "inactive"},
        {"kind": "widget", "decision": "approve", "reason": "unregistered"},
    ]
    kinds = _rows(
        s,
        "SELECT approved_versions AS a, hidden_versions AS h, active FROM v_curated_fact_kinds WHERE kind = 'projection'",
    )
    assert kinds == [{"a": 1, "h": 1, "active": False}]


def test_an_approval_of_an_import_or_service_round_needs_a_human(chdb_session):
    s = chdb_session
    _insert(
        s, "curated_fact_events", _fact(1, source_kind="import", actor_kind="service")
    )
    _insert(s, "curated_fact_decisions", _decision(1, 1, actor_kind="service"))
    assert _rows(s, "SELECT * FROM v_curated_facts") == []
    assert _rows(s, "SELECT approval_ignored AS i FROM v_curated_fact_pending") == [
        {"i": True}
    ]
    _insert(s, "curated_fact_decisions", _decision(2, 1))
    assert len(_rows(s, "SELECT * FROM v_curated_facts")) == 1


def test_a_case_variant_of_the_proposer_is_still_self_approval(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1, actor="Amy@Example.com"))
    _insert(
        s, "curated_fact_decisions", _decision(1, 1, decided_by=" amy@example.COM ")
    )
    assert _rows(s, "SELECT self_approved AS s FROM v_curated_facts") == [{"s": True}]


def test_only_a_verified_decision_is_marked_verified(chdb_session):
    s = chdb_session
    for n in (1, 2):
        _insert(s, "curated_fact_events", _fact(n, slot=f"projection|m{n}|||x"))
    _insert(s, "curated_fact_decisions", _decision(1, 1, actor_verified=True))
    _insert(s, "curated_fact_decisions", _decision(2, 2))
    got = _rows(
        s, "SELECT approved_by_verified AS v FROM v_curated_facts ORDER BY fact_id"
    )
    assert [g["v"] for g in got] == [True, False]


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
@pytest.mark.parametrize(
    "col, cls", [("value", "reported"), ("margin_pct", "estimate")]
)
def test_non_finite_numbers_are_rejected(chdb_session, bad, col, cls):
    with pytest.raises(Exception, match="VIOLATED_CONSTRAINT|violated"):
        chdb_session.query(
            f"INSERT INTO curated_fact_events (fact_id, kind, subject, slot, {col}, evidence_class, "
            "as_of, source_kind, owner, actor"
            + (", margin_pct" if col == "value" else ", value")
            + ") SELECT toUUID('018f0000-0000-7000-8000-0000000000aa'), 'projection', 'm', "
            f"'projection|m|||x', {bad}, '{cls}', toDate('2026-12-01'), 'document', 'o', 'amy', 1"
        )


def test_every_view_gives_the_same_rows_under_join_use_nulls_0_and_1(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    _insert(s, "curated_fact_events", _fact(2, slot="projection|m2|||x"))
    _insert(s, "curated_fact_events", _fact(3, slot="projection|m3|||x"))
    _insert(s, "curated_fact_decisions", _decision(1, 1))
    _insert(s, "curated_fact_decisions", _decision(3, 3, "retract", reason="typo"))
    views = [
        r["name"]
        for r in _rows(
            s,
            "SELECT name FROM system.tables WHERE database = currentDatabase() AND name LIKE 'v_curated%' ORDER BY name",
        )
    ]
    assert len(views) >= 9
    for view in views:
        sql = "SELECT * FROM {v} ORDER BY toString(tuple(*)) SETTINGS join_use_nulls = {n}"
        assert _rows(s, sql.format(v=view, n=0)) == _rows(s, sql.format(v=view, n=1)), (
            view
        )
    pending = _rows(
        s, "SELECT decision FROM v_curated_fact_pending SETTINGS join_use_nulls = 1"
    )
    assert pending == [{"decision": ""}]
    assert (
        len(_rows(s, "SELECT * FROM v_curated_facts SETTINGS join_use_nulls = 1")) == 1
    )

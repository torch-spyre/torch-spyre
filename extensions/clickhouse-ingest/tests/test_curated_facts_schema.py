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
    for kind, value_required in (
        ("projection", 1),
        ("published_figure", 1),
        ("model", 0),
        ("note", 0),
    ):
        s.query(
            "INSERT INTO curated_fact_kinds (kind, value_required, actor) VALUES "
            f"('{kind}', {value_required}, 'admin@example.com')"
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


def test_retracting_the_newest_version_reveals_the_previous_approved_one(chdb_session):
    s = chdb_session
    for n in (1, 2):
        _insert(s, "curated_fact_events", _fact(n))
    _insert(s, "curated_fact_decisions", _decision(1, 1))
    _insert(s, "curated_fact_decisions", _decision(2, 2))
    _insert(s, "curated_fact_decisions", _decision(3, 2, "retract", reason="typo"))
    assert _rows(s, "SELECT value FROM v_curated_facts") == [{"value": 100.0}]
    assert [
        r["value"] for r in _rows(s, "SELECT value FROM v_curated_fact_history")
    ] == [100.0]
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


def test_a_note_past_valid_to_still_shows_but_other_kinds_expire(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1, valid_to="2026-01-01"))
    _insert(
        s,
        "curated_fact_events",
        _fact(2, kind="note", slot="note|inc|||x", valid_to="2026-01-01"),
    )
    _insert(s, "curated_fact_decisions", _decision(1, 1))
    _insert(s, "curated_fact_decisions", _decision(2, 2))
    assert [r["kind"] for r in _rows(s, "SELECT kind FROM v_curated_facts")] == ["note"]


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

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
import time

import pytest
from spyre_clickhouse_ingest import facts
from spyre_clickhouse_ingest.apply_schema import SCHEMA_DIR, SchemaApplier

NIL = "00000000-0000-0000-0000-000000000000"
# chdb runs as 'default', so the fixture registers it as the trusted dashboard writer. What chdb cannot
# prove is that currentUser() is the authenticated login on a real server; see the PR's operations steps.
LOGIN = "default"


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
        _insert(
            s,
            "curated_fact_kinds",
            {
                "kind": kind,
                "value_required": value_required,
                "ignores_validity": ignores,
                "actor": "admin@example.com",
            },
        )
    _trust(s, "dashboard")
    yield s
    s.close()


def _trust(s, role, active=True):
    _insert(
        s,
        "curated_fact_trusted_writers",
        {
            "login": LOGIN,
            "role": role,
            "active": active,
            "added_by": "admin@example.com",
        },
    )


def _fact(n, **over):
    row = {
        "fact_id": f"018f0000-0000-7000-8000-00000000000{n}",
        "kind": "projection",
        "subject": "model-a",
        "series": "platform-a",
        "metric": "tput",
        "dims": {},
        "value": 100.0 * n,
        "unit": "tok/s",
        "evidence_class": "reported",
        "as_of": f"2026-12-0{n}",
        "source_kind": "document",
        "owner": "owner-a",
        "actor": "amy@example.com",
    }
    row.update(over)
    row.setdefault("dims_key", facts.dims_key(row["dims"]))
    row.setdefault(
        "slot",
        facts.compute_slot(
            row["kind"], row["subject"], row["series"], row["metric"], row["dims"]
        ),
    )
    return row


def _insert(s, table, row):
    s.query(f"INSERT INTO {table} FORMAT JSONEachRow\n" + json.dumps(row))
    time.sleep(
        0.004
    )  # the views order by server time, so sequential inserts need distinct milliseconds


def _digest(s, n):
    fid = f"018f0000-0000-7000-8000-00000000000{n}"
    return _rows(
        s,
        f"SELECT content_digest AS d FROM v_curated_fact_versions WHERE fact_id = '{fid}'",
    )[0]["d"]


def _decision(s, n, fact, decision="approve", **over):
    row = {
        "decision_id": f"018f0000-0000-7000-9000-{n:012d}",
        "fact_id": f"018f0000-0000-7000-8000-00000000000{fact}",
        "decision": decision,
        "decided_by": "bob@example.com",
        "approved_digest": _digest(s, fact),
    }
    if decision != "approve":
        row["reason"] = "because"
    row.update(over)
    _insert(s, "curated_fact_decisions", row)


def _rows(s, sql):
    raw = s.query(sql, "JSONEachRow").data()
    raw = raw.decode() if isinstance(raw, bytes) else raw
    return [json.loads(line) for line in raw.splitlines()]


def _approve(s, *ns):
    for n in ns:
        _decision(s, n, n)


@pytest.mark.parametrize(
    "bad",
    [
        {"evidence_class": "measured"},
        {"evidence_class": "estimate"},
        {"evidence_class": "estimate", "margin_pct": None},
        {"evidence_class": "published", "source_url": ""},
        {"evidence_class": "published", "source_url": "https://example.com/a"},
        {
            "evidence_class": "published",
            "source_url": " ",
            "retrieved_at": "2026-12-02 00:00:00",
        },
        {"source_kind": "hearsay"},
        {"owner": ""},
        {"owner": "  "},
        {"actor": ""},
        {"actor": "\t"},
        {"actor": "Amy@example.com"},
        {"actor": "amy@example.com "},
        {"actor": "amy\u00a0@example.com"},
        {"actor": "amy\u200b@example.com"},
        {"actor": "\u0430my@example.com"},
        {"actor_kind": "root"},
        {"slot": ""},
        {"slot": " "},
        {"slot": "note|a|||x"},
        {"slot": "projection|someone-else|platform-a|tput|abcdef012345"},
        {"dims_key": "tp=8"},
        {"fact_id": NIL},
        {"kind": "Bad Kind"},
        {"as_of": "1999-12-31"},
        {"as_of": "2099-01-01"},
        {"valid_from": "2026-12-05", "valid_to": "2026-12-01"},
        {"value": -1},
        {"evidence_class": "estimate", "margin_pct": -5},
        {"ts": "2099-01-01 00:00:00"},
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


def test_a_slot_that_matches_its_columns_is_accepted_even_with_dims(chdb_session):
    _insert(
        chdb_session,
        "curated_fact_events",
        _fact(1, dims={"tp": "8", "input_len": "128"}, subject="a|b%c"),
    )
    assert len(_rows(chdb_session, "SELECT * FROM curated_fact_events")) == 1


def test_a_victims_slot_cannot_be_claimed_by_another_subject(chdb_session):
    victim = _fact(1)
    attacker = _fact(2, subject="attacker", slot=victim["slot"])
    with pytest.raises(Exception, match="VIOLATED_CONSTRAINT|violated"):
        _insert(chdb_session, "curated_fact_events", attacker)


@pytest.mark.parametrize(
    "bad",
    [
        {"decision": "maybe"},
        {"decided_by": ""},
        {"decided_by": "  "},
        {"decided_by": "Bob@example.com"},
        {"decided_by": "b\u043eb@example.com"},
        {"self_approved": True},
        {"self_approved": True, "reason": " "},
        {"decision": "retract", "reason": ""},
        {"decision": "retract", "reason": "  "},
        {"decision": "reject", "reason": ""},
        {"decision_id": NIL},
        {"approved_digest": ""},
        {"approved_digest": "abc"},
        {"ts": "2099-01-01 00:00:00"},
    ],
)
def test_a_decision_that_breaks_a_rule_is_rejected(chdb_session, bad):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    with pytest.raises(Exception, match="VIOLATED_CONSTRAINT|violated"):
        _decision(s, 1, 1, **bad)


def test_a_future_ts_cannot_pin_a_decision_or_a_kind(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    with pytest.raises(Exception, match="VIOLATED_CONSTRAINT|violated"):
        _decision(s, 1, 1, "reject", ts="2099-01-01 00:00:00")
    with pytest.raises(Exception, match="VIOLATED_CONSTRAINT|violated"):
        _insert(
            s,
            "curated_fact_kinds",
            {
                "kind": "projection",
                "active": 0,
                "actor": "a",
                "ts": "2099-01-01 00:00:00",
            },
        )
    assert [
        k["active"]
        for k in _rows(
            s, "SELECT active FROM v_curated_fact_kinds WHERE kind = 'projection'"
        )
    ] == [True]


def test_the_server_assigns_the_writer_and_a_client_value_is_ignored_or_refused(
    chdb_session,
):
    s = chdb_session
    try:
        _insert(
            s,
            "curated_fact_events",
            _fact(1, writer_login="dashboard", server_ts="2000-01-01 00:00:00"),
        )
    except Exception:
        _insert(s, "curated_fact_events", _fact(1))
    got = _rows(
        s,
        "SELECT writer_login AS w, toYear(server_ts) AS y FROM v_curated_fact_versions",
    )
    assert got[0]["w"] == LOGIN and got[0]["y"] >= 2026


def test_a_pending_proposal_is_not_in_force(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    assert _rows(s, "SELECT * FROM v_curated_facts") == []
    assert [
        p["decision"] for p in _rows(s, "SELECT decision FROM v_curated_fact_pending")
    ] == [""]


def test_the_newest_approved_version_wins_and_older_ones_stay_in_history(chdb_session):
    s = chdb_session
    for n in (1, 2, 3):
        _insert(s, "curated_fact_events", _fact(n))
    _approve(s, 1, 2)
    assert _rows(s, "SELECT value FROM v_curated_facts") == [
        {"value": 200.0}
    ]  # version 3 is pending
    hist = _rows(s, "SELECT value FROM v_curated_fact_history ORDER BY as_of")
    assert [h["value"] for h in hist] == [100.0, 200.0]
    assert _rows(s, "SELECT revealed_by_retract AS r FROM v_curated_facts") == [
        {"r": False}
    ]


def test_retracting_the_newest_version_reveals_the_previous_approved_one(chdb_session):
    s = chdb_session
    for n in (1, 2):
        _insert(s, "curated_fact_events", _fact(n))
    _approve(s, 1, 2)
    _decision(s, 3, 2, "retract", reason="typo")
    got = _rows(s, "SELECT value, revealed_by_retract AS r FROM v_curated_facts")
    assert got == [{"value": 100.0, "r": True}]
    hist = _rows(s, "SELECT value, status FROM v_curated_fact_history ORDER BY value")
    assert hist == [
        {"value": 100.0, "status": "approved"},
        {"value": 200.0, "status": "retracted"},
    ]
    _decision(s, 4, 1, "retract", reason="wrong source")
    assert _rows(s, "SELECT * FROM v_curated_facts") == []


def test_a_rejected_version_never_shows(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    _decision(s, 1, 1, "reject", reason="no source")
    assert _rows(s, "SELECT * FROM v_curated_facts") == []
    assert _rows(s, "SELECT * FROM v_curated_fact_pending") == []


def test_an_untrusted_approval_does_not_reach_the_production_view(chdb_session):
    s = chdb_session
    _trust(s, "cli")  # the writer is not a trusted dashboard
    _insert(s, "curated_fact_events", _fact(1))
    _decision(
        s, 1, 1, decided_by="mallory2@example.com"
    )  # proposer approves under a second name
    assert _rows(s, "SELECT * FROM v_curated_facts") == []
    assert _rows(s, "SELECT ignored_because AS i FROM v_curated_fact_pending") == [
        {"i": "needs_trusted_approval"}
    ]
    assert _rows(s, "SELECT value FROM v_curated_facts_unverified") == [
        {"value": 100.0}
    ]
    _trust(s, "dashboard")  # the same decision, once its writer is trusted
    assert len(_rows(s, "SELECT * FROM v_curated_facts")) == 1


def test_an_untrusted_reject_is_not_final_but_a_trusted_human_one_is(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    _trust(s, "cli")
    _decision(s, 1, 1, "reject", reason="no source")
    _decision(s, 2, 1)  # newer, equally untrusted: the newest wins
    assert [
        r["value"] for r in _rows(s, "SELECT value FROM v_curated_facts_unverified")
    ] == [100.0]
    _trust(
        s, "dashboard"
    )  # now both decisions are trusted human ones: the reject is final
    assert _rows(s, "SELECT * FROM v_curated_facts") == []
    assert _rows(s, "SELECT * FROM v_curated_facts_unverified") == []
    assert _rows(s, "SELECT * FROM v_curated_fact_pending") == []


def test_a_trusted_retract_is_final_for_that_version_but_a_new_version_can_show(
    chdb_session,
):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    _approve(s, 1)
    _decision(s, 2, 1, "retract", reason="wrong")
    _decision(s, 3, 1)
    assert _rows(s, "SELECT * FROM v_curated_facts") == []
    _insert(s, "curated_fact_events", _fact(2))
    _approve(s, 2)
    assert _rows(s, "SELECT value FROM v_curated_facts") == [{"value": 200.0}]


def test_slots_are_independent(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    _insert(s, "curated_fact_events", _fact(2, subject="model-b"))
    _approve(s, 1, 2)
    got = _rows(s, "SELECT subject FROM v_curated_facts ORDER BY subject")
    assert [g["subject"] for g in got] == ["model-a", "model-b"]


def test_self_approval_needs_a_reason_and_a_trusted_writer(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    _decision(s, 1, 1, decided_by="amy@example.com")
    assert _rows(s, "SELECT * FROM v_curated_facts") == []
    assert _rows(s, "SELECT ignored_because AS i FROM v_curated_fact_pending") == [
        {"i": "self_needs_reason"}
    ]
    _decision(
        s, 2, 1, decided_by="amy@example.com", reason="owner away", self_approved=True
    )
    assert _rows(s, "SELECT self_approved AS s FROM v_curated_facts") == [{"s": True}]
    _trust(s, "cli")
    assert _rows(s, "SELECT * FROM v_curated_facts") == []


def test_an_independent_approval_is_not_self_approved(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    _approve(s, 1)
    assert _rows(s, "SELECT self_approved, decided_by FROM v_curated_facts") == [
        {"self_approved": False, "decided_by": "bob@example.com"}
    ]


def test_a_kind_that_is_not_registered_is_invisible_until_registered(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1, kind="widget"))
    _approve(s, 1)
    assert _rows(s, "SELECT * FROM v_curated_facts") == []
    _insert(s, "curated_fact_kinds", {"kind": "widget", "actor": "admin@example.com"})
    assert len(_rows(s, "SELECT * FROM v_curated_facts")) == 1
    _insert(
        s,
        "curated_fact_kinds",
        {"kind": "widget", "active": 0, "actor": "admin@example.com"},
    )
    assert _rows(s, "SELECT * FROM v_curated_facts") == []


def test_review_overdue_flag(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1, review_by="2026-01-01"))
    _insert(
        s, "curated_fact_events", _fact(2, subject="model-b", review_by="2099-01-01")
    )
    _approve(s, 1, 2)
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
            series="",
            metric="",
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
    _approve(s, 1, 2, 3)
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


def test_a_kind_that_ignores_validity_shows_past_valid_to_others_expire(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1, valid_to="2026-12-02"))
    _insert(s, "curated_fact_events", _fact(2, kind="note", valid_to="2026-12-02"))
    _approve(s, 1, 2)
    assert [r["kind"] for r in _rows(s, "SELECT kind FROM v_curated_facts")] == ["note"]
    flags = _rows(s, "SELECT kind, expired FROM v_curated_fact_state ORDER BY kind")
    assert flags == [
        {"kind": "note", "expired": False},
        {"kind": "projection", "expired": True},
    ]


def test_ignoring_validity_is_a_kind_setting_not_a_name(chdb_session):
    s = chdb_session
    _insert(
        s,
        "curated_fact_kinds",
        {"kind": "bulletin", "ignores_validity": 1, "actor": "a"},
    )
    _insert(s, "curated_fact_events", _fact(1, kind="bulletin", valid_to="2026-12-02"))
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
    rows = [_fact(n, as_of="2026-12-01") for n in (1, 2)]
    s.query(
        "INSERT INTO curated_fact_events FORMAT JSONEachRow\n"
        + "\n".join(json.dumps(r) for r in rows)
    )
    decisions = [
        {
            "decision_id": f"018f0000-0000-7000-9000-{n:012d}",
            "fact_id": r["fact_id"],
            "decision": "approve",
            "decided_by": "bob@example.com",
            "approved_digest": _digest(s, n),
        }
        for n, r in zip((1, 2), rows)
    ]
    s.query(
        "INSERT INTO curated_fact_decisions FORMAT JSONEachRow\n"
        + "\n".join(json.dumps(d) for d in decisions)
    )
    stamps = _rows(s, "SELECT uniqExact(server_ts) AS u FROM v_curated_fact_state_all")
    assert stamps == [{"u": 1}]
    for _ in range(3):
        assert _rows(s, "SELECT value FROM v_curated_facts") == [{"value": 200.0}]


def test_as_of_outranks_a_later_decision(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1, as_of="2026-12-09"))
    _insert(s, "curated_fact_events", _fact(2, as_of="2026-12-05"))
    _approve(s, 1, 2)
    assert _rows(s, "SELECT value FROM v_curated_facts") == [{"value": 100.0}]


def test_a_reinserted_fact_id_cannot_replace_an_approved_version(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1, value=1.0))
    _approve(s, 1)
    _insert(
        s, "curated_fact_events", _fact(1, value=999.0)
    )  # same fact_id, new content
    assert _rows(s, "SELECT value FROM v_curated_facts") == [{"value": 1.0}]
    assert _rows(s, "SELECT count() AS n FROM v_curated_fact_versions") == [{"n": 1}]
    conflicts = _rows(
        s,
        "SELECT fact_id, ignored_digest != version_digest AS d FROM v_curated_fact_conflicts",
    )
    assert conflicts == [{"fact_id": "018f0000-0000-7000-8000-000000000001", "d": True}]
    assert _rows(s, "SELECT count() AS n FROM v_curated_fact_pending") == [{"n": 0}]


def test_a_reinsert_cannot_rewrite_actor_round_or_lineage(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    _approve(s, 1)
    evil = _fact(
        1,
        actor="bob@example.com",
        round_id="evil",
        actor_kind="service",
        reason="x",
        props={"a": "b"},
        supersedes="018f0000-0000-7000-8000-000000000009",
    )
    _insert(s, "curated_fact_events", evil)
    got = _rows(
        s,
        "SELECT actor, round_id, actor_kind, ignored_because AS i, self_approved AS sa FROM v_curated_fact_state",
    )
    assert got == [
        {
            "actor": "amy@example.com",
            "round_id": "",
            "actor_kind": "human",
            "i": "",
            "sa": False,
        }
    ]
    assert len(_rows(s, "SELECT * FROM v_curated_fact_conflicts")) == 1


def test_a_changed_dims_map_has_its_own_digest_and_inherits_no_approval(chdb_session):
    s = chdb_session
    _insert(
        s, "curated_fact_events", _fact(1, dims={"input_len": "512", "output_len": "1"})
    )
    _insert(
        s,
        "curated_fact_events",
        _fact(2, dims={"input_len": "512", "output_len": "2"}, as_of="2026-12-01"),
    )
    _approve(s, 1)
    assert _digest(s, 1) != _digest(s, 2)
    # a re-insert of fact 1 with other dims is a conflict, not a replacement
    _insert(
        s, "curated_fact_events", _fact(1, dims={"input_len": "512", "output_len": "9"})
    )
    assert [r["value"] for r in _rows(s, "SELECT value FROM v_curated_facts")] == [
        100.0
    ]
    assert len(_rows(s, "SELECT * FROM v_curated_fact_conflicts")) == 1


@pytest.mark.parametrize(
    "dims",
    [
        {"input_len": "512\x1foutput_len=1"},
        {"a=b": "c"},
        {"a": "b|c"},
        {"a": "b\tc"},
        {"a\x1fb": "c"},
    ],
)
def test_dims_that_could_alias_another_dims_map_are_refused(chdb_session, dims):
    with pytest.raises(Exception, match="VIOLATED_CONSTRAINT|violated"):
        _insert(chdb_session, "curated_fact_events", _fact(1, dims=dims))


def test_the_digest_covers_dims_actor_round_and_lineage(chdb_session):
    s = chdb_session
    variants = [
        {},
        {"dims": {"tp": "8"}},
        {"actor": "bob@example.com"},
        {"actor_kind": "agent"},
        {"round_id": "r2"},
        {"supersedes": "018f0000-0000-7000-8000-000000000009"},
        {"source_kind": "meeting"},
    ]
    seen = set()
    for n, over in enumerate(variants, 1):
        _insert(
            s, "curated_fact_events", _fact(n, as_of="2026-12-01", value=1.0, **over)
        )
        seen.add(_digest(s, n))
    assert len(seen) == len(variants)


@pytest.mark.parametrize("field", ["subject", "series", "metric"])
def test_a_decomposed_unicode_name_is_refused_so_nfc_and_nfd_cannot_both_exist(
    chdb_session, field
):
    _insert(chdb_session, "curated_fact_events", _fact(1, **{field: "caf\u00e9"}))
    with pytest.raises(Exception, match="VIOLATED_CONSTRAINT|violated"):
        _insert(chdb_session, "curated_fact_events", _fact(2, **{field: "cafe\u0301"}))


def test_the_digest_is_computed_by_the_server_over_the_content(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1, value=1.0))
    _insert(s, "curated_fact_events", _fact(2, value=1.0, as_of="2026-12-01"))
    a = _rows(s, "SELECT content_digest AS d FROM curated_fact_events ORDER BY fact_id")
    assert len(a[0]["d"]) == 64
    _insert(
        s,
        "curated_fact_events",
        _fact(3, value=1.0, as_of="2026-12-01", attrs={"b": "2", "a": "1"}),
    )
    _insert(
        s,
        "curated_fact_events",
        _fact(4, value=1.0, as_of="2026-12-01", attrs={"a": "1", "b": "2"}),
    )
    d = _rows(
        s,
        "SELECT content_digest AS d FROM curated_fact_events WHERE fact_id IN ('018f0000-0000-7000-8000-000000000003','018f0000-0000-7000-8000-000000000004')",
    )
    assert d[0] == d[1]


def test_approved_versions_count_versions_in_force_not_superseded_ones(chdb_session):
    s = chdb_session
    for n in (1, 2):
        _insert(s, "curated_fact_events", _fact(n))
    _approve(s, 1, 2)
    kinds = _rows(
        s,
        "SELECT approved_versions AS a FROM v_curated_fact_kinds WHERE kind = 'projection'",
    )
    assert kinds == [{"a": 1}]


def test_deactivating_a_kind_is_visible_as_orphans_not_silent(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    _insert(s, "curated_fact_events", _fact(2, kind="widget"))
    _approve(s, 1, 2)
    _insert(s, "curated_fact_kinds", {"kind": "projection", "active": 0, "actor": "a"})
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


def test_an_import_or_service_round_needs_a_trusted_human_approval(chdb_session):
    s = chdb_session
    _insert(
        s, "curated_fact_events", _fact(1, source_kind="import", actor_kind="service")
    )
    _decision(
        s, 1, 1, actor_kind="service"
    )  # a service decision, even from the trusted writer
    assert _rows(s, "SELECT * FROM v_curated_facts") == []
    assert _rows(s, "SELECT ignored_because AS i FROM v_curated_fact_pending") == [
        {"i": "needs_trusted_approval"}
    ]
    _trust(s, "cli")  # a human decision from an untrusted writer is not enough either
    _decision(s, 2, 1)
    assert _rows(s, "SELECT * FROM v_curated_facts") == []
    _trust(s, "dashboard")
    assert len(_rows(s, "SELECT * FROM v_curated_facts")) == 1


def test_verified_means_a_trusted_dashboard_writer_and_follows_the_trust_table(
    chdb_session,
):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    _approve(s, 1)
    q = "SELECT verified AS p, approved_by_verified AS a FROM v_curated_fact_state_all"
    assert _rows(s, q) == [{"p": True, "a": True}]
    _trust(s, "service")
    assert _rows(s, q) == [{"p": False, "a": False}]
    _trust(s, "dashboard", active=False)
    assert _rows(s, q) == [{"p": False, "a": False}]


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
@pytest.mark.parametrize(
    "col, cls", [("value", "reported"), ("margin_pct", "estimate")]
)
def test_non_finite_numbers_are_rejected(chdb_session, bad, col, cls):
    row = _fact(1)
    with pytest.raises(Exception, match="VIOLATED_CONSTRAINT|violated"):
        chdb_session.query(
            f"INSERT INTO curated_fact_events (fact_id, kind, subject, series, metric, slot, dims_key, {col}, evidence_class, "
            "as_of, source_kind, owner, actor"
            + (", margin_pct" if col == "value" else ", value")
            + ") SELECT toUUID('018f0000-0000-7000-8000-0000000000aa'), 'projection', 'model-a', 'platform-a', 'tput', "
            f"'{row['slot']}', '', {bad}, '{cls}', toDate('2026-12-01'), 'document', 'o', 'amy', 1"
        )


def test_every_view_gives_the_same_rows_under_join_use_nulls_0_and_1(chdb_session):
    s = chdb_session
    _insert(s, "curated_fact_events", _fact(1))
    _insert(s, "curated_fact_events", _fact(2, subject="m2"))
    _insert(s, "curated_fact_events", _fact(3, subject="m3"))
    _approve(s, 1, 3)
    _decision(s, 3, 3, "retract", reason="typo")
    views = [
        r["name"]
        for r in _rows(
            s,
            "SELECT name FROM system.tables WHERE database = currentDatabase() AND name LIKE 'v_curated%' ORDER BY name",
        )
    ]
    assert len(views) >= 18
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

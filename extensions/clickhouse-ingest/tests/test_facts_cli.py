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

"""The `facts` CLI: file validation, then propose / approve / retract against a real engine."""

import datetime as dt
import json

import pytest
from spyre_clickhouse_ingest import facts
from spyre_clickhouse_ingest.apply_schema import SCHEMA_DIR, SchemaApplier

KINDS = {
    "projection": {"value_required": True, "required_attrs": [], "required_dims": []},
    "model": {
        "value_required": False,
        "required_attrs": ["category"],
        "required_dims": ["tp"],
    },
}


def _fact(**over):
    base = {
        "kind": "projection",
        "subject": "model-a",
        "series": "platform-a",
        "metric": "tput",
        "value": 10,
        "unit": "tok/s",
        "evidence_class": "reported",
        "as_of": "2026-12-01",
        "source_kind": "document",
        "owner": "owner-a",
    }
    return {**base, **over}


def _errors(**over):
    return facts.validate(facts.normalize(_fact(**over)), KINDS)


def test_a_complete_fact_has_no_errors():
    assert _errors() == []


@pytest.mark.parametrize(
    "over, needle",
    [
        ({"evidence_class": "measured"}, "measured"),
        ({"evidence_class": "guess"}, "evidence_class must be"),
        ({"evidence_class": "estimate"}, "margin_pct"),
        (
            {"evidence_class": "published", "retrieved_at": "2026-12-01T00:00:00Z"},
            "source_url",
        ),
        (
            {"evidence_class": "published", "source_url": "https://example.com/a"},
            "retrieved_at",
        ),
        ({"owner": ""}, "owner is required"),
        ({"as_of": None}, "as_of is required"),
        ({"source_kind": "hearsay"}, "source_kind"),
        ({"kind": "widget"}, "not registered"),
        ({"value": None}, "needs a value"),
        ({"kind": "model", "value": None}, "attrs.category"),
        ({"kind": "model", "value": None, "attrs": {"category": "dense"}}, "dims.tp"),
    ],
)
def test_each_rule_violation_is_reported(over, needle):
    assert any(needle in e for e in _errors(**over))


@pytest.mark.parametrize(
    "over",
    [
        {"value": "fast"},
        {"value": True},
        {"as_of": "12/01/2026"},
        {"dims": ["a"]},
        {"attrs": {"a": {"b": 1}}},
        {"items": "a"},
        {"typo_field": 1},
    ],
)
def test_malformed_input_raises(over):
    with pytest.raises(facts.FactError):
        facts.normalize(_fact(**over))


def test_slot_ignores_dim_order_and_separates_dims():
    a = facts.compute_slot("projection", "m", "p", "t", {"x": "1", "y": "2"})
    assert a == facts.compute_slot("projection", "m", "p", "t", {"y": "2", "x": "1"})
    assert a != facts.compute_slot("projection", "m", "p", "t", {"x": "1", "y": "3"})


def test_same_content_ignores_round_and_reason_but_not_value():
    a = facts.normalize(_fact(round_id="r1", reason="a"))
    a["slot"] = facts.compute_slot(
        "projection", a["subject"], a["series"], a["metric"], a["dims"]
    )
    row = dict(a, round_id="r2", reason="b", margin_pct=None)
    assert facts.same_content(a, row)
    assert not facts.same_content(a, dict(row, value=11.0))
    est = dict(a, margin_pct=12.3)
    assert facts.same_content(
        est, dict(est, margin_pct=12.300000190734863)
    )  # Float32 round trip


def test_load_file_reads_a_list_or_a_mapping_with_defaults(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps([_fact()]))
    assert facts.load_file(str(tmp_path / "a.json"))[0] == {}
    (tmp_path / "b.yaml").write_text(
        "round_id: r1\nowner: owner-a\nfacts:\n  - {kind: note, subject: s}\n"
    )
    defaults, items = facts.load_file(str(tmp_path / "b.yaml"))
    assert defaults == {"round_id": "r1", "owner": "owner-a"} and len(items) == 1
    (tmp_path / "c.json").write_text('{"nope": 1}')
    with pytest.raises(facts.FactError):
        facts.load_file(str(tmp_path / "c.json"))


def test_the_caller_must_be_named(tmp_path, monkeypatch):
    monkeypatch.delenv("FACTS_ACTOR", raising=False)
    args = facts.build_parser().parse_args(["approve", "x", "--unverified-ok"])
    with pytest.raises(facts.FactError, match="FACTS_ACTOR"):
        facts.run(args, store=None)


class ChdbClient:
    """The slice of clickhouse-connect the store uses, over an in-process engine."""

    def __init__(self, session):
        self.s = session

    @staticmethod
    def _lit(v):
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(ChdbClient._lit(x) for x in v) + "]"
        return "'" + str(v).replace("\\", "\\\\").replace("'", "\\'") + "'"

    def query(self, sql, parameters=None):
        for k, v in (parameters or {}).items():
            sql = sql.replace(f"%({k})s", self._lit(v))
        doc = json.loads(self.s.query(sql, "JSONCompact").data())
        names = [m["name"] for m in doc["meta"]]
        types = [m["type"] for m in doc["meta"]]

        class Result:
            column_names = names
            result_rows = [
                tuple(
                    dt.date.fromisoformat(v)
                    if v and t.endswith("Date)") or t == "Date"
                    else v
                    for v, t in zip(r, types)
                )
                for r in doc["data"]
            ]

        return Result()

    def insert(self, table, rows, column_names, database=None):
        def enc(v):
            if isinstance(v, dt.datetime):
                return v.strftime("%Y-%m-%d %H:%M:%S")
            if isinstance(v, dt.date):
                return v.isoformat()
            return v

        body = "\n".join(
            json.dumps({c: enc(v) for c, v in zip(column_names, r)}) for r in rows
        )
        self.s.query(f"INSERT INTO {table} FORMAT JSONEachRow\n{body}")


@pytest.fixture
def store():
    session = pytest.importorskip("chdb.session")
    s = session.Session()
    for stmt in SchemaApplier.statements(
        (SCHEMA_DIR / "91-curated-facts.sql").read_text()
    ):
        s.query(stmt)
    s.query(
        "INSERT INTO curated_fact_trusted_writers (login, role, added_by) VALUES ('default', 'dashboard', 'admin@example.com')"
    )
    st = facts.FactStore(ChdbClient(s))
    st.seed_kinds("admin@example.com")
    yield st
    s.close()


GATED = {"approve", "reject", "retract", "kinds"}


def _run(store, *argv, actor="amy@example.com", gate=True):
    extra = (
        ["--unverified-ok"]
        if gate and argv[0] in GATED and argv[:2] != ("kinds", "list")
        else []
    )
    args = facts.build_parser().parse_args(["--actor", actor, *argv, *extra])
    return facts.run(args, store)


def _file(tmp_path, items, name="f.json", **defaults):
    path = tmp_path / name
    path.write_text(json.dumps({**defaults, "facts": items}))
    return str(path)


def _one(store, sql):
    return store.rows(sql)


def test_seeding_the_kinds_is_idempotent(store):
    assert store.seed_kinds("admin@example.com") == [
        "all default kinds already registered"
    ]
    assert {"model", "projection", "published_figure", "note"} <= set(store.kinds())


def test_a_new_kind_is_a_row_not_a_migration(store, tmp_path):
    assert _run(store, "kinds", "register", "widget", "--require-attr", "colour") == 0
    bad = _file(tmp_path, [_fact(kind="widget", value=None)])
    with pytest.raises(facts.FactError, match="attrs.colour"):
        _run(store, "propose", bad)
    assert (
        _run(
            store,
            "propose",
            _file(
                tmp_path,
                [_fact(kind="widget", value=None, attrs={"colour": "red"})],
                "g.json",
            ),
        )
        == 0
    )


def test_propose_writes_pending_rows_that_do_not_show(store, tmp_path, capsys):
    _run(store, "propose", _file(tmp_path, [_fact()], round_id="r1"))
    assert "+ projection|model-a" in capsys.readouterr().out
    assert _one(store, "SELECT * FROM v_curated_facts") == []
    pending = _one(store, "SELECT round_id, actor FROM v_curated_fact_pending")
    assert pending == [{"round_id": "r1", "actor": "amy@example.com"}]


def test_a_file_with_one_bad_fact_writes_nothing(store, tmp_path):
    items = [_fact(), _fact(subject="model-b", evidence_class="measured")]
    with pytest.raises(facts.FactError, match="fact 2"):
        _run(store, "propose", _file(tmp_path, items))
    assert _one(store, "SELECT * FROM curated_fact_events") == []


def test_dry_run_writes_nothing(store, tmp_path, capsys):
    _run(store, "propose", _file(tmp_path, [_fact()]), "--dry-run")
    assert "dry run" in capsys.readouterr().out
    assert _one(store, "SELECT * FROM curated_fact_events") == []


def test_re_proposing_an_identical_pending_fact_is_a_no_op(store, tmp_path):
    path = _file(tmp_path, [_fact()])
    _run(store, "propose", path)
    _run(store, "propose", path)
    assert len(_one(store, "SELECT * FROM curated_fact_events")) == 1


def test_the_proposer_cannot_approve_without_an_override(store, tmp_path):
    _run(store, "propose", _file(tmp_path, [_fact()], round_id="r1"))
    with pytest.raises(facts.FactError, match="another approver"):
        _run(store, "approve", "--round", "r1")
    with pytest.raises(facts.FactError, match="--reason"):
        _run(store, "approve", "--round", "r1", "--self-approve")
    assert _one(store, "SELECT * FROM v_curated_facts") == []
    _run(store, "approve", "--round", "r1", "--self-approve", "--reason", "owner away")
    got = _one(store, "SELECT self_approved, decision_reason FROM v_curated_facts")
    assert got == [{"self_approved": True, "decision_reason": "owner away"}]


def got_id(store):
    return str(store.rows("SELECT fact_id FROM v_curated_facts LIMIT 1")[0]["fact_id"])


def test_a_second_person_approves_a_round(store, tmp_path):
    _run(
        store,
        "propose",
        _file(tmp_path, [_fact(), _fact(subject="model-b")], round_id="r1"),
    )
    _run(store, "approve", "--round", "r1", actor="bob@example.com")
    got = _one(
        store,
        "SELECT subject, self_approved, decided_by FROM v_curated_facts ORDER BY subject",
    )
    assert [(g["subject"], g["self_approved"], g["decided_by"]) for g in got] == [
        ("model-a", False, "bob@example.com"),
        ("model-b", False, "bob@example.com"),
    ]
    with pytest.raises(facts.FactError, match="already decided"):
        _run(store, "approve", got_id(store), actor="bob@example.com")


def test_a_new_round_shows_a_diff_supersedes_and_replaces_after_approval(
    store, tmp_path, capsys
):
    _run(store, "propose", _file(tmp_path, [_fact()], round_id="r1"))
    _run(store, "approve", "--round", "r1", actor="bob@example.com")
    first = got_id(store)
    capsys.readouterr()
    _run(
        store,
        "propose",
        _file(tmp_path, [_fact(value=12, as_of="2026-12-10")], "g.json", round_id="r2"),
    )
    out = capsys.readouterr().out
    assert "supersedes" in out and "-> 12.0" in out and "as_of" in out
    assert _one(store, "SELECT value FROM v_curated_facts") == [{"value": 10.0}]
    _run(store, "approve", "--round", "r2", actor="bob@example.com")
    assert _one(store, "SELECT value, supersedes FROM v_curated_facts") == [
        {"value": 12.0, "supersedes": first}
    ]
    assert len(_one(store, "SELECT * FROM v_curated_fact_history")) == 2


def test_an_identical_re_proposal_of_the_approved_version_is_skipped(
    store, tmp_path, capsys
):
    path = _file(tmp_path, [_fact()], round_id="r1")
    _run(store, "propose", path)
    _run(store, "approve", "--round", "r1", actor="bob@example.com")
    capsys.readouterr()
    _run(store, "propose", path)
    assert "identical to the approved version" in capsys.readouterr().out
    assert len(_one(store, "SELECT * FROM curated_fact_events")) == 1


def test_retract_needs_a_reason_and_an_approved_version(store, tmp_path):
    _run(store, "propose", _file(tmp_path, [_fact()], round_id="r1"))
    pending_id = str(
        store.rows("SELECT fact_id FROM v_curated_fact_pending")[0]["fact_id"]
    )
    with pytest.raises(facts.FactError, match="needs --reason"):
        _run(store, "retract", pending_id, actor="bob@example.com")
    with pytest.raises(facts.FactError, match="only an approved"):
        _run(store, "retract", pending_id, "--reason", "oops", actor="bob@example.com")
    _run(store, "approve", pending_id, actor="bob@example.com")
    _run(
        store, "retract", pending_id, "--reason", "wrong page", actor="bob@example.com"
    )
    assert _one(store, "SELECT * FROM v_curated_facts") == []


def test_import_is_a_pending_service_round_with_source_kind_import(store, tmp_path):
    _run(
        store,
        "import",
        _file(tmp_path, [_fact(source_kind="document")]),
        actor="importer",
    )
    row = _one(
        store, "SELECT source_kind, actor_kind, round_id FROM v_curated_fact_pending"
    )[0]
    assert row["source_kind"] == "import" and row["actor_kind"] == "service"
    assert row["round_id"].startswith("import-")
    assert _one(store, "SELECT * FROM v_curated_facts") == []


def test_list_and_history_print_rows(store, tmp_path, capsys):
    _run(store, "propose", _file(tmp_path, [_fact()], round_id="r1"))
    _run(store, "approve", "--round", "r1", actor="bob@example.com")
    capsys.readouterr()
    _run(store, "list", "--format", "json")
    assert json.loads(capsys.readouterr().out)[0]["subject"] == "model-a"
    _run(store, "history", "--kind", "projection", "--subject", "model-a")
    assert "model-a" in capsys.readouterr().out
    with pytest.raises(facts.FactError):
        _run(store, "history")


def test_actor_flags_are_accepted_before_and_after_the_subcommand():
    ap = facts.build_parser()
    a = ap.parse_args(["--actor", "Amy", "list"])
    b = ap.parse_args(["list", "--actor", "Amy", "--actor-kind", "agent"])
    assert (a.actor, getattr(a, "actor_kind", None)) == ("Amy", None)
    assert (b.actor, b.actor_kind) == ("Amy", "agent")
    assert not hasattr(ap.parse_args(["list"]), "actor")


@pytest.mark.parametrize(
    "argv",
    [
        ["approve", "x"],
        ["reject", "x", "--reason", "r"],
        ["retract", "x", "--reason", "r"],
        ["kinds", "register", "widget"],
        ["kinds", "deactivate", "widget", "--yes"],
        ["kinds", "seed"],
    ],
)
def test_decisions_and_kind_changes_need_the_unverified_flag(store, argv):
    with pytest.raises(facts.FactError, match="unverified"):
        _run(store, *argv, gate=False)


def test_values_must_be_finite_and_not_negative():
    for bad in (float("nan"), float("inf"), "-inf", -1, "NaN"):
        for field in ("value", "margin_pct"):
            with pytest.raises(facts.FactError, match="finite"):
                facts.normalize(_fact(**{field: bad}))


def test_slots_with_the_separator_in_a_part_do_not_collide():
    a = facts.compute_slot("projection", "a|b", "c")
    b = facts.compute_slot("projection", "a", "b|c")
    c = facts.compute_slot("projection", "a%7Cb", "c")
    assert len({a, b, c}) == 3
    assert a.startswith("projection|")


def test_subject_case_and_spacing_are_folded_before_the_slot():
    one = facts.normalize(_fact(subject="  Model   A "))
    two = facts.normalize(_fact(subject="model a"))
    assert one["subject"] == "model a"
    assert facts.compute_slot("projection", one["subject"]) == facts.compute_slot(
        "projection", two["subject"]
    )


def test_as_of_and_validity_ranges_are_checked_client_side():
    assert any("as_of must be" in e for e in _errors(as_of="1999-01-01"))
    assert any("as_of must be" in e for e in _errors(as_of="2999-01-01"))
    assert any(
        "valid_to is before" in e
        for e in _errors(valid_from="2026-12-05", valid_to="2026-12-01")
    )


def test_a_whitespace_only_owner_is_missing():
    assert any("owner is required" in e for e in _errors(owner="   "))


def test_an_uppercase_actor_cannot_approve_its_own_proposal(store, tmp_path):
    _run(
        store,
        "propose",
        _file(tmp_path, [_fact()], round_id="r1"),
        actor="Amy@Example.com",
    )
    with pytest.raises(facts.FactError, match="another approver"):
        _run(store, "approve", "--round", "r1", actor=" AMY@example.com ")


def test_ids_are_deduplicated_lowercased_and_checked(store, tmp_path):
    _run(store, "propose", _file(tmp_path, [_fact()], round_id="r1"))
    fid = str(store.rows("SELECT fact_id FROM v_curated_fact_pending")[0]["fact_id"])
    out = store.decide([fid.upper(), fid], "approve", "bob@example.com")
    assert len(out) == 1
    assert len(_one(store, "SELECT * FROM curated_fact_decisions")) == 1
    with pytest.raises(facts.FactError, match="not a fact id"):
        store.decide(["nope"], "approve", "bob@example.com")


def test_an_import_round_is_not_approved_by_a_service_actor(store, tmp_path):
    _run(store, "import", _file(tmp_path, [_fact()], round_id="i1"), actor="importer")
    _run(store, "approve", "--round", "i1", "--actor-kind", "service", actor="bot")
    assert _one(store, "SELECT * FROM v_curated_facts") == []
    _run(store, "approve", "--round", "i1", actor="bob@example.com")
    assert len(_one(store, "SELECT * FROM v_curated_facts")) == 1


def test_deactivating_a_kind_needs_yes_and_says_what_it_hides(store, tmp_path, capsys):
    _run(store, "propose", _file(tmp_path, [_fact()], round_id="r1"))
    _run(store, "approve", "--round", "r1", actor="bob@example.com")
    with pytest.raises(facts.FactError, match="hides 1 approved"):
        _run(store, "kinds", "deactivate", "projection")
    _run(store, "kinds", "deactivate", "projection", "--yes")
    assert (
        "deactivating projection hides 1 approved version(s)" in capsys.readouterr().out
    )
    assert _one(store, "SELECT * FROM v_curated_facts") == []
    assert [
        o["reason"] for o in _one(store, "SELECT reason FROM v_curated_fact_orphans")
    ] == ["inactive"]
    with pytest.raises(facts.FactError, match="not registered"):
        _run(store, "kinds", "deactivate", "nosuch", "--yes")
    with pytest.raises(facts.FactError, match="must match"):
        _run(store, "kinds", "register", "Bad Name")


def test_a_server_rejection_is_a_message_and_exit_code_1(store, monkeypatch, capsys):
    def reject(*a, **k):
        raise RuntimeError(
            "Code: 469. Constraint `chk_kind` is violated at row 1\nstack trace..."
        )

    monkeypatch.setattr(store, "insert", reject)
    rc = facts.main(
        ["kinds", "register", "widget", "--actor", "amy", "--unverified-ok"],
        store=store,
    )
    err = capsys.readouterr().err
    assert (
        rc == 1
        and err.startswith("facts: RuntimeError: Code: 469")
        and "stack trace" not in err
    )
    assert facts.main(["approve", "x", "--actor", "amy"], store=store) == 1


@pytest.mark.parametrize(
    "actor",
    [
        "amy\u00a0@example.com",
        "amy\u200b@example.com",
        "\u0430my@example.com",
        "amy smith",
        "",
        "a" * 129,
    ],
)
def test_lookalike_and_malformed_actors_are_refused(actor):
    with pytest.raises(facts.FactError, match="actor"):
        facts.norm_actor(actor)


def test_actors_are_normalised_to_ascii_lower_case():
    assert facts.norm_actor("  Amy@Example.COM ") == "amy@example.com"
    assert (
        facts.norm_actor("\uff41my@example.com") == "amy@example.com"
    )  # fullwidth a folds under NFKC


def test_dims_are_folded_so_fp16_and_fp16_variants_share_a_slot():
    a = facts.normalize(_fact(dims={"Precision": "FP16"}))
    b = facts.normalize(_fact(dims={"precision": " fp16 "}))
    assert a["dims"] == b["dims"] == {"precision": "fp16"}
    assert facts.dims_key(a["dims"]) == "precision=fp16"


def test_the_proposer_is_warned_when_as_of_is_older_than_the_approved_version(
    store, tmp_path, capsys
):
    _run(store, "propose", _file(tmp_path, [_fact(as_of="2026-12-10")], round_id="r1"))
    _run(store, "approve", "--round", "r1", actor="bob@example.com")
    capsys.readouterr()
    _run(
        store,
        "propose",
        _file(tmp_path, [_fact(as_of="2026-12-01", value=11)], "g.json", round_id="r2"),
    )
    assert "will never show" in capsys.readouterr().out


def test_re_registering_a_kind_keeps_the_settings_you_did_not_name(store):
    assert store.all_kinds()["note"]["ignores_validity"] is True
    _run(store, "kinds", "register", "note", "--description", "dated notes")
    kind = store.all_kinds()["note"]
    assert kind["ignores_validity"] is True and kind["description"] == "dated notes"


def test_changing_ignores_validity_needs_yes_and_reports_the_count(store, tmp_path):
    _run(
        store,
        "propose",
        _file(tmp_path, [_fact(kind="note", valid_to="2026-12-02")], round_id="r1"),
    )
    _run(store, "approve", "--round", "r1", actor="bob@example.com")
    with pytest.raises(facts.FactError, match="up to 1 approved"):
        _run(store, "kinds", "register", "note", "--no-ignores-validity")
    assert store.all_kinds()["note"]["ignores_validity"] is True
    _run(store, "kinds", "register", "note", "--no-ignores-validity", "--yes")
    assert store.all_kinds()["note"]["ignores_validity"] is False
    assert _one(store, "SELECT * FROM v_curated_facts") == []


def test_seed_and_register_do_not_reactivate_a_deactivated_kind_without_yes(store):
    _run(store, "kinds", "deactivate", "gap", "--yes")
    assert any("skipped gap" in line for line in store.seed_kinds("admin@example.com"))
    assert store.all_kinds()["gap"]["active"] is False
    with pytest.raises(facts.FactError, match="reactivating gap"):
        _run(store, "kinds", "register", "gap")
    _run(store, "kinds", "seed", "--yes")
    assert store.all_kinds()["gap"]["active"] is True


def test_a_forged_props_digest_cannot_make_a_real_proposal_be_skipped(store, tmp_path):
    _run(
        store,
        "propose",
        _file(tmp_path, [_fact(props={"digest": "forged"})], round_id="r1"),
    )
    _run(
        store,
        "propose",
        _file(
            tmp_path,
            [_fact(value=11, props={"digest": "forged"})],
            "g.json",
            round_id="r2",
        ),
    )
    assert len(_one(store, "SELECT * FROM v_curated_fact_pending")) == 2


def test_a_proposal_is_skipped_by_comparing_with_the_server_rows(
    store, tmp_path, capsys
):
    path = _file(tmp_path, [_fact()], round_id="r1")
    _run(store, "propose", path)
    capsys.readouterr()
    _run(store, "propose", path)
    assert "identical proposal already pending" in capsys.readouterr().out


@pytest.mark.parametrize(
    "dims",
    [
        {"a": "b=c"},
        {"a=b": "c"},
        {"a": "b|c"},
        {"a": "b\x1fc"},
        {"a": "b\tc"},
        {"a": "\uff1d"},
    ],
)
def test_dims_with_separators_or_control_characters_are_refused(dims):
    with pytest.raises(facts.FactError, match="dims"):
        facts.normalize(_fact(dims=dims))


def test_names_are_nfkc_normalised_so_composed_and_decomposed_agree():
    assert facts.normalize(_fact(subject="Cafe\u0301"))["subject"] == "caf\u00e9"


def test_a_proposal_for_an_existing_fact_id_cannot_overwrite_it(store, tmp_path):
    _run(store, "propose", _file(tmp_path, [_fact()], round_id="r1"))
    _run(store, "approve", "--round", "r1", actor="bob@example.com")
    first = got_id(store)
    assert (
        _one(store, "SELECT fact_id FROM v_curated_fact_versions")[0]["fact_id"]
        == first
    )
    # a second proposal always gets its own fact_id
    _run(store, "propose", _file(tmp_path, [_fact(value=11)], "g.json", round_id="r2"))
    assert len(_one(store, "SELECT * FROM v_curated_fact_versions")) == 2

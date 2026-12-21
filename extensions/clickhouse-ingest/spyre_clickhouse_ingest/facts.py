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

"""Curated facts: propose, approve, retract and read the facts no CI run can measure.

`python -m spyre_clickhouse_ingest facts {propose|import|approve|reject|retract|list|history|kinds} ...`.
Rows are append-only (schema/91-curated-facts.sql); only an approved version reaches `v_curated_facts`.
The caller is named by --actor or FACTS_ACTOR; the ClickHouse login comes from the usual
CLICKHOUSE_* variables and needs INSERT on the three curated_fact tables plus SELECT.
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import uuid

EVENT_COLUMNS = (
    "fact_id kind subject series metric slot round_id dims attrs items value unit text status "
    "evidence_class margin_pct as_of valid_from valid_to review_by source_kind source_title "
    "source_url source_doc source_page source_locator source_digest retrieved_at owner supersedes "
    "actor actor_kind reason props"
).split()
DECISION_COLUMNS = "decision_id fact_id decision decided_by actor_kind self_approved reason props".split()
KIND_COLUMNS = (
    "kind description value_required required_attrs required_dims active actor".split()
)

EVIDENCE_CLASSES = ("derived", "reported", "published", "estimate", "gap")
SOURCE_KINDS = (
    "document",
    "announcement",
    "public_page",
    "meeting",
    "derived",
    "import",
)
ACTOR_KINDS = ("human", "anonymous", "agent", "service")
MAP_FIELDS = ("dims", "attrs", "props")
DATE_FIELDS = ("as_of", "valid_from", "valid_to", "review_by")
# Fields that may appear in a fact file; anything else is a typo and rejected.
FILE_FIELDS = (
    set(EVENT_COLUMNS)
    - {"fact_id", "slot", "supersedes", "actor", "actor_kind", "reason"}
) | {"reason"}
# What `kinds seed` registers; the registry in ClickHouse is the source of truth afterwards.
DEFAULT_KINDS = (
    ("model", "Model catalogue entry", False, ["category", "model_type"], []),
    ("focus", "Focus benchmark selection", False, [], []),
    ("projection", "A projected number from a source document", True, [], []),
    ("published_figure", "A figure another party published", True, [], []),
    ("comparison", "A reported comparison", False, [], []),
    ("kpi", "A reported KPI", False, [], []),
    ("chip_input", "A hardware input or spec", False, [], []),
    ("target", "A target", False, [], []),
    ("ceiling", "An agreed ceiling", True, [], []),
    ("gap", "A known gap and its owner", False, [], []),
    ("note", "A dated note or incident", False, [], []),
    ("policy", "A threshold or rule with an owner", False, [], []),
)


class FactError(Exception):
    """A rule violation the caller can fix; the CLI prints it and exits 1."""


def compute_slot(kind, subject, series="", metric="", dims=None):
    """The identity shared by every version of one fact."""
    dims_part = json.dumps(sorted((dims or {}).items()), separators=(",", ":"))
    digest = hashlib.sha256(dims_part.encode()).hexdigest()[:12]
    return "|".join((kind, subject, series, metric, digest))


def content_digest(fact):
    """Hash of the fields a reviewer reads, so an identical re-proposal is a no-op."""
    keys = sorted(set(fact) - {"round_id", "reason", "retrieved_at"})
    blob = json.dumps({k: fact[k] for k in keys}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def load_file(path):
    """(defaults, facts) from a YAML or JSON file: a list, or {defaults..., facts: [...]}."""
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    if path.endswith(".json"):
        doc = json.loads(text)
    else:
        import yaml

        doc = yaml.safe_load(text)
    if isinstance(doc, list):
        return {}, doc
    if not isinstance(doc, dict) or not isinstance(doc.get("facts"), list):
        raise FactError(
            f"{path}: expected a list of facts or a mapping with a 'facts' list"
        )
    return {k: v for k, v in doc.items() if k != "facts"}, doc["facts"]


def _date(value, field):
    if value in (None, ""):
        return None
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    try:
        return dt.date.fromisoformat(str(value))
    except ValueError:
        raise FactError(f"{field}: {value!r} is not a YYYY-MM-DD date") from None


def _datetime(value, field):
    if value in (None, ""):
        return None
    if isinstance(value, dt.date) and not isinstance(value, dt.datetime):
        value = dt.datetime(value.year, value.month, value.day)
    if not isinstance(value, dt.datetime):
        try:
            value = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            raise FactError(f"{field}: {value!r} is not an ISO timestamp") from None
    return value.replace(tzinfo=dt.timezone.utc) if value.tzinfo is None else value


def _text_map(value, field):
    if value in (None, ""):
        return {}
    if not isinstance(value, dict):
        raise FactError(f"{field}: expected a mapping")
    for k, v in value.items():
        if isinstance(v, (dict, list)):
            raise FactError(f"{field}.{k}: values must be scalars")
    return {str(k): str(v) for k, v in value.items()}


def normalize(raw, defaults=None):
    """One fact dict with typed fields; FactError lists every problem in the file entry."""
    merged = {**(defaults or {}), **raw}
    unknown = sorted(set(merged) - FILE_FIELDS)
    if unknown:
        raise FactError(f"unknown field(s): {', '.join(unknown)}")
    out = {}
    for name in (
        "kind",
        "subject",
        "series",
        "metric",
        "round_id",
        "unit",
        "text",
        "status",
    ):
        out[name] = str(merged.get(name) or "").strip()
    for name in (
        "evidence_class",
        "source_kind",
        "source_title",
        "source_url",
        "source_doc",
        "source_locator",
        "source_digest",
        "owner",
        "reason",
    ):
        out[name] = str(merged.get(name) or "").strip()
    out["source_page"] = str(merged.get("source_page") or "").strip()
    for name in MAP_FIELDS:
        out[name] = _text_map(merged.get(name), name)
    items = merged.get("items") or []
    if not isinstance(items, list) or any(isinstance(i, (dict, list)) for i in items):
        raise FactError("items: expected a list of strings")
    out["items"] = [str(i) for i in items]
    for name in DATE_FIELDS:
        out[name] = _date(merged.get(name), name)
    out["retrieved_at"] = _datetime(merged.get("retrieved_at"), "retrieved_at")
    for name in ("value", "margin_pct"):
        raw_num = merged.get(name)
        if raw_num is None or raw_num == "":
            out[name] = None
            continue
        if isinstance(raw_num, bool):
            raise FactError(f"{name}: {raw_num!r} is not a number")
        try:
            out[name] = float(raw_num)
        except (TypeError, ValueError):
            raise FactError(f"{name}: {raw_num!r} is not a number") from None
    return out


def validate(fact, kinds):
    """Every rule violation of a normalized fact, as messages; [] when it is writable.

    The first block repeats the table's CHECKs so a bad file fails before any write; the rest is
    the kind registry (`kinds`: kind -> row of v_curated_fact_kinds).
    """
    errors = []
    for name in ("kind", "subject", "owner"):
        if not fact[name]:
            errors.append(f"{name} is required")
    if not fact["as_of"]:
        errors.append("as_of is required")
    if fact["evidence_class"] == "measured":
        errors.append(
            "evidence_class 'measured' is not allowed: measured numbers come from CI runs"
        )
    elif fact["evidence_class"] not in EVIDENCE_CLASSES:
        errors.append(f"evidence_class must be one of {', '.join(EVIDENCE_CLASSES)}")
    if fact["source_kind"] not in SOURCE_KINDS:
        errors.append(f"source_kind must be one of {', '.join(SOURCE_KINDS)}")
    if fact["evidence_class"] == "estimate" and fact["margin_pct"] is None:
        errors.append("an estimate needs margin_pct")
    if fact["evidence_class"] == "published":
        if not fact["source_url"]:
            errors.append("a published fact needs source_url")
        if fact["retrieved_at"] is None:
            errors.append("a published fact needs retrieved_at")
    kind = kinds.get(fact["kind"])
    if fact["kind"] and kind is None:
        known = ", ".join(sorted(kinds)) or "none registered"
        errors.append(f"kind {fact['kind']!r} is not registered (registered: {known})")
    elif kind:
        if kind["value_required"] and fact["value"] is None:
            errors.append(f"kind {fact['kind']} needs a value")
        for attr in kind["required_attrs"]:
            if not fact["attrs"].get(attr):
                errors.append(f"kind {fact['kind']} needs attrs.{attr}")
        for dim in kind["required_dims"]:
            if not fact["dims"].get(dim):
                errors.append(f"kind {fact['kind']} needs dims.{dim}")
    return errors


def _uuid():
    return str(uuid.uuid4())


class FactStore:
    """Reads and writes the curated_fact tables through a clickhouse-connect style client."""

    def __init__(self, client, database=""):
        self.client = client
        self.db = database

    def _t(self, name):
        return f"{self.db}.{name}" if self.db else name

    def rows(self, sql, parameters=None):
        res = self.client.query(sql, parameters=parameters or {})
        return [dict(zip(res.column_names, r)) for r in res.result_rows]

    def insert(self, table, columns, rows):
        kw = {"database": self.db} if self.db else {}
        self.client.insert(table, rows, column_names=list(columns), **kw)

    def kinds(self):
        return {
            r["kind"]: r
            for r in self.rows(f"SELECT * FROM {self._t('v_curated_fact_kinds')}")
        }

    def current(self, slots):
        """slot -> the approved version in force."""
        if not slots:
            return {}
        sql = f"SELECT * FROM {self._t('v_curated_facts')} WHERE has(%(slots)s, slot)"
        return {r["slot"]: r for r in self.rows(sql, {"slots": list(slots)})}

    def pending(self, slots):
        if not slots:
            return []
        sql = f"SELECT * FROM {self._t('v_curated_fact_pending')} WHERE has(%(slots)s, slot)"
        return self.rows(sql, {"slots": list(slots)})

    def state(self, fact_ids):
        """fact_id -> its row in v_curated_fact_state (decision '' = pending)."""
        sql = f"SELECT * FROM {self._t('v_curated_fact_state')} WHERE has(%(ids)s, toString(fact_id))"
        return {str(r["fact_id"]): r for r in self.rows(sql, {"ids": list(fact_ids)})}

    def round_pending(self, round_id):
        sql = f"SELECT fact_id FROM {self._t('v_curated_fact_pending')} WHERE round_id = %(r)s"
        return [str(r["fact_id"]) for r in self.rows(sql, {"r": round_id})]

    def propose(
        self,
        defaults,
        raw_facts,
        actor,
        actor_kind,
        force_source_kind=None,
        dry_run=False,
    ):
        """Validate every fact, then write them as one pending round. Returns the report lines.

        Nothing is written when any fact fails, so a round is all-or-nothing.
        """
        if actor_kind not in ACTOR_KINDS:
            raise FactError(f"actor_kind must be one of {', '.join(ACTOR_KINDS)}")
        kinds = self.kinds()
        facts, errors = [], []
        for n, raw in enumerate(raw_facts, 1):
            try:
                fact = normalize(raw, defaults)
                if force_source_kind:
                    fact["source_kind"] = force_source_kind
                msgs = validate(fact, kinds)
            except FactError as err:
                msgs = [str(err)]
            if msgs:
                errors += [f"fact {n}: {m}" for m in msgs]
            else:
                fact["slot"] = compute_slot(
                    fact["kind"],
                    fact["subject"],
                    fact["series"],
                    fact["metric"],
                    fact["dims"],
                )
                fact["digest"] = content_digest(fact)
                facts.append(fact)
        if errors:
            raise FactError("\n".join(errors))
        slots = {f["slot"] for f in facts}
        if len(slots) != len(facts):
            raise FactError(
                "two facts in the file share a slot (kind, subject, series, metric, dims)"
            )
        current, pending = self.current(slots), self.pending(slots)
        pending_digests = {
            (p["slot"], (p["props"] or {}).get("digest")) for p in pending
        }
        lines, rows = [], []
        for fact in facts:
            cur = current.get(fact["slot"])
            if (fact["slot"], fact["digest"]) in pending_digests:
                lines.append(
                    f"= {fact['slot']}: identical proposal already pending, skipped"
                )
                continue
            if cur and (cur["props"] or {}).get("digest") == fact["digest"]:
                lines.append(
                    f"= {fact['slot']}: identical to the approved version, skipped"
                )
                continue
            lines += diff_lines(fact, cur)
            row = {
                **fact,
                "fact_id": _uuid(),
                "supersedes": str(cur["fact_id"]) if cur else None,
                "actor": actor,
                "actor_kind": actor_kind,
                "props": {**fact["props"], "digest": fact["digest"]},
            }
            rows.append(row)
        if rows and not dry_run:
            self.insert(
                "curated_fact_events",
                EVENT_COLUMNS,
                [[r[c] for c in EVENT_COLUMNS] for r in rows],
            )
            lines += [f"proposed {r['fact_id']}  {r['slot']}" for r in rows]
        elif rows:
            lines.append(f"dry run: {len(rows)} fact(s) would be proposed")
        return lines

    def decide(
        self,
        fact_ids,
        decision,
        actor,
        actor_kind="human",
        self_approve=False,
        reason="",
    ):
        """One decision row per fact, all or none. Approving needs someone other than the proposer."""
        if decision != "approve" and not reason:
            raise FactError(f"{decision} needs --reason")
        if self_approve and not reason:
            raise FactError("--self-approve needs --reason")
        states = self.state(fact_ids)
        rows, problems = [], []
        for fid in fact_ids:
            st = states.get(fid)
            if st is None:
                problems.append(f"{fid}: no such fact (or its kind is not registered)")
                continue
            now = st["decision"]
            own = st["actor"] == actor
            if decision == "retract" and now != "approve":
                problems.append(
                    f"{fid}: only an approved version can be retracted (state: {now or 'pending'})"
                )
            elif decision != "retract" and now != "":
                problems.append(
                    f"{fid}: already decided ({now}); propose a new version instead"
                )
            elif decision == "approve" and own and not self_approve:
                problems.append(
                    f"{fid}: proposed by {actor}; another approver is needed (or --self-approve --reason)"
                )
            else:
                rows.append(
                    {
                        "decision_id": _uuid(),
                        "fact_id": fid,
                        "decision": decision,
                        "decided_by": actor,
                        "actor_kind": actor_kind,
                        "self_approved": decision == "approve" and own,
                        "reason": reason,
                        "props": {},
                    }
                )
        if problems:
            raise FactError("\n".join(problems))
        self.insert(
            "curated_fact_decisions",
            DECISION_COLUMNS,
            [[r[c] for c in DECISION_COLUMNS] for r in rows],
        )
        return [f"{decision} {r['fact_id']}" for r in rows]

    def seed_kinds(self, actor):
        have = self.kinds()
        rows = [
            dict(
                kind=k,
                description=desc,
                value_required=req,
                required_attrs=attrs,
                required_dims=dims,
                active=True,
                actor=actor,
            )
            for k, desc, req, attrs, dims in DEFAULT_KINDS
            if k not in have
        ]
        if rows:
            self.insert(
                "curated_fact_kinds",
                KIND_COLUMNS,
                [[r[c] for c in KIND_COLUMNS] for r in rows],
            )
        return [f"registered {r['kind']}" for r in rows] or [
            "all default kinds already registered"
        ]

    def register_kind(
        self, kind, description, value_required, attrs, dims, actor, active=True
    ):
        row = dict(
            kind=kind,
            description=description,
            value_required=value_required,
            required_attrs=attrs,
            required_dims=dims,
            active=active,
            actor=actor,
        )
        self.insert(
            "curated_fact_kinds", KIND_COLUMNS, [[row[c] for c in KIND_COLUMNS]]
        )
        return [f"{'registered' if active else 'deactivated'} {kind}"]


SHOWN = (
    "value",
    "unit",
    "evidence_class",
    "margin_pct",
    "as_of",
    "status",
    "text",
    "dims",
    "attrs",
    "items",
    "source_url",
    "source_doc",
    "source_page",
    "owner",
)


def diff_lines(fact, current):
    """Lines describing a proposed fact against the approved version in force (none = new)."""
    if current is None:
        return [
            f"+ {fact['slot']}: new (value {fact['value']} {fact['unit']})".rstrip()
        ]
    changed = []
    for name in SHOWN:
        old, new = current.get(name), fact.get(name)
        if old in ("", None, {}, []) and new in ("", None, {}, []):
            continue
        if old != new:
            changed.append(f"    {name}: {old!r} -> {new!r}")
    head = f"~ {fact['slot']}: supersedes {current['fact_id']}"
    return [head] + (changed or ["    (only provenance or round changed)"])


def _print_rows(rows, columns, fmt):
    if fmt == "json":
        print(json.dumps(rows, default=str, indent=2))
        return
    for r in rows:
        print("  ".join(str(r.get(c, "")) for c in columns))


LIST_COLUMNS = (
    "fact_id",
    "kind",
    "subject",
    "series",
    "metric",
    "value",
    "unit",
    "evidence_class",
    "as_of",
    "decided_by",
)


def _actor(args):
    actor = (args.actor or os.environ.get("FACTS_ACTOR") or "").strip()
    if not actor:
        raise FactError("name the caller with --actor or the FACTS_ACTOR variable")
    return actor


def build_parser():
    ap = argparse.ArgumentParser(prog="facts", description=__doc__.splitlines()[0])
    ap.add_argument("--actor", help="who is acting; defaults to $FACTS_ACTOR")
    ap.add_argument("--actor-kind", choices=ACTOR_KINDS, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("propose", "import"):
        p = sub.add_parser(name)
        p.add_argument("file")
        p.add_argument(
            "--dry-run", action="store_true", help="validate and print the diff only"
        )
    for name in ("approve", "reject", "retract"):
        p = sub.add_parser(name)
        p.add_argument("fact_id", nargs="*")
        p.add_argument(
            "--round", dest="round_id", help="every pending fact of this round"
        )
        p.add_argument("--reason", default="")
        if name == "approve":
            p.add_argument(
                "--self-approve",
                action="store_true",
                help="approve your own proposal; needs --reason",
            )
    p = sub.add_parser("list")
    p.add_argument("--kind")
    p.add_argument("--pending", action="store_true")
    p.add_argument("--format", choices=("table", "json"), default="table")
    p = sub.add_parser("history")
    p.add_argument("--slot")
    p.add_argument("--kind")
    p.add_argument("--subject")
    p.add_argument("--format", choices=("table", "json"), default="table")
    p = sub.add_parser("kinds")
    p.add_argument("action", choices=("list", "seed", "register", "deactivate"))
    p.add_argument("kind", nargs="?")
    p.add_argument("--description", default="")
    p.add_argument("--value-required", action="store_true")
    p.add_argument("--require-attr", action="append", default=[])
    p.add_argument("--require-dim", action="append", default=[])
    return ap


def run(args, store):
    """Execute parsed `args` against `store`; returns the exit code."""
    if args.cmd in ("propose", "import"):
        actor = _actor(args)
        defaults, facts = load_file(args.file)
        importing = args.cmd == "import"
        if importing:
            defaults = {
                "round_id": f"import-{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}",
                **defaults,
            }
        kind = args.actor_kind or ("service" if importing else "human")
        lines = store.propose(
            defaults, facts, actor, kind, "import" if importing else None, args.dry_run
        )
    elif args.cmd in ("approve", "reject", "retract"):
        actor = _actor(args)
        ids = list(args.fact_id)
        if args.round_id:
            ids += store.round_pending(args.round_id)
        if not ids:
            raise FactError("name a fact id or --round with pending facts")
        lines = store.decide(
            ids,
            args.cmd,
            actor,
            args.actor_kind or "human",
            getattr(args, "self_approve", False),
            args.reason,
        )
    elif args.cmd == "list":
        view = "v_curated_fact_pending" if args.pending else "v_curated_facts"
        where, params = (
            ("WHERE kind = %(k)s", {"k": args.kind}) if args.kind else ("", {})
        )
        rows = store.rows(
            f"SELECT * FROM {store._t(view)} {where} ORDER BY kind, slot", params
        )
        _print_rows(rows, LIST_COLUMNS, args.format)
        return 0
    elif args.cmd == "history":
        conds, params = [], {}
        for col, val in (
            ("slot", args.slot),
            ("kind", args.kind),
            ("subject", args.subject),
        ):
            if val:
                conds.append(f"{col} = %({col})s")
                params[col] = val
        if not conds:
            raise FactError("name --slot, or --kind and/or --subject")
        sql = f"SELECT * FROM {store._t('v_curated_fact_history')} WHERE {' AND '.join(conds)} ORDER BY slot, as_of DESC, decided_at DESC"
        _print_rows(store.rows(sql, params), LIST_COLUMNS, args.format)
        return 0
    else:
        actor = _actor(args) if args.action != "list" else ""
        if args.action == "list":
            _print_rows(
                list(store.kinds().values()),
                (
                    "kind",
                    "value_required",
                    "required_attrs",
                    "required_dims",
                    "description",
                ),
                "table",
            )
            return 0
        if args.action == "seed":
            lines = store.seed_kinds(actor)
        else:
            if not args.kind:
                raise FactError(f"kinds {args.action} needs a kind")
            lines = store.register_kind(
                args.kind,
                args.description,
                args.value_required,
                args.require_attr,
                args.require_dim,
                actor,
                active=args.action == "register",
            )
    print("\n".join(lines))
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    from .client import ClickHouse

    db = ClickHouse.ENV.target_database()
    try:
        return run(args, FactStore(ClickHouse.connect(database=db), db))
    except FactError as err:
        print(f"facts: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

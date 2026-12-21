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

`python -m spyre_clickhouse_ingest facts {propose|import|approve|reject|retract|list|history|kinds} ...`,
e.g. `facts propose round.yaml --actor amy@example.com --dry-run`.
Rows are append-only (schema/91-curated-facts.sql); only an approved version reaches `v_curated_facts`.

The actor is a name the caller types (--actor or FACTS_ACTOR; NFKC, trimmed, lower-cased, ASCII
[a-z0-9._@+-] only), not an authenticated login, so rows from this CLI are unverified: approve,
reject, retract and `kinds` changes refuse without --unverified-ok (dev and seed use). The views
call a row verified only when its server-assigned writer_login is a trusted dashboard writer
(curated_fact_trusted_writers), and v_curated_facts shows only versions a trusted human approved,
so approvals from this CLI reach only v_curated_facts_unverified (dev and preview).
A version is its first row: a change is a new fact_id, which `propose` always generates.
The newest decision per version wins, so a later approve overrides an earlier reject at the
database (the CLI refuses it). `supersedes` is informational lineage; the views never follow it.
The login needs INSERT on the three curated_fact tables plus SELECT.
"""

import argparse
import datetime as dt
import hashlib
import json
import math
import unicodedata
import os
import sys
import uuid

import regex as re

EVENT_COLUMNS = (
    "fact_id kind subject series metric slot dims_key round_id dims attrs items value unit text status "
    "evidence_class margin_pct as_of valid_from valid_to review_by source_kind source_title "
    "source_url source_doc source_page source_locator source_digest retrieved_at owner supersedes "
    "actor actor_kind reason props"
).split()
DECISION_COLUMNS = "decision_id fact_id decision decided_by actor_kind approved_digest self_approved reason props".split()
KIND_COLUMNS = "kind description value_required ignores_validity required_attrs required_dims active actor".split()
DIMS_FORBIDDEN = r"[=|\p{Cc}]"
ACTOR_NAME = "^[a-z0-9._@+-]{1,128}$"
KIND_NAME = "^[a-z][a-z0-9_]{1,31}$"
# Kinds whose valid_from/valid_to never hide a version.
IGNORES_VALIDITY = ("note",)
EARLIEST_AS_OF = dt.date(2000, 1, 1)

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


def _esc(part):
    """Percent-escape '%' and '|' so a part can never contain the slot separator."""
    return part.replace("%", "%25").replace("|", "%7C")


def dims_key(dims):
    """Sorted key=value pairs of dims joined by chr(31) (what chk_dims_key recomputes)."""
    return "\x1f".join(f"{k}={v}" for k, v in sorted((dims or {}).items()))


def compute_slot(kind, subject, series="", metric="", dims=None):
    """The identity shared by every version of one fact: kind|subject|series|metric|dims-hash.

    Parts are escaped, so two different facts cannot share a slot, and the table's chk_slot recomputes it
    from the row's own columns. The caller passes subject, series and metric already normalised.
    """
    digest = hashlib.sha256(dims_key(dims).encode()).hexdigest()[:12]
    return "|".join((kind, _esc(subject), _esc(series), _esc(metric), digest))


def norm_actor(text):
    """NFKC, trimmed, lower case; only ASCII [a-z0-9._@+-] survives, so lookalikes are refused."""
    name = unicodedata.normalize("NFKC", str(text or "")).strip().lower()
    if not re.match(ACTOR_NAME, name):
        raise FactError(
            f"actor {text!r} must be 1-128 characters of a-z 0-9 . _ @ + - after normalisation"
        )
    return name


def _fold(text):
    """Lower case with single spaces: 'Model  A' and 'model a' are one subject."""
    return " ".join(unicodedata.normalize("NFKC", str(text or "").lower()).split())


SAME_FIELDS = (
    "kind slot subject series metric dims attrs items value unit text status evidence_class margin_pct as_of "
    "valid_from valid_to review_by source_kind source_title source_url source_doc source_page source_locator "
    "source_digest owner"
).split()


def same_content(fact, row):
    """True when a stored row (read back from the server) carries the proposed content.

    Compared field by field against what the server holds, never against a client-set digest.
    """
    for name in SAME_FIELDS:
        old, new = row.get(name), fact.get(name)
        if name == "margin_pct" and old is not None and new is not None:
            if not math.isclose(old, new, rel_tol=1e-6):
                return False
        elif old != new and not (
            old in ("", None, {}, []) and new in ("", None, {}, [])
        ):
            return False
    return True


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
    for name in ("subject", "series", "metric"):
        out[name] = _fold(out[name])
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
    for k, v in out["dims"].items():
        if re.search(DIMS_FORBIDDEN, k + v):
            raise FactError(
                f"dims {k!r}: '=', '|' and control characters are not allowed"
            )
    out["dims"] = {_fold(k): _fold(v) for k, v in out["dims"].items()}
    for k, v in out["dims"].items():
        if re.search(DIMS_FORBIDDEN, k + v):
            raise FactError(
                f"dims {k!r}: '=', '|' and control characters are not allowed"
            )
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
        if not math.isfinite(out[name]) or out[name] < 0:
            raise FactError(
                f"{name}: {raw_num!r} must be a finite number, not negative"
            )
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
    elif not EARLIEST_AS_OF <= fact["as_of"] <= dt.date.today() + dt.timedelta(days=1):
        errors.append("as_of must be between 2000-01-01 and tomorrow")
    if (
        fact["valid_from"]
        and fact["valid_to"]
        and fact["valid_to"] < fact["valid_from"]
    ):
        errors.append("valid_to is before valid_from")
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

    def all_kinds(self):
        """Every registered kind, active or not, with approved_versions and hidden_versions."""
        return {
            r["kind"]: r
            for r in self.rows(f"SELECT * FROM {self._t('v_curated_fact_kinds')}")
        }

    def kinds(self):
        """The active kinds: the ones a fact may be proposed for."""
        return {k: r for k, r in self.all_kinds().items() if r["active"]}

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
        actor = norm_actor(actor)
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
                fact["dims_key"] = dims_key(fact["dims"])
                facts.append(fact)
        if errors:
            raise FactError("\n".join(errors))
        slots = {f["slot"] for f in facts}
        if len(slots) != len(facts):
            raise FactError(
                "two facts in the file share a slot (kind, subject, series, metric, dims)"
            )
        current, pending = self.current(slots), self.pending(slots)
        lines, rows = [], []
        for fact in facts:
            cur = current.get(fact["slot"])
            if any(
                p["slot"] == fact["slot"] and same_content(fact, p) for p in pending
            ):
                lines.append(
                    f"= {fact['slot']}: identical proposal already pending, skipped"
                )
                continue
            if cur and same_content(fact, cur):
                lines.append(
                    f"= {fact['slot']}: identical to the approved version, skipped"
                )
                continue
            lines += diff_lines(fact, cur)
            if cur and fact["as_of"] < cur["as_of"]:
                lines.append(
                    f"    ! warning: as_of {fact['as_of']} is older than the approved version's "
                    f"{cur['as_of']}; once approved it will never show"
                )
            row = {
                **fact,
                "fact_id": _uuid(),
                "supersedes": str(cur["fact_id"]) if cur else None,
                "actor": actor,
                "actor_kind": actor_kind,
                "props": fact["props"],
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
        actor, reason = norm_actor(actor), reason.strip()
        try:
            fact_ids = list(dict.fromkeys(str(uuid.UUID(str(i))) for i in fact_ids))
        except ValueError as err:
            raise FactError(f"not a fact id: {err}") from None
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
                        "approved_digest": st["content_digest"],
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

    def seed_kinds(self, actor, confirmed=False):
        """Register the default kinds that are missing; a deactivated one returns only with --yes."""
        have = self.all_kinds()
        rows, lines = [], []
        for k, desc, req, attrs, dims in DEFAULT_KINDS:
            if k in have and (have[k]["active"] or not confirmed):
                if not have[k]["active"]:
                    lines.append(f"skipped {k}: deactivated (pass --yes to reactivate)")
                continue
            rows.append(
                dict(
                    kind=k,
                    description=desc,
                    value_required=req,
                    ignores_validity=k in IGNORES_VALIDITY,
                    required_attrs=attrs,
                    required_dims=dims,
                    active=True,
                    actor=actor,
                )
            )
        if rows:
            self.insert(
                "curated_fact_kinds",
                KIND_COLUMNS,
                [[r[c] for c in KIND_COLUMNS] for r in rows],
            )
        lines += [f"registered {r['kind']}" for r in rows]
        return lines or ["all default kinds already registered"]

    def _changing_validity(self, kind):
        sql = (
            f"SELECT count() AS n FROM {self._t('v_curated_fact_state_all')} WHERE kind = %(k)s "
            "AND decision = 'approve' AND (valid_from IS NOT NULL OR valid_to IS NOT NULL)"
        )
        return self.rows(sql, {"k": kind})[0]["n"]

    def register_kind(
        self,
        kind,
        actor,
        description=None,
        value_required=None,
        attrs=None,
        dims=None,
        ignores_validity=None,
        active=True,
        confirmed=False,
    ):
        """Register, re-register or deactivate a kind.

        Unspecified settings (None) keep the existing row's values. A change that alters what the
        views show (reactivating, deactivating, ignores_validity) needs --yes and says how many
        approved versions it touches.
        """
        if not re.match(KIND_NAME, kind):
            raise FactError(f"kind {kind!r} must match {KIND_NAME}")
        actor = norm_actor(actor)
        known = self.all_kinds().get(kind)
        if not active and known is None:
            raise FactError(f"kind {kind!r} is not registered")

        def pick(new, old, default):
            return new if new is not None else (old if known else default)

        row = dict(
            kind=kind,
            description=pick(description, known and known["description"], ""),
            value_required=pick(
                value_required, known and known["value_required"], False
            ),
            ignores_validity=pick(
                ignores_validity, known and known["ignores_validity"], False
            ),
            required_attrs=pick(attrs, known and known["required_attrs"], []),
            required_dims=pick(dims, known and known["required_dims"], []),
            active=active,
            actor=actor,
        )
        notes = []
        if known and known["active"] != active:
            n = known["approved_versions"]
            notes.append(
                f"{'reactivating' if active else 'deactivating'} {kind} "
                f"{'shows' if active else 'hides'} {n} approved version(s)"
            )
        if known and known["ignores_validity"] != row["ignores_validity"]:
            notes.append(
                f"changing ignores_validity for {kind} changes the visibility of up to "
                f"{self._changing_validity(kind)} approved version(s) with valid_from/valid_to"
            )
        if notes and not confirmed:
            raise FactError("; ".join(notes) + "; pass --yes to do it")
        self.insert(
            "curated_fact_kinds", KIND_COLUMNS, [[row[c] for c in KIND_COLUMNS]]
        )
        return [f"{'registered' if active else 'deactivated'} {kind}"] + notes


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
    actor = (
        (getattr(args, "actor", None) or os.environ.get("FACTS_ACTOR") or "")
        .strip()
        .lower()
    )
    if not actor.strip():
        raise FactError("name the caller with --actor or the FACTS_ACTOR variable")
    return norm_actor(actor)


def _unverified_ok(args, what):
    """The CLI cannot authenticate its actor, so decisions and kind changes need an explicit opt-in."""
    if not args.unverified_ok:
        raise FactError(
            f"{what} from the CLI is unverified (the actor is a name you typed, not an authenticated "
            "login); pass --unverified-ok for dev or seed use, or use the dashboard"
        )


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--actor",
        default=argparse.SUPPRESS,
        help="who is acting; defaults to $FACTS_ACTOR",
    )
    common.add_argument("--actor-kind", choices=ACTOR_KINDS, default=argparse.SUPPRESS)
    ap = argparse.ArgumentParser(
        prog="facts",
        parents=[common],
        description=__doc__.splitlines()[0],
        epilog="example: facts propose round.yaml --actor amy@example.com --dry-run",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name):
        return sub.add_parser(name, parents=[common])

    for name in ("propose", "import"):
        p = add(name)
        p.add_argument("file")
        p.add_argument(
            "--dry-run", action="store_true", help="validate and print the diff only"
        )
    for name in ("approve", "reject", "retract"):
        p = add(name)
        p.add_argument("fact_id", nargs="*")
        p.add_argument(
            "--round", dest="round_id", help="every pending fact of this round"
        )
        p.add_argument("--reason", default="")
        p.add_argument(
            "--unverified-ok",
            action="store_true",
            help="acknowledge the actor is unverified (dev or seed use)",
        )
        if name == "approve":
            p.add_argument(
                "--self-approve",
                action="store_true",
                help="approve your own proposal; needs --reason",
            )
    p = add("list")
    p.add_argument("--kind")
    p.add_argument("--pending", action="store_true")
    p.add_argument("--format", choices=("table", "json"), default="table")
    p = add("history")
    p.add_argument("--slot")
    p.add_argument("--kind")
    p.add_argument("--subject")
    p.add_argument("--format", choices=("table", "json"), default="table")
    p = add("kinds")
    p.add_argument("action", choices=("list", "seed", "register", "deactivate"))
    p.add_argument("kind", nargs="?")
    p.add_argument("--description", default=None)
    p.add_argument(
        "--value-required", action=argparse.BooleanOptionalAction, default=None
    )
    p.add_argument(
        "--ignores-validity", action=argparse.BooleanOptionalAction, default=None
    )
    p.add_argument("--require-attr", action="append", default=None)
    p.add_argument("--require-dim", action="append", default=None)
    p.add_argument("--unverified-ok", action="store_true")
    p.add_argument(
        "--yes",
        action="store_true",
        help="confirm a change that alters what the views show",
    )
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
        kind = getattr(args, "actor_kind", None) or (
            "service" if importing else "human"
        )
        lines = store.propose(
            defaults, facts, actor, kind, "import" if importing else None, args.dry_run
        )
    elif args.cmd in ("approve", "reject", "retract"):
        _unverified_ok(args, args.cmd)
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
            getattr(args, "actor_kind", None) or "human",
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
        _print_rows(store.rows(sql, params), LIST_COLUMNS + ("status",), args.format)
        return 0
    else:
        if args.action == "list":
            _print_rows(
                list(store.all_kinds().values()),
                (
                    "kind",
                    "active",
                    "value_required",
                    "approved_versions",
                    "hidden_versions",
                    "required_attrs",
                    "required_dims",
                    "description",
                ),
                "table",
            )
            return 0
        _unverified_ok(args, f"kinds {args.action}")
        actor = _actor(args)
        if args.action == "seed":
            lines = store.seed_kinds(actor, args.yes)
        else:
            if not args.kind:
                raise FactError(f"kinds {args.action} needs a kind")
            lines = store.register_kind(
                args.kind,
                actor,
                args.description,
                args.value_required,
                args.require_attr,
                args.require_dim,
                args.ignores_validity,
                active=args.action == "register",
                confirmed=args.yes,
            )
    print("\n".join(lines))
    return 0


def main(argv=None, store=None):
    try:
        args = build_parser().parse_args(argv)
        if store is None:
            from .client import ClickHouse

            db = ClickHouse.ENV.target_database()
            store = FactStore(ClickHouse.connect(database=db), db)
        return run(args, store)
    except FactError as err:
        print(f"facts: {err}", file=sys.stderr)
        return 1
    except (
        Exception
    ) as err:  # a server rejection (a CHECK, a grant) is a message, not a traceback
        print(
            f"facts: {type(err).__name__}: {str(err).splitlines()[0][:400]}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())

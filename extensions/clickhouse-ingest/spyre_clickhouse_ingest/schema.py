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

"""The v2 ClickHouse schema as classes: one class per table, sharing `Table`."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypedDict

from spyre_clickhouse_ingest.batching import insert_chunks

# The DDL's CHECK constraints, re-expressed: unreadable from the server at ingest
# time. Keep in step with schema/10-functional-tests.sql and schema/20-artifacts.sql.
STATUS_VALUES = frozenset({"passed", "failed", "error", "skipped", "xfail", "xpass"})
KIND_VALUES = frozenset({"image", "rpm", "wheel", "generic"})
ORIGIN_VALUES = frozenset({"built", "copied", "promoted", "upstream"})
METHOD_VALUES = frozenset({"container-pull", "dnf", "pip", "download"})
REF_KIND_VALUES = frozenset({"pullspec", "glob", "url"})
RESULT_KIND_VALUES = frozenset({"functional", "performance", "capability"})
# Which capability analysis produced a capability_runs row; also the test_type of a
# result_kind='capability' verdict.
CAPABILITY_TYPE_VALUES = frozenset(
    {"model_ops", "model_modules", "model_support", "model_serving"}
)
# spyre-test-framework's stages, each its own leg.
SUITE_STAGE_VALUES = frozenset(
    {"fvt", "fvt-static", "fvt-dynamic", "svt", "svt-static", "svt-dynamic"}
)
# spyre-bench's legs: a timing run and a score, each its own leg beside the legacy perf one.
BENCH_TYPE_VALUES = frozenset({"bench", "bench-quality"})
# quality: accuracy evals (lm-eval tasks, MTEB, RAG), benchmark rows apart from perf's gates.
TEST_TYPE_VALUES = (
    frozenset(
        {"smoke", "unit", "integration", "regression", "trunk", "perf", "quality"}
    )
    | SUITE_STAGE_VALUES
    | CAPABILITY_TYPE_VALUES
    | BENCH_TYPE_VALUES
)
STATE_VALUES = frozenset({"passed", "failed", "error", "running"})
# artifact_result_reasons.failure_reason, and props['failure_reason'] on a non-passing verdict:
# spyre-frameworks' diagnose_failure.py categories plus the outcomes a log cannot show.
FAILURE_REASON_VALUES = frozenset(
    {
        "test_failure",
        "build_error",
        "infra_disk",
        "infra_network",
        "infra_auth",
        "infra_capacity",
        "infra_hardware",
        "infra_timeout",
        "infra_env",
        "superseded",
        "aborted",
        "dependency_failed",
        "pipeline_error",
        "ingest_error",
        "unknown",
    }
)
# capability_runs.status: not_implemented is unsupported, not a skipped test; undetermined is a
# test that broke before giving a verdict.
CAPABILITY_STATUS_VALUES = frozenset(
    {"passed", "failed", "not_implemented", "undetermined"}
)

RUN_SOURCE_VALUES = frozenset({"jenkins", "gha"})
RUN_LINK_RELATION_VALUES = frozenset({"launched", "retry_of"})
RUN_LINK_EVIDENCE_VALUES = frozenset({"recorded", "cited", "inferred"})
RUN_LINK_CONFIDENCE_VALUES = frozenset({"exact", "timestamp", "low", "unresolved"})
PIPELINE_TYPE_VALUES = frozenset(
    {"orchestrator", "component-build", "product-test", "gha-workflow", "gha-job"}
)
RUN_STATE_VALUES = frozenset({"running", "finished"})
# ci_run_timings: one row per build or test entry. A build was built, reused from a concurrent
# build, dropped (already published) or failed; '' is a state not reported.
TIMING_ENTRY_VALUES = frozenset({"build", "test"})
TIMING_BUILD_STATE_VALUES = frozenset({"built", "reused", "dropped", "failed", ""})
TIMING_TEST_STATE_VALUES = frozenset({"passed", "failed", "error", ""})
TIMING_STATE_VALUES = {
    "build": TIMING_BUILD_STATE_VALUES,
    "test": TIMING_TEST_STATE_VALUES,
}
TIMING_EXECUTOR_VALUES = frozenset(
    {"gha-ephemeral", "gha-standing", "jenkins-local", "jenkins-job", ""}
)
TARGET_TYPE_VALUES = frozenset({"jenkins", "gha_dispatch", "webhook"})
EVENT_TYPE_VALUES = frozenset(
    {"artifact.tagged", "artifact.recorded", "artifact.promoted", "results.recorded"}
)
DISPATCH_STATE_VALUES = frozenset({"queued", "triggered", "failed", "skipped"})
REQUESTED_BY_VALUES = frozenset({"user", "pipeline"})
RBAC_SUBJECT_TYPE_VALUES = frozenset({"user", "group"})
DISPATCHED_BY_VALUES = REQUESTED_BY_VALUES | {"auto"}

# 75-experiment-ledger.sql vocabularies.
ACTOR_KIND_VALUES = frozenset({"human", "anonymous", "agent", "service"})
EXPERIMENT_KIND_VALUES = frozenset(
    {"ab", "noise", "sweep", "fit", "parity", "regression", "feasibility", "other"}
)
EXPERIMENT_STATE_VALUES = frozenset(
    {
        "proposed",
        "approved",
        "running",
        "paused",
        "done",
        "stopped",
        "failed",
        "abandoned",
    }
)
ARM_ROLE_VALUES = frozenset({"baseline", "candidate"})
ARM_STATE_VALUES = frozenset({"active", "dropped", "rejected"})
CHANGE_CLASS_VALUES = frozenset(
    {
        "",
        "analysis",
        "runtime_knob",
        "serving_config",
        "codegen_param",
        "model_param",
        "source_patch",
    }
)
HAZARD_CLASS_VALUES = frozenset({"", "safe", "may_fail_compile", "may_hang"})
SAMPLE_SPLIT_VALUES = frozenset({"search", "hidden", "confirm"})
SAMPLE_STATUS_VALUES = frozenset({"ok", "fail", "hang", "no_metric", "void"})
SAMPLE_KIND_VALUES = frozenset({"measured", "predicted"})
FIDELITY_VALUES = frozenset({"hardware", "emulator", "cost_model", "analytic"})
DECISION_VALUES = frozenset({"continue", "effect", "null", "max_n", "stopped"})
FINDING_KIND_VALUES = frozenset(
    {
        "effect",
        "noise_floor",
        "calibration",
        "parity_gap",
        "regression",
        "feasibility",
        "method",
    }
)
VERDICT_VALUES = frozenset(
    {"", "better", "worse", "equal", "inconclusive", "infeasible", "void"}
)
GAIN_EVIDENCE_VALUES = ("", "G0", "G1", "G2", "G3", "G4")
FINDING_STATE_VALUES = frozenset({"draft", "published", "retracted"})
LINK_KIND_VALUES = frozenset(
    {
        "run",
        "artifact",
        "benchmark",
        "ci_request",
        "trace",
        "file",
        "pr",
        "issue",
        "commit",
        "experiment",
    }
)
LINK_ROLE_VALUES = frozenset(
    {"baseline", "candidate", "evidence", "source", "output", "supersedes"}
)
CARD_CLASS_VALUES = frozenset({"", "PF", "VF"})

# NOT constrained, deliberately: the DDL declares tag_family and arch without a CHECK.

# A dep entry is "<component>@<id12>", 'base=<sha256>', or a bare name -- NOT a uuid,
# since id12 is a hash INPUT to artifact_id. A reader resolves it via props['id12'].
DEP_ENTRY_SEP = "@"
DEP_BASE_PREFIX = "base="
IDENTITY_LOOKUP_CHUNK = 2000


class SchemaError(ValueError):
    """A row the DDL would reject, or one naming a column the table does not have."""


class DepEntry:
    """One entry of artifacts.identity_deps / context_deps."""

    SEP = DEP_ENTRY_SEP
    BASE_PREFIX = DEP_BASE_PREFIX

    @classmethod
    def id12(cls, entry: str) -> str:
        """The id12 the entry names, or '' when it names none."""
        s = str(entry or "")
        if not s or s.startswith(cls.BASE_PREFIX) or cls.SEP not in s:
            return ""
        return s.rsplit(cls.SEP, 1)[1]

    @classmethod
    def component(cls, entry: str) -> str:
        """The component the entry names, without its pin."""
        s = str(entry or "")
        if s.startswith(cls.BASE_PREFIX):
            return ""
        return s.rsplit(cls.SEP, 1)[0] if cls.SEP in s else s


class Table:
    """Base for one v2 table: its columns in DDL order, its CHECKs, its write path."""

    # The single place column order lives; `ts` is omitted throughout (DEFAULT now()).
    name: str = ""
    columns: tuple[str, ...] = ()
    # Columns that must be non-empty, mirroring the DDL's CHECK constraints.
    required: tuple[str, ...] = ()
    # column -> allowed set, declared per table so two tables can differ on one name.
    enums: tuple[tuple[str, frozenset[str]], ...] = ()
    # id column for cross-run identity dedup; None for fact tables, which append freely.
    identity: str | None = None
    # True for a ReplacingMergeTree whose sort key a resent row repeats: a blind retry of a
    # failed batch collapses on merge. Plain MergeTree and SummingMergeTree tables stay False.
    idempotent: bool = False
    # The TypedDict shape a caller should build for this table -- checked by mypy/the editor,
    # never at runtime; `row()` below is still what actually validates a row.
    Row: type = dict

    @classmethod
    def row(cls, values: Mapping[str, Any]) -> list[Any]:
        """Order one row by `columns`, raising on an unknown, missing or bad value."""
        unknown = set(values) - set(cls.columns)
        if unknown:
            raise SchemaError(
                f"{cls.name}: no such column(s) {sorted(unknown)}; "
                f"table has {list(cls.columns)}"
            )
        missing = set(cls.columns) - set(values)
        if missing:
            raise SchemaError(f"{cls.name}: missing column(s) {sorted(missing)}")
        for col in cls.required:
            if values[col] in ("", None):
                raise SchemaError(f"{cls.name}: column '{col}' must be non-empty")
        for col, allowed in cls.enums:
            if values[col] not in allowed:
                raise SchemaError(
                    f"{cls.name}: {col} {values[col]!r} violates the DDL CHECK "
                    f"(allowed: {sorted(allowed)})"
                )
        return [values[c] for c in cls.columns]

    @classmethod
    def qualified(cls, db: str | None) -> str:
        """`db.table` when a database is given, bare table otherwise."""
        return f"{db}.{cls.name}" if db else cls.name

    @classmethod
    def insert(
        cls,
        client,
        rows: Sequence[Mapping[str, Any]],
        db: str | None = None,
        landed: Callable[[], int] | None = None,
    ) -> int:
        """Insert dicts, ordering every row through the one column list, in retried batches.

        A Replicated target goes through `writes.insert` (token, retry, park); otherwise
        `landed` counts this call's rows already stored (see batching.insert_chunks).
        """
        if not rows:
            return 0
        ordered = [cls.row(r) for r in rows]
        from . import writes  # lazily: the offline modes never import the retry module

        stored = writes.insert(client, cls.name, ordered, list(cls.columns), db or None)
        if stored is not None:
            return stored
        return insert_chunks(
            client,
            cls.name,
            ordered,
            list(cls.columns),
            database=db or None,
            already_landed=landed,
            idempotent=cls.idempotent,
        )

    @classmethod
    def insert_identities(
        cls, client, rows: Mapping[Any, Mapping[str, Any]], db: str | None = None
    ) -> int:
        """Insert only the identity rows the dimension does not already hold."""
        if not rows:
            return 0
        if not cls.identity:
            raise SchemaError(f"{cls.name} has no identity column")
        ids = [str(k) for k in rows]
        # Chunked: the ids travel as one HTTP form field, and ClickHouse rejects a field over
        # http_max_field_value_size (128 KiB) -- a 12k-case merged junit is ~470 KiB.
        known = {
            str(r[0])
            for i in range(0, len(ids), IDENTITY_LOOKUP_CHUNK)
            for r in client.query(
                f"SELECT {cls.identity} FROM {cls.qualified(db)} "
                f"WHERE {cls.identity} IN {{ids:Array(UUID)}}",
                parameters={"ids": ids[i : i + IDENTITY_LOOKUP_CHUNK]},
            ).result_rows
        }
        fresh = [v for k, v in rows.items() if str(k) not in known]
        return cls.insert(client, fresh, db=db)

    @classmethod
    def present(cls, client, db: str, check_columns: bool = True) -> bool:
        """True when the table exists and holds at least the columns modelled here."""
        if not bool(client.command(f"EXISTS TABLE {cls.qualified(db)}")):
            return False
        if not check_columns:
            return True
        rows = client.query(
            "SELECT name FROM system.columns "
            "WHERE database = {db:String} AND table = {t:String}",
            parameters={"db": db, "t": cls.name},
        ).result_rows
        return not set(cls.columns) - {r[0] for r in rows}

    @classmethod
    def count_rows(cls, client, db: str, where: str, params: dict) -> int:
        """count() over this table under `where`, using named-parameter placeholders."""
        rows = client.query(
            f"SELECT count() FROM {cls.qualified(db)} WHERE {where}",
            parameters=params,
        ).result_rows
        return int(rows[0][0]) if rows else 0


# ── functional/benchmark tables (10-functional-tests.sql, 30-benchmarks.sql) ──


class TestCaseRow(TypedDict):
    test_case_id: str
    component: str
    classname: str
    name: str
    tags: list[str]


class TestCases(Table):
    """Test identity: one row per (component, classname, name, identity tags)."""

    name = "test_cases"
    columns = ("test_case_id", "component", "classname", "name", "tags")
    required = ("component", "name")
    identity = "test_case_id"
    Row = TestCaseRow


class TestCaseRunRow(TypedDict):
    run_id: str
    test_case_id: str
    component: str
    status: str
    duration_s: float
    fail_message: str
    props: dict[str, str]
    tags: list[str]
    measurements: dict[str, float]


class TestCaseRuns(Table):
    """One test's outcome in one run: run-context tags, recorded measurements and results."""

    name = "test_case_runs"
    columns = (
        "run_id",
        "test_case_id",
        "component",
        "status",
        "duration_s",
        "fail_message",
        "props",
        "tags",
        "measurements",
    )
    required = ("component",)
    enums = (("status", STATUS_VALUES),)
    Row = TestCaseRunRow


class BenchmarkRow(TypedDict):
    benchmark_id: str
    component: str
    name: str
    tags: list[str]
    props: dict[str, str]


class Benchmarks(Table):
    """Benchmark identity, component-scoped so two repos cannot collide on one name."""

    name = "benchmarks"
    columns = ("benchmark_id", "component", "name", "tags", "props")
    required = ("component", "name")
    identity = "benchmark_id"
    Row = BenchmarkRow


class BenchmarkRunRow(TypedDict):
    run_id: str
    benchmark_id: str
    component: str
    backend: str
    measurements: dict[str, list[float]]
    iterations: int
    props: dict[str, str]


class BenchmarkRuns(Table):
    """One benchmark's measurements in one run; `measurements` is a metric's SAMPLES."""

    name = "benchmark_runs"
    columns = (
        "run_id",
        "benchmark_id",
        "component",
        "backend",
        "measurements",
        "iterations",
        "props",
    )
    required = ("component",)
    Row = BenchmarkRunRow


# ── capability tables (schema/46-capabilities.sql) ──


class CapabilityRow(TypedDict):
    capability_id: str
    component: str
    test_type: str
    subject: str
    name: str
    tags: list[str]
    props: dict[str, str]


class Capabilities(Table):
    """Capability identity: one row per (subject, capability), mirroring test_cases."""

    name = "capabilities"
    columns = (
        "capability_id",
        "component",
        "test_type",
        "subject",
        "name",
        "tags",
        "props",
    )
    required = ("component", "test_type", "name")
    identity = "capability_id"
    Row = CapabilityRow


class CapabilityRunRow(TypedDict):
    run_id: str
    capability_id: str
    component: str
    test_type: str
    arch: str
    status: str
    backend: str
    fail_reason: str
    props: dict[str, str]


class CapabilityRuns(Table):
    """One capability's verdict; `backend` is a column, never part of the id."""

    name = "capability_runs"
    columns = (
        "run_id",
        "capability_id",
        "component",
        "test_type",
        "arch",
        "status",
        "backend",
        "fail_reason",
        "props",
    )
    required = ("component", "test_type")
    enums = (("status", CAPABILITY_STATUS_VALUES),)
    Row = CapabilityRunRow


# ── artifact tables (schema/20-artifacts.sql) ──


class ArtifactRow(TypedDict):
    artifact_id: str
    component: str
    arch: str
    kind: str
    artifact_name: str
    origin: str
    identity_deps: list[str]
    context_deps: list[str]
    sources: list[tuple[str, str, str]]
    props: dict[str, str]


class Artifacts(Table):
    """One built artifact; no `identity` -- a dup artifact_id is a producer bug."""

    name = "artifacts"
    # sources is Array(Tuple(repo, git_ref, git_sha)); dep arrays hold DepEntry strings.
    columns = (
        "artifact_id",
        "component",
        "arch",
        "kind",
        "artifact_name",
        "origin",
        "identity_deps",
        "context_deps",
        "sources",
        "props",
    )
    # arch is required: one id12 exists per arch plus 'multi'; dropping it collides.
    required = ("component", "arch")
    enums = (("kind", KIND_VALUES), ("origin", ORIGIN_VALUES))
    Row = ArtifactRow


class ArtifactRefRow(TypedDict):
    artifact_id: str
    method: str
    ref_kind: str
    index_uri: str
    ref: str
    content_digest: str
    props: dict[str, str]


class ArtifactRefs(Table):
    """How a consumer obtains an artifact, and the address that takes."""

    idempotent = True
    name = "artifact_refs"
    columns = (
        "artifact_id",
        "method",
        "ref_kind",
        "index_uri",
        "ref",
        "content_digest",
        "props",
    )
    required = ("ref",)
    enums = (("method", METHOD_VALUES), ("ref_kind", REF_KIND_VALUES))
    Row = ArtifactRefRow


class ArtifactTagRow(TypedDict):
    tag: str
    tag_family: str
    artifact_id: str
    refs: list[tuple[str, str, str, str]]
    published_refs: list[str]
    props: dict[str, str]


class ArtifactTags(Table):
    """What a channel tag pointed to as of ts; tag_family is NOT enum-checked."""

    name = "artifact_tags"
    columns = ("tag", "tag_family", "artifact_id", "refs", "published_refs", "props")
    required = ("tag",)
    Row = ArtifactTagRow


class ArtifactResultRow(TypedDict):
    artifact_id: str
    run_id: str
    result_kind: str
    test_type: str
    state: str
    arch: str
    duration_s: float
    props: dict[str, str]


class ArtifactResults(Table):
    """One leg's verdict on one artifact; counters are derived, never stored."""

    name = "artifact_results"
    columns = (
        "artifact_id",
        "run_id",
        "result_kind",
        "test_type",
        "state",
        "arch",
        "duration_s",
        "props",
    )
    enums = (
        ("result_kind", RESULT_KIND_VALUES),
        ("test_type", TEST_TYPE_VALUES),
        ("state", STATE_VALUES),
    )
    Row = ArtifactResultRow


class ArtifactResultReasonRow(TypedDict):
    artifact_id: str
    run_id: str
    result_kind: str
    test_type: str
    failure_reason: str
    failure_subreason: str
    failure_detail: str
    failure_log_url: str
    failure_wait_s: int
    confidence: int
    source: str
    props: dict[str, str]


class ArtifactResultReasons(Table):
    """Why a verdict did not pass, written after the verdict itself; one row per source."""

    idempotent = True
    name = "artifact_result_reasons"
    columns = (
        "artifact_id",
        "run_id",
        "result_kind",
        "test_type",
        "failure_reason",
        "failure_subreason",
        "failure_detail",
        "failure_log_url",
        "failure_wait_s",
        "confidence",
        "source",
        "props",
    )
    required = ("source",)
    enums = (
        ("result_kind", RESULT_KIND_VALUES),
        ("test_type", TEST_TYPE_VALUES),
        ("failure_reason", FAILURE_REASON_VALUES),
    )
    Row = ArtifactResultReasonRow


class PipelineRuns(Table):
    """One CI execution (Jenkins build or GHA run attempt / job), upserted start -> end.

    Jenkins rows arrive as JSONEachRow from vars/pushToClickhouse.groovy; this model is the
    shape the gha_runs poller writes through.
    """

    idempotent = True

    name = "pipeline_runs"
    columns = (
        "run_key",
        "updated_at",
        "source",
        "pipeline_type",
        "state",
        "job_name",
        "build_number",
        "attempt",
        "build_url",
        "agent",
        "parent_run_key",
        "started_at",
        "ended_at",
        "queue_ms",
        "duration_ms",
        "build_ms",
        "test_ms",
        "trigger_kind",
        "trigger_source",
        "preset",
        "build_mode",
        "repo",
        "pr_number",
        "sha",
        "test_with",
        "component",
        "arches",
        "result",
        "verdict",
        "superseded",
        "reached_normal_completion",
        "lane_results",
        "nodes_built",
        "nodes_reused",
        "nodes_dropped",
        "tests_total",
        "tests_failed",
        "ch_write_failures",
        "failure_reason",
        "failure_is_infra",
        "failure_evidence",
        "failed_stage",
        "fail_log_tail",
        "props",
    )
    required = ("run_key", "job_name")
    enums = (
        ("source", RUN_SOURCE_VALUES),
        ("pipeline_type", PIPELINE_TYPE_VALUES),
        ("state", RUN_STATE_VALUES),
    )


class CiRunTimings(Table):
    """One component build or test leg of an orchestrator run, trigger to teardown.

    Executor-neutral: a GHA workflow and a Jenkins `make test` fill the same provision/exec
    columns. `leg` and every `*_ms` are MATERIALIZED in the DDL, so they are not modelled here:
    the server derives them and ignores a value a writer supplies.
    """

    idempotent = True

    name = "ci_run_timings"
    columns = (
        "run_key",
        "updated_at",
        "entry",
        "component",
        "artifact_name",
        "arch",
        "id12",
        "kind",
        "test_modes",
        "attempt",
        "trigger_kind",
        "trigger_source",
        "preset",
        "build_mode",
        "trigger_pr",
        "repo",
        "pr_number",
        "sha",
        "base_ref",
        "is_pr_component",
        "build_url",
        "verdict",
        "run_result",
        "superseded",
        "pickup_path",
        "comment_at",
        "picked_up_at",
        "run_scheduled_at",
        "run_started_at",
        "pr_queued_at",
        "pr_running_at",
        "run_ended_at",
        "state",
        "result",
        "gating",
        "url",
        "agent",
        "queued_at",
        "started_at",
        "ended_at",
        "executor",
        "provision_started_at",
        "provision_ended_at",
        "exec_dispatched_at",
        "exec_started_at",
        "exec_ended_at",
        "exec_runs",
        "exec_jobs",
        "exec_result",
        "exec_urls",
        "exec_run_keys",
        "cards",
        "runner_died",
        "failure_reason",
        "failed_stage",
        "props",
    )
    # run_started_at is the partition key and not Nullable.
    required = ("run_key", "entry", "component", "arch", "run_started_at")
    enums = (
        ("entry", TIMING_ENTRY_VALUES),
        ("executor", TIMING_EXECUTOR_VALUES),
    )

    @classmethod
    def row(cls, values: Mapping[str, Any]) -> list[Any]:
        """As Table.row, plus chk_timing_state: the allowed states depend on the entry."""
        ordered = super().row(values)
        allowed = TIMING_STATE_VALUES[values["entry"]]
        if values["state"] not in allowed:
            raise SchemaError(
                f"{cls.name}: {values['entry']} state {values['state']!r} violates the "
                f"DDL CHECK (allowed: {sorted(allowed)})"
            )
        return ordered


class ArtifactSubscriptions(Table):
    """Who an artifact triggers; one row per version, the newest updated_at wins."""

    idempotent = True
    name = "artifact_subscriptions"
    columns = (
        "subscription_id",
        "updated_at",
        "enabled",
        "event_types",
        "tag_family",
        "tag_pattern",
        "tag_props",
        "exclude_families",
        "exclude_tag_patterns",
        "result_test_types",
        "result_states",
        "component",
        "arch",
        "kind",
        "artifact_name",
        "not_before",
        "require",
        "unless_exists",
        "max_per_hour",
        "max_per_day",
        "coalesce_minutes",
        "target_type",
        "target",
        "params",
        "payload_fields",
        "credential_id",
        "owner",
        "updated_by",
        "notes",
        "props",
    )
    required = ("subscription_id", "target")
    enums = (("target_type", TARGET_TYPE_VALUES),)


class RbacRoles(Table):
    """A named set of '<resource>:<action>' permissions; the newest updated_at wins."""

    idempotent = True
    name = "rbac_roles"
    columns = (
        "role_id",
        "updated_at",
        "active",
        "permissions",
        "description",
        "updated_by",
        "props",
    )
    required = ("role_id",)


class RbacBindings(Table):
    """A role given to a user or OpenShift group, limited to a scope; the newest updated_at wins."""

    idempotent = True
    name = "rbac_bindings"
    columns = (
        "binding_id",
        "updated_at",
        "active",
        "subject_type",
        "subject",
        "role_id",
        "scope",
        "expires_at",
        "updated_by",
        "notes",
        "props",
    )
    required = ("binding_id", "subject", "role_id")
    enums = (("subject_type", RBAC_SUBJECT_TYPE_VALUES),)


class DispatchRequests(Table):
    """A person's or pipeline's "run this subscription against this artifact"."""

    name = "dispatch_requests"
    columns = (
        "request_id",
        "requested_at",
        "subscription_id",
        "artifact_id",
        "tag",
        "requested_by",
        "requester",
        "params",
        "reason",
        "props",
    )
    required = ("request_id", "subscription_id", "artifact_id")
    enums = (("requested_by", REQUESTED_BY_VALUES),)


class ArtifactDispatches(Table):
    """One dispatch, upserted on every state change; written only by the dispatcher."""

    idempotent = True
    name = "artifact_dispatches"
    columns = (
        "dispatch_id",
        "updated_at",
        "subscription_id",
        "artifact_id",
        "event_type",
        "event_key",
        "tag",
        "event_ts",
        "requested_by",
        "requester",
        "request_id",
        "requested_at",
        "state",
        "target_type",
        "target",
        "params",
        "payload",
        "target_url",
        "build_url",
        "error",
        "attempts",
        "next_attempt_at",
        "dispatcher_url",
        "props",
    )
    required = ("dispatch_id", "subscription_id", "artifact_id")
    enums = (
        ("requested_by", DISPATCHED_BY_VALUES),
        ("state", DISPATCH_STATE_VALUES),
        ("target_type", TARGET_TYPE_VALUES | {""}),
    )


class DispatchTargets(Table):
    """The dispatcher's allow-list, one snapshot per publish; an empty list is one '' / '' row."""

    name = "dispatch_targets"
    columns = (
        "target_type",
        "target_prefix",
        "credential_id",
        "published_at",
        "job_run",
    )
    required = ("published_at",)


class PipelineRunLinks(Table):
    """A launcher-recorded run-to-run edge: an intent first, then the resolved child run."""

    name = "pipeline_run_links"
    columns = (
        "link_id",
        "observed_at",
        "from_run_key",
        "to_run_key",
        "relation",
        "evidence_kind",
        "confidence",
        "target",
        "dispatched_at",
        "recorded_by",
        "props",
    )
    required = ("link_id", "from_run_key")
    enums = (
        ("relation", RUN_LINK_RELATION_VALUES),
        ("evidence_kind", RUN_LINK_EVIDENCE_VALUES),
        ("confidence", RUN_LINK_CONFIDENCE_VALUES),
    )


# ── experiment ledger (75-experiment-ledger.sql) ──
# Writers derive every id from content (experiments.py), so each table dedups on its own id.


class ExperimentEvents(Table):
    """One lifecycle event of an experiment or campaign."""

    name = "experiment_events"
    columns = (
        "ts",
        "event_id",
        "experiment_id",
        "parent_id",
        "name",
        "kind",
        "state",
        "subject_level",
        "subject_key",
        "workload",
        "hypothesis",
        "spec",
        "spec_sha256",
        "budget",
        "spent",
        "code_ref",
        "reason",
        "actor",
        "actor_kind",
        "on_behalf_of",
        "props",
    )
    required = ("ts", "event_id", "experiment_id", "name", "actor")
    enums = (
        ("kind", EXPERIMENT_KIND_VALUES),
        ("state", EXPERIMENT_STATE_VALUES),
        ("actor_kind", ACTOR_KIND_VALUES),
    )
    identity = "event_id"


class ExperimentArms(Table):
    """One version of an arm: its role, full knob vector and change/hazard class."""

    name = "experiment_arms"
    columns = (
        "ts",
        "event_id",
        "experiment_id",
        "arm",
        "role",
        "state",
        "hypothesis",
        "knobs",
        "knob_sha",
        "change_class",
        "hazard_class",
        "artifact_id",
        "id12",
        "actor",
        "actor_kind",
        "props",
    )
    required = ("ts", "event_id", "experiment_id", "arm", "knob_sha", "actor")
    enums = (
        ("role", ARM_ROLE_VALUES),
        ("state", ARM_STATE_VALUES),
        ("change_class", CHANGE_CLASS_VALUES),
        ("hazard_class", HAZARD_CLASS_VALUES),
        ("actor_kind", ACTOR_KIND_VALUES),
    )
    identity = "event_id"


class ExperimentSamples(Table):
    """One raw value of one metric from one run of an arm."""

    name = "experiment_samples"
    columns = (
        "ts",
        "sample_id",
        "experiment_id",
        "arm",
        "trial",
        "position",
        "warmup",
        "split",
        "status",
        "workload",
        "stratum",
        "metric",
        "value",
        "unit",
        "kind",
        "fidelity",
        "wall_s",
        "load1_before",
        "load1_after",
        "node",
        "env_id",
        "artifact_id",
        "id12",
        "run_id",
        "benchmark_id",
        "props",
    )
    required = ("ts", "sample_id", "experiment_id", "arm")
    enums = (
        ("split", SAMPLE_SPLIT_VALUES),
        ("status", SAMPLE_STATUS_VALUES),
        ("kind", SAMPLE_KIND_VALUES),
        ("fidelity", FIDELITY_VALUES),
    )
    identity = "sample_id"


class ExperimentDecisions(Table):
    """One stopping-rule evaluation, interim or final."""

    name = "experiment_decisions"
    columns = (
        "ts",
        "decision_id",
        "experiment_id",
        "arm",
        "baseline_arm",
        "metric",
        "final",
        "n",
        "test",
        "effect_pct",
        "ci_lo_pct",
        "ci_hi_pct",
        "sd_log",
        "e_value",
        "p_value",
        "floor_pct",
        "decision",
        "stop_reason",
        "props",
    )
    required = ("ts", "decision_id", "experiment_id", "arm", "baseline_arm", "metric")
    enums = (("decision", DECISION_VALUES),)
    identity = "decision_id"


class ExperimentFindings(Table):
    """One version of a finding; gain_evidence is set by code, never by hand."""

    name = "experiment_findings"
    columns = (
        "ts",
        "event_id",
        "finding_id",
        "experiment_id",
        "kind",
        "arm",
        "baseline_arm",
        "subject_level",
        "subject_key",
        "workload",
        "stratum",
        "metric",
        "unit",
        "estimate",
        "ci_lo",
        "ci_hi",
        "n",
        "floor_pct",
        "verdict",
        "gain_evidence",
        "demoted_by",
        "gates",
        "policy_version",
        "state",
        "summary",
        "actor",
        "actor_kind",
        "props",
    )
    required = ("ts", "event_id", "finding_id", "experiment_id", "metric", "actor")
    enums = (
        ("kind", FINDING_KIND_VALUES),
        ("verdict", VERDICT_VALUES),
        ("gain_evidence", frozenset(GAIN_EVIDENCE_VALUES)),
        ("state", FINDING_STATE_VALUES),
        ("actor_kind", ACTOR_KIND_VALUES),
    )
    identity = "event_id"

    @classmethod
    def row(cls, values: Mapping[str, Any]) -> list[Any]:
        """As Table.row, plus chk_effect: an effect states its verdict and gain_evidence."""
        ordered = super().row(values)
        if values["kind"] == "effect" and not (
            values["verdict"] and values["gain_evidence"]
        ):
            raise SchemaError(
                f"{cls.name}: an effect finding needs verdict and gain_evidence"
            )
        return ordered


class ExperimentLinks(Table):
    """An experiment's (or finding's) edge to a run, artifact, benchmark, trace, file or PR."""

    name = "experiment_links"
    columns = (
        "ts",
        "link_id",
        "experiment_id",
        "finding_id",
        "link_kind",
        "role",
        "target_id",
        "target",
        "props",
    )
    required = ("link_id", "experiment_id")
    enums = (("link_kind", LINK_KIND_VALUES), ("role", LINK_ROLE_VALUES))
    identity = "link_id"


class RunEnvReports(Table):
    """The host, card and software one measurement ran on, once per distinct report."""

    name = "run_env_reports"
    columns = (
        "ts",
        "env_id",
        "env_sha",
        "host",
        "node",
        "arch",
        "cpu_model",
        "ncpu",
        "cpu_quota",
        "host_kernel",
        "card_class",
        "cards",
        "image",
        "image_digest",
        "artifact_id",
        "git_shas",
        "packages",
        "env",
        "profiler_build",
        "load1",
        "raw",
        "props",
    )
    required = ("env_id", "env_sha")
    enums = (("card_class", CARD_CLASS_VALUES),)
    identity = "env_id"


# Constant API, kept so installed consumers name one table model rather than copying it.
TEST_CASES = TestCases
TEST_CASE_RUNS = TestCaseRuns
BENCHMARKS = Benchmarks
BENCHMARK_RUNS = BenchmarkRuns
CAPABILITIES = Capabilities
CAPABILITY_RUNS = CapabilityRuns
ARTIFACTS = Artifacts
ARTIFACT_REFS = ArtifactRefs
ARTIFACT_TAGS = ArtifactTags
ARTIFACT_RESULTS = ArtifactResults
ARTIFACT_RESULT_REASONS = ArtifactResultReasons
PIPELINE_RUNS = PipelineRuns
PIPELINE_RUN_LINKS = PipelineRunLinks
CI_RUN_TIMINGS = CiRunTimings
ARTIFACT_SUBSCRIPTIONS = ArtifactSubscriptions
RBAC_ROLES = RbacRoles
RBAC_BINDINGS = RbacBindings
DISPATCH_REQUESTS = DispatchRequests
ARTIFACT_DISPATCHES = ArtifactDispatches
DISPATCH_TARGETS = DispatchTargets
EXPERIMENT_TABLES = (
    ExperimentEvents,
    ExperimentArms,
    ExperimentSamples,
    ExperimentDecisions,
    ExperimentFindings,
    ExperimentLinks,
    RunEnvReports,
)

TABLES = {
    t.name: t
    for t in (
        TestCases,
        TestCaseRuns,
        Benchmarks,
        BenchmarkRuns,
        Artifacts,
        ArtifactRefs,
        ArtifactTags,
        ArtifactResults,
        ArtifactResultReasons,
        Capabilities,
        CapabilityRuns,
        PipelineRuns,
        PipelineRunLinks,
        CiRunTimings,
        ArtifactSubscriptions,
        RbacRoles,
        RbacBindings,
        DispatchRequests,
        ArtifactDispatches,
        DispatchTargets,
        *EXPERIMENT_TABLES,
    )
}

dep_id12 = DepEntry.id12
dep_component = DepEntry.component


def insert(
    client,
    table: type[Table],
    rows: Sequence[Mapping[str, Any]],
    db: str | None = None,
) -> int:
    """Insert dicts into `table` -- the free-function form of `Table.insert`."""
    return table.insert(client, rows, db=db)


def insert_identities(
    client,
    table: type[Table],
    rows: Mapping[Any, Mapping[str, Any]],
    db: str | None = None,
) -> int:
    """Insert unknown identity rows -- free function form of `insert_identities`."""
    return table.insert_identities(client, rows, db=db)

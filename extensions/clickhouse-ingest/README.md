# spyre-clickhouse-ingest

The schema-v2 ClickHouse schema, derived identity and write path, shared by the Spyre CI ingests.

> **Full reference:** class-by-class docs, every GitHub Actions and Jenkins consumer across
> torch-spyre/spyre-inference/hf-adapters/spyre-frameworks, and getting-started guides live in
> [`docs/`](docs/README.md).

## Why it is a library

Every id here is **derived, never minted**: the product ingests and the Jenkins-side writer must
reach the same uuid for the same run without coordinating. A second copy that drifts by one
normalisation step produces ids that silently never join — no error, just missing data.

## Install

No PyPI or Artifactory publish. Every consumer installs it straight from the repo.

Inside torch-spyre, install from the CHECKOUT, so the library is always the same commit as the
script importing it:

```
uv pip install "${GITHUB_WORKSPACE}/extensions/clickhouse-ingest"
```

From another repo, where that path does not exist, install from git at `@main`:

```
uv run --no-project \
  --with "git+https://github.com/torch-spyre/torch-spyre@main#subdirectory=extensions/clickhouse-ingest" \
  ...
```

Verified on a build node with the same `uv run --no-project --with` form the baked-image ingest
uses.

`@main` rather than a tag, deliberately: this library's whole purpose is that ONE definition of
the derived ids runs everywhere. A consumer pinned to an older tag is a second definition again --
it just fails later and less visibly than a copied file. The identity functions are covered by
golden-value tests (`tests/test_identity_golden.py`), so `@main` moving is not supposed to be able
to change an id; if it ever does, those tests are the thing that must stop it.

## Layout

| module | contents |
|---|---|
| `schema.py` | the table model: columns, order, DDL CHECK sets, `qualified()`, dep-entry helpers |
| `identity.py` | `run_id_of`, `case_id_for`, `component_of`, `canonical_arch`, `gha_artifact_id` |
| `client.py` | `get_client`, `target_database`, `tables_present` |
| `writer.py` | `insert_test_results`, `cases_already_ingested`, `insert_gha_artifact_result` |
| `junit.py` | JUnit helpers + CI run-coordinate resolution |
| `mark_retried.py` | stamps `result.retried` / `result.prior_*` on a retry's JUnit XML (stdlib-only; `spyre-mark-retried`) |
| `hw_parse.py` | GHA log → `hw_failure_diagnostics` records (RAS events, phases, pytest counts) |
| `hw_schema.py` | `hw_failure_diagnostics` columns + its `ADD COLUMN IF NOT EXISTS` migration |
| `hw_diagnostics.py` | `build_row`/`insert_rows` for `hw_failure_diagnostics` |
| `gha_logs.py` | fetching GHA job logs via `gh`, with transient-5xx retry |
| `resolver.py` | any artifact spec -> its one spyre_v2 artifact, existing or derived (`resolve` / `ensure`) |
| `options.py` | the artifact flags every surface shares (`add_artifact_options`) |
| `registry.py` | read-only registry access: an image's per-arch leaf, labels and its tag in a tag family |
| `tag_families.yaml` | the tag families (`SPYRE_TAG_FAMILIES` overrides it) |
| `results.py` | the JUnit/benchmark XML ingest (`python -m spyre_clickhouse_ingest results`) |
| `vllm.py` | vLLM bench JSON -> `benchmarks`/`benchmark_runs` (`report_kind=vllm`): spyre-inference's live perf ingest and vLLM bundles |
| `sendnn.py` | the perf suite's report_sendnn.txt -> `benchmark_runs` on backend `sendnn` (`report_kind=perf-suite-sendnn-txt`): sendnn bundles |
| `multi_aiu.py` | the perf suite's Multi-AIU report XMLs (`generate_multi_aiu_report.py`) -> `benchmark_runs`, a benchmark per card, step and kernel (`report_kind=perf-suite-multi-aiu-xml`): `results --xml-file` / `--xml-dir` ([below](#multi-aiu-reports)) |
| `offline.py`, `bundle.schema.json` | `results --offline` / `--upload` / `--validate-only`: write, check and upload a results bundle, standard library only ([below](#offline-results-bundles)) |
| `reference.py` | `bench-reference` bundles: file format and validation, identity, approval rules, lifecycle, and the writer that runs at approval (docs/references.md) |
| `bundle.py` | `results --from-bundle`: record a bundle in spyre_v2 (the relay, and a connected vllm / sendnn / benchmarks run) |
| `kernel_cost.py` | torch-spyre's `kernel_cost.<pid>.jsonl` sidecars -> a benchmarks results file, one row per `provenance_key` (`record_type` kernel_cost): what the cost model predicted for a compiled kernel, read against its measured time (docs/trace-views.md) |
| `compile_cost.py` | the perf suite's `compile_summary.<pid>.json` summaries -> a benchmarks results file, one row per build, op and compiler pass (`record_type` compile_pass): how much of a nightly went into compiling, and which pass spent it (docs/trace-views.md) |
| `gha_runs.py` | polls GitHub Actions runs and jobs into `pipeline_runs` (`source='gha'`); the Jenkins rows come from spyre-frameworks |
| `gh_prs.py` | polls pull requests of the configured GitHub repos into `gh_pull_requests` and one `gh_fetch_status` row per repo and run (`python -m spyre_clickhouse_ingest gh-prs poll\|reconcile\|backfill --config prs.yaml`; example config `examples/gh_prs.example.yaml`; schema notes in `schema/README.md`) |
| `ci_run_timings.py` | one orchestrator run's timeline into `ci_run_timings`, a row per build and test leg (`python -m spyre_clickhouse_ingest ci-run-timings write`); the batch comes from spyre-frameworks |
| `dispatch.py` | artifact subscriptions, requests and the dispatch ledger: derived ids, template rendering, the rate-limit/coalescing `decide`, and `python -m spyre_clickhouse_ingest dispatch request\|preview`; the trigger loop is spyre-frameworks' artifact-dispatch job |
| `bench_verdicts.py` | read-only verdict reader for one run or artifact (`python -m spyre_clickhouse_ingest bench-verdicts`): verdict, baseline, repeats/CV, trust, validity and invalidation per benchmark metric, as JSON or markdown; the advisory check poster is `.github/scripts/bench_check.py` |

## Naming an artifact (simple -> advanced)

One option group (`options.add_artifact_options`) is shared by every surface, so a flag means the
same thing everywhere; all of them go through `resolver.resolve` (read-only) or `resolver.ensure`
(records it). The spec forms are listed in `resolver.py`'s docstring.

**CLI** (`python -m spyre_clickhouse_ingest artifacts ...`, or the `spyre-clickhouse-ingest`
script):

```bash
# 1. What does this image name? Read-only, prints the resolution as JSON.
python -m spyre_clickhouse_ingest artifacts resolve --artifact image:icr.io/<repo>@sha256:<list> --arch s390x

# 2. Record it, tagged by its supply-chain family (the registry's tag, else --tag-date).
python -m spyre_clickhouse_ingest artifacts ensure --artifact image:icr.io/<repo>@sha256:<list> \
  --arch s390x --tag-family nightly-supply-chain

# 3. An identity the caller already knows: no registry call, never rebound to another id.
python -m spyre_clickhouse_ingest artifacts ensure \
  --artifact 'rpm:ibm-flex-*.<id12>.*.x86_64;component=flex;name=ibm-flex;id12=<id12>' --arch x86_64 \
  --source example-org/flex@main@<sha> --identity-dep base=<sha256> --prop k=v \
  --tag rc1 --tag-prop k=v --run-url "$BUILD_URL" --lookup off --registry off --dry-run
```

`--lookup auto|off|only`: an existing record wins / derive only, read no database / it must be
recorded. `--registry auto|off`: called only when the spec needs it / never. A recorded image
digest is answered from the database with no registry call. With no registry answer (off, or
unreachable: no `ICR_*` credentials) an unrecorded image is found by a tag ending in its id12
(`s390x-dev-<id12>`) held by one record, else derived from its digest; an image named only by
any other tag then fails. The output's `registry` says which happened.

In `results` a tag it cannot file is dropped with a warning; the
other tags and the verdicts are recorded regardless. `--strict` makes `results` exit 1 when a
v2 write failed, when a named artifact's verdicts were not all recorded, or when a tag fell back to
`misc`. `--schema` defaults to `v2` (`INGEST_SCHEMA` overrides); `v1` and `both` are an explicit opt-in.
Only immutable refs are looked up -- a digest, `name==version`, an rpm NEVRA or glob, a generic
URL with its sha -- never a moving tag or a bare name. `--arch multi` keeps a manifest list's own
digest. `--dry-run` prints what would be written (`"written": true` and the would-be `rows`) and
writes nothing; with `--lookup off` it needs no database.

**Ingest** (`python -m spyre_clickhouse_ingest results ...`): the same flags name the artifact
a run tested; `--platform` is a deprecated alias of `--arch`, and `--tag-date` defaults to the
run's start day. `--artifact-id <id>|<base>|<installed>` is derive-gha-artifact-id's record
(= `--artifact gha:<record>`); a bare `--artifact-id` that is not recorded writes no verdict.
`--ci-event push|pull_request|schedule` also tags that artifact as Jenkins tags its builds:
`<repo>@<sha12>` (`main`) for a push to main, that plus `nightly-<run day>` (`nightly`) for a
scheduled run of main, `<repo>#<pr>` and `<repo>#<pr>@<sha12>` (`pr`) for a pull request.
`ci_tags()` is the same rule for a writer that calls `ensure` itself.
`--purpose nightly|weekly|merge|on-demand|pr-check|...` records why a run happened as the
run prop `run.purpose` on `benchmark_runs` (lower-cased; it never enters the benchmark id). Only `nightly`,
`weekly` and `merge` runs join the rolling verdict baselines (`benchmark_baseline_purposes`); a run with another
purpose is judged but capped at `suspected`, and a run without the prop stays eligible. It is accepted for the
perf `report.xml` path (`--xml-dir`/`--xml-file`) and for the `--vllm-results-dir` and `--benchmarks-dir` bundle
kinds, which carry it as a bundle prop; the other input kinds refuse it rather than drop it. `bench` and
`reference` are among those: they carry the engine's own Result, which records its purpose itself. On the perf
path it exits 2 when no row could carry it (`--schema` without v2, `CLICKHOUSE_DB_V2` unset, v2 benchmark tables
absent) and warns per file when the file is a plain test report or was already ingested.
`--capability-legs-only` writes just the capability legs (other than `--trigger-type`'s), for a
Jenkins leg whose own verdict the orchestrator records under the same run_id.

**SDK**:

```python
from spyre_clickhouse_ingest import ensure, resolve

r = resolve("wheel:torch-spyre==0.1+<id12>", "x86_64", client=client, db="spyre_v2")
r = ensure(client, "spyre_v2", "image:icr.io/<repo>@sha256:<list>", "s390x",
           tag_family="nightly-supply-chain", tag_date=day, sources=[(repo, ref, sha)])
r.artifact_id, r.source, r.written  # source: given | existing | label | derived
```

`resolve` returns a `Resolution` (or None when the spec names nothing); `ensure` raises
ValueError instead. An `ArtifactIdentity` passed as the spec is authoritative. `artifacts write`
batch entries take either `artifact` (the hash inputs) or `spec` (plus any resolve option), and go
through `ensure` too.

### Tag families

`tag_families.yaml` (its header documents every key and template field) maps a family to the
registry tag that names an image in it and the v2 tag it is recorded as. `SPYRE_TAG_FAMILIES=<path>`
replaces the whole file; a bad regex, an unknown key or template field, or a duplicate family
fails at load, as does a file with no `misc` family. A `--tag` whose prefix names no family and
is given no `--tag-family` is filed under `misc`, with a warning naming the tag -- never under
`release`, which takes only `release-*` tags. `misc` is never matched by prefix or dated; pass the
real family (`pr`, `main`, `nightly`, ...) instead, or `--tag-family misc` to mean it.
A `--tag-family` (or a `--tag`'s family) that `tag_families.yaml` does not list is not refused: it
is stored as given, so a new family is created by its first tag. It has no registry tag or dated
fallback, so name its tags in full; add it to the file only to get those or prefix matching.
A family's `spellings` are other prefixes a registry uses for it: `cicd-tech-preview-vN` is stored
as `ci-cd-tech-preview-vN`, with the raw spelling in the tag prop `registry_tag`, so one tech
preview is one tag.

## Dispatching on artifact events

A subscription (`artifact_subscriptions`, schema in `schema/25-artifact-dispatch.sql`) names the
events that trigger a target -- an artifact tagged, recorded or promoted, or a verdict recorded --
with filters, conditions on the artifact's verdicts, exclusions, rate limits and coalescing.
`v_artifact_subscribers` gives each (event, subscription) a `reason` (`''` = it fires). The
spyre-frameworks job `Spyre/monitoring/artifact-dispatch` (`pipelines/ops/artifact-dispatch/`,
whose README documents every field) triggers the targets and records each dispatch.

```bash
# What a subscription would do with the last 14 days of events, and why the rest would not fire.
# Read-only: the dispatcher's own decision, rate limits and coalescing included.
python -m spyre_clickhouse_ingest dispatch preview --subscription stf-torchspyre-s390x-tech-preview --days 14

# Who one artifact triggers.
python -m spyre_clickhouse_ingest dispatch preview --artifact id:<uuid> [--json]

# Ask the dispatcher to run a subscription on one artifact (vars/v2Dispatch.groovy calls this).
# Refused when the subscription's filters do not fit the artifact; a disabled one still runs.
python -m spyre_clickhouse_ingest dispatch request --subscription <id> --artifact id:<uuid> \
  --param TEST_CADENCE=nightly --requested-by user --requester <login> --reason "rerun" [--dry-run]
```

`request` prints the request and the `dispatch_id` its outcome will be recorded under in
`artifact_dispatches`; the dispatcher picks it up within one 5-minute run. A request skips the
subscription's conditions, exclusions, rate limits and coalescing.

## Multi-AIU reports

`results --xml-file` / `--xml-dir` recognises the four files the perf suite's
`generate_multi_aiu_report.py` writes, by their `<testsuites name>`: `report_rank_N.xml`
(`spyre-perf-suite`, with a `card_rank` suite property, which separates it from CI's `report.xml`),
`spyre_kernel_report_rank_N.xml`, `cpu_kernel_report_rank_N.xml` and `multi_aiu_summary.xml`.

```bash
python -m spyre_clickhouse_ingest results --xml-dir xml_reports --schema v2 \
  --trigger-type perf --artifact <spec> --arch <arch> --jenkins-run-key <key>
```

A testcase is a benchmark named `multi_aiu/<suite>/<testcase without _rank_N>`, whose `time` (ms)
is `duration_ms` (`n_flex`, a span count, is stored as `n_flex`). Its `card_rank`, `step`, `scope`,
`metric` and `kernel` tags are identity, so each card and step has its own trend and a card is
never averaged into another. CPU kernels are backend `cpu`, the rest `spyre`. v2 only: without
`--schema v2` and `CLICKHOUSE_DB_V2` nothing is written. Pass the same run coordinate
(`--run-id`, `--gha-run-id` or `--jenkins-run-key`) for every file of a run. Without one, the run
id is derived from the files: a digest of every rank suite's `timestamp`, `card_rank`,
`source_trace` and `pid`, plus the card count and the model. Ingesting the same report directory
again is therefore the same run (rows already stored are skipped), while two runs that differ in
any rank's trace or process, in card count or in model are two runs. The derived id covers only
the files it is given: a retry that is given a subset of the files is a different run, so pass a
run coordinate whenever a run's files can be ingested in more than one invocation.

The files given are one run, and input that shows otherwise is refused, not merged:

- Files that declare different card counts (`total_cards` / `num_cards`), one card's report of the
  same kind in two files, or more than one summary file exit 2 with the reason, before anything
  is written. Two runs of the same size with one file per card cannot be told apart by their
  content, so keep one run per directory, or pass `--run-id` for each.
- A file that is not well-formed XML is skipped with a warning, and the other files are still
  written; `--strict` then exits 1.
- The run's model is the one the reports declare, else `--model`. A run with neither exits 2 under
  `--strict`, before anything is written, and otherwise warns and writes rows with no model: those
  rows get different ids from a later ingest of the same data that does name one.
- A perf leg whose device layers are all 0 records an `incomplete` reason for every such file. It
  makes the leg `error` only when no case failed; a failed case keeps the leg `failed`.

## The model is part of a benchmark's identity (history break)

A model record is named for the model it measured: its `model` tag, else the model in a
`granite_<model>_bs..` op name (everything between `granite_` and `_bs<N>`, underscores included),
else `granite-8b-fms` for the FMS run's `granite_bs<N>_..` names, which carry no model. An op name
that matches none of these keeps its own name, so it is its own series and is never filed under
another model. The bare family `granite` is no longer written, because it put every granite model
of a report into one series.

**A benchmark id derives from that name, so every id written under the bare `granite` name stops
receiving points, and the same measurement starts a new series under a new id.** Nothing migrates
or aliases the old ids: a verdict, trend or baseline read on an old id ends at the last run written
before the switch, and the new id starts with no history. The old rows are not deleted and stay
readable by their old id. Changing this needs a migration (see
[Changing an identity function](#changing-an-identity-function)); this change does not make one.

A reader that names a model record by hand must use the ingest's name.
`benchmarks/tools/run_kernel_case.py` does, and still accepts the family `granite` for a report
that names no model.

## Moving off ingest_xml.py

`.github/scripts/ingest_xml.py` only forwards to `python -m spyre_clickhouse_ingest results`
(same arguments). Delete it once this finds no caller:

```bash
grep -rn 'scripts/ingest_xml\.py' --include='*.y*ml' --include='Jenkinsfile*' --include='*.groovy' \
  --include='*.sh' --include='*.py' --include=Makefile \
  torch-spyre hf-adapters spyre-inference spyre-frameworks spyre-test-framework
```

## Tables modelled

`test_cases`, `test_case_runs`, `benchmarks`, `benchmark_runs` (DDL: `functional_tests_v2.sql`)
and `artifacts`, `artifact_refs`, `artifact_tags`, `artifact_results` (DDL: `artifacts_v2.sql`),
and `pipeline_runs` (DDL: `schema/47-pipeline-runs.sql`), `ci_run_timings`
(DDL: `schema/48-ci-run-timings.sql`), and `artifact_subscriptions`, `dispatch_requests`,
`artifact_dispatches` (DDL: `schema/25-artifact-dispatch.sql`).
The DDL itself is applied by the CI pipeline that owns the warehouse, not from this repo.

The model holds columns, order and the DDL's CHECK sets — not the DDL itself. `TABLES` is pinned
as an exact set by `tests/test_schema.py`, so adding a table to the DDL without modelling it here
fails rather than drifting. Column order was verified against the live `spyre_v2` tables when the
artifact four were added.

It also states the **dep-entry shape**, which is the one contract a reader cannot infer:
`artifacts.identity_deps` / `context_deps` entries are `"<component>@<id12>"` (or `base=<sha>`,
or a bare name), *not* uuids — `id12` is a hash input to `artifact_id`, so the id cannot be
recovered from the string. Use `dep_component()` / `dep_id12()` and resolve via `props['id12']`.
A dashboard route that assumed uuids matched zero rows and rendered nothing, with no error.

## Per-kernel cost records

`kernel_cost.py` records what torch-spyre's cost model *predicted* a compiled kernel would cost,
as the counterpart to the measured `trace_kernel` rows a profiled run writes. Its input is the
sidecar `TORCH_SPYRE_KERNEL_COST_DIR` makes each compiling process append to
`kernel_cost.<pid>.jsonl`; the row shape and the views that skip it are in
[`docs/trace-views.md`](docs/trace-views.md).

```text
TORCH_SPYRE_KERNEL_COST_DIR  ->  kernel_cost.<pid>.jsonl   (one line per compiled kernel)
  kernel_cost.py             ->  kernel_cost.json          (one row per provenance_key)
    results --benchmarks-dir ->  benchmarks + benchmark_runs, record_type kernel_cost
```

**One row per `provenance_key`, not per file or per process.** That key is a content hash of the
finalized OpSpec tree, so the same kernel compiled anywhere hashes the same and one prediction
describes it everywhere -- which is why a reader joins on it and needs no shared `run_id`. A run
writes one file per worker pid and a cache replay repeats a key, so the keys are folded: of the
records for one key, the one that priced the most of it wins. A torn last line from a process
killed mid-append is skipped and counted, never fatal.

**Only scheduled runs may write it.** Readers take the newest row per key, so a row written from
a PR-scoped request would become the stored prediction shown for *every* build sharing that
kernel -- unmerged code answering for main. In torch-spyre the two CI paths gate on cadence:
`bench-on-demand` ingests when `BENCH_PURPOSE` is `nightly` or `weekly` (the purpose the Jenkins
bench preset passes), and `_test_matrix`'s perf job is weekly-only by policy and never runs on a
pull request. An on-demand run still produces the sidecars for whoever asked; it records nothing.
Both steps are advisory in CI: a cost-model problem must never fail a perf run.

torch-spyre's `make bench-kernel-cost` is the fold and the ingest together -- its
`run_kernel_case.py` points the variable at `<suite dir>/kernel_cost/`, so the sidecars travel
with the run's artifacts (`BENCH_KERNEL_COST=0` turns that off, and `BENCH_KERNEL_COST_PY` names
the interpreter holding this library when it is not the ambient `python3`). From any directory of
sidecars, without the bench engine:

```bash
python -m spyre_clickhouse_ingest.kernel_cost <dir> --out /tmp/kc
python -m spyre_clickhouse_ingest results --kind benchmarks --benchmarks-dir /tmp/kc \
    --component torch-spyre --artifact-id <uuid> --arch x86_64 --trigger-type perf
```

The rows are read by the dashboard's Perf Lab Calibration page ("Stored cost model") against the
measured kernel of the same key. `record_type` `kernel_cost` is in
`benchmark_excluded_record_types`, so no trend or verdict view counts a prediction as a
measurement.

## The identity of what a GHA leg ran

A GHA leg installs this PR's build on top of a prebaked image, so what it ran is a different
artifact from the image Jenkins published. It had no identity, and the writer refuses --
correctly -- to record a verdict against an `artifact_id` it cannot derive, so GHA-native legs
wrote no `artifact_results` row: 7,189 of 8,031 measured legs, against 842 that reported.

Deriving one needs two halves no single machine holds: the base image's own `artifact_id`,
stamped into the image by spyre-frameworks' `_package-image` (#1782) as the
`spyre.artifact.id` label and as `/home/senuser/spyre_artifact_id.txt`; and the delta this leg
installed, known only to the workflow that installed it.

```text
_package-image stamps the image    ->  /home/senuser/spyre_artifact_id.txt
  derive-gha-artifact-id (runner)  ->  gha_artifact_id(base, installed) -> "artifact-id" artifact
    push-to-clickhouse (ingest)    ->  --artifact-id
      insert_gha_artifact_result   ->  artifacts + artifact_results
```

`base_artifact_id()` reads the FILE, not the label: a test leg runs inside the container,
where reading its own label would mean an outbound registry inspect with credentials it does
not have. The derivation must run on the runner for the same reason, so the id travels as an
uploaded artifact -- the channel the threaded `run_id` already uses, because a `workflow_run`
consumer sees none of the producing run's inputs or outputs.

Every step degrades to empty rather than failing: a pre-#1782 image carries no id, and a test
run must never go red over telemetry.

## Offline results bundles

A run that cannot reach ClickHouse uses the same `results` command, plus `--offline`. That
covers an isolated lab, an air-gapped host, a person testing by hand, or a vLLM bench run on a
disconnected system.
- `--offline` writes a **bundle** instead of connecting.
- `--upload` puts the bundle in the Artifactory inbox.
- A scheduled `relay` job (every 15 minutes) records it with `results --from-bundle`.

The recording goes through the path a connected run takes: `results` for JUnit, and `vllm.py`
for vLLM bench JSON (the module spyre-inference's live perf ingest uses). So the rows link to the
artifact exactly as a connected run's do, and differ only in `source=bundle`. A bundle records
results only: its artifact must already be in spyre_v2, and a manual bundle adds no tags.

| | command |
|---|---|
| write | `results --offline --out <dir\|file.tgz> <the usual flags>` |
| write + upload | `results --offline --upload [--wait] <the usual flags>` |
| upload one | `results --upload <dir\|tgz> [--as-folder] [--wait]` |
| check one | `results --from-bundle <dir\|tgz> --validate-only` |
| compatibility | `results --check [<dir\|tgz>]` |
| record one (the relay) | `results --from-bundle <dir\|tgz> --strict` |

### The relay

`python -m spyre_clickhouse_ingest relay [--apply]` is the job that records the inbox. It needs no checkout of any
other repository: it lists the inbox with Artifactory AQL (`ARTIFACTORY_BASE_URL`, `ARTIFACTORY_V2_RESULTS_REPO`,
`ARTIFACTORY_V2_RESULTS_ROOT`, a path template with `{arch}`; `ARTIFACTORY_TOKEN`, with `ARTIFACTORY_USER` for basic
auth), ingests each bundle with `results --from-bundle --strict --channel-trust <trust of the uploading account>`, and
moves it to `processed/` or `rejected/` (+ `REJECTED.json`). Without `--apply` it ingests with `--dry-run` and moves
nothing. Each ingested bundle also gets one `published` row in `result_uploads` (written before the move, keyed by the
run, so a repeat or a race adds nothing), which lets the dashboard retract a relay upload like any other. An
Artifactory account listed with `--ci-account` is recorded as trust `ci`, every other as `external`; a bundle's run key
never decides trust. `--trusted-job-prefix` (repeatable) limits which CI-looking run keys are accepted.
`--backfill-processed` writes the missing rows for bundles already in `processed/`; `--no-record-uploads` skips the
row when the login lacks INSERT on `result_uploads`. A bundle whose row cannot be written is reported
`unrecordable`, stays in the inbox and is retried.

A **connected** run records every kind directly with the same flags, no `--offline`:

| kind | direct (connected) command |
|---|---|
| junit | `results --schema v2 --xml-dir <dir> <the usual flags>` |
| vllm | `results --vllm-results-dir <dir> [--perf k=v] <the usual flags>` |
| sendnn | `results --kind sendnn --sendnn-report report_sendnn.txt --triggered-at <ISO-8601> <the usual flags>` |
| benchmarks | `results --benchmarks-dir <dir> --trigger-type <benchmark tier> --component <suite owner> <the usual flags>` |
| bench | `results --bench-dir <dir> --trigger-type <benchmark tier> --channel-trust ci --workflow <series> <the usual flags>` ([bench bundles](docs/bench-bundles.md)) |

A **benchmark tier** is `perf`, `quality`, `bench`, `bench-quality` or an `fvt*`/`svt*` stage whose
leg measures rather than asserts; the verdict is `performance` at whichever one it names.

vllm, sendnn and benchmarks are v2-only. A direct run writes the bundle `--offline` would, in a
temporary folder, and records it as the relay does (`--strict` applies). So its rows match an
uploaded bundle's, `source=bundle` included. It needs `CLICKHOUSE_DB_V2`, and the run key is
`--jenkins-run-key` when given, else `manual:<user>:<bundle sha256>`.

The usual flags are `--artifact id:<uuid>`, or `image:<repo>@sha256:<digest>` (and
`--artifact-id <uuid>` beside an image), plus:
- `--arch` (default: this host);
- `--trigger-type <tier>`;
- `--xml-dir`/`--xml-file`;
- optional: `--component`, `--jenkins-run-key`, `--run-url`, `--workflow`, `--triggered-at`.

For vLLM bench, `--vllm-results-dir <dir>` (it implies `--kind vllm`, test_type `perf`) and
optional `--perf k=v`. Flags a bundle does not record are named in a warning.

`--offline`, `--upload` and `--validate-only` use the **standard library only** (Python 3.9+).
On a host without network access, use either:
- the wheel: `pip wheel --no-deps extensions/clickhouse-ingest` on a connected host, then
  `pip install --no-deps spyre_clickhouse_ingest-*.whl` and
  `python -m spyre_clickhouse_ingest results --offline ...`;
- or just `spyre_clickhouse_ingest/offline.py` with `bundle.schema.json` beside it:
  `python offline.py --offline ...` (same flags).

### Sealing for a site without a route to the database

- **Repeatable.** Sealing the same results twice gives the same bundle sha256 (and the same
  `.tgz` bytes) on the same host with the same kit version (the host and user in `runner`, and
  `producer.version`, are part of the digest unless redacted or the same), so a retried seal is a duplicate upload, not a second run. The seal time is not
  recorded; `ended_at` is the last JUnit suite's end, or `--ended-at`, or absent.
- **Redaction.** `bundle.json` records the sealing host and user under `runner`;
  `--redact-host` and `--redact-user` leave them out. `--redact-host` also blanks the
  `hostname` attribute (either quote style) of JUnit `<testsuite>` elements in `results/*.xml`,
  byte for byte otherwise, and reports how many it blanked and which files still contain the
  host name (for example in `system-out`). `--redact-host` scans only `results/`, not `attachments/`. Redaction does not cover JUnit `<properties>`, `system-out`,
  `run_url` or attachments, and the host-name check does not read non-ASCII-compatible XML
  (such as UTF-16) or reliably tell a short host name from other text; the digest also depends on `producer.version` and, in a `.tgz`,
  on the zlib build. An `--append-to-run` round carries the run's earlier trust forward when it has none of its
  own, records the lower of the two when it has both, and writes nothing when neither exists. If the first round had no trust, a later round's own
  trust is recorded as it is. A duplicate or dry run prints no receipt. `--check` stands alone
  and needs a path or none.
- **Trust label.** `--seal-trust lab|external` (default `external`) is recorded as `trust` in
  `bundle.json`. It is a claim: the receiving channel decides the level, and the lower of the
  two is recorded as `run.trust` on the run's verdict.
  - `--channel-trust ci|lab|external` is the trusted-operator flag for `--from-bundle` and the
    direct vllm/sendnn/benchmarks/tables ingests: whoever can run the ingest can assert a
    level, as they can already write the database. It is an error with `--offline`/`--upload`,
    `--validate-only`, `--check` and on the direct JUnit path.
  - A labelled bundle with no channel level is recorded as `external`; a bundle with neither
    a label nor a channel level records no `run.trust`, as before. A bundle can lower its
    trust, never raise it; `ci` is refused in a bundle.
  - Rejected: a `run.trust` key in the `props` or `run_props` of benchmark rows or table rows,
    in `--bundle-prop`, and in `--result-prop`. Accepted, because it never reaches the
    verdict: a JUnit `<property>` (it becomes a `test_case_runs` prop), a capability `sig`
    entry (part of the capability identity) and `tags` (tag values).
  - An `--append-to-run` round reads the run's earlier `run.trust` from
    `v_artifact_results_published`, so retracted rounds do not count. `artifact_results` is
    append-only, so no merge can drop an older verdict's trust.
- **Time zones.** A JUnit timestamp without a zone is read as UTC (a warning says so whenever
  a time is taken from such a file), whatever the sealing host's zone; the dashboard reads it
  the same way, so the sealing host's zone does not matter.
  For `--offline`, `--triggered-at`/`--ended-at` must carry a zone, and an end before the
  start is clamped to the start with a warning.
- **Compatibility.** `results --check` prints the schema versions, kinds and trust labels this
  ingest accepts. `results --check <bundle>` also says whether it can read that bundle (exit 2
  and a message naming the side to upgrade when not). A sealed bundle carries `producer`
  (kit name and version) for this. An ingest older than the kit refuses `trust` and `producer`
  as unknown keys: upgrade the connected side first.
- **Receipt.** `results --from-bundle` adds `receipt` to its report and prints it to stderr,
  `RCPT-XXXX-XXXX-XXXX-XXXX`, the first 16 hex digits of sha256(`<bundle sha256>` NUL
  `<upload_id>`), grouped. `upload_id` comes from `--bundle-prop upload_id=<id>` (empty
  otherwise), so the site can recompute it from the digest it sealed.

### The bundle

A folder, or a `.tgz` of one:

```
bundle.json        # bundle.schema.json
results/           # JUnit *.xml, (kind vllm) vLLM bench *.json, (kind sendnn) report_sendnn.txt, (kind benchmarks) *.json, or (kind tables) <table>.json; flat
attachments/...    # optional: logs, .cmd files; kept with the bundle, not ingested
```

The **minimal** bundle.json is the artifact and the tier, beside at least one results file:

```json
{"artifact_id": "<uuid>", "test_type": "regression"}
{"image": "<repo>@sha256:<digest>", "arch": "s390x", "test_type": "fvt"}
{"kind": "vllm", "artifact_id": "<uuid>"}
{"kind": "sendnn", "artifact_id": "<uuid>", "started_at": "2026-10-06T11:56:00Z"}
{"kind": "benchmarks", "artifact_id": "<uuid>", "test_type": "quality", "component": "spyre-inference"}
{"kind": "tables", "artifact_id": "<uuid>", "test_type": "regression", "component": "my-suite"}
```

Everything else is optional (`--offline` writes most of it):

| key | default when absent |
|---|---|
| `schema_version` | 1; a newer version is refused |
| `artifact_id`, `image` | at least one. The id is tried first, else the image on `arch` (lookup only). Both given: they must name the same artifact. Blank = absent |
| `arch`, `component` | the artifact's (`component` is a test_case_id input; vllm: `spyre-inference`) |
| `test_type` | required, except `perf` for `kind: vllm` and `kind: sendnn` |
| `run_key` | `manual:<uploader>:<bundle sha256>`: re-uploading the same content stays one run. `<JOB_NAME>#<BUILD_NUMBER>` (alias `jenkins_run_key`) gets the run_id a connected `v2Results` run of that build gets, and is accepted only from trusted jobs (`Spyre-Test/testing/`) |
| `files` | `[{path, sha256}]`. When present, every file must be listed and match; when absent, nothing is checked but the bundle sha256 is still recorded |
| `started_at`, `ended_at` | `--offline` reads the JUnit suite timestamps; otherwise unset |
| `kind`, `perf` | `junit`; for vllm, `{model, tensor_parallel, input_len, output_len, cards, head_sha, head_branch, state}` |
| `run_url`, `workflow`, `runner`, `env`, `notes`, `uploader`, `sealed_at`, `tag_family`, `tags` | unset (tags for Jenkins keys only) |

The bundle sha256 covers every file's path and content, bundle.json included. The sha256 values are written by the sealer into the bundle, so they catch accidental corruption, not tampering: anyone who edits the files can recompute them. Ingest refuses a
run_key that already has another run's or bundle's results. The verdict's `props` carry
`source=bundle`, `uploader` (the Artifactory account that uploaded it), `bundle_sha256` and
`bundle_url`; `bundle_url` is also the `run_url` when the bundle names none.

**vLLM bundles** hold the runner's `results/`: `<test_name>.json` from
`vllm bench latency|throughput|serve`, and `<test_name>.pytorch.json` when
`SAVE_TO_PYTORCH_BENCHMARK_FORMAT=1`. Keep the latter: the `latency` samples and the model name
come from it. The runner's host resource sampler also writes `<test_name>.host_resources.json`:
JSON lines of `{"test_name", "metric", "value"[, "model"]}`, e.g. `host_cpu_pct_total_mean` (%)
or `compile_host_mem_mb_peak` (MB). A bundle need not include it. The record's
`test_name` and `model` take precedence over the file name and the sibling
`.pytorch.json`.
- `test_name` is `<latency|throughput|serve>_<model>_tp<N>_in<N>_out<N>`, as in spyre-inference's
  `vllm-benchmarks/` configs. The mode and shapes are the benchmark's identity, and must agree
  with `perf` when it gives them. A concurrency sweep, `serving_<model>_c<N>_n<N>_..._len<N>_seqs<N>`,
  also keys `concurrency`, `num_prompts`, `max_model_len` and `max_num_seqs`.
- The rows are `benchmarks` + `benchmark_runs` (`report_kind=vllm`) and a `perf` / `performance`
  verdict, `perf.state` (default `passed`).
- `.cmd`/`.log` files in `--vllm-results-dir` go to `attachments/`.

**sendnn bundles** hold the perf suite's `report_sendnn.txt` (single-stack, or merged with
torch-spyre; the sendnn column is read). No CI leg runs the sendnn stack, so this is its only way in.
- Each `Op:` / `Granite Config:` section becomes a `benchmark_runs` row on backend `sendnn`, under the
  same benchmark_id torch-spyre's report.xml gives that op (`sendnn.py`), so the two compare directly.
- Rows carry `report_kind=perf-suite-sendnn-txt`, `source_file`, `platform` (arch) and `run_utc`
  (from `started_at`), with a `perf` / `performance` verdict on the artifact.

**benchmarks bundles** hold generic benchmark rows, for producers with no runner format of their
own: accuracy evals (lm-eval tasks, MTEB, RAG) and other harnesses. Each `results/*.json` is
`{"benchmarks": [{"name", "props", "backend", "measurements", "iterations", "run_props", "tags"}]}`.
- `name` and every `props` key are the benchmark's identity; `backend` (spyre, cpu, ...) is the
  axis two runs of one benchmark compare across, unhashed.
- `measurements` maps a metric to a number or a list of samples; `iterations` is the n behind a
  pre-averaged number (e.g. an eval's sample count).
- `test_type` is any benchmark tier — `perf`, `quality` (accuracy, kept apart from perf gates),
  `bench`, `bench-quality`, or an `fvt*`/`svt*` stage whose leg measures — and `component` names
  the suite's owner. Rows carry `report_kind=benchmarks` and `source_file`, with a
  `performance` verdict on the artifact **at the tier the bundle names**, so an SVT leg reporting
  TTFT and throughput reads as SVT performance instead of joining the generic `perf` class.
  Per-sample outputs belong in `attachments/`: the sealed bundle the verdict links (`bundle_url`)
  keeps them.
- Accuracy metrics (`exact_match`, `acc_norm`, `ndcg_at_10`, `spearman`, `rouge*`, ...) are
  higher-is-better in `benchmark_metric_policy`, advisory.

**tables bundles** hold one JSON file per results table, named after it: `results/test_case_runs.json`,
`benchmark_runs.json`, `capability_runs.json`, `artifact_results.json`, each `{"rows": [...]}`. Rows
carry the identity fields their table hashes (a test's `classname`/`name`, a benchmark's `name`/`props`),
never ids; the same writers a CI run uses derive the ids and fill `test_cases`, `benchmarks` and
`capabilities`. A benchmark row may list which `props` are identity (`"identity": []` keys it by name
alone). The formats, fields and examples for every table are in
[docs/table-formats.md](docs/table-formats.md); JSON Schemas are in [docs/schemas/](docs/schemas).

**An image no pipeline of ours built** (a partner's image, say) has no artifact to attach a
verdict to. `"create_artifact": {"component": "<owner>", "name": "<optional>"}` with `image` (by
digest) and `arch` records it as an `upstream` artifact keyed by its digest, when neither field
names a recorded one; `name` defaults to the image repository's last path segment.

### Air-gapped flow

1. **While connected**, from the artifact's dashboard page: pull the image **by digest**, and
   note its artifact id. Nothing after this step needs the network.
2. **Offline**, run the tests and write the bundle on the test host. pytest writes suite
   timestamps in local time, so `--offline` reads them there.
3. **Connected**, upload it.

```
# JUnit
pytest ... --junitxml=out/junit.xml
python -m spyre_clickhouse_ingest results --offline --out mybundle.tgz --xml-dir out \
    --artifact id:<artifact_id> --arch <arch> --trigger-type <tier>
# vLLM bench (spyre-inference's runner)
SAVE_TO_PYTORCH_BENCHMARK_FORMAT=1 python .github/scripts/run_vllm_benchmarks.py \
    --configs-dir vllm-benchmarks/benchmarks/spyre --results-dir out ...
python -m spyre_clickhouse_ingest results --offline --out mybundle.tgz --vllm-results-dir out \
    --artifact id:<artifact_id> --arch <arch> --perf head_sha=<spyre-inference sha>
# sendnn (spyre-perf-suite `run_benchmark.py --stacks sendnn` writes docs/report_sendnn.txt)
python -m spyre_clickhouse_ingest results --offline --out mybundle.tgz --kind sendnn \
    --sendnn-report docs/report_sendnn.txt --artifact id:<artifact_id> --arch <arch> \
    --triggered-at <ISO-8601 run time>
# Generic benchmark rows: an eval harness writes out/*.json as above
python -m spyre_clickhouse_ingest results --offline --out mybundle.tgz --benchmarks-dir out \
    --artifact id:<artifact_id> --arch <arch> --trigger-type quality --component spyre-inference
# Connected host
ARTIFACTORY_TOKEN=... python -m spyre_clickhouse_ingest results --upload mybundle.tgz --wait
```

`--upload` has no built-in location; take these from the relay's owner (spyre-frameworks,
`docs/v2-artifact-recording.md`) and set them as environment or flags:

| Setting | Flag | Meaning |
|---|---|---|
| `ARTIFACTORY_BASE_URL` | `--base-url` | `https://<host>/artifactory` |
| `ARTIFACTORY_V2_RESULTS_REPO` | `--repo` | the generic repository |
| `ARTIFACTORY_V2_RESULTS_ROOT` | `--root` | folder template with `{arch}` that holds `inbox/`, `processed/`, `rejected/` |

`--wait` polls until the relay has moved the bundle to `processed/` (prints `ingested`) or
`rejected/` (prints the reason). A host that is connected while it tests can do it in one step,
`results --offline --upload --wait ...`.

### Uploading by hand

The inbox is `<repo>/<root>/inbox/<key>/` on `<base-url>`, with the settings above and `{arch}`
filled in. `--upload` and `--validate-only` print the path under `<repo>`.
- `<key>` is the artifact_id, or `sha256-<digest>` for a bundle that names only an image.
- `<arch>` is `any` when the bundle names none.
- The bundle goes there as `<name>.tgz` (atomic: preferred), or as a folder `<name>/`.
- `<name>` is the run key with every character outside `A-Za-z0-9._-` replaced by `_`
  (`manual_<first 16 of the bundle sha256>` without one), then `-<test_type>`.

A **folder** counts as uploaded once `bundle.json` is in it, so upload that file last. With
`files[]`, the relay ingests the folder as soon as every listed file matches. Without it, the
relay ingests once the folder's listing is unchanged across two polls. A folder still incomplete
after 24 hours is rejected.

```
REPO=$ARTIFACTORY_V2_RESULTS_REPO
ART=$ARTIFACTORY_BASE_URL/$REPO
INBOX=<root, {arch} filled in>/inbox/<key>
curl -fsS -H "Authorization: Bearer $ARTIFACTORY_TOKEN" -T mybundle.tgz "$ART/$INBOX/<name>.tgz"
# a folder, bundle.json last
(cd mybundle && for f in $(find results attachments -type f 2>/dev/null) bundle.json; do
  curl -fsS -H "Authorization: Bearer $ARTIFACTORY_TOKEN" -T "$f" "$ART/$INBOX/<name>/$f"; done)
# JFrog CLI (these two forms are untested here): the .tgz, or the folder and then bundle.json
jf rt upload mybundle.tgz "$REPO/$INBOX/<name>.tgz"
(cd mybundle && jf rt upload --flat=false "results/*" "$REPO/$INBOX/<name>/" \
  && jf rt upload bundle.json "$REPO/$INBOX/<name>/")
```

Uploading needs deploy permission on that repository. The token is `--token`, else
`$ARTIFACTORY_TOKEN` (with `$ARTIFACTORY_USER`: basic auth), else `~/.netrc` for the host.
Within 15 minutes the relay moves the bundle to `v2-results/processed/<key>/...`, or to
`v2-results/rejected/<key>/...` with a `REJECTED.json` giving the reason.

`results --from-bundle` exits `0` ingested or duplicate, `1` failed (retried), `2` rejected,
`3` incomplete, and prints one JSON line on stdout. With `--dry-run` it runs every check on a
read-only connection and writes nothing.

### Retracted uploads and the HUD

A retracted dashboard upload leaves every v2 view, which reads `v_artifact_results_published`.
It does not leave the HUD projection (`schema/70`). Its rows stay in `oss_ci_benchmark_v3`, and in
`oss_ci_benchmark_v3_by_tag` when it was retracted after a 15-minute refresh appended them. Its
branch and commit stay in the metadata dropdowns too. The HUD reads these tables with PREWHERE, which
a view cannot serve, so they cannot be filtered by a view. The follow-up is torch-spyre#5446.

## Logins and hosts

`ClickHouse.connect()` returns a **writer** client by default. It refuses `CREATE`, `ALTER`,
`DROP`, `TRUNCATE`, `RENAME`, `EXCHANGE`, `ATTACH`, `DETACH`, `UNDROP`, `REPLACE`, `RESTORE`,
`SYSTEM RESTORE`, `GRANT` and `REVOKE`, after any leading comments (nested `/* */` included), before
they reach the server (`SchemaStatementOnWriter`); reads, inserts, `DELETE FROM` and
`INSERT ... SELECT` pass. This catches mistakes; the writer login's grants are the real boundary.
DDL (the applier, the sandbox tools, the ensure-table steps of the dispatch, model-ops and
hw-diagnostics ingests) uses `ClickHouse.connect(role="schema")`. `tests/test_logins.py` scans the
ingest code and `.github/scripts` for DDL sent on a writer.

| Variable | Used for |
|---|---|
| `CLICKHOUSE_USER` / `CLICKHOUSE_PASS` | the writer login (legacy host) |
| `CLICKHOUSE_SCHEMA_USER` / `CLICKHOUSE_SCHEMA_PASSWORD` | the schema login; unset falls back to the writer login with one warning |
| `CLICKHOUSE_V2_HOST` (`_PORT`, `_SECURE`) | an optional second endpoint for the v2 databases; port and TLS default to the legacy ones (the legacy `CLICKHOUSE_SECURE` is kept as is: only `0`, `false`, `no`; `CLICKHOUSE_V2_SECURE` accepts `0/false/no/off` in any case) |
| `CLICKHOUSE_V2_USER` / `CLICKHOUSE_V2_PASSWORD` | the writer login on the v2 host; unset uses the legacy writer pair |
| `CLICKHOUSE_V2_SCHEMA_USER` / `CLICKHOUSE_V2_SCHEMA_PASSWORD` | the schema login on the v2 host; unset tries the schema pair, then the v2 writer pair |
| `CH_V2_DATABASES` | comma list of the databases the v2 host serves (default `spyre_v2`); `CLICKHOUSE_DB_V2` is always included |
| `CH_REQUIRE_V2_HOST` | `1`: connecting with a v2 database configured but no `CLICKHOUSE_V2_HOST` is an error |

Half a user/password pair is an error. Without `CLICKHOUSE_V2_HOST` there is one host, as before.
With it, a connection whose database is a v2 database goes to the v2 host, and any other is a
`RoutedClient`: statements stay on the legacy host unless they name a v2 database (`db.table`,
`FROM db`, `USE db`, `merge(db, ...)`, `database = 'db'` or `LIKE`, a `{db:String}` or
`{x:Identifier}` parameter, or an insert's `database=`), ignoring comments and string literals.
Database names are matched case-sensitively, as ClickHouse does. A statement naming qualified
tables on both hosts raises `CrossHostStatement`, as does one that reads an unqualified table
beside a v2 one, a view or materialized-view target on the other host, or a v2 parameter in a
statement on legacy tables. An unqualified statement always goes to the legacy host, so v2 code
must keep qualifying its tables. Every v2 setting is checked by
`connect()`, so a bad one stops the process before it writes anything; the v2 client itself
opens on first use and, if it cannot, raises `V2Unavailable`, which the ingests catch as a v2
failure while the v1 rows still land. `CH_V2_DATABASES` may not name `CLICKHOUSE_DB` unless that
is also `CLICKHOUSE_DB_V2` (a v2-only process).

## Replicated clusters

`apply_schema --cluster <name>` (or `CLICKHOUSE_CLUSTER`, `CLICKHOUSE_KEEPER_PATH`) applies the
schema `ON CLUSTER` onto Replicated tables; see
[`schema/README.md`](schema/README.md#applying-on-a-replicated-cluster).

## Write resilience

`resilience.resilient_insert` sends rows in batches and survives a degraded cluster (a pod restart,
a Keeper blip, an `insert_quorum` that is briefly unmet). It is a building block with deliberately
small promises; `writes.py` wires it into the ingests (see "In the ingests" below).

What it promises:

- **Nothing is lost silently.** A batch it cannot land inside the call's deadline is parked as a
  file in the `Spool`. If the spool is full, cannot be written, or a batch may be stored and there
  is no spool, the call raises (`SpoolFull`, `WriteAmbiguous`, `WriteUnavailable`; all subclasses of
  `WriteFailed`) instead of dropping it. Each carries `.outcome`: rows `stored`, rows `spooled`,
  `ambiguous` batches, and `unwritten`, the batch numbers that are neither stored nor parked. A
  fatal error is re-raised as it is, with `.outcome` and `.maybe_stored` set.
- **A Replicated table with a deduplication window is exactly-once inside that window, for a
  resend of the same rows in the same batches.** Every batch is sent with an
  `insert_deduplication_token` derived from the table, the caller's `scope` and the content of the
  batch's rows in order (canonical JSON; a cell type with no stable encoding raises `TypeError`).
  Nothing else feeds it: not the batch's position in the call, not the process, not the hash seed.
  So a rerun under the same `scope`, `batch_rows` and rows resends the same tokens, and a second
  sender is harmless. Three limits follow. A rerun with a different `CH_WRITE_BATCH_ROWS` (or rows
  in another order, or one more row) cuts different batches and gets different tokens, so it
  doubles whatever the first run stored. Two loads that are meant to be separate but carry
  identical rows need different `scope`s (`new_scope()`), or the second is deduplicated away.
  Inside one call, identical batches are told apart by their occurrence.
- **Tokens only help where ClickHouse deduplicates.** That is a Replicated table whose
  `replicated_deduplication_window` is nonzero, inside the window (a block count; the `_seconds`
  window also applies). Pass `dedup_window=0` to `resilient_insert` for a table without one and it
  is treated like a plain table: no token is sent and a batch that may be stored is parked, never
  resent. `dedup_window(client, table, database, cache)` reads the setting from `system.tables`
  (`engine_full`, else the server's MergeTree default) once per table; `None` (unreadable or not
  passed) assumes a nonzero window. A non-Replicated table reads as 0.
- **A plain table never has a batch sent again by the retry loop once a send may have stored it.**
  It is parked with `"ambiguous": true` for a person. This holds inside one call only:
  `resilient_insert` does not look for an existing parked file, so rerunning a plain-table load
  with the same `scope` while a parked batch exists sends it again, and a process killed between
  a send and the park leaves no record. Do not rerun a plain-table load until its parked batches
  are dealt with.
- **A batch refused before any write is retried inside the call that made it**, and may drop to a
  lower quorum only for a table that allows it. Retries wait a random time (full jitter) up to a
  doubling ceiling. The deadline (`CH_WRITE_DEADLINE_S`) is one budget for the whole call, counted
  from its first failed attempt, not one per batch. `CH_WRITE_*` values that are not finite numbers
  in range (nan, inf, zero or negative waits, an absurd batch size) fall back to the default with
  one warning on stderr.
- **Error classes.** A code that proves nothing was written (quorum not met, read-only replica,
  too many parts, too many simultaneous queries) is retried; with a materialized view on the table
  all but the last are treated as ambiguous. A timeout, Keeper or network error, a memory limit, or
  a code this module has not seen is ambiguous: resent only under a token, else parked. Schema,
  syntax, parse, permission and constraint errors are fatal. A reply from a balancer (no
  ClickHouse error code on the HTTP error, or 408/429/5xx in its text) is ambiguous; this does not
  need `show_clickhouse_errors`, because the driver sets no `code` when the server did not answer.
  Code 164 is fatal when its text says the user is in readonly mode and a retry otherwise; with the
  text hidden it is retried until the deadline.

What it does not promise:

- No automatic replay. Parked batches stay until a person acts (`spool replay`, below, is run by
  hand and refuses a plain table).
- No exactly-once outside the dedup window (ClickHouse also evicts tokens by block count), and none
  on a plain table.
- `feeds_views` defaults to `True`: a table with a dependent materialized view can raise 242, 252,
  285 or 286 from the view's target after the source block landed, so on a plain table a first such
  error is held, not retried. Pass `feeds_views=False` to `resilient_insert` (the one place the knob
  lives) for a table with no dependent view. Replicated inserts also send
  `deduplicate_blocks_in_dependent_materialized_views=1` so a retry reaches a view target that
  missed the block (checked on single-node chdb 26.9; the view target needs its own dedup window,
  and Keeper-backed Replicated tables and servers older than 26.2, where the default is 0, are not
  verified).
- `async_insert` and `insert_quorum`: the server default is `async_insert=1` with
  `async_insert_deduplicate=0`. A deduplicating insert sends `async_insert_deduplicate=1` and
  `wait_for_async_insert=1`, and a Replicated insert sends `insert_quorum` when the policy has one;
  tests check that these settings are sent, not that a real cluster honours them for an
  asynchronous, quorum insert. Whether a retried async batch is deduplicated by token on a
  Keeper-backed cluster is not verified here.
- A probe (is this batch already stored?) needs a per-batch marker, such as a batch-id column. The
  sort keys of `test_case_runs`, `benchmark_runs` and `artifact_results` are not unique per batch,
  so counting rows by key would call a lost batch stored.

Handling parked batches by hand. The spool directory (`CH_WRITE_SPOOL`) is 0700 and its files are
0600 plain JSON: they hold row data.

```text
python -m spyre_clickhouse_ingest spool list         # token, table, row count, held?
python -m spyre_clickhouse_ingest spool list --fail-if-pending   # same; exit 75 if anything is parked
python -m spyre_clickhouse_ingest spool replay [TOKEN]   # resend under the original token
python -m spyre_clickhouse_ingest spool drop TOKEN   # TOKEN is [A-Za-z0-9._-], max 200
```

`replay` resends a batch only to a Replicated table with a nonzero dedup window, under the token it
was first sent with, so a batch that did land is a no-op; it drops the file once the batch is
stored and keeps it otherwise (one attempt per run). A `held` batch is also refused when it is
older than `CH_WRITE_REPLAY_MAX_AGE_S` (default 3600 s, the server's
`replicated_deduplication_window_seconds`), since the server may have evicted its token. A window
the login cannot read in `system.merge_tree_settings` (prod readers get 497 there) is read through
`getMergeTreeSetting()`, and only when that fails too is taken as 10000 blocks, the 26.3 server
default, with one warning. `test_case_runs`, `capability_runs` and `artifact_results`
are never replayed: their writers also skip repeated cases, replace older attempts and feed the
counters and the verdict, so re-run the ingest for that file instead.

**Replay first, then re-run; never replay after a re-run.** A re-run sends the same rows again
under new tokens, so replaying the parked batch afterwards would double them. The same holds for a
bench-reference write: its retry resumes the write, so drop its parked batches instead.

The JSON file flattens cells to text; replay turns top-level DateTime, Date, UUID and Decimal
columns (through `Nullable`/`LowCardinality`) back into those types from `system.columns` and
sends through the normal client. Naive datetimes are parked with the writer's UTC offset, so
replay stores the same instant on any host. A column that nests one of those types (Array, Map,
Tuple) or a String value, nested ones included, that the spool wrote from bytes (`b'...'`) is
refused and the file is kept.

The spool refuses a directory that is a symlink or owned by another user. The spool directory is `CH_WRITE_SPOOL`, else `$RUNNER_TEMP/ch-spool`; `Spool` itself takes a path. There is no `release`: with no automatic replay it would have nothing to release into.

### In the ingests

`CH_WRITE_RESILIENCE=auto` (the default; `off` disables it) sends `Table.insert`, the v2 copy of
`hw_failure_diagnostics` and `result_invalidations` through `resilient_insert` when the target's
engine is Replicated (one `system.tables` read per client and table, which also says whether a
materialized view reads the table). A plain table, a table the login cannot see and a failed
lookup keep the existing `insert_chunks` path, and the legacy v1 inserts never look: their
statements are the same as without this module. Every call gets its own token scope, so identical
rows written by two calls are never merged; the quorum never degrades. The CI workflows read
`vars.CH_WRITE_RESILIENCE`, `vars.CH_WRITE_STRICT` and `vars.CH_WRITE_DEADLINE_S` (default 120 s
there; 300 s in the library).

Each call retries up to `CH_WRITE_DEADLINE_S`. Once a call to a table has spent its deadline
(parked, or failed with no spool), later calls to that table in the process get one attempt each,
so an outage costs one deadline per table, not one per file; a table that keeps storing is not
slowed by one that fails. The next call to that table that stores its rows ends it, and so does
one more deadline passing; the state is shared by a process's threads under a lock. A
long-lived caller that writes in-process (a web server calling `dispatch.request`) holds the
request for up to one deadline: set `CH_WRITE_DEADLINE_S` low there (a few seconds) and
`CH_WRITE_RESILIENCE=off` in its environment to opt out; with no `CH_WRITE_SPOOL` it fails the
write instead of parking.

Rows that cannot land are parked in the spool and the insert raises `BatchParked`. The results
ingest then marks the file and withholds the artifact verdict of its run (the first terminal
verdict wins, and one built from the files that did land could be green); `--strict` fails on a
withheld verdict. After a clean run that parked rows, the CLI and the hw-diagnostics script
append a rows-free list of the parked tables to `$GITHUB_STEP_SUMMARY`, then:

- exit 0 with a `::warning` when the run also wrote the v1 rows (`--schema both`), since v1 is
  authoritative;
- exit 75 (EX_TEMPFAIL) for a v2-only run, or for any run when `CH_WRITE_STRICT=1`.

`relay` and `bench-verdicts` keep their own status: a park there is a failed write that their own
retry handles. Commands that do not catch `BatchParked` (`artifacts`, `ci-run-timings`, ...) end
with it, so the v2-artifact action reports a parked artifact row through its "not recorded" branch
(`strict` fails the step). The ingest composite actions upload `spool list` output as a
`ch-spool-manifest-*` artifact, never the spool itself, which holds full rows and dies with an
ephemeral runner: re-run the job, or set `CH_WRITE_SPOOL` to a persistent directory on a
self-hosted runner and `spool replay` there. A job's manifests list each parked batch once, and
an action whose own install failed only warns.

A re-run of a v2 test-results file converges at any attempt: it takes the replace path, whose
writer skips the cases already stored, so a file that parked or failed part way is finished.
Without `--run-attempt` a file that already holds as many rows as it has cases keeps its first
write (as before: nothing tells the runs apart); one with fewer is finished. With `--run-attempt` the new attempt is inserted before the old
one is deleted, so an insert that parks or fails leaves the previous attempt whole; artifact
verdicts follow the same order. Benchmark reports are still skipped once any of their rows are
stored, so a report of more than one batch that parks after its first batch is not finished by a
re-run. A run that stops between deleting
old rows and rebuilding `run_case_counters` still leaves the counters stale, as before.

## What is deliberately NOT here

- **v1 write paths whose TARGET TABLE differs per repo.** `hf_test_runs` vs `test_runs` cannot share
  a writer, so those stay per-repo until v1 is retired. Name divergence is the blocker, not the v1
  generation as such: `hw_failure_diagnostics` is the same table with the same columns in every repo,
  which is why its parse/ingest lives here despite being v1.
- **A dependency on `torch_spyre`.** Installing that to obtain a schema module would pull
  torch/numpy/ortools, and ortools has no ppc64le/s390x wheel — the ingest would break on p/z.

## Changing an identity function

Don't, without a migration. Every id ever written derives from these functions and the namespace
`cb0af9bf-2858-5eab-9211-f51190531bf3`. `tests/test_identity_golden.py` pins the contract with
golden values; if a change makes those fail, it invalidates historical rows.

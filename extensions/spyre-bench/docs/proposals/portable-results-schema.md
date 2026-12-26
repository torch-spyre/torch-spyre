# Proposal: a portable results schema for LLM serving benchmarks

**Status:** Draft, for review. The resolver, the two registries and the `run_mode` flip have since
landed in this repository; the dashboard branch (precondition 6) has not.
**Audience:** spyre-bench maintainers, spyre-dashboard maintainers, and any team uploading
benchmark results (vLLM, SGLang, llm-d/BR producers, custom wrappers)
**Scope:** the file a producing team writes, and what spyre-bench accepts. No store or table change.

## The constraint that governs every decision below

**One result store for every source.** Every producer — vLLM, SGLang, llm-d Benchmark Report
imports, op micro-benchmarks — lands in the existing `benchmarks` / `benchmark_runs` open prop maps.
No per-source or per-framework copies of the same benchmark data, and no new result-row shape.

Comparability comes from rows sharing one store, one identity and one set of canonical names, so
**canonicalisation happens in the resolver, at write time**. Rows stored under producer-specific
names would sit in the same table and still not compare, which is the failure this exists to
prevent. Where a read-side need appears later (units or definitions on the dashboard), a view over
the existing tables comes before any new table.

Everything that follows is authoring-side structure and resolver behaviour. None of it changes a
stored row's shape.

## The problem

A team measures `vllm bench serve`, wants the numbers on the dashboard, and needs dimensions
recorded that their harness never reports — `tensor_parallel`, `max_model_len`, the dataset, the
hardware configuration. Today those are **typed into the dashboard by hand, per upload**, from a
fixed set of form fields -- 15 value flags plus `--repeats` at the last count.

That does not scale, in two separate ways:

1. **Every new dimension is a code change in three places** — a flag in `convert_vllm.py`, a
   passthrough entry in the dashboard's `v2_uploads.py`, and a form field in `V2UploadsPage.jsx`.
   One team asks for `speculative_tokens`, the next for `kv_cache_dtype`, a third for
   `prefill_chunk_size`. The form grows without bound and every addition ships across two repos.
2. **Hand entry is the wrong place for machine facts.** The launch parameters are known exactly, by
   the script that launched the server. Retyping them into a browser is both labour and a silent
   correctness risk: a wrong `tensor_parallel` does not fail, it records the run under the wrong
   identity and quietly splits or merges a trend line. The form already says so, at length, which
   is a sign the design is wrong rather than that the warning needs to be louder.

And it is about to get worse, because the same conversation is starting with SGLang. The answer
cannot be "send us your format and we will add fields".

What teams already do is run native `vllm bench` and then post-process its JSON into a shape of
their own — because the native output does not carry the dimensions they care about. Today each
team's shape is different and lands on us as a request for new fields. **The fix is to give that
post-processed file a declared schema**, so the shape is agreed once and the conversion stays where
it already is.

## What already works, and must not change

The destination needs nothing new. The generic `benchmarks` results shape — the one `convert-vllm`
already emits — carries `props` and `run_props` as **open dictionaries**, and the ingest keys a
benchmark over *every* prop it carries:

- `props` are identity. `generic_entries` hashes `sorted(props)`, so adding a key is not a schema
  change; two rows differing in any prop are two benchmarks.
- `run_props` are run context. They land on the run row and are never hashed, so they describe a
  run without splitting a series.
- `measurements` is a metric's **samples** (an array), and the writer extends those arrays and sums
  `iterations` for rows of one identity.

So the open-ended target already exists. **The gap is entirely on the input side**: there is no
declared, self-describing file a team can hand us, so the dimensions arrive through a form instead.

### Why this cannot be solved by extending the existing `serve` profile

The fixed-key profiles (`serve`, `serve-sweep` in `engine.ID_PROFILES`, `BENCH_ID_KEYS` /
`SWEEP_ID_KEYS` in the ingest) are **positional**, and the ingest says so explicitly:

> A separate tuple, not appended to `BENCH_ID_KEYS`: every key emits into the hash even when
> absent, so appending would re-key every existing vLLM benchmark.

Adding `kv_cache_dtype` to the `serve` profile would change the `benchmark_id` of every serving
benchmark ever recorded, orphaning all history. Those profiles are therefore **closed by design**
and are not where new dimensions go.

The `generic` profile has no fixed list — "the keys are the sorted prop names the block gives" —
and is the only extensible identity model we have. **This proposal standardises on `generic`.**

## Prior art

### llm-d Benchmark Report (BR) v0.2 — the closest thing that exists

BR solves the same problem, and reports exist for `guidellm`, `inferencemax`, `inference-perf`,
`vllm-benchmark` and others — produced, per its
[README](https://github.com/llm-d/llm-d-benchmark/blob/main/benchmark-report/README.md), by the
llm-d-benchmark harness or its converter from those tools' **native** output, not emitted by the
tools themselves. That qualifies the interop claim below: "no team-written post-process" holds only
once that converter has run.

BR has a header shared by every artifact kind (`kind`, `version`, `run`, `producer`,
`derived_from`); a `scenario.stack[]` whose components split into `metadata`, `standardized`
(vendor-neutral `kind`, `tool`, `role`, `replicas`, `model.name`,
`accelerator{model,count,parallelism}`) and `native` (the tool's own `args` and `envars`); metrics
as `Statistics` objects with a validated `units` string; `run.eid` grouping the **stages** of one
run; a `validate()` returning rule-based issues; and a published JSON Schema beside its Pydantic
models.

**Four things worth taking from it**, all adopted below: a typed system and load description
rather than one flat bag; a `native` block so raw harness flags are kept without being
promoted to identity just to survive; units on every metric rather than inside the name
(`mean_ttft_ms`); and a published schema plus validation rules that a non-Python producer can check
against.

**Why we do not simply adopt it.** These are gaps against this proposal's goals, read from its
README — not a claim that BR could not be extended:

- **No identity or comparability model.** BR describes no rule for which fields make two runs the
  same benchmark. For trend lines that is the hard part, and it is exactly what the `props` /
  `run_props` rule supplies. BR is a record format; this is also a keying scheme.
- **A fixed schema, so a new axis is a schema change.** A team's `kv_cache_dtype` or a
  speculative-decoding setting either waits for a schema revision or goes into `native`, where it
  cannot be keyed or compared. The open map plus a registry is better for precisely the problem that
  started this.
- **Additive-only minor versions make mistakes permanent** — a wrong unit survives until a new minor
  line. Per-name stability levels let an early name be corrected without a version break.
- **Stack-centric**, so op/kernel micro-benchmarks, training and accuracy evals are not obviously
  covered.
- **Per-stage reports instead of folded repeats**: a repeat is a separate report, and there is no
  field that groups one benchmark's repeats -- `run.eid` groups the *stages* of a single run, so
  folding on it would merge a prefill stage with a decode one. `fold` keeps one file
  self-describing and therefore easier to upload.
- **No alias mechanism** — nothing maps `tp` / `tp_size` to `tensor_parallel`, so every converter
  hard-codes its own.

**Conclusion: a hybrid.** Take BR's record structure and units; keep the identity rule, the open map
and the registry. Treat BR as an input and output format (see the interop section), not a rival.

### What the wider ecosystem contributes

| Ecosystem | Borrowed here |
|---|---|
| [OTel GenAI semconv](https://github.com/open-telemetry/semantic-conventions-genai) | metric names with fixed units and written definitions; stability levels, renames only through schema files. Its GenAI metrics are still *Development*, so cited, not depended on |
| [NVIDIA AIPerf](https://docs.nvidia.com/aiperf/v0.15.0/reference/json-export-schema) | `schema_version` with a documented bump policy; authoritative per-metric `unit`; `count`/`sum` beside the percentiles; redacted `cli_command`; invalid-run reasons |
| [MLPerf Endpoints](https://docs.mlcommons.org/endpoints-submission-docs/understand/what-is-mlperf-endpoints) | removing semantic drift by definition: fixed percentile, fixed reference tokenizer, `concurrency` defined as target in-flight queries |
| [MLPerf system JSON](https://docs.mlcommons.org/inference/system-info) | a flat, typed hardware description with stable field names |
| [PyTorch OSS benchmark DB](https://github.com/pytorch/pytorch/wiki/PyTorch-OSS-benchmark-infra) | one minimal core across training, inference and micro-benchmarks; immutable results |
| [inference-perf comparability](https://raw.githubusercontent.com/kubernetes-sigs/inference-perf/main/docs/comparability.md) | that tool defaults "compare three different workloads", and closed- and open-loop load "are not comparable at any rate" |
| [GuideLLM](https://raw.githubusercontent.com/vllm-project/guidellm/main/docs/guides/outputs.md) | metrics split by successful, incomplete and errored requests |
| [vllm-ascend proposal](https://github.com/vllm-project/vllm-ascend/issues/24594) | baselines compared only on matching hardware, image, model revision and config |
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/result_schema.py) | per-task version, `higher_is_better`, stderr beside each score |
| [HF optimum-benchmark](https://huggingface.co/datasets/optimum-benchmark/cpu) | a structured environment block with library versions and commits |

The cross-cutting patterns worth stating once: standardised fields **plus** a native escape hatch;
metric names and units standardised, not only dimensions; **matching names do not give matching
semantics**; a typed hardware description; percentiles stored precomputed and never averaged; and
validity and provenance recorded explicitly.

## Proposal

One portable envelope, with open prop dictionaries and no per-dimension code anywhere.

### Agreed before review

**Producing teams emit the spyre-bench format.** That is the expectation, not a preference: a team
that post-processes native harness output writes `BenchmarkResults`, and spyre-bench does not grow a
reader per team shape.

**The converter is the fallback, and it produces the same format.** At most, `convert-vllm` converts
a raw harness file into `BenchmarkResults` for a team that cannot or will not do it themselves. It
is a convenience, not the route teams are expected to depend on, and it has no separate output shape
of its own.

### The workflow this is designed for

Nothing changes about how a team runs a benchmark. They run **native** `vllm bench` (or
`sglang.benchmark.server_traffic`), get its JSON, and then post-process it into their own shape — which is what
they already do today, because the native output does not carry the dimensions they care about.

**This proposal is a schema for that post-processed file.** Instead of each team inventing a shape
and then asking us to add fields for it, they write to one declared schema, and spyre-bench ingests
anything that complies:

```text
                        ┌─ a team's own post-process ────────┐
native vllm bench JSON ─┤                                    ├─> BenchmarkResults ─> spyre-bench ─> store
(or sglang, or any)     └─ convert-vllm + ResultsAdapter ────┘      (one format)
                           (fallback, same output format)
```

No change to vLLM, to SGLang, or to how either is invoked. The schema is the interface; the
conversion step is where it already happens. Both routes end at **one** format, so there is a single
shape to validate, a single resolver into ingest rows, and nothing downstream that has to know which
route a file took.

### What a team uploads

**`BenchmarkResults`.** That is the only file a producing team ever writes or attaches. spyre-bench
resolves it — merging `defaults` into each case, deriving each `name`, folding repeats — into the
generic `benchmarks` rows the ingest already takes.

```text
BenchmarkResults  ──spyre-bench resolves──>  {"benchmarks": [...]}  ──>  seal  ──>  upload
(what a team writes)                         (internal intermediate)
```

The rows in `portable-results-schema/examples/resolved/` are what `spyre-bench resolve-results`
actually emits for the envelope beside each of them, regenerated from it rather than written by
hand, and `tests/test_resolve_results.py` pins each pair. They are kept here **for review only**, so
the correspondence can be checked. A team neither writes nor uploads one.

Resolution belongs in spyre-bench rather than in each team's script, for two reasons that matter:

- **Name derivation must be one implementation.** If every team derives its own names, they drift
  from the props they are supposed to describe, and the guarantee that a name cannot contradict its
  props is lost.
- **`run.repeat_count` must not be self-reported.** It is trustworthy only because the resolver
  counts the cases that folded; this is why the schema forbids `run.*` in an authored file.

#### The CLI path resolves the envelope; the dashboard still does not

Worth stating plainly, because what is left is now one work item rather than two:

- The ingest's `offline.benchmark_entries` requires a top-level `{"benchmarks": [...]}` list and
  **refuses** a `BenchmarkResults` file outright. That refusal stays, and is why the resolver is a
  pre-pass: `spyre-bench resolve-results` runs before the ingest sees anything, so what reaches
  `benchmark_entries` is already generic rows.
- The dashboard's `_json_kind` sniffer tests for `kind == "Result"` with a `bench/` apiVersion, then
  for a `benchmarks` list. An envelope matches neither, so it falls through to the `vllm` default
  and `check_vllm` then refuses it with a misleading error.

So the resolver exists and the remaining gap is one `_json_kind` branch that recognises
`kind: BenchmarkResults`. Until it lands, what a dashboard upload has to carry is the resolved form,
which `spyre-bench resolve-results --out` writes. The full list, with the call sites named, is under
"Preconditions" below; that remaining item is in another repository.

### Who performs the conversion is a deployment choice, not a schema one

The same file is the target in all three cases, so this can be decided per team and changed later:

| Who converts | When it fits |
|---|---|
| **The team**, in their post-processing script | **the expectation.** They already post-process; this is the default |
| **`spyre-bench convert-vllm`** | fallback, for a team that cannot — emits the same `BenchmarkResults` |
| **The upload path** (dashboard or CLI) | a one-off upload with no tooling on the producing side |

Three pieces:

| Piece | Who writes it | Status |
|---|---|---|
| **A. `BenchmarkResults` envelope** | the team's post-process step | **the contract.** One declared shape, vLLM and SGLang alike |
| **B. `RunMetadata` sidecar** | the launch script, beside raw output | **optional.** Only for teams handing us raw files; drop it if nobody asks |
| **C. `ResultsAdapter` profile** | spyre-bench maintainers, once per harness | how the fallback converter reads a shape we have not seen |

Only (A) has to be agreed now. (B) and (C) exist to serve the fallback route and can be settled
later, or dropped if every team produces the format.

### A. The `BenchmarkResults` envelope

Versioned as an authored kind, like every other spyre-bench resource, so it gets a generated JSON
Schema and validation from the machinery that already exists (`spyre-bench gen-schemas`).

```json
{
  "apiVersion": "bench/v1alpha1",
  "kind": "BenchmarkResults",
  "registry_version": "2026.12",
  "producer": { "tool": "vllm", "tool_version": "0.11.0", "command": "vllm bench serve --max-concurrency 5" },
  "defaults": {
    "run_mode": "serve",
    "system": {
      "model": { "name": "unsloth/gpt-oss-20b-BF16", "revision": "a1b2c3d" },
      "accelerator": { "vendor": "ibm", "model": "spyre", "count": 4, "memory_gib": 128 },
      "parallelism": { "tensor": 4, "pipeline": 1, "expert": 1 },
      "engine": "vllm",
      "attention_backend": "flash",
      "role": "aggregate",
      "machine_config": "spyre-4card",
      "quantization": "w8a8",
      "kv_cache_dtype": "fp8",
      "max_model_len": 32768,
      "max_num_seqs": 32
    },
    "load": {
      "model_type": "closed_loop",
      "dataset": "trace-aiops",
      "input_len": 200,
      "token_count_source": "server",
      "warmup_included": 0
    },
    "native": {
      "vllm": { "--enable-chunked-prefill": "true", "--scheduling-policy": "fcfs" }
    },
    "run_props": {
      "arch": "s390x",
      "machine": "spyre-node7",
      "image": "quay.io/…@sha256:9f8e…",
      "ci_run_url": "https://…/runs/13749",
      "seed": 1234
    }
  },
  "fold": "samples",
  "cases": [
    {
      "load": { "concurrency": 5, "num_prompts": 200 },
      "measurements": {
        "request_throughput": [0.6075],
        "output_throughput": [39.485],
        "mean_ttft_ms": [379.49],
        "mean_itl_ms": [120.67]
      },
      "iterations": 200
    },
    {
      "load": { "concurrency": 16, "num_prompts": 200 },
      "measurements": { "request_throughput": [1.81], "mean_ttft_ms": [812.0] },
      "iterations": 200
    }
  ]
}
```

#### `system`, `load` and `native` are authoring-side grouping only

Taken from BR, with one difference that matters: **the resolver flattens them back to the same open
`props` / `run_props` maps, and canonicalises each path to the flat prop name the store already
hashes.**

```text
authored                            stored prop
system.model.name                -> model
system.parallelism.tensor        -> tensor_parallel
system.accelerator.count         -> accelerator_count      (new: no prior spelling existed)
load.concurrency                 -> concurrency
load.model_type                  -> load_model_type        (new)
```

**The dotted path is never the stored name**, and this is not a detail. Storing
`system.parallelism.tensor` instead of `tensor_parallel` changes the prop set, and therefore the
`benchmark_id`, of every serving benchmark ever recorded. Measured on the row in the store:

| Stored prop names | `benchmark_id` |
|---|---|
| flat (`tensor_parallel`, `model`, `concurrency`, …) | `a8cd9900-4e75-53a7-8efa-9a928f43b46f` |
| dotted (`system.parallelism.tensor`, …) | `32a001e0-9701-5e79-a889-293eed0b95f7` |

So in the registry **the canonical name is the flat one** and the grouped path is an alias: the grouping is a convenience for whoever
reads or writes the file, and the stored row shape, the identity hash and the tables are exactly as
they are today. `examples/vllm-serve-single.json` is now authored in grouped form and still resolves
to `a8cd9900-…`, which is the check that this holds.

Dimensions with **no** prior spelling (`accelerator_count`, `load_model_type`, `token_count_source`,
`warmup_included`) are genuinely new props, so adding them to an existing benchmark re-keys it in the
ordinary way — see the re-keying section. That is a reason to state them from a benchmark's first
upload, not a reason to spell them differently.

`native` resolves into `run_props` under `native.<tool>.<flag>`, never into identity: raw harness
flags are kept without being promoted to keys just to survive, which is the BR idea worth having.
Those keys are the only dotted ones that reach the store, and they are context, so nothing hashes
them.

A flat `props` block remains accepted for a producer that prefers it, and `props` and the grouped
blocks may not both name the same dimension.

#### Name derivation is registry-driven, for the same reason

`case_name` looks up a hard-coded list of prop spellings, so a resolver that handed it anything but
the canonical flat names would find none of them and emit a bare `serving_<model>` for every case of
a sweep — distinct identities with identical names, colliding on fan-out and describing nothing.
Canonicalising to the flat names fixes it by itself, but the name should not depend on a hard-coded
list either, so each dimension carries `name_token`, `name_token_style` and `name_order` and the
resolver builds the name from those. The registry then owns the name as well as the spelling, and
the format is reproduced exactly —
`serve_gpt-oss-20b-bf16_ds-trace-db2-32k_mc-spyre-4card_tp4_c5_n200_len32768_seqs32_in200` — so no
name changes for anyone.

#### Merge, naming and identity details the resolver must pin down

- **`defaults` merge is deep, per dotted leaf.** The examples split `load` between `defaults` and
  the case, so a shallow merge would drop `dataset` and `input_len` and re-key every row. The merge
  happens after flattening: leaf keys override leaf keys.
- **The derived name is itself a hash input, so it is part of identity.**
  `BenchmarkId.derive(component, name, tags, disc, disc_keys)` takes the name, so changing it changes
  the benchmark. Measured on the row in the store, with the props held constant throughout:

  Both perturbations below are stated exactly, so they can be reproduced: the digest appended is
  `_a1b2`, and the reorder moves the `tp4` token ahead of `ds-trace-db2-32k` and `mc-spyre-4card`.
  The props are `examples/resolved/vllm-serve-single.json`'s throughout.

  ```text
  serve_…_tp4_c5_n200_len32768_seqs32_in200      a8cd9900-4e75-53a7-8efa-9a928f43b46f
  …with the 4-char digest `_a1b2` appended       4c6c0fb9-0f46-5683-b188-fdf0a37c8b55
  …with `tp4` moved ahead of `ds-` and `mc-`     bb75661b-85d4-518b-a3e0-d15d70dbabf7
  ```

  Three consequences this proposal has to honour:

  1. **`name_token` and `name_order` freeze when the registry is published.** Re-ordering a token or
     changing a slug rule silently re-keys every benchmark carrying it.
  2. **A case-level `name` override changes the id.** It is not cosmetic.
  3. **A collision digest must never reach the stored name.** Two benchmarks *can* derive one name —
     `vllm-serve-full.json` (20 props) and `vllm-serve-sweep.json` (13 props) do, because only ten
     dimensions carry a token — so directory output disambiguates the **filename** only. The ids
     already differ, because the props do.

- **`component` is a hash input and the envelope never names it.** It comes from the bundle
  (`--component`), not the results file, which is why an id quoted here is only reproducible against
  the component it was derived under. If a producer should be able to state it, that is a new
  top-level field and needs deciding.
- **An unregistered grouped path cannot be canonicalised.** `system.foo` has no flat name, so it
  warns and is stored under its dotted path, and fails under `--strict`. That is the one case where
  a dotted key reaches `props`.

#### `run_mode` is the benchmark kind, and it decides what is required

Promoted from "a prop that happens to exist" to the discriminator, and **the enum is the one
`core/metric-context.yaml` already declares** — that file is the authority and this registry extends
it rather than replacing it:

```text
serve  throughput  latency  prefill_only  decode_only  generate  op_benchmark
```

`throughput` is used by a shipped suite, and `generate`, `decode_only`, `prefill_only` and
`op_benchmark` are live stored values; all of them stay exactly as they are. An earlier draft of
this proposal invented `offline_throughput`, `kernel`, `training` and `accuracy`, which would have
rejected or renamed existing kinds — those are now input aliases onto the declared values
(`offline_throughput` → `throughput`, `kernel` → `op_benchmark`) rather than new kinds.

`serving` is likewise accepted as input and written as `serve`. Every rewrite is write-time: rows
already recorded under any of these values keep their id and history untouched.

**Both write routes must change together, in the resolver's release.** `convert_vllm`'s default now
writes `serve` (`RUN_MODE_OF_SCHEMA`), flipped in the resolver's own change for exactly that reason;
the dashboard's run-mode select still defaults to "Detected from the file", which takes that path,
so it follows only once the dashboard picks the change up. Until both write `serve`, the converter
and an envelope produce different values for the same run — and the divergence is doubled, because
`run_mode` is both a hashed prop **and** the first token of the derived name, which is itself a hash
input. Two ids, one configuration. One line in each, and a precondition of this proposal rather than
a follow-up — items 3 and 6 under "Preconditions", where the second line turns out to live in
another repository.

Required dimensions are declared per kind, **and the schema enforces them** so prose and schema
cannot drift. For `serve`: `system.model`, `load.model_type`, `load.token_count_source` and
`load.warmup_included`. The three `load` fields each carry a registry default, so stating them adds
no prop and cannot change an id — which is exactly why they can be required without breaking
anything, and `examples/vllm-serve-single.json` still resolves onto
`a8cd9900-4e75-53a7-8efa-9a928f43b46f` with all three declared.

`system.accelerator.{model,count}` stays **recommended, not required**. That is a decision, not an
omission, and it was taken by counting rather than by taste: of the seven `BenchmarkResults`
examples in this folder only `vllm-serve-full.json` and `llm-d-br-imported.json` carry an
accelerator at all. Neither `accelerator` nor `accelerator_count` has a registry default, so
omit-if-default cannot absorb them the way it absorbs the three `load` fields — requiring them would
add **two** props to `vllm-serve-single.json`, `vllm-serve-repeats-existing.json` and
`vllm-serve-legacy-run-mode.json`, the three examples whose whole purpose is landing on
`a8cd9900-4e75-53a7-8efa-9a928f43b46f`, the id already in the store. **"Required" and "ids do not
change" cannot both hold for a field with no default.** The three `load` fields can be required
only because they have one.

So the escalation is the same one unknown names get: the resolver **warns** when a `serve` file
omits the accelerator, and **refuses under `--strict`**. CI uploads run strict, so a new benchmark
states it from its first upload; an existing one gains it only as a deliberate re-key.

The reviewer's objection to this is correct, and is accepted rather than argued away: a producer
that states the accelerator and one that omits it **do** resolve to different `benchmark_id`s, so
two teams measuring the same deployment can land on two series. That is the price of not re-keying
every `serve` benchmark already recorded, and the warning is what makes the split visible instead of
silent. The way out of it is item 1 of "what to do about it" below — state every dimension from a
benchmark's first upload, whether or not it varies yet — not a required field that rewrites history.

The flat `props` form is **no longer exempt** from the per-kind contract. For a flat-form `serve`
file the schema requires `props.model`, `props.load_model_type`, `props.token_count_source` and
`props.warmup_included`, under their flat canonical names, exactly as the grouped form requires
their dotted spellings. Enforcing it costs nothing, which is why it is worth doing: all three load
fields are omit-if-default, so stating them adds no resolved prop and changes no id.
`examples/vllm-serve-sweep.json` gained the three fields and
`examples/resolved/vllm-serve-sweep.json` carries none of them: each matches the registry default, so
omit-if-default drops all three and the resolved props, the derived name and the id are the ones
from before the fields were stated — that is the check. An
exempt flat form would have become the way to avoid thinking about the semantics, which is the
opposite of what the contract is for.

#### Semantics, not just dimensions

Two runs can agree on every dimension above and still not be comparable, so three fields are
**required** for serving rather than optional:

- **`load.model_type`** — `closed_loop` (a fixed number of in-flight requests) or `open_loop`
  (a target arrival rate). inference-perf's own comparability note says these "are not comparable at
  any rate", and `concurrency` means something different in each.
- **`load.token_count_source`** — `server` or `client_retokenized`. A client that re-tokenises
  reports different token counts for the same run, so every per-token metric shifts.
- **`load.warmup_included`** — whether the measured window includes warmup. A cold first request
  moves TTFT percentiles far more than most of the dimensions that *are* identity.

All three are identity: a run differing in any of them is not the same measurement.

**But requiring them must not re-key what already exists**, and plainly "required" and "ids do not
change" cannot both hold if stating a field adds a prop. The rule that reconciles them is
**omit-if-default**: the registry declares a default per dimension, and a value equal to that default
is **not written as a prop at all**.

| Dimension | Default | Effect of stating it |
|---|---|---|
| `load.model_type` | `closed_loop` | none — the value every existing serving run already had |
| `load.token_count_source` | `server` | none |
| `load.warmup_included` | `0` | none |
| `system.parallelism.{pipeline,expert,data}` | `1` | none |

So a file is *required* to state them — the producer is made to think about it — and a run that
matches the default keys exactly as before. Only a run that genuinely **differs** (`open_loop`,
`client_retokenized`, warmup included) gains the prop, and that run is precisely the one that is not
comparable with the series. The same rule removes the other re-keying trap: a dimension written as
`1` in one file and omitted in another no longer splits a series.

`system.accelerator.{model,count}` has no default to omit against, which is why it is warned about
rather than required (above); adding it to an existing benchmark re-keys that benchmark in the
ordinary way.

The design decisions worth arguing about:

**`defaults` merged into every case is what removes the manual entry.** A sweep over eight
concurrencies declares the model, the launch parameters, the dataset and the machine **once**; each
case carries only what varies. A case key overrides a default key. This is the whole point: the
shared facts are stated once, by the thing that knows them, and the per-case facts come from the
harness.

**`props` and `run_props` are open maps of string → string | number.** Adding a dimension is a key
in a file. No flag, no form field, no release. Bools are not accepted (the ingest refuses them) —
write `1`/`0` or `"true"`/`"false"` and decide which you mean.

**`name` is derived, not authored** (override with `name` on the case). A derived name cannot claim
a dimension the props lack, or omit one they carry; an authored name drifts from the props the
moment a sweep reuses it, and a name is not identity anyway — the props are. Derivation is today's
rule: `{run_mode}_{model}[_ds-…][_mc-…][_tp…][_c…][_n…][_len…][_seqs…][_in…][_out…]`.

**Repeats are identity, not an index.** Two cases that resolve to the same props *are* the same
benchmark measured twice; the file does not need a repeat field. `fold: mean | samples | separate`
on the envelope says what to do with them, **defaulting to `samples`** for the reason set out below.

A producer therefore never writes the repeat count: `run.*` is rejected by the schema, and
`run_props["run.repeat_count"]` appears only on the **emitted** row, derived from how many cases
folded. A file cannot claim three repeats while carrying one. See
`portable-results-schema/examples/resolved/` for the authored-versus-emitted pair.

**The default is `fold: samples`.** A serving run reports `std_*`,
`p99_*` and `p100_*` alongside the means, and the mean of three runs' `std_ttft_ms` is **not** the
standard deviation of the pooled 600 requests, nor is the mean of three p99s the p99 of the pooled
set. Applying the arithmetic uniformly and warning about it is not good enough:
**percentiles are stored precomputed and never averaged**, which is the settled practice everywhere
this was compared against.

So `samples` is the default. It keeps every repeat's value in the metric's array — which is what the
array is *for*, being documented as a metric's samples — and lets the store aggregate. The headline
number a reader sees is unchanged, because the store means a multi-sample metric for display; the
spread survives; and no statistic is silently redefined.

`mean` remains available, for a producer that has already aggregated and cannot do better. Two
further ways to keep the arithmetic recoverable, both optional:

- emit `count` and `sum` as ordinary metric names, so a true pooled mean can be recomputed later;
- point at the raw per-request artifact with a `run_props` key, for anyone who needs the
  distribution.

No histogram storage is proposed: that would need a new row shape, which the governing constraint
rules out.

**`fold: separate` keeps the repeats apart, and must do it the way the native path already does.**
One `insert_benchmarks` call per repeat group, with the index carried as the `run.repeat` run prop
(`REPEAT_PROP` in `spyre_clickhouse_ingest/vllm.py:104`, applied over the grouped entries at
`vllm.py:553-580`). The index rides on the **entry**, never in `props` or `disc`, and
`bench_entries` states why (`vllm.py:477-478`):

> `repeat` rides on the entry, never in `props`/`disc`: disc_keys is positional, so adding a
> key there would re-key every vLLM benchmark already stored.

A resolver that put the index anywhere else would either re-key every stored vLLM benchmark or
collapse a benchmark's repeats into one row, so `separate` is not a new mechanism — it is the
existing one, reached from the envelope.

One consequence is worth stating, because it is the one place the resolver's own safety check has to
bend. A benchmark resolved twice is otherwise refused, rather than left for the writer to merge
silently with its samples concatenated — but under `separate` the rows of one benchmark *do* share a
`benchmark_id`, on purpose, and are told apart only by `run.repeat`. So the duplicate check runs per
`run.repeat` cohort: two rows with the same identity and the same repeat index are still a mistake,
two rows with the same identity and different indices are the fold working.

**And here is what `samples` costs on the read side**, which this section previously did not say.
The repeat-aware view `v_bench_results`
(`extensions/clickhouse-ingest/schema/84-bench-views.sql:66-95`) collapses to one row per
`(run, benchmark, repeat, metric)` and then derives `n_repeats` as `count()` and `cv_pct` as
`stddevSamp(v) / abs(avg(v)) * 100` over those groups. A `samples`-folded benchmark **inserts once**,
so that view reports `n_repeats = 1` and `cv_pct = NULL` however many repeats went into it, and
whatever `run.repeat_count` says: the spread survives only inside the `samples` array, which no
shipped view reads. So `samples` is right about the statistics and silent about the spread column,
and `separate` is the only fold that populates `cv_pct`. Which of the two a team wants is a real
choice between a correct percentile and a visible variance, not a default to be hidden — and
closing it properly is the same read-side view named under "Known gaps".

**Note this differs from `convert-vllm --repeats`, which defaults to `mean` and has shipped.** The
two defaults should converge on `samples`; doing so changes the content of rows that command writes,
so it is called out as review question 7 rather than assumed.

#### What a team's post-process actually has to do

Deliberately small, because this is the step every producing team owns. From a native
`vllm bench serve --output-json` file:

| Native field | Goes to | Note |
|---|---|---|
| `request_throughput`, `output_throughput`, `total_token_throughput` | `cases[].measurements` | one sample each |
| `mean_*_ms`, `median_*_ms`, `std_*_ms`, `p*_*_ms` | `cases[].measurements` | keep whatever the run measured |
| `completed` | `cases[].iterations` | the n behind the aggregates |
| `model_id` | `defaults.props.model` | |
| `max_concurrency`, `num_prompts` | `cases[].props` | the dimensions that vary across a sweep |
| `input_lens`, `output_lens`, `ttfts`, `itls`, `generated_texts`, `errors` | **dropped** | raw per-request arrays are never measurements |
| `date`, `duration`, `endpoint_type`, `label`, `tokenizer_id` | dropped, or `run_props` if wanted | not identity |
| anything the team knows and vLLM does not | `defaults.props` / `defaults.run_props` | the point of the exercise |

In other words: lift the scalars into `measurements`, put the sweep's varying dimensions on the
case, put everything the team knows about the server and the environment in `defaults`, and drop the
sample arrays. A reference implementation of this is a short script, and spyre-bench can ship one as
an example so each team is not writing it from scratch.

### B. The `RunMetadata` sidecar

For teams who will not change their harness: drop one file beside the raw output. It is the
`defaults` block of (A) and nothing else.

```json
{
  "apiVersion": "bench/v1alpha1",
  "kind": "RunMetadata",
  "defaults": {
    "backend": "spyre",
    "props": { "tensor_parallel": 4, "max_model_len": 32768, "dataset": "trace-aiops" },
    "run_props": { "arch": "s390x", "machine": "spyre-node7" }
  }
}
```

The launch script writes it once, next to `bench_all_seq_c5.json`. Upload both, and the typed form
fields are never touched.

#### Noted, but not recommended: vLLM's own `--metadata`

Recorded because reviewers will find it and ask. **It is not the proposal**, because it requires
every team to change how they invoke the bench, and the premise here is that they keep running
native `vllm bench` exactly as they do now.

`vllm bench serve` has an arbitrary key-value escape hatch into its own output. `--metadata
KEY=VALUE` writes each pair straight into the top level of the result JSON — the help text's own
example is `--metadata version=0.3.3 tp=1`:

```python
# vllm/benchmarks/serve.py
if args.metadata:
    for item in args.metadata:
        if "=" in item:
            kvstring = item.split("=", 1)
            result_json[kvstring[0].strip()] = kvstring[1].strip()
```

A team *could* therefore carry the dimensions in the raw file by adding one flag:

```bash
vllm bench serve ... --metadata tensor_parallel=4 kv_cache_dtype=fp8 dataset=trace-aiops
```

Why it is not the answer here:

- **It changes the run procedure for every team and every job**, which is precisely what we are
  trying to avoid. Post-processing a file they already post-process costs them nothing new.
- **It is vLLM-specific**, so SGLang and anything else still need the envelope. Adopting it as the
  primary route means maintaining two mechanisms instead of one.
- **Every value arrives as a string** (`kvstring[1].strip()`), so declared types have to be coerced
  on our side anyway.

It is worth supporting opportunistically — a team that *has* used `--metadata` should not be
punished for it — but **only through an explicit allowlist, never by lifting unrecognised top-level
keys**. A `--metadata` pair is indistinguishable from vLLM's own output fields once it has landed,
because both are plain keys at the top level of the same object, and that output already carries
`date`, `label`, `request_rate`, `burstiness`, `endpoint_type`, `tokenizer_id`, `duration`,
`failed` and the `total_*` throughputs. **`date` alone would give every run its own prop and so its
own `benchmark_id`** — a trend line destroyed by a convenience.

The allowlist is therefore the registry's identity names, spelled out rather than inferred:

```text
tensor_parallel  pipeline_parallel  expert_parallel  data_parallel  replicas
max_model_len  max_num_seqs  max_num_batched_tokens  quantization  kv_cache_dtype
prefill_chunk_size  speculative_tokens  engine  attention_backend  role
accelerator  accelerator_vendor  accelerator_count  accelerator_memory_gib
model_revision  dataset  machine_config  load_model_type  token_count_source  warmup_included
```

plus any `x-<team>.` key, which cannot collide with a future standard name. A registered **alias**
of one of these (`tp`, `tp_size`, …) is accepted and rewritten; anything else is dropped with a
warning and refused under `--strict`. Note what the list deliberately excludes: `model`,
`concurrency`, `num_prompts`, `input_len` and `output_len` are reported by the harness itself, so
lifting a hand-typed `--metadata` copy of one could contradict the measured value. A pair a team
wants kept as context goes to `run_props` by name, not by sweeping up what is left. But the
contract teams write to is the envelope.

### C. The `ResultsAdapter` profile

So that a harness we have never seen needs a data file, not a Python change. Declarative, in the
`{key, value | from}` language the `identity.discriminators` block already uses.

```json
{
  "apiVersion": "bench/v1alpha1",
  "kind": "ResultsAdapter",
  "metadata": { "name": "sglang-serve" },
  "detect": { "all_of": ["$.backend", "$.total_throughput"] },
  "run_mode": "serve",
  "records": "$",
  "measurements": {
    "include": ["total_throughput", "mean_ttft_ms", "mean_itl_ms"],
    "include_pattern": "^(?:mean|median|std|p\\d+)_(?:ttft|tpot|itl|e2el)_ms$",
    "exclude": ["input_lens", "output_lens", "ttfts", "itls", "generated_texts"]
  },
  "props": [
    { "key": "model", "from": "$.model_path" },
    { "key": "concurrency", "from": "$.max_concurrency" },
    { "key": "num_prompts", "from": "$.num_prompts" }
  ],
  "iterations": { "from": "$.completed" }
}
```

`detect` lets spyre-bench recognise the shape without being told, the way `detect_schema` does for
vLLM's three modes today. `measurements.exclude` exists because every harness ships raw per-request
arrays that must never become a measurement.

## The identity rule reviewers must agree on

This is the one thing in the proposal that cannot be fixed later, because it is baked into the
`benchmark_id` of everything uploaded under it.

> **A fact goes in `props` if two runs differing in it are not comparable. It goes in `run_props`
> if they are still comparable.**

Where a fact is written is what decides which it becomes: a dimension stated under `system`, `load`
or `props` resolves to a prop, and one stated under `run_props` resolves to run context. The
registry's `role` field is therefore a **cross-check, not a router** — a dimension the registry calls
`context` found in an identity position, or one it calls `identity` found under `run_props`, warns
and is refused under `--strict`. Nothing is quietly moved to the side the registry prefers, because
moving it would change the `benchmark_id` of a row whose author believed they had written something
else; the producer is told it disagrees with the registry and decides.

Applied:

| Fact | Where | Why |
|---|---|---|
| `model`, `tensor_parallel`, `max_model_len`, `max_num_seqs` | `props` | change the thing being measured |
| `concurrency`, `num_prompts`, `input_len`, `output_len` | `props` | change the workload |
| `dataset`, `machine_config` | `props` | one model on two datasets is two trend lines |
| `arch`, `machine`, `machine_notes` | `run_props` | two hosts of one configuration are one series |
| `run.repeat_count`, `image` | `run_props` | describe the run, not the measurement |

### Which existing series actually continue, and which do not

The honest scope of "existing trend lines continue", because it is narrower than it sounds.

**Rows written through the generic path continue.** That is `convert-vllm` output and anything else
already shaped `{"benchmarks": [...]}`. An envelope carrying the same props resolves to the same
`benchmark_id`: `examples/vllm-serve-single.json` lands on
`a8cd9900-4e75-53a7-8efa-9a928f43b46f`, a row already in the store.

**Rows written through the native vLLM bundle path do not.** `kind: vllm` is keyed *positionally*
over `BENCH_ID_KEYS` / `SWEEP_ID_KEYS`, which include `record_type` and exclude `model`. The generic
path hashes `sorted(props)` instead, so the same run keyed both ways gives two different ids. Taking
the 10 props of `examples/resolved/vllm-serve-single.json` plus the `record_type: model` the native
path also keys, under the same name:

```text
native  (SWEEP_ID_KEYS)  19c92f74-621f-5f43-9663-62015e1e6ed0
generic (sorted props)   1ec6fff3-5aad-5d63-976c-a4385ce7ea86
```

So **a team moving from the native bundle to `BenchmarkResults` restarts every series.** Most
`serve`/`serving` history was written that way, which makes this the migration's real cost, not a
footnote. Three ways to deal with it, none of them free:

1. **Keep the native path for existing series** and use the envelope only for new benchmarks. No
   break, no backfill, but two input formats live side by side indefinitely.
2. **Map and backfill**: compute each native id's generic counterpart and rewrite the affected rows
   to the surviving id. One-off cost, writes to stored data, needs an owner.
3. **Accept the break** at a stated date, with the old series readable and stopped.

This proposal does not choose for you; it states the cost so the choice is deliberate.

### Adding a prop to an existing benchmark re-keys it

The most important operational consequence of the whole design, and the one to read twice.

Because the generic path hashes **every** prop (`disc_keys = tuple(sorted(props))`), adding a
dimension to a benchmark that is already being uploaded gives it a **new `benchmark_id`**, and its
trend line restarts. Measured on the example in this folder:

| Props | `benchmark_id` |
|---|---|
| the 10 props of `vllm-serve-single.json` | `a8cd9900-4e75-53a7-8efa-9a928f43b46f` |
| the same 10 **plus** `kv_cache_dtype: "fp8"` | `1914e503-d112-556b-87dc-bf9cc26c36c7` |
| the same 10 **plus** `x-aiops.trace_window: "2026-11-peak"` | `21d22caf-a3b2-5649-8e3f-43cf17d4edef` |

So "a new dimension is a key in a file rather than a code change" is true of the **mechanism** — no
flag, no form field, no release — but it is not free of consequence in the **data**. The cost simply
moves from us to the series.

Note this is the opposite of how the fixed-key profiles behave, where `props` (stored) and
`disc`/`disc_keys` (hashed) are separate, so a prop can be added with no effect on any id at all.
Two paths, opposite answers to the same action: worth knowing which one you are on.

**What to do about it**, in order of preference:

1. **Decide the prop set when the benchmark starts.** State every dimension in `defaults` from the
   first upload, even ones that never vary yet. An unchanging prop costs nothing and keeps the
   series stable when a second value finally appears.
2. **If the dimension only needs to be searchable, put it in `run_props`.** Free, no re-key, still
   queryable and groupable. The identity rule already says this ("are two runs differing in it
   comparable?"), but the cost asymmetry makes it sharper: guessing wrong towards `props` costs a
   re-key, guessing wrong towards `run_props` costs a merged series.
3. **Accept the break** when the dimension genuinely changes what is measured — a new series is the
   honest outcome, and the old one stays readable.
4. **Backfill** if the history must stay one line: re-upload the earlier runs carrying the new prop,
   so the whole series shares the new id.

### The failure modes

The failure mode in each direction is worth stating plainly, because neither is loud:

- **A dimension wrongly in `props`** fragments one trend line into many, and the dashboard shows a
  series that stops and a new one that starts.
- **A dimension wrongly in `run_props`** merges measurements that are not comparable into one
  series, which reads as variance.

Note that the harness version is deliberately **not** a field here. Nothing produces it — real
`vllm bench serve` output has no version field at all — so it could only be hand-fed, which is the
problem this proposal exists to remove, and the upload already names the artifact or image that
pins the build. A team that wants it anyway writes `run_props: {"harness_version": "0.11.0"}`,
which needs no schema change: that is what open dicts are for.

## Two registries: dimensions and metrics

**Standardising dimension names while leaving metric names and units to the producer is half a
solution**: one
producer's `mean_ttft_ms` is another's `ttft_s`, and nothing records whether TTFT includes queueing.

So a second registry, in the same form — a data file, read by **both** the resolver and the
dashboard, so there is one source of truth:

```json
{ "name": "mean_ttft_ms", "unit": "ms", "higher_is_better": false, "stability": "stable",
  "aliases": ["ttft_ms", "mean_ttft", "time_to_first_token_ms"],
  "definition": "Mean time from request submission to the first output token, including time queued
                 at the server. Excludes client-side request construction." }
```

How it is used, and what it deliberately does not do:

- **The resolver rewrites a known alias to its canonical name at write time.** This is where
  canonicalisation has to happen: rows stored under producer-specific names would sit in the same
  table and still not compare.
- **The row records the registry version it was resolved against** (`registry_version`, a
  `run_props` key), so a later rename can be told apart from old rows rather than guessed at.
- **Stored metric names stay exactly as they are today.** Unit, definition and direction are
  registry *metadata* — they are not new columns on a result row, and no existing row or trend line
  is touched. The dashboard reads the registry to label an axis; it does not need the store to
  change.
- **Unit lives in the registry, not only in the name.** `mean_ttft_ms` keeps its suffix because it
  is already stored that way; the registry is what makes `ttft_s` from another producer land on the
  same series, converted.

**A name is aliased only across producers, never over a name already in the store.**
`convert_vllm` emits `requests_per_second` and `tokens_per_second`, and `completed`, `failed` and
`itl_ms` appear in stored runs; aliasing those onto `request_throughput`, `total_token_throughput`,
`count`, `errored_requests` and `mean_itl_ms` would rename live data, which is exactly what the
"stored metric names stay as they are" promise forbids. They are therefore not aliases. An alias
that changes unit must declare `from_unit` and `factor`; an alias whose **statistic or vantage point**
differs is not an alias at all, which is why OTel's `gen_ai.server.time_to_first_token` — a
server-side histogram in seconds — is cited as prior art and not mapped onto a client-measured mean
in milliseconds.

The definition field is the part that earns its keep. MLPerf Endpoints removes drift by *defining*
the percentile, the reference tokenizer and what `concurrency` counts; a one-line written definition
per metric does the same work here, and is the only defence against two producers reporting
different things under one name.

### Stability levels, so an early mistake is fixable

Both registries carry a `stability` per name — `development`, `stable`, `deprecated` — plus
`renamed_to` for a name that moved. This is the lesson from BR's additive-only minor versions, where
a wrong field or unit survives until the next minor line.

- `development`: may change. Unknown names resolve here, with a warning.
- `stable`: may not change meaning; a correction happens by deprecating and renaming.
- `deprecated` + `renamed_to`: rewritten by the resolver, with a warning, until removal.

"Warn, never fail" is deliberately **not** the rule: warn-only invites exactly the drift the registry
exists to stop. An unknown name warns by default, but a **`--strict` resolve fails** on it, and a
name colliding with a `stable` one in a different spelling fails always. CI uploads should run
strict; a person exploring should not be blocked.

Which unknown `--strict` refuses is narrower than "unknown", and the asymmetry is deliberate. An
unregistered **prop** name is the one it refuses, because an unregistered spelling in an identity
position is how one dimension becomes three incomparable series. An unregistered **run prop** name
only ever warns: run props are never hashed, so a spelling there cannot split anything, and refusing
them would make `llm-d-br-imported.json` — whose `br_*` provenance fields belong to the importing
harness, not to us — unresolvable under strict, which is the one file the import exists to prove.
An unregistered **metric** name only ever warns for the same kind of reason: a run's
`--metric-percentiles` decide which percentile names exist, so an unseen one is normal and keys
nothing. What fails whatever `--strict` says is a value that cannot be keyed at all — a float in an
`integer` dimension (`4.0`, which JSON Schema calls an integer, so only the resolver can catch it)
and two spellings of one dimension in one block. `--strict --no-schema` is itself refused as
contradictory: a strict resolve includes the schema by definition.

## A vocabulary, not a restriction

Open props solve extensibility and create a new problem: three teams spelling one dimension
`tensor_parallel`, `tp`, and `tp_size` produce three incomparable series for the same thing. So the
proposal ships a **registry of well-known names** — a data file, not code:

```json
{ "name": "tensor_parallel", "type": "integer", "role": "identity",
  "aliases": ["tp", "tp_size", "tensor_parallel_size"],
  "description": "cards the server shards the model across" }
```

Rules:

- A well-known name is **canonical**; a known alias is rewritten to it with a warning.
- An **unknown** name warns by default and **fails under `--strict`** (see stability levels above). A person exploring is not blocked; a CI upload is.
- A team-private dimension uses a `x-<team>.` prefix (`x-aiops.trace_window`) so it can never
  collide with a future standard name.
- Adding a well-known name is a one-line registry entry and a review, not a release of three repos.

### Three naming rules worth stating

**`backend` is ambiguous** as an authored prop name — it has meant the engine (vLLM/SGLang), the
attention backend, or the device, depending on who wrote it. Split into `system.engine`, `system.attention_backend` and the
device, which `system.accelerator.{vendor,model}` already carries. The existing stored `backend`
column keeps its current meaning (the stack measured) and is unaffected.

**Parallelism needs more than `tensor_parallel`.** `system.parallelism.{tensor,
pipeline,expert,data}`, with `parallelism.tp`, `tp`, `tp_size` and `tensor_parallel_size` all
aliasing to the canonical name, plus `system.role` (`prefill`, `decode`, `aggregate`) for
disaggregated serving, which BR models and a flat `tensor_parallel` cannot express.

**`machine_config` and `run_mode` need definitions.** `run_mode` is the benchmark kind with an enum
(above). `machine_config` is defined as *a named hardware configuration of the deployment*
(`spyre-4card`) and is deliberately redundant with `system.accelerator.count` — it stays because
existing rows use it, and the registry marks it `stable` with a note that
`system.accelerator.{model,count}` is the precise form for new producers.

### Which system facts are identity

The review's sharpest question. Decided here, rather than left to each producer:

| Fact | Identity? | Why |
|---|---|---|
| `system.accelerator.{vendor,model,count}` | **yes** | Ascend and TPU baselines treat the chip as identity — a 4-card and an 8-card number are not one series |
| `system.parallelism.*`, `max_model_len`, `max_num_seqs`, `quantization`, `kv_cache_dtype` | **yes** | change what is being measured |
| `system.model.{name,revision}` | **yes** | a model revision changes the weights |
| `system.engine`, `system.attention_backend`, `system.role` | **yes** | two engines are two implementations |
| `load.*` except its notes | **yes** | the workload is the benchmark |
| `machine`, `image`, `ci_run_url`, `seed`, `producer.*`, `invalid_reasons` | no | provenance: which run, not which measurement |

`image` is the deliberate judgement call: a build is a **trend axis**, so hashing it would make every
build its own series and destroy the comparison the dashboard exists for. The vllm-ascend proposal
reaches the opposite conclusion for *baselines*, which is consistent — a baseline is pinned to a
build, a trend line is not.

Seed dimension vocabulary: `run_mode`, `system.model.{name,revision}`,
`system.accelerator.{vendor,model,count,memory_gib}`,
`system.parallelism.{tensor,pipeline,expert,data}`, `system.{engine,attention_backend,role}`,
`system.{max_model_len,max_num_seqs,quantization,kv_cache_dtype,prefill_chunk_size,speculative_tokens,machine_config}`,
`load.{model_type,concurrency,request_rate,num_prompts,num_requests,input_len,output_len,dataset,token_count_source,warmup_included}`.

### Provenance and validity

Recorded as `run_props` keys, so none of it splits a series: `producer.{tool,tool_version}`, `seed`,
`image` digest, `ci_run_url`, and `invalid_reasons` — a list of why a run should not be trusted,
which AIPerf carries. The envelope's `producer.command` and `producer.adapter` are accepted in the
authored file and deliberately **not** stamped onto a row. The schema tells a producer to redact
secrets and hostnames from `command`, but that is an instruction, not an enforced rule: a command
line carries filesystem paths and sometimes a token, nothing here specifies what redaction means, and
a row is readable by everyone the store is. Stamping it would move the redacting onto whoever next
reads the row, so it stays in the file the producer wrote, where they can still see it.
GuideLLM's split of metrics
by successful / incomplete / errored requests is the related idea on the measurement side; it is
expressible today as metric names and needs no schema change.

Immutability after ingest is a **policy for the receiving path**, not a schema field, and is already
how the store behaves.

### The trust chain is stamped, not authored

`convert_vllm.build_run_props` stamps every converted row `run.validity=external` and, by default,
`run.purpose=upload`, which keeps it out of every baseline window and caps any regression it is
given. The resolver does the same, so a `BenchmarkResults` upload is trusted no more than a
converted one.

`run.trust` is never writable — the ingest reserves it and the receiving channel assigns it. Neither
are `upload_id`, `round` or anything under `claim.` (`offline.RESERVED_RUN_KEYS` /
`RESERVED_PREFIXES`); the schema refuses all of them, not just `run.*`, because a producer must not
be able to assert its own provenance. The one part an uploader may set is `purpose`, a top-level
field the resolver maps to `run.purpose`, and only `nightly|weekly|merge` build baselines.

## Interoperating with llm-d Benchmark Report

The item with the most leverage: BR already has producers, so an importer means
`guidellm`, `inference-perf` and `inferencemax` output uploads **with no team-written post-process
at all**.

- **Import**: a `ResultsAdapter` for BR, mapping `scenario.stack[].standardized` to `system.*`,
  `scenario.load.standardized` to `load.*`, the `native` blocks to `native.*`, and BR `Statistics`
  to `measurements` with units converted through the metric registry. Repeats arrive as separate
  reports and **cannot** be grouped by `run.eid`, which identifies the stages of one run; the adapter
  groups them by matching resolved identity, which is what `fold` already does.
- **Export**: emit BR from stored rows, so results measured here are usable by that ecosystem.
- **The real design work is the identity mapping** — which BR fields are identity — because BR
  itself does not say. The table above is the answer for the fields that overlap; the rest is the
  open question below.

Export is lower priority than import, and neither changes the store.

## Typing traps to spell out in the spec

These bite silently, so the schema should state them and the validator should enforce them:

- **Integers must be integers.** Identity hashes the stringified value, so `4` and `"4"` hash alike
  but `4.0` becomes `"4.0"` and is a *different* benchmark. The existing docs already warn that a
  JSON `1e5` reads as `100000.0`. Rule: integral dimensions are JSON integers.
- **Booleans are not numbers.** The ingest rejects them in props and in measurements.
- **`run.trust` is reserved** — assigned by the receiving channel, refused if an uploader sets it.
- **`run.*` is the engine's namespace** (`run.repeat`, `run.repeat_count`, `run.row_sha256`,
  `run.record_type`, `run.ref_only`). Producers should not invent `run.*` keys.
- **Non-finite values are rejected**; a metric that did not measure is omitted, not `NaN`.

## What this changes for the dashboard

The convert + upload page **stops growing fields**. It gains one generic affordance and loses the
pressure for per-dimension ones:

- attach a `BenchmarkResults` or `RunMetadata` file alongside the results;
- show the resolved props and run_props read-only, so a reviewer can see what identity will be
  recorded before uploading;
- offer **one** free-form key/value editor for ad-hoc additions, replacing the typed inputs.

The existing typed fields stay as a convenience for a one-off upload with no sidecar. They stop
being the only way in, which is what makes the next request a file rather than a pull request.

## Preconditions: what has to exist before an envelope can be uploaded

**Everything here is now implemented except item 6, which is not in this repository, and saying so
precisely is still part of the proposal.** The resolver reads the envelope, so every claim above
about what it does is a claim about shipped code, and the files in
`portable-results-schema/examples/resolved/` are its output, regenerated from the envelope beside
each of them. The call sites stay named below, because each one is the argument for why the item is
shaped the way it is, and because item 6 still has to be found by whoever picks it up.

### 1. The resolver, `spyre-bench resolve-results`

`BenchmarkResults` → `{"benchmarks": [...]}`: merge `defaults` per flattened leaf, canonicalise each
grouped path to its flat registry name, drop omit-if-default values, rewrite metric aliases, derive
each `name`, fold repeats, and stamp the trust chain. Everything the sections above specify, in one
place, because "name derivation must be one implementation" is the reason it is not in each team's
script.

Done, as `spyre_bench/resolve_results.py`, registered in `cli.py` as
`spyre-bench resolve-results FILE [FILE ...] [--out PATH] [--strict] [--no-schema]`. Both registries
and the envelope schema ship inside the package, at
`spyre_bench/core/registries/{dimension-registry,metric-registry,results.schema}.json` — copies of
this folder's `examples/well-known-names.json`, `examples/metric-registry.json` and
`results.schema.json`, which a test holds byte-identical. They are copied rather than read out of
the docs tree because an installed package has no docs tree, and the drift that copying risks is the
worst kind there is: the registry is what decides which spelling is canonical, so a package
resolving against a different one would write a different benchmark under the same name.

### 2. The ingest refuses the envelope twice, and keeps doing so

`spyre_clickhouse_ingest/offline.py:489-497` (`benchmark_entries`) hard-requires a non-empty
top-level `"benchmarks"` list and raises `BundleError` otherwise, and `offline.py:506-516` then
enforces a closed per-row key set — `{name, props, backend, measurements, iterations, run_props,
tags}` — rejecting anything outside it. **Neither check is to be relaxed, and neither was.** The
resolver produces generic rows *before* `benchmark_entries` ever sees the file, which is what fixed
the shape of the work: a pre-pass in spyre-bench, not a second accepted shape in the ingest. Nothing
under `extensions/clickhouse-ingest/` had to change for the envelope at all.

### 3. `RUN_MODE_OF_SCHEMA` has flipped to `serve`, in the resolver's own release

`convert_vllm.RUN_MODE_OF_SCHEMA` now maps the `serve` schema to the label `serve`
(`spyre_bench/convert_vllm.py:76`, read at `:305`), flipped in the **same** change as the resolver,
because `run_mode` is both a hashed prop **and** the first token of the derived name, which is itself
a hash input. Flipping it alone would have given two ids for one configuration. `serving` stays an
accepted *input* spelling (`_SCHEMA_OF_RUN_MODE`), so no file a producer already writes is rejected.

The comment that justified the old value as matching "the sweep cases in the shared catalog
(catalogs/llm, examples/real-vllm-bench)" was rewritten with the flip, because that justification
did not hold:

- the shared catalog it names, `spyre_bench/catalogs/llm`, declares no `run_mode` anywhere — it
  holds datasets, models, environments and stores, not benchmark cases — so it cannot be what pins
  the spelling;
- every shipped suite case under `spyre_bench/suites/llm-serving/` already declares
  `run_mode: serve` — `serve-aiops`, `serve-all-sequences`, `serve-cics`, `serve-db2`, `serve-ims`,
  `serve-rag`, `serve-tls`, `serve-pooling` and both multimodal cases;
- the only `run_mode: serving` left anywhere is the three
  `examples/real-vllm-bench/decoder/serving-qwen05b-tp1-c{1,4,16}.yaml` identity blocks, and those
  are `profile: vllm-sweep` — the **native** ingest path, whose discriminators are authored in the
  YAML and are not read from a converter default.

So the flip was one line in `convert_vllm.py` and no change to any shipped suite. Its other half is
in the dashboard (item 6), and is the one part of this still outstanding.

### 4. The golden test pinning the name builder

The registry-driven name builder has to be proved **equal** to `convert_vllm.case_name`
(`convert_vllm.py:277-286`), because the name is a hash input and a single changed token is a new
`benchmark_id`. `case_name` is a pure token join over two hard-coded tables, `_NAME_SLUG_TOKENS` and
`_NAME_TOKENS` (`convert_vllm.py:122-128`), so the test is cheap, and the registry's `name_token`,
`name_token_style` and `name_order` fields are exactly those two tables restated as data. Until that
test is green the registry is not allowed to own the name.

Done, in `tests/test_resolve_results.py`, and over more than a sample: every subset of the ten
dimensions that carry a token, against three models and three run modes, plus a check that the
registry's token list *is* the converter's two tables in the converter's order — a strict superset by
exactly one entry, `request_rate`, which the converter has no flag for. Anything else appearing there
would change a derived name and so re-key a benchmark, which is why it is pinned as data equality and
not only as output equality.

### 5. `unit.<metric>` run props: yes, the resolver emits them

Decided here rather than left open. The native path already writes one `unit.<metric>` run prop per
metric from `metric_unit` (`vllm.py:496-499`, with the suffix rules at `vllm.py:184-195`), and the
generic converter path writes none — `convert_vllm.build_run_props` (`convert_vllm.py:234-248`)
emits only `arch`, the uploader's notes and the trust chain. The metric registry carries the unit
per name anyway, so a resolver that emits nothing here is a gratuitous asymmetry: the same metric,
uploaded two ways, would be labelled on the dashboard one way and not the other. Run props are never
hashed, so adding them re-keys nothing and no existing row changes.

Done, and the **source order matters**, because the two sources can disagree: the metric registry's
own `unit` wins, and the suffix rules of `metric_unit` fill in only for a metric the registry does not
know — `_ms` → ms, `latency` → s, `_pct_` → %, `_mb` → MB, nothing otherwise, in which case no
`unit.<metric>` prop is written at all. That way a registered metric is labelled by the definition
that was reviewed, an unregistered percentile is still labelled the way the native path labels it,
and a name whose unit nobody knows is not guessed at. A metric whose registry unit contradicts its
suffix is a registry bug to fix in the registry, not something for the resolver to arbitrate.

### 6. Two items are in `spyre-dashboard` and cannot be done in this repository

**The one precondition still open**, and the reason is that there is no dashboard code here. It
lives in `spyre-dashboard`, referenced from
`extensions/clickhouse-ingest/docs/table-formats.md:213`, so two of these items are out of reach
from this repository:

- the `_json_kind` sniffer needs a branch for `kind: BenchmarkResults`, or an envelope falls through
  to the `vllm` default and `check_vllm` refuses it with a misleading error;
- the run-mode select defaults to "Detected from the file", which takes `RUN_MODE_OF_SCHEMA`'s
  value, so it has to flip to `serve` with item 3.

**A companion issue must be filed in that repository and linked from this one**, and item 3 having
landed here is what makes it urgent rather than hypothetical: until the dashboard picks the new
default up, a converter writing `serve` and a dashboard still writing `serving` are two ids for one
configuration, which is the exact failure the flip exists to remove. Nothing in the store moved — the
rows already written under either spelling keep their id — but the window in which the two routes
disagree is open now, and closing it is the dashboard's half.

## Migration

1. **Nothing breaks.** The envelope converts to exactly the rows `convert-vllm` emits today; the
   store sees no new shape, so existing identities and trend lines are untouched.
2. **First, and done:** publish the schema and teach `spyre-bench` to read a `BenchmarkResults` file
   into ingest rows — `spyre-bench resolve-results`, with the schema and both registries shipped in
   the package. A team's custom JSON becomes compliant by changing their post-process step, which is
   the only thing that has to move for the first team to be unblocked. The reference post-processor
   named here is still unwritten; the seven examples are what a team has to read from instead.
3. `convert-vllm`'s output becomes `BenchmarkResults` (see review question 0), so the fallback route
   and the team route share one format and one resolver.
4. `convert-vllm` gains `--props k=v` / `--run-props k=v`, making its 15 value flags a shorthand
   rather than the vocabulary.
5. SGLang lands as a `ResultsAdapter` file plus an example, with no converter change.
6. The typed dashboard fields stay; the free-form editor and the envelope attachment are added.
7. Optional, only if asked for: the `RunMetadata` sidecar, and lifting `--metadata` keys from raw
   files for teams that already used them.

## Deliberately not in this proposal

- **No table or store change.** `benchmarks` / `benchmark_runs` already take open prop maps.
- **No change to the fixed-key profiles.** They cannot absorb new keys without re-keying history;
  new dimensions go through `generic`.
- **No change to any stored row.** The resolver has since landed, so this is no longer a document
  with no code behind it, but what it added is a pre-pass: an envelope becomes the generic rows the
  ingest already took, and the two deliberate additions to those rows — a `unit.<metric>` prop per
  metric and `registry_version` — are both run props, which are never hashed. No `benchmark_id`
  moved. "Preconditions" still names the call sites, now as the record of what it touched and of the
  one item left.

## Who writes each field

Worth being explicit, because "the harness reports it" is often false:

| Field | Written by | In native harness output? |
|---|---|---|
| metrics, `iterations`, `concurrency`, `num_prompts`, `model` | the harness | **yes** — copied through by the post-process |
| launch params (`tensor_parallel`, `max_model_len`, `max_num_seqs`, …) | the team's post-process, from what its launch script knows | **no** — the bench client never sees how the server was started |
| `dataset`, `machine_config` | the team's post-process | **no** |
| team-specific dimensions (`kv_cache_dtype`, `x-<team>.*`, …) | the team's post-process | **no** — and this is why they post-process at all |
| `arch`, `machine`, `machine_notes` | the team's post-process, or the dashboard form | **no** |
| `name`, `run.repeat_count`, `source_file`, `upload_id` | spyre-bench and the ingest | derived, never authored |

Everything a team must author is something its launch script already knows. Nothing in the format
has to be looked up, and no field exists that only a human could fill in — a field like that would
reintroduce the manual entry this proposal removes, which is why the harness version is not one.

## Corrections worth carrying

Small, but each is something an earlier draft of this document asserted wrongly.

- **A quoted id is scoped to its component.** `component` is a hash input, so
  `a8cd9900-4e75-53a7-8efa-9a928f43b46f` holds under `spyre-inference`; the same row under
  `torch-spyre` is `de3181e7-7504-592a-9117-604352410223`. Every id quoted in this document is
  `spyre-inference`.
- **The generic ingest path refuses only `run.trust`.** `benchmark_entries` checks that one key;
  `upload_id`, `round` and `claim.*` are enforced by `_reserved()` on bench Result files, not on a
  generic results file. This schema refuses them anyway — defence in depth, not a mirror of the
  ingest, which is the honest reason.
- **An envelope sent to the dashboard today fails loudly, not silently.** `_json_kind` falls through
  to `vllm` and `check_vllm` then refuses it: a misleading error rather than a quiet
  misclassification.
- **`token_count_source: server` is a default, not a guarantee.** vLLM falls back to client-side
  retokenisation when the server returns no usage block, so a run can differ from the default it
  declared. SGLang reports both counts, which is why an adapter should state it rather than assume.
- **OTel's closer analogue is the client-side metric.**
  `gen_ai.client.inference.time_to_first_chunk` corresponds to a client-measured TTFT far better
  than the server-side `gen_ai.server.time_to_first_token`. Neither is aliased — both are
  histograms.
- **`purpose` is a real exception to "a producer must not assert its own provenance".** A producer
  can set `purpose: nightly` and so join baseline windows. That is deliberate, but it is an
  exception, and the receiving channel should be able to override it. `run.trust` stays unwritable,
  which is the part that cannot be relaxed.
- **The native path writes `unit.<metric>` run props and the generic converter path does not.**
  Settled and done: the resolver emits them, because the registry carries the unit anyway and run
  props are not hashed. Precondition 5, which also states which of the two unit sources wins.
- **`producer.command` is accepted but not recorded.** An earlier draft of this document said a
  redacted `command` was recorded as a run prop. It is not, and neither is `producer.adapter`: see
  "Provenance and validity" for why a command line is left in the authored file.

## Deferred to follow-ups

Done since the first draft, and no longer deferred: integral dimensions are typed (`4.5` and `"4"`
are both refused); reserved keys match case-insensitively (`Run.trust`, `Upload_id`, `Round`,
`Claim.x`); a blank `name` is refused; the per-kind `serve` contract is enforced on the flat form as
well as the grouped one; the BR adapter is re-derived from the live BR schema and example; the
SGLang adapter targets the current module and takes concurrency and prompt count from the run
arguments rather than the measured output; the `run.repeat` index under `fold: separate` is
specified above against the call sites that already emit it; and the `--metadata` allowlist is
written out in full.

Still deferred, each because it is work rather than a decision: a test fixture built from the live
BR example and schema so a BR revision breaks the adapter loudly; `count`/`sum` beside the
percentiles as ordinary metric names, so a pooled mean can be recomputed from stored rows; and the
one-line written *definition* for every metric in the registry, which review question 8 splits from
the mechanism.

Note what is **not** on either list: the integral typing has a floor JSON Schema cannot lift. A JSON
`4.0` validates as `integer`, so only the resolver can reject it, and `$defs.systemBlock` says so in
its own description rather than implying the schema catches it.

## How the schema is validated: settled, with `engine.SUBSET` left alone

The earlier draft listed `gen-schemas` as an open problem. It is closed, and the answer is that the
envelope keeps a **hand-maintained schema outside `gen-schemas`**, validated in CI by the full
`jsonschema` library.

- `results.schema.json` depends on `not`, `oneOf`, `propertyNames` and `minProperties` for the
  reserved-key rules, the one-spelling-per-dimension rule and the boolean refusals. None of the four
  is in the stdlib validator's keyword subset (`spyre_bench/engine.py:109-136`).
- `gen-schemas` forces an `{apiVersion, kind, metadata, spec}` shape, and `BenchmarkResults` is not
  one of its authored kinds, so it could not generate this schema even if the keywords were there.
- **`engine.SUBSET` is therefore not extended.** Every shipped schema runs through that validator;
  adding keywords to it to serve one document that it does not generate buys nothing and widens the
  surface of the validator that does gate real resources.

Instead `extensions/spyre-bench/tests/test_docs_proposal_results.py` validates the schema and all
seven examples with `Draft202012Validator` and re-derives the figures and `benchmark_id`s this
document quotes from the `resolved/` file each describes, and `tests/test_resolve_results.py` pins
the resolver's own output against those same files. Both are wired into the `bench-conformance`
workflow beside the other docs tests, so a claim in this document that stops reproducing fails CI.
That is the part worth having: the counts and the ids are what rotted between review rounds.

## Known gaps in this draft

One remains, and it cannot be settled inside this document.

- **"Percentiles never averaged" holds only up to the resolver.** The envelope stops *this* layer
  averaging them, but the read side still aggregates stored samples, so a headline p99 under
  `fold: samples` can still be a mean of p99s. Fixing it end to end is a **read-side view** that
  surfaces the stored percentile instead of an average of it — out of scope here by the governing
  constraint, and stated so the claim is not read as wider than it is. `fold: separate` likewise
  still merges into one fact row at the writer.

### Reconciling with `core/metric-context.yaml`

That file is the authority and already carries identity classes, units, `ttft_def`, `itl_def`,
`token_basis`, `arrival` and `window`; the store also records `unit.<metric>` as a run prop. The
intent is to **extend that file**, not to fork it, and the registries here record every disagreement
explicitly (`metadata.disagreements_with_metric_context`) rather than silently diverging:

| Dimension | `metric-context.yaml` | Here | Resolution |
|---|---|---|---|
| tensor parallel | facet `tp`, key `system.tp` | prop `tensor_parallel` | resolved: separate namespaces; the facet `tp` maps to the stored prop `tensor_parallel`, neither renamed |
| `request_rate` | `ident: prop` (not hashed) | identity | an open-loop rate changes the workload, so identity — needs changing there |
| `accelerator_count` | label | identity | a 4-card and an 8-card number are not one series |
| `kv_cache_dtype` | present | identity | confirm its class there before relying on this entry |

### A native key may be promoted to identity, but never silently

BR carries launch parameters inside `native`, where the rule puts them in run context — yet
`--max-model-len` genuinely is an identity dimension. An adapter may therefore promote a native key
into `system`/`load` **only when the registry knows the name**, and must state the promotion in the
adapter, as `llm-d-br-adapter.json` does. Anything the registry does not know stays in `native`,
stays context, and is never hashed.

## Review questions

0. **Does `convert-vllm`'s own output become `BenchmarkResults`?** Agreeing that the converter
   "converts to our schema format" implies yes — but it emits ingest-ready
   `{"benchmarks": [...]}` today, so this changes a shipped command's output. Either:
   **(a)** the converter emits `BenchmarkResults` and one shared resolver turns that into ingest
   rows, giving a single internal representation and one validation point — cleaner, but a
   breaking change to `--out` consumers; or **(b)** it keeps emitting ingest rows and the envelope
   gets its own reader alongside, which is non-breaking but means two paths into the store.
   Recommendation: (a), with the old shape kept behind a flag for one release.
1. Is the `props` / `run_props` rule above the right line?
2. Given that adding a prop re-keys a benchmark, should a benchmark's prop set be **sealed** once
   it has been uploaded — a validator warning, or a refusal, when a later upload of the same name
   carries a prop the earlier ones did not? That turns a silent trend-line restart into a visible
   one, at the cost of blocking a team mid-stream.
3. Unknown prop names warn by default, fail under `--strict`, and always fail on a different
   spelling of a `stable` name. Is that the right place to draw the line?
4. Is `x-<team>.` the right escape hatch for private dimensions, or should everything be registered?
5. Is `fold` right in the envelope, defaulting to `samples`, rather than a converter flag?
6. **Who owns the two registries, and what is the SLA for adding a name?** The metric registry needs
   an owner who can write the one-line *definitions*, which is the part that actually prevents drift
   and the part nobody enjoys. A shape is proposed, **and it needs a named owner this document
   cannot supply** — nobody has agreed to it, and inventing a name here would only make the gap
   harder to see:
   - **Dimension names** are review-only: a one-line entry in `well-known-names.json`, approved by
     any spyre-bench maintainer, **two working days**. Low risk, because an unknown dimension
     already warns rather than failing, so the registry entry is catching up with a prop that works
     either way.
   - **Metric names** need the owner, because the entry is not a name but a *definition* — what the
     statistic is over, which vantage point it is measured from, and what it excludes. The SLA is
     **five working days to a `development` entry** (unit, direction, aliases, a provisional
     definition) and **no SLA at all for promotion to `stable`**, which happens when the owner is
     satisfied the definition is right. That asymmetry is deliberate: `development` is cheap to
     correct, `stable` freezes a meaning, and the stability levels exist precisely so the two can be
     separated.
   - **Both files move with a schema revision**, so an entry added between releases is read only by
     resolvers at or after the `registry_version` the row records.
   - Escalation when the SLA is missed is `x-<team>.`, which costs nothing and can be renamed once
     the entry lands. A team is never blocked on the registry.

7. ~~**`convert-vllm --repeats` defaults to `mean`; the envelope now defaults to `samples`.**~~
   **Settled: changed, in the resolver's own release.** `convert_vllm.DEFAULT_REPEAT_METRICS` is
   now `samples`, so a folded row carries every repeat's value and one configuration lands the same
   whether it arrived through the converter or through `resolve-results`. This alters the content
   of rows that command writes — one sample becomes three — so it is called out as a behaviour
   change, not a tidy-up, and `--repeat-metrics mean` restores the old output exactly. The store
   means a multi-sample metric for display, so the headline number is unchanged and the spread now
   survives as `cv_pct`; no identity moves, because `measurements` is not hashed.
8. **Is the metric registry in scope here, or a follow-up?** It is the highest-value item in the
   review and the largest: writing a defensible one-line definition for every serving metric is the
   work, not the file format. A credible split is the *mechanism* here (registry file, alias
   rewriting, `registry_version` on the row) with the *content* filled in incrementally.

   **Proposed answer: the mechanism is in scope for the first implementation, the content is not.**
   The mechanism has to be in, because a row that was resolved without `registry_version` cannot
   later be told apart from one resolved against an early registry, and retrofitting that stamp
   means guessing at rows already in the store — the one part of this that genuinely cannot be
   deferred. The content cannot be in, because it is not sized: the first implementation ships
   `development` entries for exactly the metrics the seven examples use, every other name resolving
   to `development` with a warning as the stability rules already say. Nothing is promoted to
   `stable` in the first release. The test of this split is that the first release can be reviewed
   without anyone having to agree what `mean_itl_ms` excludes.
9. **Canonical wire format: this envelope with a BR converter, or BR with an identity layer added?**
   The answer proposed here is the former, because BR has no identity model and a fixed schema — but if BR
   gains an identity layer upstream, that calculus changes, and taking their format would cost us
   less than maintaining ours.

   **Proposed answer: this envelope, with BR as an import and export format, and the decision
   revisited when BR ships an identity model.** The asymmetry is that an identity layer is the
   expensive half and the open map is the cheap half: adding `props`/`run_props` keying on top of BR
   means deciding for every BR field whether it is hashed (question 10), while adding BR's record
   structure on top of this envelope is a converter. We are also not in a position to make BR
   additive-only minor versions carry a per-name stability level, which is what lets an early unit
   be corrected without a version break. So: build the import adapter first — it is the item with
   the most leverage and it is the thing that would be needed under either answer — and treat the
   choice of wire format as reversible rather than settled. What makes it reversible is that nothing
   in the store is BR-shaped or envelope-shaped: both resolve to the same generic rows.
10. **Which BR fields are identity**, beyond the overlap already decided above?

    **Proposed answer**, to be checked against a live BR report rather than its README. The split
    follows the same rule as everything else — would two runs differing in it be comparable?

    | BR field | Where | Why |
    |---|---|---|
    | `scenario.stack[].standardized.{model.name,accelerator.{model,count},parallelism.*,replicas,role}` | `props` | already decided above; these are the fields that overlap |
    | `scenario.stack[].standardized.tool` | `props`, as `engine` | two engines are two implementations |
    | `scenario.load.standardized.*` | `props` | the workload is the benchmark |
    | `scenario.stack[].native.*` | `run_props`, under `native.<tool>.*` | context, unless the registry knows the name and the adapter states the promotion |
    | `scenario.stack[].metadata.*` | `run_props` | it is metadata in BR's own naming |
    | `run.eid`, `run.*` timestamps | `run_props` | `run.eid` groups the **stages** of one run, so it is provenance; it is not a repeat index and must not be folded on |
    | `producer.*`, `derived_from`, `version`, `kind` | `run_props` or dropped | which run produced the file, not which measurement |
    | `validate()` issues | `run_props`, as `invalid_reasons` | the AIPerf pattern, already adopted |

    The two that are genuinely arguable: **`replicas`** (identity here, because two replicas of a
    model serve a different workload per replica) and **`role`** (identity here, because a prefill
    number and a decode number are not one series). Both would be defensible as run context in a
    deployment where they do not vary, which is exactly the "guessing wrong towards `props` costs a
    re-key" trade-off above, and is why they are stated here rather than left to each adapter.
11. **Should `image` really be run context?** It is called out as a judgement call because baselines
    (vllm-ascend) treat the build as identity while trend lines cannot. If both are wanted, the
    answer may be that a *baseline* pins the image in its own record, not that the row hashes it.
12. ~~What to do about `serve` versus `serving`?~~ **Settled:** accept both on input, store `serve`,
    migrate nothing. The only question left is whether the older `serving` history should be shown
    beside the new rows — which is a read-side view, decided whenever someone wants it, not now.

## Appendix

- `portable-results-schema/results.schema.json` — draft JSON Schema (Draft 2020-12) for the envelope
- `portable-results-schema/examples/` — a vLLM sweep, an SGLang run, a sidecar, and an adapter

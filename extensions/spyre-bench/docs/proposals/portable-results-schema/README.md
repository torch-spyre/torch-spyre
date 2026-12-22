# Portable results schema — review package

Draft, for review. The proposal is [`../portable-results-schema.md`](../portable-results-schema.md);
this folder holds the machine-readable parts so reviewers can validate against them. The resolver
exists: `spyre-bench resolve-results` (`spyre_bench/resolve_results.py`) turns an envelope into rows,
the schema and both registries ship packaged as `spyre_bench/core/registries/*.json` byte-identical
to the copies here, and every `resolved/` file below is that command's output rather than an
illustration.

| File | What it is |
|---|---|
| `results.schema.json` | JSON Schema (Draft 2020-12) for the `BenchmarkResults` envelope |
| **Authored by a producing team** | |
| `examples/vllm-serve-single.json` | **start here** — one run, no repeats, all 23 metrics of a row already in the store |
| `examples/vllm-serve-repeats-existing.json` | the same benchmark measured 3x, `fold: mean`, folded to one row |
| `examples/vllm-serve-full.json` | the fullest example: every authoring block, the required semantics fields, provenance, `fold: samples` |
| `examples/sglang-serve-repeats.json` | SGLang, 3 repeats kept as samples, with its own `native` flags |
| `examples/vllm-serve-sweep.json` | a 3-point sweep in the **flat** `props` form, still accepted |
| `examples/vllm-serve-legacy-run-mode.json` | the same run authored with the legacy `run_mode: serving`, to show the value alias resolving to identical rows |
| `examples/llm-d-br-imported.json` | what the BR adapter produces from the artifact below |
| `examples/run-metadata-sidecar.json` | optional sidecar: launch params beside raw harness output |
| **Inputs and reference data** | |
| `examples/llm-d-br-input.json` | an llm-d Benchmark Report v0.2 artifact — the *input* to the adapter, not an output of this proposal |
| `examples/llm-d-br-adapter.json` | the `ResultsAdapter` that imports it, carrying the identity mapping BR does not define |
| `examples/sglang-adapter.json` | the same for raw `sglang.benchmark.server_traffic` output |
| `examples/well-known-names.json` | seed `DimensionRegistry` — canonical names, aliases, identity-or-context, stability, name tokens |
| `examples/metric-registry.json` | seed `MetricRegistry` — canonical metric names with unit, direction, aliases and a written definition |
| **Emitted by spyre-bench** | |
| `examples/resolved/*.json` | the ingest-ready `benchmarks` rows each envelope resolves to, one per authored example |

**A team uploads the `BenchmarkResults` file — never a `resolved/` one.** The resolved rows are an
internal intermediate that spyre-bench produces; they are in this folder so reviewers can check the
correspondence, not as something anyone authors.

## Where `run.repeat_count` comes from

A common first question: the repeats envelope has no `run.repeat_count`, because a producer **cannot
write one**. The schema's `propName` pattern is `^(?!run\.)…`, so `run.*` is rejected in both `props`
and `run_props` — a file cannot claim three repeats while carrying one.

Repeats are expressed as *cases with identical props*, and spyre-bench derives the count when it
folds. Compare the pair:

```jsonc
// examples/vllm-serve-repeats-existing.json  -- authored: 3 cases, same props, fold: mean
"fold": "mean",
"cases": [ {"load": {"concurrency": 5, "num_prompts": 200}, "iterations": 200, ...},   // x3
```

```jsonc
// examples/resolved/vllm-serve-repeats-existing.json  -- emitted: 1 row, 10 props, 29 run props
"iterations": 600,                       // summed
"run_props": {
  "arch": "s390x",
  "registry_version": "2026.12",
  "run.repeat_count": "3",               // derived here, never authored
  "unit.mean_ttft_ms": "ms",             // one per metric, 23 of them
  ...
}
```

`examples/resolved/sglang-serve-repeats.json` shows the other setting: with `fold: "samples"` the
row keeps `"request_throughput": [1.21, 1.18, 1.24]` instead of one mean, and still reports
`run.repeat_count: "3"`.

Every `BenchmarkResults` example is covered by `results.schema.json`; the sidecar, adapters and the
two registries are sketched here and get their own schemas if the shapes are agreed.

## Checking it

Everything below is checked on every run of
[`tests/test_docs_proposal_results.py`](../../../tests/test_docs_proposal_results.py), which the
`bench-conformance` workflow runs: the schema is valid, all 7 envelopes validate, the mutations this
folder claims are refused really are, the schema's enums equal the `DimensionRegistry`'s and
`core/metric-context.yaml`'s, and **every prop count, run-prop count and `benchmark_id` quoted here
is checked against the row `resolve_results` derives from the envelope**, not against the `resolved/`
file beside it, which would let the two rot together. The counts live as `PROP_COUNTS` and
`RUN_PROP_COUNTS` in that test and are typed there; of the figures below, only the full example's
20 keys against the minimal 10 are also matched against this file's text, and every id quoted here
must be one the test re-derives. Counts and ids in this folder went stale between review rounds.

```bash
cd extensions/spyre-bench
uv run --with pytest --with jsonschema python -m pytest -q tests/test_docs_proposal_results.py
```

To resolve an envelope yourself — the real path, and what produced every `resolved/` file here:

```bash
spyre-bench resolve-results examples/vllm-serve-single.json             # rows to stdout
spyre-bench resolve-results examples/vllm-serve-full.json --out rows.json --strict
```

`--strict` refuses what is otherwise only warned about (an unknown prop name, a prop the registry
calls run context, a `serve` file stating no accelerator); `--no-schema` skips schema validation for
a draft file. To check the schema alone, by hand, from this directory:

```bash
pip install jsonschema
python - <<'EOF'
import json, pathlib
from jsonschema import Draft202012Validator
schema = json.loads(pathlib.Path("results.schema.json").read_text())
Draft202012Validator.check_schema(schema)
v = Draft202012Validator(schema)
for p in sorted(pathlib.Path("examples").glob("*.json")):
    doc = json.loads(p.read_text())
    if doc.get("kind") != "BenchmarkResults":
        continue
    errs = list(v.iter_errors(doc))
    print(p.name, "OK" if not errs else [e.message for e in errs])
EOF
```

## What was verified before review

The schema is valid Draft 2020-12 and **all 7** `BenchmarkResults` examples validate against it.
Every `resolved/` file is accepted by the **real** `offline.benchmark_entries` and keyed through the
**real** `bundle.generic_entries`, and the `benchmark_id`s below are the values those functions
derive, not illustrations. The test re-derives them on every run, so none of this is a claim you
have to take on trust.

It rejects what the proposal says it rejects: boolean props and measurements, `null` values, `run.*`
producer keys, `run.trust`, empty `measurements`, an empty `cases` list, unknown top-level keys, and
a wrong `apiVersion`.

### Grouped authoring does not re-key generic-path rows

The point that matters most for adoption. `vllm-serve-single.json`,
`vllm-serve-repeats-existing.json` and `vllm-serve-legacy-run-mode.json` are authored in the grouped
form (`system` / `load`) and still resolve onto the row already in the store:

| Check | Result |
|---|---|
| derived name equals the uploaded row's name | yes, exactly |
| all 23 metrics carried, `std_*` and `p100_*` included | yes |
| `iterations` 200 for the single run, 600 for the three repeats | yes |
| `run.repeat_count` absent on the single run, `"3"` on the folded one | yes |
| props resolve to the **flat** canonical names, not dotted paths | yes — `model`, `tensor_parallel`, `concurrency`, … |
| **all three resolve to `a8cd9900-4e75-53a7-8efa-9a928f43b46f`**, the id already in the store | yes |

The last row is the adoption argument, **but only for rows written through the generic path**
(`convert-vllm` output). Native `kind: vllm` bundle rows are keyed positionally over
`SWEEP_ID_KEYS`, which gives a different id for the same run — take this row's props, add the
`record_type: model` the native path also keys, and the two routes give `19c92f74-…` (native,
`SWEEP_ID_KEYS`) against `1ec6fff3-…` (generic, sorted props). So a team migrating off the native
bundle restarts every series. The proposal states that cost and the three ways to handle it; it is
the migration's real price, not a footnote.

**Storing the dotted path instead would break this.** Keying on
`system.parallelism.tensor` rather than `tensor_parallel` gives
`32a001e0-9701-5e79-a889-293eed0b95f7` — a different benchmark, and by extension a re-keying of
every serving row ever recorded. Hence the rule that a canonical name is the flat one and the
grouped path is an alias.

### The fullest example

`vllm-serve-full.json` resolves to 2 rows with **20 identity keys** — `accelerator`,
`accelerator_count`, `engine`, `role`, `quantization`, `kv_cache_dtype` and the rest, all flat —
while `arch`, `machine`, `image`, `ci_run_url`, `seed`, `registry_version`, `producer.*`, the three
`native.vllm.*` flags, a `unit.<metric>` for each of the 7 metrics and the stamped `run.validity` /
`run.purpose` stay in `run_props` where nothing hashes them — **21 run props**, counting the
`run.repeat_count` below. Its six cases fold to two rows of `iterations` 600 with
`run.repeat_count` `"3"` derived — an earlier draft authored three-sample arrays in one case instead,
which folded nothing and let the repeat count be self-reported.

Dimensions equal to a registry default (`load_model_type`, `token_count_source`, `warmup_included`,
the pipeline/expert/data parallelism) are stated in the file and **omitted from props**, which is
what lets a newly-required dimension be added without re-keying.

Note what the new dimensions cost: 20 keys against the 10 of `vllm-serve-single.json`, so this is a
**different benchmark** from the minimal one. That is correct — it records strictly more about what
was measured — but it is the re-keying consequence in action, and the reason to state a benchmark's
full dimension set from its first upload.

### The llm-d BR round trip

`llm-d-br-input.json` is a trimmed but **verbatim** subset of the live BR example
(`br_v0_2_example.yaml`, `version: 0.2.1`), with every spelling checked against the live
`br_v0_2_json_schema.json` — which is how the earlier draft's invented `load_type`, `num_requests`,
`input_tokens`, `output_tokens`, `dataset.name` and `model.revision` were found: BR v0.2 has none of
them. `llm-d-br-adapter.json` maps it, and `llm-d-br-imported.json` is the envelope that comes out:
**1 case** with 14 measurements, resolving to one row with **14 identity keys**, **28 run props** and
`iterations` 500. `br_version`, `br_run_uid`, `br_run_eid`, `br_stage`, the two `br_load_tool*` keys
and `failed_requests` ride along as context; BR's `native.args` and `native.envars` flatten to
`native.llm-d.*` and `native.inference-perf.*` run props, so nothing is promoted to a key just to
survive. `registry_version`, `producer.*`, the stamped `run.validity` / `run.purpose` and a
`unit.<metric>` for each of the 9 metrics whose unit is known make up the rest; the five the
`MetricRegistry` does not name and whose names carry no unit suffix — the two `br.*_s_per_token`
metrics, `input_throughput`, `mean_input_length` and `mean_output_length` — carry no `unit.*`. BR's
`run.eid` groups the **stages** of one run rather than its repeats, so the adapter does not fold on
it; repeats arrive as separate reports and are folded by matching identity.

Five dimensions the file states are **omitted from props** as registry defaults
(`token_count_source`, `warmup_included`, the pipeline/expert/data parallelism), and three more are
absent for reasons only the live schema shows: `concurrency` is the bare token `Infinity`, so it is
dropped rather than stored as a huge number; `model_revision` has no BR field at all
(`InferenceEngineModel` declares only `name`); and `output_len` is withheld because
`output_seq_len.distribution` is `gaussian` — only a `fixed` distribution has a single identity
value, so the row carries `output_len_distribution` instead — a dimension the registry gained for
exactly this case, because a gaussian draw around a length and a fixed one are different workloads
that would otherwise share a benchmark. A finite `rate_qps` makes the run `open_loop`, which is
**not** the registry default, so `load_model_type` and `request_rate` are both written and the
derived name gains an `r10` token: `serve_qwen3-0.6b_ds-sampled_tp8_r10_n500_in2148`.

BR's request count maps to `num_prompts`, not to the registry's `num_requests`, which is reserved
for an offline throughput run's own count field. That is the whole interop argument in one key: a BR
import and an identical `vllm bench serve` run have to land on **one** series, and keying the same
count under two names would silently give them two.

It also exercises the reason units belong in a registry. BR reports `time_to_first_token` in
**seconds**, which the registry converts to the canonical `mean_ttft_ms` — trusting the name alone
would have been off by 1000×. Three of its latency metrics are in `s/token`, for which the registry
has no conversion, so they are **not** aliased onto a per-request millisecond metric: the adapter
carries `inter_token_latency` and `time_per_output_token` under BR names with the unit in the name,
and `normalized_time_per_output_token` has no mapping at all and is dropped with a warning.

### Other checks

- Real `vllm bench serve` output carries **no version field** (checked against an actual
  `bench_allseq_c5.json` and `vllm/benchmarks/serve.py`), which is why the format has no
  harness-version field: nothing produces it, so it could only be hand-fed.
- `run_mode` stores `serve`, matching the live rows and `core/metric-context.yaml`, while `serving`
  is accepted on input and rewritten through the registry's `value_aliases`.
  `examples/vllm-serve-legacy-run-mode.json` authors the legacy spelling and resolves to rows that
  are **byte-identical** to `examples/vllm-serve-single.json` — same `benchmark_id`, verified with
  `diff`. Accepting both spellings therefore costs nothing, and no stored row is touched: a
  `benchmark_id` is hashed at write time, so the alias only ever affects new writes.

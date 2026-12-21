# Portable results schema — review package

Draft, for review. The proposal is [`../portable-results-schema.md`](../portable-results-schema.md);
this folder holds the machine-readable parts so reviewers can validate against them.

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
| `examples/sglang-adapter.json` | the same for raw `sglang.bench_serving` output |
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
"cases": [ {"props": {"concurrency": 5, "num_prompts": 200}, "iterations": 200, ...},   // x3
```

```jsonc
// examples/resolved/vllm-serve-repeats-existing.json  -- emitted: 1 row
"iterations": 600,                       // summed
"run_props": {
  "arch": "s390x",
  "run.repeat_count": "3"                // derived here, never authored
}
```

`examples/resolved/sglang-serve-repeats.json` shows the other setting: with `fold: "samples"` the
row keeps `"request_throughput": [1.21, 1.18, 1.24]` instead of one mean, and still reports
`run.repeat_count: "3"`.

Every `BenchmarkResults` example is covered by `results.schema.json`; the sidecar, adapters and the
two registries are sketched here and get their own schemas if the shapes are agreed.

## Checking it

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
Every one of them was resolved through the **real** `offline.benchmark_entries` and
`bundle.generic_entries`, and the `benchmark_id`s below are the derived values, not illustrations.

It rejects what the proposal says it rejects: boolean props and measurements, `null` values, `run.*`
producer keys, `run.trust`, empty `measurements`, an empty `cases` list, unknown top-level keys, and
a wrong `apiVersion`.

### Grouped authoring does not re-key generic-path rows

The point that matters most for adoption. `vllm-serve-single.json` and
`vllm-serve-repeats-existing.json` are authored in the grouped form (`system` / `load`) and still
resolve onto the row already in the store:

| Check | Result |
|---|---|
| derived name equals the uploaded row's name | yes, exactly |
| all 23 metrics carried, `std_*` and `p100_*` included | yes |
| `iterations` 200 for the single run, 600 for the three repeats | yes |
| `run.repeat_count` absent on the single run, `"3"` on the folded one | yes |
| props resolve to the **flat** canonical names, not dotted paths | yes — `model`, `tensor_parallel`, `concurrency`, … |
| **both resolve to `a8cd9900-4e75-53a7-8efa-9a928f43b46f`**, the id already in the store | yes |

The last row is the adoption argument, **but only for rows written through the generic path**
(`convert-vllm` output). Native `kind: vllm` bundle rows are keyed positionally over
`SWEEP_ID_KEYS`, which gives a different id for the same run
(`1f0dae3b-…` native versus `3bdf4202-…` generic), so a team migrating off the native bundle
restarts every series. The proposal states that cost and the three ways to handle it; it is the
migration's real price, not a footnote.

**Storing the dotted path instead would break this.** Keying on
`system.parallelism.tensor` rather than `tensor_parallel` gives
`32a001e0-9701-5e79-a889-293eed0b95f7` — a different benchmark, and by extension a re-keying of
every serving row ever recorded. Hence the rule that a canonical name is the flat one and the
grouped path is an alias.

### The fullest example

`vllm-serve-full.json` resolves to 2 rows with **20 identity keys** — `accelerator`,
`accelerator_count`, `engine`, `role`, `quantization`, `kv_cache_dtype` and the rest, all flat —
while `arch`, `machine`, `image`, `ci_run_url`, `seed`, `registry_version`, `producer.*`, the three
`native.vllm.*` flags and the stamped `run.validity` / `run.purpose` stay in `run_props` where
nothing hashes them. Its six cases fold to two rows of `iterations` 600 with `run.repeat_count` `"3"`
derived — an earlier draft authored three-sample arrays in one case instead, which folded nothing and
let the repeat count be self-reported.

Dimensions equal to a registry default (`load_model_type`, `token_count_source`, `warmup_included`,
the pipeline/expert/data parallelism) are stated in the file and **omitted from props**, which is
what lets a newly-required dimension be added without re-keying.

Note what the new dimensions cost: 26 keys against the 10 of `vllm-serve-single.json`, so this is a
**different benchmark** from the minimal one. That is correct — it records strictly more about what
was measured — but it is the re-keying consequence in action, and the reason to state a benchmark's
full dimension set from its first upload.

### The llm-d BR round trip

`llm-d-br-input.json` is an illustrative BR v0.2 artifact (field spellings per the review's summary
of the BR README, **not** checked against the live schema). `llm-d-br-adapter.json` maps it, and
`llm-d-br-imported.json` is the envelope that comes out: 1 case, resolving to one row with
16 identity keys, carrying `br_version`, `br_run_uid`, `br_run_eid` and `br_stage` as context.
BR's `run.eid` groups the **stages** of one run rather than its repeats, so the adapter does not fold
on it; repeats arrive as separate reports and are folded by matching identity.

It also exercises the reason units belong in a registry: BR reports `time_to_first_token` in
**seconds**, which the metric registry converts to the canonical `mean_ttft_ms`. Trusting the name
alone would have been off by 1000×.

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

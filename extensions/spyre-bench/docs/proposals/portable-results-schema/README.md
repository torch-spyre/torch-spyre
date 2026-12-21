# Portable results schema — review package

Draft, for review. The proposal is [`../portable-results-schema.md`](../portable-results-schema.md);
this folder holds the machine-readable parts so reviewers can validate against them.

| File | What it is |
|---|---|
| `results.schema.json` | JSON Schema (Draft 2020-12) for the `BenchmarkResults` envelope |
| `examples/vllm-serve-single.json` | **start here** — one run, no repeats, targeting a benchmark already in the store |
| `examples/vllm-serve-repeats-existing.json` | the same benchmark measured three times, folded to one averaged row |
| `examples/vllm-serve-sweep.json` | a 3-point vLLM concurrency sweep carrying dimensions the dashboard has no field for (`kv_cache_dtype`, `quantization`, a team-private `x-aiops.trace_window`) |
| `examples/sglang-serve-repeats.json` | an SGLang run measured three times, kept as samples rather than meaned |
| `examples/run-metadata-sidecar.json` | the `RunMetadata` sidecar a launch script writes beside raw harness output |
| `examples/sglang-adapter.json` | a `ResultsAdapter`: reading a new harness shape as a data file, not a converter change |
| `examples/well-known-names.json` | seed `DimensionRegistry` — canonical names, aliases, identity-or-context, stability levels, and the name tokens the derived name is built from |
| **v2, added after the first review** | |
| `examples/v2-vllm-serve-grouped.json` | the grouped envelope: `system` / `load` / `native` blocks, `run_mode` as the benchmark kind, the three required semantics fields, provenance, and `fold: samples` |
| `examples/metric-registry.json` | seed `MetricRegistry` — canonical metric names with `unit`, `higher_is_better`, aliases and a written one-line **definition** each |
| `examples/llm-d-br-adapter.json` | importing an llm-d Benchmark Report, with the identity mapping BR itself does not define |
| `examples/resolved/v2-vllm-serve-grouped.json` | the grouped envelope flattened to `system.*` / `load.*` props — same row shape, same tables |
| `examples/resolved/*.json` | **what spyre-bench emits** for three of the above: the ingest-ready `benchmarks` rows, so input and output can be read side by side |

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

Only the two `BenchmarkResults` examples are covered by `results.schema.json`; the sidecar, adapter
and registry are sketched here and get their own schemas if the shape is agreed.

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

- The schema is valid Draft 2020-12 and both envelope examples validate against it.
- It rejects what the proposal says it rejects: boolean props and measurements, `null` values,
  `run.*` producer keys, `run.trust`, empty `measurements`, an empty `cases` list, unknown
  top-level keys, and a wrong `apiVersion`.
- Resolving `examples/vllm-serve-sweep.json` (defaults merged into each case) produces rows the
  **real ingest validator accepts** — `offline.benchmark_entries` then `bundle.generic_entries` —
  and the three sweep points derive three distinct `benchmark_id`s.
- The dimensions no form field exists for land in identity with no code change:
  `disc_keys` came back as `('concurrency', 'dataset', 'input_len', 'kv_cache_dtype',
  'machine_config', 'max_model_len', 'max_num_seqs', 'model', 'num_prompts', 'quantization',
  'run_mode', 'tensor_parallel', 'x-aiops.trace_window')`, while `arch`, `machine` and
  `machine_notes` stayed out of the hash as run context.
- Real `vllm bench serve` output carries **no version field** (checked against an actual
  `bench_allseq_c5.json` and against `vllm/benchmarks/serve.py`), which is why the format has no
  harness-version field: nothing produces it, so it could only be hand-fed. A team that wants it
  writes `run_props: {"harness_version": "…"}`, which needs no schema change.

### It lands on a benchmark that already exists

`vllm-serve-single.json` and `vllm-serve-repeats-existing.json` were written against a row already
uploaded by the current `convert-vllm`
(`serve_gpt-oss-20b-bf16_ds-trace-db2-32k_mc-spyre-4card_tp4_c5_n200_len32768_seqs32_in200`,
`iterations: 600`, `run.repeat_count: "3"`). Resolving each one reproduces it:

| Check | Result |
|---|---|
| derived name equals the uploaded row's name | yes, exactly |
| **all 23 metrics** are carried, `std_*` and `p100_*` included | yes — the full set of the real row |
| every folded mean equals the uploaded value | yes, to the last bit, for all 23 |
| folded `iterations` equals the uploaded `600` | yes (3 × 200) |
| folded `run_props["run.repeat_count"]` equals `"3"` | yes |
| the single-run file carries no `run.repeat_count`, `iterations: 200` | yes |
| **both resolve to the same `benchmark_id`** — `a8cd9900-4e75-53a7-8efa-9a928f43b46f` | yes |

The three repeat values of each metric are set symmetrically about the uploaded value, so the mean
is exact and a reviewer can check any metric by hand. Note that meaning `std_*` and `p99_*`/`p100_*`
across repeats is approximate — see the `fold` discussion in the proposal.

The last row is the one that matters for adoption: a team moving to this format keeps uploading to
the **same** benchmark, so existing trend lines continue rather than restarting. Repeating a run, or
not repeating it, does not change the identity either.

### What v2's grouped example was checked against

- `examples/v2-vllm-serve-grouped.json` resolves through the real `offline.benchmark_entries` into
  **2 rows with 26 identity keys**, every `system.*` and `load.*` key flattened from the nested
  blocks, and `native.*`, `producer.*`, `image`, `ci_run_url`, `seed` and `registry_version` all in
  `run_props` where nothing hashes them.
- `fold: "samples"` keeps all three repeat values per metric (`p99_ttft_ms: [1608.01, 1701.44,
  1572.9]`) instead of averaging percentiles, with `iterations` 600.
- The derived names come out in the **v1 format**,
  `serving_gpt-oss-20b-bf16_ds-trace-aiops_mc-spyre-4card_tp4_c5_n200_len32768_seqs32_in200`, built
  from the registry's `name_token`/`name_order` rather than hard-coded prop spellings. Without that,
  the v2 rename empties the name — both sweep points came out as bare `serving_gpt-oss-20b-bf16` on
  the first attempt, which is how the problem was found.

No converter or dashboard code is included: this is the format only.

# Portable results schema — review package

Draft, for review. The proposal is [`../portable-results-schema.md`](../portable-results-schema.md);
this folder holds the machine-readable parts so reviewers can validate against them.

| File | What it is |
|---|---|
| `results.schema.json` | JSON Schema (Draft 2020-12) for the `BenchmarkResults` envelope |
| `examples/vllm-serve-sweep.json` | a 3-point vLLM concurrency sweep carrying dimensions the dashboard has no field for (`kv_cache_dtype`, `quantization`, a team-private `x-aiops.trace_window`) |
| `examples/sglang-serve-repeats.json` | an SGLang run measured three times, in the same envelope |
| `examples/run-metadata-sidecar.json` | the `RunMetadata` sidecar a launch script writes beside raw harness output |
| `examples/sglang-adapter.json` | a `ResultsAdapter`: reading a new harness shape as a data file, not a converter change |
| `examples/well-known-names.json` | seed `DimensionRegistry` — canonical names and aliases, so one dimension is not spelled three ways |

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

No converter or dashboard code is included: this is the format only.

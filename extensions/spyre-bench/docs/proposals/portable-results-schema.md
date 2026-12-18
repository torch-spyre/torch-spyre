# Proposal: a portable results schema for LLM serving benchmarks

**Status:** Draft, for review
**Audience:** spyre-bench maintainers, spyre-dashboard maintainers, and any team uploading
LLM-serving benchmark results (vLLM, SGLang, custom wrappers)
**Scope:** the file a producing team writes, and what spyre-bench accepts. No store or table change.

## The problem

A team measures `vllm bench serve`, wants the numbers on the dashboard, and needs dimensions
recorded that their harness never reports — `tensor_parallel`, `max_model_len`, the dataset, the
hardware configuration. Today those are **typed into the dashboard by hand, per upload**, from a
fixed set of nine form fields.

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

## Proposal

One portable envelope, with open prop dictionaries and no per-dimension code anywhere.

Three pieces, each independently useful:

| Piece | Who writes it | Solves |
|---|---|---|
| **A. `BenchmarkResults` envelope** | a team's own wrapper or harness | teams whose tooling can emit our shape directly (SGLang, custom) |
| **B. `RunMetadata` sidecar** | the launch script, beside raw harness output | "we don't want to type the launch params" for raw vLLM/SGLang JSON |
| **C. `ResultsAdapter` profile** | spyre-bench maintainers, once per harness | reading a harness shape we have never seen, with no Python change |

### A. The `BenchmarkResults` envelope

Versioned as an authored kind, like every other spyre-bench resource, so it gets a generated JSON
Schema and validation from the machinery that already exists (`spyre-bench gen-schemas`).

```json
{
  "apiVersion": "bench/v1alpha1",
  "kind": "BenchmarkResults",
  "producer": {
    "harness": "vllm",
    "harness_version": "0.11.0",
    "command": "vllm bench serve --model ... --max-concurrency 5"
  },
  "defaults": {
    "backend": "spyre",
    "props": {
      "model": "unsloth/gpt-oss-20b-BF16",
      "run_mode": "serving",
      "tensor_parallel": 4,
      "max_model_len": 32768,
      "max_num_seqs": 32,
      "dataset": "trace-aiops",
      "machine_config": "spyre-4card"
    },
    "run_props": {
      "arch": "s390x",
      "machine": "spyre-node7",
      "machine_notes": "warm cache"
    }
  },
  "cases": [
    {
      "props": { "concurrency": 5, "num_prompts": 200 },
      "measurements": {
        "request_throughput": [0.6075],
        "output_throughput": [39.485],
        "mean_ttft_ms": [379.49],
        "mean_itl_ms": [120.67]
      },
      "iterations": 200
    },
    {
      "props": { "concurrency": 16, "num_prompts": 200 },
      "measurements": { "request_throughput": [1.81], "mean_ttft_ms": [812.0] },
      "iterations": 200
    }
  ]
}
```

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
on the envelope says what to do with them, defaulting to the `--repeats` behaviour already shipped.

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

The launch script writes it once, next to `bench_all_seq_c5.json`. Upload both, and the nine form
fields are never touched.

#### For vLLM specifically, there may be no need for a sidecar at all

`vllm bench serve` already has an arbitrary key-value escape hatch into its own output. `--metadata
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

So a team can carry every dimension we want **in the raw file**, by adding one flag to the bench
command they already run:

```bash
vllm bench serve ... --metadata tensor_parallel=4 max_model_len=32768 \
    kv_cache_dtype=fp8 dataset=trace-aiops machine_config=spyre-4card
```

What that needs from us is small: `convert-vllm` lifts unrecognised top-level keys into `props`
(opt-in, resolved through the dimension registry) instead of ignoring them. No sidecar, no envelope,
no new form field — and it works with the version of vLLM teams already have.

Two caveats worth noting in review:

- **Every `--metadata` value is a string** (`kvstring[1].strip()`), so `tp=1` arrives as `"1"`. For
  identity that is harmless, because the hash stringifies anyway — but the registry's declared types
  must be used to coerce before anything numeric is done with the value.
- **It is vLLM-specific.** SGLang and custom harnesses still need (A) or (B), so this does not
  replace the envelope; it makes the envelope unnecessary for the single biggest producer.

**Recommendation:** if the team wants one change first, it is this one — reading `--metadata` keys —
not the envelope. It is the shortest path from "they don't want to feed manually" to "they don't."

### C. The `ResultsAdapter` profile

So that a harness we have never seen needs a data file, not a Python change. Declarative, in the
`{key, value | from}` language the `identity.discriminators` block already uses.

```json
{
  "apiVersion": "bench/v1alpha1",
  "kind": "ResultsAdapter",
  "metadata": { "name": "sglang-serve" },
  "detect": { "all_of": ["$.backend", "$.total_throughput"] },
  "run_mode": "serving",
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

Applied:

| Fact | Where | Why |
|---|---|---|
| `model`, `tensor_parallel`, `max_model_len`, `max_num_seqs` | `props` | change the thing being measured |
| `concurrency`, `num_prompts`, `input_len`, `output_len` | `props` | change the workload |
| `dataset`, `machine_config` | `props` | one model on two datasets is two trend lines |
| `arch`, `machine`, `machine_notes` | `run_props` | two hosts of one configuration are one series |
| `harness_version`, `image`, `run.repeat_count` | `run_props` | describe the run, not the measurement |

The failure mode in each direction is worth stating plainly, because neither is loud:

- **A dimension wrongly in `props`** fragments one trend line into many, and the dashboard shows a
  series that stops and a new one that starts.
- **A dimension wrongly in `run_props`** merges measurements that are not comparable into one
  series, which reads as variance.

**Open question for review:** `harness_version` is in `run_props` above, but a vLLM upgrade that
changes scheduling genuinely changes what is measured. The engine's own answer is that a profiled
run "is not the same measurement as an unprofiled one even though it shares the benchmark id", kept
as a run property. Do we follow that, or is `harness_version` identity?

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
- An **unknown** name is accepted and warned, never rejected — a team is never blocked waiting on us.
- A team-private dimension uses a `x-<team>.` prefix (`x-aiops.trace_window`) so it can never
  collide with a future standard name.
- Adding a well-known name is a one-line registry entry and a review, not a release of three repos.

Seed vocabulary: `model`, `run_mode`, `backend`, `tensor_parallel`, `pipeline_parallel`,
`data_parallel`, `max_model_len`, `max_num_seqs`, `concurrency`, `num_prompts`, `num_requests`,
`input_len`, `output_len`, `dataset`, `machine_config`, `quantization`, `kv_cache_dtype`,
`speculative_tokens`, `prefill_chunk_size`.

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
- offer **one** free-form key/value editor for ad-hoc additions, replacing the nine typed inputs.

The nine existing fields stay as a convenience for a one-off upload with no sidecar. They stop
being the only way in, which is what makes the next request a file rather than a pull request.

## Migration

1. **Nothing breaks.** The envelope converts to exactly the rows `convert-vllm` emits today; the
   store sees no new shape, so existing identities and trend lines are untouched.
2. **First and cheapest:** `convert-vllm` lifts `vllm bench --metadata` keys into `props`. Teams
   change a bench command, not a harness, and nothing else in this proposal has to land first.
3. `convert-vllm` gains `--run-metadata <file>` (read a sidecar) and `--props k=v` /
   `--run-props k=v` (open key-values), which together make the nine flags a shorthand rather than
   the vocabulary.
4. SGLang lands as a `ResultsAdapter` file plus an example, with no converter change.
5. The nine dashboard fields stay; the free-form editor and the sidecar attachment are added.

## Deliberately not in this proposal

- **No table or store change.** `benchmarks` / `benchmark_runs` already take open prop maps.
- **No change to the fixed-key profiles.** They cannot absorb new keys without re-keying history;
  new dimensions go through `generic`.
- **No implementation.** This is the format, for review, before any code moves.

## Who writes each field

Worth being explicit, because "the harness reports it" is often false:

| Field | Written by | Available today? |
|---|---|---|
| metrics, `iterations`, `concurrency`, `num_prompts`, `model` | the harness, in its own output | yes |
| launch params (`tensor_parallel`, `max_model_len`, …) | the launch script, via `--metadata`, a sidecar, or the envelope | **only if the team passes them** — vLLM's client never reports them |
| `dataset`, `machine_config` | the launch script or the uploader | as above |
| `producer.harness_version` | the team's wrapper, from `vllm.__version__` / `sglang.__version__`, or `--metadata version=…` | **no** — verified: real `vllm bench serve` output has no version field at all |
| `arch`, `machine` | the launch script, or the dashboard form | partly |
| `run.repeat_count`, `source_file`, `upload_id` | spyre-bench and the ingest | yes, derived |

`harness_version` is authored **once**, in `producer.harness_version`; the converter copies it into
`run_props`. A producer never writes it in both places.

## Review questions

1. Is the `props` / `run_props` rule above the right line, and is `harness_version` on the right
   side of it?
2. Should an unknown prop name warn (proposed) or fail? Warning keeps teams unblocked; failing
   keeps the vocabulary clean.
3. Is `x-<team>.` the right escape hatch for private dimensions, or should everything be registered?
4. Do we want `fold` in the envelope, or should repeat handling stay a converter flag?
5. Who owns the well-known-name registry, and what is the SLA for adding one?

## Appendix

- `portable-results-schema/results.schema.json` — draft JSON Schema (Draft 2020-12) for the envelope
- `portable-results-schema/examples/` — a vLLM sweep, an SGLang run, a sidecar, and an adapter

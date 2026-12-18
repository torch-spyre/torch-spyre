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
`sglang.bench_serving`), get its JSON, and then post-process it into their own shape — which is what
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

The resolved rows are shown in `portable-results-schema/examples/resolved/` **for review only**, so
the correspondence can be checked. A team neither writes nor uploads one.

Resolution belongs in spyre-bench rather than in each team's script, for two reasons that matter:

- **Name derivation must be one implementation.** If every team derives its own names, they drift
  from the props they are supposed to describe, and the guarantee that a name cannot contradict its
  props is lost.
- **`run.repeat_count` must not be self-reported.** It is trustworthy only because the resolver
  counts the cases that folded; this is why the schema forbids `run.*` in an authored file.

#### Neither upload path accepts the envelope yet

Worth stating plainly, because it is the actual work item:

- The ingest's `offline.benchmark_entries` requires a top-level `{"benchmarks": [...]}` list and
  **refuses** a `BenchmarkResults` file outright.
- The dashboard's `_json_kind` sniffer tests for `kind == "Result"` with a `bench/` apiVersion, then
  for a `benchmarks` list. An envelope matches neither, so it falls through to the `vllm` default
  and is **misclassified**, silently.

So the minimum to make the envelope uploadable is: the resolver, plus one `_json_kind` branch that
recognises `kind: BenchmarkResults`. Until both exist, the only uploadable form is the resolved one.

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
  "producer": {
    "harness": "vllm",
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

A producer therefore never writes the repeat count: `run.*` is rejected by the schema, and
`run_props["run.repeat_count"]` appears only on the **emitted** row, derived from how many cases
folded. A file cannot claim three repeats while carrying one. See
`portable-results-schema/examples/resolved/` for the authored-versus-emitted pair.

**`fold: mean` is approximate for dispersion metrics, and the spec should say so.** A serving run
reports `std_*`, `p99_*` and `p100_*` alongside the means, and the mean of three runs' `std_ttft_ms`
is **not** the standard deviation of the pooled 600 requests — nor is the mean of three p99s the p99
of the pooled set. The arithmetic is applied uniformly because the raw per-request samples are not
in the file to do better. This is what `convert-vllm --repeats` already does today, so it is not a
new behaviour, but a reader comparing `std_*` across a folded and an unfolded row should know they
are not the same statistic. Where the spread across repeats is the thing of interest, `fold:
samples` keeps every repeat's value and lets the store compute over them.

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

The launch script writes it once, next to `bench_all_seq_c5.json`. Upload both, and the nine form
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

It is worth supporting opportunistically — `convert-vllm` lifting unrecognised top-level keys into
`props` is cheap, and it means a team that *has* used `--metadata` is not punished for it. But the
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
| `run.repeat_count`, `image` | `run_props` | describe the run, not the measurement |

### Adding a prop to an existing benchmark re-keys it

The most important operational consequence of the whole design, and the one to read twice.

Because the generic path hashes **every** prop (`disc_keys = tuple(sorted(props))`), adding a
dimension to a benchmark that is already being uploaded gives it a **new `benchmark_id`**, and its
trend line restarts. Measured on the example in this folder:

| Props | `benchmark_id` |
|---|---|
| the 10 props of `vllm-serve-single.json` | `a8cd9900-4e75-53a7-8efa-9a928f43b46f` |
| the same 10 **plus** `kv_cache_dtype: "fp8"` | `1914e503-d112-556b-87dc-bf9cc26c36c7` |
| the same 10 **plus** `x-aiops.trace_window` | `21d22caf-a3b2-5649-8e3f-43cf17d4edef` |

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
2. **First:** publish the schema and a reference post-processor, and teach `spyre-bench` to read a
   `BenchmarkResults` file into ingest rows. A team's custom JSON becomes compliant by changing
   their post-process step — the only thing that has to move for the first team to be unblocked.
3. `convert-vllm`'s output becomes `BenchmarkResults` (see review question 0), so the fallback route
   and the team route share one format and one resolver.
4. `convert-vllm` gains `--props k=v` / `--run-props k=v`, making the nine flags a shorthand rather
   than the vocabulary.
5. SGLang lands as a `ResultsAdapter` file plus an example, with no converter change.
6. The nine dashboard fields stay; the free-form editor and the envelope attachment are added.
7. Optional, only if asked for: the `RunMetadata` sidecar, and lifting `--metadata` keys from raw
   files for teams that already used them.

## Deliberately not in this proposal

- **No table or store change.** `benchmarks` / `benchmark_runs` already take open prop maps.
- **No change to the fixed-key profiles.** They cannot absorb new keys without re-keying history;
  new dimensions go through `generic`.
- **No implementation.** This is the format, for review, before any code moves.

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
3. Should an unknown prop name warn (proposed) or fail? Warning keeps teams unblocked; failing
   keeps the vocabulary clean.
4. Is `x-<team>.` the right escape hatch for private dimensions, or should everything be registered?
5. Do we want `fold` in the envelope, or should repeat handling stay a converter flag?
6. Who owns the well-known-name registry, and what is the SLA for adding one?

## Appendix

- `portable-results-schema/results.schema.json` — draft JSON Schema (Draft 2020-12) for the envelope
- `portable-results-schema/examples/` — a vLLM sweep, an SGLang run, a sidecar, and an adapter

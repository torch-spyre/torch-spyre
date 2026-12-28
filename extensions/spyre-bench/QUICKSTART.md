# spyre-bench in fifteen minutes

A short orientation. The reference is [`docs/README.md`](docs/README.md), the guides are
[`docs/dev/`](docs/dev/README.md) and [`docs/user/`](docs/user/README.md); read those when you need
detail. This page is what you need to find your way around.

## What it is

A **catalog engine for benchmarks**. You write YAML that says *what to measure*; the engine checks
it, works out which cases that implies, decides which ones to run, runs them, and hands the raw
output to the ingest. It stores nothing itself and it judges nothing: verdicts come from the results
store, and a verdict never blocks a merge.

```text
definitions          plan.json            raw output            rows            verdict
(YAML, versioned) -> run / reuse / skip -> one dir per case -> in the store -> pass / regressed
```

Two properties explain most of the design:

- **Identity is derived, never minted.** A case is identified by what it asks for. Change an input
  and you have a new benchmark with a new history — which is why `spyre-bench ids` exists and why
  every repo pins its ids in a golden table.
- **A definition never says *when*.** Cadence, priority and queues belong to whoever invokes the
  engine. A definition carries at most a cost hint (`est_hours`).

## Where the benchmarks live

This is the part that changed most recently, so start here.

The engine **ships the benchmarks**, as versioned folders called **bundles**. A product repo does not
write Benchmark files; it *adopts* a bundle and supplies the half that is its own.

```bash
spyre-bench suites                 # which bundles this install ships
spyre-bench suites --path kernel-ops
```

| Bundle | What it measures |
|---|---|
| `kernel-ops` | one Benchmark per operator (matmul, softmax, attention, …) with its shape matrix |
| `model-layer` | a model or one block, in prefill / decode / generate — the model is a **slot** |
| `llm-eval` | one quality case for each combination of an `eval_models` row and an `eval_tasks` row |

The split never moves:

| The bundle owns (portable) | The repo owns (yours) |
|---|---|
| shapes, the config × mode grid, loads | the `run.command` that executes a case |
| which metrics a case reports | the `System` — which library or engine is under test |
| Models, Datasets and their sha256 digests | the ingest `identity` block your rows already use |
| | the **slot rows** — which models you actually run |

A **slot** is a hole the bundle leaves because it cannot know the answer. `model-layer` doesn't know
your models, so you supply one row each:

```yaml
# <your repo>/benchmarks/project.yaml
  adopts:
    - bundle: model-layer
      version: '0.1'
      defaults:
        models:                                  # the suite name
          workload: {load: {executor: iterations, iterations: 20}}
          run: {command: [python3, tools/run_case.py, --model, '{case.model}', ...]}
          identity: {mode: ingest, profile: kernel, discriminators: [...]}
      slots:
        models:
          - {name: granite, model: granite, tier: core, est_hours: 0.3}
```

Defaults are merged **under** each Benchmark, so anything the Benchmark sets still wins.

## Try it, with no hardware and no store

Everything below is offline and card-free. From `extensions/spyre-bench`:

```bash
uv pip install .                      # or: uv pip install ".[jsonschema]" for full validation

spyre-bench suites                    # the bundles
spyre-bench catalogs                  # the shared Models/Datasets/Stores they refer to
spyre-bench catalogs --models         # and what each declares: also --datasets, --environments

C=$(spyre-bench catalogs --path llm)
spyre-bench validate examples/real-perf-suite --central "$C"
spyre-bench ids      --catalog examples/real-perf-suite --central "$C"
spyre-bench explain  matmul_decode-n4096 --catalog examples/real-perf-suite --central "$C"
```

`examples/real-perf-suite` is a copy of torch-spyre's own catalog: **two files**, 25 cases. That is
the point of the bundles — `validate` reports 25 cases from a catalog that contains no Benchmark at
all.

Then plan and run a case for real, against a demo catalog whose command is a stub:

```bash
spyre-bench plan --catalog examples/run-demo --central examples/central \
    --purpose nightly --arch x86_64 --reference-node \
    --subject-id 9b8e17c5-d204-5f60-8a31-2c7f90e4b1d2 --out plan.json
spyre-bench run --plan plan.json --catalog examples/run-demo --central examples/central \
    --workdir examples/run-demo --out out
```

## Nightly and weekly, end to end

A **Selection** is a named set of cases. It is the whole difference between a nightly and a weekly
run: the engine has no idea which is which, and the invoker supplies `--purpose` so the rows record
who asked.

torch-spyre's Selections, and what each plans today:

| Selection | Cases | Used for |
|---|---|---|
| `smoke` | 1 | a pull request; never ingested |
| `ops-sanity` | 10 | the cheapest operator set a PR may ask for |
| `ops-core` | 19 | **nightly** |
| `models-core` | 6 | the model-level cases on their own |
| `perf-core` | 25 | operators and models together, one perf report |
| `ops-extended` | 19 | **weekly** — every declared operator |

From a product repo, through its Make wrappers (hardware-free up to `bench-run`):

```bash
make bench-list                                     # the cases and their stored ids
make bench-validate                                 # the catalog resolves
make bench-explain CASE=matmul_decode-n4096         # one case, fully resolved

make bench-plan BENCH_SELECTION=ops-core  BENCH_PURPOSE=nightly   # what tonight would run
make bench-plan BENCH_SELECTION=ops-extended BENCH_PURPOSE=weekly # what the weekend would run

make bench-run  BENCH_SELECTION=ops-core BENCH_PURPOSE=nightly \
                BENCH_SUBJECT_ID=<build uuid> BENCH_INGEST=1      # needs cards
make bench-verdict                                  # what the store decided
```

Or with the engine directly, which is what the Make targets do:

```bash
spyre-bench plan --catalog benchmarks --purpose weekly --select ops-extended \
    --arch x86_64 --subject-id <build uuid> --out plan.json
```

**Nothing in the catalog says "nightly".** `ops-core` is a set of cases; a CI schedule decides it
runs at night, and `--purpose nightly` records that on the rows so a scheduled run can be told from
an ad-hoc one. Changing the cadence is a change to the CI job, never to a definition.

To rehearse the whole flow with no cards and no store at all:

```bash
make bench-nightly-smoke        # plan -> run -> verdict -> report through a stub
```

## Results measured somewhere else

A run the engine never orchestrated still belongs on the dashboard. `convert-vllm` takes what
`vllm bench {latency,throughput,serve} --output-json` wrote and emits the generic `benchmarks`
results shape, so no field has to be renamed by hand to match `benchmarks` / `benchmark_runs`.

```bash
# Simplest: the model is read from the record's own model_id, printed to stdout
spyre-bench convert-vllm bench_allseq_c5.json --arch s390x

# Write one results file per input, ready to hand to the ingest
spyre-bench convert-vllm bench_allseq_c5.json --arch s390x --out results/
#   -> results/serving_gpt-oss-20b-bf16_c5_n200.json

# Name the launch parameters the client cannot see, to match a catalog case exactly
spyre-bench convert-vllm serve.json \
    --model qwen05b --tensor-parallel 1 --max-model-len 4096 --max-num-seqs 4 \
    --arch s390x --out results/
#   -> results/serving_qwen05b_tp1_c16_n100_len4096_seqs4.json

# Merge several runs into one results file
spyre-bench convert-vllm run1.json run2.json --arch s390x --out results/benchmarks.json

# Say which dataset the prompts came from and where it ran
spyre-bench convert-vllm serve.json --dataset trace-cics --machine-config spyre-4card \
    --machine spyre-node7 --machine-notes "warm cache" --arch s390x --out results/
#   -> results/serving_gpt-oss-20b-bf16_ds-trace-cics_mc-spyre-4card_c5_n200.json

# The same run measured three times: fold the repeats into one three-sample row
spyre-bench convert-vllm run1/bench_all_seq_c5.json run2/bench_all_seq_c5.json \
    run3/bench_all_seq_c5.json --repeats --tensor-parallel 4 --arch s390x --out results/
#   -> one results/serving_..._tp4_c5_n200.json, each metric carrying all three
#      values, iterations 600, run_props["run.repeat_count"] = "3"

# What this package ships, as the dashboard's cards and the converter's picker read it. Most Models
# carry no description; the listing reports an empty one rather than inventing text.
spyre-bench catalogs --datasets --json
spyre-bench catalogs --models --json
spyre-bench catalogs --environments --json
```

`--dataset` and `--machine-config` are part of the benchmark's identity (`props`), so one model on
two datasets — or on two card counts — stays two trend lines; both also name-token (`ds-…`, `mc-…`),
so the results files do not collide. `--machine` and `--machine-notes` are run context
(`run_props`) and never split a series. Any dataset name is accepted; the packaged catalog's are
just the defaults.

`--repeats` folds inputs that convert to the **same** benchmark — same model, same launch
parameters, same client dimensions — into one row. What makes two files repeats is that identity,
never their filename: a script run three times writes one name three times, and the dashboard
renames duplicate uploads apart before the converter sees them. A dimension the records disagree on
(a different `max_concurrency`, say) makes them separate benchmarks, and they stay separate rows.

A folded metric keeps every repeat's value as a sample, `iterations` is their sum, and the count
lands in `run_props["run.repeat_count"]` — run context, so three repeats today and four next week
stay one trend line. The store means a multi-sample metric for display, so the headline number is
the one a mean would show and the spread survives to be read as `cv_pct`. `--repeat-metrics mean`
averages them in the file instead, which is the one number the file itself then states. This
default matches the `fold: samples` of the portable results envelope, so a configuration lands the
same whichever path it arrived by.
A metric only some repeats measured (a run's `--metric-percentiles` decide which percentiles it
has) is still folded, over the repeats that measured it, and named on stderr.

Without `--repeats`, two inputs converting to one benchmark are refused rather than written as two
rows: the store would merge them with their samples concatenated and say nothing.

Converted rows are a `benchmarks` bundle, not this engine's own `bench` one, so the ingest seals
them (`spyre-bench upload` seals a directory of engine `Result` files instead). Seal, then upload
the sealed bundle, or attach it on the dashboard upload page:

```bash
python -m spyre_clickhouse_ingest results --offline --benchmarks-dir results/ \
    --component spyre-inference --trigger-type bench --arch s390x \
    --artifact-id <build uuid> --out bundle.tgz
spyre-bench upload bundle.tgz --apply      # already sealed: --arch and --test-type are its own
```

Two things the benchmark client cannot tell you, and one it can:

- **It never reports the server's launch parameters.** `--tensor-parallel`, `--max-model-len`,
  `--max-num-seqs`, `--input-len` and `--output-len` come from flags, and a dimension nobody gave is
  left out of the name and the props rather than defaulted — a fabricated `tp1` would key a
  four-card run as a one-card one.
- **It does report concurrency and prompt count.** `max_concurrency` and `num_prompts` are read off
  the record, so `_c5_n200` needs no flag.
- **Every dimension is a prop, not just a name token.** The `benchmarks` kind keys a benchmark over
  all of its props, so two models converted under one reused `--name` stay two benchmarks. This is
  the difference from uploading the raw file as `kind: vllm`, which keys on the filename alone and
  merges them.

## The kinds you will actually meet

There are sixteen; these seven cover most reading.

| Kind | In one line |
|---|---|
| `Project` | the catalog root: component name, packs, the bundles it adopts, series labels |
| `Suite` | a folder of Benchmarks and its policy (`perf` or `quality`) |
| `Benchmark` | a *template*; its `matrix` or `variants` expand into **cases** |
| `System` | what is under test — library, engine, precision, tensor-parallel size |
| `Workload` | the load put on it: inputs, executor, SLO. Names no hardware |
| `Environment` | the hardware *request* (one card, four cards), not a host |
| `Selection` | a named set of cases, by list or by selector |

## Where things are

| Path | What |
|---|---|
| `spyre_bench/suites/` | the benchmark bundles (`spyre-bench suites`) |
| `spyre_bench/catalogs/` | shared Models, Assets, Datasets, Stores (`spyre-bench catalogs`) |
| `spyre_bench/packs/` | the vocabulary: workload and system types, metrics, device classes |
| `spyre_bench/engine.py` | registry, validation, case expansion, identity, plan, reuse |
| `spyre_bench/core/schemas/` | generated JSON Schemas — edit `gen_schemas.py`, never the JSON |
| `examples/` | synthetic catalogs; `examples/real-*` mirror the real product catalogs |
| `tests/golden/` | pinned engine ids and the ingest conformance table |

## Three things that will catch you out

1. **A non-editable install runs the old code.** If `spyre-bench` is installed rather than on your
   path from a checkout, your edits do nothing. Use `PYTHONPATH=. python -m spyre_bench …` from
   `extensions/spyre-bench`, or install with `-e`.
2. **`--central` composes, it does not replace.** The shared catalog and a deployment's own are both
   passed; dropping the shared one leaves every Model and Environment reference dangling.
3. **A case name may contain `/`.** `granite/config=full-model/mode=prefill-only` is one case, not a
   path. The engine slugs it for directories (`planfile.slug`); never use a case name as a filename.

## Next

| You want to | Read |
|---|---|
| add or change a benchmark | [`docs/dev/02-define-a-benchmark.md`](docs/dev/02-define-a-benchmark.md) |
| see a real nightly and weekly catalog | [`docs/dev/12-worked-example-nightly-weekly.md`](docs/dev/12-worked-example-nightly-weekly.md) |
| run one and read the result | [`docs/user/run-locally.md`](docs/user/run-locally.md), [`docs/user/reading-results.md`](docs/user/reading-results.md) |
| teach the engine a new kind of system | [`docs/dev/07-write-a-pack.md`](docs/dev/07-write-a-pack.md) |
| the identity rules and the `run` contract | [`docs/README.md`](docs/README.md) |

All example values here are synthetic; no measurement in `examples/` is real.

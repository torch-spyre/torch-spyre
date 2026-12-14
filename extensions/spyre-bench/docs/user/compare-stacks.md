# Comparing the torch-spyre and sendnn stacks

The same benchmark, measured on the new stack and the old one, so a ratio between
them means something. This page is how to run it and how to read the result.

## What the two backends are

| `backend` | Stack | Where it runs |
|---|---|---|
| `spyre` | torch-spyre (new) | the existing GHA card-runner legs |
| `sendnn` | `torch_sendnn` (old) | a warm pod in `torch-spyre-cicd` |

Both land on the **same `benchmark_id`**. That is deliberate: the stored id comes
from the ingest's derivation over component, name and discriminators, and `backend`
is the engine's declared comparison axis, which is never hashed. So the two stacks
are two rows of one benchmark, not two benchmarks.

## Who owns what

This repo owns the workload (`deploy/sendnn/` and the orchestrator).
**spyre-frameworks owns the quota, the Kueue queues and the claim shapes** — the
split its own docs draw for every non-CI card user. So the Deployment uses the
shared `spyre-x1` claim template and carries `kueue.x-k8s.io/queue-name: dev`,
both published into `torch-spyre-cicd` from there.

That label is not optional. A card pod without it is invisible to Kueue, which
then over-admits CI quota against cards that are really taken; `policy.yaml` sets
`non_ci_cards: 0`, so nothing allows for one. Raising `replicas` is a quota
conversation with the frameworks owners, not a local edit.

## Running the old stack

The pod holds a card while it is up, so bring it up for a campaign and put it down
after. From a machine logged in to the cluster:

```bash
S=extensions/spyre-bench/scripts/sendnn_bench.py

python3 $S up                                     # apply, wait for a Ready replica
python3 $S provision --suite ~/spyre-perf-suite   # once per PVC; survives restarts
python3 $S run --ops-only --out sendnn-results
python3 $S down                                   # release the cards
```

`provision` copies a checkout in rather than cloning, because this cluster cannot
reach `github.ibm.com`. It lands on a PVC, so a replica restart does not lose it.

In CI the same thing runs as a job of `bench-on-demand`, selected by asking for a
`sendnn-*` Selection:

```bash
gh workflow run bench-on-demand.yml -f selection=sendnn-core -f clickhouse_env=dev
```

It needs two repository secrets, `OC_SENDNN_TOKEN` and `OC_SERVER`.

Nothing else: the leg registers the image it actually ran as its own subject, by
digest (`artifacts ensure --origin upstream`, which resolves an existing record
and only writes when there is none). So the subject follows the image rather than
a variable someone has to remember to update when the tag moves.

## Reading the comparison

`v_benchmark_backend_compare` with `pairing = 'cross_run'`:

```sql
SELECT name, metric, value, baseline_value, ratio, gap_hours
FROM v_benchmark_backend_compare
WHERE pairing = 'cross_run' AND component = 'torch-spyre'
ORDER BY gap_hours;
```

`value` is the new stack, `baseline_value` the old, so `ratio` below 1 means
torch-spyre is faster. `gap_hours` is how far apart the two runs were.

## Two things that will catch you out

**The pairing window is 7 days.** The view joins a torch-spyre run to the newest
sendnn run at or before it, and only within a week. Run the sendnn leg less often
than that and the comparison rows do not go stale — they *disappear*, with nothing
anywhere saying why. This is the main way the comparison goes quiet.

**A ratio is an indication, not a controlled measurement.** The two stacks run in
different pods, on different nodes, at different times. `gap_hours` bounds the time
skew; nothing bounds host variance. Treat a few percent as noise.

## Which stack a row came from

Two independent markers, both set by the ingest from the report itself:

| Marker | Value for the old stack |
|---|---|
| `benchmark_runs.backend` | `sendnn` |
| `props['report_kind']` | `perf-suite-sendnn-txt` |

Prefer `backend` for queries: it is a real column and part of the table's sort key
(`ORDER BY (component, run_id, benchmark_id, backend)`), and it is what the
comparison view joins on. `report_kind` is independent provenance — which producer
format the row came from — so the two agreeing is a useful cross-check.

There is deliberately no second spyre-bench catalog for the old stack. A `System`
with `backend: sendnn` would also put the stack in `props['system.backend']`, but
it would need its own catalog root — a catalog is read recursively and holds
exactly one Project — and the column above already answers the question.

## Scope

Operator benchmarks only, today. Model-level (`--hf-only`, for `hf-adapters`) uses
the same pod and script. Throughput comparison for `spyre-inference` needs more:
its old-stack counterpart is a separate repository, and the vLLM ingest currently
hardcodes `device: spyre`, so a vLLM run cannot yet be tagged as the old stack.

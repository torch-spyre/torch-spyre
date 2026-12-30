# Comparing the torch-spyre and sendnn stacks

The same benchmark, measured on the new stack and the old one, so a ratio between
them means something. This page is how to run it and how to read the result.

## What the two backends are

| `backend` | Stack | Where it runs |
|---|---|---|
| `spyre` | torch-spyre (new) | the existing GHA card-runner legs |
| `sendnn` | `torch_sendnn` (old) | warm pods in `torch-spyre-cicd` |

Both land on the **same `benchmark_id`**. That is deliberate: the stored id comes
from the ingest's derivation over component, name and discriminators, and `backend`
is the engine's declared comparison axis, which is never hashed. So the two stacks
are two rows of one benchmark, not two benchmarks.

And they must be the same **benchmark**, not just the same backend column. Asking
for the old stack does not change what is measured: the leg resolves the selection
you named through the very engine the plan uses, then keeps only that selection's
sections of the report. A ratio is otherwise a ratio between two different sets of
work, which is worse than no ratio at all.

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

# The cases to measure, from the same catalog the new stack's plan reads
make bench-cases BENCH_SELECTION=ops-core > cases.json

python3 $S run --cases-file cases.json --out sendnn-results
python3 $S down                                   # release the cards
```

Without `--cases-file` it measures whatever the suite runs and records all of it,
which is the legacy behaviour and is only what you want for a one-off look.

`provision` copies a checkout in rather than cloning, because this cluster cannot
reach `github.ibm.com`. It lands on a PVC, so a replica restart does not lose it.

In CI it is one more thing a benchmark run can ask for, beside `reuse` and `tier`:

```bash
# the new stack on ops-core, and the old stack on the same 19 cases
gh workflow run bench-on-demand.yml -f selection=ops-core -f sendnn=true -f clickhouse_env=dev
```

On a pull request, `/spyre-bench ops-core sendnn=true`. From the Launch page, the
"Also measure the sendnn stack" box. From the ops queue,
`run bench=torch-spyre:ops-core arch=amd64 sendnn=true`. A scheduled cell asks with
`sendnn: true` in `pipelines/config/bench/jenkins-binding.yaml`.

It is **additive**. The new stack is measured either way; this adds the second set of
rows. There is no way to ask for the old stack *instead*, because a sendnn number
with nothing to compare it to is not what anyone wants.

It needs two repository secrets, `OC_SENDNN_TOKEN` and `OC_SERVER`.

### A model per shard

Models are measured one per GHA job, each on its own replica, because a long model
list run end to end in one pod makes one model's memory footprint the next model's
problem. The leg sizes the pool to the selection (`sendnn_bench.py scale`, one
replica per shard, floored at 2 and capped by `SENDNN_MAX_REPLICAS`) and each shard
claims a replica by label, so two shards never measure on one card — which would
perturb both. Operators stay in one shard: they are a single suite invocation
however many are selected. Once the last shard is done a final job shrinks the
pool back to the manifest's floor (`sendnn_bench.py shrink`), so a wide selection
does not leave its surplus cards checked out; it stands down while any replica is
still claimed, so a concurrent run keeps the card it is measuring on.

The cap is a guard, not a quota grant. Cards come from the shared `spyre-x1` claim
and the `dev` Kueue queue, so replicas above what that queue admits sit `Pending`
and the shards simply queue for the ones that exist.

A fork pull request cannot run this leg at all: it needs cluster credentials, and
`bench-on-demand-fork.yml` references no secrets by design. It says so rather than
dropping the request silently.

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

**Operators** pair end to end. **Models** pair for `granite` and nothing else yet,
and the reason is in the perf suite rather than here: it looks for a sendnn
counterpart file by rewriting `_tsp_` to `_sendnn_`, which matches `granite_*_tsp_*`
only — an hf-adapters model file is named `*_torch-spyre.txt`, so its sendnn column
is `N/A` and the filter drops it. Such a case is listed in the run summary under
"selected but not measured on the old stack", so a short report reads as that rather
than as a broken run. Widening it is a spyre-perf-suite change.

Model rows pair at all only because the ingest splits the layer and the run mode back
out of the one config string the suite packs them into
(`bs1_pl512_prefill_only_full_model` → `config_name=full_model`,
`run_mode=prefill_only`). Those two are what the stored id hashes, and `report.xml`
has always carried them as separate `config__`/`mode__` tags, so before the split a
sendnn model row landed on an id no torch-spyre row shared and the model half of the
comparison joined nothing. A config string naming no mode keeps its whole name: it
cannot be attributed to a mode, and renaming it alone would move its stored id
without making it pair with anything.

Throughput comparison for `spyre-inference` needs more: its old-stack counterpart is
a separate repository, and the vLLM ingest currently hardcodes `device: spyre`, so a
vLLM run cannot yet be tagged as the old stack.

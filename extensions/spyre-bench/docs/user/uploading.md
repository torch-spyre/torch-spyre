# Uploading results

Results reach the store through one writer, whichever way they arrive. How they arrive decides their **trust**; trust is
derived by the server from the channel, never written by the uploader.

| Channel | Who | Trust | Status |
|---|---|---|---|
| CI writes directly after a run | automation | `ci` | Available |
| Dashboard upload page | any signed-in person | `lab` or `external` (per account) | Available for the existing result kinds; the `bench` kind is Pending |
| Command line (`results --offline`, `--upload`, `--from-bundle`) | person with access | by channel | Available for existing kinds |
| Programmatic API with a token | a script | by channel | Planned |
| Results inbox relay | people without direct access | by channel | Available, with a fix Pending |
| Offline (air-gapped) bundle | a site with no connection | `external` | Pending, see below |

Only `ci` data can set baselines or references. A `lab` or `external` upload is stored, labelled, and appears pending
review where the deployment requires it.

## Dashboard

1. Sign in and open the upload page.
2. Pick the result kind and attach the file or bundle.
3. Submit; the upload shows as pending, then published, or rejected with a reason.
4. You can retract your own upload while it is pending or published.

## Command line

```bash
# build a sealed bundle from raw results (works offline)
python -m spyre_clickhouse_ingest results --offline --out bundle.tgz ...
# check it offline (Pending: --validate-only ships with the air-gapped tooling)
python -m spyre_clickhouse_ingest results --from-bundle bundle.tgz --validate-only
# upload it: the dashboard/inbox route, which keeps an upload record
python -m spyre_clickhouse_ingest results --upload bundle.tgz --wait
```

`--from-bundle` (with `--dry-run` or `--strict`) is the step the relay or the dashboard runs *on the server side*: it
writes straight to the database and needs database credentials. Use it only if you are the operator of that database;
everyone else uses `--upload` or the dashboard.

Exit codes: 0 ingested or duplicate, 1 failed (retry), 2 rejected, 3 incomplete. Re-sealing the same raw results
creates a new bundle (it carries a timestamp); retry the same bundle file instead.

## Results from a vLLM run the engine never orchestrated

A `vllm bench` run measured outside spyre-bench still uploads, without renaming a field by hand:

```bash
spyre-bench convert-vllm bench_allseq_c5.json --arch s390x --out results/
python -m spyre_clickhouse_ingest results --offline --benchmarks-dir results/ \
    --component spyre-inference --trigger-type bench --arch s390x \
    --artifact-id <build uuid> --out bundle.tgz
spyre-bench upload bundle.tgz --apply
```

`convert-vllm` emits the generic `benchmarks` shape, which keys a benchmark over every prop it
carries — so the model stays part of its identity. Uploading the raw file as `kind: vllm` instead
keys it on the filename alone, and two models uploaded under one filename merge into one series.
Pass `--tensor-parallel`, `--max-model-len`, `--max-num-seqs`, `--input-len` and `--output-len` for
the launch parameters the benchmark client never reports; see
[`../../QUICKSTART.md`](../../QUICKSTART.md). Say where the prompts came from with `--dataset`, and
name the hardware with `--machine-config` — both key the benchmark, so one model on two datasets is
two series. `--machine` and `--machine-notes` record the host and free notes as run context without
splitting a series. Any dataset name is accepted; `spyre-bench catalogs --datasets` lists the ones
this package ships, and the dashboard's upload page offers the same defaults plus an Other field.

### What a converted run is trusted for

Nothing orchestrated these results: there is no placement probe behind them, no environment
fingerprint, and no validity policy judged them. So every converted row is stamped
`run.validity=external` and `run.purpose=upload`, and that has two deliberate consequences:

- **It builds no baseline.** Baselines are built only from the purposes in
  `benchmark_baseline_purposes` (`nightly`, `weekly`, `merge`), so a converted run never becomes the
  median later runs are judged against. This is the part that matters: an *absent* purpose counts as
  eligible, which is why the converter states one rather than leaving it off.
- **It supports no regression on its own.** `external` ranks below `unqualified_env`, so a
  `regressed` on a converted run is capped at `suspected` with reason `validity_external`.

`--purpose nightly|weekly|merge` overrides the first of those, for a run you really did orchestrate as
one of those — the validity stays `external` either way. There is no `--validity` or `--trust` flag:
`run.trust` is assigned by the receiving channel and a results file carrying one is refused, and a
producer asserting its own trustworthiness is what these caps exist to prevent.

### The same run measured more than once

`--repeats` folds inputs that convert to the same benchmark into one row — metrics meaned,
`iterations` summed, the count recorded as `run_props["run.repeat_count"]`:

```bash
spyre-bench convert-vllm run1/bench.json run2/bench.json run3/bench.json \
    --repeats --tensor-parallel 4 --arch s390x --out results/
```

Repeats are recognised by that identity, not by filename, so the usual case — one script writing
one filename three times — works. `--repeat-metrics samples` keeps each repeat's value rather than
meaning them; the store means a multi-sample metric for display either way. Without the flag, two
inputs converging on one benchmark are refused, because writing them as two rows lets the store
merge them silently. On the dashboard's **Convert vLLM JSON** tab the same thing is the
*Average repeats of one run* checkbox.

## Air-gapped sites

A site with no connection collects results, seals them into a bundle, verifies it offline, transfers it, and a
connected person uploads it. The full procedure, checklist and trust rules are in the air-gapped results guide and
checklist (**Pending** cross-reference: `air-gapped-results.md` and `air-gapped-checklist.md` appear in this folder
when the air-gapped documentation merges).

## Before you upload

- Use the engine's own output rather than hand-made rows: the engine records environment, placement and validity.
- Redact: bundles must not contain tokens or internal hostnames; the sealing tool can redact (**Pending**: the `--redact-*` options ship with the air-gapped tooling).
- Use a development database for experiments.

## When it fails

| Symptom | Fix |
|---|---|
| rejected: malformed | run `--validate-only` and read the message |
| duplicate | the same run was already ingested; nothing to do |
| "trust" refused | the bundle claims a trust level; remove it, the server sets it |
| nothing appears | the upload is pending review; ask a reviewer |

## Who to ask

The maintainers of your deployment for access; the benchmark owner for the content.

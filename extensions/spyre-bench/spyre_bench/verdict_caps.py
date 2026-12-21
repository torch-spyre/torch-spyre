# Copyright 2026 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Evidence caps on a stored verdict: the ones the SQL view cannot apply itself.

The verdict view (schema 85) judges a metric against its series' baseline and caps a run it already
knows is untrustworthy -- a suspect invalidation (`suspect_data`) or a purpose that builds no baseline
(`purpose_not_baseline`). What it cannot see is how many repeats stand behind the number, how noisy
they were, and how the engine judged the run's validity: none of that is in a verdict row.

These are the caps that close that gap. A cap only ever lowers `regressed` to `suspected` -- it never
raises a verdict and never invents one -- and it always names its own reason, so a capped row says why.
Both readers of the view apply them: `spyre_bench.verdict` (the engine's `spyre-bench verdict`) and
`spyre_clickhouse_ingest.bench_verdicts` (`python -m spyre_clickhouse_ingest bench-verdicts`). They
live in separate packages because the ingest is an optional dependency of the engine, so
`tests/test_verdict_caps.py` holds the two to the same answer instead.
"""

from spyre_bench import engine

# Fewer repeats than this cannot support a regression: one sample says nothing about its own spread.
MIN_REPEATS = 3
# Only a validity at or above `unqualified_env` may support a `regressed`. Derived from the engine's
# own order (worst first) rather than restated, so the two cannot drift apart.
REGRESSION_VALIDITY = tuple(engine.VALIDITY_ORDER[engine.VALIDITY_ORDER.index("unqualified_env") :])
# Quality scores, which are one value over n samples: the repeat-count and repeat-noise caps do not
# apply to them, and instead nothing is called a regression unless the data behind it was judged.
QUALITY_METRICS = frozenset(
    "exact_match acc_norm lm_eval_acc rouge1 rouge2 rougeL bleu_4 meteor ndcg_at_10 spearman "
    "accuracy v_measure retrieval_pct".split()
)
QUALITY_PREFIXES = ("llm.eval.", "llm.parity.")
# Companions of a quality score (its standard error, sample count or error share). They support a
# score and are never judged themselves.
DIAGNOSTIC_SUFFIXES = ("_stderr", ".n_samples", ".error_frac", ".truncated_frac", ".invalid_frac")


def is_diagnostic(metric):
    """A companion of a quality score: its standard error, sample count or error share."""
    suffix = next((s for s in DIAGNOSTIC_SUFFIXES if metric.endswith(s)), None)
    if suffix is None:
        return False
    return metric.startswith(QUALITY_PREFIXES) or metric[: -len(suffix)] in QUALITY_METRICS


def is_quality_metric(metric):
    """True for a quality score or one of its diagnostics; False for a performance metric."""
    return metric in QUALITY_METRICS or metric.startswith(QUALITY_PREFIXES) or is_diagnostic(metric)


def worst_validity(states):
    """The weakest validity among `states`, or "" when none was recorded.

    A value outside the engine's vocabulary is read as the conservative `suspect`: an unknown word is
    evidence of nothing, and must not be allowed to read as better than one we do understand.
    """
    states = [s for s in states if s]
    rank = {v: i for i, v in enumerate(engine.VALIDITY_ORDER)}
    return min(states, key=lambda v: rank.get(v, rank["suspect"])) if states else ""


def cap(
    status,
    reason,
    *,
    metric,
    validity_states=(),
    trust="",
    n_repeats=None,
    suspect_data=False,
    suspect_repeats=False,
    min_repeats=MIN_REPEATS,
):
    """The (status, reason) of a verdict row after the evidence caps.

    Only `regressed` is capped, and only ever to `suspected`. `validity_states` is every
    `run.validity` recorded for the run (an empty string among them means a repeat went unjudged),
    `n_repeats` is None when the store cannot say, and `suspect_repeats` is the repeat-noise flag
    (`v_bench_results.is_suspect`). The ladder is ordered weakest evidence first, so the reason names
    the strongest objection to calling this a regression.
    """
    if status != "regressed":
        return status, reason
    validity = worst_validity(validity_states)
    unjudged = not validity or "" in list(validity_states)
    quality = is_quality_metric(metric)
    if not quality and n_repeats is not None and n_repeats < min_repeats:
        return "suspected", "few_repeats"
    if quality and suspect_data:
        return "suspected", "suspect_data"
    if quality and (unjudged or trust == "external"):
        return "suspected", "validity_unknown" if unjudged else "trust_external"
    if validity and validity not in REGRESSION_VALIDITY:
        return "suspected", f"validity_{validity}"
    if not quality and suspect_repeats:
        return "suspected", "suspect_repeats"
    return status, reason

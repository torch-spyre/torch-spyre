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

"""The evidence caps, and that the engine's reader and the ingest's reader agree on them.

The caps are a deliberate rule, so every expectation here is an assertion: a case that stops being capped
must fail this file, not be absorbed by an xfail.
"""

import json
import sys
import unittest
from pathlib import Path

from spyre_bench import engine, store as stores, verdict_caps
from spyre_bench import verdict as verdict_cmd
from test_identity import sibling_ingest
from test_run import RUN, SUBJECT, capture, clean_env, verdict_row

EXT = Path(__file__).resolve().parents[2]


def context(n_repeats=5, validity=("valid",), trust="internal", purpose="nightly", is_suspect=False,
            suspect_data=False, metric="kernel_mean_ms", cv_pct=1.0):  # fmt: skip
    """A verdict_context answer for RUN's one benchmark, as ClickHouseStore.verdict_context builds it."""
    noise = {}
    if n_repeats is not None:
        noise[(SUBJECT, "spyre", metric)] = {
            "benchmark_key": SUBJECT, "backend": "spyre", "metric": metric,
            "n_repeats": n_repeats, "cv_pct": cv_pct, "is_suspect": is_suspect,
        }  # fmt: skip
    return {
        RUN: {
            "noise": noise,
            "validity": list(validity),
            "trust": trust,
            "purpose": purpose,
            "suspect_data": suspect_data,
        }
    }


class CapRuleTests(unittest.TestCase):
    """verdict_caps.cap on its own: what is capped, what is left alone, and what each cap is called."""

    def cap(self, status="regressed", reason="", metric="kernel_mean_ms", **kw):
        return verdict_caps.cap(status, reason, metric=metric, **kw)

    def test_only_regressed_is_ever_capped(self):
        for status in ("pass", "suspected", "improved", "no_baseline", "unchanged"):
            self.assertEqual(self.cap(status=status, reason="keep", n_repeats=1), (status, "keep"))

    def test_a_regressed_on_enough_good_evidence_stands(self):
        self.assertEqual(self.cap(n_repeats=3, validity_states=["valid"]), ("regressed", ""))

    def test_too_few_repeats_caps_a_perf_regression(self):
        self.assertEqual(self.cap(n_repeats=2, validity_states=["valid"]), ("suspected", "few_repeats"))
        self.assertEqual(self.cap(n_repeats=1), ("suspected", "few_repeats"))

    def test_an_unknown_repeat_count_is_not_read_as_enough_repeats(self):
        """None means the store could not say; it must not be treated as either enough or too few."""
        self.assertEqual(self.cap(n_repeats=None, validity_states=["valid"]), ("regressed", ""))

    def test_validity_below_unqualified_env_caps_and_names_itself(self):
        for state in ("external", "suspect", "invalid"):
            self.assertEqual(self.cap(n_repeats=5, validity_states=[state]), ("suspected", f"validity_{state}"))

    def test_validity_at_or_above_unqualified_env_supports_a_regression(self):
        for state in ("unqualified_env", "shared_env", "valid"):
            self.assertEqual(self.cap(n_repeats=5, validity_states=[state]), ("regressed", ""))

    def test_the_regression_floor_is_derived_from_the_engines_own_order(self):
        """So the two cannot drift: engine.VALIDITY_ORDER is the single source of the ranking."""
        self.assertEqual(verdict_caps.REGRESSION_VALIDITY, ("unqualified_env", "shared_env", "valid"))
        self.assertEqual(engine.VALIDITY_ORDER[:3], ["invalid", "suspect", "external"])

    def test_suspect_repeats_cap_a_perf_regression(self):
        self.assertEqual(
            self.cap(n_repeats=5, validity_states=["valid"], suspect_repeats=True),
            ("suspected", "suspect_repeats"),
        )

    def test_the_worst_validity_of_several_repeats_decides(self):
        self.assertEqual(
            self.cap(n_repeats=5, validity_states=["valid", "suspect", "shared_env"]),
            ("suspected", "validity_suspect"),
        )

    def test_an_unknown_validity_word_is_read_as_suspect(self):
        """An unrecognised word is evidence of nothing and must never read as better than one we understand."""
        self.assertEqual(verdict_caps.worst_validity(["valid", "made_up"]), "made_up")
        self.assertEqual(self.cap(n_repeats=5, validity_states=["made_up"]), ("suspected", "validity_made_up"))

    def test_repeat_caps_do_not_apply_to_a_quality_score(self):
        """A score is one value over n samples, so its repeat count says nothing about its spread."""
        self.assertEqual(
            self.cap(metric="exact_match", n_repeats=1, validity_states=["valid"], suspect_repeats=True),
            ("regressed", ""),
        )

    def test_a_quality_regression_needs_judged_trustworthy_data(self):
        self.assertEqual(
            self.cap(metric="llm.eval.acc", n_repeats=1, validity_states=[]), ("suspected", "validity_unknown")
        )
        self.assertEqual(
            self.cap(metric="llm.eval.acc", n_repeats=1, validity_states=["valid"], trust="external"),
            ("suspected", "trust_external"),
        )
        self.assertEqual(
            self.cap(metric="llm.eval.acc", n_repeats=1, validity_states=["valid"], suspect_data=True),
            ("suspected", "suspect_data"),
        )

    def test_a_repeat_that_went_unjudged_is_unjudged_even_beside_a_judged_one(self):
        self.assertEqual(
            self.cap(metric="exact_match", validity_states=["valid", ""]), ("suspected", "validity_unknown")
        )

    def test_quality_metrics_and_their_diagnostics_are_recognised(self):
        for m in ("exact_match", "rougeL", "llm.eval.acc", "llm.parity.kl", "exact_match_stderr",
                  "llm.eval.n_samples"):  # fmt: skip
            self.assertTrue(verdict_caps.is_quality_metric(m), m)
        for m in ("kernel_mean_ms", "request_throughput", "mean_ttft_ms", "pt_util_percent"):
            self.assertFalse(verdict_caps.is_quality_metric(m), m)


class VerdictCommandCapTests(unittest.TestCase):
    """The caps as `spyre-bench verdict` applies them, end to end through the command."""

    def setUp(self):
        self._env = clean_env()
        self._env.start()
        self.addCleanup(self._env.stop)

    def doc(self, rows, ctx=None):
        st = stores.MemoryStore(verdicts={RUN: list(rows)}, runs={SUBJECT: RUN}, context=ctx)
        code, out, err = capture(verdict_cmd.main, ["--run-id", RUN, "--json"], st=st)
        self.assertEqual(code, 0, err)
        return json.loads(out), err

    def test_a_thin_regression_is_capped_and_keeps_the_views_word(self):
        doc, _ = self.doc([verdict_row(status="regressed", worse_pct=9.0)], context(n_repeats=1))
        v = doc["verdicts"][0]
        self.assertEqual((v["status"], v["reason"]), ("suspected", "few_repeats"))
        self.assertEqual(v["view_status"], "regressed")
        self.assertEqual(v["n_repeats"], 1)
        self.assertEqual(doc["summary"], {**doc["summary"], "regressed": 0, "suspected": 1, "worst": "suspected"})

    def test_an_external_run_cannot_carry_a_regression(self):
        ctx = context(n_repeats=5, validity=("external",), trust="external", purpose="upload")
        doc, _ = self.doc([verdict_row(status="regressed", worse_pct=9.0)], ctx)
        v = doc["verdicts"][0]
        self.assertEqual((v["status"], v["reason"]), ("suspected", "validity_external"))
        self.assertEqual((v["trust"], v["purpose"], v["validity"]), ("external", "upload", "external"))

    def test_a_well_evidenced_regression_is_left_alone(self):
        doc, _ = self.doc([verdict_row(status="regressed", worse_pct=9.0)], context())
        v = doc["verdicts"][0]
        self.assertEqual((v["status"], v["view_status"]), ("regressed", "regressed"))

    def test_fail_on_regressed_does_not_fire_on_a_capped_row(self):
        st = stores.MemoryStore(
            verdicts={RUN: [verdict_row(status="regressed", worse_pct=9.0)]},
            runs={SUBJECT: RUN},
            context=context(n_repeats=1),
        )
        code, _, _ = capture(verdict_cmd.main, ["--run-id", RUN, "--fail-on", "regressed"], st=st)
        self.assertEqual(code, 0)

    def test_fail_on_regressed_still_fires_without_evidence(self):
        """A store that cannot report repeats must not silently disarm the gate."""
        st = stores.MemoryStore(verdicts={RUN: [verdict_row(status="regressed")]}, runs={SUBJECT: RUN})
        code, _, err = capture(verdict_cmd.main, ["--run-id", RUN, "--fail-on", "regressed"], st=st)
        self.assertEqual(code, 1)
        self.assertIn("no repeat or validity evidence", err)

    def test_the_summary_says_why_rows_are_suspected(self):
        rows = [
            verdict_row(name="op_a", status="regressed", worse_pct=9.0),
            verdict_row(name="op_b", status="suspected", reason="purpose_not_baseline"),
            verdict_row(name="op_c", status="suspected", reason="single_run"),
        ]
        doc, _ = self.doc(rows, context(n_repeats=1))
        self.assertEqual(doc["summary"]["reasons"], {"few_repeats": 1, "purpose_not_baseline": 1, "single_run": 1})

    def test_the_text_output_names_the_view_word_of_a_capped_row(self):
        st = stores.MemoryStore(
            verdicts={RUN: [verdict_row(status="regressed", worse_pct=9.0)]},
            runs={SUBJECT: RUN},
            context=context(n_repeats=2),
        )
        code, out, _ = capture(verdict_cmd.main, ["--run-id", RUN], st=st)
        self.assertEqual(code, 0)
        self.assertIn("view said regressed, 2 repeat(s)", out)

    def test_the_anchored_verdict_takes_the_same_caps(self):
        anchored = {
            RUN: [
                {
                    "run_key": RUN,
                    "benchmark_key": SUBJECT,
                    "name": "op_add",
                    "backend": "spyre",
                    "arch": "x86_64",
                    "source_job": None,
                    "metric": "kernel_mean_ms",
                    "status": "regressed",
                    "reason": "",
                    "version": 3,
                    "anchor_value": 1.0,
                    "current_value": 1.2,
                    "delta_pct": 20.0,
                    "worse_pct": 20.0,
                    "floor_pct": 3.0,
                    "since_ts": None,
                    "n_exceeding_runs": 2,
                    "days_exceeding": 2,
                }
            ]  # fmt: skip
        }
        st = stores.MemoryStore(
            verdicts={RUN: [verdict_row()]}, runs={SUBJECT: RUN}, anchored=anchored, context=context(n_repeats=1)
        )
        code, out, err = capture(verdict_cmd.main, ["--run-id", RUN, "--json"], st=st)
        self.assertEqual(code, 0, err)
        a = json.loads(out)["verdicts"][0]["anchored"]
        self.assertEqual((a["status"], a["reason"], a["view_status"]), ("suspected", "few_repeats", "regressed"))


class ReaderAgreementTests(unittest.TestCase):
    """The engine's caps and spyre_clickhouse_ingest.bench_verdicts' caps answer the same for the same evidence.

    They are separate implementations because the ingest is an optional dependency of the engine, so nothing but
    this test stops them drifting apart.
    """

    def setUp(self):
        identity, reason = sibling_ingest()
        if identity is None:
            self.skipTest(reason)
        repo = str(EXT / "clickhouse-ingest")
        added = repo not in sys.path
        if added:
            sys.path.insert(0, repo)
            self.addCleanup(lambda: sys.path.remove(repo))
        try:
            from spyre_clickhouse_ingest import bench_verdicts
        except Exception as x:  # noqa: BLE001 - optional dependency of the conformance tests
            self.skipTest(f"spyre_clickhouse_ingest.bench_verdicts is not importable: {x}")
        self.bv = bench_verdicts

    def ingest_answer(self, metric, n_repeats, validity, trust, is_suspect, suspect_data):
        """bench_verdicts' own cap ladder, driven through VerdictReader._result on one row."""
        reader = self.bv.VerdictReader(source=None)
        row = {
            "run_id": RUN, "benchmark_id": SUBJECT, "component": "demo", "backend": "spyre", "arch": "x86_64",
            "source_job": "", "name": "op_add", "input_shapes": "", "metric": metric, "tier": "blocking",
            "higher_is_better": 0, "status": "regressed", "reason": "", "baseline_value": 1.0,
            "current_value": 1.2, "delta_pct": 20.0, "worse_pct": 20.0, "floor_pct": 3.0, "n_baseline": 20,
        }  # fmt: skip
        noise = (
            {}
            if n_repeats is None
            else {(RUN, SUBJECT, "spyre", metric): {"n_repeats": n_repeats, "cv_pct": 1.0, "is_suspect": is_suspect}}
        )
        inval = (
            [{"benchmark_id": SUBJECT, "repeat": 1, "state": "suspect", "reason_code": "noise"}] if suspect_data else []
        )
        ctx = {
            "noise": noise,
            "inval": {RUN: inval},
            "props": {RUN: {"validity": list(validity), "trust": [trust], "purpose": ["nightly"], "reasons": []}},
            "ttype": {},
            "anchored": {},
        }
        out = reader._result(row, ctx)
        return out["verdict"], out["reason"]

    def test_the_two_readers_agree_on_every_cap(self):
        cases = [
            # (metric, n_repeats, validity, trust, is_suspect, suspect_data)
            ("kernel_mean_ms", 5, ["valid"], "internal", False, False),
            ("kernel_mean_ms", 1, ["valid"], "internal", False, False),
            ("kernel_mean_ms", 2, ["valid"], "internal", False, False),
            ("kernel_mean_ms", None, ["valid"], "internal", False, False),
            ("kernel_mean_ms", 5, ["external"], "external", False, False),
            ("kernel_mean_ms", 5, ["suspect"], "internal", False, False),
            ("kernel_mean_ms", 5, ["invalid"], "internal", False, False),
            ("kernel_mean_ms", 5, ["unqualified_env"], "internal", False, False),
            ("kernel_mean_ms", 5, ["shared_env"], "internal", False, False),
            ("kernel_mean_ms", 5, ["valid"], "internal", True, False),
            ("kernel_mean_ms", 5, ["valid", "suspect"], "internal", False, False),
            ("exact_match", 1, ["valid"], "internal", True, False),
            ("exact_match", 1, [], "internal", False, False),
            ("exact_match", 1, ["valid"], "external", False, False),
            ("exact_match", 1, ["valid"], "internal", False, True),
            ("llm.eval.acc", 1, ["valid"], "internal", False, False),
        ]
        for metric, n, validity, trust, suspect, suspect_data in cases:
            with self.subTest(metric=metric, n=n, validity=validity, trust=trust):
                mine = verdict_caps.cap(
                    "regressed",
                    "",
                    metric=metric,
                    validity_states=validity,
                    trust=trust,
                    n_repeats=n,
                    suspect_data=suspect_data,
                    suspect_repeats=suspect,
                )
                self.assertEqual(mine, self.ingest_answer(metric, n, validity, trust, suspect, suspect_data))

    def test_the_two_readers_share_one_repeat_floor_and_validity_vocabulary(self):
        self.assertEqual(verdict_caps.MIN_REPEATS, self.bv.DEFAULT_MIN_REPEATS)
        self.assertEqual(verdict_caps.REGRESSION_VALIDITY, tuple(self.bv.REGRESSION_VALIDITY))
        self.assertEqual(tuple(engine.VALIDITY_ORDER), tuple(self.bv.VALIDITY_ORDER))
        self.assertEqual(verdict_caps.QUALITY_METRICS, self.bv.QUALITY_METRICS)
        self.assertEqual(verdict_caps.QUALITY_PREFIXES, self.bv.QUALITY_PREFIXES)
        self.assertEqual(verdict_caps.DIAGNOSTIC_SUFFIXES, self.bv.DIAGNOSTIC_SUFFIXES)


if __name__ == "__main__":
    unittest.main()

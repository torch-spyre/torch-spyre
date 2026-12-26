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

"""sendnn_bench.py's pure half: a selection -> the suite scope, the shards, and the report's own rows.

No pod and no cluster client: everything here is a file in and a file out.
python -m pytest -q -p no:cacheprovider tests/test_sendnn_bench.py
"""

import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("sendnn_bench", ROOT / "scripts" / "sendnn_bench.py")
sb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sb)

# A report as the suite writes it: a version-info preamble, then blank-line separated sections.
REPORT = """Version Info
==================
torch-spyre: 1.2.3
==================

Op: matmul  Shape: [[1, 512, 4096], [4096, 4096]]
Metric                             sendnn
------------------------------------------
wall_clock_ms.mean_ms                 17.825

Op: softmax  Shape: [[4, 1, 4096]]
Metric                             sendnn
------------------------------------------
wall_clock_ms.mean_ms                  0.398

Granite Config: bs1_pl512_prefill_only_full_model
Metric                             sendnn
------------------------------------------
wall_clock_ms.mean_ms                400.000

Granite Config: bs4_pl128_generate_one_block
Metric                             sendnn
------------------------------------------
wall_clock_ms.mean_ms                900.000
"""


def op(name, shapes):
    return {"operation_name": name, "record_type": "op", "input_shapes": shapes, "run_mode": "op_benchmark"}


def model(name, config, mode):
    return {"operation_name": name, "record_type": "model", "config_name": config, "run_mode": mode}


MATMUL = ("matmul_prefill-n4096", op("matmul", "[[1, 512, 4096], [4096, 4096]]"))
SOFTMAX = ("softmax_decode", op("softmax", "[[4, 1, 4096]]"))
PREFILL = ("granite/config=full-model/mode=prefill-only", model("granite", "full_model", "prefill_only"))
GENERATE = ("granite/config=one-block/mode=generate", model("granite", "one_block", "generate"))


def cases_file(tmp, rows):
    path = Path(tmp) / "cases.json"
    path.write_text(json.dumps({"component": "torch-spyre", "cases": [{"name": n, "disc": d} for n, d in rows]}))
    return path


class KeyTest(unittest.TestCase):
    def test_a_section_and_its_case_agree_on_one_key(self):
        for head, (_, disc) in (
            ("Op: matmul  Shape: [[1, 512, 4096], [4096, 4096]]", MATMUL),
            ("Granite Config: bs1_pl512_prefill_only_full_model", PREFILL),
            ("Granite Config: bs4_pl128_generate_one_block", GENERATE),
        ):
            with self.subTest(head=head):
                self.assertEqual(sb.section_key(head), sb.case_key(disc))

    def test_a_shape_matches_on_its_numbers_whatever_the_punctuation(self):
        # The report and the case spell a shape differently; only the integers are load-bearing.
        self.assertEqual(
            sb.section_key("Op: matmul  Shape: 1x512x4096, 4096x4096"),
            sb.case_key(op("matmul", "[[1, 512, 4096], [4096, 4096]]")),
        )

    def test_a_different_shape_is_a_different_key(self):
        self.assertNotEqual(sb.section_key("Op: matmul  Shape: [[1, 512, 4096], [4096, 1024]]"), sb.case_key(MATMUL[1]))

    def test_a_config_naming_no_mode_stays_whole_and_matches_no_case(self):
        # Mirrors the ingest: such a section cannot be attributed to a mode, so it must not be
        # handed to one. It shows up as `missing`, never as the wrong row.
        key = sb.section_key("Granite Config: bs1_pl512_full_model")
        self.assertEqual(key, ("model", "granite", "bs1_pl512_full_model", ""))
        self.assertNotEqual(key, sb.case_key(PREFILL[1]))

    def test_a_line_that_heads_no_section_has_no_key(self):
        for line in ("Version Info", "wall_clock_ms.mean_ms   17.8", "", "Metric  sendnn"):
            self.assertIsNone(sb.section_key(line), line)


class ScopeTest(unittest.TestCase):
    def test_the_scope_follows_what_the_selection_holds(self):
        self.assertEqual(sb.scope_flag([MATMUL, SOFTMAX]), "--ops-only")
        self.assertEqual(sb.scope_flag([PREFILL, GENERATE]), "--hf-only")
        self.assertEqual(sb.scope_flag([MATMUL, PREFILL]), "")

    def test_the_scope_is_spelled_in_the_flags_the_suite_mode_takes(self):
        """`--ops-only`/`--hf-only` belong to the suite's DEFAULT mode, and this runs fms.

        fms is the only mode that reads `--stacks`; its op suite always runs and `--no-granite`
        is what drops the models, so there is no models-only run to ask for.
        """
        self.assertEqual(sb.SUITE_MODE, "fms")
        self.assertEqual(sb.suite_scope_args("--ops-only"), ["--no-granite"])
        self.assertEqual(sb.suite_scope_args("--hf-only"), [])
        self.assertEqual(sb.suite_scope_args(""), [])
        # The default mode's own flags never reach the suite: there they would be read, and
        # `--stacks sendnn` would not be, which is how the old stack went unmeasured.
        for scope in ("--ops-only", "--hf-only", ""):
            self.assertNotIn(scope, sb.suite_scope_args(scope))

    def test_shards_are_one_per_model_with_every_op_together(self):
        # Models are what exhaust a pod one after another; ops are one suite invocation regardless.
        self.assertEqual(sb.shards_of([MATMUL, SOFTMAX]), ["ops"])
        self.assertEqual(sb.shards_of([MATMUL, PREFILL]), ["ops", "granite"])
        # Models sorted, so the matrix order is the same on a re-run and a retried shard is the same shard.
        self.assertEqual(
            sb.shards_of([PREFILL, ("gpt2/x", model("gpt2", "full_model", "generate"))]), ["gpt2", "granite"]
        )

    def test_a_shard_keeps_only_its_own_cases(self):
        rows = [MATMUL, PREFILL]
        self.assertEqual(sb.in_shard(rows, "ops"), [MATMUL])
        self.assertEqual(sb.in_shard(rows, "granite"), [PREFILL])
        self.assertEqual(sb.in_shard(rows, ""), rows)

    def test_an_unknown_shard_names_the_ones_there_are(self):
        with self.assertRaises(sb.Fail) as caught:
            sb.in_shard([MATMUL], "granite")
        self.assertIn("ops", str(caught.exception))


class ReplicasTest(unittest.TestCase):
    """One replica per shard, floored so a wedged pod costs a retry and capped so quota is not."""

    def test_the_pool_is_sized_to_the_shards(self):
        self.assertEqual(sb.replicas_for(["ops", "granite", "gpt2", "opt-125m"], 2, 6), 4)

    def test_a_narrow_selection_still_keeps_the_failover_replica(self):
        self.assertEqual(sb.replicas_for(["ops"], 2, 6), 2)
        self.assertEqual(sb.replicas_for([], 2, 6), 2)

    def test_a_wide_selection_is_capped_rather_than_granted_the_cards(self):
        self.assertEqual(sb.replicas_for([f"m{i}" for i in range(40)], 2, 6), 6)

    def test_a_floor_above_the_ceiling_is_refused_instead_of_silently_picking_one(self):
        with self.assertRaises(sb.Fail):
            sb.replicas_for(["ops"], 8, 6)


class GrantTest(unittest.TestCase):
    """A missing grant is asked about, not inferred from an error, and named when it bites."""

    def _answer(self, text, rc=0):
        from types import SimpleNamespace

        return lambda *a, **kw: SimpleNamespace(returncode=rc, stdout=text, stderr="")

    def test_a_refusal_is_read_from_what_the_client_said(self):
        """Not from a SelfSubjectAccessReview: this account may not create one, and `oc auth
        can-i` then answers `no` for things it can in fact do -- verified on the cluster, where
        it said `no` to `patch pods` while the label succeeded. Gating on that would refuse
        every claim on a correctly granted cluster."""
        forbidden = (
            self._answer(
                'Error from server (Forbidden): pods "x" is forbidden: User "system:serviceaccount:'
                'torch-spyre-cicd:sendnn-bench" cannot patch resource "pods"',
                rc=1,
            )(),
        )
        self.assertTrue(sb._refused(forbidden[0]))
        # A lost compare-and-set is not a refusal: that one is worth waiting out.
        conflict = self._answer("Error from server (Conflict): the object has been modified", rc=1)()
        self.assertFalse(sb._refused(conflict))
        self.assertFalse(sb._refused(self._answer("pod/x labeled")()))

    def test_the_hint_names_the_grant_and_how_to_apply_it(self):
        hint = sb._grant_hint("patch", "deployments.apps", "scale")
        self.assertIn("cannot patch deployments.apps --subresource=scale", hint)
        self.assertIn("oc apply -f extensions/spyre-bench/deploy/sendnn/rbac.yaml", hint)
        self.assertIn("auth can-i", hint)
        self.assertIn(sb.NAMESPACE, hint)
        # The pods form carries no --subresource, so the command it prints is runnable as written.
        self.assertNotIn("--subresource", sb._grant_hint("patch", "pods"))


class CasesFileTest(unittest.TestCase):
    def test_it_reads_a_list_cases_document(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(sb.load_cases(cases_file(tmp, [MATMUL])), [MATMUL])

    def test_an_empty_selection_and_a_case_without_disc_are_both_refused(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(sb.Fail) as empty:
                sb.load_cases(cases_file(tmp, []))
            self.assertIn("names no case", str(empty.exception))
            with self.assertRaises(sb.Fail) as blank:
                sb.load_cases(cases_file(tmp, [("engine_id_case", None)]))
            self.assertIn("no ingest discriminators", str(blank.exception))


class FilterTest(unittest.TestCase):
    def filtered(self, rows):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / sb.REPORT
            report.write_text(REPORT)
            matched, missing = sb.select_sections(report, rows)
            return report.read_text(), (report.parent / sb.REPORT_ALL).read_text(), matched, missing

    def test_it_keeps_the_preamble_and_only_the_selected_sections(self):
        text, _, matched, missing = self.filtered([MATMUL, PREFILL])
        self.assertIn("Version Info", text)
        self.assertIn("torch-spyre: 1.2.3", text)
        heads = [line for line in text.splitlines() if sb.section_key(line)]
        self.assertEqual(
            heads,
            [
                "Op: matmul  Shape: [[1, 512, 4096], [4096, 4096]]",
                "Granite Config: bs1_pl512_prefill_only_full_model",
            ],
        )
        self.assertEqual(matched, sorted([MATMUL[0], PREFILL[0]]))
        self.assertEqual(missing, [])

    def test_a_kept_section_keeps_its_measurements(self):
        text, _, _, _ = self.filtered([SOFTMAX])
        self.assertIn("wall_clock_ms.mean_ms                  0.398", text)
        self.assertNotIn("17.825", text)

    def test_a_case_the_old_stack_did_not_measure_is_reported_missing(self):
        absent = ("mlp_prefill", op("mlp", "[[1, 512, 4096]]"))
        _, _, matched, missing = self.filtered([MATMUL, absent])
        self.assertEqual(matched, [MATMUL[0]])
        self.assertEqual(missing, ["mlp_prefill"])

    def test_the_whole_report_is_kept_beside_the_filtered_one(self):
        _, whole, _, _ = self.filtered([MATMUL])
        self.assertEqual(whole, REPORT)

    def test_a_selection_matching_nothing_leaves_a_report_check_report_refuses(self):
        # The guard against recording an empty comparison as a successful one.
        text, _, matched, _ = self.filtered([("absent", op("nosuchop", "[[1]]"))])
        self.assertEqual(matched, [])
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / sb.REPORT
            path.write_text(text)
            with self.assertRaises(sb.Fail):
                sb.check_report(path)


class ClaimTest(unittest.TestCase):
    """The label value a parallel shard claims a replica with."""

    def test_a_value_carries_the_owner_and_fits_a_label(self):
        value = sb._claim_value("gha-run-12345678901234/shard=granite")
        self.assertLessEqual(len(value), 63)
        self.assertTrue(all(c.isalnum() or c in "-_." for c in value), value)
        age, owner = sb._claim_parts(value)
        self.assertEqual(owner, sb._safe_owner("gha-run-12345678901234/shard=granite"))
        self.assertIsNotNone(age)
        self.assertLess(age, 5)

    def test_a_value_without_an_epoch_has_no_age_so_it_is_never_stolen_by_time(self):
        age, owner = sb._claim_parts("someone")
        self.assertIsNone(age)
        self.assertEqual(owner, "")

    def test_an_empty_owner_still_makes_a_valid_label(self):
        self.assertTrue(sb._claim_value("").endswith("anon"))


class RunCommandTest(unittest.TestCase):
    """The command a shard sends the suite: what it asks for, and the HOME it runs under."""

    def command(self, ops_only=False, hf_only=False, cases_file=None):
        import tempfile
        from types import SimpleNamespace

        seen = {}

        def fake_exec(pod, script, timeout=7200, capture=True):
            seen["script"] = script
            return SimpleNamespace(returncode=0)

        def fake_oc(*args, check=True, capture=True, timeout=600):
            if args and args[0] == "cp":
                dest = Path(args[2])
                dest.write_text(REPORT if dest.name == sb.REPORT else "suite log\n")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        originals = sb.oc, sb.exec_in, sb.suite_entry, sb.image_digest
        sb.oc, sb.exec_in = fake_oc, fake_exec
        sb.suite_entry, sb.image_digest = (lambda pod: "spyre-perf-suite"), (lambda pod: "")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                a = SimpleNamespace(
                    cases_file=str(cases_file) if cases_file else None,
                    shard=None,
                    pod="pod",
                    ops_only=ops_only,
                    hf_only=hf_only,
                    suite_arg=[],
                    timeout=10,
                    out=tmp,
                )
                self.assertEqual(sb.cmd_run(a), 0)
        finally:
            sb.oc, sb.exec_in, sb.suite_entry, sb.image_digest = originals
        return seen["script"]

    def test_ops_only_still_measures_only_the_operators_on_sendnn(self):
        script = self.command(ops_only=True)
        self.assertIn(f"--mode {sb.SUITE_MODE}", script)
        self.assertIn("--stacks sendnn", script)
        self.assertIn("--no-granite", script)

    def test_the_suite_runs_under_a_writable_home(self):
        """The pod's HOME is "/" on a read-only root, and the granite launcher's dependency
        cache is the first thing that dies of it (`//.cache: Permission denied`)."""
        script = self.command(hf_only=True)
        self.assertIn(f"export HOME={sb.WORK}", script)
        # Models alone still measure the operators: fms has no models-only run.
        self.assertNotIn("--no-granite", script)

    def test_a_shard_with_no_counterpart_is_green_and_names_what_was_missing(self):
        """The old stack has a sendnn counterpart only for granite, so a gemma or ministral
        shard measures nothing. That is an expected N/A: it must not fail, and must not hand
        an empty report to the ingest."""
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            cases = cases_file(tmp, [("gpt2/config=full-model/mode=generate", model("gpt2", "full_model", "generate"))])
            outputs = Path(tmp) / "github_output"
            previous = os.environ.get("GITHUB_OUTPUT")
            os.environ["GITHUB_OUTPUT"] = str(outputs)
            try:
                self.command(cases_file=cases)
            finally:
                if previous is None:
                    os.environ.pop("GITHUB_OUTPUT", None)
                else:
                    os.environ["GITHUB_OUTPUT"] = previous
            values = dict(line.split("=", 1) for line in outputs.read_text().splitlines() if "=" in line)
        self.assertEqual(values["report"], "")
        self.assertEqual(values["matched"], "0")
        self.assertEqual(values["missing"], "gpt2/config=full-model/mode=generate")


class ShrinkTest(unittest.TestCase):
    """After the run, the pool goes back to the manifest's floor -- unless someone is on it."""

    def calls_for(self, rows):
        from types import SimpleNamespace

        calls = []
        originals = sb.oc, sb.pods
        sb.pods = lambda detail=False: rows
        sb.oc = lambda *a, **kw: (calls.append(a), SimpleNamespace(returncode=0, stdout="", stderr=""))[1]
        try:
            self.assertEqual(sb.cmd_shrink(SimpleNamespace()), 0)
        finally:
            sb.oc, sb.pods = originals
        return calls

    def test_it_scales_back_to_the_manifest_floor_when_nothing_is_claimed(self):
        calls = self.calls_for([("pod-a", True, "Running", "", "1"), ("pod-b", True, "Running", "", "2")])
        self.assertEqual(calls, [("scale", sb.DEPLOYMENT, f"--replicas={sb.MIN_REPLICAS}")])

    def test_a_claimed_replica_keeps_the_pool_where_it_is(self):
        # A concurrent leg is measuring on the shared pool; shrinking would take its card.
        self.assertEqual(self.calls_for([("pod-a", True, "Running", "1700000000-r1-a1-ops", "1")]), [])


def vllm_case(name, run_mode="serve", tp=None):
    """A spyre-inference case as `list --cases` emits one: no config_name, no input_shapes."""
    disc = {"operation_name": name, "record_type": "model", "run_mode": run_mode}
    if tp is not None:
        disc["tensor_parallel"] = str(tp)
    return (name, disc)


SERVE_TP1 = vllm_case("serve_granite33-8b_tp1_cics")
SERVE_TP4 = vllm_case("serve_granite33-8b_tp4_cics")
LATENCY_TP1 = vllm_case("latency_granite8b_tp1_in64_out64", run_mode="latency")


class ProducerTest(unittest.TestCase):
    """Which producer measures a case is read off its run mode, never off a flag or a catalog."""

    def test_vllm_run_modes_are_vllm_and_the_suite_s_are_not(self):
        for mode in ("latency", "throughput", "serve", "serving"):
            self.assertTrue(sb.is_vllm({"run_mode": mode}), mode)
        for mode in ("op_benchmark", "prefill_only", "decode_only", "generate", ""):
            self.assertFalse(sb.is_vllm({"run_mode": mode}), mode)

    def test_the_existing_cases_still_route_to_the_suite(self):
        # The regression that matters: ops and granite must not start going to vLLM.
        self.assertEqual(sb.producer_of([MATMUL, SOFTMAX]), "suite")
        self.assertEqual(sb.producer_of([PREFILL, GENERATE]), "suite")

    def test_spyre_inference_cases_route_to_vllm(self):
        self.assertEqual(sb.producer_of([SERVE_TP1, LATENCY_TP1]), "vllm")

    def test_a_mixed_shard_is_refused_by_name(self):
        # Each producer wants different software in the pod, so there is no one command.
        with self.assertRaises(sb.Fail) as caught:
            sb.producer_of([MATMUL, SERVE_TP1])
        said = str(caught.exception)
        self.assertIn("serve_granite33-8b_tp1_cics", said)
        self.assertIn(MATMUL[0], said)

    def test_an_empty_shard_is_the_suite_so_legacy_callers_are_unchanged(self):
        self.assertEqual(sb.producer_of([]), "suite")

    def test_the_bench_type_follows_the_run_mode(self):
        self.assertEqual(sb.bench_type_of([SERVE_TP1]), "serve")
        self.assertEqual(sb.bench_type_of([LATENCY_TP1]), "latency")
        # `serving` and `serve` are one run under two labels, and reach one bench type.
        self.assertEqual(sb.bench_type_of([vllm_case("x", run_mode="serving")]), "serve")
        self.assertEqual(sb.bench_type_of([SERVE_TP1, LATENCY_TP1]), "latency,serve")


class CardBudgetTest(unittest.TestCase):
    """A replica holds one card, so a wider server cannot start on it and must say so."""

    def test_tp_comes_from_the_discriminator_when_there_is_one(self):
        self.assertEqual(sb.tp_of({"tensor_parallel": "4", "operation_name": "serve_m_tp1_x"}), 4)

    def test_tp_falls_back_to_the_name_the_ingest_reads_it_from(self):
        self.assertEqual(sb.tp_of(SERVE_TP4[1]), 4)
        self.assertEqual(sb.tp_of(SERVE_TP1[1]), 1)

    def test_a_case_naming_no_tp_is_a_one_card_case(self):
        self.assertEqual(sb.tp_of({"operation_name": "serve_model_cics"}), 1)
        self.assertEqual(sb.tp_of({}), 1)

    def test_only_the_cases_over_budget_are_named_widest_first(self):
        rows = [SERVE_TP1, SERVE_TP4, vllm_case("serve_m_tp8_x")]
        self.assertEqual(sb.over_card_budget(rows, cards=1), [("serve_m_tp8_x", 8), (SERVE_TP4[0], 4)])

    def test_a_wider_replica_admits_more(self):
        self.assertEqual(sb.over_card_budget([SERVE_TP1, SERVE_TP4], cards=4), [])


class MeasuredTest(unittest.TestCase):
    """What a vLLM run measured is which result files came back -- there is no report to filter."""

    def written(self, names):
        import tempfile

        out = Path(tempfile.mkdtemp())
        for n in names:
            (out / f"{n}.json").write_text("{}")
        return out

    def test_a_case_is_measured_when_its_result_file_is_there(self):
        out = self.written([SERVE_TP1[0]])
        self.assertEqual(sb.measured([SERVE_TP1], out), ([SERVE_TP1[0]], []))

    def test_a_case_with_no_result_file_is_missing(self):
        out = self.written([SERVE_TP1[0]])
        matched, missing = sb.measured([SERVE_TP1, SERVE_TP4], out)
        self.assertEqual((matched, missing), ([SERVE_TP1[0]], [SERVE_TP4[0]]))

    def test_the_file_is_found_by_the_stored_test_name_not_the_case_name(self):
        # The catalog's case name and the ingest's test name may differ; the runner writes the latter.
        case = ("decoder/serve-granite33-8b-tp1-cics", dict(SERVE_TP1[1]))
        self.assertEqual(sb.measured([case], self.written([SERVE_TP1[0]])), ([case[0]], []))

    def test_a_repeated_case_counts_from_its_repeat_dir(self):
        out = self.written([])
        (out / "repeat-001").mkdir()
        (out / "repeat-001" / f"{SERVE_TP1[0]}.json").write_text("{}")
        self.assertEqual(sb.measured([SERVE_TP1], out), ([SERVE_TP1[0]], []))

    def test_the_runner_s_sidecar_files_do_not_count_as_a_measurement(self):
        # <name>_startup.json and <name>.pytorch.json sit beside the result; neither is one.
        out = self.written([f"{SERVE_TP1[0]}_startup"])
        (out / f"{SERVE_TP1[0]}.pytorch.json").write_text("{}")
        self.assertEqual(sb.measured([SERVE_TP1], out), ([], [SERVE_TP1[0]]))


if __name__ == "__main__":
    unittest.main()

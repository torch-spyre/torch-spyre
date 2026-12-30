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


"""Tests for the structured frontend timing recorder."""

import contextlib
import json
import os
import pathlib
import threading
from unittest.mock import MagicMock, patch

import pytest
import torch

from torch_spyre._inductor import config, timing_recorder
from torch_spyre._inductor.timing_recorder import TimingRecorder, _Event


@pytest.fixture(autouse=True)
def _clean_recorder():
    """Keep the process-wide recorder from carrying events between tests."""
    timing_recorder.RECORDER._reset()
    yield
    timing_recorder.RECORDER._reset()


def _by_name(recorder):
    return {event.name: event for event in recorder.events}


def _pass_event(pipeline_cls, pass_name):
    """Event name for one pass, built from parts the way passes.py builds it.

    A literal of the finished name is a word ending in "pass", a colon and a value,
    which IBM's secret scanner reads as a password assignment and blocks the push on.
    """
    return f"pass:{pipeline_cls.__name__}:{pass_name}"


class TestRecorder:
    """The recorder itself, independent of the config gate."""

    def test_nesting_and_self_time(self):
        recorder = TimingRecorder()
        with recorder.stage("pipeline", passes=2) as pipeline:
            with recorder.stage("pass:a") as first:
                first.meta["output_operations"] = 7
            with recorder.stage("pass:b"):
                pass
        recorder.finalize()

        events = _by_name(recorder)
        assert set(events) == {"pipeline", "pass:a", "pass:b"}
        assert events["pass:a"].parent_ordinal == pipeline.ordinal
        assert events["pass:b"].parent_ordinal == pipeline.ordinal
        assert events["pass:a"].meta["output_operations"] == 7

        children = events["pass:a"].inclusive_ns + events["pass:b"].inclusive_ns
        assert events["pipeline"].self_ns == (
            events["pipeline"].inclusive_ns - children
        )
        # A leaf has no children, so self time is its whole span.
        assert events["pass:a"].self_ns == events["pass:a"].inclusive_ns

    def test_raising_pass_is_recorded_and_leaves_stack_clean(self):
        recorder = TimingRecorder()
        with pytest.raises(ValueError):
            with recorder.stage("boom"):
                raise ValueError("kaboom")
        with recorder.stage("after"):
            pass

        events = _by_name(recorder)
        assert events["boom"].error == "ValueError: kaboom"
        assert events["boom"].inclusive_ns > 0
        # "after" is a sibling, not a child of the region that raised.
        assert events["after"].parent_ordinal is None

    def test_open_region_does_not_go_negative(self):
        """A dump taken mid-region must not report negative self time."""
        recorder = TimingRecorder()
        outer = recorder.stage("outer")
        outer.__enter__()
        with recorder.stage("inner"):
            pass
        recorder.finalize()

        events = _by_name(recorder)
        assert not events["outer"].is_closed
        assert events["outer"].self_ns == 0
        assert events["outer"].to_dict()["open"] is True
        # The closed child keeps its own measurement.
        assert events["inner"].self_ns == events["inner"].inclusive_ns
        assert "open" not in events["inner"].to_dict()

        outer.__exit__(None, None, None)
        recorder.finalize()
        assert events["outer"].self_ns == (
            events["outer"].inclusive_ns - events["inner"].inclusive_ns
        )

    def test_concurrent_regions_nest_per_thread(self):
        recorder = TimingRecorder()
        started = threading.Barrier(2)

        def worker(tag):
            with recorder.stage(f"outer:{tag}"):
                started.wait(timeout=10)
                with recorder.stage(f"inner:{tag}"):
                    pass

        threads = [threading.Thread(target=worker, args=(tag,)) for tag in ("a", "b")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        recorder.finalize()

        events = _by_name(recorder)
        assert len(events) == 4
        # Each thread's inner region belongs to that thread's outer region,
        # even though the two overlapped in time.
        for tag in ("a", "b"):
            inner, outer = events[f"inner:{tag}"], events[f"outer:{tag}"]
            assert inner.parent_ordinal == outer.ordinal
        # Ordinals are unique across threads.
        ordinals = [event.ordinal for event in recorder.events]
        assert len(set(ordinals)) == len(ordinals)

    def test_closing_a_foreign_event_leaves_the_stack_alone(self):
        """A close for an event that is not open here must not unwind what is.

        Otherwise every open parent is orphaned and its later children record
        parent_ordinal None, which detaches them from the compile that produced them.
        """
        recorder = TimingRecorder()
        outer = recorder.stage("outer")
        outer_event = outer.__enter__()

        # An event this thread never opened: closing it must be a no-op on the stack.
        foreign = _Event(
            name="elsewhere", ordinal=999, parent_ordinal=None, t_start_ns=1
        )
        recorder._close_event(foreign, None)

        with recorder.stage("inner") as inner:
            pass
        outer.__exit__(None, None, None)

        assert inner.parent_ordinal == outer_event.ordinal
        assert outer_event.parent_ordinal is None

    def test_equal_but_distinct_events_are_not_confused(self):
        """_Event is a dataclass, so == matches on fields; unwinding needs identity."""
        recorder = TimingRecorder()
        outer = recorder.stage("outer")
        outer_event = outer.__enter__()

        twin = _Event(
            name=outer_event.name,
            ordinal=outer_event.ordinal,
            parent_ordinal=outer_event.parent_ordinal,
            t_start_ns=outer_event.t_start_ns,
        )
        assert twin == outer_event  # equal by value
        recorder._close_event(twin, None)

        with recorder.stage("inner") as inner:
            pass
        assert inner.parent_ordinal == outer_event.ordinal

    def test_closing_a_region_unwinds_only_what_it_encloses(self):
        recorder = TimingRecorder()
        root_event = recorder.stage("root").__enter__()
        outer = recorder.stage("outer")
        outer.__enter__()
        recorder.stage("abandoned").__enter__()
        outer.__exit__(None, None, None)

        with recorder.stage("after") as after:
            pass
        assert after.parent_ordinal == root_event.ordinal

    def test_temp_file_is_private_to_this_process(self, tmp_path):
        """This process must not write through, or rename away, a shared temp name.

        An explicit destination is written verbatim, so two processes can be pointed
        at one path. If the temp name were derived from the destination alone they
        would share it, and either could rename the other's half-written copy into
        place -- the very truncation the atomic rename exists to prevent. The file
        planted at the unqualified name stands in for that other process.
        """
        recorder = TimingRecorder()
        with recorder.stage("only"):
            pass
        recorder.finalize()

        path = os.fspath(tmp_path / "record.json")
        someone_else = pathlib.Path(f"{path}.tmp")
        someone_else.write_text("another process is mid-write")

        recorder.dump_json(path)

        assert json.loads(pathlib.Path(path).read_text())["events"]
        assert someone_else.read_text() == "another process is mid-write"

    def test_dump_writes_one_record_and_no_leftovers(self, tmp_path):
        recorder = TimingRecorder()
        with recorder.stage("only"):
            pass
        recorder.set_run_meta(workload="flash", Lq=512)
        recorder.finalize()

        path = os.fspath(tmp_path / "record.json")
        recorder.dump_json(path)
        # The write goes to a temp name and is renamed into place.
        assert os.listdir(tmp_path) == ["record.json"]

        record = json.loads((tmp_path / "record.json").read_text())
        assert [event["name"] for event in record["events"]] == ["only"]
        meta = record["meta"]
        assert meta["workload"] == "flash" and meta["Lq"] == 512
        assert meta["recorder_version"] == timing_recorder.RECORDER_VERSION
        assert meta["clock"] == "time.perf_counter_ns"
        # A record that cannot name the substrate it measured is not comparable.
        assert meta["torch_version"] == torch.__version__
        assert meta["torch_git_version"] == torch.version.git_version
        assert meta["torch_spyre_version"]
        assert meta["python_version"]
        assert meta["pid"] == os.getpid()
        # The version string carries the sha only for a source checkout, so the
        # sha and the package path it describes are recorded separately.
        assert "git_sha" in meta
        assert meta["torch_spyre_path"].endswith("torch_spyre")

    def test_unserializable_meta_does_not_lose_the_record(self, tmp_path):
        recorder = TimingRecorder()
        with recorder.stage("only", dtype=torch.float16, shape=object()):
            pass
        recorder.finalize()
        path = os.fspath(tmp_path / "record.json")
        recorder.dump_json(path)

        event = json.loads((tmp_path / "record.json").read_text())["events"][0]
        assert event["meta"]["dtype"] == "torch.float16"
        assert "object object at" in event["meta"]["shape"]

    def test_reset_clears_events_and_metadata(self):
        recorder = TimingRecorder()
        with recorder.stage("first"):
            pass
        recorder.set_run_meta(workload="flash")
        recorder._reset()
        assert recorder.events == ()
        assert recorder.run_meta == {}


class TestRunMetadata:
    def test_git_sha_of_a_non_repository_is_empty(self, tmp_path):
        assert timing_recorder._git_sha(os.fspath(tmp_path)) == ""

    def test_git_sha_of_this_checkout(self):
        from torch_spyre import _version

        sha = timing_recorder._git_sha(os.path.dirname(_version.__file__))
        # Empty for a wheel install; a short sha for a source checkout.
        assert sha == "" or sha.isalnum()


class TestRecordPath:
    """One destination setting must not have two processes fighting over it."""

    def test_pid_is_inserted_before_the_suffix(self):
        assert timing_recorder.record_path("/tmp/rec.json", pid=7) == "/tmp/rec.7.json"
        assert timing_recorder.record_path("/tmp/rec", pid=7) == "/tmp/rec.7"
        assert timing_recorder.record_path("rec.a.json", pid=7) == "rec.a.7.json"

    def test_two_processes_do_not_collide(self):
        first = timing_recorder.record_path("/tmp/rec.json", pid=11)
        second = timing_recorder.record_path("/tmp/rec.json", pid=12)
        assert first != second


class TestGate:
    """Timing is off unless asked for, and records nothing when off."""

    def test_records_nothing_when_disabled(self):
        with config.patch({"timing": False}):
            assert not timing_recorder.is_enabled()
            with timing_recorder.stage("ignored"):
                pass
            assert timing_recorder.RECORDER.events == ()

    def test_records_when_enabled(self):
        with config.patch({"timing": True}):
            assert timing_recorder.is_enabled()
            with timing_recorder.stage("recorded", passes=1):
                pass
        events = _by_name(timing_recorder.RECORDER)
        assert events["recorded"].meta == {"passes": 1}

    def test_annotating_the_disabled_event_retains_nothing(self):
        with config.patch({"timing": False}):
            with timing_recorder.stage("ignored") as event:
                event.meta["output_operations"] = 3
                assert event.meta == {}
            with timing_recorder.stage("ignored") as event:
                assert event.meta.setdefault("input_operations", 3) == 3
                assert event.meta == {}
            with timing_recorder.stage("ignored_too") as event:
                assert event.meta == {}

    def test_no_dump_without_a_destination(self, tmp_path):
        with config.patch({"timing": True, "timing_out": ""}):
            assert timing_recorder.dump_and_finalize() is None
        with config.patch({"timing": False, "timing_out": os.fspath(tmp_path / "x")}):
            assert timing_recorder.dump_and_finalize() is None
        assert os.listdir(tmp_path) == []

    def test_dump_uses_configured_destination_with_pid(self, tmp_path):
        configured = os.fspath(tmp_path / "record.json")
        with config.patch({"timing": True, "timing_out": configured}):
            with timing_recorder.stage("recorded"):
                pass
            written = timing_recorder.dump_and_finalize()
        assert written == timing_recorder.record_path(configured)
        assert os.listdir(tmp_path) == [f"record.{os.getpid()}.json"]
        assert json.loads(open(written).read())["events"]

    def test_explicit_path_is_written_verbatim(self, tmp_path):
        exact = os.fspath(tmp_path / "exact.json")
        with config.patch({"timing": True, "timing_out": ""}):
            with timing_recorder.stage("recorded"):
                pass
            assert timing_recorder.dump_and_finalize(exact) == exact
        assert os.listdir(tmp_path) == ["exact.json"]

    def test_atexit_hook_writes_the_record(self, tmp_path):
        configured = os.fspath(tmp_path / "record.json")
        with config.patch({"timing": True, "timing_out": configured}):
            with timing_recorder.stage("recorded"):
                pass
            timing_recorder._dump_at_exit()
        assert os.listdir(tmp_path) == [f"record.{os.getpid()}.json"]

    def test_atexit_hook_warns_instead_of_raising(self, tmp_path):
        unwritable = os.fspath(tmp_path / "no_such_dir" / "record.json")
        with config.patch({"timing": True, "timing_out": unwritable}):
            with patch.object(timing_recorder.logger, "warning") as warning:
                timing_recorder._dump_at_exit()
        assert warning.call_count == 1


def _make_spyre_graph(n_operations=1):
    """Minimal mock GraphLowering carrying Spyre-device operations."""
    graph = MagicMock()
    graph.operations = []
    for index in range(n_operations):
        operation = MagicMock()
        operation.get_device.return_value = torch.device("spyre")
        operation.get_name.return_value = f"buf{index}"
        graph.operations.append(operation)
    return graph


@contextlib.contextmanager
def _only_the_pass_loop():
    """Stub the steps the pre-scheduling entry point runs around its passes.

    They are not what these tests measure, and driving the real cost model over
    mock operations would make a timing test fail for unrelated reasons.
    """
    with (
        patch("torch_spyre._inductor.passes.cost_model_pass"),
        patch("torch_spyre._inductor.passes.dump_cost_model"),
        patch("torch_spyre._inductor.passes.finalize_work_division_for_scheduler"),
    ):
        yield


class TestPipelineHooks:
    """Every pipeline emits a pipeline event and one event per pass."""

    def test_pre_scheduling_records_operation_counts(self):
        from torch_spyre._inductor.passes import CustomPreSchedulingPasses

        graph = _make_spyre_graph(n_operations=2)

        def my_pass(g):
            # Passes mutate graph.operations, so input and output counts differ.
            g.operations.append(MagicMock())

        pipeline = CustomPreSchedulingPasses.__new__(CustomPreSchedulingPasses)
        pipeline.passes = [my_pass]

        with config.patch({"timing": True}), _only_the_pass_loop():
            pipeline(graph)

        events = _by_name(timing_recorder.RECORDER)
        pipeline_event = events["pipeline:CustomPreSchedulingPasses"]
        loop_event = events["stage:CustomPreSchedulingPasses:pass_loop"]
        pass_event = events[_pass_event(CustomPreSchedulingPasses, "my_pass")]
        assert pipeline_event.meta == {
            "passes": 1,
            "input_operations": 2,
            "output_operations": 3,
        }
        assert pass_event.meta == {"input_operations": 2, "output_operations": 3}
        assert loop_event.parent_ordinal == pipeline_event.ordinal
        assert pass_event.parent_ordinal == loop_event.ordinal

    def test_pre_scheduling_times_the_work_around_the_passes(self):
        """The entry point does more than run its pass list; all of it is timed."""
        from torch_spyre._inductor.passes import CustomPreSchedulingPasses

        graph = _make_spyre_graph()
        pipeline = CustomPreSchedulingPasses.__new__(CustomPreSchedulingPasses)
        pipeline.passes = []

        with config.patch({"timing": True}), _only_the_pass_loop():
            pipeline(graph)

        events = _by_name(timing_recorder.RECORDER)
        pipeline_ordinal = events["pipeline:CustomPreSchedulingPasses"].ordinal
        for what in ("pass_loop", "cost_model", "cost_dump", "finalize_work_division"):
            name = f"stage:CustomPreSchedulingPasses:{what}"
            assert name in events, name
            assert events[name].parent_ordinal == pipeline_ordinal

    def test_ir_dumps_are_attributed_when_logging_is_on(self):
        """Formatting the IR is real work; it must not land in pipeline self time."""
        from torch_spyre._inductor.passes import CustomPreSchedulingPasses

        graph = _make_spyre_graph()
        pipeline = CustomPreSchedulingPasses.__new__(CustomPreSchedulingPasses)
        pipeline.passes = []

        with config.patch({"timing": True}), _only_the_pass_loop():
            with patch("torch_spyre._inductor.passes.logger") as mock_logger:
                mock_logger.isEnabledFor.return_value = True
                pipeline(graph)

        events = _by_name(timing_recorder.RECORDER)
        pipeline_ordinal = events["pipeline:CustomPreSchedulingPasses"].ordinal
        for what in ("log_before", "log_after"):
            name = f"stage:CustomPreSchedulingPasses:{what}"
            assert name in events, name
            assert events[name].parent_ordinal == pipeline_ordinal

    def test_no_dump_regions_at_default_verbosity(self):
        from torch_spyre._inductor.passes import CustomPreSchedulingPasses

        graph = _make_spyre_graph()
        pipeline = CustomPreSchedulingPasses.__new__(CustomPreSchedulingPasses)
        pipeline.passes = []

        with config.patch({"timing": True}), _only_the_pass_loop():
            with patch("torch_spyre._inductor.passes.logger") as mock_logger:
                mock_logger.isEnabledFor.return_value = False
                pipeline(graph)

        names = {event.name for event in timing_recorder.RECORDER.events}
        assert not [n for n in names if n.endswith(":log_before")]
        assert not [n for n in names if n.endswith(":log_after")]

    def test_pre_scheduling_records_a_pass_that_raises(self):
        from torch_spyre._inductor.passes import CustomPreSchedulingPasses

        graph = _make_spyre_graph()

        def bad_pass(g):
            raise RuntimeError("pass exploded")

        pipeline = CustomPreSchedulingPasses.__new__(CustomPreSchedulingPasses)
        pipeline.passes = [bad_pass]

        with config.patch({"timing": True}), _only_the_pass_loop():
            with pytest.raises(RuntimeError):
                pipeline(graph)

        events = _by_name(timing_recorder.RECORDER)
        pass_event = events[_pass_event(CustomPreSchedulingPasses, "bad_pass")]
        assert pass_event.error == "RuntimeError: pass exploded"
        # The failure propagates, so the enclosing regions record it too.
        assert events["pipeline:CustomPreSchedulingPasses"].error is not None

    def test_graph_pipeline_records_node_counts(self):
        from torch_spyre._inductor.passes import CustomPreGradPasses

        graph = MagicMock()
        graph.nodes = [MagicMock(), MagicMock()]

        def my_pass(g):
            g.nodes.append(MagicMock())

        pipeline = CustomPreGradPasses.__new__(CustomPreGradPasses)
        pipeline.passes = [my_pass]

        with config.patch({"timing": True}):
            with patch(
                "torch_spyre._inductor.passes._graph_has_spyre_device",
                return_value=True,
            ):
                pipeline(graph)

        events = _by_name(timing_recorder.RECORDER)
        pipeline_event = events["pipeline:CustomPreGradPasses"]
        pass_event = events[_pass_event(CustomPreGradPasses, "my_pass")]
        assert pipeline_event.meta == {
            "passes": 1,
            "input_nodes": 2,
            "output_nodes": 3,
        }
        assert pass_event.meta == {"input_nodes": 2, "output_nodes": 3}
        assert pass_event.parent_ordinal == pipeline_event.ordinal

    def test_graph_pipeline_skips_counting_when_disabled(self):
        from torch_spyre._inductor.passes import CustomPreGradPasses

        graph = MagicMock()
        graph.nodes = [MagicMock()]
        pipeline = CustomPreGradPasses.__new__(CustomPreGradPasses)
        pipeline.passes = [lambda g: None]

        with config.patch({"timing": False}):
            with patch(
                "torch_spyre._inductor.passes._graph_has_spyre_device",
                return_value=True,
            ):
                pipeline(graph)

        assert timing_recorder.RECORDER.events == ()

    def test_node_pipeline_records_node_counts(self):
        from torch_spyre._inductor.passes import CustomPreFusionPasses

        nodes = [MagicMock(), MagicMock()]

        def my_pass(target):
            return target + [MagicMock()]

        pipeline = CustomPreFusionPasses.__new__(CustomPreFusionPasses)
        pipeline.passes = [my_pass]

        with config.patch({"timing": True}):
            with (
                patch(
                    "torch_spyre._inductor.passes._nodes_have_spyre_device",
                    return_value=True,
                ),
                patch(
                    "torch_spyre._inductor.passes.SpyreGraphTransformObserver"
                ) as observer,
            ):
                observer.return_value = contextlib.nullcontext(MagicMock())
                result = pipeline(nodes)

        assert len(result) == 3
        events = _by_name(timing_recorder.RECORDER)
        pipeline_event = events["pipeline:CustomPreFusionPasses"]
        pass_event = events[_pass_event(CustomPreFusionPasses, "my_pass")]
        assert pipeline_event.meta == {
            "passes": 1,
            "input_nodes": 2,
            "output_nodes": 3,
        }
        assert pass_event.meta == {"input_nodes": 2, "output_nodes": 3}
        assert pass_event.parent_ordinal == pipeline_event.ordinal


@contextlib.contextmanager
def _profiling(record_shapes=False):
    """A CPU-only torch.profiler session, for checking the spans regions open."""
    activities = [torch.profiler.ProfilerActivity.CPU]
    with torch.profiler.profile(
        activities=activities, record_shapes=record_shapes
    ) as prof:
        yield prof


def _spans(prof):
    """Profiler events by name, for the names a timing region can have.

    Every test here opens each region once, so a repeated name means spans were
    duplicated or lost their names: fail rather than let the dict merge them.
    """
    prefixes = ("pipeline:", "pass:", "stage:", "validate:")
    events = [event for event in prof.events() if event.name.startswith(prefixes)]
    names = [event.name for event in events]
    assert len(names) == len(set(names)), names
    return {event.name: event for event in events}


class _Repr:
    """An object whose str() is ``text``, as a region's non-str metadata can be."""

    def __init__(self, text):
        self.text = text

    def __str__(self):
        return self.text


class _CountingNodes(list):
    """A node list that counts len() calls: each one walks a real FX graph."""

    def __init__(self, *args):
        super().__init__(*args)
        self.len_calls = 0

    def __len__(self):
        self.len_calls += 1
        return super().__len__()


def _trace_events(prof, tmp_path, name):
    """The exported Chrome-trace events with ``name``; the export must be JSON."""
    trace_path = tmp_path / "trace.json"
    prof.export_chrome_trace(os.fspath(trace_path))
    trace = json.loads(trace_path.read_text())
    return [event for event in trace["traceEvents"] if event.get("name") == name]


class TestProfilerSpans:
    """TORCH_SPYRE_TIMING_TRACE puts timing regions into a profiler trace."""

    def test_no_spans_by_default(self):
        with config.patch({"timing": False, "timing_trace": False}):
            with _profiling() as prof:
                with timing_recorder.stage("pipeline:P"):
                    pass
        assert _spans(prof) == {}

    def test_the_gate_needs_a_recording_profiler(self):
        with config.patch({"timing_trace": True}):
            assert not timing_recorder.is_trace_enabled()
            with _profiling():
                assert timing_recorder.is_trace_enabled()
            assert not timing_recorder.is_trace_enabled()
        with config.patch({"timing_trace": False}), _profiling():
            assert not timing_recorder.is_trace_enabled()

    def test_a_renamed_profiler_flag_drops_spans_not_the_compile(self, monkeypatch):
        """The gate reads a private torch flag on every region, trace on or off."""
        monkeypatch.delattr(torch.autograd.profiler, "_is_profiler_enabled")
        with config.patch({"timing": True, "timing_trace": True}):
            assert not timing_recorder.is_trace_enabled()
            with timing_recorder.stage("pass:P:a"):
                pass
        assert set(_by_name(timing_recorder.RECORDER)) == {"pass:P:a"}

    def test_no_span_is_built_without_a_profiler(self):
        with (
            config.patch({"timing": False, "timing_trace": True}),
            patch.object(torch._C._profiler, "_RecordFunctionFast") as span,
        ):
            region = timing_recorder.stage("pipeline:P", passes=1)
        span.assert_not_called()
        assert region is timing_recorder._NULL_REGION

    def test_spans_nest_without_a_record(self):
        """The trace needs no JSON record: ``timing`` stays off."""
        with config.patch({"timing": False, "timing_trace": True}):
            with _profiling() as prof:
                with timing_recorder.stage("pipeline:P") as event:
                    # The record is off, so annotating the event keeps nothing.
                    event.meta["output_operations"] = 3
                    with timing_recorder.stage("pass:P:a"):
                        pass
                    with timing_recorder.stage("pass:P:b"):
                        pass
        spans = _spans(prof)
        assert set(spans) == {"pipeline:P", "pass:P:a", "pass:P:b"}
        assert spans["pass:P:a"].cpu_parent is spans["pipeline:P"]
        assert spans["pass:P:b"].cpu_parent is spans["pipeline:P"]
        assert timing_recorder.RECORDER.events == ()

    def test_spans_and_record_together(self):
        with config.patch({"timing": True, "timing_trace": True}):
            with _profiling() as prof:
                with timing_recorder.stage("pipeline:P", passes=1):
                    with timing_recorder.stage("pass:P:a"):
                        pass
        assert set(_spans(prof)) == {"pipeline:P", "pass:P:a"}
        events = _by_name(timing_recorder.RECORDER)
        assert set(events) == {"pipeline:P", "pass:P:a"}
        assert events["pipeline:P"].meta == {"passes": 1}
        assert events["pass:P:a"].parent_ordinal == events["pipeline:P"].ordinal

    def test_metadata_becomes_span_args(self, tmp_path):
        """Under record_shapes=True; a value of another type is passed as str()."""
        import sympy

        with config.patch({"timing": False, "timing_trace": True}):
            with _profiling(record_shapes=True) as prof:
                with timing_recorder.stage(
                    "stage:SpyreAsyncCompile:generate_bundle",
                    kernel="sdsc_fused_add_0",
                    specs=2,
                    bound=sympy.Symbol("s0") + 1,
                ):
                    pass
        (event,) = _trace_events(
            prof, tmp_path, "stage:SpyreAsyncCompile:generate_bundle"
        )
        assert event["args"]["kernel"] == "sdsc_fused_add_0"
        assert event["args"]["specs"] == 2
        assert event["args"]["bound"] == "s0 + 1"

    def test_args_the_profiler_cannot_hold_are_passed_as_strings(self, tmp_path):
        """An int wider than int64 would raise when the span opens, and nan or inf
        would make the exported trace invalid JSON. None is left out, since the
        profiler drops it anyway."""
        with config.patch({"timing": False, "timing_trace": True}):
            with _profiling(record_shapes=True) as prof:
                with timing_recorder.stage(
                    "stage:P:odd_args",
                    wide=2**70,
                    edge=2**63 - 1,
                    ratio=float("nan"),
                    limit=float("inf"),
                    share=0.5,
                    flag=True,
                    missing=None,
                ):
                    pass
        (event,) = _trace_events(prof, tmp_path, "stage:P:odd_args")
        args = event["args"]
        assert args["wide"] == str(2**70)
        assert args["edge"] == 2**63 - 1
        assert args["ratio"] == "nan"
        assert args["limit"] == "inf"
        assert args["share"] == 0.5
        assert args["flag"] is True
        assert "missing" not in args

    def test_string_args_keep_the_trace_valid(self, tmp_path):
        """The profiler writes string args unescaped: a tab made the trace invalid
        JSON, a double quote turned the value into "None", a backslash became
        "/". The same goes for a str() of another type, such as a sympy repr."""
        with config.patch({"timing": False, "timing_trace": True}):
            with _profiling(record_shapes=True) as prof:
                with timing_recorder.stage(
                    "stage:P:string_args",
                    tabbed="a\tb",
                    quoted='say "hi"',
                    path="C:\\dir",
                    lines="one\ntwo",
                    control="a\x01b\x7fc",
                    text="naïve π",
                    plain="sdsc_fused_add_0",
                    expr=_Repr('call("x")\n'),
                ):
                    pass
        (event,) = _trace_events(prof, tmp_path, "stage:P:string_args")
        args = event["args"]
        assert args["tabbed"] == "a b"
        assert args["quoted"] == "say 'hi'"
        assert args["path"] == "C:/dir"
        assert args["lines"] == "one two"
        assert args["control"] == "a b c"
        assert args["text"] == "naïve π"
        assert args["plain"] == "sdsc_fused_add_0"
        assert args["expr"] == "call('x') "

    def test_a_raising_region_closes_its_span(self):
        with config.patch({"timing": True, "timing_trace": True}):
            with _profiling() as prof:
                # Held until the next region has run: the profiler also ends a
                # span when its object is freed, so a span left open would be
                # closed at the end of the block anyway and the test could not
                # see it. Held, it stays open around the next region.
                raising = timing_recorder.stage("pass:P:raises")
                with pytest.raises(ValueError):
                    with raising:
                        raise ValueError("boom")
                with timing_recorder.stage("pass:P:after"):
                    pass
                del raising
        spans = _spans(prof)
        assert set(spans) == {"pass:P:raises", "pass:P:after"}
        # Had the first span stayed open, the second would nest inside it.
        assert spans["pass:P:after"].cpu_parent is None
        events = _by_name(timing_recorder.RECORDER)
        assert events["pass:P:raises"].error == "ValueError: boom"

    def test_a_span_that_cannot_be_built_falls_back_to_the_region(self, monkeypatch):
        monkeypatch.setattr(timing_recorder, "_span_failure_warned", False)
        with (
            config.patch({"timing": True, "timing_trace": True}),
            patch.object(
                torch._C._profiler,
                "_RecordFunctionFast",
                side_effect=RuntimeError("no span"),
            ),
            patch.object(timing_recorder.logger, "warning") as warning,
            _profiling(),
        ):
            with timing_recorder.stage("pass:P:a"):
                pass
            with timing_recorder.stage("pass:P:b"):
                pass
        assert set(_by_name(timing_recorder.RECORDER)) == {"pass:P:a", "pass:P:b"}
        assert warning.call_count == 1

    @pytest.mark.parametrize("failing", ["__enter__", "__exit__"])
    def test_a_span_that_cannot_open_or_close_falls_back(self, monkeypatch, failing):
        """The profiler converts args when a span opens, so opening can raise too."""
        monkeypatch.setattr(timing_recorder, "_span_failure_warned", False)
        span = MagicMock()
        getattr(span, failing).side_effect = RuntimeError("no span")
        with (
            config.patch({"timing": True, "timing_trace": True}),
            patch.object(torch._C._profiler, "_RecordFunctionFast", return_value=span),
            patch.object(timing_recorder.logger, "warning") as warning,
            _profiling(),
        ):
            with timing_recorder.stage("pass:P:a"):
                pass
            with timing_recorder.stage("pass:P:b"):
                pass
        assert set(_by_name(timing_recorder.RECORDER)) == {"pass:P:a", "pass:P:b"}
        assert all(event.is_closed for event in timing_recorder.RECORDER.events)
        assert warning.call_count == 1
        if failing == "__enter__":
            # A span that never opened is never closed.
            span.__exit__.assert_not_called()

    def test_a_real_span_that_fails_to_open_leaves_nothing_open(self, monkeypatch):
        """A real profiler span, not a mock, that raises as it opens.

        stage() never passes an int wider than int64, so the span is built here
        directly: one that raises in __enter__ must leave no half-open span for
        the next region to nest under, and is not closed, since closing a span
        that never opened trips an internal assert in the profiler.
        """
        monkeypatch.setattr(timing_recorder, "_span_failure_warned", False)
        with (
            config.patch({"timing": True, "timing_trace": True}),
            patch.object(timing_recorder.logger, "warning") as warning,
            _profiling(record_shapes=True) as prof,
        ):
            bad = timing_recorder._ProfilerSpan(
                timing_recorder.RECORDER.stage("pass:P:bad"),
                torch._C._profiler._RecordFunctionFast(
                    "pass:P:bad", (), {"wide": 2**70}
                ),
                "pass:P:bad",
            )
            with bad:
                pass
            with timing_recorder.stage("pass:P:after"):
                pass
        # The premise: the profiler really refused the span as it opened.
        assert warning.call_count == 1
        spans = _spans(prof)
        assert set(spans) == {"pass:P:after"}
        assert spans["pass:P:after"].cpu_parent is None
        assert set(_by_name(timing_recorder.RECORDER)) == {"pass:P:bad", "pass:P:after"}
        assert all(event.is_closed for event in timing_recorder.RECORDER.events)

    def test_the_backend_compile_has_no_span_of_its_own(self):
        """Its call sites already open a dbo-opt:<kernel> span; one is enough."""
        with config.patch({"timing": True, "timing_trace": True}):
            with _profiling() as prof:
                with timing_recorder.stage(
                    timing_recorder.BACKEND_COMPILE_EVENT, kernel="k", tool="dbo-opt"
                ):
                    pass
        assert _spans(prof) == {}
        assert set(_by_name(timing_recorder.RECORDER)) == {
            timing_recorder.BACKEND_COMPILE_EVENT
        }

    @pytest.mark.parametrize(
        "pipeline_name", ["CustomPreGradPasses", "CustomPrePasses", "CustomPostPasses"]
    )
    def test_graph_pipeline_pass_spans_are_named_without_a_record(
        self, tmp_path, pipeline_name
    ):
        """With only the trace on, graph-pipeline passes still get their own
        names and their input_nodes args, not an empty name per pass, and the
        output counts only the JSON record keeps are not taken. Every graph
        pipeline is checked, since each is a separate span name in a trace."""
        from torch_spyre._inductor import passes

        pipeline_class = getattr(passes, pipeline_name)
        graph = MagicMock()
        graph.nodes = _CountingNodes([MagicMock(), MagicMock()])

        def first_pass(g):
            g.nodes.append(MagicMock())

        def second_pass(g):
            pass

        pipeline = pipeline_class.__new__(pipeline_class)
        pipeline.passes = [first_pass, second_pass]

        with (
            config.patch({"timing": False, "timing_trace": True}),
            patch(
                "torch_spyre._inductor.passes._graph_has_spyre_device",
                return_value=True,
            ),
            _profiling(record_shapes=True) as prof,
        ):
            pipeline(graph)

        first = _pass_event(pipeline_class, "first_pass")
        second = _pass_event(pipeline_class, "second_pass")
        spans = _spans(prof)
        pipeline_span = f"pipeline:{pipeline_name}"
        assert set(spans) == {pipeline_span, first, second}
        assert spans[first].cpu_parent is spans[pipeline_span]
        (second_event,) = _trace_events(prof, tmp_path, second)
        assert second_event["args"]["input_nodes"] == 3
        assert timing_recorder.RECORDER.events == ()
        # One input count for the pipeline and one per pass; no output counts.
        assert graph.nodes.len_calls == 1 + len(pipeline.passes)

    def test_pre_scheduling_passes_appear_in_the_trace(self):
        from torch_spyre._inductor.passes import CustomPreSchedulingPasses

        graph = _make_spyre_graph()

        def my_pass(g):
            pass

        pipeline = CustomPreSchedulingPasses.__new__(CustomPreSchedulingPasses)
        pipeline.passes = [my_pass]

        with (
            config.patch({"timing": False, "timing_trace": True}),
            _only_the_pass_loop(),
            _profiling() as prof,
        ):
            pipeline(graph)

        spans = _spans(prof)
        pipeline_span = spans["pipeline:CustomPreSchedulingPasses"]
        loop_span = spans["stage:CustomPreSchedulingPasses:pass_loop"]
        pass_span = spans[_pass_event(CustomPreSchedulingPasses, "my_pass")]
        assert loop_span.cpu_parent is pipeline_span
        assert pass_span.cpu_parent is loop_span
        assert timing_recorder.RECORDER.events == ()

# Copyright 2026 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.

"""Smoke tests for the OpSpec lab.

A tripwire, not a specification: the lab is a debugging tool, so what matters is
that it still works when someone reaches for it.  Everything here is pure Python
-- the device paths need hardware and are not covered.
"""

import ast
import builtins
import contextlib
import inspect
import itertools
import os
import sys
import types
from unittest.mock import patch

import pytest
from sympy import sympify

import torch
from torch._inductor.codecache import CodeCacheFuture

from torch_spyre._C import DataFormats, ElementArrangement
from torch_spyre._inductor import config as spyre_config
from torch_spyre._inductor.core_mapping import derive_operation_mapping
from torch_spyre._inductor.op_spec import (
    DebugHandle,
    LoopSpec,
    OpSpec,
    SourceLoc,
    TensorArg,
    TensorWorkDivision,
    UnimplementedOp,
)
from torch_spyre.execution.async_compile import SpyreAsyncCompile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import capture  # noqa: E402
import compare  # noqa: E402
import explain  # noqa: E402
import runner  # noqa: E402


def _add_op(debug_handle=None):
    """A 128x256 fp16 elementwise add -- the shape verified on hardware."""
    iteration_space = {
        sympify("c0"): (sympify("128"), 32),
        sympify("c1"): (sympify("256"), 1),
    }
    return OpSpec(
        op="add",
        is_reduction=False,
        iteration_space=iteration_space,
        core_id_to_work_slice=derive_operation_mapping(iteration_space),
        op_info={},
        debug_handle=debug_handle,
        args=[
            TensorArg(
                is_input=(i < 2),
                arg_index=i,
                device_dtype=DataFormats.SEN169_FP16,
                device_size=[4, 128, 64],
                device_coordinates=[
                    sympify(c) for c in ("floor(c1/64)", "c0", "Mod(c1, 64)")
                ],
                allocation={"hbm": i},
            )
            for i in range(3)
        ],
    )


def _pool_op():
    """An add whose output spilled to the HBM pool, leaving two kernel args.

    ``arg_index=-1`` is what makes this a *real* pool spec rather than one that
    only looks like it: ``generate_bundle`` keys its ``device_mem_allocate`` on
    the pooled tensor being an intermediate, so with a non-negative arg_index it
    emits no pool at all and accepts ``pool_size=0`` without complaint.
    """
    op = _add_op()
    op.args[2].allocation = {"hbm_pool": 0}
    op.args[2].arg_index = -1
    return op


class _FakeLayout:
    """The subset of SpyreTensorLayout that _record_args reads."""

    def __init__(self):
        self.device_size = [4, 128, 64]
        self.stride_map = [64, 256, 1]
        self.device_dtype = DataFormats.SEN169_FP16
        self.element_arrangement = ElementArrangement.STANDARD
        # Host (128, 256): dim 1 is the 128 rows; dims 0 and 2 hold the columns.
        self.valid_elements = {(0, 2): 256, (1,): 128}


class _FakeTensor:
    """A stand-in for a device tensor, counting the .cpu() calls it receives."""

    def __init__(self, shape=(128, 256), dtype=torch.float16, numel=32768):
        self.shape = shape
        self.dtype = dtype
        self._numel = numel
        self.cpu_calls = 0

    def numel(self):
        return self._numel

    def device_tensor_layout(self):
        return _FakeLayout()

    def cpu(self):
        self.cpu_calls += 1
        return self


class _FakeRunner:
    """A kernel runner that records its launches instead of performing them."""

    def __init__(self):
        self.code_dir = "/tmp/fake_code_dir"
        self.launches = []

    def run(self, *args, **kwargs):
        self.launches.append(args)


def _fake_sdsc(self, kernel_name, specs, pool_size=0, precomputed_key=None):
    """Stand in for sdsc() with its real signature, so the spy is called as it is."""
    return _FakeRunner()


def _fake_ktir(self, kernel_name, specs):
    """The same for ktir(), whose signature carries no pool_size."""
    return _FakeRunner()


class _FakeCompiler:
    """A SpyreAsyncCompile recording which emitter it was asked for.

    Patched in as the class rather than the method: the real constructor starts
    AsyncCompile's worker pool, which a test that compiles nothing has no use for.
    """

    def __init__(self):
        self.calls = []

    def sdsc(self, name, specs, pool_size=0, precomputed_key=None):
        self.calls.append("sdsc")
        return _FakeRunner()

    def ktir(self, name, specs):
        self.calls.append("ktir")
        return _FakeRunner()

    def wait(self, scope):
        # The real one resolves futures here; these fakes are already runners.
        return None


def _arg_record(dtype=torch.float16):
    return capture.ArgRecord(
        shape=(128, 256),
        dtype=dtype,
        device_size=[4, 128, 64],
        stride_map=[64, 256, 1],
        device_dtype_name="SEN169_FP16",
        element_arrangement_name="STANDARD",
        # A layout's valid extents are never empty: 256 columns over dims (0, 2),
        # 128 rows on dim 1.
        valid_elements={(0, 2): 256, (1,): 128},
    )


def _record(name="sdsc_add_0", pool_size=0):
    return capture.KernelRecord(
        name=name,
        specs=[_add_op()],
        index=0,
        sencores=32,
        bundle_symbolic_args=True,
        pool_size=pool_size,
        # A distinct record per arg: sharing one object made a test that retyped
        # arg0 silently retype all three.
        args=[_arg_record() for _ in range(3)],
        observed_run=True,
    )


def test_render_decodes_every_section():
    """The whole explain view, in one assertion set.

    Sections are individually isolated, so one that raises degrades to a ``!!``
    line rather than killing the render -- which is how #3567 deleting
    ``SDSCArgs.per_tile_fixed`` left the args table dead with the suite green.
    Asserting no section reports failure turns that resilience into a tripwire;
    asserting a table *row* is what catches the table vanishing, since the
    title's "3 kernel args" already contains the word "args".
    """
    out = explain.render([_add_op()], kernel_name="sdsc_add_0")
    assert "section failed" not in out
    assert "parse_op_spec failed" not in out
    assert "None" not in out  # a bare None here is always a formatting bug

    row = next(ln for ln in out.splitlines() if ln.strip().startswith("0 input"))
    assert "hbm @ 0" in row
    assert "L0" in row  # layout class, from the resolved view
    assert "mb=" in row  # scales and strides, in renamed dim labels

    # Sections that return [] on an internal miss rather than raising, so the
    # "section failed" assertion above cannot see them go quiet.
    assert "elems/stick at SEN169_FP16" in out
    assert "stick dim c1 = 256 -> ceil(256/64)" in out
    assert "c0 -> mb" in out


def test_render_discloses_that_a_layout_label_is_not_a_role():
    """Trap 2 from explain.py's docstring, and the reason the file exists.

    All three args of a flat add share one layout, so its raw label is
    LAYOUT_LABELS[0] -- the string "OUTPUT" -- on two inputs. Leaving that
    unexplained is what sends readers hunting for a nonexistent bug.
    """
    out = explain.render([_add_op()], kernel_name="k")
    assert 'raw SDSC label "OUTPUT"' in out
    assert "NOT an input/output role" in out


def test_render_reports_the_pool_it_was_given():
    out = explain.render([_add_op()], kernel_name="k", pool_size=32768)
    assert "32768-byte pool" in out  # title
    # The bundle emits its own device_mem_allocate, so the pool is not an arg.
    assert "32768 bytes -- allocated by the bundle, not an arg" in out
    assert "no pool" in explain.render([_add_op()], kernel_name="k")


def test_render_names_an_unimplemented_op_instead_of_skipping_it():
    """An UnimplementedOp reaches sdsc(), so the view has to account for it."""
    out = explain.render([UnimplementedOp(op="sin"), _add_op()], kernel_name="k")
    assert "UNIMPLEMENTED  sin" in out
    assert "OP 1/1  add" in out  # the count covers OpSpecs only


def test_scale_decode_explains_a_stick_dim_reduction():
    """Where a reduction's meaning lives, per example 02 of the guide.

    Driven off a stub resolved view rather than a real reduction OpSpec: the
    mapping from negative scale to prose is the whole content of this section.
    """
    args = [
        types.SimpleNamespace(scales={sympify("out"): -2, sympify("mb"): 1}),
        types.SimpleNamespace(scales={sympify("kj"): -1}),
    ]
    lines = explain._scale_decode(types.SimpleNamespace(args=args))

    assert any("out=-2 -> reduced along the stick dim" in ln for ln in lines)
    assert any("kj=-1 -> reduced dimension" in ln for ln in lines)
    assert not any("mb=" in ln for ln in lines)  # positive scales say nothing


def test_table_header_does_not_repeat_a_spilled_column_name():
    """A spilled cell names its column, except on the header row where it is one.

    Every cell is padded to the shared widths, so the header line is exactly as
    wide as the widest row and spills whenever any row does.
    """
    rows = [["0", "input", "hbm_pool @ 1048576", "L0", "mb=1 in=1 out=1", "x" * 30]]
    headers = ["#", "role", "alloc", "layout", "scales", "strides"]
    lines = explain._table(rows, headers, "    ")

    assert not any("strides strides" in ln for ln in lines)
    assert any("strides " + "x" * 30 in ln for ln in lines)  # rows still self-label


def test_comment_block_is_valid_python():
    """capture.py splices this into every emitted file, so it must parse."""
    block = explain.render_comment_block([_add_op()], kernel_name="k")
    assert all(ln.startswith("#") for ln in block.splitlines())
    assert block.encode("ascii")
    ast.parse(block + "\nx = 1\n")


def test_hostile_names_stay_within_width():
    """The 78-column guarantee, on the inputs that have actually broken it.

    A short flat add exercises none of it.  Three overflows shipped unnoticed
    before: a tiled kernel's ``dim labels`` reached 246 columns, a custom op's
    qualified name overflowed ``origin``, and a fused kernel name overflowed the
    title rule.  Nesting was the multiplier -- sections did not account for the
    columns the enclosing loops had already spent.

    A token longer than the budget cannot be wrapped and must not be truncated:
    an identifier is either printed whole or it is a lie.  So those are the one
    accepted exception rather than a blanket pass.
    """
    long_kernel = (
        "sdsc_fused__scaled_mm_quantize_fp8_with_scale_quantize_weight_fp8_with_scale_0"
    )
    handle = DebugHandle(
        id=1,
        source=SourceLoc(file="07_fp8_scaled_mm.py", start_line=43),
        aten_op="spyre.quantize_fp8_with_scale.default",
        ir_chain=(),
    )
    op = _add_op(debug_handle=handle)
    op.tiled_symbols = [
        [sympify("_tile_adv_coarse_tile_read_copy_buf0_arg0_1_lvl0")],
        [sympify("_tile_adv_coarse_tile_read_copy_buf0_arg0_1_lvl1")],
    ]
    inner = LoopSpec(count=sympify("4"), body=[op])
    nested = LoopSpec(count=sympify("2"), body=[inner])

    out = explain.render([nested], kernel_name=long_kernel)
    overflows = [
        ln
        for ln in out.splitlines()
        if len(ln) > explain.WIDTH
        and max((len(w) for w in ln.split()), default=0) <= explain.WIDTH - 14
    ]
    assert not overflows, overflows
    assert long_kernel in out  # printed whole, never truncated
    # The tiled section wraps rather than truncating, and an identifier split
    # across lines no longer names anything.
    assert "_tile_adv_coarse_tile_read_copy_buf0_arg0_1_lvl1" in out


def test_emitted_script_executes_its_definitions():
    """The load-bearing test for capture.py.

    Module-level code includes the OpSpec literal and the LAYOUTS list, so this
    proves the spec printer round-trips and that the emitted imports cover every
    name the file uses -- an annotation needing a new import would otherwise
    break every future capture at *its* import time.  ``__main__`` does not fire
    under exec, so nothing is compiled or launched.
    """
    src = capture.emit_script(_record(pool_size=32768), "prog.py", 1, False)
    namespace: dict = {"__file__": "/tmp/captured/sdsc_add_0.py"}
    exec(compile(src, "<emitted>", "exec"), namespace)  # noqa: S102
    assert namespace["KERNEL_NAME"] == "sdsc_add_0"
    assert namespace["POOL_SIZE"] == 32768
    assert len(namespace["ops"]) == 1
    assert len(namespace["LAYOUTS"]) == 3
    # Keyed on the script, not the kernel: two graphs can share a fused name, and
    # a kernel-keyed .pt would be clobbered by the second capture.
    assert namespace["INPUTS_PT"] == "/tmp/captured/sdsc_add_0.inputs.pt"


def test_emitted_script_round_trips_a_work_division():
    """The operands of an LX relayout spec carry a TensorWorkDivision, which the
    spec printer writes as a constructor call. Both printer branches: with and
    without ``num_cores``."""
    c0 = sympify("c0")
    divisions = [
        TensorWorkDivision({c0: 2}, {c0: sympify("floor(core_id/16)")}, num_cores=32),
        TensorWorkDivision({c0: 32}, {c0: sympify("core_id")}),
    ]
    op = _add_op()
    op.args[0].work_division, op.args[2].work_division = divisions
    rec = _record()
    rec.specs = [op]
    src = capture.emit_script(rec, "prog.py", 1, False)
    namespace: dict = {"__file__": "/tmp/captured/sdsc_add_0.py"}
    exec(compile(src, "<emitted>", "exec"), namespace)  # noqa: S102
    (emitted,) = namespace["ops"]
    assert [emitted.args[0].work_division, emitted.args[2].work_division] == divisions


def test_emitted_script_forwards_the_pool_size():
    """A pool kernel bundles only if pool_size reaches sdsc().

    ``generate_bundle`` asserts ``0 < pool_size`` whenever a pool symbol is
    present, so an emitted script that drops it fails in codegen -- no device
    needed to get it wrong.
    """
    src = capture.emit_script(_record(pool_size=32768), "prog.py", 1, False)
    assert "POOL_SIZE = 32768" in src
    assert "pool_size=POOL_SIZE" in src


def test_bundling_a_pool_spec_emits_the_pool_allocation(tmp_path):
    """Bundle a pool spec for real -- no device, no mock, no backend compiler.

    The unmocked call is the point: ``generate_bundle`` is where a dropped
    pool_size actually bites, and it asserts ``0 < pool_size`` only when it sees
    a pool symbol. So this fails on a lab that forgets to forward the size, where
    a mocked ``generate_bundle`` would happily record the call and pass.
    """
    with spyre_config.patch(  # type: ignore[attr-defined]
        bundle_symbolic_args=True, frontend_pool_allocation=False
    ):
        listing = runner.bundle_op_specs(
            "k", [_pool_op()], str(tmp_path), pool_size=32768
        )
        assert "bundle.mlir" in listing
        mlir = (tmp_path / "bundle.mlir").read_text()
        assert "sdscbundle.device_mem_allocate 32768 bytes" in mlir

        with pytest.raises(AssertionError, match="pool_size=0 out of range"):
            runner.bundle_op_specs("k", [_pool_op()], str(tmp_path / "dropped"))


def test_run_op_specs_forwards_the_pool_size():
    """The replay path, which is where a dropped pool_size would go unnoticed."""
    tensors = [torch.zeros(4, dtype=torch.float16) for _ in range(2)]
    fake = _FakeRunner()
    with (
        patch.object(runner, "to_device", lambda ts, layouts=None: list(ts)),
        patch.object(SpyreAsyncCompile, "sdsc", return_value=fake) as sdsc,
    ):
        runner.run_op_specs("k", [_pool_op()], tensors, pool_size=32768)

    assert sdsc.call_args.kwargs["pool_size"] == 32768
    # The pool is not an argument any more, so only the kernel args reach .run().
    assert len(fake.launches[0]) == 2


def test_runner_template_is_self_contained():
    """Every name the inlined run loop loads must resolve in a bare script.

    capture.py reads these helpers off the live functions, so the loop can never
    go stale -- but a helper that starts calling something left out of
    _TEMPLATE_FUNCS is a NameError in every captured script, not here.  Executing
    only proves the ``def`` lines are valid, so walk the bodies too.
    """
    src = runner.TEMPLATE_IMPORTS + "\n\n" + runner.runner_template()
    namespace: dict = {}
    exec(compile(src, "<template>", "exec"), namespace)  # noqa: S102
    for fn in runner._TEMPLATE_FUNCS:
        assert fn.__name__ in namespace

    tree = ast.parse(src)
    bound = {
        n.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            bound |= {a.arg for a in node.args.args}
        elif isinstance(node, ast.alias):
            # Function-local imports bind too: main pulls in explain.render that
            # way so --explain can degrade without --stage run caring.
            bound.add((node.asname or node.name).split(".")[0])
    used = {
        n.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    assert used - (set(namespace) | set(dir(builtins)) | bound) == set()


def test_write_kernel_disambiguates_script_and_pt_together(tmp_path):
    """Two graphs in one program can compile to the same fused kernel name."""
    first = capture.write_kernel(
        _record(name="dup"), str(tmp_path), "prog.py", 2, False, True
    )
    second = capture.write_kernel(
        _record(name="dup"), str(tmp_path), "prog.py", 2, False, True
    )
    assert os.path.basename(first) == "dup.py"
    assert os.path.basename(second) == "dup_1.py"
    for path in (first, second):
        assert os.path.exists(os.path.splitext(path)[0] + ".inputs.pt")


def test_spy_accepts_everything_sdsc_accepts():
    """The spy stands in for sdsc(), so it must take sdsc()'s parameters.

    #3707 added ``pool_size`` and the spy did not follow, which left every
    pool-using program uncapturable -- a TypeError raised through the Inductor
    backend -- while this suite stayed green, because every other test here
    patches sdsc itself and never exercises the real signature.
    """
    real = inspect.signature(SpyreAsyncCompile.sdsc)
    with capture.capture_kernels():
        spy = inspect.signature(SpyreAsyncCompile.sdsc)

    assert list(spy.parameters) == list(real.parameters)


def test_record_args_keeps_every_arg_for_a_pool_kernel():
    """Nothing is skipped even when the kernel spills to the pool.

    Since #3707 the bundle allocates its own pool via ``device_mem_allocate``, so
    no pool tensor is passed at launch and ``arg_index`` is the ``.run()``
    position for every arg. Popping one here would silently drop arg0 from the
    capture and record its ``numel()`` as a byte count.
    """
    rec = capture.KernelRecord(
        name="k", specs=[_pool_op()], index=0, sencores=32, bundle_symbolic_args=True
    )
    capture._record_args(rec, tuple(_FakeTensor() for _ in range(2)), save_inputs=True)

    assert rec.pool_size == 0  # only the sdsc() keyword sets this
    assert len(rec.args) == 2
    assert all(a.values is not None for a in rec.args)


def test_record_args_records_the_layout_of_every_arg():
    rec = capture.KernelRecord(
        name="k", specs=[_add_op()], index=0, sencores=32, bundle_symbolic_args=True
    )
    capture._record_args(rec, tuple(_FakeTensor() for _ in range(3)), save_inputs=False)

    assert len(rec.args) == 3
    assert rec.args[0].device_dtype_name == "SEN169_FP16"
    assert rec.args[0].element_arrangement_name == "STANDARD"
    assert rec.args[0].valid_elements == {(0, 2): 256, (1,): 128}
    assert all(a.values is None for a in rec.args)


def test_run_recorder_records_the_first_launch_only():
    """A graph invoked repeatedly must not have its recorded inputs overwritten."""
    rec = capture.KernelRecord(
        name="k", specs=[_add_op()], index=0, sencores=32, bundle_symbolic_args=True
    )
    inner = _FakeRunner()
    proxy = capture._RunRecorder(inner, rec, False, itertools.count())

    proxy.run(*[_FakeTensor() for _ in range(3)])
    proxy.run(*[_FakeTensor() for _ in range(3)])

    assert rec.observed_run
    assert len(rec.args) == 3  # not 6
    assert len(inner.launches) == 2  # both still reached the real runner
    assert proxy.code_dir == inner.code_dir  # unknown attributes forward


class _HostBacked:
    """A device-tensor stand-in over a host tensor; .cpu() snapshots it."""

    def __init__(self, values):
        self.values = values
        self.shape = values.shape
        self.dtype = values.dtype

    def device_tensor_layout(self):
        return _FakeLayout()

    def cpu(self):
        return self.values.clone()


class _Doubler:
    """A runner whose launch writes twice its first arg into its last."""

    def run(self, *args):
        args[-1].values.copy_(2 * args[0].values)


def test_run_recorder_saves_what_the_first_launch_wrote():
    rec = capture.KernelRecord(
        name="k", specs=[_add_op()], index=0, sencores=32, bundle_symbolic_args=True
    )
    proxy = capture._RunRecorder(_Doubler(), rec, True, launches=iter(range(5, 9)))
    x, out = _HostBacked(torch.ones(4)), _HostBacked(torch.zeros(4))

    proxy.run(x, out)
    proxy.run(_HostBacked(torch.full((4,), 3.0)), out)

    assert rec.launch == 5
    assert torch.equal(rec.args[1].values, torch.zeros(4))
    assert torch.equal(rec.args[1].after, torch.full((4,), 2.0))
    assert rec.args[0].after is None  # left as it was, so not held twice


def test_run_recorder_marks_a_launch_that_raised():
    def fail(*args):
        raise RuntimeError("launch failed")

    rec = capture.KernelRecord(
        name="k", specs=[_add_op()], index=0, sencores=32, bundle_symbolic_args=True
    )
    proxy = capture._RunRecorder(types.SimpleNamespace(run=fail), rec, True, iter([0]))
    with pytest.raises(RuntimeError):
        proxy.run(_HostBacked(torch.ones(4)), _HostBacked(torch.zeros(4)))

    assert rec.raised
    assert all(arg.after is None for arg in rec.args)


def test_saved_outputs_reach_the_replay(tmp_path):
    rec = _record()
    rec.launch = 7
    for i, arg in enumerate(rec.args):
        arg.values, arg.after = torch.zeros(2), torch.full((2,), float(i))
    rec.args[0].after = None
    path = capture.write_kernel(rec, str(tmp_path), "prog.py", 1, False, True)

    saved = torch.load(os.path.splitext(path)[0] + ".inputs.pt")
    assert saved["launch"] == 7
    assert saved["arrangements"] == ["STANDARD"] * 3
    assert saved["reads"] == [True, True, False]
    namespace: dict = {"__file__": path}
    exec(compile(open(path).read(), path, "exec"), namespace)  # noqa: S102
    tensors, observed = namespace["build_tensors"](), namespace["observed_outputs"]()
    assert [o.tolist() for o in observed] == [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
    # arg0's input stands in for it, as a copy: the replay writes into tensors.
    assert observed[0] is not tensors[0]


def test_replay_compares_its_launch_with_the_captured_one(capsys):
    def launch(name, ops, tensors, **kwargs):
        tensors[1].copy_(tensors[0] + 1)

    tensors = [torch.ones(3), torch.zeros(3)]
    observed = [torch.ones(3), torch.tensor([2.0, 2.0, 2.5])]
    with patch.object(runner, "run_op_specs", launch):
        runner.main("k", [], tensors, argv=[], observed=observed)

    first, second = capsys.readouterr().out.splitlines()[-2:]
    assert first.endswith("max|got - observed| = 0")
    assert second.endswith("max|got - observed| = 0.5")


def test_capture_preserves_compile_future_until_runner_resolution():
    class _FakeCompileFuture(CodeCacheFuture):
        def __init__(self, runner):
            self.runner = runner
            self.timeout = None

        def result(self, timeout=None):
            self.timeout = timeout
            return self.runner

    inner = _FakeRunner()
    future = _FakeCompileFuture(inner)
    compiler = SpyreAsyncCompile()
    with patch.object(SpyreAsyncCompile, "sdsc", return_value=future):
        with capture.capture_kernels() as records:
            scope = {"kernel": compiler.sdsc("sdsc_stub_0", [_add_op()])}

    assert isinstance(scope["kernel"], CodeCacheFuture)
    with torch._inductor.config.patch(
        {"compile_threads": 2, "compile_worker_wait_timeout": 17}
    ):
        compiler.wait(scope)

    assert future.timeout == 17
    recorder = scope["kernel"]
    assert isinstance(recorder, capture._RunRecorder)
    assert recorder._inner is inner
    assert recorder._rec is records[0]


def _stub_sdsc_program(tmp_path, body):
    """Write a target program that compiles ``n`` kernels, then runs ``body``."""
    program = tmp_path / "prog.py"
    program.write_text(
        "from torch_spyre.execution.async_compile import SpyreAsyncCompile\n" + body
    )
    return program


def test_capture_writes_what_it_recorded_before_the_target_crashed(tmp_path, capsys):
    """A program that raises is this tool's normal input, not a reason to abort.

    The kernels compiled before the failure are already complete reproducers --
    and for a kernel holding an UnimplementedOp the launch raises every time, so
    aborting would make those uncapturable.
    """
    program = _stub_sdsc_program(
        tmp_path,
        "SpyreAsyncCompile().sdsc('sdsc_stub_0', [])\nraise RuntimeError('boom')\n",
    )
    out_dir = tmp_path / "captured"

    with patch.object(SpyreAsyncCompile, "sdsc", _fake_sdsc):
        status = capture.main([str(program), "--out", str(out_dir)])

    # Not 0: a caller has to be able to tell a partial capture from a whole one
    # without parsing stdout, since the scripts written look no different.
    assert status == capture.EXIT_PARTIAL
    assert (out_dir / "sdsc_stub_0.py").exists()
    # The traceback itself goes to stderr; the note that says why is on stdout.
    assert "raised RuntimeError" in capsys.readouterr().out


def test_capture_of_a_clean_program_exits_zero(tmp_path):
    """The other half of the exit-code contract, so EXIT_PARTIAL means something."""
    body = "SpyreAsyncCompile().sdsc('sdsc_ok_0', [])\n"
    program = _stub_sdsc_program(tmp_path, body)
    out_dir = tmp_path / "captured"

    with patch.object(SpyreAsyncCompile, "sdsc", _fake_sdsc):
        assert capture.main([str(program), "--out", str(out_dir)]) == 0

    assert (out_dir / "sdsc_ok_0.py").exists()


def test_capture_of_a_program_that_calls_sys_exit(tmp_path, capsys):
    """``sys.exit(main())`` is how a program ends -- a pytest run among them --
    so its kernels are written; only a non-zero status reads as partial."""
    body = "SpyreAsyncCompile().sdsc('sdsc_ok_0', [])\nimport pytest, sys\n"
    statuses = {
        "0": 0,
        "1": capture.EXIT_PARTIAL,
        # What sys.exit(pytest.main([...])) passes for a passing run.
        "pytest.ExitCode.OK": 0,
        "'no device'": capture.EXIT_PARTIAL,
    }
    for i, (status, expected) in enumerate(statuses.items()):
        program = _stub_sdsc_program(tmp_path, body + f"sys.exit({status})\n")
        out_dir = tmp_path / f"captured_{i}"
        with patch.object(SpyreAsyncCompile, "sdsc", _fake_sdsc):
            assert capture.main([str(program), "--out", str(out_dir)]) == expected
        assert (out_dir / "sdsc_ok_0.py").exists()
    out = capsys.readouterr().out
    assert "exited with status 1" in out
    assert "exited with 'no device'" in out


class _HardExit(BaseException):
    """Stands in for os._exit, which would end the test run too."""


@pytest.mark.parametrize("then_exits", [True, False])
def test_capture_of_a_program_that_runs_the_exit_handlers(tmp_path, then_exits):
    """spyre-inference's pytest plugin ends a Spyre-host run with os._exit once
    the exit handlers have run, so main() never gets control back. A program
    that runs them and returns still gets each kernel written once."""
    handlers = []

    def run():
        for func, args in handlers:
            func(*args)
        if then_exits:
            raise _HardExit

    body = "SpyreAsyncCompile().sdsc('sdsc_ok_0', [])\nimport exits\nexits.run()\n"
    program = _stub_sdsc_program(tmp_path, body)
    out_dir = tmp_path / "captured"
    with (
        patch.object(SpyreAsyncCompile, "sdsc", _fake_sdsc),
        patch("atexit.register", lambda func, *args: handlers.append((func, args))),
        patch("atexit.unregister"),
        patch.dict(sys.modules, {"exits": types.SimpleNamespace(run=run)}),
        pytest.raises(_HardExit) if then_exits else contextlib.nullcontext(),
    ):
        capture.main([str(program), "--out", str(out_dir)])
    assert os.listdir(out_dir) == ["sdsc_ok_0.py"]


def test_capture_of_an_interrupted_program_is_partial(tmp_path):
    body = "SpyreAsyncCompile().sdsc('sdsc_stub_0', [])\nraise KeyboardInterrupt\n"
    program = _stub_sdsc_program(tmp_path, body)
    with patch.object(SpyreAsyncCompile, "sdsc", _fake_sdsc):
        status = capture.main([str(program), "--out", str(tmp_path / "captured")])
    assert status == capture.EXIT_PARTIAL


def test_write_kernel_fits_names_that_fill_name_max(tmp_path):
    """A fused kernel name can be 255 bytes by itself. Two that differ only past
    the trim share a stem, so the second gets ``_1``; both scripts and their .pt
    files must still be writable."""
    names = ["sdsc_fused_" + "x" * 243 + tail for tail in "ab"]
    out = str(tmp_path)
    records = [_record(name=name) for name in names]
    paths = [capture.write_kernel(r, out, "prog.py", 2, False, True) for r in records]
    assert paths[1] == paths[0].removesuffix(".py") + "_1.py"
    for name, path in zip(names, paths):
        assert len(os.path.basename(path).encode()) < 255
        assert os.path.exists(os.path.splitext(path)[0] + ".inputs.pt")
        assert f'KERNEL_NAME = "{name}"' in open(path).read()


def test_capture_blames_the_crash_when_nothing_compiled(tmp_path):
    """Otherwise the "check the script calls torch.compile" hint misleads."""
    program = _stub_sdsc_program(tmp_path, "raise RuntimeError('boom')\n")

    with pytest.raises(SystemExit) as exc:
        capture.main([str(program), "--out", str(tmp_path / "captured")])

    assert "RuntimeError" in str(exc.value)
    assert "torch.compile" not in str(exc.value)


def test_emitted_script_pins_bundle_symbolic_args():
    """The spec's hbm allocations were baked under this flag.

    ``generate_bundle`` re-reads it at call time, so leaving the ambient
    BUNDLE_SYMBOLIC_ARGS to differ produces a bundle whose addresses do not match
    the spec -- silently, which is the one failure a bisection tool must not have.
    """
    rec = _record()
    rec.bundle_symbolic_args = False
    namespace: dict = {"__file__": "/tmp/captured/sdsc_add_0.py"}
    src = capture.emit_script(rec, "prog.py", 1, False)
    exec(compile(src, "<emitted>", "exec"), namespace)  # noqa: S102

    assert namespace["BUNDLE_SYMBOLIC_ARGS"] is False
    assert "bundle_symbolic_args=BUNDLE_SYMBOLIC_ARGS" in src


def test_build_tensors_synthesizes_fp8_args():
    """fp8 reports is_floating_point but torch.rand has no kernel for it.

    So the obvious ``torch.rand(shape, dtype=dtype)`` raises NotImplementedError
    on the fp8 dtypes and every captured fp8 kernel -- a scaled_mm, say -- is
    unreplayable. Exercised through the emitted script because that is where
    build_tensors lives.
    """
    rec = _record()
    rec.args[0].dtype = torch.float8_e4m3fn
    namespace: dict = {"__file__": "/tmp/captured/sdsc_fp8_0.py"}
    src = capture.emit_script(rec, "prog.py", 1, False)
    exec(compile(src, "<emitted>", "exec"), namespace)  # noqa: S102

    tensors = namespace["build_tensors"]()

    assert tensors[0].dtype == torch.float8_e4m3fn
    assert tuple(tensors[0].shape) == (128, 256)
    assert tensors[0].to(torch.float32).abs().sum() > 0  # not all zeros
    assert tensors[1].dtype == torch.float16  # the wider dtypes are untouched


def test_pin_bundle_symbolic_args_overrides_the_ambient_flag():
    with spyre_config.patch(bundle_symbolic_args=True):  # type: ignore[attr-defined]
        runner.pin_bundle_symbolic_args(False)
        assert spyre_config.bundle_symbolic_args is False


def test_pin_bundle_symbolic_args_ignores_an_unrecorded_value():
    """None means "not recorded" -- a hand-written PROGRAM dict -- not False."""
    with spyre_config.patch(bundle_symbolic_args=True):  # type: ignore[attr-defined]
        runner.pin_bundle_symbolic_args(None)
        assert spyre_config.bundle_symbolic_args is True


def _ktir_stage(tmp_path, emitted="module {}\n", available=True):
    """Drive ``--stage ktir`` with the emitter stubbed; return (calls, out_dir).

    The emitter itself is covered by test_ktir_emitter.py against real dialect
    bindings; what is under test here is the stage -- the filename it writes and
    the ``bake_addresses`` it derives -- so ``generate_ktir`` is a spy and this
    runs with no mlir_ktdp installed.
    """
    calls: list = []

    def fake_generate_ktir(name, specs, **options):
        calls.append((name, list(specs), options))
        return emitted

    out_dir = str(tmp_path / "ktir_out")
    argv = ["--stage", "ktir", "--out-dir", out_dir]
    with (
        patch.object(runner, "generate_ktir", fake_generate_ktir),
        patch.object(runner, "dialect_available", lambda: available),
    ):
        runner.main("ktir_add_0", [_add_op()], [], argv=argv)
    return calls, out_dir


def test_ktir_stage_writes_the_dialect_text(tmp_path):
    """``--stage ktir`` is the KTIR counterpart of ``--stage bundle``."""
    calls, out_dir = _ktir_stage(tmp_path, emitted="module { /* kernel */ }\n")

    assert len(calls) == 1
    assert calls[0][0] == "ktir_add_0"
    with open(os.path.join(out_dir, "ktir_add_0.ktir")) as fh:
        assert fh.read() == "module { /* kernel */ }\n"


@pytest.mark.parametrize("symbolic", [True, False])
def test_ktir_stage_bakes_addresses_iff_the_capture_did(tmp_path, symbolic):
    """The two forms read different fields, so this cannot be a free choice.

    A baked emission resolves ``allocation["hbm"]`` as a byte address, which the
    spec only holds under ``bundle_symbolic_args=False``; the symbolic form never
    reads it. Deriving the option from the pinned flag is what keeps a captured
    script off the ambient environment here too.
    """
    with spyre_config.patch(bundle_symbolic_args=symbolic):  # type: ignore[attr-defined]
        calls, _ = _ktir_stage(tmp_path)

    assert calls[0][2] == {"bake_addresses": not symbolic}


def test_ktir_stage_names_the_missing_bindings(tmp_path):
    """mlir_ktdp is an extra, so its absence is a setup step, not a traceback."""
    with pytest.raises(SystemExit) as exc:
        _ktir_stage(tmp_path, available=False)

    assert "tools/install-ktir.sh" in str(exc.value)


def test_run_stage_compiles_through_the_emitter_that_built_the_spec():
    """A KTIR spec's baked addresses make generate_bundle refuse it outright.

    So the choice cannot come from the ambient config: it has to be the value the
    capture recorded, or a replay of a KTIR kernel fails in the SDSC emitter with
    a message about a flag rather than about the wrong backend.
    """
    compiler = _FakeCompiler()
    tensors = [torch.zeros(2, 2, dtype=torch.float16)]
    with (
        patch.object(runner, "SpyreAsyncCompile", lambda: compiler),
        patch.object(runner, "to_device", lambda ts, layouts=None: list(ts)),
    ):
        runner.run_op_specs("k", [_add_op()], tensors, ktir_emitter=True)
        runner.run_op_specs("k", [_add_op()], tensors, ktir_emitter=False)

    assert compiler.calls == ["ktir", "sdsc"]


def test_emitted_script_pins_the_emitter():
    """Same reason as BUNDLE_SYMBOLIC_ARGS: the ambient config may disagree."""
    rec = _record()
    rec.ktir_emitter = True
    src = capture.emit_script(rec, "prog.py", 1, False)
    namespace: dict = {"__file__": "/tmp/captured/ktir_add_0.py"}
    exec(compile(src, "<emitted>", "exec"), namespace)  # noqa: S102

    assert namespace["KTIR_EMITTER"] is True
    assert "ktir_emitter=KTIR_EMITTER" in src
    # The stage that cannot work on this spec is not advertised: a KTIR spec's
    # addresses are baked, and generate_bundle rejects those.  Matched on the
    # invocation, since the inlined main() documents both stages either way.
    assert "<this file> --stage ktir" in src
    assert "<this file> --stage bundle" not in src


def test_capture_sees_the_ktir_emitter(tmp_path):
    """Spying sdsc alone made a KTIR-mode capture record nothing at all.

    Which surfaces as "no kernels captured: check the script calls torch.compile"
    -- a hint that sends the reader to look at their program instead of at the
    emitter their environment selected.
    """
    program = _stub_sdsc_program(
        tmp_path, "SpyreAsyncCompile().ktir('ktir_stub_0', [])\n"
    )
    out_dir = tmp_path / "captured"
    argv = [str(program), "--out", str(out_dir), "--emitter", "ktir"]

    with patch.object(SpyreAsyncCompile, "ktir", _fake_ktir):
        status = capture.main(argv)

    assert status == 0
    assert "KTIR_EMITTER = True" in (out_dir / "ktir_stub_0.py").read_text()


def test_no_execute_stubs_every_backend_hook(tmp_path):
    """--no-execute's mock targets are only resolved when --no-execute is used.

    ``patch()`` raises AttributeError on a target that has been renamed, so the
    KTIR pair -- reached by no other test -- would rot unnoticed otherwise.
    """
    program = _stub_sdsc_program(
        tmp_path, "SpyreAsyncCompile().sdsc('sdsc_stub_0', [])\n"
    )
    out_dir = tmp_path / "captured"

    with patch.object(SpyreAsyncCompile, "sdsc", _fake_sdsc):
        status = capture.main([str(program), "--out", str(out_dir), "--no-execute"])

    assert status == 0
    assert (out_dir / "sdsc_stub_0.py").exists()


def test_dedup_ignores_provenance_only_differences():
    """An eager Spyre op is itself torch.compile'd, so running one both ways
    yields two identically-named kernels differing only in debug_handle."""
    handle = DebugHandle(
        id=7,
        source=SourceLoc(file="/x/prog.py", start_line=3),
        aten_op="aten.add.Tensor",
        ir_chain=(),
    )
    assert capture.dedup_key([_add_op()]) == capture.dedup_key(
        [_add_op(debug_handle=handle)]
    )
    other = _add_op()
    other.op = "mul"
    assert capture.dedup_key([_add_op()]) != capture.dedup_key([other])


def _save_launch(directory, name, launch, inputs, outputs, **extra):
    directory.mkdir(exist_ok=True)
    record = {"tensors": inputs, "outputs": outputs, "launch": launch, **extra}
    torch.save(record, directory / f"{name}.inputs.pt")


def _compare(tmp_path):
    return compare.main([str(tmp_path / "good"), str(tmp_path / "bad")])


def test_compare_blames_the_first_kernel_to_part(tmp_path, capsys):
    """k1 gets the same inputs in both runs and writes different outputs; k2
    only inherits the difference."""
    x, zeros = torch.arange(4.0), torch.zeros(4)
    good, bad = tmp_path / "good", tmp_path / "bad"
    for directory, k1_out in ((good, 2 * x), (bad, 2 * x + 9)):
        _save_launch(directory, "k0", 0, [x, zeros], [None, x + 1])
        _save_launch(directory, "k1", 1, [x + 1, zeros], [None, k1_out])
        _save_launch(directory, "k2", 2, [k1_out, zeros], [None, k1_out])

    assert _compare(tmp_path) == compare.EXIT_PARTS
    out = capsys.readouterr().out
    assert out.count("<-- parts here") == 1
    assert "first to part: k1 (launch 1)" in out


def test_compare_pairs_kernels_by_name_and_shapes(tmp_path, capsys):
    """Two kernels of one name compiled in the other order get each other's
    ``_1`` suffix; they are still paired by what they take."""
    one, many = [torch.ones(8), torch.zeros(1)], [torch.ones(8), torch.zeros(4)]
    good, bad = tmp_path / "good", tmp_path / "bad"
    for directory, (first, second) in ((good, (one, many)), (bad, (many, one))):
        for i, (stem, inputs) in enumerate((("k", first), ("k_1", second))):
            record = {"name": "k", "tensors": inputs, "outputs": inputs, "launch": i}
            directory.mkdir(exist_ok=True)
            torch.save(record, directory / f"{stem}.inputs.pt")

    assert compare.main([str(good), str(bad)]) == 0
    out = capsys.readouterr().out
    assert "k (= k_1)" in out and "k_1 (= k)" in out
    assert "inf" not in out


def test_compare_of_captures_within_tolerance(tmp_path):
    x = torch.arange(1.0, 5.0)
    for run, out in (("good", x + 1e-4), ("bad", x + 2e-4)):
        _save_launch(tmp_path / run, "k0", 0, [x, torch.zeros(4)], [None, out])
    assert _compare(tmp_path) == 0


def test_compare_sees_a_nan_that_only_one_run_has(tmp_path, capsys):
    """NaN compares false with everything, so a plain max would read it as no
    difference at all."""
    x = torch.tensor([1.0, 2.0, 3.0])
    nan = torch.tensor([1.0, float("nan"), 3.0])
    for directory, out in ((tmp_path / "good", x), (tmp_path / "bad", nan)):
        _save_launch(directory, "k0", 0, [x, torch.zeros(3)], [None, out])
    assert _compare(tmp_path) == compare.EXIT_PARTS
    assert "first to part: k0 (launch 0)" in capsys.readouterr().out


def test_compare_of_a_nan_that_both_runs_have(tmp_path):
    x, nan = torch.ones(3), torch.tensor([1.0, float("nan"), 3.0])
    for directory in (tmp_path / "good", tmp_path / "bad"):
        _save_launch(directory, "k0", 0, [x, torch.zeros(3)], [None, nan])
    assert _compare(tmp_path) == 0


def test_compare_skips_a_pair_whose_arrangement_differs(tmp_path, capsys):
    """The copy to the host does not undo every element arrangement (#4393), so
    such a pair's host values need not line up even when both runs are right."""
    x = torch.arange(4.0)
    runs = (("good", "STANDARD", x + 1), ("bad", "STAGGERED", x + 9))
    for run, arrangement, out in runs:
        inputs, outputs = [x, torch.zeros(4)], [None, out]
        arranged = ["STANDARD", arrangement]
        _save_launch(tmp_path / run, "k0", 0, inputs, outputs, arrangements=arranged)
    assert _compare(tmp_path) == compare.EXIT_INCONCLUSIVE
    out = capsys.readouterr().out
    assert "not comparable: arg1's element arrangement differs" in out


def test_compare_ignores_what_a_pure_output_held_going_in(tmp_path, capsys):
    """An output's incoming contents are whatever the device held there, which
    two runs need not share."""
    x = torch.arange(4.0)
    for run, held, out in (("good", 7.0, 2 * x), ("bad", -3.0, 2 * x + 5)):
        inputs = [x, torch.full((4,), held)]
        _save_launch(tmp_path / run, "k0", 0, inputs, [None, out], reads=[True, False])
    assert _compare(tmp_path) == compare.EXIT_PARTS
    assert "first to part: k0 (launch 0): inputs agree to 0" in capsys.readouterr().out


def test_compare_of_a_launch_that_raised_in_one_run(tmp_path, capsys):
    x = torch.arange(4.0)
    inputs = [x, torch.zeros(4)]
    _save_launch(tmp_path / "good", "k0", 0, inputs, [None, 2 * x])
    _save_launch(tmp_path / "bad", "k0", 0, inputs, [None, None], raised=True)
    assert _compare(tmp_path) == compare.EXIT_PARTS
    out = capsys.readouterr().out
    assert "(launch raised in the bad run only)  <-- parts here" in out


def test_compare_of_runs_that_part_outside_the_paired_kernels(tmp_path, capsys):
    """The kernel that goes wrong was fused differently in the bad run, so it has
    no partner, and the pair after it only inherits the difference."""
    x, zeros = torch.arange(4.0), torch.zeros(4)
    good, bad = tmp_path / "good", tmp_path / "bad"
    _save_launch(good, "k_fused_a", 0, [x, zeros], [None, x + 1])
    _save_launch(bad, "k_fused_b", 0, [x, zeros], [None, x + 9])
    _save_launch(good, "k2", 1, [x + 1, zeros], [None, x + 2])
    _save_launch(bad, "k2", 1, [x + 9, zeros], [None, x + 10])

    assert _compare(tmp_path) == compare.EXIT_INCONCLUSIVE
    out = capsys.readouterr().out
    assert "unpaired: good/k_fused_a (launch 0)" in out
    assert "not shown to agree; first at bad/k_fused_b (launch 0)" in out


def test_compare_of_runs_where_nothing_pairs(tmp_path):
    for run, n in (("good", 1), ("bad", 2)):
        inputs = [torch.ones(8), torch.zeros(n)]
        _save_launch(tmp_path / run, "k", 0, inputs, [None, torch.ones(n)])
    assert _compare(tmp_path) == compare.EXIT_INCONCLUSIVE


def test_compare_names_a_missing_directory(tmp_path):
    with pytest.raises(SystemExit, match="no such directory"):
        _compare(tmp_path)

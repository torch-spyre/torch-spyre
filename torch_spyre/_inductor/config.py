# Copyright 2025 The Torch-Spyre Authors.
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

import decimal
import math
import os
import sys
from typing import Any, Literal, TYPE_CHECKING
import warnings

from torch.utils._config_module import install_config_module


def _backend_loop_unroll_from_env() -> bool:
    value = os.environ.get("SPYRE_BACKEND_LOOP_UNROLL", "1")
    normalized = value.strip().lower()
    if normalized in ("1", "true", "yes"):
        return True
    if normalized in ("0", "false", "no"):
        return False
    raise ValueError(
        f"SPYRE_BACKEND_LOOP_UNROLL must be 1/true/yes or 0/false/no, got {value!r}"
    )


# Controls dbo-opt's SDSC-bundle loop unrolling, not the direct KTIR path.
# Resolve at import like the other options; config.patch can override it.
backend_loop_unroll: bool = _backend_loop_unroll_from_env()

lx_planning: bool = os.environ.get("LX_PLANNING", "1") == "1"
co_optimizing_lx_planning: bool = (
    os.environ.get("CO_OPTIMIZING_LX_PLANNING", "1") == "1"
)
hbm_pool_planning: bool = os.getenv("HBM_POOL_PLANNING", "1").lower() in (
    "1",
    "true",
    "yes",
)

# Bracket risky FallbackKernel calls (opaque device dispatches with no native
# Spyre lowering, e.g. custom ops or ops/eager.py's nested-torch.compile'd
# eager kernels) with per-buffer LX dump/restore clones, so a buffer this
# graph still has LX-resident across such a call survives whatever the
# opaque call's own kernel does to LX. Defaults on; set
# ENABLE_LX_CONTEXT_SWITCHING=0 to disable for debugging/bisection.
enable_lx_context_switching: bool = os.getenv(
    "ENABLE_LX_CONTEXT_SWITCHING", "1"
).lower() in (
    "1",
    "true",
    "yes",
)

# Move each collective's wait as late as its consumers allow, before
# spyre_fuse_nodes bundles contiguous compute. Independent compute then sits
# between the *_run call and wait_work in its own bundle, instead of being
# fused with the code that reads the collective's result. Off by default:
# collectives and compute share one in-order flex stream, so the hoisted
# kernel still runs after the collective and the split only adds a kernel
# launch. Set SPYRE_SINK_COLLECTIVE_WAITS=1 once collectives have their own
# stream.
sink_collective_waits: bool = os.getenv("SPYRE_SINK_COLLECTIVE_WAITS", "0").lower() in (
    "1",
    "true",
    "yes",
)

# Select who allocates the HBM pool for an SDSC bundle's intermediates:
# False (default) has the backend self-allocate via
# sdscbundle.device_mem_allocate, exactly matching pre-existing behavior.
# True has the front end allocate a real PyTorch tensor (via
# spyre_empty_with_layout) and pass its address in as %pool_base_addr.
frontend_pool_allocation: bool = os.getenv("FRONTEND_POOL_ALLOCATION", "0").lower() in (
    "1",
    "true",
    "yes",
)


def pool_allocated_by_frontend() -> bool:
    """Whether the front end, rather than the backend, allocates a kernel's pool.

    A choice on the SDSC path, where both mechanisms exist, and not one on the
    KTIR path: a KTIR kernel is a bare ``module { func.func }`` with no
    ``sdscbundle`` wrapper for ``device_mem_allocate`` to live in, so the pool can
    only arrive as a parameter the wrapper fills. Implied there rather than asked
    for, so that a pooled intermediate needs no flag to be emittable.

    Read through this function, not off ``frontend_pool_allocation``, by whoever
    decides to pass a pool or to give the signature a slot for one -- the two must
    agree, and they agree by both asking here.
    """
    # ``install_config_module`` below moves these names onto a wrapper object, so
    # they are attributes of this module and not globals of this function.
    cfg = sys.modules[__name__]
    return bool(cfg.frontend_pool_allocation or cfg.ktir_emitter)


# Emit a native conv2d SDSC (opFuncName="conv2d" on the "pt" unit) instead of
# the im2col+matmul decomposition (conv2d_via_bmm_decomp). Off by default: the
# decomposition remains the default path and the fallback for cases the direct
# lowering does not yet support (grouped/transposed/non-fp16). Despite the name,
# it also lowers conv1d (3D input).
conv2d_direct_lowering: bool = os.environ.get("SPYRE_CONV2D_DIRECT", "0") == "1"

# Extend the phase-2 matmul perf reorder (NDO) to the matmul's own output
# buffer in addition to its input buffers. Off by default until the
# interaction with downstream span limits is fully validated.
ndo_matmul_output_reorder: bool = (
    os.environ.get("SPYRE_NDO_MATMUL_OUTPUT_REORDER", "0") == "1"
)

# For a strided (stride>1) direct-lowered conv2d, forbid splitting the output
# spatial dims (i/j) across cores. A strided conv's output coordinates do not
# map to a contiguous input span per core, so a spatial split shuffles the
# result (same failure and fix as the depthwise conv work). Forcing
# dim_splits[i]=dim_splits[j]=1 keeps each core computing whole spatial rows/
# cols. Defaults on; set SPYRE_INDUCTOR_DISABLE_CONV2D_SPATIAL_SPLIT=0 to opt
# out (e.g. to measure the shuffle or once the planner models strided spans).
disable_conv2d_spatial_split: bool = (
    os.environ.get("SPYRE_INDUCTOR_DISABLE_CONV2D_SPATIAL_SPLIT", "1") == "1"
)

# Allow splitting a padded pool's padded output spatial dims across cores, as
# long as each core keeps more outputs than the pad (the backend's own work
# division applies the same limit).  Off by default: the backend cannot run
# these splits correctly yet (torch-spyre#7087).  Padded spatial dims then
# stay whole on each core.
pool_padded_spatial_split: bool = (
    os.environ.get("SPYRE_POOL_PADDED_SPATIAL_SPLIT", "0") == "1"
)

# Opt-in OpSpec->KTIR emitter (experimental, #3380). When enabled the scheduler
# emits ``async_compile.ktir(...)`` instead of the SDSC bundle, and
# ``create_tensor_arg`` populates the op-spec buffer name so the emitter has a
# stable per-buffer identity. Inert by default: the SDSC/flex path is unchanged.
ktir_emitter: bool = os.environ.get("TORCH_SPYRE_KTIR", "0") == "1"

# A .mlir declaring the target device for the KTIR path, passed to the backend
# compiler as ``--device``. An override, not a prerequisite: left unset the flag
# is omitted and dbo-opt falls back to its own default, so
# ``_check_ktir_device_prerequisites`` does not name this field.
ktir_device_mlir: str = os.environ.get("KTIR_DEVICE_MLIR", "")


# Wall-clock ceiling, in seconds, on ONE backend-compiler (dbo-opt) invocation,
# on both the bundle and the KTIR path. It bounds a wedged compiler -- which
# would otherwise block torch.compile forever with no diagnostic -- rather than
# policing slowness: a small kernel finishes in well under a second. Raise it if
# a large bundle legitimately needs longer; non-positive values disable the
# limit. The parent reads it and passes it to each compile, so a runtime
# ``config.patch`` also reaches compiles in Inductor's subprocess pool.
def _timeout_from_env(name: str, default: str) -> float:
    """The environment variable ``name`` (else ``default``) as a number of
    seconds; raises ``ValueError`` for anything that is not a finite float."""
    value = os.environ.get(name, default)
    try:
        timeout = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number of seconds, got {value!r}") from exc
    if not math.isfinite(timeout) or (timeout == 0 and decimal.Decimal(value) != 0):
        raise ValueError(
            f"{name} must be a finite number "
            f"of seconds representable as a float, got {value!r}"
        )
    return timeout


backend_compile_timeout_seconds: float = _timeout_from_env(
    "SPYRE_BACKEND_COMPILE_TIMEOUT_SECONDS", "60"
)


def _backend_pass_timing_from_env() -> bool:
    value = os.environ.get("SPYRE_BACKEND_PASS_TIMING", "0")
    normalized = value.strip().lower()
    if normalized in ("1", "true", "yes"):
        return True
    if normalized in ("0", "false", "no"):
        return False
    raise ValueError(
        f"SPYRE_BACKEND_PASS_TIMING must be 1/true/yes or 0/false/no, got {value!r}"
    )


# Debug aid: record each dbo-opt run, and through its --dbo-pass-trace-to each of
# its passes, under <temp dir>/spyre-pass-timing-<uid>/<pid>-<ns>/, and add them
# to the profiler traces this process exports (see "Timing the backend's passes" in
# docs/source/user_guide/profiling/environment_variables.md).
# It does not change the compiled code, so it is left out of the cache key.
backend_pass_timing: bool = _backend_pass_timing_from_env()

# Enable certified LX ownership changes: movement, exact fused-axis views,
# consumer-compatible producer order, and same-core restickify residency.
# Set SPYRE_LX_PLANNER_RELAYOUT=0 to disable these optional optimizations, not
# ownership validation. This does not change the allocator or LX memory budget.
lx_planner_relayout: bool = os.getenv("SPYRE_LX_PLANNER_RELAYOUT", "1").lower() in (
    "1",
    "true",
    "yes",
)

# Enable optional ownership proofs and local reads added after prefix support.
# Set SPYRE_LX_EXTENDED_OWNERSHIP=0 to keep the earlier ownership and prefix rules.
lx_extended_ownership: bool = os.getenv("SPYRE_LX_EXTENDED_OWNERSHIP", "1").lower() in (
    "1",
    "true",
    "yes",
)

# Let a co-optimizing solver that decides LX relayouts (one whose
# decides_lx_relayouts() is true) choose them. Set SPYRE_LX_SOLVER_RELAYOUT=0 to
# offer it no relayout candidates, so an edge whose views differ spills to HBM, and
# nothing else about the plan changes; unlike SPYRE_LX_PLANNER_RELAYOUT=0, which
# also turns off restickify residency and fused-axis views. It does not gate the
# first-fit fallback after a failed solve, which plans no LX relayouts: no
# placement-only solver supports paired buffers. For measuring what a relayout is
# worth (the cost-model sweep's `relayout` op) and for tests that need the spill
# side of an edge.
lx_solver_relayout: bool = os.getenv("SPYRE_LX_SOLVER_RELAYOUT", "1").lower() in (
    "1",
    "true",
    "yes",
)

# Let a split reduction's finished value stay in LX as the source of a relayout
# copy that reads only the finishing cores (the last reduction position of each
# group). Set SPYRE_LX_COMPLETED_REDUCTION_RELAYOUT=0 to keep those results in
# HBM while ordinary relayouts stay on, so this one feature can be rolled back
# alone. Independent of SPYRE_LX_PLANNER_RELAYOUT (which turns off every
# optional relayout) and SPYRE_LX_SOLVER_RELAYOUT (which gates the solver's
# relayout offers in general): this switch is read where a completed-reduction
# copy is discovered, on both the solver path and the committed collector.
lx_completed_reduction_relayout: bool = os.getenv(
    "SPYRE_LX_COMPLETED_REDUCTION_RELAYOUT", "1"
).lower() in (
    "1",
    "true",
    "yes",
)

# How many destination views the CP-SAT relayout enumeration keeps per
# (source, consumer) edge, cheapest first: a consumer with many equal-core
# divisions induces one distinct destination partition (one relayout copy the
# solver must place) per division, though it will read through at most one.
# On the spyre_attn decode graph with 16 unrolled KV blocks the unbounded
# enumeration built 5789 copies and CP-SAT's presolve outlived the time limit.
# 0 keeps every view.
lx_solver_relayout_groups_per_edge: int = int(
    os.getenv("SPYRE_LX_SOLVER_RELAYOUT_GROUPS_PER_EDGE", "4")
)

# Skip CP-SAT's presolve above this many free relayout copies in one solve;
# 0 (the default) never skips it, priced or not. Presolve once scaled
# super-linearly in the number of free copy residency literals (measured on the
# spyre_attn decode graph: 16 copies 5 s, 64 copies 13 s, 160 copies 40 s, 312
# copies past the 120 s limit). Constant-binding single-division copies and the
# table lowering's lin_max operand variables removed that cost, and a priced model
# searched without presolve can exhaust memory in the LNS workers. Kept as an
# escape hatch for a graph where presolve still outlives the time limit.
lx_solver_relayout_presolve_max_copies: int = int(
    os.getenv("SPYRE_LX_SOLVER_RELAYOUT_PRESOLVE_MAX_COPIES", "0")
)

# Rewrite mm(x, W) whose output is cut into two stick-aligned last-dim halves
# (a fused gate_up feeding a GLU such as SiluAndMul) into two mm(x, W[:, a:b]),
# so each half is a matmul output read in full and may stay in LX (the
# partial_read residency rule bars the fused output). W must be a graph input.
# Set SPYRE_SPLIT_GLU_MM=0 to disable.
split_glu_mm: bool = os.getenv("SPYRE_SPLIT_GLU_MM", "1").lower() in (
    "1",
    "true",
    "yes",
)

# Apply that rewrite only when each half is at most this fraction of the
# aggregate LX planning budget (sencores * per-core planning size). Above it the
# halves go to HBM anyway and the split only adds a second read of x.
split_glu_mm_lx_fraction: float = float(
    os.getenv("SPYRE_SPLIT_GLU_MM_LX_FRACTION", "0.5")
)

# ... and only when the matmul has at least this many rows. A decode-sized
# matmul gains nothing from LX and pays a second launch (measured slower at 8
# rows on granite-3.3-8b sizes).
split_glu_mm_min_rows: int = int(os.getenv("SPYRE_SPLIT_GLU_MM_MIN_ROWS", "128"))

allow_all_ops_in_lx_planning: bool = False

dxp_lx_frac_avail: float = float(os.environ.get("DXP_LX_FRAC_AVAIL", "0.2"))

sencores: int = int(os.getenv("SENCORES", "32"))

# Compiling for Spyre 1p5 (the backend compiler reads the same SENARCH). Its
# matmul takes BFLOAT16 inputs only, so a matmul input must already be BFLOAT16
# on the device: see spyre_kernel._check_sen1p5_matmul_inputs.
sen1p5: bool = os.environ.get("SENARCH", "").lower() == "sen1p5"

# Cap on bucket count (= max_size / granularity): the number of candidate
# iterations of a loop over a declared dimension, one correction slot each.
# 256 covers a 32K context at 128 tokens per page with granularity 1. Nothing
# in the kernel, launch or correction path reads this knob; the measurements
# behind the default are on #6432. A consumer may set it per process, by this
# env variable or on this module before the first declaration.
max_buckets: int = int(os.getenv("MAX_BUCKETS", "256"))

# Floor on a tensor.to("spyre", dynamic=...) reservation's `min`. The serving
# plugin's linear wrapper branches on a row count below this, which would
# become a branch on a symbol once that dim is dynamic. Real minima are far
# above it today, so this holds by luck rather than by construction --
# enforcing it at the reservation means a future caller can't quietly drop
# below it.
min_reserved_dim_size: int = int(os.getenv("MIN_RESERVED_DIM_SIZE", "8"))


def reservation_violations(
    dim_min: int,
    dim_max: int,
    granularity: int,
    *,
    enforce_min_floor: bool = True,
) -> list[str]:
    """Problems with ``(dim_min, dim_max, granularity)`` as a reservation contract.

    Shared by the two places such a triple is created: a user's own
    ``tensor.to("spyre", dynamic=...)`` declaration (``_monkey_patch.py``) and
    a derived output contract handed from one compiled kernel to the next
    (``reserved_dims_contract.py``'s ``output_reserved_dims``). A derived
    contract is held to the same structural bar as a typed one, instead of
    silently carrying a triple the declare-time path would have rejected.

    ``enforce_min_floor`` defaults on for a user-typed declaration, where
    ``min_reserved_dim_size`` matters (the serving plugin's eager row-count
    branching, see that constant's own docstring). A derived output contract
    is purely an internal compiler value with no such caller, and a real
    kernel-to-kernel contract routinely has a ``min`` under that floor (a
    reduction's output row count, say) -- so ``output_reserved_dims`` passes
    ``False``. The two divisibility rules hold on a derived contract by
    construction, given a valid input; the bucket cap does not (a derived
    granularity can be finer than any input's), so it is the one rule that
    genuinely needs checking there too.

    Empty when the triple is valid. Callers decide how to report a
    violation: a user-typed declaration raises ``ValueError``; a
    compiler-derived contract that fails the cap raises ``Unsupported``
    rather than silently stamping it or silently loosening the cap.
    """
    # install_config_module (below) moves every config value off this
    # module's plain globals and onto its own accessor, so a bare reference
    # to max_buckets/min_reserved_dim_size from here -- a function living in
    # this same file -- would raise NameError once the module is installed.
    # Re-importing it by name resolves through that accessor instead, the
    # same way every external caller (e.g. pass_utils.py) already reads it.
    from torch_spyre._inductor import config as _config

    violations = []
    if dim_min > dim_max:
        violations.append(f"min={dim_min} exceeds max={dim_max}")
    if dim_max % granularity != 0:
        violations.append(
            f"max={dim_max} is not a multiple of granularity={granularity}"
        )
    if dim_min % granularity != 0:
        violations.append(
            f"min={dim_min} is not a multiple of granularity={granularity}"
        )
    if enforce_min_floor and dim_min < _config.min_reserved_dim_size:
        violations.append(
            f"min={dim_min} is below the minimum supported reservation floor "
            f"({_config.min_reserved_dim_size})"
        )
    num_buckets = dim_max // granularity
    if num_buckets > _config.max_buckets:
        violations.append(
            f"max={dim_max} / granularity={granularity} = {num_buckets} buckets, "
            f"exceeding the cap of {_config.max_buckets} (config.max_buckets)"
        )
    return violations


# Ignore spyre_hint(work_div=...) and use the automatic work-distribution planner.
ignore_work_division_hints: bool = (
    os.environ.get("SPYRE_INDUCTOR_IGNORE_WORK_DIV_HINTS", "0") == "1"
)

# Temporary kill switch for removing a proven-redundant read copy after LX
# planning.  A failed proof leaves the original graph unchanged.
read_copy_elision: bool = os.getenv("SPYRE_READ_COPY_ELISION", "1").lower() in (
    "1",
    "true",
    "yes",
)

# Per-pass operation logging for CustomPreSchedulingPasses.
# Set to "all" or "1" to log after every pass, or a comma-separated list of
# pass function names (e.g., "split_multi_ops,insert_restickify") to log only
# after specific passes. Set via SPYRE_LOG_PASSES env var or programmatically.
log_passes: str = os.environ.get("SPYRE_LOG_PASSES", "")

# Destination for kernel_cost.<pid>.jsonl; empty is off, set also prices quietly.
kernel_cost_dir: str = os.environ.get("TORCH_SPYRE_KERNEL_COST_DIR", "")

# Structured per-compile timing records (timing_recorder.py).  Off by default;
# when off, a timed region records nothing and allocates no event, but the call
# site still builds its name and keyword arguments and this flag is still read,
# so it is cheap rather than free: measured at ~1.4 us per region off and ~3.9 us
# on (of which ~1.0 us is reading this flag through install_config_module, the
# same cost log_passes already pays per pass).  A compile emitting 132 regions
# pays ~0.2 ms off, ~0.5 ms on.  Records go to timing_out at process exit, or via
# timing_recorder.dump_and_finalize() for callers that want them sooner.
# Tests override with config.patch({"timing": True}) rather than the environment.
timing: bool = os.getenv("TORCH_SPYRE_TIMING", "0").lower() in (
    "1",
    "true",
    "yes",
)

# Destination for the timing record.  The pid is inserted before the suffix, so
# one setting is safe when a run fans out into several processes.  Empty means
# keep the events in memory and write nothing, which is what a caller reading
# timing_recorder.RECORDER directly wants.
timing_out: str = os.environ.get("TORCH_SPYRE_TIMING_OUT", "")

# Frontend timing regions as spans in a torch.profiler trace.  When on and a
# profiler is recording, every timing_recorder.stage() region (pipelines, passes,
# per-kernel stages) also opens a span of the same name on the compiling thread,
# where upstream's "(dynamo_timed)" spans already are.  Independent of ``timing``:
# this needs no JSON record, and the record needs no profiler.  Region metadata
# reaches the span's args only under record_shapes=True, a profiler rule.  Kept
# out of the cache key by the "timing" prefix below.
timing_trace: bool = os.getenv("TORCH_SPYRE_TIMING_TRACE", "0").lower() in (
    "1",
    "true",
    "yes",
)

# Measurement mode: run a compile through backend-input generation and stop
# before the backend compiler.  The frontend runs in full; every per-kernel
# backend invocation is skipped, so the compile produces no runnable
# kernel and calling one raises.  Never enable this to run a model -- it exists
# so a frontend measurement does not have to pay for the backend.
frontend_only: bool = os.getenv("TORCH_SPYRE_FRONTEND_ONLY", "0").lower() in (
    "1",
    "true",
    "yes",
)

# Predicted-runtime reporting from the analytical cost model (cost_model.py,
# cost_model_pass.py).  NOT related to work_division.cost_model_matmul_division,
# which is a separate model used to choose a matmul work division.
#   ""/"0"/"false"  disabled -- the pass returns before touching the graph, so
#                   leaving it off costs one attribute read per compilation
#   "1"/"true"/"yes"/"on"  print a per-kernel breakdown and the program total after
#                   pre-scheduling, and expose them as
#                   CustomPreSchedulingPasses.last_cost_report
# Reads SPYRE_DUMP_COST so existing sweep scripts keep working.  NOTE that value is
# ALSO read directly by dump_cost_model.cost_dump_enabled(); both accept the same
# spellings, so one value drives this pass and that older per-op dump together.
# Tests override with config.patch({"cost_model": "1"}) rather than the environment.
cost_model: str = os.environ.get("SPYRE_DUMP_COST", "")
# Append one JSON record per co-optimized graph to this file: the symbolic cost
# objective the solver minimized (per-bundle terms and relayout charges as sympy
# ``srepr`` strings), the symbol values the solve chose, and each term evaluated
# under them, plus any terms the engine adds outside the expression and the
# total it minimized (see ``cost_expr_record``). Read by the summarize-sdsc
# skill. Empty = off.
dump_cost_expr_file: str = os.environ.get("SPYRE_DUMP_COST_EXPR_FILE", "")

# Disable compiler-generated span-overflow coarse-tiling hints.
#
# Defaults to disabled (opt-in): span-overflow auto-tiling can synchronize
# compatible contiguous pointwise groups, but incompatible producer/consumer
# groups and reduction-dim tiling still need broader support. Set
# SPYRE_INDUCTOR_IGNORE_SPAN_OVERFLOW_HINTS=0 to opt in;
# tests exercising this path directly should override via
# config.patch({"ignore_span_overflow_hints": False}).
ignore_span_overflow_hints: bool = (
    os.environ.get("SPYRE_INDUCTOR_IGNORE_SPAN_OVERFLOW_HINTS", "1") == "1"
)


# Enable reduction-dim (Lk-style) coarse tiling. Defaults to enabled — this
# capability is exercised by passing tests today. Disabling it (or a future
# hardware limitation that can't support it) makes planning treat any op
# whose group requests reduction-dim tiling as unsupported, raising
# Unsupported rather than attempting to tile it.
enable_reduction_tiling: bool = (
    os.environ.get("SPYRE_INDUCTOR_ENABLE_REDUCTION_TILING", "1") == "1"
)

# Give split plain reductions (K_FAST_REDUCTION_OPS) the K-fast core order of
# split-K matmuls: the cores that share one output slice get adjacent core IDs.
# This only reorders cores; the planner picks the split.
k_fast_plain_reductions: bool = (
    os.environ.get("SPYRE_K_FAST_PLAIN_REDUCTIONS", "1") == "1"
)

# The same order for direct conv2d and conv1d (conv2d_direct_lowering) when they
# split their in-channel loop.
k_fast_conv2d: bool = os.environ.get("SPYRE_K_FAST_CONV2D", "1") == "1"

# The same order for topk and the index-masking ops (keep_by_index,
# mask_by_index) when they split k.
k_fast_topk: bool = os.environ.get("SPYRE_K_FAST_TOPK", "1") == "1"

# When True (default), HBM tensor addresses are emitted as runtime symbols
# with !sdscbundle.input_arg<index> parameters and input_arg_extract ops
# in the bundle.mlir.
# When False, HBM tensor addresses are baked as concrete integers.
# (SDSC path always symbolic as of #3741; baked mode only via the KTIR
# emitter, i.e. also requires ktir_emitter=True / TORCH_SPYRE_KTIR=1.)
bundle_symbolic_args: bool = os.environ.get("BUNDLE_SYMBOLIC_ARGS", "1") == "1"

# Cache and reuse sdsc.json files during codegen when two OpSpecs produce
# identical SuperDSC content, reducing bundle size for programs with loops.
# Set SPYRE_INDUCTOR_SDSC_CACHE=0 to disable.
sdsc_cache: bool = os.environ.get("SPYRE_INDUCTOR_SDSC_CACHE", "1") == "1"

# Layout solver class used by default in scratchpad.allocator.ScratchpadAllocator.
# Options:
#  "bestfit":      BestFitLayoutSolver,
#  "firstfit":     FirstFitLayoutSolver,
#  "simulated_annealing":  SimulatedAnnealingLayoutSolver, or -- when
#              ``co_optimizing_lx_planning`` is set -- SaCoOptimizingSolver, the
#              joint work-division + LX-placement annealer. Two different
#              solvers sharing one config value, not one solver in two modes.
#  "cpsat":    CpSatLayoutSolver (OR-Tools CP-SAT joint core-division +
#              LX placement, minimizing HBM transfer traffic) (default).
#
# For "cpsat" and "simulated_annealing" the value names a solver *family* whose
# joint-ness is selected by ``co_optimizing_lx_planning``; the placement-only
# solvers cannot co-optimize (see ``co_optimizing_lx_planning`` below). The
# joint "simulated_annealing" solver's search effort is set by
# ``sa_coopt_restarts`` and ``sa_coopt_steps_per_buffer`` below.

layout_solver: Literal["bestfit", "firstfit", "cpsat", "simulated_annealing"] = (
    os.environ.get("LAYOUT_SOLVER", "cpsat")  # type: ignore[assignment]
)

# co_optimizing_lx_planning requires a layout_solver whose solver is natively
# core-division-capable ("cpsat" with ortools installed, or
# "simulated_annealing"). Every other combination -- "bestfit"/"firstfit", or
# "cpsat" without ortools -- raises ValueError in select_allocator(); set
# co_optimizing_lx_planning=False to use placement-only solving.

# Wall-clock budget for one CP-SAT solve, in seconds, not for the whole pass.
# The co-optimizing allocator normally passes a cost expression, which is
# minimized in a single solve (CpSatLayoutSolver._minimize_cost_expr). Automatic
# coarse-tiling discovery can omit it when the solver chooses tilings using a
# linear cost. Without an expression, or when the table lowering refuses it
# and cpsat_table_lowering_fallback is on, CpSatLayoutSolver._run solves a
# lexicographic ladder instead, in stages named as the time-limit warning names
# them: residency, cut tiebreak, parallelism, division shape, tile count. Each
# stage that runs gets the full budget, so a graph that times out in every
# stage takes a multiple of it.
# A solve that times out with an incumbent returns that feasible but unproven
# plan and logs a warning; one without an incumbent raises SolveError, and
# scratchpad_planning falls back to first-fit placement. Raise it for graphs
# that warn or fall back; 0 disables it.
cpsat_time_limit_seconds: float = float(
    os.environ.get("CPSAT_TIME_LIMIT_SECONDS", "60")
)

# The largest table, in entries, the CP-SAT cost objective's table lowering
# (``scratchpad/cpsat_table_lowering.py``) makes.
cpsat_table_cap: int = int(os.environ.get("CPSAT_TABLE_CAP", "8192"))

# What a CP-SAT solve does when the table lowering refuses its cost objective: a
# table past ``cpsat_table_cap``, or a node it has no lowering for. Off (the
# default), the refusal fails the compile with ``TableLoweringError``. On, the
# solve logs a warning and falls back to its lexicographic ladder objective, which
# prices no relayout. Set CPSAT_TABLE_LOWERING_FALLBACK=1 to unblock a graph the
# tables refuse without a code change.
cpsat_table_lowering_fallback: bool = (
    os.environ.get("CPSAT_TABLE_LOWERING_FALLBACK", "0") == "1"
)

# Independent SA co-optimizer anneals per solve (layout_solver
# "simulated_annealing" with co_optimizing_lx_planning). Each starts from the
# same seed state with seed sa_cooptimizer._SEED + k; the lowest-energy plan
# wins, ties to the lowest seed, so the result is still reproducible. Must be
# at least 1. (#4857) The plan does not depend on how many cores run the
# restarts (see sa_coopt_parallel); only the solve time does.
#
# The default pair, 8 restarts at 100 steps per buffer, came out of the #5528
# re-tune: against 1 restart at 200 steps it lowers the predicted cost by about
# 1% on held-out models, in 0.6x the solve time on 8 cores and 4x on 1.
sa_coopt_restarts: int = int(os.environ.get("SPYRE_SA_COOPT_RESTARTS", "8"))

# Anneal steps per buffer that carries a division decision, per restart; capped
# by sa_cooptimizer._MAX_STEPS. Must be at least 1.
sa_coopt_steps_per_buffer: int = int(
    os.environ.get("SPYRE_SA_COOPT_STEPS_PER_BUFFER", "100")
)

# Run the SA co-optimizer's restarts in forked child processes, at most
# min(sa_coopt_restarts, get_rank_cpu_count()) at a time. The result does not
# depend on it: only the wall time does.
sa_coopt_parallel: bool = os.environ.get("SPYRE_SA_COOPT_PARALLEL", "1") == "1"

# Seconds a forked SA restart worker may run before it is killed and its
# restarts run again in the compiling process; non-positive disables the limit.
# A worker is also killed once it takes well over the time the first worker to
# finish took for the same number of restarts (sa_cooptimizer._STRAGGLER_FACTOR).
# Like sa_coopt_parallel, it changes only the wall time, never the plan.
sa_coopt_parallel_timeout_seconds: float = _timeout_from_env(
    "SPYRE_SA_COOPT_PARALLEL_TIMEOUT_SECONDS", "600"
)


def _positive_int_env(name: str) -> int | None:
    """``name`` as a positive integer, or None when it is unset or not one."""
    value = os.environ.get(name, "").strip()
    return int(value) if value.isdigit() and int(value) > 0 else None


# CPUs this process may use; sizes CP-SAT's parallel search worker pool (a
# deterministic-algorithms run still uses one worker). None detects the count,
# see ``get_cpu_count``. SPYRE_NUM_CPUS backs the default, the variable
# spyre-inference's ``threading_config`` reads for the same budget. A value
# that is not a positive integer (unset, ``0``, ``-2``, ``abc``) means None.
num_cpus: int | None = _positive_int_env("SPYRE_NUM_CPUS")


def get_cpu_count() -> int:
    """CPUs this process may actually use, after spyre-inference's
    ``threading_config.get_cpu_count``. Resolution order: ``num_cpus`` when it
    is a positive integer, else the cgroup v2 CPU quota, psutil's physical
    core count or ``os.cpu_count()``, whichever comes first, capped by the CPUs
    the affinity mask allows.

    ``os.cpu_count()`` reports every CPU on the host, even when a container's
    cgroup quota lets the process use only some of them. Sizing CP-SAT's worker
    pool to the host then oversubscribes the CPUs actually available: the search
    thrashes instead of progressing, and the other work in the container is
    starved."""
    # ``install_config_module`` below moves ``num_cpus`` onto a wrapper object,
    # so it is an attribute of this module and not a global of this function.
    cfg = sys.modules[__name__]
    if cfg.num_cpus is not None and cfg.num_cpus > 0:
        return cfg.num_cpus
    detected = _detected_cpu_count()
    # A cpuset (``taskset``, a pod's CPU set, a batch scheduler's binding) can
    # leave fewer CPUs to this process than any of the counts above.
    try:
        allowed = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):  # not on every platform
        return detected
    return max(1, min(detected, allowed))


def _detected_cpu_count() -> int:
    """The cgroup v2 CPU quota, else psutil's physical core count, else
    ``os.cpu_count()``: :func:`get_cpu_count` before the affinity mask."""
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()
        if quota != "max":
            return max(1, int(quota) // int(period))
    except (OSError, ValueError):
        pass
    try:
        import psutil

        physical = psutil.cpu_count(logical=False)
        if physical:
            return int(physical)
    except ImportError:
        pass
    return os.cpu_count() or 1


def local_ranks() -> int:
    """Ranks on this host: ``LOCAL_WORLD_SIZE`` when set (vLLM's workers set it),
    else the process group's size, else one. The global world size would
    over-divide the CPUs of a host that holds only some of the ranks."""
    try:
        return max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "")))
    except ValueError:
        pass
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return max(1, dist.get_world_size())
    except Exception:  # noqa: BLE001 - no process group means one rank
        pass
    return 1


def get_rank_cpu_count() -> int:
    """CPUs for this process's own parallel work when every rank on the host
    runs the same work at once, as tensor-parallel ranks compile together: an
    explicit ``num_cpus`` as it is (it is already this process's budget), else
    :func:`get_cpu_count` divided by :func:`local_ranks`, at least one."""
    cfg = sys.modules[__name__]
    if cfg.num_cpus is not None and cfg.num_cpus > 0:
        return cfg.num_cpus
    return max(1, get_cpu_count() // local_ranks())


# OpSpec validation at pipeline stage boundaries. Enabled by default to catch
# invariant violations early. Set SPYRE_VALIDATE_OP_SPECS=0 to disable.
validate_op_specs: bool = os.environ.get("SPYRE_VALIDATE_OP_SPECS", "1") == "1"

# Check that graph.operations is topologically ordered after every
# pre-scheduling pass, not only after the last one. The check after the last
# pass always runs and catches any pass that breaks the order; this one names
# the pass that did. Also checks that no op holds a buffer a pass replaced
# without repointing it (spyre-inference#1942). Off by default because it
# re-extracts the read set of every operation after every pass. Set
# SPYRE_VALIDATE_EVERY_PASS=1 to enable.
validate_every_pass: bool = os.environ.get("SPYRE_VALIDATE_EVERY_PASS", "0") == "1"

# Solver-driven coarse tiling: let the co-optimizing solve choose a coarse
# tiling for each op alongside its core division, and apply the tilings it
# selects. Off by default, and inert unless a joint co-opt path is active
# (co_optimizing_lx_planning, with layout_solver "cpsat" or
# "simulated_annealing"). Ops a spyre_hint or for_each_tile loop already tiles
# keep that tiling.
#
# Under the SA co-optimizer, anything the apply refuses raises rather than
# falling back, so any gap between what the search believes it may tile and
# what ``coarse_tile`` accepts is a compile failure. And the loop cost the
# search sees is only part of what ``predict_ops`` charges a real tiling, so it
# is not yet a calibrated brake on the tiling axis.
auto_coarse_tiling: bool = os.environ.get("AUTO_COARSE_TILING", "0") == "1"

# When symbolic cost_expr fails, use the fallback cost instead of erroring out
_cpsat_warn_on_cost_expr: bool = True
# Enable persistent on-disk caching of compiled Spyre kernels across
# invocations.
# Set SPYRE_KERNEL_CACHE=0 to disable.
# To force recompilation (bypass lookup but still save), use the standard
# PyTorch flag: TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 / set
# torch._inductor.config.force_disable_caches = True.
spyre_kernel_cache: bool = os.environ.get("SPYRE_KERNEL_CACHE", "0") == "1"

# Enable or disable uniqueness checks for optimal CP-SAT solutions to determine
# if an optimal solution is fully priced. The check is a second solve with no
# time limit, so it can run well past ``cpsat_time_limit_seconds`` on a hard model;
# not for production compiles.
enable_uniqueness_check: bool = (
    os.environ.get("SPYRE_ENABLE_UNIQUENESS_CHECK", "0") == "1"
)

# solver_relayout_edge_context's same-tile-group exception (#5057): without it,
# a coarse-tiled producer or consumer can never host a relayout candidate at
# all, even when the pair shares one loop_group_id (same iteration, same tile,
# direct read, no staging op between them). With it, every such edge is priced,
# which can enumerate and cost a large number of candidate divisions on a graph
# with many eligible same-group edges -- see #5609's compile-time report.
# This is not for_each_tile-specific: loop_group_id/LoopMember is stamped
# by for_each_tile_lowering.py AND by the separate declarative coarse-tiling
# path (scratchpad/coarse_tiling.py, wsr/coarse_tile.py), so the flag affects
# any graph with coarse-tiled ops sharing a loop_group_id with their consumer,
# through either mechanism.
# This trades a device-runtime boost for a compile-time slow-down. While
# investigating ways to speed up the compile side (#5609), we leave it off by
# default for now. Set SPYRE_LX_SAME_TILE_GROUP_RELAYOUT=1 to opt in.
lx_same_tile_group_relayout: bool = (
    os.environ.get("SPYRE_LX_SAME_TILE_GROUP_RELAYOUT", "0") == "1"
)

# Allow post-solve matmul output staging before an all-reduce's HBM copy.
# Set SPYRE_LX_COLLECTIVE_OUTPUT_STAGING=0 to disable this step alone.
lx_collective_output_staging: bool = (
    os.environ.get("SPYRE_LX_COLLECTIVE_OUTPUT_STAGING", "1") == "1"
)

# Share FX graph cache entries between processes on different Spyre cards (TP ranks).
device_agnostic_cache: bool = os.environ.get("SPYRE_DEVICE_AGNOSTIC_CACHE", "0") == "1"

# Settings left out of the Inductor FX graph cache key. This module is the Spyre
# backend's ``device_custom_config``, so ``save_config_portable`` puts every
# other setting's value in the key. A setting belongs here when it describes the
# machine rather than the graph, as Inductor's own ``compile_threads`` does: a
# cached compile is reused whatever its value is.
_cache_config_ignore_prefix: list[str] = [
    # The CP-SAT worker count: an explicit SPYRE_NUM_CPUS or patch would
    # otherwise split the cache by machine for identical graphs.
    "num_cpus",
    # A limit on compiler execution time, not an input to generated code.
    "backend_compile_timeout_seconds",
    # Whether the SA co-optimizer forks its restarts: the plan is the same
    # either way, only the wall time differs.
    "sa_coopt_parallel",
    # Measures the backend compiler; the code it produces is the same.
    "backend_pass_timing",
    # Where logs go and whether kernels are kept on disk: these do not change
    # the compiled code (spyre_kernel_cache only picks between the kernel disk
    # cache and a fresh backend compile). Without them, a run that only writes
    # its timing log to a new file cannot reuse any cached graph and compiles
    # everything again. These are prefixes: "timing" covers timing, timing_out
    # and timing_trace. A test in test_solver_relayout_decision.py pins what
    # each prefix matches.
    "timing",
    "dump_cost_expr_file",
    "kernel_cost_dir",
    "spyre_kernel_cache",
    # Read at call time; the generated code is the same for every value.
    "precomputed_kernel_key",
]

# Strict mode assumes that a block of uninitialized memory contains NaN
# values, that can corrupt operations if unmitigated
padding_strict_mode: bool = os.environ.get("SPYRE_PADDING_STRICT_MODE", "0") == "1"


def _precomputed_kernel_key_from_env() -> str:
    value = os.environ.get("TORCH_SPYRE_PRECOMPUTED_KERNEL_KEY", "0")
    normalized = value.strip().lower()
    if normalized in ("1", "true", "yes"):
        return "1"
    if normalized == "verify":
        return "verify"
    if normalized not in ("", "0", "false", "no"):
        warnings.warn(
            "TORCH_SPYRE_PRECOMPUTED_KERNEL_KEY must be 1/true/yes, verify or "
            f"0/false/no, got {value!r}; leaving it off",
            stacklevel=2,
        )
    return "0"


# Trust the kernel-cache key that codegen stored in the generated wrapper.
# Every async_compile.sdsc(...) call carries precomputed_key="<key>|<fp>"
# (None when it could not be computed): <key> is compute_specs_hash() of the
# call's specs and pool_size, <fp> a fingerprint of everything else that key
# depends on (see kernel_key_fingerprint in torch_spyre.execution.kernel_cache
# for the list). With the kernel cache on and this set to "1",
# sdsc() uses <key> when <fp> matches the running process instead of
# regenerating the SDSC JSON of every OpSpec just to rebuild the key; any
# mismatch falls back to compute_specs_hash(). "verify" computes both and
# raises PrecomputedKernelKeyMismatch if they differ (for tests). Read at call
# time; the generated code is the same for every value, so it is left out of
# the cache key. Off by default; set TORCH_SPYRE_PRECOMPUTED_KERNEL_KEY=1
# (true and yes work too). Any other value warns and leaves it off.
precomputed_kernel_key: str = _precomputed_kernel_key_from_env()

if TYPE_CHECKING:
    # install_config_module below adds ``patch`` (and the rest of the config
    # API) at runtime. Declare it for mypy, which pre-commit runs without torch
    # installed, so torch.utils._config_typing cannot supply it.
    def patch(
        arg1: str | dict[str, Any] | None = None, arg2: Any = None, **kwargs: Any
    ) -> Any: ...


install_config_module(sys.modules[__name__])

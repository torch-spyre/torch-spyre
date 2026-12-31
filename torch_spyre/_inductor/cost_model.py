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

"""A simple, high-level analytical cost model for Spyre kernels.

Goal: predict *relative* device latency from the "after-pre-scheduling"
LoopLevel IR to guide higher-level optimization. Deliberately NOT a simulator.

Model (per fused bundle / single-op kernel):

    T       = compute + mem - overlap_gamma * min(compute, mem) + split
    compute = matmul_compute + reduction_elems / (cores * reduction_rate)
              + pointwise_elems * pointwise_ns / cores
    mem     = HBM / (eff * s_lx)

    HBM = [ (R+W)/BW + alpha*min(R,W) ] + spill + write_extra
    s_lx = min(1, (512KB/ws)**0.15)   for a coarse-tiled kernel with ws > 512KB   (else 1)

  where R = HBM bytes READ (inputs), W = HBM bytes WRITTEN (outputs). LX-resident
  traffic is treated as ~free. ``eff`` (<=1) derates the MEMORY term for OUTPUT-dim
  (pointwise) coarse-tiling that shrinks each core's per-tile height; ``s_lx`` (<=1) further
  derates it when the per-core working set overflows LX (spilled traffic runs slower).
  ``compute`` includes matmul work (see below) and the element-throughput bound of a
  dependent fused reduction pipeline, and the per-core work of the pointwise ops
  measured to be compute-bound (``pointwise_core_ns_per_elem``: int32 mul and add,
  float16 div). A genuine-reduction cross-core ring term,
  and a per-iteration coarse-tiling loop overhead (c_loop*L), once lived here but are dropped
  (the ring is <=~5ns sub-noise; c_loop had no current op to validate it). For a normal untiled
  non-matmul kernel eff = 1, s_lx = 1 and compute = 0, so this reduces to the bandwidth model.

- ``fill`` ~= 0: the golden kernel has no fixed term (section-A intercept ~0; the old
  ~20us "fixed" was a separate non-deterministic Memset/host-setup bucket, not kernel).
- ``BW_PEAK`` ~150 GB/s (== bytes/ns) is the PEAK HBM bandwidth, reached when traffic is
  one-directional (read-only or write-only). HBM is a shared bus that must turn around
  between reading and writing, so a kernel doing BOTH pays a penalty on the overlap.
- ``alpha * min(R, W)`` is that read/write turnaround penalty. min(R,W) is the overlap:
  0 for pure read or pure write (no switching), maximal at a balanced 1R+1W. This gives
  the measured V-shaped effective BW -- ~150 read-only, dipping to ~105 at balanced,
  back up for write-only -- with one extra constant instead of a second bandwidth.
  Verified on the B-F profiler sweep: ~2% error on core pointwise + reductions, ~7%
  overall (turnaround) vs ~11% for an additive two-rate. Using a single aggregate
  BW_PEAK is the "shared HBM" assumption (rung-5: core-independent for >=2 cores).
- A DL16 transport with short strided source runs can be limited by DMA request
  throughput or, for a RESTICKIFY, the per-core transpose pipeline, not aggregate bytes.
  Its device access and candidate division determine the contiguous source run;
  hardware burst limits determine the request count. Only time exceeding the
  existing balanced-copy charge is added, after bundle compute overlap. Tile size
  and repetition scale the work without selecting a special-case cost law. See
  ``docs/source/compiler/restickify_cost_model.md`` for measurements and limitations.
- memory traffic counts each tensor-arg's bytes once, attributed to HBM or LX by
  its allocation. LX-placed tensors don't touch HBM, and their LX traffic is treated
  as ~free (the measured per-pass LX cost is below run-to-run noise). The exception is
  a GRAPH BOUNDARY transfer (a graph input's read, a graph output's write): the planner
  pins such a buffer by CLONING it, and the clone still moves those bytes through HBM
  (``ArgTraffic.is_boundary``; issue #4271). A graph output's write stays charged in its
  producer's bundle when LX-resident. A resident graph input's READERS are served from
  LX like any other resident arg; the clone's own load is a separate CLONE-IN term
  (``ArgTraffic.clone_in_elems``), charged to the first bundle that reads the input,
  since one clone serves the whole graph (``charge_boundary_reads_once`` clears
  ``owns_boundary_charge`` on the rest, keeping them de-duplicable). The clone is its
  own read-only DSC, so the term is priced at BW_PEAK OUTSIDE the bundle's turnaround and
  compute overlap, like an LX relayout copy (measurement in ``predict_ops``). Broadcast inputs
  are loaded ONCE and reused across the broadcast dim, so they are counted at their own
  (one-row/-col) DEVICE size -- NOT scaled up to the output size (the rung-6 runs proved
  a core does not re-read the operand per output element), but NOT dropped to zero
  either (it is still a real one-time load). That one load is tiny vs the output, so the
  bcast/mulbcast runs still land ~on the 2-pass latency. They are flagged (``broadcast``
  in :class:`ArgTraffic`) for visibility. The "once, not per core" count is VERIFIED on
  device (rung-G reload probe, cores=32, R=64): bcast (b[1,C]) ~= bcastcol (b[R,1]) ~=
  30-33us, both far below the full 3-pass add (52us). A per-core reload would have added
  ~cores*C and pushed bcast up toward add; it did not -- so the operand costs a single
  load regardless of how the work splits across cores.
- NON-SHARED MATMUL operands are the exception (``ArgTraffic.replication``): a bmm whose core split
  lies on a dim an operand does not index (M-split -> B, N-split -> A) makes every core
  in that split load its own full copy of the operand's slice from HBM. The grouped
  LX-relayout sweep (2026-09-09, 43 gather/broadcast rows, replication 2-16) measured
  the consumer-from-HBM time as ~2.5us + f*B at 60-67 GB/s -- f times the one-load
  bytes -- and the once-per-input count under-predicted the demote penalty 10-40x.
  Those loads also run at a PER-CORE ceiling (~2.3 GB/s per core; flat in rows per
  core and in core count, rows-per-core ladder 2026-09-10), so they are priced as
  per-core bytes over ``mm_replicated_read_gbps_per_core`` rather than at BW_PEAK.
  Residency removes all f loads; a resident graph input adds only its one clone-in load.
  Shared matmul inputs (``broadcast``) instead count one physical HBM load plus
  delivery time based on how many cores consume it. This accounting applies to
  both matmul models; the bundled model's large-output-tile reread term remains
  separate and is not refitted here.

Byte counts use each arg's DEVICE layout (stick-padded ``device_size``), not the torch
logical shape -- so a reduction's reduced input is naturally full-sized and stick
rounding is captured. REDUCTIONS are a tiny WRITE + a full READ, so they run at a read
rate. That rate is NOT flat: it falls with ROWS (op-independent -- read/sum/amax/mean/
sumall collapse to one curve), ``reduction_read_bw = min(150, 114+61*exp(-ROWS/3700))``,
applied to a STANDALONE row-reduction (single op; a fused softmax stays on bw_peak so its
input dedup is not broken; ``sumcol`` uses reduce_outer). (A cross-core ring-combine term
for a split reduced axis was dropped as sub-noise -- provably <=~5ns on us kernels.)

MATMUL (reduction_type batchmatmul) is priced by one of two independent
implementations, switched on ``CostParams.use_bundled_cost_model``:

- UPSTREAM (``use_bundled_cost_model=False``): the computation and partial-sum part of
  ``work_division._matmul_execution_cost``, shared with the work-division planner.
  Standalone split-ranking preferences are excluded: they are not operation times.
  It is called with ``include_hbm=False``. Its own
  HBM-traffic term is dropped because the bundle memory term below already charges the
  operand/output bytes, and does so LX-aware; charging both double-counts memory.
  ``predict_ops`` also charges shared-input delivery. CP-SAT uses this model: the
  scratchpad allocator sets this flag, so it is the price that chooses plans. The axes
  it is called with describe ONE pass over the output buffer; a loop that produces
  that buffer several times is charged once per pass (``_matmul_passes``), the same
  work count ``matmul_macs`` gives the bundled model.

- BUNDLED (``use_bundled_cost_model=True``): the original device-calibrated model,
  kept alongside the above rather than deleted. Adds a compute term that OVERLAPS the
  HBM term: the engine streams operands while the array works, so the kernel takes the
  LONGER of the two, not their sum: ``T = max(compute, HBM)``, with
  ``compute = MACs / cores / (mac_peak * pt_eff)`` (MACs = M*N*K, mac_peak=1140
  SUSTAINED). The matmul HBM uses a SINGLE rate = the copy peak (150) plus an operand
  RE-READ "tile spill": ``(|A|+|B|)*f(area)`` at that rate, f a saturating log of the
  per-core output-tile area (M/m)*(N/n) past the on-chip capacity ~64K elems). A
  default-layout BMM (both rank-3 operands on the compiler-default device tile order)
  runs the systolic array at a slower calibrated rate; see ``_matmul_mac_peak``. See
  ``_matmul_ns_bundled`` and the individual ``CostParams`` fields (``mac_peak_per_core_ns``,
  ``mm_spill_*``, ``mm_split_*``, ``mm_bw_*``, ``bmm_*``) for the fitted constants.

COARSE-TILING (fused kernel, e.g. ``softmax_row_tiling``): a coarse-tiled op is ONE fused
kernel with intermediates kept in LX -- NOT a sum of per-op kernels. Two things follow.
(1) HBM = distinct EXTERNAL inputs ONCE + outputs once (``_fused_hbm_bytes``): softmax
reads ``arg0`` in both ``amax`` and ``sub``, but the fused kernel loads it from HBM once
and serves the 2nd read on-chip -- the naive per-op sum double-counts it (~+25% at the
floor; at the floor softmax runs at ~100 GB/s = the balanced-copy rate, i.e. 1 read +
1 write, confirming the once-count). (2) UNDERFILL: tiling an output dim cuts each core's
per-tile SIZE -- rpc = ROWS/(cores*tiles) rows of COLS -- and a small tile underfills the
streaming pipeline. ``coarse_underfill_eff = min(cap, (rpc/r_full)**exp *
(COLS/col_ref)**col_exp)`` (cap~1.08, r_full~7.9 at col_ref 2048, exp~0.50, col_exp~0.38),
SEPARATE from the matmul ``pt_eff``. Re-fit 2026-08-11 on 48 tiled softmax rows at
cores=32 spanning rpc 2..256 AND COLS 128..4096; the width term is that re-fit's finding
and REPLACES the earlier rows-only reading, whose cross-COLS control (2048 vs 4096) sat
entirely inside the plateau and so could not see a width dependence. It remains a
tile-SIZE effect, not a tile-COUNT one (four T=4..32 points at rpc=16 cost the same).
KNOWN residuals: at cores 8 and 16 the memory term has no core-count scaling at all, so a
coarse-tiled softmax there is UNDER-predicted by 30-50% (identified and controlled --
matched tile shape, tile count ruled out -- but deliberately unmodeled; see the report);
and when the per-core WORKING SET overflows the
practically available LX (~512 KB/core) the intermediates SPILL to HBM. The extractor already
counts those spilled bytes as HBM (they show up read+written), so it is NOT a byte miss -- but
that spilled traffic runs SLOWER than the modeled rate, so the effective bandwidth is DERATED
(``_lx_spill_bw_derate``: BW *= (cap/ws)**0.15 for ws>cap). Softmax-calibrated
(10.7%->6.0% RMS on softmax_row_tiling, 32 cores, tiles>=2, n=60),
gated to non-matmul coarse tiling. See report S14.

ACCESS-PATTERN effective-BW overrides (db_sweep; fold turnaround into one measured rate).
STICK-PLANE TRANSPORTS -- a `clone` reorganizing the stick layout, parallelized by splitting
the stick-plane dim sp = C/64 across the 32 cores. Effective BW falls with the per-row
strided stick gather -- more planes (sp) and a longer gather stride (more rows R) -- so cat0,
transpose_outer and cat1 SHARE one form, clamp(a - b*log2(sp) - d*log2(R), floor, bw_peak),
with per-op constants (``tx_*``): cat0 a steep untiled gather, transpose_outer a gentle tiled
block-transpose (calibrated at its best middle dim M=8; M!=8 flagged), cat1 nearly flat
(copies stored outermost -> contiguous). ``transpose`` is a hardware restickify (stick
swapped) -> flat ``bw_restickify_gbps`` ~116; "reduce_outer" sumcol (cross-row reduce) ~113,
except a reduce_outer topk, whose rate steps up with the cores (``bw_topk_outer_gbps``).
cat0/transpose carry an ``OpFeatures.hbm_pattern`` from the extractor; cat1/transpose_outer
are detected structurally from the logical reshape (``_transport_kind``). (A dependent multi-op
chain like add3/add4 costs more than its byte count -- a read-after-write ACROSS op
boundaries: a program-level effect, not a single-op cost, so NOT modeled here.) Transports land
within ~6%. BROADCAST-operand ops (copy/bcast/bcastcol/mulbcast: a full input + a small
broadcast operand) run ~118 GB/s -- ``bw_broadcast_gbps`` (mechanism open). ``write``
(b[1,C]+c[R,1], BOTH operands broadcast -> outer-product) is slow + super-linear; modeled by an
KNOWN residual (not yet modeled): transpose_outer away from M=8 (peaks at M~8); reductions
~-15% at large ROWS (stick-inflated scattered output write).

CALIBRATION NOTE: the golden per-op measurement is the torch.profiler "Self SPYRE"
(sdsc_fused) KERNEL device time -- NOT our old SPYRE_PROFILE_SYNC min (which folded in a
non-deterministic Memset/host-setup bucket, the source of the obsolete ~20us fill).

Parameters live in :class:`CostParams`, calibrated from device measurements
(``examples/run_cost_model_plan.sh``).
"""

import builtins
import dataclasses
import itertools
import math
from collections.abc import Mapping, Sequence

import regex
import sympy
from sympy.utilities.lambdify import implemented_function
from sympy.logic.boolalg import SOPform

from .work_division import (
    _DECODE_MAX_ROWS,
    _decode_weight_delivery_gbps,
    _matmul_execution_cost,
    _matmul_multicast_penalty,
    # These wrappers dispatch symbolic operands to SymPy.
    min,
    max,
    log2,
    isinf,
    piecewise,
)
from . import config


@dataclasses.dataclass
class ArgTraffic:
    """Traffic for one tensor argument of an op."""

    name: str
    role: str  # "input" | "output"
    is_lx: bool
    elems: int  # device element count = prod(dims) (its own one-load size)
    # One physical load shared by `replication` consumers, or reused locally.
    broadcast: bool = False
    # DEVICE (stick) shape, e.g. [4, 512, 64]
    dims: list = dataclasses.field(default_factory=list)
    # LOGICAL torch shape, e.g. [512, 1024] -- shown next to dims so the stickification
    # (a row of N rounds up to ceil(N/64)*64 sticks) is visible per tensor.
    logical: list = dataclasses.field(default_factory=list)
    # Coarse-tiling loop multiplier on this arg's bytes. 1 for a normal arg or an
    # ADVANCING tiled arg (it walks the full tensor once across the loop, so its full
    # device_size already covers all tiles). L (= loop trip count) for a FIXED arg held
    # at one address across the loop (a per-tile accumulator re-read/written each
    # iteration). LX-resident args are ~free (excluded from read/write) unless they
    # cross the graph boundary -- see ``is_boundary``.
    loop_factor: int = 1
    # This read's address advances with a ``for_each_tile`` loop variable at some
    # level, by the lowering's own per-read verdict (its stamp, else a nonzero
    # coefficient on the level's variable) -- the verdict ``loop_factor`` also uses.
    # The variable merely appearing in the index is not enough: by that rule a read
    # can keep it and still be pinned (the tested example is the synthetic index
    # ``4096*FloorDiv(u0, 2)``; no lowered kernel is known to produce such a read).
    # A coarse-tiling loop can also leave ``loop_factor`` at 1
    # for an operand it walks, so this flag, not the factor, says which kind of loop
    # the operand advances with. Read by ``_partitioned_operand_read_excess`` only.
    advances_with_loop_var: bool = False
    # Positive evidence from the existing legal candidate menu: at least one
    # candidate splits a symbol this read indexes. This is menu-wide, not a
    # property of the selected candidate. Missing menu evidence leaves it False.
    has_partitioning_candidate: bool = False
    # This arg's traffic crosses the GRAPH boundary, so LX residency cannot remove it:
    # a read of a graph input, or the externally-visible write of a graph output. The
    # scratchpad planner pins such a buffer by CLONING it (allocator._push_allocation),
    # and the clone still performs this transfer. For a graph output it stays in the
    # producer's write even when ``is_lx``; for a graph input the reader is served
    # from LX and the clone's load is ``clone_in_elems``. A property of the (tensor,
    # op, role) triple, not of the tensor: a buffer that is both a graph input and a
    # graph output (a returned view of an input; a mutated input that is returned) is
    # stamped per arg, and its graph-input reads and graph-output write never collide.
    # ``None`` = a record captured before this field existed; the name heuristic below
    # stands in.
    is_boundary: bool | None = None
    # Whether THIS bundle pays a graph input's clone-in load, as opposed to an earlier
    # one that already did. Orthogonal to ``is_boundary``, which stays exactly as
    # extraction stamped it: one clone serves the whole graph, so
    # ``charge_boundary_reads_once`` clears this on every reader after the first
    # while leaving the arg recognisable as a graph input -- which is also the key
    # ``_fused_hbm_bytes`` and ``_clone_in_bytes`` de-duplicate on. Meaningless, and
    # left True, on an arg that is not a graph-input read.
    owns_boundary_charge: bool = True
    # Number of consumer copies: the product of the
    # consumer's core splits on iteration dims this arg's read index does NOT
    # contain. Every such split places a full copy of the arg's slice on another
    # core. Unless broadcast marks a shared load, each core performs its own
    # load, so HBM bytes scale by this factor when non-resident. A shared load
    # pays physical bytes once but retains this degree for delivery cost.
    # 1 for an arg indexed by every split
    # dim (a permutation; each core reads exactly its own slice). Stamped for
    # MATMUL consumers only: the grouped-relayout sweep (2026-09-09) measured a
    # bmm reading a replicated operand at f x bytes (2.5 us + f*B at 60-67 GB/s),
    # while the rung-G probe verified that a POINTWISE broadcast operand is loaded
    # once, not per core (see ``broadcast``). May be a sympy expression of the
    # solver's split symbols in the co-optimizing path.
    replication: int = 1
    # Bytes in one core's contiguous device run of this read. May be a
    # symbolic expression of the solver's splits; None when not provable.
    read_run_bytes: object = None
    # Matmul inputs only: this read's proven footprint per invocation, used by
    # the loop-request law. None leaves the general burst estimate in charge.
    read_tile_elems: int | None = None
    # A batched matmul operand's run inside ONE batch element, which the kernel
    # loads one at a time (``cost_features._read_runs_bytes(include_batch=True)``):
    # a cache-position-first value cache [S, H, D] is one run across all heads
    # but D elements per head. None for a matmul with no batch dim, where the
    # run is ``read_run_bytes``, or when not provable.
    batch_run_bytes: object = None

    @property
    def is_graph_boundary(self) -> bool:
        """Whether this arg's traffic crosses the graph boundary (see
        ``is_boundary``). Legacy records fall back to the graph-input naming
        convention this model already used to de-duplicate external reads. NOT the
        same question as whether this bundle is charged for it -- see
        ``owns_boundary_charge``."""
        if self.is_boundary is not None:
            return self.is_boundary
        return self.role == "input" and self.name.startswith("arg")

    def hbm_elems(self):
        """Device elements this op's own pass moves through HBM for this arg,
        loop-scaled. Zero when the arg is LX-resident -- including a resident graph
        input, whose readers the clone serves from LX (its one load is
        :meth:`clone_in_elems`, priced separately). The exception is a graph output's
        write, which the clone-out still performs, so it stays charged. ``is_lx`` may
        be a solver decision variable, so the residency factor stays arithmetic
        (``1 - is_lx``) rather than a branch.

        Non-broadcast replicas each load from HBM. Broadcast replicas share one
        physical load; residency removes either kind of direct HBM read."""
        # A bool residency next to a symbolic replication (a fixed-residency buffer
        # read under a solver-chosen split) must add as 0/1, not as a sympy Boolean.
        is_lx = int(self.is_lx) if isinstance(self.is_lx, bool) else self.is_lx
        replication = 1 if self.role == "input" and self.broadcast else self.replication
        if self.role == "output" and self.is_graph_boundary:
            return (
                self.elems * self.loop_factor * (is_lx + self.replication * (1 - is_lx))
            )
        return self.elems * self.loop_factor * replication * (1 - is_lx)

    def clone_in_elems(self):
        """Device elements the clone of a resident graph input loads from HBM: one
        aggregate load of ``elems``, charged only to the bundle that owns the input's
        boundary charge (``owns_boundary_charge``), and zero for every other arg.

        The clone is one untiled pass, so neither ``replication`` nor ``loop_factor``
        scales it: the replicas and the loop iterations are what its readers would
        otherwise load, and they read from LX instead. Linear in ``is_lx``."""
        if not (
            self.role == "input"
            and self.is_graph_boundary
            and self.owns_boundary_charge
        ):
            return 0
        return self.elems * self.is_lx

    def replicated_hbm_elems(self):
        """The share of :meth:`hbm_elems` that is a per-core replica load: all of a
        non-resident replicated operand's loads, none once it is resident. Zero when
        ``replication`` is 1 (nothing to price differently), so callers can subtract it
        from ``hbm_elems`` unconditionally."""
        if self.broadcast or self.replication == 1:
            return 0
        loads = self.elems * self.loop_factor * self.replication * (1 - self.is_lx)
        if isinstance(self.replication, sympy.Basic):
            # A candidate can choose no replication. Keep that same case in the
            # symbolic price; otherwise ordinary partitioned reads pay the much
            # lower per-core replica rate merely because the split was undecided.
            loads *= sympy.Piecewise((0, sympy.Eq(self.replication, 1)), (1, True))
        return loads

    @property
    def mem(self) -> str:
        if isinstance(self.is_lx, bool):
            return "lx" if self.is_lx else "hbm"
        raise ValueError("Symbolic is_lx not supported for this operation")


@dataclasses.dataclass
class OpFeatures:
    """Cost-relevant features of one LoopLevel-IR op."""

    name: str  # origin op name (e.g. "gelu", "mul", "sub")
    is_reduction: bool
    out_elems: int
    cores: int
    dtype_bytes: int
    args: list  # list[ArgTraffic]
    reduction_cores: int = 1  # cores splitting the REDUCED axis (1 = none → no combine)
    # How much more output than ``out_elems`` the op computes: a candidate coarse
    # tiling whose count does not divide the range it tiles runs the last tile into
    # padding (#741 stage 2). ``out_elems`` stays the device layout's size, which the
    # matmul and reduction terms read as the buffer's; the compute terms of a
    # pointwise op scale by this. 1 = no padding. Symbolic during LX planning.
    out_pad: float = 1
    loop_trip: int = 1  # times the op runs (LoopProgram.executions_estimate)
    # OUTPUT-dim (pointwise) coarse-tiling: True when this op tiles an output dim, so
    # each core's per-tile height shrinks and the underfill derate applies. False for
    # reduction-dim tiling and for untiled ops.
    tiles_output_dim: bool = False
    # True when the coarse loop tiles the REDUCTION dim. Recorded because it is what
    # decides whether the extractor's raw `out_elems * k_size` is a per-iteration slice
    # or the whole-loop total; `matmul_macs` is now always the TOTAL, so nothing here
    # multiplies by `loop_trip`. Records written before that fix carry per-tile macs for
    # reduction-tiled ops and will under-count compute -- they also lack this field, so
    # `tiles_reduction_dim=False` on a coarse op with `loop_trip>1` marks a stale row.
    tiles_reduction_dim: bool = False
    # Per-core per-tile pass-row height (output-tiled ops only): the streamed tile's
    # "rows" / cores. Drives ``eff_underfill``; 0.0 = unknown / not applicable -> no
    # derate.
    tile_rows_per_core: float = 0.0
    # MATMUL (reduction_type batchmatmul): adds an ADDITIVE compute term. matmul_macs =
    # M*N*K (total multiply-accumulates); matmul_rows_per_core = M/m (per-core M tile,
    # drives pt_eff). K-split k is carried in ``reduction_cores`` (-> the combine/PSUM
    # term). All zero/False for non-matmul ops.
    is_matmul: bool = False
    matmul_macs: int = 0
    matmul_rows_per_core: float = 0.0  # M/m (per-core A tile height -> A re-read)
    matmul_cols_per_core: float = 0.0  # N/n (per-core B tile width  -> B re-read)
    matmul_a_bytes: int = 0  # |A| = M*K device bytes (re-read scales with M/m)
    matmul_b_bytes: int = 0  # |B| = K*N device bytes (re-read scales with N/n)
    # Per-dim core-split counts (m along M, n along N). Recorded so a split-shape term
    # can key on the raw fanout / arrangement, not just the area (M/m)*(N/n). 1 =
    # unsplit.
    matmul_m_split: int = 1
    matmul_n_split: int = 1
    # Access-pattern HBM effective-BW override (from the LoopLevel IR index/layout):
    # "restickify" (transpose: write-stick var read with coeff!=1), "stick_scatter"
    # (cat on a partition dim -> a device dim <64 just inside the stick), "reduce_outer"
    # (cross-row reduction: reduced var read with coeff!=1). "" -> default
    # 150+turnaround.
    hbm_pattern: str = ""
    # What a pointwise op computes, as "<inductor op>:<dtype>" ("mul:int32"), the
    # key of ``CostParams.pointwise_core_ns_per_elem``. "" for a reduction, a
    # matmul, a plain copy, or a body with more than one arithmetic op.
    compute_op: str = ""
    # Proven DL16 transport: contiguous source bytes owned by one core,
    # and elements actually visited per invocation (not the backing allocation).
    # None means unavailable/unsupported geometry; legacy records keep the old BW.
    transport_read_run_bytes: int | None = None
    transport_tile_elems: int | None = None
    # True when the priced read feeds arithmetic rather than a plain copy: any
    # one-input, one-output arithmetic op, in any graph, not only a loop body. The
    # request law is the same; only its rate lookup differs, because an arithmetic
    # op may run on a core count the copy calibration never visited (see
    # ``_transport_rate_cores``). The price is nonzero only where the per-core read
    # run is short (under about 1 KB at the peak bandwidth); longer runs cost nothing
    # extra, so an op with large contiguous per-core runs is unchanged.
    transport_compute_read: bool = False
    # LX RELAYOUT (PR #3439): an identity copy the scratchpad planner inserts when a
    # producer and its consumers own an LX buffer under different per-core divisions.
    # Its traffic is entirely LX, which this model charges at zero -- calibrated for
    # ops whose LX traffic rides beside a larger HBM stream, and exactly wrong for the
    # one op that is nothing but LX traffic. Use an additive term
    # (see ``relayout_ns`` in predict_ops) keyed on these features.
    # ``is_lx_relayout`` derives from the planner's materialization registry, never
    # inferred; the other two are 0 when it is False. The bytes moved are NOT a
    # separate feature: a relayout copy is an identity clone, so they are exactly
    # ``out_elems * dtype_bytes`` (grouped gathers (#3440) will multiply by
    # ``cores / owners`` via a future ``relayout_owners`` feature, not by a bytes
    # field).
    is_lx_relayout: bool = False
    # Pricing domain for an LX copy. Zero uses the operation's core count.
    # Keep this separate from cores, which also feeds other cost terms.
    relayout_cores: int = 0
    # Stores with a known contiguous, indirect row write.
    is_indirect_store: bool = False
    # Per-core contiguous run, in ELEMENTS, of the finer (governing) of the two
    # PerCoreViews: (device_size[d] // split[d]) * prod(device_size[d+1:]) for the
    # innermost split dim d. The 10x-at-fixed-bytes variable.
    relayout_run_elems: int = 0
    # Split factor of the governing side's innermost split dim. Sets the walked-span
    # multiplier: the engine streams the whole strided span at ~K GB/s per core and a
    # core keeps 1/split of it (BW*split measured constant at 588/540/549).
    relayout_split: int = 0

    def read_bytes(self) -> int:
        """HBM bytes READ (input args). Each HBM arg is counted at its own device size,
        scaled by ``loop_factor`` (L for a per-tile accumulator re-read every iteration,
        1 for an advancing tiled arg or a normal arg). A broadcast operand carries its
        real (one-row/-col) ``elems`` -- loaded once, NOT scaled to the output. A read
        of a resident GRAPH INPUT is served from LX by its clone, whose own load is
        :meth:`clone_in_bytes`, not part of this op's read.
        """
        return (
            sum(a.hbm_elems() for a in self.args if a.role == "input")
            * self.dtype_bytes
        )

    def write_bytes(self) -> int:
        """HBM bytes WRITTEN (output args), scaled by ``loop_factor``. A GRAPH OUTPUT's
        write stays charged when LX-resident: the clone-out still writes it to HBM."""
        return (
            sum(a.hbm_elems() for a in self.args if a.role == "output")
            * self.dtype_bytes
        )

    def clone_in_bytes(self) -> int:
        """HBM bytes the clones of this op's resident graph inputs load, for the inputs
        whose clone-in this op's bundle owns (``ArgTraffic.clone_in_elems``)."""
        return sum(a.clone_in_elems() for a in self.args) * self.dtype_bytes

    def hbm_bytes(self) -> int:
        """Total HBM traffic = read + write + clone-in (kept for the dump / LAST_IO
        totals)."""
        return self.read_bytes() + self.write_bytes() + self.clone_in_bytes()

    def lx_bytes(self) -> int:
        return sum(a.elems * a.is_lx for a in self.args) * self.dtype_bytes


def op_to_dict(op: "OpFeatures") -> dict:
    """Serialize one OpFeatures (incl. its ArgTraffic list) to a plain JSON-able dict.

    This is the model's INPUT feature vector. Dumped next to the measured kernel time so
    a NEW model version can be scored OFFLINE (predict_ops on the stored features) without
    re-running on hardware -- the measurement is version-independent, only the prediction
    changes. See tools/cost_model/eval_model.py.
    """
    return dataclasses.asdict(op)


def op_from_dict(d: dict) -> "OpFeatures":
    """Rebuild an OpFeatures from :func:`op_to_dict` output. Robust to schema drift:
    unknown keys are ignored and missing ones fall back to the dataclass defaults, so an
    old dataset still loads against a newer OpFeatures/ArgTraffic definition."""
    afields = {f.name for f in dataclasses.fields(ArgTraffic)}
    args = []
    for a in d.get("args", []):
        kw = {k: v for k, v in a.items() if k in afields}
        # Datasets captured before `mem` became the derived `is_lx` carry the string.
        if "is_lx" not in kw and "mem" in a:
            kw["is_lx"] = str(a["mem"]).lower() == "lx"
        args.append(ArgTraffic(**kw))
    ofields = {f.name for f in dataclasses.fields(OpFeatures)}
    kw = {k: v for k, v in d.items() if k in ofields and k != "args"}
    return OpFeatures(args=args, **kw)


def _jsonable(o):
    """Fallback encoder: coerce non-native leaves (sympy ``Integer``/``Float`` from the
    inductor size expressions, numpy scalars, …) to plain int/float so ``json`` accepts
    them; anything else falls back to ``str``."""
    try:
        f = float(o)
    except (TypeError, ValueError):
        return str(o)
    return int(f) if f.is_integer() else f


def ops_to_json(ops: list) -> str:
    """Serialize a fused bundle (list of OpFeatures) to a single JSON string. Sizes coming
    off the IR are often sympy ``Integer``, so a ``default`` coercer is required."""
    import json

    return json.dumps(
        [op_to_dict(o) for o in ops], separators=(",", ":"), default=_jsonable
    )


def ops_from_json(s: str) -> list:
    """Deserialize a bundle serialized by :func:`ops_to_json`."""
    import json

    return [op_from_dict(d) for d in json.loads(s)]


@dataclasses.dataclass
class CostParams:
    """Fittable parameters for ``T = fill + (R+W)/BW_PEAK + alpha*min(R,W)``.

    Predicts the GOLDEN per-kernel device time (torch.profiler "Self SPYRE"). Fitted on
    the B-F profiler sweep (examples/run_profile_sweep.sh, fp16):
    - fill ~0       -- no fixed kernel term (section A intercept ~0).
    - BW_PEAK ~150 GB/s (== bytes/ns) -- the one-directional peak; read-only reductions
      and read probes land at ~145-155.
    - alpha ~0.00574 ns/byte -- the read/write turnaround penalty, calibrated so a
      balanced 1R+1W neg (R=W) lands at its measured ~105 GB/s effective:
      2/(2/BW_PEAK + alpha) = 105. min(R,W) is the read/write overlap (0 for
      one-directional traffic, maximal at balanced) -> reproduces the V-shaped
      effective BW. ~2% error on core ops, ~7% overall (see module docstring biases).
    LX traffic ~FREE (rung-4 below noise). Verified: arithmetic-free (gelu/exp == neg);
    broadcast operand loaded ONCE (rung-G, not per core); HBM BW shared / core-
    independent >=2 cores (rung 5).
    """

    fill_ns: float = 0.0  # golden kernel has ~no fixed term (section A: intercept ~0)
    bw_peak_gbps: float = 150.0  # one-directional peak HBM BW (read-only / write-only)
    # Read/write turnaround penalty (ns per overlapping byte). HBM is a shared bus that
    # must switch between read and write; the cost falls on the overlap min(R,W). Solved
    # from balanced neg (eff 105): alpha = 2/105 - 2/BW_PEAK.
    rw_turnaround_ns_per_byte: float = 0.00574
    # Genuine-reduction cross-core ring combine: (k-1) hops each touching every output
    # element. Fires ONLY for real reductions (NOT matmul -- gated in predict_ops), and
    # only when out_elems<cores, so it is bounded by ~cores*psum (<=~4.5ns) --
    # effectively inert (kept for structure). The matmul K-split PSUM ring is
    # deliberately NOT modeled: the planner keeps K whole (WD_K=1), and forcing WD_K>1
    # made this term explode (+489%). (A per-iteration coarse-tiling loop overhead
    # c_loop*L was removed: it was calibrated on the dropped chain/ctsum reduction-dim
    # sweeps and no current op exercises it.) Pipeline-fill (underfill) derate for
    # OUTPUT-dim (pointwise) coarse-tiling: eff = min(1, (rows_per_core / (pass_rows *
    # target_passes)) ** exponent). Same FORM as the matmul pt_eff (work_division.py);
    # the 8-row pass is the shared hardware constant, target_passes differs by op
    # structure. PROVISIONAL -- guessed from the chain K-sweep (flat to ~16 rows/core,
    # cliff at 8; data hints exponent ~0.4). To be calibrated by the untiled-small-ROWS
    # underfill-confirm runs. Only wired up for the BUNDLED matmul pt_eff
    # (``use_bundled_cost_model``, see the module docstring) -- it was never used for
    # anything else.
    underfill_pass_rows: float = 8.0  # PT / stream pass granularity (matmul _PT_ROWS)
    underfill_target_passes_pointwise: float = 2.0  # pointwise full-fill ~2 pass (=16)
    # Falloff exponent. CALIBRATED 0.35 from the Section-B chain sweep (rc 16->2): eff
    # rc8=0.72 rc4=0.63 rc2=0.50 (sqrt over-derated rc2 to 0.35). rc4/rc2 imply ~0.335;
    # rc8 is slightly concave (~9% residual). rc1 is NOT underfill -- there the planner
    # splits COLUMNS not rows, so row_split=1 -> full row tile (handled by the extractor
    # keying tile_rows_per_core on the row-dim split, not total cores).
    underfill_exponent: float = 0.35
    # COARSE-TILING (fused pointwise / softmax) underfill -- SEPARATE from the matmul
    # pt_eff above. RE-FIT 2026-08-11 as a TWO-variable surface on 48 tiled
    # softmax_row_tiling rows at cores=32 (h = ROWS/(cores*T) = 2..256, COLS =
    # 128..4096), backing the derate out of the measurement with the LX-spill term also
    # disabled so the two are not entangled:
    #
    #   eff = min(cap, (h/r_full)**exp * (COLS/col_ref)**col_exp)
    #
    # WHY IT GAINED A WIDTH. The previous single-variable fit keyed on ROWS alone, on
    # the strength of a cross-COLS control at COLS 2048 vs 4096. That control was blind,
    # not wrong: at both those widths the required efficiency is already at the plateau
    # for every h it sampled, so it could not see a width term. Sweeping down to COLS
    # 128 shows the required efficiency rising steadily with width at fixed h (at h=4:
    # 0.18 -> 0.32 -> 0.49 -> 0.68 for COLS 128/256/512/2048), i.e. a narrow tensor
    # needs a much taller tile to fill the pipeline. The fitted exponents (0.50 on h,
    # 0.38 on COLS) say the governing quantity is close to the per-core TILE SIZE h*COLS
    # -- the bytes each core streams per tile -- with a weak residual preference for
    # taller tiles. That is the opposite of the retired conclusion, and it is the
    # reading the mechanism (a stream too short to amortise pipeline fill) predicted all
    # along.
    #
    # RMS 9.0 % in log units over the 48 fitted rows, 4.8 % over the 29 with COLS >=
    # 1024 (the in-scope width band -- see eval_model.in_scope). The width evidence
    # itself comes from COLS 128..512, which the standing scope decision puts OUT of the
    # scored population: those rows fix the shape but are not part of any accuracy
    # claim.
    coarse_underfill_rfull: float = 7.9  # rows/core at full fill, AT col_ref
    coarse_underfill_exp: float = 0.50  # tile-HEIGHT exponent
    coarse_underfill_col_ref: float = 2048.0  # width r_full is quoted at
    coarse_underfill_col_exp: float = 0.38  # tensor-WIDTH exponent
    # PLATEAU. 1.08, not 1.0: it is a fitted RATIO, not a physical efficiency. On this
    # build a coarse-tiled fused softmax with a large per-core tile runs ~8 % FASTER
    # than the modeled memory term, so the surface has to be able to speed the model up.
    # The offset is fused-softmax-specific (pointwise, which sets the base rate, runs -6
    # % mean the other way), so it is absorbed here rather than in bw_peak_gbps -- but
    # it is DOUBLE DUTY, and the deciding experiment is an untiled COLS sweep at
    # cores=32: the three untiled in-scope rows we have disagree (+22 %, -14 %, -14 %),
    # too few to separate a base-rate offset from a tiling one. Weakly identified:
    # 1.06..1.11 span 0.1 pp of RMS.
    coarse_underfill_cap: float = 1.08
    # MATMUL keeps the PRE-2026-08-11 rows-only curve, frozen. Every row behind the new
    # surface is a softmax row; a coarse-tiled matmul was always priced by extrapolating
    # the softmax fit onto it, and nothing in the re-sweep says the new shape transfers.
    # The one piece of evidence available says it does not: swapping tiled matmul onto
    # the new surface moves matmul_row from 38.3 to 41.7 % RMS (mean -36.4 -> -39.8),
    # because the shallower height curve stops derating its short tiles. That is weak
    # evidence -- matmul_row under-predicts by a third for reasons unrelated to this
    # term -- but it points the wrong way, so the matmul branch does not move. Re-fit it
    # when a coarse matmul tile-count sweep exists. See `coarse_underfill_eff_matmul`.
    coarse_underfill_rfull_matmul: float = 13.0
    coarse_underfill_exp_matmul: float = 0.68
    coarse_underfill_cap_matmul: float = 0.95
    #: Smallest per-core tile height the MATMUL curve was fitted at (see `_eff0` sibling).
    coarse_underfill_h0_matmul: float = 2.0
    # LX-SPILL bandwidth derate. When a coarse-tiled kernel's per-core working set (its
    # live intermediate tiles, ~2 of them) overflows the practically available LX (~512
    # KB/core), those intermediates spill to HBM. The extractor ALREADY counts the
    # spilled bytes as HBM (they show up read+written), so this is NOT a byte miss --
    # but that spilled traffic runs SLOWER than the modeled rate, so the effective
    # bandwidth is derated: BW *= min(1, (lx_spill_cap / ws_per_core) ** lx_spill_exp),
    # ws > cap only. NOTE 512 KB is NOT a documented capacity -- this repo documents 2
    # MB physical and ~1.6 MB allocatable per core. The value is fitted; do not describe
    # it as matching the hardware.
    #
    # EXPONENT RE-FIT 2026-08-11, 0.15 -> 0.06, JOINTLY with the coarse-underfill
    # surface above. The two act on the same rows and both fall off with the per-core
    # tile, so fitting either alone hands it the other's error: the 0.15 fit was taken
    # with the underfill surface keyed on rows only, and on the current build it
    # over-derated the large-tile end by up to 24 % where the measurement wants ~7 %.
    # The decline itself is real and survives the joint fit -- D falls from 1.13 at ws
    # 256 KB to 0.98 at 3 MB -- it is just much milder than the old value. Weakly
    # identified (0.03..0.09 spans 0.07 pp of RMS); the CAP is barely identified at all
    # (256 KB..512 KB spans 0.02 pp), so it is left where it was.
    lx_spill_cap_bytes: float = 524288.0  # ~512 KB/core practically available LX
    lx_spill_exp: float = 0.06
    # Matmul-specific spill calibration (see _lx_spill_bw_derate). Defaults make the
    # term fire only on the largest matmul tiles (it acts on 19 in-scope rows). BUNDLED
    # matmul path only (see the module docstring).
    # The cap is only weakly identified: 1 MB..infinity spans 0.44 pp of RMS.
    # 2 MB = the FULL per-core LX. softmax's practical limit is lower (512 KB) because a
    # fused reduction holds several live intermediates at once, whereas a coarse matmul
    # tile is a single working set and can use the whole scratchpad before it spills.
    # The EXPONENT is unchanged from the softmax fit (0.15) -- same physical form, only
    # the capacity threshold differs.
    mm_spill_ws_cap_bytes: float = 2097152.0
    mm_spill_ws_exp: float = 0.15
    # Switch between the two matmul cost implementations (see the module docstring).
    # True (default) -- matmul uses the original device-calibrated
    # compute/HBM/spill/split-shape model below (``_matmul_ns_bundled``).
    # False -- delegates matmul entirely to ``work_division._matmul_execution_cost``.
    use_bundled_cost_model: bool = True
    # MATMUL compute term. T_matmul = max(compute, HBM), where
    # compute = MACs/cores/(mac_peak*pt_eff). mac_peak=1140 (sustained) fit on the
    # compute-DOMINANT low-core runs (cores 4-8, compute 80-90% of the kernel; the old
    # 1536 datasheet was ~33% optimistic). A single peak over-predicts cores=32 -- the
    # RMS 1.7% across cores 4->32. pt_eff reuses the underfill derate (~1 for M/m>=64).
    # BUNDLED matmul path only.
    mac_peak_per_core_ns: float = 1140.0  # MAC/ns/core (sustained; compute-isolate fit)
    underfill_target_passes_matmul: float = 8.0  # matmul full-fill ~8 passes (=64 rows)
    # Scale on the loop-invariant re-read. 1.0 = a full HBM pass per iteration. Fitted
    # JOINTLY with the overlap shape because the two are confounded (r = -0.90 between
    # rho and the re-read share): an adversarial review showed 26/125 rows demanding an
    # overlap fraction > 1.0, which is physically impossible and means the re-read is
    # over-charged rather than the overlap under-modelled.
    loop_reread_scale: float = 0.85
    overlap_gamma: float = 1.0  # compute/HBM overlap: min(compute,HBM) partly hidden
    # A dependent fused row-reduction pipeline is bounded by the number of
    # device-layout input elements each active core processes even when all
    # intermediates stay in LX.
    # The low-core softmax ladder (1--8 cores) sustains about 1.5 device-layout input
    # elements/ns/core; at 16/32 cores the HBM side of the roofline takes over. This
    # This is compute-side execution throughput, not another byte stream: applying
    # the LX spill/underfill derates to it would count the same bottleneck twice.
    fused_reduction_elems_per_core_ns: float = 1.5
    # POINTWISE compute: ns one core takes per output element, by
    # ``OpFeatures.compute_op``. The memory terms price a pointwise op as byte
    # traffic alone, so an op whose intermediates stay in LX looked free on any
    # number of cores, and the solver gave compute-bound ops 1 to 4 of them
    # (issue #6330). Charged on the compute side, ``out_elems * ns / cores``, so
    # it only ever raises a prediction, and only where it exceeds the memory time.
    # Measured on the card: one op on [8, 131072], forced onto 1, 2, 4, 8, 16 and
    # 32 cores, as twice the 1-core to 2-core time difference per element; [32,
    # 131072] and [8, 32768] give the same values within 3 %. The time then
    # follows ``ns / cores`` until the memory time takes over: at 32 cores for
    # int32 mul, at 4 for int32 add and float16 div.
    # Only ops that are compute-bound beyond 1 core are listed. The other float16
    # ops measured (mul, add, exp, tanh, gelu, sigmoid, relu, rsqrt, log, maximum,
    # sqrt) cost about 0.08 and are memory-bound from 2 cores up; float32 mul and
    # exp about 0.17. They are deliberately left out: listing them would put a
    # compute/memory ``min`` in every pointwise kernel's objective for a term
    # that only binds on 1 core. An empty dict disables the term.
    pointwise_core_ns_per_elem: dict = dataclasses.field(
        default_factory=lambda: {
            "mul:int32": 1.87,
            "add:int32": 0.43,
            "truediv:float16": 0.44,
        }
    )
    # LX relayout cost: serial descriptor cost plus a stride-limited walk.
    # relayout_ns = runs_per_core * (a + b*log2(split)) + span_per_core / K
    # runs_per_core = bytes/cores / run_bytes
    # span_per_core = bytes/cores * split
    # Permutations use measured splits 2..32. Grouped movements keep the solver's
    # existing split limit; their cost was not fitted.
    # The fitted negative intercept is valid with the split floor of 2.
    relayout_run_a_ns: float = -1.14  # per-run cost intercept
    relayout_run_b_ns: float = 3.92  # per-run cost log2(split) slope
    relayout_span_gbps: float = 547.0  # per-core stride-limited walk rate
    relayout_split_min: int = 2  # measured governing split range, low end
    relayout_split_max: int = 32  # measured governing split range, high end
    # Matmul operand RE-READ (tile spill): the per-core OUTPUT-accumulator tile has area
    # (M/m)*(N/n); once it exceeds the on-chip capacity (~64K fp16 elems/core) it no
    # longer stays resident, so the operands are re-streamed from HBM. The re-read
    # magnitude is the operand bytes; the fraction grows with how far the tile
    # overflows:
    #   reread = (|A| + |B|) * f(area),  f(area) = min(cap, slope*log2(area/area0)).
    # Fit on the decouple + re-read sweeps (area spill, K-split never used so psum ring
    # = 0).
    mm_spill_area0: float = (
        65536.0  # per-core output-tile area (elems) below which no spill
    )
    mm_spill_slope: float = 0.45
    mm_spill_cap: float = 1.50
    # SPLIT-SHAPE re-read: the area spill above is symmetric in m<->n and so is
    # blind to how the output is split. A forced-split sweep shows a large per-core tile
    # that is ALSO split many ways costs extra the area term misses -- an INTERACTION of
    # tile size and how far each output dimension is split. It is SIZE-GATED (bites
    # only once the tile is ~2x the area-spill knee, so a small lopsided tile stays
    # accurate) and TWO-SIDED: splitting the LONGER output dim into many cores is
    # penalized sooner (knee 8, the planner's own _COHORT_LIMIT) and harder than
    # splitting the SHORTER dim (knee 16, empirical). This asymmetry -- e.g. at M>>N,
    # a 32x1 split (fan the long M) costs ~2x a 1x32 (fan the short N) at equal area
    # -- is real (leave-one-shape-out RMS 337->249 vs the one-sided form) and a
    # symmetric term cannot express it.
    # split = cL*max(0,area-area0)*max(0,log2(fan_long/8)) +
    # cS*max(0,area-area0)*max(0,log2(fan_short/16)) area = (M/m)*(N/n);  fan_long = m
    # if M>=N else n;  fan_short = the other split count Zero for balanced splits (both
    # fanouts small) and for small tiles. Fitted offline with `eval_model.py`.
    mm_split_reread_us_per_elem: float = 2.62e-3  # cL: long-dim split coefficient
    mm_split_short_us_per_elem: float = 2.88e-3  # cS: short-dim split coefficient
    mm_split_area0: float = 131072.0  # per-core tile elems below which no split re-read
    mm_split_long_knee: float = (
        8.0  # long-dim cores before the re-read (planner _COHORT_LIMIT)
    )
    mm_split_short_knee: float = (
        16.0  # short dim tolerated to a higher fanout (empirical)
    )
    # Matmul HBM: a SINGLE effective rate = the pointwise copy peak (150). The earlier
    # two-rate fit (143 read / 156 write) is retired: 156 > 150 is unphysical (a write
    # cannot beat the copy peak) and was a compute-free-fit artifact absorbing the
    # overlap term. On the planner-realistic envelope a single 150 + turnaround +
    # overlap scores better than the old two-rate (RMS ~5.8% with the area-spill term)
    # -- equal-or-better AND physical. Read/write are not separately identifiable from
    # these data.
    mm_bw_read_gbps: float = 150.0
    mm_bw_write_gbps: float = 150.0
    # SEPARATE matmul reads (replication > 1, broadcast=False): every consumer
    # loads its own copy of the operand's slice, and it does so at a
    # PER-CORE ceiling, not at the shared HBM peak. Rows-per-core ladder (2026-09-10,
    # 13 rungs) plus the grouped-relayout sweep (2026-09-09, 43 rows): the consumer's
    # read time is FLAT in query rows per core (1..16) and in the core count (4..32),
    # and scales only with the bytes each core reads -- 56 points fit
    # ``t = per_core_bytes / 2.27 GB/s`` with a ~0 intercept, 46 of them within 10%.
    # So the term is per-core bytes over this rate; the shared peak never binds below
    # 64 cores (32 x 2.3 = 74 GB/s < 150). Applied to replicated operand bytes ONLY:
    # whether a matmul's non-replicated operand reads share the ceiling was not
    # measured (every row here read a replicated operand), so those keep mm_bw_read.
    mm_replicated_read_gbps_per_core: float = 2.3
    # PARTITIONED matmul reads with no reuse (replication == 1, and every element
    # feeds one multiply-accumulate -- a decode projection's weight): the bytes
    # cross the bus once, so ``_fused_hbm_bytes`` charges them at the shared peak,
    # but each core streams only its own slice. An EFFECTIVE per-core rate, not a
    # measured hardware ceiling: with c reading cores the read is priced at
    # min(peak, c * rate). 150/32 -- the peak shared equally by all 32 cores -- is
    # a modeling choice. Coverage: FP16 decode projections (M = 1) at 22 and 25
    # active cores land within about 3% of it (a 403.7 MB vocabulary projection
    # on 22 cores, a fused MLP whose gate/up weights span 25 cores), and a
    # 16-core projection on an older SDK ran about 15% faster than it predicts;
    # below 16 cores it is unmeasured. See ``_partitioned_operand_read_excess``.
    mm_partitioned_read_gbps_per_core: float = 150.0 / 32
    # REUSED matmul operands (every element feeds several multiply-accumulates:
    # a GEMM weight reused by its rows, a decode GQA value cache reused by the
    # group's query rows), which _partitioned_operand_read_excess leaves at the
    # shared peak. Each core streams its own slice, bytes * replication / cores,
    # one DMA request per contiguous run (at most the burst cap), and at few
    # cores that stream, not the bus, bounds the read:
    #     t = slice / mm_stream_gbps_per_core + requests * ns_per_request
    # where a request costs mm_stream_unicast_ns_per_request when the core
    # reads its slice alone, and mm_stream_multicast_ns_per_request when one
    # broadcast load serves every core that shares the slice (replication > 1,
    # a split the operand does not index, e.g. a GEMM's M split sharing its
    # weight). The run is the per-batch-element run for a batched matmul
    # (ArgTraffic.batch_run_bytes). Fitted to profiler kernel time, 2 runs per
    # cell, of x[M, K] @ w[K, N] for M in {8, 64, 512} x K = N in
    # {768, 2048, 4096} and decode P@V bmms (8 KV heads x 2 or 8 queries,
    # S 512 / 2048, cache-position-first value cache), each pinned to 10-20
    # divisions (90 cells whose weight split is M-only or that are P@V):
    # long runs stream at about 55 GB/s per core multicast and 65-80 GB/s
    # unicast (granite-embedding-125m's 64 x 768 x 768 projection on an 8-way
    # M split: 25.0 us measured, 25.5 us predicted, 12.3 us before); the cache
    # layout's 256-byte head rows at 10 / 25 GB/s (Qwen3-0.6B decode P@V on a
    # 2-way query split: 104.1 us measured, 103.7 us predicted). Charged in
    # single-pass bundles only, after compute overlap, as the excess over what
    # the read already pays (its shared-peak bytes, cohort penalty and
    # short-burst excess). 0 disables. Fit setup, host and SDK, and the known
    # mispricings left: #5417.
    mm_stream_gbps_per_core: float = 80.0
    mm_stream_unicast_ns_per_request: float = 7.0
    mm_stream_multicast_ns_per_request: float = 22.0
    # Smallest operand, in bytes, the stream bound applies to. The fits read 1 MiB
    # and larger operands; a decode GEMM's few-row activation (32 KiB at 8 x 2048)
    # otherwise charged its requests (~0.7 us) and decided a near tie between
    # an 8-row GEMM's 2 x 16 and 32 x 1 splits the wrong way (58.4 / 62.1 us).
    # 256 KiB is deliberately below the fitted range: it keeps that activation
    # (8x smaller) out while still pricing operands down to a quarter of the
    # smallest fitted one. Nothing between 256 KiB and 1 MiB was measured; the
    # price there is the fit extrapolated, to be checked at the next calibration.
    mm_stream_min_bytes: int = 1 << 18
    # Most multiply-accumulates per operand element for which a short run is
    # priced as such; a more reused operand is priced as if read in full bursts.
    # The 256-byte head rows of a cache-position-first K/V cache were measured
    # slow at decode reuse (2 and 8 query rows: the 10 / 25 GB/s above), but
    # charging them in prefill attention (reuse 64 in gpt2, 2048 in
    # granite-4.1-8b) moved both to head/query splits that made the prefill
    # 14% and 1.5% slower on device. Long-run GEMM weights are unaffected.
    mm_stream_short_run_max_reuse: int = 8
    # DEFAULT-LAYOUT BMM slow compute rate (cat 4). A batched matmul whose BOTH rank-3
    # operands carry the COMPILER-DEFAULT [0,1,2] device tile order -- the batch dim B
    # sits just inside the stick (device pos -2) -- runs the systolic array at a much
    # SLOWER sustained rate than a plain 2D matmul: on clean reps=7 data (bmm_wd +
    # bmm_layout both-default, cores=32, B>=4) the effective rate is a stable ~160
    # MAC/ns/core (us/GMAC ~214, mac_peak 145-147 raw; 160 the overlap-corrected fit),
    # vs 1140 for a 2D matmul. The [1,0,2] "fast" layout (B outermost) sustains
    # ~460-490; the compiler emits the slow [0,1,2] for every real bmm, so the model
    # must charge the slow rate. It is COMPUTE-bound (us/GMAC is shape-flat; the
    # effective HBM BW only appears to vary because io_hbm/MACs varies), so the fix is a
    # per-op mac_peak override, NOT a bandwidth change. Detector:
    # ``_default_layout_bmm_batch`` (both batched operands default at dev pos -2). GATED
    # to B >= ``bmm_default_min_batch``: at B=2 (batch << the 32-way M*N split) the slow
    # penalty halves (us/GMAC ~108, rate ~290) -- a distinct small-batch corner left on
    # the plain rate. Also GATED to cores >= ``bmm_default_min_cores``: the slow rate is
    # a many-core contention effect (implied per-core peak 407@c1, 241@c2, 168@c4 ->
    # ~160 only at c>=8; the clean fit is all cores=32), so low-core bmm keeps the plain
    # peak. Gold-safe: never fires on plain 2D ``mmwd`` (0/343) or the 3d-2d projection
    # bmm.
    bmm_default_mac_peak_per_core_ns: float = 160.0
    bmm_default_min_batch: int = 4
    bmm_default_min_cores: int = 8
    # LAYOUT IS NOT MODELLED, deliberately. A faster device tile order exists: with all
    # three operands on [1,0,2] (batch outermost) a bmm runs up to 8.3x faster at
    # byte-identical traffic, and the OUTPUT layout only pays off once both inputs are
    # already batch-outer. It is reachable only behind an opt-in layout preference that
    # the compiler does not enable by default, so nothing it emits today uses it.
    # Pricing all four operand combinations cost three constants and an additive form
    # for configurations that never ship; that was removed in favour of the single
    # default-layout rate above. The measurement stands and is kept in the database; the
    # non-default runs are excluded from scoring (`eval_model.in_scope`). A 3d-2d
    # PROJECTION bmm (one rank-3 operand, one shared 2D operand) runs far faster than a
    # full both-batched bmm. Two rates, keyed on batch size. MECHANISM: OPEN. The
    # obvious story -- "the 2D operand loads once and is reused, so it escapes the
    # per-batch re-gather" -- is WRONG, or at least already paid for: that operand is
    # tagged `broadcast=True` with `loop_factor=1`, so the byte count ALREADY charges it
    # once, and charging it again as a rate would double-book. Two further facts
    # contradict a pure amortisation story: (a) all 43 measured rank-3 operands are in
    # the SLOW default order, for which the layout-additivity term's own rate is 235
    # MAC/ns/core -- 2.6x below what 3d2d actually sustains, so the two shipped
    # mechanisms disagree about the same physical configuration; and (b) amortising a
    # once-loaded operand should get BETTER with more batches, whereas the measured rate
    # STEPS DOWN above B=4. These are empirical rates with the mechanism unresolved, and
    # they are labelled as such deliberately. THE B STEP IS REAL, not a shape confound
    # (an earlier flat-rate version of this term claimed otherwise and was refuted).
    # Per-GMAC cost normalised to B=4, within shape and at an identical 4x8 split:
    # 1024x1024x1024 -> 1.136/1.000/1.352/1.384 and 1024x2048x1024 ->
    # 1.145/1.000/1.425/1.415 at B=2/4/8/16, i.e. three shapes carry more than one B and
    # two are fully repeat-backed ladders. It is NOT capacity: the per-core working set
    # at the step (768->1024 KB, 1024->1536 KB) stays under the 1638 KB LX budget, and
    # two configs with IDENTICAL 1024 KB working sets run at 57.6 vs 80.1 us/GMAC.
    # Leave-one-SHAPE-out (holding out a whole B ladder) prefers the step over a flat
    # rate. Calibrated on repeat-backed PLAIN 3d2d only (n=19, B in {2,4,8,16});
    # `bmm_3d2d_k_tiling` is EXCLUDED because its `matmul_macs` is per-tile (up to 16x
    # under-counted), so it cannot calibrate a rate. Calibration RMS 16.5 -> 5.6 %, mean
    # -2.2 -> -0.2 %. RESIDUAL, disclosed: the smallest shape `512x2048x512` at B=4
    # still reads +10.4 % (it wants ~965, 1.6x the fitted rate) -- the small-shape
    # corner is not priced by either rate. It is the ONE repeat-backed record anywhere
    # in the database that this term makes worse (4.3 -> 10.4 %); the flat-rate version
    # it replaces left it at +21.9 %. NO CORES GATE, unlike the sibling layout term, and
    # deliberately: every measured 3d2d row is already cores >= 8 (44 at 32, two each at
    # 8/16), so a gate is a no-op on current data, and below it the fallback would be
    # the plain 1140 -- a rate the sibling's own low-core data shows is 2.5-7x too fast
    # for a batched matmul. Extrapolating the measured 3d2d rate is the lesser error.
    # The cores=8/16 rows are single-shot and remain the worst in the set (-68.8 ->
    # -52.9 %, -66.5 -> -51.1 %); they are improved but not resolved.
    bmm_3d2d_mac_peak_lo_ns: float = 705.0  # B <= bmm_3d2d_batch_knee
    bmm_3d2d_mac_peak_hi_ns: float = 470.0  # B >  bmm_3d2d_batch_knee
    bmm_3d2d_batch_knee: int = 4

    # Access-pattern effective HBM BW (GB/s) for non-matmul ops whose stick layout is
    # reorganized -- these fold turnaround into the single rate (measured io/kernel on
    # the db_sweep). Keyed by OpFeatures.hbm_pattern; default ops keep
    # bw_peak+turnaround.
    bw_restickify_gbps: float = (
        116.0  # transpose: stick swapped, LESS turnaround (faster)
    )
    # Off-chip loads use 128-byte words, up to 32 words per burst.
    # These are hardware transfer limits, not calibrated tile sizes.
    transport_dma_word_bytes: int = 128
    transport_dma_max_burst_words: int = 32
    # Sustained aggregate ns/request, measured on DL16 stick swaps and copies.
    # Explicit calibration, NOT an architectural explanation of the core-count
    # plateau: 4/8/16 cores sustain about 133M requests/s, 32 about 267M/s.
    # See docs/source/compiler/restickify_cost_model.md for independent
    # geometry/loop sweeps and instruction validation. Empty disables the term.
    transport_dma_ns_per_request: dict = dataclasses.field(
        default_factory=lambda: {1: 8.75, 2: 8.75, 4: 7.5, 8: 7.5, 16: 7.5, 32: 3.75}
    )
    # Single-core on-chip transpose ceiling, measured independently
    # of the shared request/byte-bandwidth ceilings. GB/s of payload.
    restickify_core_gbps: float = 40.0
    # Stick-plane transports (cat0, transpose_outer, cat1): a `clone` that reorganizes
    # the stick layout. The 32 cores split the stick-plane dim (sp = C/64); each core
    # does the per-row stick work. Effective BW falls with the per-row strided stick
    # gather -- more planes (sp) and a longer gather stride (more rows R) -- so all
    # three share ONE form, effBW = clamp(a - b*log2(sp) - d*log2(R), floor, bw_peak)
    # (report S6), differing only in calibration. cat0 = a STEEP untiled gather (its two
    # cat copies sit just inside the stick, so each output row re-gathers sp scattered
    # input sticks). transpose_outer = a GENTLE tiled block-transpose, calibrated at its
    # best middle dim M=8 (effBW peaks at M~8 and falls either side -- M!=8 is a flagged
    # residual, not yet modeled). cat1 = nearly FLAT (its cat copies sit outermost ->
    # contiguous read+write). transpose itself is a hardware restickify (stick swapped)
    # -> flat bw_restickify_gbps.
    tx_cat0_a: float = 144.0
    tx_cat0_b: float = 9.6
    tx_cat0_d: float = 2.4
    tx_cat0_floor_gbps: float = 44.0
    tx_touter_a: float = 140.0
    tx_touter_b: float = 6.8
    tx_touter_d: float = 1.2
    tx_touter_floor_gbps: float = 83.0
    # transpose_outer only: the surface above is fit at the common M=8 (M = the
    # outer/swapped dim, `TO_MID`). M is the output's CONTIGUOUS STICK-RUN length in the
    # device layout [R, sp, M, 64], so M<8 means sub-1 KB writes and the rate falls
    # further -- measured (all repeat-backed, cv<1%): M=8 +3.7%, M=4 -16.0%, M=2 -26.8%
    # error, i.e. monotone in log2(M). Charged as a per-halving BW loss BELOW M=8,
    # applied AFTER the surface clamp because it is a separate effect from the (R,C)
    # surface whose floor is calibrated at M=8. Fit: 13 GB/s/halving takes
    # transpose_outer RMS 9.6% -> 7.1% and the worst M<8 point from -29% to <10%. The
    # M>8 side is deliberately NOT modelled: it is weaker, R-dependent (-0%/-4% at R=512
    # vs -9%/-22% at R=2048) and confounded with a planner split-shape change at large
    # sizes ((1,32,1)->(2,2,8)->(4,4,2)); it needs the TAILS sweep.
    tx_touter_m_ref: float = 8.0
    tx_touter_m_penalty_gbps: float = 13.0
    tx_touter_m_floor_gbps: float = 40.0
    tx_cat1_a: float = 110.0
    tx_cat1_b: float = 0.8
    tx_cat1_d: float = 0.0
    tx_cat1_floor_gbps: float = 90.0
    #: Smallest value the coarse-underfill surface was fitted at -- its support corner
    #: (COLS 128, h 4). Below it the fit is not evaluated; the curve is anchored here and
    #: continued with `gamma`. Was a bound on h alone; now on the surface VALUE, because
    #: with a width term the support boundary is no longer a single tile height.
    coarse_underfill_eff0: float = 0.248
    #: Decay exponent BELOW the anchor. Not fitted -- see `coarse_underfill_eff`. Small
    #: enough to bound the derate, non-zero so the tile still orders configurations.
    coarse_underfill_gamma: float = 0.1
    bw_reduce_outer_gbps: float = 113.0  # cross-row (dim0) reduction (sumcol)
    # A reduce_outer TOPK (topkvalue/topkindex over a non-stick dim) runs far below
    # the sumcol rate, and its rate rises with the core count in steps, not smoothly:
    # {minimum cores: GB/s}, the entry with the largest key <= cores applies. Measured
    # on the card (issue #6753) with torch.topk(x, 1, dim=1) of [8, L, 1024], fp16
    # and fp32, L = 512 and 2048, every split shape of rows x sticks up to 32 cores,
    # as (R+W)/time like the sumcol rate, so the turnaround is folded in: 6.5-6.7
    # at 1 core, 10.4-14.6 from 2 to 16 cores whatever the split shape, 20-41 at 32.
    # Known misfits, deliberately not modelled: fp16 at 16 cores with one stick per
    # core ran at 25 GB/s, and L = 128 runs about 2x faster per byte at every core
    # count. The cause of the 2-16 plateau is not known. sumcol keeps the flat rate
    # above: its core-count dependence is unmeasured. An empty dict restores the
    # flat rate for topk too.
    bw_topk_outer_gbps: dict = dataclasses.field(
        default_factory=lambda: {1: 6.6, 2: 12.5, 32: 30.0}
    )
    # Row-reduction READ rate falls with ROWS (the read pipeline degrades as each core
    # streams more rows), op-independent, saturating. Fit on the reduction-rows sweep
    # (read/sumrow/amax/mean/sumall collapse to one curve): effBW = floor +
    # amp*exp(-ROWS/ scale), clamped to peak. sumcol (reduce_outer) is exempt --
    # different access pattern.
    red_read_bw_floor_gbps: float = 114.0
    red_read_bw_amp_gbps: float = 61.0
    red_read_bw_scale_rows: float = 3700.0
    # A reduction streams a full-tensor READ over the shared HBM bus; with FEWER active
    # cores fewer parallel LX request streams are in flight, so a smaller fraction of
    # peak HBM bandwidth is realized. reduction_read_bw() above is the cores=32
    # (full-bus) calibration; this table derates it below 32 cores.
    # g(cores)=BW(cores)/BW(32), the mean over the clean plain reductions
    # (read/amax/sumrow/mean) at their non-underfilled anchor shapes. It is
    # SUB-linear/saturating (a single core drives ~11% of the bus, not 1/32=3%);
    # g=cores/32 is falsified 3.6x. g(32)=1.0 EXACTLY -> the cores=32 gold path is
    # untouched. c8/c16 are single-shot (no reps); the measured plateau ~0.54 is shipped
    # as-is (a repeated low-core reduction sweep is the deciding experiment). Applies
    # ONLY on the standalone-reduction branch below; fused softmax (len>1) is a separate
    # io_hbm effect.
    red_bw_cores_g: dict = dataclasses.field(
        default_factory=lambda: {1: 0.11, 2: 0.22, 4: 0.43, 8: 0.54, 16: 0.54, 32: 1.0}
    )
    # NOT a latency: the solver's tie-break among plans the model prices equally
    # (issues #6330, #6753). Most terms of this model do not depend on the core
    # count, so plans that differ only in an op's cores cost the same and the
    # solver would land on any of them, 1 core as readily as 32. The co-optimizing
    # allocator adds this many ns to its objective for every core an op leaves
    # idle, so the tie goes to the plan with more cores: at most 1 ns per op at 32
    # cores, far below any difference the model does price. Never part of
    # ``predict_ops``; 0 disables it.
    idle_core_tiebreak_ns: float = 1.0 / 32
    # NOT a latency either: the solver's tie-break among tilings the model prices
    # equally. The model is flat in the tile count where every input follows the
    # tiled dim (2 and 64 tiles move the same bytes), so the solver would land on
    # any count. The co-optimizing allocator adds this many ns to its objective
    # for every trip past the first of each tiled axis of an op on a span-overflow
    # menu, so the tie goes to the fewest tiles: under 1 ns per op at 64 tiles,
    # and one idle core still outweighs one trip. Never part of ``predict_ops``;
    # 0 disables it.
    extra_tile_tiebreak_ns: float = 1.0 / 64
    # NOT a latency: charged for every op that takes a tiling other than the
    # first on its span-overflow menu. That is the planner's tiling, unless the
    # solve refused it; then it is the first other tiling, and the plan is still
    # deterministic. A quarter of one trip of the term above, so it orders only
    # the ties that term leaves. Never part of ``predict_ops``; 0 disables it.
    planner_tiling_tiebreak_ns: float = 1.0 / 256
    # Initial rate for contiguous indirect row stores, in GB/s per writing core.
    # Fitted to FP16 cache writes (256/512 rows, 128 values per row). This captures
    # the large 1-to-many-core gain, not the smaller measured 4-vs-16 ranking.
    # The shared bus remains capped at bw_peak_gbps; 0 disables this correction.
    store_gbps_per_core: float = 30.0
    # Rate of each REPEATED pass a loop makes over a fixed-address, non-resident
    # input of a non-matmul op (``loop_factor > 1``): an online-softmax scan's
    # output, max and sum carries when they are not LX-resident. Forced SDPA
    # divisions that left the output carry in HBM measured 1.6-2.4x slower than
    # those that kept it resident, against the ~0.5 ms the peak rate charged.
    # The excess over the peak rate is added after compute overlap; 0 disables it.
    loop_reread_gbps: float = 25.0
    # Extra time, per invocation, for each log2 step of M split a batched matmul
    # gives up by splitting its batch dims instead, at the same core count (the
    # batch-split preference of work_division._matmul_split_cost, made a
    # latency). Only M splits that keep mm_batch_split_min_m_rows rows per core
    # count. Empirical: 71 compiles of 6 Granite GQA chunks gave 4.02 us per step
    # with a 64-row bound (leave-one-graph-out 2.25-4.52 us). Only 3 graphs varied
    # in this feature, and non-matmul divisions also varied, so the fit does not
    # isolate matmul latency. Retained at 4 us for device validation with the
    # 128-row bound below; refitting that bound gives 6.59 us (3.54-7.47 us),
    # which has not been validated on device. 0 disables this correction.
    mm_batch_split_ns_per_step: float = 4000.0
    # Rows per core an M split must leave for its step to count. Empirical, not
    # a hardware constant: deeptools streams M in tiles of up to 64 rows, but
    # on device a 2-way M split of Lq 128 chunks (64 rows per core) still lost
    # to a head split (+12%); with 128 no Granite GQA chunk ran more than 3.3%
    # slower than without the term. Without any bound the term pushed Lq 128
    # chunks onto 4-row tiles (+11-27%).
    mm_batch_split_min_m_rows: int = 128
    # Ops that stream a FULL input plus a small BROADCAST operand (loaded once) -- copy
    # (x+const), bcast, bcastcol, mulbcast -- run FASTER than a plain 1R:1W op (~118 vs
    # ~105 GB/s; mechanism open). NOT `write` (both operands broadcast, no full input).
    bw_broadcast_gbps: float = (
        118.0  # fallback rate (used only if the logical shape is absent)
    )
    # ALL FOUR broadcast ops share the SAME shape of effective-BW surface (a dense R×C
    # sweep): a well-filled regime (ROWS >= min_rows) where the rate declines gently
    # with both COLS and ROWS, and a short-tensor regime (ROWS < min_rows) that is a
    # V-valley with its minimum at ROWS = COLS/64 (the output stick-plane count). The
    # small-ROWS collapse and the COLS/ROWS dependence are GENERAL broadcast-kernel
    # effects -- they are NOT specific to the b[1,C] operand (copy, a scalar broadcast,
    # shows the same collapse). The only operand-specific difference is a small rate
    # lift: the ROW-broadcast ops (bcast/mulbcast, b[1,C]) run a few GB/s faster than
    # the scalar/column ops (copy/bcastcol), so each FAMILY gets its own fit.
    bcast_bw_min_rows: float = (
        1024.0  # split between the well-filled and short-tensor regimes
    )
    bcast_v_cols_split: float = (
        4096.0  # short-tensor: COLS<=split -> quadratic, else -> V
    )
    # -- ROW-broadcast family (bcast, mulbcast: operand b[1,C]) --
    bcast_bw_a: float = (
        183.5  # well-filled: effBW = a - b*log2(COLS) - d*log2(ROWS)  (1.3% RMS)
    )
    bcast_bw_b: float = 2.8
    bcast_bw_d: float = 2.6
    bcast_q_a: float = (
        -350.0
    )  # short COLS<=4k: a + b*lr + c*lr^2 + e*log2(COLS)  (lr=log2 ROWS)
    bcast_q_b: float = 105.0
    bcast_q_c: float = -5.5
    bcast_q_e: float = -2.0
    bcast_v_plateau: float = 128.0  # short COLS>=8k V: min at ROWS=COLS/64
    bcast_v_floor: float = 92.0
    bcast_v_bl: float = 32.0
    bcast_v_br: float = 10.0
    # -- SCALAR/COLUMN family (copy: scalar; bcastcol: b[R,1]) -- same shape, slightly
    # slower --
    cbc_bw_a: float = 162.0  # well-filled surface (5.1% RMS)
    cbc_bw_b: float = 1.8
    cbc_bw_d: float = 2.2
    cbc_q_a: float = -270.0  # short COLS<=4k quadratic (6.0% RMS)
    cbc_q_b: float = 70.0
    cbc_q_c: float = -3.5
    cbc_q_e: float = 3.0
    cbc_v_plateau: float = 120.0  # short COLS>=8k V (10.2% RMS)
    cbc_v_floor: float = 98.0
    cbc_v_bl: float = 15.0
    cbc_v_br: float = 8.0


def underfill_eff(
    rows_per_core: float,
    params: CostParams | None = None,
    target_passes: float | None = None,
) -> float:
    """Pipeline-fill efficiency (<=1) for a per-core tile of ``rows_per_core`` rows.

    The streaming / PT pipeline processes a core's tile in passes of
    ``underfill_pass_rows`` (8) rows; a tile shorter than ``pass_rows * target_passes``
    cannot amortise pipeline fill/drain, so effective throughput derates as
    ``(rows / r_full) ** exponent``, capped at 1. ``target_passes`` defaults to the
    pointwise value (coarse-tiling); pass ``underfill_target_passes_matmul`` for the
    matmul compute term (same FORM, deeper pipeline). ``rows_per_core <= 0`` (unknown)
    -> 1.0 (no derate). BUNDLED matmul path only (see the module docstring).
    """
    p = params or CostParams()
    if rows_per_core <= 0:
        return 1.0
    tp = p.underfill_target_passes_pointwise if target_passes is None else target_passes
    r_full = p.underfill_pass_rows * tp
    if r_full <= 1.0:
        # when r_full <= 1.0, rows_per_core / r_full >=1.0, resulting in 1.0
        return 1.0
    return min(1.0, (rows_per_core / r_full) ** p.underfill_exponent)


def _op_cols(o) -> float:
    """The op's row WIDTH: the longest last logical dim over its operands. This is the
    length of one contiguous run in the device layout, so it is what sets how much a core
    streams per row -- used by both the underfill surface and the LX working set."""
    return max((a.logical[-1] for a in o.args if a.logical), default=0)


def _is_sym(*vals) -> bool:
    """True if any value is a sympy expression rather than a number."""
    return any(isinstance(v, sympy.Basic) and not v.is_number for v in vals)


def _eq(a, b):
    """``a == b``, as a sympy ``Eq`` only when either side is symbolic."""
    return sympy.Eq(a, b) if _is_sym(a, b) else a == b


def _ge(a, b):
    """``a >= b``, as a sympy ``Ge`` only when either side is symbolic."""
    return sympy.Ge(a, b) if _is_sym(a, b) else a >= b


def _piecewise_fold(expr):
    """``sympy.piecewise_fold(expr)`` when ``expr`` is symbolic; a number is
    returned unchanged."""
    return sympy.piecewise_fold(expr) if _is_sym(expr) else expr


def _select(flag, if_true, if_false):
    """``if_true if flag else if_false`` for a flag that may be a condition over
    the solver's symbols -- ``OpFeatures.tiles_output_dim`` under a candidate
    tiling, which may choose to leave every output axis untiled -- as a
    ``Piecewise`` then. Both engines lower it: CP-SAT as reified literals,
    ``lambdify`` directly. Both arms are evaluated eagerly, so the unused one
    must be safe to compute (e.g. ``underfill_eff`` returns 1.0 for
    ``rows <= 0``)."""
    if isinstance(flag, sympy.Basic) and flag not in (sympy.true, sympy.false):
        return sympy.Piecewise((if_true, flag), (if_false, True))
    return if_true if flag else if_false


def coarse_underfill_eff(
    rpc: float,
    cols: float,
    params: CostParams | None = None,
    cap: float | None = None,
) -> float:
    """Pipeline-fill efficiency for a COARSE-tiled (fused pointwise / softmax) kernel whose
    per-core tile is ``rpc`` rows tall (rpc = ROWS/(cores*tiles)) and ``cols`` wide.
    DISTINCT from the matmul pt_eff (``underfill_eff``). ``rpc<=0`` (untiled) or
    ``cols<=0`` (width unknown) -> 1.0 (no derate).

        eff = min(cap, (rpc/r_full)**exp * (cols/col_ref)**col_exp)

    BOTH variables matter, and the width one is the 2026-08-11 correction: the surface
    used to key on ``rpc`` alone, and over-predicted a wide tiled softmax by 26-54 % while
    under-predicting a narrow one. What the tile really has to be is BIG -- the fitted
    exponents (0.50, 0.38) put the governing quantity close to ``rpc*cols``, the elements
    each core streams per tile -- so ``r_full`` is now the full-fill height AT ``col_ref``,
    and a tensor half as wide needs ~1.7x the height. See CostParams for the fit.

    SOFTMAX / fused-pointwise ONLY. A coarse-tiled MATMUL goes through
    ``coarse_underfill_eff_matmul``, which is the pre-re-fit rows-only curve held frozen:
    every row behind this surface is a softmax row, and the one check available says the
    new shape does not transfer to matmul. Same split as the sibling
    ``_lx_spill_bw_derate``, which already carries a separate cap/exponent pair for matmul.
    """
    p = params or CostParams()
    if _is_sym(cols):
        return 1.0  # a dynamic-shape width, not a solver variable: no derate
    # rpc == 0 is the exact "untiled" sentinel, never a computed value.
    if rpc == 0.0 or cols <= 0:  # NOSONAR
        return 1.0
    raw = (rpc / p.coarse_underfill_rfull) ** p.coarse_underfill_exp * (
        cols / p.coarse_underfill_col_ref
    ) ** p.coarse_underfill_col_exp
    # OUTSIDE THE FIT, DO NOT EXTRAPOLATE THE FIT. The surface is calibrated over a
    # (rpc, cols) box whose smallest corner -- cols 128, rpc 4 -- puts it at
    # `coarse_underfill_eff0`. Below that it was being evaluated anyway, and being an
    # unbounded power law it kept diverging: a recorded flash bundle carried rpc 0.0078,
    # giving eff 0.0065 -- a 155x derate that inflated its prediction 42x.
    #
    # So the curve is ANCHORED at the smallest VALUE it was fitted at and continues
    # below with a much weaker exponent. The anchor is on the surface value rather than
    # on rpc because with two variables the edge of the support is no longer one tile
    # height. Two properties matter: * inside the fit nothing changes at all, so no
    # calibrated point moves; * below it the tile still ORDERS configurations -- a plain
    # floor does not, and measurably collapsed two distinct flash tilings onto one
    # prediction.
    #
    # `coarse_underfill_gamma` is a FORM choice, not a fitted constant: the only data
    # below the anchor is six flash bundles, far too few to fit an exponent, and no more
    # can be collected while coarse tiling does not compile. Re-fit it when tiled
    # measurements exist there again.
    ceil_ = p.coarse_underfill_cap if cap is None else cap
    e0 = p.coarse_underfill_eff0
    # Branch-free, so a symbolic `rpc` does not need its comparison decided:
    # `raw >= e0` -> min(ceil_, raw); below -> min(ceil_, e0) * (raw/e0)**gamma.
    return _select(
        raw >= e0,
        min(ceil_, raw),
        _select(ceil_ >= e0, e0, ceil_) * (raw / e0) ** p.coarse_underfill_gamma,
    )


def coarse_underfill_eff_matmul(rpc: float, params: CostParams | None = None) -> float:
    """Coarse-tiling underfill for a tiled MATMUL: ``min(0.95, (rpc/13)**0.68)``, anchored
    at ``rpc = 2`` and continued below with ``gamma``. BUNDLED matmul path only (see the
    module docstring).

    This is the surface as it stood before the 2026-08-11 two-variable re-fit, kept for
    matmul alone and deliberately FROZEN -- see ``coarse_underfill_rfull_matmul``. It is
    an extrapolation from softmax either way (no matmul measurement calibrates it), but it
    is the extrapolation the tiled-matmul accuracy figures were taken under, and the new
    one scores worse there. ``rpc<=0`` (untiled/unknown) -> 1.0.
    """
    p = params or CostParams()
    # rpc == 0 is the exact "untiled" sentinel, never a computed value.
    if rpc == 0.0:  # NOSONAR
        return 1.0
    h0, ceil_ = p.coarse_underfill_h0_matmul, p.coarse_underfill_cap_matmul
    r_full, exp = p.coarse_underfill_rfull_matmul, p.coarse_underfill_exp_matmul
    return min(ceil_, (max(rpc, h0) / r_full) ** exp) * min(
        1.0, (rpc / h0) ** p.coarse_underfill_gamma
    )


def _lx_spill_working_set(ops: list) -> float:
    """Per-core LX working set (bytes) of a coarse-tiled bundle: ~2 live intermediate tiles,
    each ``tile_rows_per_core * cols`` elements. 0.0 if nothing is output-tiled."""
    ws = 0.0
    for o in ops:
        rpc = o.tile_rows_per_core
        cols = _op_cols(o)
        # A symbolic `cols` is a dynamic-shape width, not a solver variable: it
        # must not reach the cost (see `coarse_underfill_eff`).
        if _is_sym(cols):
            continue
        ws = max(ws, _select(o.tiles_output_dim, 2.0 * rpc * cols * o.dtype_bytes, 0))
    return ws


def _lx_spill_bw_derate(ops: list, params: CostParams | None = None) -> float:
    """Bandwidth derate when a coarse-tiled kernel's per-core working set overflows LX. The
    spilled intermediates are already counted as HBM bytes, but that traffic runs slower, so
    ``BW *= (lx_spill_cap / ws)**lx_spill_exp`` for ``ws > cap``. Gated to non-matmul coarse
    tiling (softmax-calibrated); 1.0 when it does not apply."""
    p = params or CostParams()
    ws = _lx_spill_working_set(ops)
    _cap, _exp = p.lx_spill_cap_bytes, p.lx_spill_exp
    if any(getattr(o, "is_matmul", False) for o in ops):
        _cap, _exp = p.mm_spill_ws_cap_bytes, p.mm_spill_ws_exp
    # `max(ws, _cap)` rather than `min(1.0, (_cap / ws) ** _exp)`: the same
    # value, but no division by zero when nothing is output-tiled (ws == 0).
    if ws == 0:
        return 1.0
    return _cap**_exp / max(ws**_exp, _cap**_exp)


def _bmm_layout_pair(o) -> tuple:
    """Classify a batched matmul's two operands by device tile order. BUNDLED matmul path
    only (see the module docstring).

    Returns ``(B, a_is_default, b_is_default)`` for a batched matmul (two rank-3 operands,
    B>=2), else ``(0, False, False)``. The compiler-default ``[0, 1, 2]`` order places the
    batch dim just INSIDE the stick -- device position -2 (logical ``[B, X, Y]`` -> device
    ``[X, Y/64, B, 64]``); the alternate ``[1, 0, 2]`` puts B outermost. Each operand is
    classified INDEPENDENTLY because the two penalties are separate and unequal (cat 4).

    Operand ORDER is load-bearing here (operand A's penalty is the larger one), and is safe:
    the ``o.args`` input order matches the recorded ``layout_a``/``layout_b`` on 54/54 swept
    rows. NEVER matches a plain 2D matmul (no rank-3 input) or a 3d-2d projection bmm (only
    one rank-3 operand)."""
    if not getattr(o, "is_matmul", False):
        return (0, False, False)
    batched = [
        a
        for a in o.args
        if a.role == "input" and len(a.logical) == 3 and a.logical[0] >= 2
    ]
    if len(batched) < 2:
        return (0, False, False)

    def _is_default(a) -> bool:
        # default [0,1,2] <=> batch dim B lands at device pos -2 (just before the stick)
        return len(a.dims) >= 2 and a.dims[-2] == a.logical[0]

    return (batched[0].logical[0], _is_default(batched[0]), _is_default(batched[1]))


def _bmm_3d2d_batch(o) -> int:
    """Batch size B iff this is a 3d-2d PROJECTION bmm (exactly ONE rank-3 operand), else 0.
    BUNDLED matmul path only (see the module docstring).

    A full bmm has TWO rank-3 inputs and is handled by `_bmm_layout_pair`; a plain 2D matmul
    has none -- the two classifiers are mutually exclusive by construction and 0 of 2068 swept
    records trip both. Fires on 48 records by leading op (62 bundles once every op in the
    bundle is considered), all `bmm_wd_3d2d` or `bmm_3d2d_k_tiling`, and on NO other op:
    0/573 plain 2D matmul, 0/175 full bmm, 0 rank-4 (flash)."""
    if not getattr(o, "is_matmul", False):
        return 0
    batched = [
        a
        for a in o.args
        if a.role == "input" and len(a.logical) == 3 and a.logical[0] >= 2
    ]
    return batched[0].logical[0] if len(batched) == 1 else 0


def _default_layout_bmm_batch(o) -> int:
    """Back-compat shim: batch size B iff BOTH operands are default-layout, else 0. BUNDLED
    matmul path only (see the module docstring)."""
    b, a_def, b_def = _bmm_layout_pair(o)
    return b if (a_def and b_def) else 0


def _matmul_mac_peak(o, params: "CostParams") -> float:
    """Per-core sustained MAC/ns for a matmul op. BUNDLED matmul path only (see the module
    docstring).

    The device tile order of a batched matmul sets the sustained rate the systolic array
    reaches, and the two operands' penalties are **additive in time to within ~2 %** -- measured
    on 11 matched quads (same B/M/K/N/split, byte-identical, copy-free): the ratio
    ``(A-slow + B-slow) / (both-slow + both-fast)`` is 0.983 (0.953-1.018 across rep
    aggregations). It is *not* 1.0 within noise -- see the parameter comment for the residual
    ~1.7 % super-additivity that this form knowingly drops. So the reciprocal rates add::

        1/peak = 1/peak_fast + [A default]/peak_a_default + [B default]/peak_b_default

    Three constants reproduce all four measured combos to a few percent (both-fast ~650,
    A-default-only ~236, B-default-only ~287, both-default 161.5 MAC/ns/core), where a single
    constant could only reproduce the both-default sum -- which is all production needs today,
    since every emitted bmm is both-default; the other three rates price a layout *change*.
    Gated to B >= ``bmm_default_min_batch``
    and cores >= ``bmm_default_min_cores``: small-batch and low-core bmm are genuinely
    different regimes (implied peak 407/241/168 at cores 1/2/4; B=2 runs ~2x faster) whose
    data cannot yet support a rate. Everything else -- plain 2D matmul, 3d-2d projection,
    gated-out bmm -- keeps the plain ``mac_peak_per_core_ns``, so the gold path is untouched."""
    b3 = _bmm_3d2d_batch(o)
    if b3:
        # 3d-2d projection: empirical rate, stepping down above B=4. Mechanism open --
        # see the parameter comment for the three facts that refute the obvious
        # amortisation story.
        return (
            params.bmm_3d2d_mac_peak_lo_ns
            if b3 <= params.bmm_3d2d_batch_knee
            else params.bmm_3d2d_mac_peak_hi_ns
        )
    b, a_def, b_def = _bmm_layout_pair(o)
    if isinstance(o.cores, sympy.Basic):
        # TODO: make symbolic
        return params.mac_peak_per_core_ns
    if b < params.bmm_default_min_batch or o.cores < params.bmm_default_min_cores:
        return params.mac_peak_per_core_ns
    if a_def and b_def:
        # The ONLY batched arrangement the compiler emits: the layout preference that
        # would change it is opt-in and off by default, so both rank-3 operands carry
        # the default [0,1,2] order. One measured rate covers it.
        return params.bmm_default_mac_peak_per_core_ns
    # A faster order exists -- up to 8.3x with all three operands batch-outer -- but it
    # is reachable only behind an opt-in layout preference that no released build
    # enables, so it is deliberately NOT modelled and those runs are out of scope.
    # Modelling it cost three constants and an additive form for a configuration
    # nothing emits.
    return params.mac_peak_per_core_ns


def mm_spill_frac(tile_area: float, params: CostParams | None = None) -> float:
    """Operand RE-READ fraction for a matmul: once the per-core output-accumulator tile
    of area ``(M/m)*(N/n)`` exceeds ``mm_spill_area0`` (the on-chip capacity) the operands
    no longer stay resident and are re-streamed from HBM. Saturating log growth
    ``min(cap, slope*log2(area/area0))``; 0 at/below area0. BUNDLED matmul path only (see
    the module docstring)."""
    p = params or CostParams()
    if tile_area <= 0:
        return 0.0
    return min(
        p.mm_spill_cap,
        p.mm_spill_slope * log2(max(1.0, tile_area / p.mm_spill_area0)),
    )


def relayout_ns(o: "OpFeatures", params: "CostParams | None" = None) -> float:
    """Additive cost of one LX relayout (shuffle) op; 0 for everything else.

    A permutation across cores: every core moves its own per-core bytes, paying a
    fixed cost per contiguous run plus a stride-limited walk over the whole span
    (see the ``relayout_*`` CostParams for the fitted law, its derivation and its
    validity range). Kept as a standalone function on purpose: the solver-objective
    path (#3810) cannot lower ``log2`` or division by a decision variable, so it
    evaluates THIS function per candidate division and folds the result into an
    AddElement table -- one source of truth for both paths.

    The split is clamped into the measured range [``relayout_split_min``,
    ``relayout_split_max``] = [2, 32]. Below 2 cannot occur for a real ownership
    change (and would turn the fitted intercept negative). Inside the range the law
    is evaluated at the true split.
    """
    if not o.is_lx_relayout or o.out_elems <= 0:
        return 0.0
    cores = o.relayout_cores or o.cores
    if o.relayout_run_elems <= 0 or cores <= 0:
        return 0.0
    p = params or CostParams()
    # Bytes moved == the copy's device bytes: a relayout is an identity clone.
    per_core = o.out_elems * o.dtype_bytes / cores
    run_bytes = o.relayout_run_elems * o.dtype_bytes
    split = min(p.relayout_split_max, max(p.relayout_split_min, o.relayout_split))
    runs = per_core / run_bytes
    return (
        runs * (p.relayout_run_a_ns + p.relayout_run_b_ns * math.log2(split))
        + per_core * split / p.relayout_span_gbps
    )


def _fused_hbm_bytes(ops: list) -> tuple:
    """(read, write) HBM bytes for a FUSED bundle, counting each distinct EXTERNAL graph
    input (``ArgTraffic.is_graph_boundary`` on a read) ONCE even if several fused ops
    read it -- a fused kernel loads it from HBM once and serves the re-reads on-chip/LX
    (softmax reads ``arg0`` in both ``amax`` and ``sub``; the naive per-op sum
    double-counts it, ~+25% at the floor).
    Internal-buffer traffic is taken as the IR reports it: LX buffers are ~free (excluded),
    and a buffer that SPILLED to HBM and is re-read stays counted (the spill is exactly why
    it can't be reused on-chip). Outputs summed as-is (distinct per op)."""
    r = w = 0
    ext_in: dict = {}  # external input name -> its one-load HBM bytes (dedup across ops)
    for o in ops:
        for a in o.args:
            b = a.hbm_elems() * o.dtype_bytes
            if a.role == "input" and a.is_graph_boundary:
                if a.name in ext_in:
                    ext_in[a.name] = max(ext_in[a.name], b)
                else:
                    ext_in[a.name] = b
            elif a.role == "input":
                r += b
            else:
                w += b
    r += sum(ext_in.values())
    return r, w


def _fused_hbm_bytes_per_op(ops: list) -> list[tuple]:
    """``_fused_hbm_bytes`` decomposed per op: ``sum(per_op) == _fused_hbm_bytes(ops)``.

    Same de-dup rule, not a second one: a distinct external input is still charged
    once, placed on the op whose read the ``max`` there keeps (ties to the first).
    Kept separate because the solver calls that one per candidate; edit both together
    -- ``test_per_op_hbm_bytes_sum_to_the_fused_totals`` fails if they drift.
    """
    r = [0] * len(ops)
    w = [0] * len(ops)
    ext_in: dict = {}  # external input name -> (its one-load bytes, owning op index)
    for i, o in enumerate(ops):
        for a in o.args:
            b = a.hbm_elems() * o.dtype_bytes
            if a.role == "input" and a.is_graph_boundary:
                prev = ext_in.get(a.name)
                if prev is None or b > prev[0]:
                    ext_in[a.name] = (b, i)
            elif a.role == "input":
                r[i] += b
            else:
                w[i] += b
    for b, i in ext_in.values():
        r[i] += b
    return list(zip(r, w))


def _clone_in_bytes(ops: list):
    """HBM bytes a bundle's input clones load: each resident graph input whose clone-in
    this bundle owns, counted ONCE however many of the bundle's ops read it (the same
    by-name ``max`` de-duplication as ``_fused_hbm_bytes``). Kept out of the bundle's
    read total, because the clone is its own read-only pass: ``predict_ops`` prices it
    alone rather than inside the bundle's read/write turnaround."""
    ext_in: dict = {}
    for o in ops:
        for a in o.args:
            b = a.clone_in_elems() * o.dtype_bytes
            if isinstance(b, int) and b == 0:
                continue
            ext_in[a.name] = max(ext_in[a.name], b) if a.name in ext_in else b
    return sum(ext_in.values())


def _replicated_operand_reads(ops: list, p: "CostParams") -> tuple:
    """(bytes, ns) of the REPLICATED matmul operand loads in a bundle.

    These bytes are already inside ``_fused_hbm_bytes``'s read total (that is the
    replication count of #4454); this prices them at the per-core ceiling instead of
    the shared peak, so the caller subtracts ``bytes`` from R and adds ``ns``. Each
    core reads ``bytes / cores`` of the operand, at
    ``mm_replicated_read_gbps_per_core``. Boundary (graph-input) args are
    de-duplicated by name with the same ``max`` rule as ``_fused_hbm_bytes`` so the
    subtraction can never exceed what was counted. With symbolic splits this is
    ``B * (1 - is_lx) / prod(indexed splits)``: sympy cancels ``replication / cores``
    to the inverse of the splits the operand indexes, which the CP-SAT table lowering
    tabulates over the buffer's divisions and ``lambdify`` evaluates directly."""
    total_bytes = 0
    ns = 0
    ext: dict = {}
    for o in ops:
        for a in o.args:
            if a.role != "input":
                continue
            b = a.replicated_hbm_elems() * o.dtype_bytes
            if isinstance(b, int) and b == 0:
                continue
            if a.is_graph_boundary:
                if a.name in ext:
                    ext[a.name] = (max(ext[a.name][0], b), o.cores)
                else:
                    ext[a.name] = (b, o.cores)
            else:
                total_bytes += b
                ns += b / o.cores / p.mm_replicated_read_gbps_per_core
    for b, cores in ext.values():
        total_bytes += b
        ns += b / cores / p.mm_replicated_read_gbps_per_core
    return total_bytes, ns


def _decode_delivery_price(weight_bytes, p: "CostParams"):
    """A decode weight's delivery price as a functor of the work division: an
    implemented function (``sympy.utilities.lambdify.implemented_function``) of the
    op's M split, K split and core count whose ``_imp_`` is the ns to stream
    ``weight_bytes`` at the delivery rate of that ``(m, k, cores)`` beyond their
    time at the peak, clamped at zero and rounded to an integer.

    As a Piecewise over the splits the price took ~30 s to rewrite and lower per
    matmul; as a functor each engine evaluates it at the divisions it considers:
    CP-SAT's table lowering calls it at each division of the owning buffer to build
    one list (``numpy_eval`` in ``cpsat_table_lowering.py``), ``lambdify`` and
    ``evalf`` call it at the chosen splits. Named by its two parameters, so
    equal functors compare (and cache) equal."""

    def price(m, k, cores):
        bw = _decode_weight_delivery_gbps(round(cores), round(m), round(k))
        return int(round(weight_bytes * max(0.0, 1.0 / bw - 1.0 / p.bw_peak_gbps)))

    # lambdify prints the name as a Python identifier.
    tag = regex.sub(r"\W", "_", f"{weight_bytes}_{p.bw_peak_gbps!r}")
    name = f"decode_delivery_price_{tag}"
    return implemented_function(
        sympy.Function(name, integer=True, nonnegative=True), price
    )


def _decode_weight(op) -> tuple | None:
    """``(arg, rows)`` for a matmul's shared 2D weight reused over 2..32 rows.

    That is the small-M decode projection ``work_division._decode_weight_delivery_us``
    was measured on. The extractor's A/B byte counts exclude batch, while MACs
    and output elements include it. Require one K*N weight slice, then check
    K*N = (A / rows) * (out / rows), with rows = MACs / weight elements. Together
    these exclude both per-batch weights and shared weights under B > 1.
    Symbolic or unknown counts do not qualify."""
    if (
        not op.is_matmul
        or op.dtype_bytes != 2  # the sweep measured fp16 weights only
        or _is_sym(op.matmul_macs, op.out_elems, op.matmul_a_bytes, op.matmul_b_bytes)
        or op.matmul_b_bytes <= 0
    ):
        return None
    a_elems = op.matmul_a_bytes / max(1, op.dtype_bytes)
    b_elems = op.matmul_b_bytes / op.dtype_bytes
    for arg in op.args:
        if arg.role != "input" or _is_sym(arg.elems) or arg.elems <= 0:
            continue
        # A per-batch [B,K,N] input has B times this footprint. Its extra batch
        # factor otherwise cancels against the batch-inclusive MAC/output counts.
        if abs(arg.elems - b_elems) > 0.05 * b_elems:
            continue
        rows = round(op.matmul_macs / arg.elems)
        if not 1 < rows <= _DECODE_MAX_ROWS:
            continue
        shared_elems = (a_elems / rows) * (op.out_elems / rows)
        if abs(shared_elems - arg.elems) <= 0.05 * arg.elems:
            return arg, rows
    return None


def _decode_weight_delivery_excess(ops: list, p: "CostParams"):
    """Extra time for a decode projection to stream its shared weight.

    The base memory term charges the weight's bytes B at the shared peak. Under a
    split, ``m`` cores splitting M share each slice and the ``n * k`` distinct
    slices stream in parallel; the measured rate is
    ``work_division._decode_weight_delivery_gbps(cores, m, k)``. Add B at that rate
    minus B at the peak, clamped at zero, so the co-optimizer prices the split the
    way the work-division planner ranks it. It replaces the cohort excess of
    ``_shared_operand_read_excess`` for this arg. Scope as ``_decode_weight``;
    single-pass bundles only, as for ``_partitioned_operand_read_excess``.

    Under symbolic splits the price is a functor of the work division
    (``_decode_delivery_price``), gated by residency; the engine evaluates it at
    the op's candidate divisions. Resident weights pay nothing."""
    if not all(_is_single_pass(op) for op in ops):
        return 0.0
    total = 0.0
    external: dict[str, float | sympy.Expr] = {}
    for op in ops:
        found = _decode_weight(op)
        if found is None:
            continue
        arg, rows = found
        # Single-pass decode weights have loop_factor == 1. With replication
        # removed, b == full * (1 - is_lx); the symbolic path applies this
        # residency gate outside the division-price functor.
        b = dataclasses.replace(arg, replication=1).hbm_elems() * op.dtype_bytes
        full = arg.elems * arg.loop_factor * op.dtype_bytes
        m_split, k_split, cores = op.matmul_m_split, op.reduction_cores, op.cores

        def per_byte(m, k, c):
            bw = _decode_weight_delivery_gbps(c, m, k)
            return max(0.0, 1.0 / bw - 1.0 / p.bw_peak_gbps)

        if not _is_sym(m_split, k_split, cores):
            excess = b * per_byte(m_split, k_split, cores)
        else:
            is_lx = int(arg.is_lx) if isinstance(arg.is_lx, bool) else arg.is_lx
            price = _decode_delivery_price(full, p)
            excess = (1 - is_lx) * price(m_split, k_split, cores)
        if arg.is_graph_boundary:
            external[arg.name] = (
                max(external[arg.name], excess) if arg.name in external else excess
            )
        else:
            total += excess
    return total + sum(external.values())


def _shared_operand_read_excess(ops: list, p: "CostParams"):
    """Extra delivery time for a shared HBM load, beyond its one base read.

    Keep physical bytes unchanged and price each operand's own consumer degree.
    Resident operands vanish through hbm_elems; boundary clone loads stay separate.
    A small-M decode weight is priced by ``_decode_weight_delivery_excess`` instead.
    """
    return _owned_total(_shared_operand_read_terms(ops, p))


def _shared_operand_read_terms(ops: list, p: "CostParams"):
    """Sharing charges before ownership aggregation, for stream composition."""
    for op in ops:
        if not op.is_matmul:
            continue
        decode = _decode_weight(op) if all(_is_single_pass(o) for o in ops) else None
        for arg in op.args:
            if arg.role != "input" or not arg.broadcast or arg.replication == 1:
                continue
            if decode is not None and arg is decode[0]:
                continue
            excess = (
                arg.hbm_elems()
                * op.dtype_bytes
                * (_matmul_multicast_penalty(arg.replication) - 1)
                / p.bw_peak_gbps
            )
            yield arg, excess


def _is_single_pass(op) -> bool:
    """Whether ``op``'s extracted features record one untiled pass: a loop trip
    of 1, no tiled dim, and no argument re-read or re-written across iterations.
    This reflects the recorded features only -- the extractor maps a loop count it
    cannot resolve to 1 -- not a proof that the IR has no loop."""
    return (
        op.loop_trip == 1
        and not op.tiles_output_dim
        and not op.tiles_reduction_dim
        and all(a.loop_factor == 1 for a in op.args)
    )


def _partitioned_operand_read_excess(ops: list, p: "CostParams"):
    """Delivery time beyond bytes/peak for eligible matmul operands.

    Price an unreused, partitioned operand only in an all-single-pass bundle,
    or a once-walked ``for_each_tile`` operand with a legal partitioning choice.
    The latter eligibility is menu-wide: replicated candidates keep this proxy
    in addition to their existing replica/shared-load charges. Coarse loops and
    unknown eligibility do not receive the loop-delivery estimate.

    Residency removes a read; shared graph inputs are charged once. See
    ``docs/source/compiler/cost_model.md`` for the applicability rules,
    calibration limits, and composition with the DMA request estimate.
    """
    return _owned_total(_partitioned_operand_terms(ops, p))


def _partitioned_operand_terms(ops: list, p: "CostParams"):
    """Yield ``(arg, excess)`` for every read ``_partitioned_operand_read_excess``
    prices, before ownership aggregation (``_owned_total``). The request law on loop
    matmul reads composes with these same per-read values."""
    rate = p.mm_partitioned_read_gbps_per_core
    if rate <= 0:
        return
    single_pass = all(_is_single_pass(op) for op in ops)
    for op in ops:
        # A symbolic trip count (a candidate tiling) leaves eligibility unknown.
        if not op.is_matmul or _is_sym(op.loop_trip):
            continue
        looped = op.loop_trip > 1
        for arg in op.args:
            if arg.role != "input":
                continue
            if looped:
                # The loop walks this operand once, and its legal menu offers a
                # partitioning choice. All candidates then use the same proxy.
                if not (
                    arg.advances_with_loop_var
                    and arg.loop_factor == 1
                    and arg.has_partitioning_candidate
                ):
                    continue
                partitioned = 1
            else:
                # Single-pass class: whole bundle single-pass, operand unreused.
                # A MAC count that is unknown (0) or symbolic does not prove the
                # operand unreused, so it keeps the old price.
                if (
                    not single_pass
                    or _is_sym(op.matmul_macs, arg.elems)
                    or not 0 < op.matmul_macs <= arg.elems
                ):
                    continue
                if (
                    isinstance(arg.replication, sympy.Basic)
                    and arg.replication.free_symbols
                ):
                    partitioned = sympy.Piecewise(
                        (1, sympy.Eq(arg.replication, 1)), (0, True)
                    )
                elif arg.replication == 1:
                    partitioned = 1
                else:
                    continue
            # The operand's own bytes on the branch where it is partitioned. The
            # 0/1 gate goes inside the Max: CP-SAT multiplies it into the small
            # reciprocal-split variables there, rather than into the Max's wide
            # integerized result, which can pass the solver's product bound.
            b = dataclasses.replace(arg, replication=1).hbm_elems() * op.dtype_bytes
            excess = max(0, partitioned * (b / (op.cores * rate) - b / p.bw_peak_gbps))
            yield arg, excess


def _owned_total(charges) -> float:
    """Sum internal reads separately and shared graph inputs once at their maximum.

    Both delivery and composed request charges use this ownership rule.
    """
    total = 0.0
    external: dict[str, float | sympy.Expr] = {}
    for arg, value in charges:
        if arg.is_graph_boundary:
            external[arg.name] = (
                max(external[arg.name], value) if arg.name in external else value
            )
        else:
            total += value
    return total + sum(external.values())


def _reused_operand_stream_excess_ns(ops: list, p: "CostParams"):
    """Extra time when too few cores stream a reused matmul operand.

    The complement of ``_partitioned_operand_read_excess`` (``matmul_macs >
    elems``). Each core reads ``slice = bytes * replication / cores`` of the
    operand in one DMA request per contiguous run, capped at the burst
    (``transport_dma_max_burst_words`` sticks)::

        t = slice / mm_stream_gbps_per_core + slice / run * ns_per_request

    A request costs ``mm_stream_multicast_ns_per_request`` when a split the
    operand does not index (``replication > 1``) shares the slice among cores
    through one broadcast load, else ``mm_stream_unicast_ns_per_request``. The
    run of a batched matmul is one batch element's (``batch_run_bytes``); an
    unproven run counts as a full burst, and so does the run of an operand
    reused more than ``mm_stream_short_run_max_reuse`` times. Only the excess
    over what the read already pays -- its bytes at the shared peak, the cohort
    penalty (``_shared_operand_read_excess``) and its short-burst excess
    (``_read_burst_arg_excess``) -- is added, after compute overlap, so
    divisions whose slices are small cost nothing extra. A replicated operand
    that is not a shared load keeps ``_replicated_operand_reads``. Single-pass
    bundles only, and operands of at least ``mm_stream_min_bytes``. A
    candidate tile count keeps the single-pass condition symbolic, so its
    untiled candidate pays the same stream price as the concrete op (a decode
    weight aside, below).

    A small-M shared decode weight already pays the calibrated delivery term
    of ``_decode_weight_delivery_excess``; leave that operand to that term.
    That exclusion, like the delivery term, needs a concrete single pass: under
    a candidate tile count the weight's untiled candidate pays the stream price
    here and no delivery price, where the concrete op pays the delivery price.
    A known gap.

    Every reader keeps its short-burst charge, as ``_read_burst_excess_ns``
    sums them. Compose each reader's sharing charge with what its stream adds
    beyond its burst first, then apply ownership: a boundary input pays the
    largest of those once; internal reads stay additive. Subtract the existing
    sharing aggregate only after this maximum, since different readers may
    dominate it.
    """
    gbps = p.mm_stream_gbps_per_core
    unicast = p.mm_stream_unicast_ns_per_request
    multicast = p.mm_stream_multicast_ns_per_request
    burst = p.transport_dma_word_bytes * p.transport_dma_max_burst_words
    if gbps <= 0 or burst <= 0:
        return 0.0
    single_pass = sympy.And(
        *(
            sympy.And(
                sympy.Eq(op.loop_trip, 1),
                sympy.Not(op.tiles_output_dim),
                sympy.Not(op.tiles_reduction_dim),
                *(sympy.Eq(arg.loop_factor, 1) for arg in op.args),
            )
            for op in ops
        )
    )
    if single_pass is sympy.false:
        return 0.0
    streams = list(
        _reused_operand_stream_terms(ops, p, gbps, unicast, multicast, burst)
    )
    if not streams:
        return 0.0
    stream_by_arg = {id(arg): price for arg, price in streams}
    boundary_names = {arg.name for arg, _ in streams if arg.is_graph_boundary}

    def affected(arg):
        return id(arg) in stream_by_arg or (
            arg.is_graph_boundary and arg.name in boundary_names
        )

    # Include every reader of the affected boundary inputs, even a reader to
    # which stream pricing does not apply. Its existing charges still take part
    # in the same ownership maximum.
    sharing = [
        (arg, price)
        for arg, price in _shared_operand_read_terms(ops, p)
        if affected(arg)
    ]
    bursts = [(arg, price) for arg, price in _read_burst_terms(ops, p) if affected(arg)]
    sharing_by_arg = {id(arg): price for arg, price in sharing}
    burst_by_arg = {id(arg): price for arg, price in bursts}
    # Each reader keeps its own burst charge, as _read_burst_excess_ns sums
    # them for every reader of an input; only what the stream adds beyond its
    # reader's burst competes with sharing for the ownership maximum.
    composed = _owned_total(
        (
            arg,
            max(
                sharing_by_arg.get(id(arg), 0),
                stream_by_arg.get(id(arg), 0) - burst_by_arg.get(id(arg), 0),
            ),
        )
        for op in ops
        for arg in op.args
        if affected(arg)
    )
    # Subtract the actual sharing aggregate (an ownership maximum), not
    # per-reader remainders: different readers may dominate the two.
    excess = composed - _owned_total(sharing)
    return _select(single_pass, excess, 0.0)


def _reused_operand_stream_terms(ops, p, gbps, unicast, multicast, burst):
    """Per-reader stream delivery excess over bytes/peak, before composition."""
    for op in ops:
        if not op.is_matmul:
            continue
        decode = _decode_weight(op) if all(_is_single_pass(o) for o in ops) else None
        for arg in op.args:
            if decode is not None and arg is decode[0]:
                continue
            elems = arg.elems
            # Stream prices apply only in HBM, which retains the full extent
            # when the candidate's LX allocation would hold a single tile.
            if _is_sym(arg.is_lx):
                elems = sympy.sympify(elems).xreplace({arg.is_lx: 0})
            if (
                arg.role != "input"
                or _is_sym(op.matmul_macs, elems)
                or not op.matmul_macs > elems > 0
            ):
                continue
            replication = sympy.sympify(arg.replication)
            if not arg.broadcast and replication.is_number and replication != 1:
                continue
            nbytes = elems * op.dtype_bytes
            if nbytes < p.mm_stream_min_bytes:
                continue
            per_core = nbytes * replication / op.cores
            run = arg.batch_run_bytes
            if run is None:
                run = arg.read_run_bytes
            if op.matmul_macs > p.mm_stream_short_run_max_reuse * elems:
                # Short runs were measured slow at decode reuse only (see
                # mm_stream_short_run_max_reuse); price full bursts above it.
                run = None
            # One request per run, and at least one per full burst.
            requests = per_core / burst
            if run is not None:
                requests = sympy.Max(
                    requests, sympy.piecewise_fold(per_core / sympy.sympify(run))
                )

            def stream(ns_per_request):
                return per_core / gbps + requests * ns_per_request

            if replication.is_number:
                t = stream(multicast if replication > 1 else unicast)
            else:
                t = sympy.Piecewise(
                    (stream(unicast), sympy.Eq(replication, 1)),
                    (stream(multicast) if arg.broadcast else 0, True),
                )
            yield arg, (1 - arg.is_lx) * max(0.0, t - nbytes / p.bw_peak_gbps)


def _loop_reread_bytes(ops: list) -> "int | sympy.Expr":
    """HBM bytes re-read because an operand is LOOP-INVARIANT in a loop.

    An L-iteration loop re-enters an operand it does not advance at the SAME address
    every iteration -- so it is transferred L times, not once. The extractor marks
    this per arg as ``loop_factor > 1``; this returns only the EXCESS over the first
    pass, i.e. ``elems * (loop_factor - 1) * dtype``.

    Established for ``matmul_row_tiling`` (tiles M), in its coarse-tiling form, two
    independent ways:

    * IR: ``inner_fn`` loads A at ``r0_0 + 2048*i0`` (contains the tiled symbol ``i0``)
      and B at ``i1 + 2048*r0_0`` (does not), with ``loop_tiled_dims=[[0]]`` and
      ``DimHint(dim_names=['M'], loop_var=d0)``.
    * The recorded features already show the asymmetry: ``matmul_b_bytes`` is the FULL
      ``K*N*2`` at every L (ratio 1.00), while ``matmul_a_bytes`` is exactly ``M*K*2/L``.

    B is NOT served from LX. The scratchpad allocator only pins a graph input by cloning
    it, and ``_input_residency_reason``'s first gate rejects any input whose
    ``_read_count`` (which excludes the unavoidable first read) is 0. The L iterations
    live INSIDE one op, so the allocator sees a single use and declines -- confirmed on
    every record we hold: coarse-matmul input args are 0 LX (several hundred
    reads, all HBM; the exact count moves as the database grows), while
    ``softmax_row_tiling`` gets 1420 LX args, so the planner is working and simply does
    not apply here.

    SCOPE -- deliberately narrow. Counts only an **input** of a **matmul** whose loop
    tiles an **output** dim, the case established above. On the REDUCTION-tiled ops
    (``matmul_k_tiling``, ``bmm_k_tiling``, ``bmm_3d2d_k_tiling``, ``ctsum``/``ctamax``/
    ``ctamin``) ``loop_factor > 1`` sits on the output accumulator and the accumulate
    op's reads; a matmul input that walks K has factor 1. Charging those factors made
    ``matmul_k`` 7.9 -> 32.4 % and ``bmm_3d2d`` 18.0 -> 38.8 %.

    LIVE: the extractor gives an output-tiled matmul's B ``loop_factor = L``
    (``cost_features._committed_access``, from ``loop_facts.access_transfers``, in a
    committed loop; ``_candidate_loop_factor`` under a candidate tiling), so ``R``
    already holds all ``L`` passes; ``predict_ops`` moves this excess out of ``R``
    into the fitted term.

    It never exceeds what ``R`` holds for the arg:

    * a per-core replica operand has no repeats here: ``_replicated_operand_reads``
      already moves all its loads out of ``R``;
    * a graph input read by several ops counts the repeats of the use
      ``_fused_hbm_bytes`` keeps, capped at what is left after another reader's
      replica loads. Internal buffers are summed per read, as there.
    """
    extra = 0  # int: sympy Integer sizes stay whole
    kept: dict = {}  # graph input -> (bytes R keeps, their repeats)
    replicas: dict = {}  # graph input -> its replica bytes (dedup as there)
    for o in ops:
        for a in o.args:
            if a.role != "input":
                continue
            repeats = _arg_loop_repeat_bytes(o, a)
            if not a.is_graph_boundary:
                extra += repeats
                continue
            b = a.hbm_elems() * o.dtype_bytes
            kept[a.name] = (
                _larger_use(kept[a.name], (b, repeats))
                if a.name in kept
                else (b, repeats)
            )
            rep = a.replicated_hbm_elems() * o.dtype_bytes
            if not (isinstance(rep, int) and rep == 0):
                replicas[a.name] = (
                    _lazy_max(replicas[a.name], rep) if a.name in replicas else rep
                )
    for name, (b, repeats) in kept.items():
        if name in replicas:
            repeats = _lazy_min(repeats, _lazy_max(0, b - replicas[name]))
        extra += repeats
    return extra


def _larger_use(kept, new):
    """``(bytes, repeats)`` of the use ``_fused_hbm_bytes``'s ``max`` keeps. Equal
    uses keep the larger repeats, so op order does not matter; over solver symbols
    the choice is a ``Piecewise`` on the same comparisons. Nothing here compares
    symbolic values eagerly: undecided orders stay unevaluated ``Max``/``Piecewise``."""
    (b_kept, r_kept), (b_new, r_new) = kept, new
    if isinstance(b_kept, sympy.Basic) or isinstance(b_new, sympy.Basic):
        if sympy.expand(b_new - b_kept) == 0:
            return b_kept, _lazy_max(r_kept, r_new)
        larger = sympy.StrictGreaterThan(b_new, b_kept)
        if larger == sympy.true:
            return new
        if larger == sympy.false and sympy.Eq(b_new, b_kept) == sympy.false:
            return kept
        return _lazy_max(b_kept, b_new), sympy.Piecewise(
            (r_new, larger),
            (_lazy_max(r_kept, r_new), sympy.Eq(b_new, b_kept)),
            (r_kept, True),
        )
    if b_new == b_kept:
        return b_kept, _lazy_max(r_kept, r_new)
    return new if b_new > b_kept else kept


def _arg_loop_repeat_bytes(o, a):
    """One read's repeats: an HBM, non-replica input of an output-tiled matmul.

    ``loop_factor`` is ``cost_features._committed_access`` (from
    ``loop_facts.access_transfers``) in a committed loop and
    ``cost_features._candidate_loop_factor`` under a candidate tiling."""
    if not getattr(o, "is_matmul", False):
        return 0
    lf = getattr(a, "loop_factor", 1) or 1
    # `!= 1`, not `> 1`: under a candidate tiling `lf` may be a tile-count symbol,
    # whose comparison cannot be decided.
    if lf == 1:
        return 0
    # `(1 - is_lx)` rather than `a.mem != "hbm"`: same value for a concrete bool, but
    # `mem` REJECTS a symbolic `is_lx` and this term is reached unconditionally, so the
    # co-optimizing path lost its whole cost objective on any output-tiled matmul
    # bundle (flash attention). Same idiom as `OpFeatures.read_bytes`, and linear in
    # the symbol.
    return _select(
        o.tiles_output_dim,
        a.elems * (lf - 1) * o.dtype_bytes * (1 - a.is_lx) * _shared_load_flag(a),
        0,
    )


def _shared_load_flag(a):
    """0 for a per-core replica operand, else 1 (``replicated_hbm_elems``' cases)."""
    if a.broadcast or a.replication == 1:
        return 1
    if isinstance(a.replication, sympy.Basic):
        return sympy.Piecewise((1, sympy.Eq(a.replication, 1)), (0, True))
    return 0


def _loop_reread_base_bytes(ops: list, p: "CostParams"):
    """Repeat bytes to move out of ``R`` when the fitted term prices them.

    ``R`` scales each arg by its ``loop_factor``, so it holds every pass. With
    ``loop_reread_scale`` set, the repeats leave ``R`` here and are charged once by
    the fitted term; at 0 (the scratchpad allocator) ``R`` keeps them.

    Non-matmul repeats (``_loop_repeated_read_excess_ns``) stay in ``R`` and add
    only an excess over peak. Matmul repeats leave ``R`` because
    ``loop_reread_scale`` was fitted as a full per-byte price, with the repeats
    kept out of ``R`` (the form before #3810).
    """
    if not p.loop_reread_scale:
        return 0
    extra = _loop_reread_bytes(ops)
    # Whole bytes, so the report prints ``R=75497472B``.
    if isinstance(extra, sympy.Integer) or (
        isinstance(extra, float) and extra.is_integer()
    ):
        return int(extra)
    return extra


def _per_op_read(o, p: "CostParams") -> tuple:
    """``(read bytes at the base rate, repeat bytes)`` for one op on the per-op
    effective-bandwidth path: its own read, less its own replica loads and its own
    loop-invariant repeats, which the fitted re-read term prices instead."""
    loop_o = _loop_reread_base_bytes([o], p)
    replica = sum(a.replicated_hbm_elems() for a in o.args if a.role == "input")
    return o.read_bytes() - replica * o.dtype_bytes - loop_o, loop_o


def _priced_reads(ops: list, p: "CostParams") -> tuple:
    """``(path, read bytes at the base rate, repeat bytes)`` as ``predict_ops`` prices
    them: ``"per-op"`` when a per-op effective bandwidth always applies (each op's own
    reads, a shared graph input read by each reader), else ``"bundle"`` (a shared graph
    input read once). Replica loads are excluded from the read on both. A residency-
    dependent override is reported as the bundle view."""
    if any(cond == sympy.true for o in ops for bw, cond in _eff_bw_cases(o, p) if bw):
        reads = [_per_op_read(o, p) for o in ops]
        return "per-op", sum(r for r, _ in reads), sum(loop for _, loop in reads)
    r, _ = _fused_hbm_bytes(ops)
    loop = _loop_reread_base_bytes(ops, p)
    return "bundle", r - _replicated_operand_reads(ops, p)[0] - loop, loop


def _explain_priced_reads(ops: list, p: "CostParams", bundle_loop_bytes) -> tuple:
    """``(label for the bundle R line, line naming the priced path or None, repeat
    bytes priced)`` for explain. On the per-op path the bundle R is labelled as the
    bundle view, the extra line gives the read and repeat bytes that path prices, and
    those repeats drive the loop_reread line; on the bundle path, the bundle's."""
    path, read, loop = _priced_reads(ops, p)
    if path == "per-op":
        line = (
            f"     priced on the per-op effective-BW path: R={read}B (read)"
            f"   loop_reread bytes={loop}B  (each op's own reads)"
        )
        return " (read, bundle view)", line, loop
    return " (read)", None, bundle_loop_bytes


def _loop_repeated_read_excess_ns(ops: list, p: "CostParams"):
    """Extra time for the repeated passes a loop makes over a fixed input.

    A non-matmul input with ``loop_factor = L > 1`` is re-entered at the same
    address every iteration -- in an SDPA scan, the output, max and sum carries.
    The base memory term already charges all ``L`` passes at the shared peak; when
    the input is not LX-resident, the ``L - 1`` repeats run at
    ``loop_reread_gbps`` instead, and only that excess is added. Matmul operands
    keep ``_loop_reread_bytes``, and broadcast operands load once.
    """
    rate, peak = p.loop_reread_gbps, p.bw_peak_gbps
    if rate <= 0 or rate >= peak:
        return 0.0
    per_byte = 1.0 / rate - 1.0 / peak
    total = 0.0
    for op in ops:
        if getattr(op, "is_matmul", False):
            continue
        for arg in op.args:
            lf = getattr(arg, "loop_factor", 1) or 1
            if arg.role != "input" or arg.broadcast:
                continue
            is_lx = int(arg.is_lx) if isinstance(arg.is_lx, bool) else arg.is_lx
            total += arg.elems * (lf - 1) * op.dtype_bytes * (1 - is_lx) * per_byte
    return total


def _is_broadcast_op(o) -> bool:
    """True for an op that streams a FULL HBM input AND a small BROADCAST operand (loaded
    once): copy (x+const), bcast, bcastcol, mulbcast. These run at ``bw_broadcast_gbps``,
    faster than a plain 1R:1W op. Excludes matmul/reduction and ``write`` (both operands
    broadcast -> no full input, and a different, super-linear regime)."""
    if getattr(o, "is_matmul", False) or o.is_reduction:
        return False
    ins = [a for a in o.args if a.role == "input" and a.mem == "hbm"]
    return any(a.broadcast for a in ins) and any(not a.broadcast for a in ins)


def _logical_rc(o):
    """(rows, cols) from the op's output logical [.., R, C], or None."""
    out = next(
        (
            a
            for a in o.args
            if a.role == "output" and a.mem == "hbm" and len(a.logical) >= 2
        ),
        None,
    )
    return (out.logical[-2], out.logical[-1]) if out else None


def _has_row_broadcast_operand(o) -> bool:
    """True if a HBM input is a ROW-broadcast operand ``b[1, C]`` (bcast/mulbcast). copy
    (scalar const) and bcastcol (``b[R, 1]``) do NOT qualify -- no wide COLS-growing operand."""
    return any(
        a.role == "input"
        and a.mem == "hbm"
        and a.broadcast
        and len(a.logical) >= 2
        and a.logical[-2] == 1
        and a.logical[-1] > 1
        for a in o.args
    )


def broadcast_bw(o, p):
    """Effective HBM BW for a broadcast-operand op. All four ops share one surface SHAPE
    (well-filled COLS/ROWS decline + a short-tensor V-valley whose min is at ROWS=COLS/64);
    the ROW-broadcast ops (bcast/mulbcast, b[1,C]) run a few GB/s faster than the scalar/
    column ops (copy/bcastcol), so each family has its own constants."""
    rc = _logical_rc(o)
    if rc is None:
        return p.bw_broadcast_gbps
    rows, cols = rc
    if cols <= 0 or rows <= 0:
        return p.bw_broadcast_gbps
    if _has_row_broadcast_operand(o):  # bcast / mulbcast
        sa, sb, sd = p.bcast_bw_a, p.bcast_bw_b, p.bcast_bw_d
        qa, qb, qc, qe = p.bcast_q_a, p.bcast_q_b, p.bcast_q_c, p.bcast_q_e
        vp, vf, vbl, vbr = (
            p.bcast_v_plateau,
            p.bcast_v_floor,
            p.bcast_v_bl,
            p.bcast_v_br,
        )
        s_lo, s_hi, q_hi = 100.0, 135.0, 140.0
    else:  # copy (scalar) / bcastcol (b[R,1])
        sa, sb, sd = p.cbc_bw_a, p.cbc_bw_b, p.cbc_bw_d
        qa, qb, qc, qe = p.cbc_q_a, p.cbc_q_b, p.cbc_q_c, p.cbc_q_e
        vp, vf, vbl, vbr = p.cbc_v_plateau, p.cbc_v_floor, p.cbc_v_bl, p.cbc_v_br
        s_lo, s_hi, q_hi = 95.0, 130.0, 120.0
    lr, lc = log2(rows), log2(cols)
    if rows >= p.bcast_bw_min_rows:  # well-filled: gentle decline with both dims
        return max(s_lo, min(s_hi, sa - sb * lc - sd * lr))
    if (
        cols <= p.bcast_v_cols_split
    ):  # short + narrow: only the V's rising side (a quadratic)
        return max(45.0, min(q_hi, qa + qb * lr + qc * lr * lr + qe * lc))
    dip = lc - 6.0  # short + wide: the full V-valley, minimum at ROWS = COLS/64
    return max(40.0, min(vp, vf + vbl * max(0.0, dip - lr) + vbr * max(0.0, lr - dip)))


# Per-op (a, b, d, floor) for the shared stick-plane-transport BW form (see CostParams).
_TX_PARAM_ATTRS = {
    "cat0": ("tx_cat0_a", "tx_cat0_b", "tx_cat0_d", "tx_cat0_floor_gbps"),
    "transpose_outer": (
        "tx_touter_a",
        "tx_touter_b",
        "tx_touter_d",
        "tx_touter_floor_gbps",
    ),
    "cat1": ("tx_cat1_a", "tx_cat1_b", "tx_cat1_d", "tx_cat1_floor_gbps"),
}


def _transport_kind(o) -> str:
    """Classify a stick-plane transport from its logical shapes. cat0 and transpose carry an
    ``hbm_pattern`` already; cat1 and transpose_outer do NOT (they ride the default), so they
    are detected here from the input->output logical reshape. Returns "" for anything else."""
    if getattr(o, "is_matmul", False) or o.is_reduction:
        return ""
    outs = [a for a in o.args if a.role == "output" and a.mem == "hbm" and a.logical]
    ins = [a for a in o.args if a.role == "input" and a.mem == "hbm" and a.logical]
    if not outs or not ins:
        return ""
    ol, il = outs[0].logical, ins[0].logical
    # transpose_outer: [R, M, C] -> [M, R, C] (rank-3 outer-dim swap; stick dim C kept).
    if (
        len(ol) == 3
        and len(il) == 3
        and ol[0] == il[1]
        and ol[1] == il[0]
        and ol[2] == il[2]
        and ol[0] > 1
        and ol[1] > 1
    ):
        return "transpose_outer"
    # cat1: a 2-D input [R, C] reused across k copies -> [R, k, C] (concat on the stick
    # axis).
    if (
        len(ol) == 3
        and len(il) == 2
        and ol[1] >= 2
        and ol[0] == il[0]
        and ol[2] == il[1]
    ):
        return "cat1"
    return ""


def _transport_rc(o, kind):
    """(rows R, cols C) for a stick-plane transport. C is always the stick dim (logical[-1]);
    R is the big non-stick dim -- logical[-2] EXCEPT cat1, whose output logical is [R, k, C]
    (the copy count k sits at [-2]), so R is the outer dim there."""
    outs = [
        a
        for a in o.args
        if a.role == "output" and a.mem == "hbm" and len(a.logical) >= 2
    ]
    if not outs:
        return None
    ol = outs[0].logical
    rows = ol[0] if kind == "cat1" else ol[-2]
    return rows, ol[-1]


def _transport_outer_m(o):
    """transpose_outer's swapped OUTER dim M: the output logical is [M, R, C] (from an input
    [R, M, C]), so M is logical[0]. It is the output's contiguous stick-run length on device
    ([R, sp, M, 64]). Returns None when the output is not rank-3."""
    for a in o.args:
        if a.role == "output" and a.mem == "hbm" and len(a.logical) == 3:
            return a.logical[0]
    return None


def transport_bw(o, p, kind):
    """Shared stick-plane-transport effective BW: clamp(a - b*log2(sp) - d*log2(R), floor,
    peak), sp = C/64. One form for cat0 / transpose_outer / cat1; per-op constants.

    ``transpose_outer`` additionally loses bandwidth when its swapped outer dim M drops below
    the M=8 the surface is fit at: M is the output's contiguous stick-run length, so M<8 means
    sub-1 KB writes. Charged after the clamp -- see ``tx_touter_m_penalty_gbps``."""
    a, b, d, fl = (getattr(p, n) for n in _TX_PARAM_ATTRS[kind])
    rc = _transport_rc(o, kind)
    if rc is None:
        return fl
    rows, cols = rc
    if rows <= 0 or cols <= 0:
        return fl
    sp = max(1.0, cols / 64.0)
    bw = a - b * log2(sp) - d * log2(max(2, rows))
    bw = min(p.bw_peak_gbps, max(fl, bw))
    if kind == "transpose_outer":
        m = _transport_outer_m(o)
        if m and m < p.tx_touter_m_ref:
            bw -= p.tx_touter_m_penalty_gbps * log2(p.tx_touter_m_ref / m)
            bw = max(p.tx_touter_m_floor_gbps, bw)
    return bw


def _reduction_rows(o):
    """ROWS of a reduction's input (governs its read rate), from the largest HBM input."""
    # An UNDECIDED `is_lx` counts as HBM. `a.mem` would reject it, and this is reached
    # unconditionally on the standalone-reduction branch, which the co-optimizing path
    # reaches with residency undecided (no effective-BW override applies). Picking
    # a row count cannot be scaled by `(1 - is_lx)` the way `_loop_reread_bytes`' bytes
    # can, and HBM is the baseline the rest of the model prices against, so this keeps
    # the governing rows non-zero rather than reporting no input at all.
    #
    # Not a *worst case*, though, and not a bias against any tiling: the pick is the
    # argmax over `elems`, not over rows, so admitting an undecided arg lowers the rows
    # as readily as it raises them -- and `logical` is decision-independent, so whatever
    # it returns scales this op's memory term by a constant that no residency or
    # division move can change.
    ins = [
        a
        for a in o.args
        if a.role == "input"
        and (_is_sym(a.is_lx) or not a.is_lx)
        and len(a.logical) >= 2
    ]
    # A candidate tiling makes an undecided arg's `elems` symbolic (per-tile when
    # LX-resident); rank it by its full extent, the device-dims product it has as
    # HBM, since sympy expressions do not order.
    return (
        max(
            ins,
            key=lambda a: math.prod(a.dims) if _is_sym(a.elems) and a.dims else a.elems,
        ).logical[-2]
        if ins
        else 0
    )


def reduction_read_bw(rows, p):
    """Row-reduction read rate: peak at small ROWS, falling+saturating as ROWS grows."""
    return min(
        p.bw_peak_gbps,
        p.red_read_bw_floor_gbps
        + p.red_read_bw_amp_gbps * math.exp(-rows / p.red_read_bw_scale_rows),
    )


def _reduction_bw_cores_factor(cores, p):
    """g(cores)=BW(cores)/BW(32): the fraction of full-bus reduction bandwidth realized
    with `cores` active cores. Piecewise-linear in log2(cores) over the measured anchor
    table; 1.0 at cores>=32 (or unknown) so the cores=32 gold path is unchanged."""
    g = p.red_bw_cores_g
    if isinstance(cores, sympy.Basic):
        # TODO: make symbolic
        return 1.0
    if cores is None or cores >= 32:
        return 1.0
    if cores <= 1:
        return g[1]
    ks = sorted(g)
    lc = log2(cores)
    for a, b in zip(ks, ks[1:]):
        if a <= cores <= b:
            la, lb = log2(a), log2(b)
            return g[a] + (g[b] - g[a]) * (lc - la) / (lb - la)
    return 1.0


def _fused_reduction_compute_ns(ops: list, p: CostParams) -> float | sympy.Expr:
    """Per-core element-throughput cost for a dependent fused reduction.

    A softmax-like bundle may keep every score-sized intermediate in LX, but its
    reduction pipeline still processes the full padded device-layout input on each
    owning core.  Only reductions of values produced inside the bundle participate:
    independent reductions of a graph input are already covered by the calibrated
    HBM path and are not the dependent pipeline this term was measured on.
    The largest such reduction governs the fused pipeline. ``cores`` may be the
    product of symbolic work-division factors; the solver lowers their reciprocal
    directly, keeping this hardware model independent of candidate enumeration.
    """
    costs = []
    for op in ops:
        if not op.is_reduction or op.is_matmul:
            continue
        internal_inputs = [
            arg for arg in op.args if arg.role == "input" and not arg.is_graph_boundary
        ]
        if not internal_inputs:
            continue
        input_elems = max(
            [arg.elems * arg.loop_factor for arg in internal_inputs],
            default=op.out_elems,
        )
        costs.append(input_elems / op.cores / p.fused_reduction_elems_per_core_ns)
    if not costs:
        return 0.0
    # work_division.max does not yet accept a single numeric scalar.
    return costs[0] if len(costs) == 1 else max(*costs)


def _pointwise_compute_ns(ops: list, p: CostParams) -> float | sympy.Expr:
    """Compute time (ns) of the bundle's compute-bound pointwise ops: each one's
    output elements, with the padding an uneven tiling computes (``out_pad``),
    at ``CostParams.pointwise_core_ns_per_elem`` over its cores.
    The ops of a bundle run one after another, so their times add. ``cores`` may
    be symbolic, as in :func:`_fused_reduction_compute_ns`."""
    rates = p.pointwise_core_ns_per_elem
    total: float | sympy.Expr = 0.0
    for op in ops:
        rate = rates.get(getattr(op, "compute_op", ""))
        if rate:
            total = total + op.out_elems * op.out_pad * rate / op.cores
    return total


def _matmul_axes_for_split_cost(o) -> tuple | None:
    """Recover the ``(B,b),(M,m),(N,n),(K,k)`` axis pairs, the ``shared_weight`` flag,
    and the cores actually used -- everything ``work_division._matmul_execution_cost``
    needs -- from one matmul :class:`OpFeatures` record.

    Returns ``None`` when matmul_a_bytes and matmul_b_bytes are not given
    """
    m_split = max(1, o.matmul_m_split)
    n_split = max(1, o.matmul_n_split)
    k_split = max(1, o.reduction_cores)
    M = o.matmul_rows_per_core * m_split
    N = o.matmul_cols_per_core * n_split
    if o.matmul_a_bytes:
        K = o.matmul_a_bytes / (M * o.dtype_bytes)
    elif o.matmul_b_bytes:
        K = o.matmul_b_bytes / (N * o.dtype_bytes)
    else:
        return None
    B_total = max(1.0, o.out_elems / (M * N))
    b_split = o.cores // (m_split * n_split * k_split)
    # Treat one batch as shared-weight, including 2D projections without a
    # broadcast tag. For multiple batches, use the existing input tag. This
    # feature-level rule is not the standalone chooser's dependency-based test.
    shared_weight = round(B_total) == 1 or any(
        a.role == "input" and a.broadcast for a in o.args
    )
    return (
        (round(B_total), b_split),
        (round(M), m_split),
        (round(N), n_split),
        (round(K), k_split),
        shared_weight,
    )


def _matmul_passes(o, K):
    """How many times ``o`` runs the matmul its reconstructed axes describe.

    ``_matmul_axes_for_split_cost`` describes one pass over the output buffer:
    ``B * M * N`` is ``out_elems`` and ``K`` is the reduction extent of one trip.
    ``matmul_macs`` is the work of the whole loop nest: the extractor scales one
    pass, ``out_elems * K``, by the write's own loop factor. Their ratio is the
    number of passes:

    * a single-pass matmul, or a loop that walks its output buffer once (an
      output-tiled loop, or a stacked ``[E, T, N]`` buffer whose slice ``u0`` each
      trip writes): 1. The trips are already inside ``B * M * N``, so they are
      not counted again;
    * a body matmul re-writing one buffer every trip (one expert's projection,
      one KV page of attention): the trip count;
    * a reduction-tiled loop, which revisits the same output with each K slice:
      the trip count;
    * a nest: the product of what each level does.

    A record without a MAC count, or with a one-pass count (written before the
    extractor scaled it), gives 1: its previous price.
    """
    one_pass = o.out_elems * K
    if o.matmul_macs == 0 or one_pass == 0:
        return 1
    return o.matmul_macs / one_pass


def _matmul_ns_upstream(ops: list, p: CostParams) -> float:
    """Compute-side (ns) of a bundle containing a matmul, using the UPSTREAM
    (``CostParams.use_bundled_cost_model=False``) matmul model.

    HBM traffic is EXCLUDED (``include_hbm=False``) and left to ``predict_ops``' shared
    memory term, exactly as for ``_matmul_ns_bundled`` -- the two terms count the same
    operand/output bytes, so charging both double-counts memory (and the split-cost
    version is blind to LX residency, which is what the co-optimizing planner steers).
    Standalone chooser preferences are also excluded: a preference for using more
    cores must not become an additive latency on every matmul in the graph.

    The estimate is for one pass over the output buffer and is charged once per
    pass of the loop (``_matmul_passes``), never multiplied by the trip count
    directly: a stacked output already spans the trips.
    """
    total_us = 0.0
    for o in ops:
        if not getattr(o, "is_matmul", False):
            continue
        axes = _matmul_axes_for_split_cost(o)
        if axes is None:
            raise RuntimeError(
                f"matmul op {o.name!r} has unresolvable axes (missing "
                "matmul_a_bytes/matmul_b_bytes) -- the UPSTREAM matmul cost model "
                "cannot price it"
            )
        b_axis, m_axis, n_axis, k_axis, shared_weight = axes
        us = _matmul_execution_cost(
            b_axis,
            m_axis,
            n_axis,
            k_axis,
            config.sencores,
            shared_weight=shared_weight,
            include_hbm=False,
        )
        if isinf(us):
            cores_used = b_axis[1] * m_axis[1] * n_axis[1] * k_axis[1]
            raise RuntimeError(
                f"matmul op {o.name!r} has an infeasible core split "
                f"(b_axis={b_axis}, m_axis={m_axis}, n_axis={n_axis}, "
                f"k_axis={k_axis}, cores_used={cores_used})"
            )
        total_us += us * _matmul_passes(o, k_axis[0])
    return total_us * 1000.0 + _matmul_batch_split_ns(ops, p)  # us -> ns


def _matmul_batch_split_ns(ops: list, p: CostParams):
    """Time a batched matmul pays for splitting batch dims instead of M rows.

    At a fixed core count, a division that splits a true BMM's batch dims (SDPA
    KV heads and GQA groups) instead of its M rows ran slower on device, by
    ``mm_batch_split_ns_per_step`` per log2 step, per invocation (``loop_trip``).
    The charged steps are the M split forgone,
    ``min(log2(batch split), max(0, log2(M_max / M split)))`` with ``M_max`` the
    split that leaves ``mm_batch_split_min_m_rows`` rows per core. Without this
    term the co-optimizer priced those divisions equally and CP-SAT returned
    either from run to run. A matmul without batch dims pays nothing.
    """
    rate = p.mm_batch_split_ns_per_step
    if rate <= 0:
        return 0.0
    total = 0.0
    for o in ops:
        if not getattr(o, "is_matmul", False):
            continue
        axes = _matmul_axes_for_split_cost(o)
        if axes is None:
            continue
        (batch, batch_split), (m_extent, m_split), *_ = axes
        batch = sympy.sympify(batch)
        if not batch.is_Integer or batch <= 1:
            continue
        m_max = max(1, int(m_extent) // max(1, p.mm_batch_split_min_m_rows))
        if m_max <= 1:
            continue
        trip = max(1, getattr(o, "loop_trip", 1) or 1)

        def log2(value):
            if isinstance(value, sympy.Basic) and value.free_symbols:
                return sympy.log(value) / math.log(2)
            return math.log2(max(1, int(value)))

        b_steps, m_steps = log2(batch_split), log2(m_split)
        forgone = math.log2(m_max) - m_steps
        if isinstance(b_steps, sympy.Basic) or isinstance(forgone, sympy.Basic):
            steps = sympy.Min(b_steps, sympy.Max(0, forgone))
        else:
            steps = min(b_steps, max(0.0, forgone))
        total += rate * trip * steps
    return total


def _matmul_ns_bundled(ops: list, p: CostParams) -> float:
    """Bundled matmul predicted device latency (ns)"" """
    # MATMUL compute = MACs/cores derated by pt_eff (PT-array fill).
    compute = 0.0
    for o in ops:
        if o.is_matmul:
            # A coarse-tiled matmul appears to underfill the array MORE per tile than a
            # standalone one, but the current data is too weak to fit -- so tiled
            # matmuls take pt_eff=1; standalone matmuls use the array-fill derate.
            pt_eff = underfill_eff(
                o.matmul_rows_per_core, p, p.underfill_target_passes_matmul
            )
            # A DEFAULT-LAYOUT bmm (both operands on the slow [0,1,2] tile order,
            # B>=gate) runs the array at the slow rate; every other matmul keeps the
            # plain peak.
            mac_peak = _matmul_mac_peak(o, p)
            per_peak = o.matmul_macs / o.cores / mac_peak
            compute += _select(o.tiles_output_dim, per_peak, per_peak / pt_eff)
    # SPLIT-SHAPE re-read: a large per-core output tile that is ALSO split many ways
    # re-reads operands beyond what the symmetric area spill counts. Two-sided:
    # splitting the LONGER output dim (knee 8) is penalized sooner/harder than the
    # SHORTER (knee 16). An INTERACTION of tile size and split; 0 for balanced splits
    # and small tiles.
    split_ns = 0.0
    for o in ops:
        if o.is_matmul:
            m_dev = o.matmul_rows_per_core * o.matmul_m_split
            n_dev = o.matmul_cols_per_core * o.matmul_n_split
            if isinstance(m_dev, sympy.Basic) or isinstance(n_dev, sympy.Basic):
                # TODO: make symbolic
                continue
            if m_dev >= n_dev:  # M is the longer output dim
                long_fan, short_fan = o.matmul_m_split, o.matmul_n_split
            else:
                long_fan, short_fan = o.matmul_n_split, o.matmul_m_split
            area_exc = max(
                0.0, o.matmul_rows_per_core * o.matmul_cols_per_core - p.mm_split_area0
            )
            split_us = area_exc * (
                p.mm_split_reread_us_per_elem
                * max(0.0, log2(long_fan) - log2(p.mm_split_long_knee))
                + p.mm_split_short_us_per_elem
                * max(0.0, log2(short_fan) - log2(p.mm_split_short_knee))
            )
            split_ns += split_us * 1000.0  # us -> ns
    return compute + split_ns


def _lazy_max(a, b):
    """``max`` counterpart of :func:`_lazy_min`: unevaluated ``sympy.Max`` over solver
    symbols, so no comparison is attempted; plain ``max`` for numbers."""
    if isinstance(a, sympy.Basic) or isinstance(b, sympy.Basic):
        if getattr(a, "free_symbols", None) or getattr(b, "free_symbols", None):
            return sympy.Max(a, b, evaluate=False)
        return sympy.Max(a, b)
    return max(a, b)


def _lazy_min(r, w):
    """``min`` of two bundle-level terms, built unevaluated when symbolic.

    Under co-optimization the turnaround overlap ``min(R, W)`` and the
    compute/memory overlap ``min(compute, mem)`` combine large sums over the
    residency and split symbols, and an evaluated ``sympy.Min`` first asks the
    assumptions system whether one side dominates the other
    (``_find_localzeros``): 13.9 s per site on a 304-op graph. Every consumer
    of the objective (the CP-SAT table lowering, ``lambdify``, ``evalf``) handles the
    unevaluated node; numeric inputs take the plain ``min``.
    """
    if isinstance(r, sympy.Basic) or isinstance(w, sympy.Basic):
        if getattr(r, "free_symbols", None) or getattr(w, "free_symbols", None):
            return sympy.Min(r, w, evaluate=False)
        return sympy.Min(r, w)
    return min(r, w)


def _peak_mem_ns(r, w, p: CostParams):
    """HBM time for ``r`` read and ``w`` written bytes at the peak rate, plus
    the read/write turnaround."""
    return (r + w) / p.bw_peak_gbps + p.rw_turnaround_ns_per_byte * _lazy_min(r, w)


def _store_core_excess_ns(ops: list, p: "CostParams"):
    """Extra write time when the writing cores cannot saturate the shared bus.

    The base model already charges W/peak. Add only W/min(peak, cores*rate)
    minus that charge.
    """
    rate, peak = p.store_gbps_per_core, p.bw_peak_gbps
    if rate <= 0:
        return 0.0

    def per_byte(cores):
        return max(0.0, 1.0 / (cores * rate) - 1.0 / peak)

    total = 0.0
    for op in ops:
        if not op.is_indirect_store or op.is_matmul:
            continue
        total += op.write_bytes() * per_byte(op.cores)
    return total


def _transport_rate_cores(rates: dict, cores: int, compute_read: bool):
    """Calibrated core count whose ns/request applies to ``cores``, else None.

    A copy is priced only at a calibrated count. A read that feeds arithmetic
    may run on any count; its requests sustain the rate of the largest
    calibrated count not above it (22 cores stream like 16, 11 like 8), so
    splitting the stick axis is never free just because the count is odd.

    The extension to uncalibrated counts is an assumption, not a measurement: the
    calibration visited only the counts in ``rates``, and the rate of a count between
    two of them is taken to be the lower one's. It may over- or under-state a real
    stream at such a count; a measurement at those counts would replace it.
    """
    if cores in rates:
        return cores
    if not compute_read:
        return None
    below = [c for c in rates if c <= cores]
    return max(below) if below else None


def _dma_request_law_available(
    p: "CostParams", dtype_bytes, run_bytes, tile_elems, cores, compute_read
) -> bool:
    """Whether the request law is calibrated for one read of this geometry: fp16,
    a proven run and footprint, and a calibrated rate at a concrete core count.
    Shared by every read the law prices, so all of them decline the same way."""
    rates = p.transport_dma_ns_per_request
    if (
        not rates
        or p.transport_dma_word_bytes <= 0
        or p.transport_dma_max_burst_words <= 0
        or dtype_bytes != 2
        or run_bytes is None
        or run_bytes == 0
        or tile_elems is None
        or tile_elems <= 0
    ):
        return False
    if not _is_sym(cores):
        key = _transport_rate_cores(rates, cores, compute_read)
        if key is None or rates[key] <= 0:
            return False
    return True


def transport_dma_cost_available(op: OpFeatures, p: "CostParams") -> bool:
    """Whether transport geometry and calibration support this cost term.

    A supported long-burst read can have zero excess over the byte charge;
    zero cost must not be confused with unavailable pricing. Symbolic core
    counts are priced piecewise; callers expanding a candidate menu must also
    check each concrete candidate against the calibrated core counts.

    One-input, one-output ops only. A matmul's operand reads are priced by the
    same law in ``_loop_operand_request_excess``, never here: the transport fields
    stay None for matmuls, so this answer and the direct-read decisions that
    depend on it are unchanged by that term.
    """
    if p.restickify_core_gbps <= 0 or not _dma_request_law_available(
        p,
        op.dtype_bytes,
        op.transport_read_run_bytes,
        op.transport_tile_elems,
        op.cores,
        op.transport_compute_read,
    ):
        return False
    return (
        sum(a.role == "input" for a in op.args) == 1
        and sum(a.role == "output" for a in op.args) == 1
    )


def _dma_request_excess_ns(
    payload,
    run_bytes,
    cores,
    compute_read,
    p: "CostParams",
    *,
    byte_time,
    with_transpose=False,
):
    """One invocation's DMA request time beyond ``byte_time`` (the request law).

    ``payload`` bytes are read in runs of ``run_bytes`` (a run ends at the innermost
    split, so it may be a Piecewise of splits); each run is one request, floored at
    one maximum burst and capped at one word. Requests issue at the calibrated
    ns/request of ``cores`` (a compute read takes the largest calibrated count at or
    below its own, ``_transport_rate_cores``). ``with_transpose`` adds the stick-axis
    swap's per-core ceiling. Shared by every caller; there is one copy of the law.
    """
    rates = p.transport_dma_ns_per_request
    # Fold the payload INTO each branch before Min/Max integerization. A
    # requests/byte intermediate would round sub-unit densities to zero in
    # CP-SAT, silently erasing the split preference. No decision-dependent
    # denominator remains: each run branch becomes payload*split/extent.
    raw_requests = _piecewise_fold(payload / run_bytes)
    min_requests = math.ceil(
        payload / (p.transport_dma_word_bytes * p.transport_dma_max_burst_words)
    )
    max_requests = math.ceil(payload / p.transport_dma_word_bytes)

    def at_most(requests, limit):
        # Each affine run branch is a static coefficient times one split.
        # Tighten the comparison to an integer split bound before CP-SAT.
        coefficient, split = requests.as_coeff_Mul()
        if split.is_Symbol and coefficient > 0:
            return sympy.Le(split, sympy.floor(limit / coefficient))
        return sympy.Le(requests, limit)

    # payload is concrete here (the bounds above are integers), so the terms
    # that do not depend on a run branch's request count are plain float
    # arithmetic, computed once per calibrated count rather than once per
    # branch, with the builtin max (this module's max dispatches on sympy
    # operands). A compute read takes the rate of the largest calibrated count
    # at or below its own; test the counts from the top so the first hit wins.
    byte_time = float(byte_time)
    tiers = []
    for count, ns in sorted(rates.items(), reverse=compute_read):
        if ns <= 0:
            continue
        floor = builtins.max(
            0.0,
            float(payload) / (count * p.restickify_core_gbps) - 2 * byte_time
            if with_transpose
            else 0.0,
            min_requests * ns - byte_time,
        )
        cap = builtins.max(floor, max_requests * ns - byte_time)
        threshold = math.floor((floor + byte_time) / ns)
        at_count = _ge(cores, count) if compute_read else _eq(cores, count)
        tiers.append((ns, floor, cap, threshold, at_count))

    def for_run(requests):
        concrete = not _is_sym(requests)
        if concrete:
            requests = float(requests)
        branches = []
        for ns, floor, cap, threshold, at_count in tiers:
            if floor == cap:
                value = floor
            elif concrete:
                if requests <= threshold:
                    value = floor
                elif requests <= max_requests:
                    value = requests * ns - byte_time
                else:
                    value = cap
            else:
                value = piecewise(
                    (floor, at_most(requests, threshold)),
                    (requests * ns - byte_time, at_most(requests, max_requests)),
                    (cap, True),
                )
            branches.append((value, at_count))
        return piecewise(*branches, (0, True))

    # Price each physical run branch separately. This avoids a reciprocal
    # of a decision, conditional comparisons of conditional expressions, and
    # nested fixed-point time Max nodes. Values remain in ns throughout.
    if isinstance(raw_requests, sympy.Piecewise):
        return sympy.Piecewise(
            *((for_run(value), condition) for value, condition in raw_requests.args)
        )
    return for_run(raw_requests)


def _transport_dma_excess_ns(ops: list, p: "CostParams"):
    """Transport request/transpose time exceeding the existing byte charge.

    A source run ends at the innermost split (or a physical stride gap). Splitting
    it creates more DMA requests even at equal payload and total core count.
    Per invocation: max(payload/core_rate, write/BW + max(read/BW, requests*ns)).
    Only the excess over 2*payload/BW is added, after bundle compute overlap:
    restickify's PT path and its dependent consumer cannot run simultaneously.
    Repetition scales actual work; it does not trigger a different cost law.
    A plain copy or an HBM->LX stage pays only the source-request excess, not
    the transpose ceiling. Fully local inputs never issue off-chip requests.
    """
    total = 0.0
    for op in ops:
        if not transport_dma_cost_available(op, p):
            continue
        inputs = [a for a in op.args if a.role == "input"]
        outputs = [a for a in op.args if a.role == "output"]
        payload = op.transport_tile_elems * op.dtype_bytes
        is_swap = op.hbm_pattern == "restickify"
        byte_time = payload / (p.bw_restickify_gbps if is_swap else p.bw_peak_gbps)

        def for_geometry(with_transpose):
            return _dma_request_excess_ns(
                payload,
                op.transport_read_run_bytes,
                op.cores,
                op.transport_compute_read,
                p,
                byte_time=byte_time,
                with_transpose=with_transpose,
            )

        read_excess = for_geometry(False)
        if is_swap:
            out_lx = (
                int(outputs[0].is_lx)
                if isinstance(outputs[0].is_lx, bool)
                else outputs[0].is_lx
            )
            excess = (1 - out_lx) * for_geometry(True) + out_lx * read_excess
        else:
            excess = read_excess
        # An HBM->LX staging copy still issues these reads. Resident INPUTS are
        # local, including graph inputs served by a separately charged clone-in.
        total += (1 - inputs[0].is_lx) * op.loop_trip * excess
    return total


def operand_request_cost_available(
    op: OpFeatures, arg: ArgTraffic, p: "CostParams"
) -> bool:
    """Whether the request law prices this matmul input: an input of a LOOPED
    matmul (``loop_trip > 1``) whose read geometry the extractor proved, at a
    calibration the law covers. A single-pass matmul is never priced here, so this
    term is disjoint from any single-pass delivery estimate. Unknown geometry
    declines (the read keeps its previous price); it is never priced as zero, nor
    is a symbolic trip count (a candidate tiling) taken as looped."""
    return (
        op.is_matmul
        and not _is_sym(op.loop_trip)
        and op.loop_trip > 1
        and arg.role == "input"
        and _dma_request_law_available(
            p,
            op.dtype_bytes,
            arg.read_run_bytes,
            arg.read_tile_elems,
            op.cores,
            True,
        )
    )


def _loop_operand_request_excess(ops: list, p: "CostParams"):
    """DMA request time of looped matmul operand reads, beyond what the loop-delivery
    estimate already charges for the same reads.

    A matmul operand read from HBM is a compute read, priced by the existing request
    law (``_dma_request_excess_ns``) exactly as any other: requests = per-trip
    footprint / per-core contiguous run, at the calibrated rate of the largest
    calibrated count at or below the op's cores, floored and capped by the law's
    burst bounds, times the loop trips, times ``(1 - is_lx)``. Each HBM input is
    priced on its own. The excess is nonzero only where a core's run is short
    (under ``ns * bw_peak`` bytes: about 1.1 KB at 4-16 cores, 0.56 KB at 32), as when
    a column split leaves each core one stick per row of an expert bank.

    The loop-delivery estimate (``_partitioned_operand_read_excess``, E_part) and the
    request law (E_req) both charge the time to move the same bytes beyond the same
    ``bytes / peak`` base. The delivery takes as long as the slower of the two, so a
    read's composed excess is ``max(E_part, E_req)``, never their sum. Reads are
    aggregated by ownership with ``_owned_total``, the same function that builds
    E_part's total: a graph input read by several ops of the bundle is one load,
    charged once at the maximum of its uses' composed excesses. This returns only
    the part E_part does not already charge, ``owned(max(E_part, E_req)) -
    owned(E_part)``, which is never negative.

    Scope: looped matmuls only (``operand_request_cost_available``). Where the
    report extracts without the legal menu, E_part is omitted and this is E_req.
    Uses only existing calibrated parameters; adds no constant.
    """
    # _partitioned_operand_terms yields the original ArgTraffic objects, retained
    # by ops. Both passes therefore use the same live identities within this call.
    part = {id(arg): excess for arg, excess in _partitioned_operand_terms(ops, p)}
    requests = {}
    for op in ops:
        for arg in op.args:
            if not operand_request_cost_available(op, arg, p):
                continue
            payload = arg.read_tile_elems * op.dtype_bytes
            excess = _dma_request_excess_ns(
                payload,
                arg.read_run_bytes,
                op.cores,
                True,
                p,
                byte_time=payload / p.bw_peak_gbps,
            )
            requests[id(arg)] = (1 - arg.is_lx) * op.loop_trip * excess
    if not requests:
        return 0.0
    return _composed_delivery_excess(
        [
            (arg, part.get(id(arg), 0), requests.get(id(arg), 0))
            for op in ops
            for arg in op.args
            if id(arg) in part or id(arg) in requests
        ]
    )


def _composed_delivery_excess(reads) -> float:
    """Add ``owned(max(delivery, requests)) - owned(delivery)``.

    Aggregate each side before subtracting so a shared input has one owner.
    The cost-model documentation gives a two-reader worked example.
    """
    composed = _owned_total((arg, max(part, request)) for arg, part, request in reads)
    return composed - _owned_total((arg, part) for arg, part, _ in reads)


def _read_burst_excess_ns(ops: list, p: "CostParams"):
    """DMA request time of short-burst HBM reads beyond their byte charge.

    An HBM->LX read is issued in bursts of up to ``transport_dma_max_burst_words``
    sticks, each ending at the core's contiguous run (``read_run_bytes``): a
    split on an inner axis or a stride gap shortens it. Burst 32 reaches the
    shared byte rate; burst 1 issues one request per stick. Priced by the
    transport request law (``_dma_request_excess_ns``) as a compute read, which
    charges only the time by which requests exceed the byte charge. A core
    count the table was not calibrated at (3, 6, 12, 24 cores of a 12-head
    split) takes the rate of the largest calibrated count below it
    (``_transport_rate_cores``): pricing those counts at zero made them the
    cheapest short-burst reads, and gpt2's decode P@V took a 12-way head split
    (one stick per run) that runs 40 us against 14 us on device. Transport ops
    keep ``_transport_dma_excess_ns``; replicated per-core loads keep
    ``_replicated_operand_reads``. Proven looped-matmul geometry uses
    ``_loop_operand_request_excess`` instead, which composes requests with
    delivery and counts shared inputs once. An unproven run adds nothing.
    """
    return sum(price for _, price in _read_burst_terms(ops, p))


def _read_burst_terms(ops: list, p: "CostParams"):
    """Per-read burst charges, including residency and loop factor."""
    for op in ops:
        if transport_dma_cost_available(op, p):
            continue
        for arg in op.args:
            excess = _read_burst_arg_excess(op, arg, p)
            if excess is None:
                continue
            is_lx = arg.is_lx
            lf = getattr(arg, "loop_factor", 1) or 1
            yield arg, (1 - is_lx) * lf * excess


def _read_burst_arg_excess(op, arg, p: "CostParams"):
    """``_read_burst_excess_ns`` of one input read of ``op`` while it is in
    HBM, before residency and loop factor; None when the read is not priced."""
    rates = p.transport_dma_ns_per_request
    if (
        not rates
        or p.transport_dma_word_bytes <= 0
        or p.transport_dma_max_burst_words <= 0
    ):
        return None
    # The loop-request path already composes this read's request cost with its
    # delivery estimate and de-duplicates shared inputs.
    if operand_request_cost_available(op, arg, p):
        return None
    run = getattr(arg, "read_run_bytes", None)
    if arg.role != "input" or run is None:
        return None
    replication = sympy.sympify(arg.replication)
    if not arg.broadcast and replication.is_number and replication != 1:
        return None
    payload = arg.elems * op.dtype_bytes
    # Charged only while the arg is in HBM, where a candidate-tiled arg
    # keeps its full extent rather than its per-tile LX size.
    if _is_sym(arg.is_lx):
        payload = sympy.sympify(payload).xreplace({arg.is_lx: 0})
    if payload <= 0:
        return None
    excess = _dma_request_excess_ns(
        payload, run, op.cores, True, p, byte_time=payload / p.bw_peak_gbps
    )
    if not arg.broadcast and replication != 1:
        # The solver can choose an unreplicated read. Charge its bursts
        # just as the concrete model does; only replicated per-core
        # loads are already covered by _replicated_operand_reads.
        excess = piecewise((excess, _eq(replication, 1)), (0, True))
    return excess


_TOPK_OPS = frozenset({"topkvalue", "topkindex"})


def _topk_outer_bw_cases(o, p: CostParams) -> list[tuple] | None:
    """``(rate, condition)`` cases of ``CostParams.bw_topk_outer_gbps`` over ``o``'s
    core count, for a reduce_outer topk; None for any other op, or when the table
    is empty. Ordered from the most cores down, each condition a lower bound on
    the cores, the last one True: read in order, as ``_cases_piecewise`` does. A
    decided core count is one case."""
    rates = p.bw_topk_outer_gbps
    if (
        not rates
        or getattr(o, "hbm_pattern", "") != "reduce_outer"
        or o.name not in _TOPK_OPS
    ):
        return None
    steps = sorted(rates.items(), reverse=True)
    if not _is_sym(o.cores):
        rate = next((r for least, r in steps if o.cores >= least), steps[-1][1])
        return [(rate, sympy.true)]
    cases = [(rate, sympy.Ge(o.cores, least)) for least, rate in steps[:-1]]
    return cases + [(steps[-1][1], sympy.true)]


def _has_symbolic_shape(o) -> bool:
    """True if any arg's logical shape holds a dynamic-shape size (a free symbol)."""
    return any(_is_sym(*a.logical) for a in o.args if a.logical)


def _eff_bw(o, p: CostParams):
    """``o``'s per-op effective-BW override, or None for the default turnaround
    model. Every arg's ``is_lx`` must be decided (see :func:`_eff_bw_cases`)."""
    pat = getattr(o, "hbm_pattern", "")
    if pat == "restickify":  # transpose
        return p.bw_restickify_gbps
    if pat == "reduce_outer":  # sumcol; _eff_bw_cases takes a topk before this
        return p.bw_reduce_outer_gbps
    # The broadcast and stick-plane-transport surfaces are fitted over concrete
    # logical shapes and compare them (``rows >= ...``, ``ol[0] > 1``). A dynamic
    # shape's size is not a solver variable, so, as ``coarse_underfill_eff`` does for
    # a symbolic width, such an op stays on the default model instead of raising --
    # which would drop the cost objective for the whole graph.
    if _has_symbolic_shape(o):
        return None
    if pat == "stick_scatter":  # cat0: strided stick-plane gather (tagged)
        return transport_bw(o, p, "cat0")
    if _is_broadcast_op(o):
        return broadcast_bw(o, p)
    kind = _transport_kind(
        o
    )  # cat1 / transpose_outer -- untagged, detected structurally
    if kind:
        return transport_bw(o, p, kind)
    return None


# Past this many undecided residencies on one op, :func:`_eff_bw_cases` gives up on
# enumerating them and leaves the op on the default model.
_EFF_BW_MAX_UNDECIDED = 8


def _eff_bw_cases(o, p: CostParams) -> list[tuple]:
    """:func:`_eff_bw` as ``(bw or None, condition)`` cases over ``o``'s undecided
    residencies, the conditions disjoint and covering every 0/1 assignment.

    The override reads residency only to ask which args are in HBM (``a.mem``), so it
    is evaluated at each assignment of the undecided ``is_lx`` values, and the
    assignments that agree are merged into one minimized condition. A decided op, or
    a tagged pattern whose rate ignores residency, is one case with condition True.
    """
    pat = getattr(o, "hbm_pattern", "")
    if pat == "restickify" or pat == "reduce_outer":
        return _topk_outer_bw_cases(o, p) or [(_eff_bw(o, p), sympy.true)]
    undecided = list(dict.fromkeys(a.is_lx for a in o.args if _is_sym(a.is_lx)))
    if not undecided:
        decided = [
            dataclasses.replace(a, is_lx=bool(a.is_lx))
            if isinstance(a.is_lx, sympy.Basic)
            else a
            for a in o.args
        ]
        return [(_eff_bw(dataclasses.replace(o, args=decided), p), sympy.true)]
    if len(undecided) > _EFF_BW_MAX_UNDECIDED:
        return [(None, sympy.true)]
    groups: dict = {}
    for bits in itertools.product((0, 1), repeat=len(undecided)):
        value = dict(zip(undecided, bits))
        args = [
            dataclasses.replace(
                a,
                is_lx=bool(value[a.is_lx]) if _is_sym(a.is_lx) else bool(a.is_lx),
            )
            for a in o.args
        ]
        groups.setdefault(_eff_bw(dataclasses.replace(o, args=args), p), []).append(
            list(bits)
        )
    if len(groups) == 1:
        return [(next(iter(groups)), sympy.true)]
    # Minimize each group's assignments over sympy placeholders (SOPform is
    # sympy's), then spell the result in the active algebra: a placeholder is
    # its residency at 1, its negation the residency at 0.
    flags = [sympy.Dummy(f"lx{i}") for i in range(len(undecided))]
    residency = dict(zip(flags, undecided))

    def spelled(cond):
        if isinstance(cond, sympy.And):
            return sympy.And(*(spelled(c) for c in cond.args))
        if isinstance(cond, sympy.Or):
            return sympy.Or(*(spelled(c) for c in cond.args))
        if isinstance(cond, sympy.Not):
            return sympy.Eq(residency[cond.args[0]], 0)
        return sympy.Eq(residency[cond], 1)

    return [(bw, spelled(SOPform(flags, minterms))) for bw, minterms in groups.items()]


def _cases_piecewise(cases: list[tuple]):
    """The value of disjoint, covering ``(value, condition)`` cases: the value itself
    for one case, else a Piecewise whose last arm is the default."""
    if len(cases) == 1:
        return cases[0][0]
    return sympy.Piecewise(*cases[:-1], (cases[-1][0], True))


def predict_ops(ops: list, params: CostParams | None = None) -> float:
    """Predicted device latency (ns) for a bundle of ops (one fused kernel).

    A matmul in the bundle adds a compute term from ``_matmul_ns_upstream`` (defers to
    ``work_division._matmul_execution_cost``) or, when ``CostParams.use_bundled_cost_model``
    is set, ``_matmul_ns_bundled`` (the original device-calibrated compute/spill/
    split-shape model); see the module docstring. Either way the operand/output HBM
    bytes are charged ONCE, by the memory term below -- neither matmul model carries an
    HBM term of its own. Every bundle uses the device-calibrated bandwidth/turnaround/
    underfill model below:

    ``T = fill + [(R+W)/BW_PEAK + alpha*min(R,W)] / eff_underfill`` where R/W are the
    bundle's HBM read/write bytes (LX ~free), already
    loop-scaled per arg (see ArgTraffic.loop_factor). R/W come from ``_fused_hbm_bytes``:
    a fused kernel loads each distinct EXTERNAL input from HBM ONCE (re-reads served
    on-chip), so a shared input is not double-counted; reads and writes are summed over
    the bundle before the turnaround term (shared bus). ``eff_underfill`` derates the
    bandwidth term when OUTPUT-dim (coarse) tiling shrinks each core's per-tile stream
    (``coarse_underfill_eff``, keyed on per-core rows per tile AND the row width).
    """
    p = params or CostParams()
    r, w = _fused_hbm_bytes(ops)
    # Replicated matmul operand loads leave the shared-bandwidth pool and are priced
    # at the per-core ceiling (CostParams.mm_replicated_read_gbps_per_core).
    rep_bytes, rep_ns = _replicated_operand_reads(ops, p)
    r = r - rep_bytes
    # The loop-invariant repeats are charged by the separate re-read term below;
    # keep them out of R so they are not also charged at the base rate. Each memory
    # path prices the repeats it removed (`loop_bytes`, used at the re-read term).
    loop_bytes = _loop_reread_base_bytes(ops, p)
    r = r - loop_bytes
    # HBM. Pointwise/reduction/transport keep the single-BW turnaround model.
    # Each op's effective-BW override as (bw or None, condition) cases; one case
    # with condition True unless the override depends on an undecided residency.
    bw_cases = [_eff_bw_cases(o, p) for o in ops]
    override = [cond for cases in bw_cases for bw, cond in cases if bw]
    per_op_mem = None
    if override:
        # Per-op effective BW (access-pattern transports OR a broadcast operand); these
        # fold turnaround into the rate. Ops without an override keep the default
        # single-BW + turnaround. This path reads each input per op (a graph input
        # shared by several ops is read by each), so it removes, and the re-read term
        # then prices, each op's own repeats.
        per_op_mem = 0.0
        per_op_loop_bytes = 0
        for o, cases in zip(ops, bw_cases):
            ro, loop_o = _per_op_read(o, p)
            wo = o.write_bytes()
            per_op_loop_bytes += loop_o
            priced = [
                ((ro + wo) / bw if bw else _peak_mem_ns(ro, wo, p), cond)
                for bw, cond in cases
            ]
            per_op_mem += _cases_piecewise(priced)
    # The override, when it applies, replaces the whole bundle-level model below,
    # so a residency-dependent override selects between the two.
    override_always = any(cond == sympy.true for cond in override)
    # Only the fused-reduction branch below raises this; every other path leaves it at 0
    # so the `max()` at `mem_t` is a no-op for them.
    if override_always:
        mem = per_op_mem
        loop_bytes = per_op_loop_bytes
    elif (
        len(ops) == 1
        and ops[0].is_reduction
        and not getattr(ops[0], "is_matmul", False)
    ):
        # A STANDALONE row-reduction (sum/amax/mean/read over the last axis, or sumall)
        # reads at a rate that FALLS with ROWS. The rate is fit as (R+W)/time, so it
        # already includes the read/write turnaround -- do NOT add it again. sumcol
        # takes the reduce_outer path above; a FUSED coarse kernel (len>1, e.g. softmax)
        # stays on bw_peak below so its input dedup is not broken. The ROWS rate is the
        # cores=32 calibration; below 32 cores fewer streams drive the HBM bus, so
        # derate by g(cores) (g(32)=1 -> gold untouched). Only read/amax/sumrow/mean
        # reach here at cores<32; ctsum/ctamax/ctamin/sumall structurally qualify too
        # but only ever run at cores=32.
        _bw = reduction_read_bw(
            _reduction_rows(ops[0]), p
        ) * _reduction_bw_cores_factor(ops[0].cores, p)
        # A candidate tiling that tiles an output axis takes the default rate below.
        mem = _select(
            ops[0].tiles_output_dim,
            _peak_mem_ns(r, w, p),
            (r + w) / _bw,
        )
    elif (
        len(ops) > 1
        and any(o.is_reduction for o in ops)
        and not any(getattr(o, "is_matmul", False) for o in ops)
    ):
        # A FUSED reduction bundle (softmax = amax -> sub -> exp -> sum -> div). This
        # path had no core-count term at all, which made low-core softmax the model's
        # worst category (median -82 % at cores<32; `softmax_unrolled` runs at cores=1
        # BY DESIGN, so every one of its points sat near -92 %). The binding constraint
        # there is PER-CORE ELEMENT THROUGHPUT: the 1--8 core ladder sustains about
        # 1.5 device-layout elements/ns/core. Charged on the compute side of the
        # roofline, it only ever raises a prediction and never binds at cores=32
        # (0/89 records) ->
        # the cores=32 path is byte-identical. FLAGGED, deliberately NOT modelled: the
        # floor alone leaves a systematic residual at cores=8/16 (median -17 % / -41 %),
        # where the throughput bound hands back to the memory term and that term is
        # itself too optimistic. The true form is a roofline whose OTHER side also
        # saturates; fitting that here would need the bus term re-derived at the same
        # time. Independently, the memory side still tracks the reduced-axis length COLS
        # at cores=32 (median error -50.9 / -38.7 / -17.5 / +0.4 % at cols 128/256/512/
        # 2048), which no core-count term can reach. Deciding experiment: a COLS x ROWS
        # cores ladder with repeats -- the present cells are one shape, one log, n=1 per
        # config. The throughput term is added to `compute` below, after `mem` receives
        # the underfill/spill derates, so those memory effects do not inflate it.
        mem = _peak_mem_ns(r, w, p)
    else:
        mem = _peak_mem_ns(r, w, p)
    if override and not override_always:
        mem = sympy.Piecewise((per_op_mem, sympy.Or(*override)), (mem, True))
        if p.loop_reread_scale:
            loop_bytes = sympy.Piecewise(
                (per_op_loop_bytes, sympy.Or(*override)), (loop_bytes, True)
            )
    # Replace the stores' peak-rate charge with the writing cores' limited rate.
    mem = mem + _store_core_excess_ns(ops, p)
    # Sharing slows delivery of these same reads; it does not add HBM bytes.
    # Apply the same subsequent bandwidth derates as the base and replica reads.
    # Both matmul models use this input-delivery cost. The bundled model's
    # separate output-tile reread estimate is unchanged, not recalibrated here.
    # A partitioned operand streamed by too few cores is likewise slower to deliver.
    mem = (
        mem
        + rep_ns
        + _shared_operand_read_excess(ops, p)
        + _partitioned_operand_read_excess(ops, p)
        + _decode_weight_delivery_excess(ops, p)
    )
    # NOTE: a multi-op dependent chain (e.g. add3/add4 = chained binary adds) runs
    # slower than its byte count because the intermediate is written then read back
    # through HBM -- a READ-AFTER-WRITE dependency ACROSS op boundaries. That
    # is a program-level / coarse-tiling effect, NOT a single-op cost, so it is
    # deliberately NOT modeled here. `add_n` is not a native op; the single-op model
    # stays pure.
    #
    # SIZE OF THE GAP, measured on one build (2026-08-07, 78 pointwise rows): the
    # fused chains under-predict by -9.3 % on average, rising with chain depth --
    # add -5 %, add3 -10 %, add4 -15 %, add6 -16 %. `add_indep2` is the control that
    # identifies it: two INDEPENDENT adds, more bytes than add3 and the same op
    # count, predicted to -0.9 %. Two alternative readings are ruled out by the same
    # data -- op count (add_indep2 has two ops) and the read/write ratio (add, add5
    # and add6 all run at R:W = 2:1 and err -2 %, -15 %, -15 %). What remains is the
    # dependency itself. A byte-keyed read-after-write term, unified with the coarse
    # LX-spill derate below, is the natural next step.
    # OUTPUT-dim (pointwise) coarse-tiling underfill: a short per-core tile underfills
    # the streaming pipeline, derating the bandwidth term. The smallest tile in the
    # bundle governs (worst underfill). 1.0 (no derate) when nothing is output-tiled.
    # (This is the non-matmul, softmax-calibrated surface; a matmul bundle reaches it
    # too, and the matmul-calibrated curve `coarse_underfill_eff_matmul` is currently
    # used only by the bundled explain path.)
    eff = 1.0
    for o in ops:
        eff = min(
            eff,
            _select(
                o.tiles_output_dim,
                coarse_underfill_eff(o.tile_rows_per_core, _op_cols(o), p),
                1.0,
            ),
        )
    # LX-SPILL bandwidth derate: a coarse-tiled kernel whose per-core working set (~2
    # live intermediate tiles) overflows LX spills to HBM, and that spilled traffic runs
    # slower than the modeled rate. Bytes are already counted as HBM; here we derate the
    # BW.
    spill_derate = _lx_spill_bw_derate(ops, p)
    mem_t = p.fill_ns + mem / eff / spill_derate
    # LOOP-INVARIANT OPERAND RE-READ, charged AFTER the derates and at the plain peak
    # rate. Placement is the mechanism, not a convenience: `eff` models a SHORT PER-TILE
    # stream underfilling the pipeline, but a re-read of a loop-invariant operand is one
    # large CONTIGUOUS pass over the whole operand -- it is not tile-shaped and must not
    # be inflated by 1/eff (the same reason `_fused_floor_ns` is applied here and not
    # inside `mem`). Measured: at cores=32 each extra iteration costs 0.90-1.24x a full
    # HBM pass over B at 150 GB/s (B = 2/4/8/16 MB -> 1.24/0.99/0.97/0.90), while the
    # marginal cost itself spans 5.8x -- so it scales with the operand, and is not a
    # fixed per-iteration overhead. `loop_bytes` is exactly what the selected memory
    # path moved out of its reads. Skipped at scale 0 (the scratchpad allocator):
    # nothing was moved, and nothing is evaluated.
    if p.loop_reread_scale:
        mem_t += p.loop_reread_scale * loop_bytes / p.mm_bw_read_gbps

    if p.use_bundled_cost_model:
        compute = _matmul_ns_bundled(ops, p)
    else:
        compute = _matmul_ns_upstream(ops, p)
    if len(ops) > 1:
        # This is execution throughput, not another byte stream.  Keeping it on
        # the compute side preserves the ordinary roofline when overlap_gamma=1,
        # while the co-optimizer's calibrated partial-overlap objective can still
        # see the cost of spilling otherwise-LX-resident intermediates to HBM.
        compute += _fused_reduction_compute_ns(ops, p)
    compute += _pointwise_compute_ns(ops, p)
    # compute/HBM OVERLAP: the engine streams operands while the systolic array works,
    # so a kernel takes the LONGER of the two rather than their sum. For a non-matmul
    # bundle compute=0 -> t = mem_t (unchanged). The split re-read is charged AFTER the
    # overlap: it is not hidden by compute -- it is why the lopsided kernel runs long.
    #
    # A PARTIAL-overlap form was fitted and deliberately dropped; see the module
    # docstring. What remains below is the GATE, stated honestly. `loop_trip > 1`
    # currently decides ZERO rows (it is implied by tiles_output_dim on every record we
    # hold), so its "a loop can pipeline across iterations" rationale is UNTESTED -- it
    # is kept only as a guard for future non-looped output-tiled ops.
    # `tiles_output_dim` binds on just 8 rows (bmm_3d2d_k_tiling), which already
    # under-predict ~17 %, so those rows cannot
    # distinguish "reduction-tiled iterations are dependent" from "that op's memory term
    # is too small". What IS established is only that SOME gate is needed: removing both
    # regresses mmwd 15.1 -> 17.6 and bmm_layout 20.2 -> 25.5. Compute and memory
    # OVERLAP: the engine streams operands while the array works, so a kernel takes the
    # LONGER of the two rather than their sum.
    # LX RELAYOUT (shuffle): an ownership-change identity copy is its own DSC inside
    # the bundle, moves no HBM bytes, and DSCs in a bundle execute serially (the
    # allocator's half-tick lifetime scheme depends on exactly that) -- so it ADDS to
    # the kernel time rather than overlapping, and sits OUTSIDE the compute/memory
    # overlap term below. Measured directly: fusing never recovers it (fused total
    # == unfused sum +/- 2%), so it does not hide behind PT-array work either. See
    # relayout_ns() and the CostParams note for the fitted law and its validity range.
    rel_ns = sum(relayout_ns(o, p) for o in ops)
    # INPUT CLONE-IN: the clone of a resident graph input is likewise its own DSC, a
    # read-only pass from HBM into LX, so it adds at BW_PEAK outside the overlap and
    # outside the bundle's read/write turnaround, whose readers it serves from LX.
    # Measured on x*2 + x*3 (cores=32): with the clone the fused kernel is exactly one
    # read plus one write at 150 GB/s (113 us at x = 8 MiB, 222 us at 16 MiB).
    clone_ns = _clone_in_bytes(ops) / p.bw_peak_gbps
    # The additional request/transpose bottleneck is serialized with its consumer;
    # the base bytes are already in mem_t. Do not apply another spill/underfill rate.
    transport_dma_ns = _transport_dma_excess_ns(ops, p)
    t = (
        compute
        + mem_t
        - p.overlap_gamma * _lazy_min(compute, mem_t)
        + rel_ns
        + clone_ns
        + transport_dma_ns
        + _loop_repeated_read_excess_ns(ops, p)
        + _read_burst_excess_ns(ops, p)
        + _reused_operand_stream_excess_ns(ops, p)
    )
    # Looped matmul operand reads: the request law's part beyond the loop-delivery
    # estimate, serialized like the transport term above (the same law).
    operand_requests_ns = _loop_operand_request_excess(ops, p)
    if not (isinstance(operand_requests_ns, float) and operand_requests_ns == 0):
        t = t + operand_requests_ns
    # (A genuine-reduction cross-core ring-combine term once lived here; it is provably
    # bounded by ~cores * a tiny per-elem cost <= ~5 ns -- below run-to-run noise --
    # so it is dropped as inert. K is never split for matmul, so there is no matmul
    # analogue. A per-iteration coarse-tiling LOOP overhead (c_loop*L) also once lived
    # here, calibrated on the now-dropped chain/ctsum reduction-dim sweeps; no current
    # op exercises it, so it is removed rather than carried unvalidated.)
    return t


def predict_op(op: OpFeatures, params: CostParams | None = None) -> float:
    """Predicted device latency (ns) for a single op (as its own kernel)."""
    return predict_ops([op], params)


def _explain_matmul_bundled(lines: list, ops: list, p: CostParams) -> str:
    """BUNDLED (``CostParams.use_bundled_cost_model=True``) counterpart of the
    matmul branch in :func:`explain` -- pairs with ``_matmul_ns_bundled``. ``lines``
    already carries the per-op traffic breakdown; this appends the base/turnaround/
    underfill/compute/split-shape breakdown and returns the joined string.
    """
    R, W = _fused_hbm_bytes(ops)  # external input counted once (fused kernel)
    rep_bytes, rep_ns = _replicated_operand_reads(ops, p)
    loop_bytes = _loop_reread_base_bytes(ops, p)
    R = R - rep_bytes - loop_bytes
    r_label, priced_line, loop_priced = _explain_priced_reads(ops, p, loop_bytes)
    base = R / p.mm_bw_read_gbps + W / p.mm_bw_write_gbps
    turn = p.rw_turnaround_ns_per_byte * min(R, W)
    # Underfill derate (output-dim tiling): smallest per-core tile governs.
    eff, eff_rows = 1.0, None
    for o in ops:
        rpc = o.tile_rows_per_core
        if o.tiles_output_dim:
            e = coarse_underfill_eff_matmul(rpc, p)
            if e < eff:
                eff, eff_rows = e, rpc
    # Matmul compute (additive): sum the per-op compute term for any matmul ops.
    mm_us, mm_lines = 0.0, []
    for o in ops:
        if o.is_matmul:
            pe = (
                1.0
                if o.tiles_output_dim
                else underfill_eff(
                    o.matmul_rows_per_core, p, p.underfill_target_passes_matmul
                )
            )
            mac_peak = _matmul_mac_peak(o, p)
            c_ns = o.matmul_macs / o.cores / (mac_peak * pe)
            mm_us += c_ns / 1000
            slow = (
                " [default-layout bmm slow rate]"
                if mac_peak != p.mac_peak_per_core_ns
                else ""
            )
            mm_lines.append(
                f"     compute = MACs/cores/(mac_peak*pt_eff) = {o.matmul_macs}/"
                f"{o.cores}/({mac_peak:.0f}*{pe:.3f}) = {c_ns / 1000:.2f}"
                f" us  (M/m={o.matmul_rows_per_core:.0f}, pt_eff={pe:.3f}){slow}"
            )
    t = predict_ops(ops, p)
    parts = "(R+W)/BW_PEAK + a*min(R,W)"
    if eff < 1.0:
        parts = f"[{parts}] / eff_underfill"
    if mm_us > 0:
        parts = f"compute + {parts}"
    if rep_bytes:
        parts = (
            f"{parts} + replicated_bytes/cores/{p.mm_replicated_read_gbps_per_core:g}"
        )
    if loop_priced:
        parts = f"{parts} + loop_reread"
    lines.append(f"  -- prediction (turnaround, bundled matmul model): T = {parts} --")
    lines.append(f"     R={R}B{r_label}   W={W}B (write)")
    if priced_line:
        lines.append(priced_line)
    lines.extend(mm_lines)
    blab = f"R/{p.mm_bw_read_gbps:.0f} + W/{p.mm_bw_write_gbps:.0f}"
    lines.append(f"     base = {blab} = {base / 1000:.2f} us")
    if rep_bytes:
        lines.append(
            f"     replicated operand reads = {rep_bytes} B / cores / "
            f"{p.mm_replicated_read_gbps_per_core:g} GB/s per core = "
            f"{rep_ns / 1000:.2f} us"
        )
    lines.append(
        f"     turn = a*min(R,W) = {p.rw_turnaround_ns_per_byte}*{min(R, W)} "
        f"= {turn / 1000:.2f} us"
    )
    if eff < 1.0:
        shape = (
            f"({eff_rows:.1f}/{p.coarse_underfill_rfull_matmul:g})"
            f"**{p.coarse_underfill_exp_matmul}"
        )
        ceil_ = p.coarse_underfill_cap_matmul
        lines.append(
            f"     eff_underfill = min({ceil_}, {shape}) = {eff:.3f}  "
            f"-> (base+turn)/eff = {(base + turn) / eff / 1000:.2f} us"
        )
    split_us = 0.0
    for o in ops:
        if getattr(o, "is_matmul", False):
            m_dev = o.matmul_rows_per_core * o.matmul_m_split
            n_dev = o.matmul_cols_per_core * o.matmul_n_split
            lf, sf = (
                (o.matmul_m_split, o.matmul_n_split)
                if m_dev >= n_dev
                else (o.matmul_n_split, o.matmul_m_split)
            )
            area_exc = max(
                0.0, o.matmul_rows_per_core * o.matmul_cols_per_core - p.mm_split_area0
            )
            split_us += area_exc * (
                p.mm_split_reread_us_per_elem
                * max(0.0, log2(lf) - log2(p.mm_split_long_knee))
                + p.mm_split_short_us_per_elem
                * max(0.0, log2(sf) - log2(p.mm_split_short_knee))
            )
    if split_us > 0:
        lines.append(
            f"     split_reread = max(0,area-{p.mm_split_area0:.0f})*"
            f"[cL*log2(fan_long/{p.mm_split_long_knee:.0f}) + "
            f"cS*log2(fan_short/{p.mm_split_short_knee:.0f})] = {split_us:.2f} us"
        )
    loop_bytes = loop_priced
    if loop_bytes:
        loop_ns = p.loop_reread_scale * loop_bytes / p.mm_bw_read_gbps
        lines.append(
            f"     loop_reread = {p.loop_reread_scale:g}*{loop_bytes:.0f}B/"
            f"{p.mm_bw_read_gbps:.0f} = {loop_ns / 1000:.2f} us"
            "  (loop-invariant repeats, not in R)"
        )
    lines.append(f"     => T_model = {t / 1000:.2f} us")
    return "\n".join(lines)


def group_features_by_bundle(
    operations: Sequence, features_by_buffer: Mapping[str, OpFeatures]
) -> list[list[OpFeatures]]:
    """Group caller-supplied per-op features into the bundles ``operations`` will become."""
    from .fusion import estimate_bundles

    bundles: list[list[OpFeatures]] = []
    for group in estimate_bundles(operations):
        feats: list[OpFeatures] = []
        for op in group:
            # ``getattr``: an op the caller could not model may be an extern or
            # fallback node carrying no buffer name at all. Either way -- no name,
            # or a name with no features -- it is skipped.
            name = getattr(op, "name", None)
            if name is not None and name in features_by_buffer:
                feats.append(features_by_buffer[name])
        if feats:  # a group with no modellable ops is not a bundle
            bundles.append(feats)
    return bundles


def charge_boundary_reads_once(bundles: list) -> list:
    """Charge each graph input's clone-in load to the FIRST bundle that reads it.

    Pinning a graph input inserts ONE clone (``allocator._push_allocation``) that loads it
    from HBM once for the whole graph; every reader is then served from LX. Within a
    bundle ``_clone_in_bytes`` already de-duplicates, so keeping the clone-in charge in
    the first reading bundle and clearing it in the rest prices exactly that one load, for
    any number of readers.

    What is cleared is ``owns_boundary_charge``, NOT ``is_boundary``. The latter is also
    the key ``_fused_hbm_bytes`` de-duplicates external reads on, so un-stamping it would
    charge a later multi-op bundle once PER READER -- the double-count that de-duplication
    exists to prevent, and this is the shape it fires on (softmax reads its input in both
    ``amax`` and ``sub``). Leaving the stamp intact also makes the rewrite idempotent and
    independent of which bundle is first.

    Every bundle's read, the first included, is priced like any other arg: freed by
    residency, because the clone is what served it, and charged in full without
    residency, because every bundle re-reads an HBM input. Which bundle is first does not
    depend on residency, so the rewrite is static and the objective stays linear in the
    solver's ``sym_is_lx``.
    """
    seen: set = set()
    out = []
    for bundle in bundles:
        charged = {
            a.name
            for o in bundle
            for a in o.args
            if a.role == "input" and a.is_graph_boundary
        }
        again = charged & seen  # loaded by an earlier bundle: the clone served it
        rewritten = []
        for o in bundle:
            if any(a.role == "input" and a.name in again for a in o.args):
                args = [
                    dataclasses.replace(a, owns_boundary_charge=False)
                    if a.role == "input" and a.name in again
                    else a
                    for a in o.args
                ]
                o = dataclasses.replace(o, args=args)
            rewritten.append(o)
        out.append(rewritten)
        seen |= charged
    return out


def predict_bundles(
    operations: Sequence,
    features_by_buffer: Mapping[str, OpFeatures],
    params: CostParams | None = None,
) -> list[tuple[list[str], float]]:
    """The terms :func:`predict_by_bundle` sums: one ``(buffer names, latency)``
    per estimated bundle, in schedule order; the names are the buffers the
    bundle's ops store (the ``features_by_buffer`` keys). The latency is a number for
    concrete features and a sympy expression over the solver's residency and
    split symbols for the co-optimizing allocator's symbolic features; the
    cost-expression dump (``SPYRE_DUMP_COST_EXPR_FILE``) records these terms."""
    grouped = group_features_by_bundle(operations, features_by_buffer)
    priced = charge_boundary_reads_once(grouped)
    # Name each op by the buffer it was looked up under (``features_by_buffer``
    # key), falling back to its own display name.
    #
    # Names come from GROUPED and prices from PRICED, because
    # ``charge_boundary_reads_once`` rebuilds any op whose boundary read an
    # earlier bundle already paid for (``dataclasses.replace``). That gives the
    # copy a new ``id()``, so an identity lookup against it misses and falls back
    # to ``OpFeatures.name`` -- the op KIND ("sub"), not the buffer. The dump's
    # whole join key is the buffer name, and the rewrite fires on exactly the
    # shape the dump is most wanted for: several bundles reading one graph input
    # (softmax reads its input in both ``amax`` and ``sub``). The rewrite
    # preserves bundle and op order, so the two lists zip positionally.
    buffer_of = {id(feat): name for name, feat in features_by_buffer.items()}
    return [
        ([buffer_of.get(id(o), o.name) for o in names], predict_ops(bundle, params))
        for names, bundle in zip(grouped, priced)
    ]


def predict_by_bundle(
    operations: Sequence,
    features_by_buffer: Mapping[str, OpFeatures],
    params: CostParams | None = None,
) -> float:
    """Predicted latency (ns) for ``operations``, scored one bundle at a time."""
    return sum(
        term for _, term in predict_bundles(operations, features_by_buffer, params)
    )


def explain(ops: list, params: CostParams | None = None) -> str:
    """Human-readable breakdown of the prediction for a bundle of ops."""
    p = params or CostParams()
    lines = []
    for o in ops:
        r, w, lx = o.read_bytes(), o.write_bytes(), o.lx_bytes()
        loop = f" loop_trip={o.loop_trip}" if o.loop_trip > 1 else ""
        pat = f" [{o.hbm_pattern}]" if getattr(o, "hbm_pattern", "") else ""
        lines.append(f"  {o.name:<12} read={r}B write={w}B lx={lx}B{loop}{pat}")
        for a in o.args:
            bc = " broadcast (loaded once)" if a.broadcast else ""
            lf = f" xL={a.loop_factor}" if a.loop_factor > 1 else ""
            bd = ""
            if a.is_graph_boundary and a.role == "output":
                bd = " graph boundary (charged despite LX)"
            elif a.is_graph_boundary:
                bd = (
                    " graph boundary (clone-in charged here if LX)"
                    if a.owns_boundary_charge
                    else " graph boundary (clone-in charged to an earlier bundle)"
                )
            rp = f" x{a.replication} consumers" if a.replication != 1 else ""
            counted = (a.hbm_elems() + a.clone_in_elems()) * o.dtype_bytes
            dev = a.dims if a.dims else [a.elems]
            log = f"torch {a.logical} -> " if a.logical else ""
            try:
                mem_repr = a.mem.upper()
            except ValueError:
                mem_repr = str(a.is_lx)
            # One line per DEVICE-LAYOUT tensor: name, role, logical->device dims,
            # residency, byte calc, the HBM bytes the model counts, and the loop factor.
            lines.append(
                f"      {a.role:<6} {a.name:<22} {log}device {dev} in {mem_repr}"
                f"  | {a.elems} elems x {o.dtype_bytes}B = {a.elems * o.dtype_bytes} B"
                f" (hbm counted: {counted} B){lf}{rp}{bc}{bd}"
            )
    store_extra = _store_core_excess_ns(ops, p)
    if store_extra:
        lines.append(
            f"     indirect-store core limit: +{store_extra / 1000:.2f} us "
            "(before bandwidth adjustments and compute overlap)"
        )
    partitioned_extra = _partitioned_operand_read_excess(ops, p)
    if partitioned_extra:
        lines.append(
            f"     partitioned-read core limit: +{partitioned_extra / 1000:.2f} us "
            f"({p.mm_partitioned_read_gbps_per_core:g} GB/s per reading core; "
            "before compute overlap)"
        )
    decode_extra = _decode_weight_delivery_excess(ops, p)
    if decode_extra:
        lines.append(
            f"     decode weight delivery: +{decode_extra / 1000:.2f} us "
            "(shared-weight split rate, before compute overlap)"
        )
    batch_split_extra = (
        0.0 if p.use_bundled_cost_model else _matmul_batch_split_ns(ops, p)
    )
    if batch_split_extra:
        lines.append(
            f"     batched-matmul batch splits: +{float(batch_split_extra) / 1000:.2f} us "
            "(empirical compute correction; before compute overlap)"
        )
    burst_extra = _read_burst_excess_ns(ops, p)
    if burst_extra:
        lines.append(
            f"     short-burst reads: +{float(burst_extra) / 1000:.2f} us "
            f"(DMA requests beyond the byte charge; after compute overlap)"
        )
    reread_extra = _loop_repeated_read_excess_ns(ops, p)
    if reread_extra:
        lines.append(
            f"     loop-repeated reads: +{reread_extra / 1000:.2f} us "
            f"({p.loop_reread_gbps:g} GB/s per repeated pass; after compute overlap)"
        )
    reused_extra = _reused_operand_stream_excess_ns(ops, p)
    if reused_extra:
        lines.append(
            f"     reused matmul operand streaming: {float(reused_extra) / 1000:+.2f} us "
            f"({p.mm_stream_gbps_per_core:g} GB/s per core + "
            f"{p.mm_stream_unicast_ns_per_request:g} / "
            f"{p.mm_stream_multicast_ns_per_request:g} ns per run unicast / multicast;"
            " after compute overlap)"
        )
    restickify_extra = _transport_dma_excess_ns(ops, p)
    if restickify_extra:
        lines.append(
            f"     transport DMA/transpose excess: +{restickify_extra / 1000:.2f} us "
            "(after bandwidth adjustments and compute overlap)"
        )
    operand_requests = _loop_operand_request_excess(ops, p)
    if operand_requests:
        lines.append(
            f"     loop operand DMA requests: +{operand_requests / 1000:.2f} us "
            "(beyond the partitioned-read limit; after compute overlap)"
        )
    if any(getattr(o, "is_matmul", False) for o in ops) and p.use_bundled_cost_model:
        return _explain_matmul_bundled(lines, ops, p)
    if any(getattr(o, "is_matmul", False) for o in ops):
        # Matmul compute comes from work_division._matmul_execution_cost (HBM excluded --
        # see the module docstring), and the bundle memory term supplies the traffic.
        # Report the reconstructed axes each matmul op was priced with, then R/W.
        lines.append(
            "  -- prediction (matmul, via work_division._matmul_execution_cost) --"
        )
        compute_ns = batch_split_extra
        for o in ops:
            if not getattr(o, "is_matmul", False):
                continue
            axes = _matmul_axes_for_split_cost(o)
            if axes is None:
                raise RuntimeError(
                    f"matmul op {o.name!r} has unresolvable axes (missing "
                    "matmul_a_bytes/matmul_b_bytes) -- the UPSTREAM matmul cost model "
                    "cannot price it"
                )
            (B, b), (M, m), (N, n), (K, k), shared_weight = axes
            us = _matmul_execution_cost(
                (B, b),
                (M, m),
                (N, n),
                (K, k),
                config.sencores,
                shared_weight=shared_weight,
                include_hbm=False,
            )
            cores_used = b * m * n * k
            if isinf(us):
                raise RuntimeError(
                    f"matmul op {o.name!r} has an infeasible core split "
                    f"(B={B}/{b}, M={M}/{m}, N={N}/{n}, K={K}/{k}, "
                    f"cores_used={cores_used})"
                )
            passes = _matmul_passes(o, K)
            per_pass = "" if passes == 1 else f" per pass x {float(passes):g} passes"
            lines.append(
                f"     {o.name}: B={B}(/{b}) M={M:.0f}(/{m}) N={N:.0f}(/{n}) "
                f"K={K:.0f}(/{k}) shared_weight={shared_weight} "
                f"cores={cores_used} -> compute {us:.2f} us{per_pass}"
            )
            compute_ns += us * passes * 1000.0
        R, W = _fused_hbm_bytes(ops)  # external input counted once (fused kernel)
        # The bundle path's R: replica loads and loop repeats are priced below.
        rep_bytes, rep_ns = _replicated_operand_reads(ops, p)
        loop_bytes = _loop_reread_base_bytes(ops, p)
        R = R - rep_bytes - loop_bytes
        r_label, priced_line, loop_bytes = _explain_priced_reads(ops, p, loop_bytes)
        lines.append(
            f"     compute = {compute_ns / 1000:.2f} us   R={R}B{r_label} W={W}B (write)"
        )
        if priced_line:
            lines.append(priced_line)
        if rep_bytes:
            lines.append(
                f"     replicated operand reads = {rep_bytes} B / cores / "
                f"{p.mm_replicated_read_gbps_per_core:g} GB/s per core = "
                f"{rep_ns / 1000:.2f} us  (not in R)"
            )
        if loop_bytes:
            loop_ns = p.loop_reread_scale * loop_bytes / p.mm_bw_read_gbps
            lines.append(
                f"     loop_reread = {p.loop_reread_scale:g}*{loop_bytes:.0f}B/"
                f"{p.mm_bw_read_gbps:.0f} = {loop_ns / 1000:.2f} us"
                "  (loop-invariant repeats, not in R)"
            )
        lines.append(f"     => T_model = {predict_ops(ops, p) / 1000:.2f} us")
        return "\n".join(lines)
    # Prediction with the rough calculation spelled out, so SPYRE_DUMP_COST shows the
    # same step-by-step breakdown (base + turnaround, then the underfill derate for
    # pointwise tiling).
    R, W = _fused_hbm_bytes(ops)  # external input counted once (fused kernel)
    base = (R + W) / p.bw_peak_gbps
    turn = p.rw_turnaround_ns_per_byte * min(R, W)
    # Underfill derate (output-dim tiling): smallest per-core tile governs.
    eff, eff_rows, eff_cols = 1.0, None, 0.0
    for o in ops:
        rpc = o.tile_rows_per_core
        if o.tiles_output_dim:
            e = coarse_underfill_eff(rpc, _op_cols(o), p)
            if e < eff:
                eff, eff_rows, eff_cols = e, rpc, _op_cols(o)
    t = predict_ops(ops, p)
    parts = "(R+W)/BW_PEAK + a*min(R,W)"
    if store_extra:
        parts += " + store_core_excess"
    if eff < 1.0:
        parts = f"[{parts}] / eff_underfill"
    clone = _clone_in_bytes(ops)
    if not (isinstance(clone, int) and clone == 0):
        parts = f"{parts} + CLONE_IN/BW_PEAK"
    if restickify_extra:
        parts = f"{parts} + TRANSPORT_DMA"
    lines.append(f"  -- prediction (turnaround): T = {parts} --")
    lines.append(f"     R={R}B (read)   W={W}B (write)")
    if not (isinstance(clone, int) and clone == 0):
        lines.append(
            f"     clone_in = {clone}/{p.bw_peak_gbps:.0f} = "
            f"{clone / p.bw_peak_gbps / 1000:.2f} us (own read-only pass)"
        )
    lines.append(f"     base = (R+W)/{p.bw_peak_gbps:.0f} = {base / 1000:.2f} us")
    lines.append(
        f"     turn = a*min(R,W) = {p.rw_turnaround_ns_per_byte}*{min(R, W)} "
        f"= {turn / 1000:.2f} us"
    )
    if eff < 1.0:
        shape = (
            f"({eff_rows:.1f}/{p.coarse_underfill_rfull:g})"
            f"**{p.coarse_underfill_exp}"
            f" * ({eff_cols:.0f}/{p.coarse_underfill_col_ref:.0f})"
            f"**{p.coarse_underfill_col_exp}"
        )
        lines.append(
            f"     eff_underfill = min({p.coarse_underfill_cap}, {shape}) = {eff:.3f}"
            f"  -> (base+turn+store_core_excess)/eff = "
            f"{(base + turn + store_extra) / eff / 1000:.2f} us"
        )
    lines.append(f"     => T_model = {t / 1000:.2f} us")
    return "\n".join(lines)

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

"""The graph the LX allocator plans over: what the solve places, and the graph.

Plain data types. This module imports no solver.
"""

import copy
import functools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, Optional, TYPE_CHECKING, TypeVar


from torch_spyre._inductor.optimizer.memory_block import MemoryBlock
from torch_spyre._inductor.optimizer.tiling import CoreDivisionAndTiling, TileSpec

if TYPE_CHECKING:
    import sympy
    from torch._inductor.dependencies import Dep
    from torch._inductor.graph import GraphLowering
    from torch._inductor.ir import Operation

    from torch_spyre._C import SpyreTensorLayout
    from torch_spyre._inductor.optimizer.hardware import Hardware
    from torch_spyre._inductor.optimizer.nodes import ComputeNode
    from torch_spyre._inductor.optimizer.steps import Restickify
    from torch_spyre._inductor.scratchpad.boundary_clones import DrainPlan
    from torch_spyre._inductor.scratchpad.coarse_tiling import TileReads
    from torch_spyre._inductor.scratchpad.lx_relayout import (
        ChosenRelayout,
        RelayoutCandidate,
    )
    from torch_spyre._inductor.work_division import OpSplitSpace, ResidencyEdge


class PinSource(Enum):
    """Who decided a pinned choice. The solve takes a pin as a constant."""

    BEAM_SEARCH = "beam search"
    LAYOUT_PROPAGATION = "layout propagation"
    NONSTICK_DIM_ORDER = "nonstick dim order"
    INDIRECT_ACCESS = "indirect access layout"


_V = TypeVar("_V")


@dataclass(frozen=True)
class Pin(Generic[_V]):
    """A choice fixed before the solve: ``value``, decided by ``source``."""

    value: _V
    source: PinSource


@dataclass(frozen=True)
class RelocatedWrite:
    """A slice mutation of ``target`` that its layout ``original`` cannot express,
    moved onto the alternate layout ``alternate`` (``propagate_layouts``)."""

    target: str
    original: "SpyreTensorLayout"
    alternate: "SpyreTensorLayout"


@dataclass
class ShardPin:
    """The work split an op's shard plan fixes (``plan_sharded_hbm``):
    ``{iteration symbol: cores}``; ``ring`` marks a cross-shard reduction whose
    partials are combined over the core ring, and ``placement`` is the
    ``ShardedPlacement`` of a sharded result (None for an unsharded one)."""

    splits: dict["sympy.Symbol", int]
    ring: bool = False
    placement: Any = None


@dataclass
class TilingPin:
    """The span-overflow planner's tiling of an op (``span_overflow_groups``):
    the op is member ``position`` of the planner's group ``group``, one loop
    nest of ``levels``, and is tiled by ``dim_hints``. ``solve`` marks a group
    left to the joint solve to tile; ``applied`` a tiling on the lowering
    (``coarse_tiling.apply_pinned_tilings``)."""

    group: int
    position: int
    levels: Any
    dim_hints: Any
    solve: bool = False
    applied: bool = False


@dataclass
class Pins:
    """What the optimizer decided for one op before the solve: the device
    layout of its output (``layout``), a slice write it moves onto its target's
    alternate layout (``relocated_write``), the shard plan's split, the
    planner's tiling, the restickifies of its reads (``restickifies``), and
    the op's work division.

    Each restickify is pinned with the read it serves, until
    ``insert_restickify`` inserts it and takes the pin off.

    ``divide_later`` marks a division left to the joint solve and still
    undecided: the solve may choose it, and :func:`~.pins.decide_division`
    gives it the split work division would have given it otherwise.
    ``division`` is the split decided for the op, ``None`` while there is none.
    """

    layout: Optional[Pin["SpyreTensorLayout"]] = None
    relocated_write: Optional[Pin[RelocatedWrite]] = None
    shard: Optional[ShardPin] = None
    tiling: Optional[TilingPin] = None
    restickifies: list[tuple["Dep", "Restickify"]] = field(default_factory=list)
    division: Optional[dict["sympy.Symbol", int]] = None
    divide_later: bool = False


class BufferType(Enum):
    Intermediate = 0
    Input = 1
    Output = 2


def ceil_div(a: int, b: int) -> int:
    """Integer ceiling division. Used wherever a footprint is divided down by a
    core count, so every such site rounds identically (no float intermediate)."""
    return -(-a // b)


@dataclass(eq=False)
class OutPort:
    """A node's output: one edge per read of it."""

    node: "GraphNode" = field(repr=False)
    edges: list["DataEdge"] = field(default_factory=list, repr=False)


@dataclass(eq=False)
class InPort:
    """One read a node's op makes, joined to the output it reads by ``edge``."""

    node: "GraphNode" = field(repr=False)
    edge: Optional["DataEdge"] = field(default=None, repr=False)


@dataclass(eq=False)
class DataEdge:
    """A value passing from one node's output to a read of another's.

    ``drained`` marks a read that happens after the source's post-loop drain,
    from HBM: it is no parent edge (:meth:`GraphNode.parents`).

    ``division_pairs`` holds the ``(parent division, child division)`` index
    pairs that induce the *same per-core slicing of the parent*, precomputed by
    the allocator via ``_per_core_view_on_buf`` (physical device-dim view
    equality, correct across reductions/reshapes). They are the sole
    slicing-match predicate: ``None`` (the allocator built no residency edge)
    or no pairs means no compatible division, so the gate forbids the
    merge/residency across this edge.

    ``relayouts`` are the priced routes by which the parent could stay
    LX-resident by RELAYING OUT to this read's slicing: division pairs whose
    views differ but are relayout-compatible (a permutation), priced by the
    fitted relayout law. They sit on the parent's first undrained read
    (:meth:`GraphNode.read_of`), only on the co-optimizing graph. ``chosen_relayout`` is the one the solve fired, with the address of
    its group's copy (:class:`Relayout`), written back on that same read;
    every consumer one copy serves carries the same address.

    ``residency`` is the view relation a solver that generates divisions asks
    instead of ``division_pairs``, and ``tile_reads`` says whether the child
    reads the parent tile by tile under a pair of specs (filled only where the
    solver picks tilings, off its split space or off the menu). Each is on every read of the parent it was built
    for; ``None`` where the allocator built none.

    ``dep`` is the read of the child's op this edge stands for; ``None`` on a
    read of a loop carry's storage through an alias, which the op does not
    name. A solve's build makes the edges
    (:meth:`SpyreOptimizationGraph.start_solve`) and sets the other fields.
    """

    src: OutPort = field(repr=False)
    dst: InPort = field(repr=False)
    drained: bool = False
    division_pairs: Optional[tuple[tuple[int, int], ...]] = None
    relayouts: tuple["RelayoutCandidate", ...] = ()
    residency: Optional["ResidencyEdge"] = None
    tile_reads: Optional["TileReads"] = None
    chosen_relayout: Optional["ChosenRelayout"] = None
    dep: Optional["Dep"] = None

    @property
    def parent(self) -> "GraphNode":
        return self.src.node

    @property
    def child(self) -> "GraphNode":
        return self.dst.node


def connect(
    parent: "GraphNode", child: "GraphNode", *, drained: bool = False
) -> DataEdge:
    """Add a read of ``parent``'s output to ``child``'s reads."""
    port = InPort(child)
    edge = DataEdge(parent.out, port, drained)
    port.edge = edge
    child.in_ports.append(port)
    parent.out.edges.append(edge)
    return edge


@dataclass(eq=False)
class GraphNode:
    """
    What the solve plans over: an op node or a step, the base of both.

    ``memory_block`` is the LX space its output asks for and what the solve
    decided for it. The rest is what joins the node to the graph and what the
    solve chooses for its op: its ports, its divisions and its pins. A plain
    ``GraphNode`` is a solver-side scratch footprint (a packer or gap probe).

    It compares and hashes by identity (``eq=False`` on it and on every
    subclass): a solver keys its per-node state by the node.
    """

    memory_block: MemoryBlock
    # The in-edges whose parent's LX slot this node may take in place, in the
    # order the allocator found them (CP-SAT creates its ``merge_*`` variables
    # in it, and first-fit reuses the first parent that fits).
    in_place: tuple[DataEdge, ...] = field(default=(), repr=False, compare=False)
    # The post-loop drain of a loop carry, when one was planned before the
    # solve: one of the two fields that hold IR objects, which ``apply_plan``
    # needs to insert the drain. A copy of the node shares it.
    drain: Optional["DrainPlan"] = field(default=None, repr=False, compare=False)
    # The other writers of a loop carry (e.g. the copy-back of an all_reduce_
    # into the loop result), each with the storage's ownership edge.
    carry_writers: tuple[str, ...] = field(default=(), compare=False)
    # Set by ``apply_plan`` on a spilled matmul result it stages in otherwise
    # unused LX: its in-place collective (first) and every later access, which
    # move onto the result's HBM drain. The other field holding IR objects; a
    # copy of the node shares it.
    collective_stage: Optional[tuple["Operation", ...]] = field(
        default=None, repr=False, compare=False
    )
    # The core divisions the solve chooses among, each with its tiling: one,
    # the committed division, where work division was not left to the solve.
    # Empty on a scratch footprint, whose footprint is then ``size``.
    core_divisions: list[CoreDivisionAndTiling] = field(default_factory=list)
    # This buffer's producing op's legal divisions as a space to move in --
    # ``core_divisions`` without materializing it. ``None`` where the allocator
    # built none (see ``divisions.DivisionMap``).
    division_space: Optional["OpSplitSpace"] = None
    # Index of this buffer's producing operation in ``graph.operations``, which
    # is what a coarse-tiling *run* is measured over: a group has to occupy one
    # contiguous stretch of that list, and buffer order is not operation order
    # (input clones are prepended, and an operation producing no solver buffer
    # has no index at all). ``None`` where there is no producing operation -- an
    # input clone -- or where the caller does not supply one, which is what a
    # solver reads as "operation order is unknown here, so no tiling may span
    # more than nothing".
    op_position: Optional[int] = None
    chosen_division: Optional[int] = None
    boundary: BufferType = BufferType.Intermediate
    # Tiling -> device bytes of one tile, for each tiling of this buffer's op
    # whose count does not divide the range it tiles (#741 stage 2): every tile
    # is ``ceil(extent / count)`` long, so ``size / count`` would understate
    # it. Filled by the allocator from the predicted tile layout; a tiling it
    # does not hold divides ``size``.
    tile_sizes: dict[TileSpec, int] = field(default_factory=dict)
    # Output range -> (its extent, the device extent of the dim it tiles), for
    # each output range some tiling of this buffer's op divides unevenly (#741
    # stage 2). The last tile runs into padding, so the op computes and writes
    # ``count * ceil(extent / count)`` along that dim, not the device extent
    # (:meth:`padded_extent`). Filled by the allocator.
    padded_extents: dict[int, tuple[int, int]] = field(default_factory=dict)
    # The node's output and its reads, joined by ``connect``. A copy
    # made by ``dataclasses.replace`` shares them.
    out: OutPort = field(  # type: ignore[assignment]
        default=None, repr=False, compare=False
    )
    in_ports: list[InPort] = field(default_factory=list, repr=False, compare=False)
    # The op (or graph input) the node stands for, and what the optimizer
    # decided for it before the solve (``SpyreOptimizationGraph.node``). A copy
    # of the node shares both.
    op: Any = field(default=None, repr=False, compare=False)
    pins: Pins = field(default_factory=Pins, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.out is None:
            self.out = OutPort(self)

    @property
    def name(self) -> str:
        """The buffer name of the node's op, which its block goes by."""
        return self.memory_block.name

    def __deepcopy__(self, memo: dict[int, Any]) -> "GraphNode":
        """Copy this node with every node its edges reach, joined as they are.

        Edges point both ways, so the default copy would recurse once per node
        along a chain of them and overflow the stack on a long one.  This finds
        the nodes first, copies each without its ports, then joins the copies
        by copies of the edges, keeping every port and ``in_place`` order.
        """
        found = {id(self): self}
        stack = [self]
        while stack:
            node = stack.pop()
            for edge in (*node.out.edges, *(p.edge for p in node.in_ports if p.edge)):
                for end in (edge.parent, edge.child):
                    if id(end) not in found:
                        found[id(end)] = end
                        stack.append(end)
        ports = ("out", "in_ports", "in_place")
        for node in found.values():
            memo[id(node)] = object.__new__(type(node))
            # The drain, the stage and the op hold IR objects: the copy shares
            # them, and the pins.
            for shared in (node.drain, node.collective_stage, node.op, node.pins):
                memo[id(shared)] = shared
        for node in found.values():
            state = {k: v for k, v in vars(node).items() if k not in ports}
            new = memo[id(node)]
            vars(new).update(copy.deepcopy(state, memo))
            new.out = OutPort(new)
            new.in_ports = [InPort(new) for _ in node.in_ports]
        edges: dict[int, DataEdge] = {}
        for node in found.values():
            for i, port in enumerate(node.in_ports):
                if port.edge is None:
                    continue
                edge = port.edge
                state = {k: v for k, v in vars(edge).items() if k not in ("src", "dst")}
                new_edge = object.__new__(DataEdge)
                vars(new_edge).update(copy.deepcopy(state, memo))
                new_edge.src = memo[id(edge.parent)].out
                new_edge.dst = memo[id(node)].in_ports[i]
                new_edge.dst.edge = new_edge
                edges[id(edge)] = new_edge
        for node in found.values():
            new = memo[id(node)]
            new.out.edges = [edges[id(e)] for e in node.out.edges]
            new.in_place = tuple(edges[id(e)] for e in node.in_place)
        return memo[id(self)]

    @functools.cached_property
    def divisible(self) -> bool:
        """Whether the node's op is a device kernel work division divides."""
        from torch_spyre._inductor.work_division import divisible

        return divisible(self.op)

    def reads(self) -> list[DataEdge]:
        """This node's reads, in read order, drained ones included, as the
        solve's build joined them. Before that build a node has none:
        :meth:`SpyreOptimizationGraph.reads` reads them off its op."""
        return [port.edge for port in self.in_ports if port.edge is not None]

    def read_of(self, name: str) -> Optional[DataEdge]:
        """This node's read of the node named ``name``: the first the drain
        leaves alone, else the first; ``None`` when it reads none."""
        reads = [edge for edge in self.reads() if edge.parent.name == name]
        return next(
            (edge for edge in reads if not edge.drained), next(iter(reads), None)
        )

    def parents(self) -> list[DataEdge]:
        """The producer->consumer edges the residency gate weighs: this node's
        reads in read order, but the ones after a drain, which read HBM."""
        return [
            port.edge
            for port in self.in_ports
            if port.edge is not None and not port.edge.drained
        ]

    def padded_extent(self, host_dim: int, tiling: TileSpec) -> int:
        """How far ``tiling`` makes this buffer's op run along the device dim
        that output range ``host_dim`` tiles: the device extent, or the
        padded one when ``tiling`` divides the range unevenly into more. An
        untiled or evenly tiled range stays inside the device extent, which
        already holds the range."""
        extent, device = self.padded_extents[host_dim]
        count = tiling.count_for((host_dim, False))
        return max(device, count * ceil_div(extent, count))

    def padding(self, host_dim: int, tiling: TileSpec) -> int:
        """How far :meth:`padded_extent` runs past the device extent: 0 unless
        ``tiling`` divides output range ``host_dim`` unevenly, and then less
        than the tile count, since ``count * ceil(extent / count) < extent +
        count`` and the device extent holds the range. The cost model's symbol
        (``Sym.paddings``) is this rather than the padded extent. That was
        chosen for the bound, when CP-SAT multiplied solver variables and a
        product over the padded extent of a long dim passed its integer bound;
        the table lowering computes the term in floating point before the
        solve and needs no such bound."""
        _, device = self.padded_extents[host_dim]
        return self.padded_extent(host_dim, tiling) - device

    def padded_size(self, tiling: TileSpec) -> int:
        """Bytes of this buffer once ``tiling`` has run its op: :attr:`size`
        grown along each dim the tiling pads (:meth:`padded_extent` over the
        device extent), rounded up. An uneven tiling pads the full buffer
        (``padded_full_device_layout``), so the copy op that fills it from the
        tiles moves this many bytes; a consumer that reads it reads only its
        own extent, :attr:`size`."""
        size = self.memory_block.size
        for dim, (_, device) in self.padded_extents.items():
            padded = self.padded_extent(dim, tiling)
            if padded != device:
                size = ceil_div(size * padded, device)
        return size

    def per_core_size(self, division: int) -> int:
        """Bytes per core after output partitioning and output tiling.

        Reduction splits retain a full output part.
        """
        cd = self.core_divisions[division]
        if cd.tiling in self.tile_sizes:
            return ceil_div(self.tile_sizes[cd.tiling], cd.output_partition)
        return ceil_div(
            self.memory_block.size, cd.output_partition * cd.tiling.output_tile_count
        )

    @property
    def min_footprint(self) -> int:
        """Smallest LX footprint the buffer can take, for the capacity check:
        the smallest :meth:`per_core_size` any candidate division allows. With
        no candidates there is nothing to divide by, so it falls back to
        ``size`` (a scratch footprint, sized per core)."""
        if not self.core_divisions:
            return self.memory_block.size
        return min(self.per_core_size(i) for i in range(len(self.core_divisions)))


@dataclass
class SpyreOptimizationGraph:
    """The optimization graph of ``lowering``: a node per op, given by
    :meth:`node`, which holds what was decided for it (``GraphNode.pins``), and what
    one solve plans over. ``divides_later`` is set once work division is left to
    the joint solve; ``tiling_groups`` counts the planner groups pinned.

    The lowering is the program. The graph keeps no copy of its ops or of their
    reads: :attr:`nodes` and :meth:`reads` look at the lowering each time, so a
    pass that edits the lowering has nothing to update here.

    ``planned`` are the nodes a solve plans over, plus the relayout copies it may
    fire, in the order the builder made them, which is the order every solver
    visits them in (CP-SAT creates its variables in it). ``capacity`` is the
    per-core LX budget in bytes. ``hardware`` is by default the target card.

    ``bundles`` and ``cost_error`` are what the builder priced for the card's
    cost (``Hardware.cost``): the kernels the priced nodes are expected to fuse
    into, in schedule order, or the error that stopped their features being
    built. ``bundles`` is None where nothing was priced.
    """

    # None on a graph for a solver alone (:meth:`of_nodes`).
    lowering: "GraphLowering | None" = field(repr=False)
    planned: list[GraphNode] = field(default_factory=list)
    capacity: int = 0
    hardware: "Hardware" = None  # type: ignore[assignment]
    bundles: "tuple[tuple[ComputeNode | Restickify, ...], ...] | None" = None
    cost_error: Exception | None = None
    divides_later: bool = False
    tiling_groups: int = 0
    # Each node by ``id`` of its op, which the node holds and so keeps alive.
    _nodes: dict[int, GraphNode] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.hardware is None:
            from torch_spyre._inductor.optimizer.hardware import target_hardware

            self.hardware = target_hardware()

    @classmethod
    def of_nodes(
        cls,
        nodes: Iterable[GraphNode],
        capacity: int,
        hardware: "Hardware",
        *,
        divides_later: bool = False,
    ) -> "SpyreOptimizationGraph":
        """A graph of ``planned`` alone, of no lowering, for a solver to place."""
        return cls(None, list(nodes), capacity, hardware, divides_later=divides_later)

    @property
    def nodes(self) -> list[GraphNode]:
        """The node of each op the lowering has now, in program order."""
        from torch_spyre._inductor.loop_node import all_ops

        assert self.lowering is not None, "a graph of no lowering has no op nodes"
        return [self.node(op) for op in all_ops(self.lowering.operations)]

    def reads(self, node: GraphNode) -> "list[tuple[GraphNode, Dep]]":
        """Each read ``node``'s op makes now of a buffer or graph input, in read
        order, with the node it reads. A read of a lowering constant has no
        node and is left out."""
        from torch_spyre._inductor.pass_utils import op_read_writes

        lowering = self.lowering
        assert lowering is not None, "a graph of no lowering has no op nodes"
        reads = []
        for dep in op_read_writes(node.op).reads:
            source = lowering.name_to_buffer.get(dep.name)
            if source is None:
                source = lowering.graph_inputs.get(dep.name)
            if source is not None:
                reads.append((self.node(source), dep))
        return reads

    def node(self, op: Any, cls: "type[GraphNode] | None" = None) -> GraphNode:
        """``op``'s node, made when it has none (of ``cls``, by default the
        class the card's factory gives ``op``). Asked for another ``cls``, a
        node of it replaces the one there, keeping its pins and edges."""
        from torch_spyre._inductor.optimizer.hardware import OpFactory

        node = self._nodes.get(id(op))
        if node is not None and cls in (None, type(node)):
            return node
        cls = cls or OpFactory(self.hardware).node_class(op)
        new = cls(MemoryBlock(op.get_name(), 0, []), pins=Pins(), op=op)
        if node is not None:
            new.pins, new.out, new.in_ports = node.pins, node.out, node.in_ports
            new.out.node = new
            for port in new.in_ports:
                port.node = new
        self._nodes[id(op)] = new
        return new

    def start_solve(self) -> None:
        """Make the graph ready for a solve's build, taking the last one's off
        it: nothing planned, each node with only its op and pins, and the nodes of the
        lowering's ops joined by an edge per read, in program order."""
        self.planned = []
        for node in self._nodes.values():
            block = MemoryBlock(node.name, 0, [])
            type(node).__init__(node, block, op=node.op, pins=node.pins)
        for node in self.nodes:
            for parent, dep in self.reads(node):
                connect(parent, node).dep = dep

    def find(self, op: Any) -> Optional[GraphNode]:
        """``op``'s node, ``None`` while it has none."""
        return self._nodes.get(id(op))

    def excluded(self, node: GraphNode, *, lift_untiled_bar: bool) -> Optional[str]:
        """Why ``node`` may not reside in LX, or ``None`` if it may.
        ``lift_untiled_bar`` is for a solver that chooses among the menu's
        tilings, the only one that can lift an ``untiled_bar``."""
        if node.memory_block.residency_reason is not None:
            return node.memory_block.residency_reason
        if node.memory_block.untiled_bar is not None and not lift_untiled_bar:
            return node.memory_block.untiled_bar
        if node.min_footprint > self.capacity:
            return (
                f"min footprint {node.min_footprint} B > LX capacity {self.capacity} B"
            )
        return None

    def record_exclusions(self, *, lift_untiled_bar: bool) -> dict[str, str]:
        """Write each node's :meth:`excluded` verdict to its ``spill_reason``
        and return the ``name -> reason`` map of the nodes barred from LX."""
        reasons: dict[str, str] = {}
        for node in self.planned:
            node.memory_block.spill_reason = self.excluded(
                node, lift_untiled_bar=lift_untiled_bar
            )
            if node.memory_block.spill_reason is not None:
                reasons[node.name] = node.memory_block.spill_reason
        return reasons

    @property
    def under_constrained(self) -> bool:
        """Whether a decision is still open, so a solve has work to do: a node
        that nothing has placed or given a ``spill_reason`` yet, or, where work
        division was left to the solve (``divides_later``), a node that has to
        choose among several divisions and has not."""
        return any(
            (b.memory_block.address is None and b.memory_block.spill_reason is None)
            or (
                self.divides_later
                and b.chosen_division is None
                and len(b.core_divisions) > 1
            )
            for b in self.planned
        )


def check_in_place_parent_is_read(parent: MemoryBlock, child_name: str) -> None:
    """Reject an in-place parent whose storage is never read before handover.

    The child takes the parent's storage over at the parent's last use, so that
    use has to be a read. For a computed buffer the first use is the write, so a
    single use means the buffer is written and never read -- handing it to a
    child would overwrite data nothing ever consumed, and it would make parent
    and child come alive on the same tick while sharing storage. Graph inputs are
    exempt: all their uses are reads, so one use is enough.

    Split out of :func:`check_in_place_edges` because the
    permutation-based layout solvers call it directly, where they resolve
    declared pairs (``_compute_inplace_partners``), alongside their own copy of
    the abutment check -- their incremental machinery samples the contact
    profiles at the single tick the pair overlaps and so cannot re-derive a
    longer overlap. The size invariant is the one they do *not* take as a
    precondition: an oversized child is simply not placed in-place (see
    ``_can_inplace``), so checking it here would reject inputs they handle
    correctly.
    """
    # Tested as "a use strictly after the first" rather than via ``read_count``:
    # the two agree whenever ``uses`` is strictly increasing, but ``uses`` is
    # validated at construction and can be mutated afterwards, and this way a
    # repeated index cannot pass as a read.
    has_read_after_write = len(parent.uses) > 1 and parent.uses[-1] > parent.uses[0]
    if not (parent.first_use_is_read or has_read_after_write):
        raise ValueError(
            f"In-place parent {parent.name} is a computed buffer that is never "
            f"read (uses={parent.uses}), so it cannot hand its storage to child "
            f"{child_name}"
        )


def check_in_place_edges(
    buffers: Sequence[GraphNode],
) -> None:
    """Reject any declared in-place pair that violates a required invariant."""
    buf_by_name = {b.name: b for b in buffers}
    for child in buffers:
        for edge in child.in_place:
            parent_name = edge.parent.name
            parent = buf_by_name.get(parent_name)
            if parent:
                if parent.memory_block.end_time != child.memory_block.start_time + 1:
                    raise ValueError(
                        f"In-place parent {parent_name}.end_time={parent.memory_block.end_time} "
                        f"must equal child {child.name}.start_time+1="
                        f"{child.memory_block.start_time + 1}"
                    )
                check_in_place_parent_is_read(parent.memory_block, child.name)
                # With core_divisions ``size`` is the *total* footprint, so a static
                # size check doesn't apply; the per-core match is enforced against the
                # chosen division in ``OrToolsFamily._add_inplace_relaxation``. Only
                # the division-fixed case (plain ``GraphNode``, no
                # ``core_divisions``) keeps the static check.
                if not (parent.core_divisions or child.core_divisions):
                    if child.memory_block.size > parent.memory_block.size:
                        raise ValueError(
                            f"In-place child {child.name}.size={child.memory_block.size} "
                            f"must be <= parent {parent_name}.size={parent.memory_block.size}"
                        )

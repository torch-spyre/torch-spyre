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

"""The names of the symbols the cost expression is written over.

A solver binds each symbol by its name, so the name is the contract between the
cost function and the solver families. Every symbol of the cost expression is built
here, and nothing else spells these names. A buffer is named by its op's buffer name.

* ``is_lx_<buffer>``: 1 while the buffer is resident in LX, 0 while it is spilled.
* ``division_<buffer>``: the index of the buffer's chosen division in its menu.
* ``split_<buffer>_<axis>``: the chosen split factor on one of the producer's
  iteration symbols.
* ``tile_<buffer>_<r|o><dim>``: the chosen tile count on one host dim, ``r`` for a
  reduction axis and ``o`` for an output axis.
* ``padding_<buffer>_o<dim>``: the chosen padding on one output dim.

The node-level functions hand out the symbols one node's menus declare.
"""

import itertools
import math
from typing import Any, TYPE_CHECKING

import sympy

if TYPE_CHECKING:
    from torch_spyre._inductor.optimizer.graph import GraphNode


class Sym:
    """One constructor per kind of cost symbol."""

    @staticmethod
    def is_lx(buffer: str) -> sympy.Symbol:
        return sympy.Symbol(f"is_lx_{buffer}", integer=True, nonnegative=True)

    @staticmethod
    def division(buffer: str) -> sympy.Symbol:
        return sympy.Symbol(f"division_{buffer}", integer=True, nonnegative=True)

    @staticmethod
    def split(buffer: str, axis: object) -> sympy.Symbol:
        return sympy.Symbol(f"split_{buffer}_{axis}", integer=True, positive=True)

    @staticmethod
    def tile_count(buffer: str, host_dim: int, is_reduction: bool) -> sympy.Symbol:
        kind = "r" if is_reduction else "o"
        return sympy.Symbol(
            f"tile_{buffer}_{kind}{host_dim}", integer=True, positive=True
        )

    @staticmethod
    def padding(buffer: str, host_dim: int) -> sympy.Symbol:
        return sympy.Symbol(
            f"padding_{buffer}_o{host_dim}", integer=True, nonnegative=True
        )

    @staticmethod
    def core_divs(node: "GraphNode") -> dict[Any, sympy.Symbol]:
        """Symbolic stand-in for a chosen ``op_it_space_splits``: one split symbol
        per stride coefficient seen across ``node``'s candidate divisions, so the
        cost model can carry an undecided split as an unknown rather than a
        concrete value."""
        keys = dict.fromkeys(
            itertools.chain.from_iterable(cd.splits for cd in node.core_divisions)
        )
        return {key: Sym.split(node.name, key) for key in keys}

    @staticmethod
    def cores(node: "GraphNode") -> sympy.Expr:
        """The cores ``node``'s chosen division runs on: the product of its splits
        (:meth:`core_divs`)."""
        return math.prod(Sym.core_divs(node).values())

    @staticmethod
    def tile_counts(node: "GraphNode") -> dict[tuple[int, bool], sympy.Symbol]:
        """Symbolic stand-in for a chosen ``tiling``, the coarse-tiling sibling of
        :meth:`core_divs`: one symbol per tiled axis (a ``(host_dim,
        is_reduction)`` pair) seen across ``node``'s candidate divisions, bound to
        that candidate's count on the axis, 1 where it leaves the axis untiled.
        Keyed on the axis rather than the nesting level, so the symbols do not
        depend on how a candidate orders its levels -- the cost of a nest (a
        product of per-level trip counts) does not either. Empty while no
        candidate is tiled.

        The SA co-optimizer generates its tilings from ``division_space`` instead
        of listing them as candidates, so every output dim that space may tile
        is declared too."""
        keys = dict.fromkeys(
            (axis.host_dim, axis.is_reduction)
            for cd in node.core_divisions
            for axis in cd.tiling.axes
        )
        space = node.division_space
        if space is not None and space.tiling is not None:
            keys.update(dict.fromkeys((dim, False) for dim in space.tiling.output_dims))
        return {
            (dim, is_red): Sym.tile_count(node.name, dim, is_red)
            # keys is an ordered set of (dim, is_red) tuples (dict.fromkeys).
            for (dim, is_red) in keys  # NOSONAR
        }

    @staticmethod
    def paddings(node: "GraphNode") -> dict[int, sympy.Symbol]:
        """Symbolic stand-in for ``node.padding`` under the chosen division: one
        symbol per output range in ``padded_extents``, bound like the tile counts
        (:meth:`tile_counts`) are. The cost model scales the op's output work by
        ``1 + padding / device extent``."""
        return {dim: Sym.padding(node.name, dim) for dim in node.padded_extents}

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
"""

import sympy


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

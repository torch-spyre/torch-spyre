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

"""Push the two last-dim halves of a fused matmul output into its weight.

``mm(x, W)[..., a:b] == mm(x, W[:, a:b])``. A fused gate_up output that a GLU
(``silu(y[..., :d]) * y[..., d:]``) cuts in two is read partially by both
halves, so the ``partial_read`` residency rule keeps it out of LX
(``scratchpad/residency_rules.py``) and it round-trips HBM. Two matmuls on
column views of the constant weight give two outputs that are each read in
full, and may stay in LX. The weight view costs nothing: the matmul reads it in
place through a device-coordinate offset.

The rewrite only fires when each half fits a fraction of the aggregate LX
planning budget (``config.split_glu_mm_lx_fraction``); above it both halves go
to HBM anyway and the split would only add a second read of ``x``. It also
skips matmuls with fewer than ``config.split_glu_mm_min_rows`` rows (decode).
"""

import operator
from typing import Any, Optional

import torch

from . import config
from .logging_utils import get_inductor_logger
from .pass_counters import COUNTERS
from .pass_utils import copy_fx_custom_meta

aten = torch.ops.aten

logger = get_inductor_logger("glu_split")

_RESHAPES = (aten.view.default, aten.reshape.default, aten._unsafe_view.default)
_WEIGHT_VIEWS = (aten.permute.default, aten.t.default, aten.view.default)
_SPLITS = (aten.split_with_sizes.default, aten.split.Tensor)

# (start, end, node whose uses are replaced, nodes to erase after it)
_Part = tuple[int, int, torch.fx.Node, list[torch.fx.Node]]


def _is_weight_input(w) -> bool:
    """A graph input (through view-only ops) that is a contiguous 2-D [K, N]."""
    n = w
    while (
        isinstance(n, torch.fx.Node)
        and n.op == "call_function"
        and n.target in _WEIGHT_VIEWS
    ):
        n = n.args[0]
    if not (isinstance(n, torch.fx.Node) and n.op == "placeholder"):
        return False
    val = w.meta.get("val")
    if val is None or val.dim() != 2:
        return False
    return tuple(val.stride()) == (val.shape[1], 1)


def _clamp(v, n: int) -> int:
    if v < 0:
        v += n
    return max(0, min(v, n))


def _last_dim(dim, nd: int) -> bool:
    return isinstance(dim, int) and dim % nd == nd - 1


def _split_parts(u: torch.fx.Node, nd: int, n: int) -> Optional[list[_Part]]:
    args: list[Any] = list(u.args) + [u.kwargs.get("dim", 0)] * (3 - len(u.args))
    sizes: Any = args[1]
    dim = args[2]
    if not _last_dim(dim, nd):
        return None
    if u.target is aten.split.Tensor:
        if not isinstance(sizes, int) or sizes <= 0:
            return None
        sizes = [min(sizes, n - s) for s in range(0, n, sizes)]
    sizes = list(sizes)
    if not all(isinstance(s, int) for s in sizes) or sum(sizes) != n:
        return None
    starts = [sum(sizes[:i]) for i in range(len(sizes))]
    parts: list[_Part] = []
    for g in u.users:
        i = g.args[1] if len(g.args) > 1 else None
        if not (
            g.op == "call_function"
            and g.target is operator.getitem
            and isinstance(i, int)
        ):
            return None
        parts.append((starts[i], starts[i] + sizes[i], g, [g]))
    # The split node itself goes once all of its getitems are replaced.
    if parts:
        parts[-1][3].append(u)
    return parts


def _last_dim_parts(src: torch.fx.Node) -> Optional[list[_Part]]:
    """The last-dim pieces read from ``src``, or None if any user is not one."""
    val = src.meta["val"]
    nd, n = val.dim(), val.shape[-1]
    parts: list[_Part] = []
    for u in src.users:
        if u.op != "call_function":
            return None
        if u.target is aten.slice.Tensor:
            if u.kwargs:
                return None
            args: list[Any] = list(u.args) + [0, None, None, 1][len(u.args) - 1 :]
            _, dim, start, end, step = args[:5]
            if step != 1 or not _last_dim(dim, nd):
                return None
            start = 0 if start is None else start
            # Clamping maps the open-end sentinel (sys.maxsize) to n.
            end = n if end is None else end
            if not (isinstance(start, int) and isinstance(end, int)):
                return None
            parts.append((_clamp(start, n), _clamp(end, n), u, [u]))
        elif u.target in _SPLITS:
            sp = _split_parts(u, nd, n)
            if sp is None:
                return None
            parts.extend(sp)
        else:
            return None
    return parts


def _covers_in_two(parts: list[_Part], n: int) -> bool:
    if len(parts) != 2:
        return False
    (a0, b0, *_), (a1, b1, *_) = sorted(parts, key=lambda p: p[0])
    return a0 == 0 and b0 == a1 and b1 == n and a0 < b0 < b1


def _lx_budget_bytes() -> float:
    # Imported here: the allocator pulls in much of the scratchpad package.
    from .scratchpad.allocator import _lx_planning_size

    return config.split_glu_mm_lx_fraction * config.sencores * _lx_planning_size()


def split_glu_mm_into_weight_slices(graph: torch.fx.Graph) -> None:
    """Rewrite ``mm(x, W)`` cut into two stick-aligned last-dim halves into
    ``mm(x, W[:, 0:d])`` and ``mm(x, W[:, d:N])``.

    Must run before ``mm_to_bmm_pass``: for a 3-D input it matches the mm
    together with the single reshape that restores the batch dims.
    """
    if not config.split_glu_mm:
        return
    from torch_spyre._C import get_elem_in_stick

    budget = None
    changed = False
    for mm in list(graph.nodes):
        if mm.op != "call_function" or mm.target is not aten.mm.default:
            continue
        x, w = mm.args
        if not (isinstance(x, torch.fx.Node) and "val" in x.meta):
            continue
        if not _is_weight_input(w):
            continue
        src, reshape = mm, None
        users = list(mm.users)
        if len(users) == 1 and users[0].target in _RESHAPES:
            reshape = users[0]
            rval = reshape.meta.get("val")
            if rval is None or rval.shape[-1] != mm.meta["val"].shape[-1]:
                continue
            src = reshape
        out = src.meta.get("val")
        if out is None or not all(isinstance(s, int) for s in out.shape):
            continue
        n = out.shape[-1]
        parts = _last_dim_parts(src)
        if parts is None or not _covers_in_two(parts, n):
            continue
        eps = get_elem_in_stick(out.dtype)
        if any(a % eps or (b - a) % eps for a, b, *_ in parts):
            continue
        rows = out.numel() // n
        # A few-row (decode) matmul gains nothing from LX and pays a second
        # launch and a second read of x.
        if rows < config.split_glu_mm_min_rows:
            continue
        if budget is None:
            budget = _lx_budget_bytes()
        if any(rows * (b - a) * out.element_size() > budget for a, b, *_ in parts):
            continue

        mm_val, w_val = mm.meta["val"], w.meta["val"]
        for a, b, user, dead in parts:
            with graph.inserting_before(user):
                w_cols = graph.call_function(aten.slice.Tensor, args=(w, 1, a, b))
                w_cols.meta["val"] = aten.slice.Tensor(w_val, 1, a, b)
                half = graph.call_function(aten.mm.default, args=(x, w_cols))
                half.meta["val"] = aten.mm.default(x.meta["val"], w_cols.meta["val"])
                copy_fx_custom_meta(mm, half)
                new = half
                if reshape is not None:
                    shape = [*reshape.meta["val"].shape[:-1], b - a]
                    new = graph.call_function(reshape.target, args=(half, shape))
                    new.meta["val"] = aten.view.default(half.meta["val"], shape)
                    copy_fx_custom_meta(reshape, new)
            user.replace_all_uses_with(new)
            for d in dead:
                graph.erase_node(d)
        if reshape is not None:
            graph.erase_node(reshape)
        graph.erase_node(mm)
        COUNTERS.bump("glu_split.rewrites")
        changed = True
        logger.debug(
            "split_glu_mm: %s %s -> two mm on W[:, %s]",
            mm.name,
            tuple(mm_val.shape),
            sorted((a, b) for a, b, *_ in parts),
        )
    if changed:
        graph.lint()

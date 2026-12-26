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

import dataclasses

import torch
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import ComputedBuffer, Operation
from torch._inductor.virtualized import V

from .ir import SpyreConstantFallback
from .logging_utils import get_inductor_logger
from .read_copy_elision import ReadCopyElisionRecord
from .loop_node import OpsView, flat_view, hoist_to_front, remove_op
from .pass_utils import (
    NameSwapHandler,
    invalidate_op_read_writes,
    op_read_writes,
    set_inner_fn,
)
from .provenance import merge_provenance

logger = get_inductor_logger("dedup_constants")


def _constant_key(op: SpyreConstantFallback) -> tuple:
    """Normalised (value, dtype, device) identity key for a SpyreConstantFallback."""
    layout = op.layout
    dev = layout.device
    norm_dev = (
        torch.device(dev.type, dev.index)
        if dev.index is not None
        else torch.device(dev.type)
    )
    return (op.constant_args[0], layout.dtype, norm_dev)


def _patch_inner_fn(consumer: ComputedBuffer, name_map: dict[str, str]) -> None:
    """Wrap consumer's inner_fn to redirect duplicate constant reads to the canonical name."""
    orig_inner = consumer.data.inner_fn

    def _new_inner(*args, _map=name_map, _orig=orig_inner):
        with V.set_ops_handler(NameSwapHandler(V.ops, _map)):
            return _orig(*args)

    read_copy_record = getattr(consumer, "_read_copy_elision_record", None)
    if isinstance(read_copy_record, ReadCopyElisionRecord):

        def _new_direct_inner(
            *args,
            _map=name_map,
            _orig=read_copy_record.direct_inner_fn,
        ):
            with V.set_ops_handler(NameSwapHandler(V.ops, _map)):
                return _orig(*args)

        consumer._read_copy_elision_record = dataclasses.replace(  # type: ignore[attr-defined]
            read_copy_record,
            direct_inner_fn=_new_direct_inner,
        )

    set_inner_fn(consumer.data, _new_inner)
    ComputedBuffer.get_default_sizes_body.clear_cache(consumer)
    # consumer's reads changed (D -> C): drop any memoized op_read_writes so
    # later passes (e.g. work_division.pin_work_divisions) re-trace instead of
    # reading a stale pre-redirect dependency on the now-dropped duplicate.
    invalidate_op_read_writes(consumer)


def _consumers_by_name(
    operations: OpsView, names: set[str]
) -> dict[str, list[Operation]]:
    """The ops that read each buffer of ``names``, each once, in program order."""
    consumers: dict[str, list[Operation]] = {name: [] for name in names}
    for op in operations:
        for name in dict.fromkeys(dep.name for dep in op_read_writes(op).reads):
            if name in consumers:
                consumers[name].append(op)
    return consumers


def _redirect_consumers(
    consumers: list[Operation],
    dup: SpyreConstantFallback,
    canonical: SpyreConstantFallback,
) -> None:
    """Rewrite every ComputedBuffer consumer of dup to read canonical instead.

    ``consumers`` are the ops that read ``dup`` (``_consumers_by_name``),
    looked up for every duplicate at once, before any rewrite. Consuming each
    duplicate's list once is safe because processing dup1 -> C1 only wraps the consumer's
    ``inner_fn`` in an additional ``NameSwapHandler({D1: C1})`` layer -- it
    does not affect any other buffer name a later dup2 -> C2 would
    translate. If a single consumer reads two duplicates D1 and D2, the pass
    patches it twice; the two ``NameSwapHandler`` layers compose (each
    translates only its own key) so both redirects fire at codegen time.
    """
    D = dup.get_name()
    C = canonical.get_name()
    name_map = {D: C}

    # Do not dedup a constant that is itself a graph output.
    #
    # This guard is redundant when reached via ``dedup_and_promote_constants``
    # -- that entry point pre-filters graph-output duplicates out of
    # ``duplicate_names`` before looking their consumers up, so the
    # consumer list arriving here is always empty for an output-name
    # duplicate. The guard is retained here for direct callers and to
    # keep the pristine behavior obvious at the redirect site.
    if D in V.graph.get_output_names():
        logger.debug("dedup_and_promote_constants: skipping output constant %s", D)
        return

    for op in consumers:
        if op is dup or op is canonical:
            continue
        if isinstance(op, ComputedBuffer):
            _patch_inner_fn(op, name_map)
        else:
            raise AssertionError(
                f"dedup_and_promote_constants: unsupported consumer type "
                f"{type(op).__name__} reads constant {D!r} — cannot rewrite"
            )


def _drop_constant(
    operations: list[Operation] | OpsView,
    dup: SpyreConstantFallback,
    canonical: SpyreConstantFallback,
) -> None:
    """Remove a duplicate constant from the graph and update bookkeeping."""
    D = dup.get_name()
    C = canonical.get_name()
    op_name = dup.get_operation_name()
    merge_provenance(
        [canonical, dup],
        canonical,
        pass_name="dedup_and_promote_constants",
        reason="duplicate constant",
    )
    remove_op(operations, dup)
    V.graph.removed_buffers.add(D)
    V.graph.name_to_buffer.pop(D, None)
    V.graph.name_to_op.pop(op_name, None)
    # Merge the duplicate's users into the canonical's user list so that passes
    # which iterate name_to_users (e.g. scratchpad planning) see the full set.
    extra_users = V.graph.name_to_users.pop(D, [])
    if extra_users:
        V.graph.name_to_users.setdefault(C, []).extend(extra_users)
    logger.debug("dedup_and_promote_constants: merged %s into canonical %s", D, C)


def dedup_and_promote_constants(graph: GraphLowering) -> None:
    """Deduplicate SpyreConstantFallback ops and move them to the head of operations.

    Steps:
      1. Group SpyreConstantFallback ops by (value, dtype, device).
      2. If any group has >1 instance, look up the consumers of every
         duplicate in one sweep over the ops. For each duplicate, rewrite its
         ComputedBuffer consumers to read from canonical, then drop the
         duplicate using the removed_buffers convention.
      3. Move all surviving SpyreConstantFallback ops to the front of
         operations, preserving relative order.

    Mutates operations in place. The sweep runs only when there is a
    duplicate to redirect for, so a graph without one reads no op's
    dependencies.
    """
    operations = flat_view(graph.operations)

    # --- Step 1: group by identity key ---
    groups: dict[tuple, list[SpyreConstantFallback]] = {}
    for op in operations:
        if not isinstance(op, SpyreConstantFallback):
            continue
        key = _constant_key(op)
        groups.setdefault(key, []).append(op)

    # Whether Step 2 runs depends only on "does any duplicate exist?".
    # It must NOT be gated by ``duplicate_names`` (below): output-name
    # duplicates are excluded from the consumer lookup but
    # ``_drop_constant`` still has to run on them, matching pristine
    # behavior. See regression case
    # tests/inductor/test_dedup_constants.py::
    # TestDedupConstantsPassLevel::test_all_output_name_duplicates_still_dropped.
    has_duplicates = any(len(group) > 1 for group in groups.values())

    # Which duplicate names need their consumers. Filters out
    # duplicates whose name is a graph output: ``_redirect_consumers``
    # skips the redirect for such duplicates (see the guard there), so
    # looking up their consumers would be work the pass never uses.
    output_names = V.graph.get_output_names()
    duplicate_names: set[str] = set()
    for group in groups.values():
        if len(group) > 1:
            for dup in group[1:]:
                name = dup.get_name()
                if name in output_names:
                    continue
                duplicate_names.add(name)

    # --- Step 2: dedup, whenever any duplicate group exists ---
    if has_duplicates:
        # Only sweep the ops when there is a non-output duplicate to
        # redirect for. When every duplicate is a graph output,
        # ``duplicate_names`` is empty and the sweep (which reads each op's
        # dependencies) is skipped -- but Step 2 still iterates so
        # ``_drop_constant`` runs for those output-name duplicates.
        consumers_by_name = (
            _consumers_by_name(operations, duplicate_names) if duplicate_names else {}
        )
        for key, group in groups.items():
            if len(group) <= 1:
                continue
            canonical = group[0]
            for dup in group[1:]:
                # ``consumers`` is ``[]`` for output-name duplicates
                # (whose name was filtered out of the lookup) and
                # for non-output duplicates that have no live readers.
                # ``_redirect_consumers`` handles both cases: for
                # output-name duplicates its explicit output-name
                # guard returns before touching the empty list; for
                # zero-consumer non-output duplicates the loop body
                # simply doesn't execute. Neither case affects
                # ``_drop_constant`` below.
                consumers = consumers_by_name.get(dup.get_name(), [])
                _redirect_consumers(consumers, dup, canonical)
                _drop_constant(operations, dup, canonical)

    # --- Step 3: front-load surviving constants ---
    constants = [op for op in operations if isinstance(op, SpyreConstantFallback)]
    if not constants:
        return
    # A constant in a loop body leaves it: its key is a scalar, a dtype and a
    # device, so it cannot depend on the iteration.
    hoist_to_front(operations, constants)
    logger.debug(
        "dedup_and_promote_constants: %d constant(s) promoted to front of operations",
        len(constants),
    )

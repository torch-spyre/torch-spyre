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

"""The relayout options of each producer and consumer: the views they are
interned by, the priced shortlist of a consumer, and whether a producer is coarse
tiled."""

from typing import Any

from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.cost_model import CostParams
from torch_spyre._inductor.loop_facts import is_looped
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.pass_utils import op_read_writes


def is_coarse_tiled(op: Any) -> bool:
    return is_looped(op)


def intern_view_group(groups: dict[object, int], view: PerCoreView) -> int:
    """Group index of ``view`` among ``groups``, keyed by physical ownership.

    A dict keyed on ``PerCoreView`` interns by structural equality, so two slot
    spellings of one partition (``core_id`` and ``core_id % 4`` over four cores)
    would become two groups and the solver would price two shuffles where one
    copy serves both consumers. ``groups`` is keyed by the view's
    :attr:`~PerCoreView.partition_key` instead, which every spelling of one
    partition shares, so the lookup agrees with ``same_partition``.
    """
    key: object = view.partition_key
    if key is None:
        # Matches no view, not even an identical one: a group of its own.
        key = object()
    index = groups.get(key)
    if index is None:
        index = len(groups)
        groups[key] = index
    return index


def relayout_consumer_costs(
    consumer_op,
    consumer_divs,
    parent,
    candidates,
    cost_params: CostParams,
    *,
    program: LoopProgram,
):
    """Reuse the execution model to shortlist copies feeding this consumer.

    Price this input in LX and the remaining arguments in HBM. The solver
    still decides their actual placement and prices complete bundles.
    Extract once per consumer division, not once per source/destination pair.
    """
    from torch_spyre._inductor.cost_model import predict_ops
    from torch_spyre._inductor.cost_features import extract_op_features
    from torch_spyre._inductor.scratchpad.sa_cooptimizer import _work_slices

    is_lx = {dep.name: False for dep in op_read_writes(consumer_op).reads}
    is_lx[consumer_op.get_name()] = False
    is_lx[parent] = True
    candidate_work_slices = [
        _work_slices(consumer_op, division) for division in consumer_divs
    ]
    # The same op under every division: what its reads alone decide (their
    # device coordinates and contiguous axes) is memoized by the feature
    # extractor, so only the division-dependent part is recomputed.
    return {
        j: float(
            predict_ops(
                [
                    extract_op_features(
                        consumer_op,
                        _work_slices(consumer_op, consumer_divs[j]),
                        program=program,
                        is_lx=is_lx,
                        candidate_work_slices=candidate_work_slices,
                    )
                ],
                params=cost_params,
            )
        )
        for j in sorted({c.consumer_division for c in candidates})
    }

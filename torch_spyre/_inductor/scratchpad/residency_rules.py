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


from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional, Protocol


class ResidencyChecks(Protocol):
    def op_allowed(self) -> Optional[str]: ...
    def sized(self) -> Optional[str]: ...
    def empty(self) -> Optional[str]: ...
    def mutation(self) -> Optional[str]: ...
    def advancing(self) -> Optional[str]: ...
    def restickify(self) -> Optional[str]: ...
    def extern(self) -> Optional[str]: ...
    def multi_output_extern(self) -> Optional[str]: ...
    def collective(self) -> Optional[str]: ...
    def indirect(self) -> Optional[str]: ...
    def dtype_alias(self) -> Optional[str]: ...
    def reinterpret_output(self) -> Optional[str]: ...
    def mutated_output(self) -> Optional[str]: ...
    def partial_read(self) -> Optional[str]: ...
    def core_division(self) -> Optional[str]: ...
    def untiled(self) -> Optional[str]: ...
    def back_gap(self) -> Optional[str]: ...
    def loop_carry(self) -> bool: ...
    def drain(self) -> bool: ...
    def prefix_gather(self) -> bool: ...
    def local_subrange(self) -> bool: ...


@dataclass(frozen=True)
class ResidencyException:
    name: str
    certificate: str
    proves: Callable[[ResidencyChecks], bool]
    requires: tuple[str, ...]
    tests: tuple[str, ...]


@dataclass(frozen=True)
class ResidencyRule:
    name: str
    reason: str
    check: Callable[[ResidencyChecks], Optional[str]]
    requires: tuple[str, ...]
    why: str
    tests: tuple[str, ...]
    exceptions: tuple[ResidencyException, ...] = ()


PREFIX_GATHER = ResidencyException(
    "Zero-offset linear prefix",
    "prefix_lx_gather_source",
    lambda c: c.prefix_gather(),
    (
        "one reader and one writer",
        "full-backing served copy",
        "physical stride preserved",
        "unsplit K",
        "disjoint LX spans",
    ),
    (
        "test_prefix_lx_contraction_requires_exact_backing_stride",
        "test_prefix_linear_reads_a_separate_full_backing_lx_gather",
        "test_prefix_linear_without_served_copy_spills_the_source",
        "test_prefix_linear_scheduler_demotion_retains_valid_hbm_clone",
        "test_prefix_lx_contraction_requires_exact_backing_stride[second_reader]",
    ),
)

# This order is the allocator's first-failure contract. Keep checks lazy.
BUFFER_RESIDENCY_RULES = (
    ResidencyRule(
        "op_allowed",
        "op not allowed",
        lambda c: c.op_allowed(),
        ("supported producer",),
        (
            "Only supported computed outputs can be placed. Mutation layouts use "
            "external storage; the debug flag only bypasses the operation-name "
            "denylist."
        ),
        (
            "TestLoopCarryLxEligibility",
            "test_buffer_residency_adapter_rejection_strings",
        ),
    ),
    ResidencyRule(
        "sized",
        "unsized (no device layout)",
        lambda c: c.sized(),
        ("computable footprint",),
        ("Without a device layout, the allocator cannot measure the LX footprint."),
        (
            "TestEmptyLxEligibility",
            "test_buffer_residency_adapter_rejection_strings",
        ),
    ),
    ResidencyRule(
        "empty",
        "empty tensor",
        lambda c: c.empty(),
        ("nonempty output",),
        ("A zero-sized tensor needs no LX reservation."),
        ("TestEmptyLxEligibility",),
    ),
    ResidencyRule(
        "mutation",
        "mutation target",
        lambda c: c.mutation(),
        ("no mutation target",),
        (
            "Offset writes cannot use one fixed LX base. A counted-loop carry is "
            "accepted only when the solver also chooses its update division."
        ),
        ("TestLoopCarryLxEligibility",),
        (
            ResidencyException(
                "Counted-loop carry",
                "_is_loop_carry_storage",
                lambda c: c.loop_carry(),
                ("joint division choice",),
                ("TestLoopCarryLxEligibility",),
            ),
        ),
    ),
    ResidencyRule(
        "advancing",
        "tiled (advancing)",
        lambda c: c.advancing(),
        ("fixed LX address",),
        (
            "LX addresses cannot use affine.apply symbols. The write or read "
            "advances per tile; the loop node supplies the tile geometry."
        ),
        (
            "TestLoopCarryLxEligibility",
            "test_buffer_residency_adapter_rejection_strings",
        ),
    ),
    ResidencyRule(
        "restickify",
        "read by restickify",
        lambda c: c.restickify(),
        ("fixed divisions agree or exact local-read proof",),
        (
            "A transposed or uncertified local read may cross cores. The joint "
            "solver checks each candidate division, so the committed-division "
            "barrier can reject a valid candidate (#4655)."
        ),
        ("test_buffer_residency_adapter_rejection_strings",),
    ),
    ResidencyRule(
        "extern",
        "extern kernel user or live across extern kernel",
        lambda c: c.extern(),
        ("extern boundary protected",),
        (
            "Extern kernels read HBM. PR #3683 added this guard; "
            "enable_lx_context_switching uses LxContextSwitchingPass to dump and "
            "restore LX around the call."
        ),
        ("test_buffer_residency_adapter_rejection_strings",),
    ),
    ResidencyRule(
        "multi_output_extern",
        "live across multi-output extern kernel",
        lambda c: c.multi_output_extern(),
        ("multi-output boundary protected",),
        (
            "Multi-output extern calls need HBM under either flag setting. "
            "LxContextSwitchingPass does not bracket them; the earlier extern guard "
            "handles the disabled case."
        ),
        ("test_buffer_residency_adapter_rejection_strings",),
    ),
    ResidencyRule(
        "collective",
        "read by a collective",
        lambda c: c.collective(),
        ("collective reads HBM",),
        (
            "Collectives read and reduce their operand in HBM. "
            "LxContextSwitchingPass does not bracket them, and the extern guard "
            "handles the disabled case (#6563)."
        ),
        ("test_buffer_residency_adapter_rejection_strings",),
        (
            ResidencyException(
                "Drained loop carry",
                "validated_drain_plans",
                lambda c: c.drain(),
                ("collective repointed at the drain",),
                ("test_a_returned_carry_reduced_in_place_drains_with_its_collective",),
            ),
        ),
    ),
    ResidencyRule(
        "indirect",
        "index tensor or indirectly accessed",
        lambda c: c.indirect(),
        ("direct addressing",),
        ("Data-dependent indices and the values they address resolve through HBM."),
        ("test_buffer_residency_adapter_rejection_strings",),
    ),
    ResidencyRule(
        "dtype_alias",
        "dtype alias or its base",
        lambda c: c.dtype_alias(),
        ("own wrapper tensor",),
        (
            "A view between dtype widths names its base's storage; kernels reach "
            "each side through its own HBM tensor."
        ),
        ("test_buffer_residency_adapter_rejection_strings",),
    ),
    ResidencyRule(
        "reinterpret_output",
        "graph output is a ReinterpretView",
        lambda c: c.reinterpret_output(),
        ("rewritable output clone",),
        ("A boundary output clone cannot rewrap a ReinterpretView."),
        ("test_buffer_residency_adapter_rejection_strings",),
    ),
    ResidencyRule(
        "mutated_output",
        "graph output mutated after production",
        lambda c: c.mutated_output(),
        ("output clone sees final value",),
        (
            "An output clone placed after its producer would copy a stale value "
            "before a later mutation. Only a validated drain plan moves that clone "
            "after the counted loop."
        ),
        ("TestLoopCarryLxEligibility",),
        (
            ResidencyException(
                "Validated output drain",
                "validated_drain_plans",
                lambda c: c.drain(),
                ("clone follows counted loop",),
                ("TestLoopCarryLxEligibility",),
            ),
        ),
    ),
    ResidencyRule(
        "partial_read",
        "partial/offset read",
        lambda c: c.partial_read(),
        ("complete read",),
        (
            "Sliced or multi-offset LX reads can address the wrong data. A "
            "certified zero-offset prefix needs a served full-backing gather."
        ),
        ("test_buffer_residency_adapter_rejection_strings",),
        (
            PREFIX_GATHER,
            ResidencyException(
                "Contained local read",
                "local_lx_subrange_source",
                lambda c: c.local_subrange(),
                (
                    "rollout enabled",
                    "compact materializer or certified cache scatter",
                    "storage and lifetime permission",
                    "exact local byte coverage",
                ),
                ("test_registry_exception_keeps_later_guards",),
            ),
        ),
    ),
    ResidencyRule(
        "core_division",
        "core div mismatch: ...",
        lambda c: c.core_division(),
        ("compatible fixed division",),
        (
            "Fixed divisions must agree across users. The joint solver chooses "
            "compatible divisions instead of rejecting a provisional mismatch."
        ),
        ("test_buffer_residency_adapter_rejection_strings",),
    ),
    ResidencyRule(
        "untiled",
        "graph output (no clone); no consumer reads it from LX",
        lambda c: c.untiled(),
        ("untiled reuse or boundary clone",),
        (
            "Without a boundary clone, a graph output must land in HBM. Residency "
            "also saves no reads when no read would be served from LX. With the "
            "division fixed first, a read counts once per loop trip that re-reads "
            "the same data and once if it walks the buffer (served_reads_by_buffer); "
            "the co-optimizing planner counts one read per use (#7373)."
        ),
        (
            "TestLoopCarryLxEligibility",
            "test_buffer_residency_adapter_rejection_strings",
        ),
    ),
    ResidencyRule(
        "back_gap",
        "lx back gap",
        lambda c: c.back_gap(),
        ("no unsupported LX gap",),
        (
            "A generic LX back gap can misaddress a read. The prefix exception "
            "needs a full-backing copy, an unsplit-K reader and a uniform per-core "
            "gap."
        ),
        (
            "test_prefix_linear_reads_a_separate_full_backing_lx_gather",
            "test_buffer_residency_adapter_rejection_strings",
        ),
        (PREFIX_GATHER,),
    ),
)


def buffer_residency_reason(checks: ResidencyChecks) -> Optional[str]:
    for rule in BUFFER_RESIDENCY_RULES:
        reason = rule.check(checks)
        if reason is not None and not any(
            exception.proves(checks) for exception in rule.exceptions
        ):
            return reason
    return None


def residency_rules_markdown() -> str:
    """Generate the output-buffer table from the checks used by the allocator."""
    lines = [
        "| Rule / reason label | Why | Requires | Exceptions / certificate | Covering tests |",
        "|---|---|---|---|---|",
    ]
    for rule in BUFFER_RESIDENCY_RULES:
        exceptions = (
            "; ".join(
                f"{e.name}: `{e.certificate}` ({', '.join(e.requires)})"
                for e in rule.exceptions
            )
            or "None"
        )
        tests = tuple(
            dict.fromkeys(
                rule.tests + tuple(test for e in rule.exceptions for test in e.tests)
            )
        )
        lines.append(
            f"| `{rule.reason}` | {rule.why} | {', '.join(rule.requires)} | "
            f"{exceptions} | {'; '.join(f'`{t}`' for t in tests)} |"
        )
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class TransferCertificate:
    """Describe transfer and shortlist checks; these rows never dispatch admission."""

    name: str
    certificate: str
    requires: str
    predicate_tests: tuple[str, ...]
    integration_tests: tuple[str, ...]


_CACHE_HANDOFF_E2E = (
    "test_solver_relayout_e2e.py::test_attention_cache_transpose_handoff"
)

TRANSFER_CERTIFICATES = (
    TransferCertificate(
        "Full-replica gather",
        "torch_spyre._inductor.scratchpad.lx_relayout._movement_supported",
        "ownership flag ON; complete source partition; one destination slice; "
        "uniform fan-in/out; all source fragments; shuffle fan-in budget",
        (
            "test_work_division_hint.py::test_full_replica_movement_tracks_ownership_flag",
            "test_work_division_hint.py::test_movement_rule_reads_the_owner_maps",
        ),
        (_CACHE_HANDOFF_E2E,),
    ),
    TransferCertificate(
        "Full-replica shortlist reservation",
        "torch_spyre._inductor.scratchpad.allocator.CoOptimizingAllocator._cap_relayout_groups",
        "ownership flag ON; cheapest priced full replica; an existing unpinned "
        "slot; sibling pins, prices and cap preserved; solver may decline the copy",
        (
            "test_solver_relayout_decision.py::test_relayout_full_replica_preserves_sibling_pins",
        ),
        (_CACHE_HANDOFF_E2E,),
    ),
    TransferCertificate(
        "Updated-input cache snapshot",
        "torch_spyre._inductor.scratchpad.lx_relayout._is_activation_source",
        "earlier direct cache mutation; immutable restickified snapshot; "
        "original cache load and dependencies preserved",
        (
            "test_work_division_hint.py::test_lx_relayout_activation_policy_is_source_wide",
        ),
        (_CACHE_HANDOFF_E2E,),
    ),
    TransferCertificate(
        "Fewer-core complete partitions",
        "torch_spyre._inductor.scratchpad.lx_relayout.core_domain_rejection",
        "integral core ratio; complete disjoint partitions; "
        "larger domain uses every compute core; physical spans stay separate",
        (
            "test_solver_relayout_candidates.py::test_consumer_rules_are_shared_with_the_committed_collector",
        ),
        ("test_solver_relayout_e2e.py::test_k_projection_rope_complete_contraction",),
    ),
    TransferCertificate(
        "Completed-reduction transfer routes",
        "torch_spyre._inductor.scratchpad.lx_relayout.derive_completed_reduction_routes",
        "one supported split reduction; every output group has each reduction "
        "position once; the last-position cores alone supply finished values; "
        "complete destination coverage and an integral core-count ratio; "
        "the committed plan retains the candidate's finishing cores",
        (
            "test_work_division_hint.py::"
            "test_completed_reduction_finisher_is_the_last_position_not_the_last_core",
            "test_work_division_hint.py::"
            "test_completed_reduction_serves_any_destination_that_divides_the_source",
            "test_work_division_hint.py::"
            "test_completed_reduction_serves_uneven_fan_in_and_fan_out",
        ),
        (
            "test_work_division_hint.py::"
            "test_split_k_result_reaches_a_consumer_on_other_cores",
            "test_work_division_hint.py::"
            "test_split_reduction_result_reaches_a_consumer_with_the_same_ownership",
            "test_work_division_hint.py::"
            "test_completed_result_serves_two_pointwise_consumers",
        ),
    ),
    TransferCertificate(
        "Persistent external cache scatter",
        "torch_spyre._inductor.scratchpad.lx_relayout._persistent_scatter_consumer",
        "fresh immutable matmul source; one external indirect overwrite; "
        "no source alias or cache read; mutation order and lifetime preserved",
        (
            "test_solver_relayout_candidates.py::test_persistent_scatter_requires_independent_immutable_source",
        ),
        (
            "test_solver_relayout_e2e.py::test_v_projection_cache_handoff_preserves_persistent_alias",
        ),
    ),
    TransferCertificate(
        "Post-loop sum of a loop carry",
        "torch_spyre._inductor.scratchpad.lx_relayout._relayout_consumer_kind_supported",
        "co-optimizing solve that decides relayouts; carry storage with an FX "
        "origin and no writer after its loop; a sum outside every loop; in-loop "
        "accesses keep the carry's own ownership; movement, capacity and price "
        "gates unchanged",
        (
            "test_solver_relayout_candidates.py::test_a_sum_takes_a_relayout_only_from_a_loop_carry",
            "test_solver_relayout_candidates.py::test_an_edge_needs_an_fx_origin_at_both_ends",
            "test_solver_relayout_candidates.py::test_a_sum_the_program_puts_in_a_loop_takes_no_relayout",
            "test_solver_relayout_candidates.py::test_a_post_loop_sum_of_a_carry_is_a_supported_consumer",
        ),
        (
            "test_solver_relayout_e2e.py::test_post_loop_sum_reads_a_relayout_of_a_grouped_carry",
        ),
    ),
    TransferCertificate(
        "Contained local LX read",
        "torch_spyre._inductor.scratchpad.lx_relayout.local_lx_emission_contract",
        "ownership flag ON; shared graph and compact-read geometry gate; "
        "same-core byte certificate; fresh final access; disjoint live allocations",
        (
            "test_lx_read_contracts.py::test_stale_or_unsafe_final_facts_are_rejected",
            "test_work_division_hint.py::test_local_read_rollout_declines_before_graph_access",
        ),
        (
            "test_solver_relayout_e2e.py::test_gate_up_full_parent_repartition",
            "test_solver_relayout_e2e.py::test_gate_up_halves_read_the_matmul_output_in_place",
        ),
    ),
    TransferCertificate(
        "Full-parent copy for local subranges",
        "torch_spyre._inductor.scratchpad.lx_relayout.materialize_lx_relayouts",
        "complete parent copied once per destination group; every partial reader "
        "re-certified against the destination view; positive disjoint LX spans",
        (
            "test_subrange_transfer.py::test_gate_up_siblings_have_distinct_copy_identity",
            "test_solver_relayout_decision.py::test_copy_is_sized_by_the_destination_span_not_the_source_share",
        ),
        ("test_solver_relayout_e2e.py::test_gate_up_full_parent_repartition",),
    ),
    TransferCertificate(
        "Pointwise persistent-scatter materializer",
        "torch_spyre._inductor.scratchpad.lx_relayout._pointwise_scatter_materializer",
        "ownership flag ON; one certified compact parent subrange; complete "
        "scatter read; persistent-scatter storage, alias and ordering checks",
        (
            "test_solver_relayout_candidates.py::test_pointwise_scatter_materializer_admission",
        ),
        (),
    ),
    TransferCertificate(
        "Direct cache-snapshot subrange read",
        "torch_spyre._inductor.scratchpad.lx_relayout._local_lx_scatter_geometry",
        "single-writer complete immutable snapshot; one direct partial read; "
        "other reads are scatter indices; standard 128-byte sticks; "
        "zero inner origin and exact rectangle size; external mutation target "
        "and final same-core ownership checks preserved",
        (
            "test_solver_relayout_candidates.py::test_direct_cache_snapshot_scatter_geometry",
        ),
        (),
    ),
    TransferCertificate(
        "Factored ownership",
        "torch_spyre._inductor.slice_ownership.factor_slice_axis",
        "exact zero-origin dense product; independent digits; "
        "complete rectangular slices; no address rewrite or storage permission",
        ("test_work_division_hint.py::test_factored_slice_rejects_inexact_products",),
        ("test_solver_relayout_e2e.py::test_k_projection_rope_complete_contraction",),
    ),
)


def transfer_certificates_markdown() -> str:
    """List certificates outside the ordered residency/projection dispatch."""
    lines = [
        "| Certificate | Function | Requires | Predicate tests | Integration tests |",
        "|---|---|---|---|---|",
    ]
    for row in TRANSFER_CERTIFICATES:
        tests = [
            "; ".join(f"`{test}`" for test in group) or "None"
            for group in (row.predicate_tests, row.integration_tests)
        ]
        lines.append(
            f"| {row.name} | `{row.certificate}` | {row.requires} | "
            f"{tests[0]} | {tests[1]} |"
        )
    return "\n".join(lines) + "\n"

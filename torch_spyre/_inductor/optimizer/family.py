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

"""The settings a solve runs under, and what a solver family records about the model
it built: which rule each constraint came from, and which table entries a rule
pruned."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from torch_spyre._inductor import config

# What a rule is called in a count when no rule can be named for the constraints.
UNATTRIBUTED = "unattributed"


@dataclass(frozen=True)
class Provenance:
    """Which rule or pinned field the model's constraints ``first`` to
    ``first + count - 1`` came from, and the node, edge or buffer they are about."""

    subject: str
    rule: str
    first: int
    count: int


@dataclass(frozen=True)
class Pruned:
    """A table a rule cut down: ``kept`` of its ``of`` entries were left."""

    subject: str
    rule: str
    table: str
    kept: int
    of: int


def constraints_by_rule(provenance: Sequence[Provenance], total: int) -> dict[str, int]:
    """How many of the model's ``total`` constraints each rule posted. The ones no
    rule is recorded for are counted as ``UNATTRIBUTED``."""
    counts: Counter[str] = Counter()
    for entry in provenance:
        counts[entry.rule] += entry.count
    named = sum(counts.values())
    if total > named:
        counts[UNATTRIBUTED] += total - named
    return dict(counts.most_common())


def pruned_by_rule(pruned: Sequence[Pruned]) -> dict[str, tuple[int, int]]:
    """For each rule, the entries it left and the entries there were, over every
    table it cut."""
    kept: Counter[str] = Counter()
    of: Counter[str] = Counter()
    for entry in pruned:
        kept[entry.rule] += entry.kept
        of[entry.rule] += entry.of
    return {rule: (kept[rule], of[rule]) for rule in of}


def describe(
    provenance: Sequence[Provenance], pruned: Sequence[Pruned], total: int
) -> str:
    """The rules behind a model, for the message of a solve that found no plan."""
    posted = ", ".join(
        f"{rule} {count}"
        for rule, count in constraints_by_rule(provenance, total).items()
    )
    cut = ", ".join(
        f"{rule} {kept} of {of}" for rule, (kept, of) in pruned_by_rule(pruned).items()
    )
    return (
        f"constraints by rule: {posted or 'none'}; table entries kept: {cut or 'none'}"
    )


@dataclass(frozen=True)
class SolveSettings:
    """How hard a family tries: the time it may take, the workers it may use, and
    whether the run must repeat."""

    time_limit_seconds: float | None = None
    workers: int = 1
    deterministic: bool = False

    @classmethod
    def from_config(cls) -> "SolveSettings":
        import torch

        return cls(
            time_limit_seconds=config.cpsat_time_limit_seconds,
            workers=config.get_cpu_count(),
            deterministic=torch.are_deterministic_algorithms_enabled(),
        )

    @property
    def search_workers(self) -> int:
        """One worker when the run must repeat: the portfolio's winner varies."""
        return 1 if self.deterministic else self.workers

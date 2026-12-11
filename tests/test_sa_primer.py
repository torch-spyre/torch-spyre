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


import pytest

from torch_spyre._inductor import config
from torch_spyre._inductor.scratchpad.firstfit_bestfit_solver import (
    BestFitLayoutSolver,
    FirstFitLayoutSolver,
)
from torch_spyre._inductor.scratchpad.sa_cooptimizer import _primer_class


def test_the_primer_defaults_to_first_fit():
    assert config.sa_coopt_primer == "firstfit"
    assert _primer_class() is FirstFitLayoutSolver


@pytest.mark.parametrize(
    "name,packer",
    [("firstfit", FirstFitLayoutSolver), ("bestfit", BestFitLayoutSolver)],
)
def test_the_primer_setting_names_the_packer(name, packer):
    with config.patch({"sa_coopt_primer": name}):
        assert _primer_class() is packer


def test_an_unknown_primer_names_the_two_packers():
    with config.patch({"sa_coopt_primer": "greedy"}):
        with pytest.raises(ValueError, match="firstfit.*bestfit"):
            _primer_class()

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

"""Public ops for torch_spyre.

The discrete Fourier transforms (``fft`` / ``ifft`` / ``fft2`` / ``ifft2`` /
``fftn`` / ``ifftn``) live in :mod:`torch_spyre.ops._fft` and are re-exported
here lazily: importing another ``torch_spyre.ops`` submodule (e.g. the eager
path) does not load ``_fft`` or its ``torch``/``os`` imports and matrix caches.

The stateless per-row random numbers (``stateless_rng_keys`` /
``stateless_uniform``) live in :mod:`torch_spyre.ops._stateless_rng` and are
re-exported the same way, and so is the Gumbel-max sampler (``gumbel_max``)
from :mod:`torch_spyre.ops._gumbel_max`.
"""

_FFT = ["fft", "ifft", "fft2", "ifft2", "fftn", "ifftn"]
_RNG = ["stateless_rng_keys", "stateless_uniform"]
_SAMPLING = ["gumbel_max"]
__all__ = _FFT + _RNG + _SAMPLING


def __getattr__(name: str):
    if name in _FFT:
        from . import _fft

        return getattr(_fft, name)
    if name in _RNG:
        from . import _stateless_rng

        return getattr(_stateless_rng, name)
    if name in _SAMPLING:
        from . import _gumbel_max

        return getattr(_gumbel_max, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    # Keep the real submodules (eager, fallbacks, ...) visible alongside the
    # lazily re-exported names, so tab-completion is not narrowed to __all__.
    return sorted(set(globals()) | set(__all__))

# Torch Spyre Device Enablement

This project contains the PyTorch layer C++ and Python code for supporting the [IBM Spyre device](./docs/source/architecture/spyre_accelerator.md) as a new device, named `spyre`, in PyTorch.

## Documentation

Full documentation: <https://torch-spyre.readthedocs.io/>

To build the docs locally:

```bash
pip install -r docs/requirements.txt
cd docs && make html
```

See the [Documentation Contributor Guide](./docs/README.md) for details.

## Setup and Build

Building this project currently requires a development build of the IBM Spyre Software Stack.
Internal build instructions are available to IBM employees through internal documentation channels.

### OR-Tools on s390x and ppc64le

torch-spyre depends on [OR-Tools](https://pypi.org/project/ortools/) (`ortools>=9.0`) on every
architecture: the default LX layout solver uses its CP-SAT solver, and a default compile fails
without it. PyPI publishes no OR-Tools wheel for s390x or ppc64le, and no source distribution,
so on those two architectures it cannot be resolved from PyPI.

Install OR-Tools before torch-spyre, either from a package index that provides a wheel for your
platform or from a wheel you build following the
[OR-Tools source build instructions](https://developers.google.com/optimization/install/python/source_linux)
(s390x support is under review upstream in
[google/or-tools#5373](https://github.com/google/or-tools/pull/5373)). pip then accepts the
installed `ortools` for torch-spyre's requirement. `uv sync` from this repository's `uv.lock`
pins the PyPI release, which has no wheel for these architectures, and by default removes
packages the lock does not install; add `--inexact --no-install-package ortools` to keep the
`ortools` you installed.

## How to Try It Out

Non-interactive, simple script:

```bash
python3 docs/source/user_guide/examples/tensor_allocate.py

python3 docs/source/user_guide/examples/softmax.py
```

Run torch-spyre tests

```bash
make # (or make help)
make tests
```

You can override which configs to run and pass extra pytest flags via `TEST_CONFIGS` and `PYTEST_ARGS`:
For full details and options to run tests see the [Test Framework Runner guide](tests/docs/test_framework_instructions.md).

Interactive:

```
python3
>>> import torch
>>> x = torch.tensor([1,2], dtype=torch.float16, device="spyre")
>>> x.device
device(type='spyre', index=0)
```

Controlling logging:

* `TORCH_SPYRE_DEBUG=1` to enable debug logging
* `TORCH_SPYRE_DOWNCAST_WARN=0` to disable downcast warning (accept: 0/1, true/false, on/off)
* `SPYRE_INDUCTOR_LOG=1` to enable Spyre Inductor logging
* `SPYRE_INDUCTOR_LOG_LEVEL=DEBUG` to set Spyre Inductor log verbosity (DEBUG, INFO, WARNING, ERROR)
* `DT_DEEPRT_VERBOSE=-1` to reduce Spyre stack logging
* `DTLOG_LEVEL=error` to reduce Spyre stack logging

For more debugging techniques, check out the [debugging guide](https://torch-spyre.readthedocs.io/en/latest/user_guide/debugging/index.html).

## Description

This implementation of a PyTorch backend for IBM Spyre device is based on the self-contained example of a PyTorch out-of-tree backend leveraging the "PrivateUse1" backend from core. For that project, you can visit this [link](https://github.com/pytorch/pytorch/tree/v2.9.1/test/cpp_extensions/open_registration_extension).

Unlike open_registration_extension, most of the code for this will be done in C++ utilizing the lower level spyre repositories.

## Folder Structure

This project contains 2 main folders for development:

* `torch_spyre`: This will contain all required Python code to enable eager (currently this is being updated). This [link](https://github.com/pytorch/pytorch/tree/v2.9.1/test/cpp_extensions/open_registration_extension) describes the design principles we follows. For the most part, all that will be necessary from a Python standpoint is registering the device with PrivateUse1.

* `torch_spyre/csrc`: This will be where all of the Spyre-specific implementations of PyTorch tensor ops / management functions will be.

## Profiling

Profiling support is under active development. See `torch_spyre/profiler/`.
AIUPTI activity-tracing support is built directly into `torch_spyre`'s
native extension (gated by the `USE_SPYRE_PROFILER` build flag, on by
default); no separate wheel install is required.

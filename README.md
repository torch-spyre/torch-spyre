# Torch Spyre Device Enablement

[![CI](https://img.shields.io/badge/CI-PyTorch%20HUD-blue)](https://hud.pytorch.org/crcr/torch-spyre/torch-spyre)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](./LICENSE.txt)
[![Release](https://img.shields.io/github/v/release/torch-spyre/torch-spyre)](https://github.com/torch-spyre/torch-spyre/releases)
[![Python](https://img.shields.io/badge/python-%3E%3D3.11-blue)](https://www.python.org/)

This project contains the PyTorch layer C++ and Python code for supporting the [IBM Spyre device](./docs/source/architecture/spyre_accelerator.md) as a new device, named `spyre`, in PyTorch.

## Why Torch-Spyre?

The [IBM Spyre Accelerator](./docs/source/architecture/spyre_accelerator.md) is a
purpose-built AI inference accelerator available on IBM Z, LinuxONE, and Power
systems. Each card delivers **300+ TOPS at 75W** using 32 AI cores and up to 128 GB
of LPDDR5 memory.

**Torch-Spyre** registers Spyre as a first-class PyTorch device (`"spyre"`), so
standard PyTorch models run on Spyre hardware without model code changes — the same
`torch.compile` workflow you use for CUDA or CPU targets Spyre instead.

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

## Releases

Torch-Spyre follows [semantic versioning](https://semver.org/) (`MAJOR.MINOR.PATCH`).
Releases are published as [GitHub Releases](https://github.com/torch-spyre/torch-spyre/releases).

**PyTorch Compatibility:**

| Torch-Spyre | PyTorch   | Python |
|-------------|-----------|--------|
| v0.5.x      | ~= 2.13.0 | ≥ 3.11 |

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

## Maintainers

Torch-Spyre is maintained by the [Torch-Spyre Core Team](https://github.com/torch-spyre).
See [MAINTAINERS.md](./MAINTAINERS.md) for the current maintainer list and
[CODEOWNERS](./CODEOWNERS) for area-specific ownership.
The project's governance policy is documented in [GOVERNANCE.md](./GOVERNANCE.md).

## License

Torch-Spyre is licensed under the [Apache License 2.0](./LICENSE.txt).

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](./CONTRIBUTING.md) for guidelines on
how to get involved, submit changes, and run the development workflow.

Please note that this project follows a [Code of Conduct](./CODE_OF_CONDUCT.md).
By participating you are expected to uphold its terms.

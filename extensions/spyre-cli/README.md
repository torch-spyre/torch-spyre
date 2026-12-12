# spyre-cli

## Install

Needs a working Spyre stack environment.

```
git clone ...
uv pip install .
```

## CLI

If the folder carries a `launch_spec.json` (written by the compiler into
`spyreCodeDir/`), there is nothing to type — the tensors are built from it:

```
spyre launch <folder with spyreCode>
```

Otherwise, describe the tensors positionally:

```
spyre launch -i 10x512@fp16 -i 10x512@fp16 -o 10x512@fp16 <folder with spyreCode>
```

The inputs and outputs are of the form `"axbxc@d"`, where:

1. the first part is the tensor dimension info.
2. d specifies the dtype short form, like "fp16", "fp32" or "bf16".

Given both a spec and explicit `-i`/`-o`, the arguments are **checked** against
the spec and the launch is refused if they disagree:

```
$ spyre launch -i 512x10@fp16 -i 10x512@fp16 -o 10x512@fp16 <folder>
ValueError: the tensors given do not match what this kernel expects:
  - arg 0 (input): expected shape [10, 512], got [512, 10] -- same extents in a
    different order (transposed?)
```

A kernel whose bundle takes a caller-supplied pool tensor records its size in the
spec, and `spyre launch` allocates and prepends it. Passing `-i`/`-o` alone for
such a kernel is refused, since the pool is not one of the listed arguments.

### Ops compiled against a specific device layout

Some ops are compiled against a particular packing along the sticks rather than
the default arrangement — a depthwise conv2d, for instance, puts the channels in
one stick, which the caller sets with `.to(device_layout=SpyreTensorLayout(...))`.
The spec records that layout per argument, and `spyre launch` allocates each
tensor with it, so:

```
spyre launch <folder with a dwconv spyreCode>
```

is enough. Shape and dtype alone are **not**: they match the default arrangement
exactly, so a tensor built without the layout launches fine and returns wrong
data. For that reason `-i`/`-o` are also checked against the recorded layout and
refused when they disagree:

```
$ spyre launch -i 1x64x32x32@fp16 -i 64x1x3x3@fp16 -o 1x64x30x30@fp16 <folder>
ValueError: the tensors given do not match what this kernel expects:
  - arg 0 (input): expected layout device_size=[32, 32, 1, 1, 64]
    stride_map=[32, 1, 0, 65536, 1024], got device_size=[64, 32, 1, 1, 64]
    stride_map=[1024, 32, 32, 0, 1] -- the tensor is packed differently along
    the sticks, so the launch would return wrong data
```

There is no way to express a device layout through `-i`/`-o`, so such a kernel is
launched from its spec.

For a kernel with a symbolic dimension, bind it:

```
spyre launch --bind s0=128 <folder with spyreCode>
```

### Without a launch spec

A folder compiled before the spec existed, or by a build that does not write one,
still launches from `-i`/`-o` exactly as before — but nothing is checked, so the
constraints listed under [SDK](#sdk) apply.

### A folder compiled by a different torch-spyre

The spec records the torch-spyre version that compiled the folder. Launched by a
different one, the folder still runs, with a warning:

```
$ spyre launch <folder>
LaunchSpecVersionWarning: <folder>: compiled by torch-spyre 0.5.0.dev1+gdeadbeef,
but this is torch-spyre 0.6.0.dev858+HEAD.g03667ed7; slot kinds and layouts can
differ between versions, so check the results
```

What a runtime slot or a layout name means can change between versions, so check
the results, or recompile the folder with the torch-spyre you run. A spec with no
version recorded loads without a warning. `spyre_cli.load_kernelspec` warns the
same way; to make it an error in a script:

```
import warnings
from spyre_cli.launch_spec import LaunchSpecVersionWarning

warnings.simplefilter("error", LaunchSpecVersionWarning)
```

## SDK

Example, in a folder with the "spyreCode" for a torch.add operation:

```
import torch
import spyre_cli

a = torch.ones([512, 1024], device="spyre", dtype=torch.float16)
b = torch.ones([512, 1024], device="spyre", dtype=torch.float16)
c = torch.empty([512, 1024], device="spyre", dtype=torch.float16)

runner = spyre_cli.launch(a, b, c)

print(c.cpu())
```

Bind the return value and keep it in scope until the outputs have been read
back. Dropping it frees the JobPlan while the launch is still in flight, and the
device then reports what looks like a hardware error.

`spyre_cli.launch` takes the tensors you hand it. From the folder's launch spec
it reads only the runtime-slot descriptors, so that each slot is resolved by
its kind, and the version it was compiled with; it does not check the tensors
against the spec, so on this path:

1. You need to pass the right input and output list.
2. If the shapes don't match, there is no error - the code will silently work.
3. The same goes for a device layout, which is easier to get wrong: shape and
   dtype can be right while the packing along the sticks is not.

The spec API reports all three, and is what `spyre launch` itself uses.

### Reading what an artifact requires

```
import torch  # before torch_spyre, which torch loads as a backend extension
import spyre_cli

spec = spyre_cli.load_kernelspec(folder)     # None when the folder has no spec
for arg in spec.args:
    print(arg.arg_index, arg.role, arg.shape, arg.dtype, arg.layout)

problems = spyre_cli.check_tensors_against_spec(spec, [a, b, c])
if problems:
    raise ValueError("\n".join(problems))
```

`check_tensors_against_spec` is for tensors you made yourself — loaded from a
file, carried over from an eager run, or allocated before you consulted the
spec. Tensors that came from `tensors_from_spec` need no check, since the spec
is what they were built from. Problems come back as a list rather than an
exception, so the policy stays with you.

### Letting the spec allocate, while you supply the data

Allocation and initialization are separate calls, so the spec can decide the
parts you cannot reconstruct -- shape, dtype and especially the device layout --
while the values stay yours:

```
import torch
import spyre_cli

spec = spyre_cli.load_kernelspec(folder)
tensors = spyre_cli.tensors_from_spec(spec)      # allocated, uninitialised

# your own data, in arg_index order
tensors[0].copy_(my_a)
tensors[1].copy_(my_b)

runner = spyre_cli.launch(*tensors, path=folder)
print(tensors[2].cpu())
```

`tensors_from_spec` allocates only. Nothing writes to the inputs afterwards, so
what you put there is what the kernel sees. Each tensor has the host strides
the compiled graph used, which are not always contiguous (a transposed input,
for instance); `copy_` writes it from a host tensor of any strides.

`spyre_cli.default_tensors(spec, tensors)` fills the inputs with ones instead,
which is what `spyre launch <folder>` does when given no data of its own. Ones
tell you a folder loads and runs and nothing about whether it computes -- an add
of ones gives 2.0 everywhere, so any elementwise op touching both inputs looks
plausible, and a transpose or reduction-axis bug is invisible when every element
is identical.

# Supported Operations

This page lists the PyTorch operations that Torch-Spyre supports via
`torch.compile`. Operations are grouped by category.

For details on how operations are implemented and how to add new ones,
see [Adding Operations](../compiler/adding_operations.md).

Runnable scripts for several of these operations are in the examples
directory. See the [attention example](https://github.com/torch-spyre/torch-spyre/blob/main/docs/source/user_guide/examples/attention.py) and the
[flash attention example](https://github.com/torch-spyre/torch-spyre/blob/main/docs/source/user_guide/examples/flash_attention.py) for scaled
dot-product attention, the [RMS norm example](https://github.com/torch-spyre/torch-spyre/blob/main/docs/source/user_guide/examples/rms_norm.py), the
[embedding example](https://github.com/torch-spyre/torch-spyre/blob/main/docs/source/user_guide/examples/embedding.py), and the
[FP8 quantization example](https://github.com/torch-spyre/torch-spyre/blob/main/docs/source/user_guide/examples/fp8.py).

The discrete Fourier transform
([FFT example](https://github.com/torch-spyre/torch-spyre/blob/main/docs/source/user_guide/examples/fft.py))
is a host library function (`torch_spyre.ops.fft` / `ifft` / `fft2` / `ifft2` /
`fftn` / `ifftn`), not a `torch.compile` lowering: it runs the DFT as a real
matmul on device, while the complex packing and the fp16 casts stay on the
host. `torch.fft.*` itself is not supported on the device (it is complex).

Stateless seeded random numbers on the device come from two library functions,
used around and inside a compiled graph:
`torch_spyre.ops.stateless_rng_keys(seeds, offsets)` builds the key tensor of
one call on the host (move it with `.to("spyre")`), and
`torch_spyre.ops.stateless_uniform(keys, cols)` returns `[len(seeds), cols]`
float32 uniforms in (0, 1) inside the graph. Element `[r, j]` depends only on
`seeds[r]`, `offsets[r]` and `j`, so a row draws the same numbers in any batch,
and a narrower draw is a prefix of a wider one, so separate draws in one step
need separate offsets or seeds. For an exponential variate use
`-torch.log1p(-u)`: on the device `-torch.log(u)` is 0 at the largest uniform.
The values may change between releases, for example with a different generator.

## Operations Table

| Operation | Eager | Compiled | Execution | Notes |
|-----------|:-----:|:--------:|-----------|-------|
| **Matrix Operations** | | | | |
| `torch.mm` | Y | Y | Spyre | |
| `torch.matmul` | Y | Y | Spyre | Decomposes to `mm`/`bmm`, both of which have eager kernels |
| `torch.addmm` | Y | Y | Spyre | Decomposed to `mm` + `add` |
| `torch.bmm` | Y | Y | Spyre | |
| `torch._grouped_mm` | Y | Y | Spyre | All four upstream shape variants; the ragged ones pack/`bmm`/unpack with host-computed routing tables. BF16 only; `offs` must be a Spyre tensor; raises if routing is too skewed for the static per-expert capacity. |
| `torch._scaled_mm` | Y | Y | Spyre | Decomposed to `spyre.scaled_mm` (decomposition in `_inductor/decompositions.py`, lowering in `_inductor/lowering.py`); eager dispatch compiles the op through the `COMPILED_OPS` kernel in `ops/eager.py` |
| `torch.ops.spyre.quantscalepertokenfp8` | Y | Y | Spyre | Fused per-token amax + scale computation for FP8 activation quantization |
| `torch.ops.spyre.quantize_fp8_with_scale` | Y | Y | Spyre | Quantize FP16 activation to FP8 using a pre-computed scale (`qfp8ch` layout) |
| `torch.ops.spyre.quantize_weight_fp8_with_scale` | Y | Y | Spyre | Quantize FP16 weight to FP8 using a pre-computed scale (`qfp8wt` layout) |
| `torch.ops.spyre.dequantize_fp8_with_scale` | Y | Y | Spyre | Dequantize FP8 tensor to FP16 using a pre-computed scale |
| `torch.ops.spyre.scaled_bmm` | | Y | Spyre | Compiled-only FP8 batched matmul (3D@2D, 3D@3D, 4D@4D); batched counterpart to `spyre.scaled_mm`. `spyre.bmm_fp8` is the unscaled variant |
| `torch.nn.functional.linear` | Y | Y | Spyre | Decomposed to `matmul` + `add` |
| `torch.conv1d` | Y | Y | Spyre | Lowers through the `conv2d` path (`conv2d_via_bmm_decomp` or the native conv SDSC) |
| `torch.nn.functional.conv2d` | Y | Y | Spyre | Custom decomposition (`conv2d_via_bmm_decomp`) running entirely on device; a native conv2d SDSC path (`lower_convolution`) is also available |
| `torch.nn.functional.avg_pool2d` | | Y | Spyre | Compiled only; custom lowering |
| `torch.nn.functional.max_pool2d` | | Y | Spyre | Compiled only; native maxpool SDSC (`lower_max_pool2d_with_indices`) |
| `torch.tril` | Y | Y | Spyre | Custom decomposition for float16, bfloat16, float32, int32, int64 and bool |
| `torch.triu` | Y | Y | Spyre | Custom decomposition for float16, bfloat16, float32, int32, int64 and bool |
| **Activation Functions** | | | | |
| `torch.nn.functional.softmax` | Y | Y | Spyre | |
| `torch.nn.functional.layer_norm` | Y | Y | Spyre | Custom decomposition |
| `torch.nn.functional.rms_norm` | Y | Y | Spyre | Custom decomposition |
| `torch.nn.functional.gelu` | | Y | Spyre | Compiled only; the `spyre::gelu` custom op has no eager implementation |
| `torch.nn.functional.silu` | Y | Y | Spyre | |
| `torch.nn.functional.relu` | Y | Y | Spyre | |
| `torch.nn.functional.sigmoid` | Y | Y | Spyre | |
| `torch.nn.functional.softplus` | Y | Y | Spyre | Custom op + lowering |
| `torch.nn.functional.dropout` | Y | Y | Spyre | |
| `torch.nn.functional.scaled_dot_product_attention` | Y | Y | Spyre | Custom decomposition (flash-attention-style tiled online softmax) with native grouped-query attention: K/V keep their head count and gain a unit broadcast axis rather than materializing `Hq` copies; auto-registers a PrivateUse1 kernel for eager dispatch |
| `torch.ops.spyre.sliding_window_attention` | | Y | Spyre | Compiled-only custom op; runtime additive mask, causal and non-causal paths, native GQA |
| `torch.ops.spyre.linear_attention` | | Y | Spyre | Compiled-only custom op; chunkwise causal and non-causal linear attention with a carried `[B, H, Dk, Dv]` state. Phase 1: no GQA, no gating or decay (see [Linear attention custom op](#linear-attention-custom-op)) |
| **Pointwise Unary** | | | | |
| `torch.abs` | Y | Y | Spyre | |
| `torch.neg` | Y | Y | Spyre | |
| `torch.exp` | Y | Y | Spyre | |
| `torch.log` | Y | Y | Spyre | |
| `torch.log1p` | Y | Y | Spyre | |
| `torch.sqrt` | Y | Y | Spyre | |
| `torch.rsqrt` | Y | Y | Spyre | |
| `torch.reciprocal` | Y | Y | Spyre | |
| `torch.tanh` | Y | Y | Spyre | |
| `torch.floor` | Y | Y | Spyre | |
| `torch.trunc` | Y | Y | Spyre | Custom lowering `floor(\|x\|) * clip(x, -1, 1)`, since the device has no native trunc op; a negative fraction gives `0.0`, not `-0.0` |
| `torch.ceil` | Y | Y | Spyre | Custom decomposition |
| `torch.sign` | Y | Y | Spyre | Custom decomposition |
| `torch.signbit` | Y | Y | Spyre | Custom decomposition; `signbit(-0.0)` gives `False`, since the device cannot tell `-0.0` from `0.0` |
| `torch.logical_not` | Y | Y | Spyre | Custom decomposition |
| `torch.bitwise_not` | Y | Y | Spyre | int32 (and int64, held in 32 bits on device) and int16 run natively via `bitwisenot`, also on int32 views of float32 and int16 views of float16 data (whose bits are DLFloat16 on device); bool runs as `logical_not`; other integer dtypes raise `Unsupported` |
| `torch.sin` | Y | Y | Spyre | Custom decomposition (Cody-Waite range reduction + degree-9 Taylor); max abs error ~5e-5 in fp32 |
| `torch.cos` | Y | Y | Spyre | Custom decomposition (Cody-Waite range reduction + degree-9 Taylor); max abs error ~5e-5 in fp32 |
| `torch.clamp` | Y | Y | Spyre | Custom op + lowering |
| `torch.clamp_min` / `torch.clamp_max` | Y | Y | Spyre | Lowering to the clamp op; eager supports functional, `out=`, and in-place (`clamp_min_`/`clamp_max_`) with scalar bounds (fp16/fp32/int32) and floating-point tensor bounds (int32 tensor bounds lower to `maximum`/`minimum`, which are unsupported on IEEE_INT32) |
| `torch.pow` | Y | Y | Spyre | `pow.Tensor_Scalar` custom decomposition (`exp(n·log(x))` with an integer fast path); an integer base raises |
| `torch.nn.functional.mish` | Y | Y | Spyre | Eager via `aten.mish.out` |
| **Pointwise Binary** | | | | |
| `torch.add` | Y | Y | Spyre | Supports `alpha` parameter; int32/int64 run natively via `addi32toi32` |
| `torch.sub` | Y | Y | Spyre | Supports `alpha` parameter; compiled: int32 is exact, int64 inputs are computed in float32, exact for values of magnitude up to 2**24 |
| `torch.mul` | Y | Y | Spyre | int32/int64 run natively via `muli32toi32` |
| `torch.div` / `torch.true_divide` | Y | Y | Spyre | `rounding_mode="floor"` supported with limits: quotient magnitude ≤1024 (fp16) or ≤2²⁴ (fp32); ~2.7% fp16 residual-blinding class (#5605); DL16 host input rounding applies. `rounding_mode="trunc"` supported with the same limits; computed as `sign(x)·sign(y)·floor(\|x\|/\|y\|)`; a zero quotient with operands of opposite sign gives `0.0`, not `-0.0` as on CPU. Zero and near-zero divisors are not tested for trunc and may differ from CPU. |
| `torch.floor_divide` | Y | Y | Spyre | Alias for `torch.div(..., rounding_mode="floor")`; same limits apply. |
| `torch.fmod` | Y | Y | Spyre | Custom decomposition `x - div(x, y, rounding_mode="trunc") * y`, so the trunc-division limits apply: quotient magnitude ≤1024 (fp16) or ≤2²⁴ (fp32) and the fp16 residual-blinding class (#5605), where a quotient off by one shifts the result by `\|y\|`. Exact for integer inputs and for integer-valued float inputs of magnitude ≤1024 (fp16) or ≤2²⁴ (fp32); otherwise about two ulps of `max\|x\|`. Zero and near-zero divisors are not tested and may differ from CPU. |
| `torch.remainder` | Y | Y | Spyre | Custom decomposition `x - div(x, y, rounding_mode="floor") * y`; same limits and accuracy as `torch.fmod`. A Python scalar dividend (`5 % x`, `torch.remainder(5, x)`) is broadcast to the divisor's shape first. |
| `torch.maximum` | Y | Y | Spyre | Compiled: integer inputs are computed in float32, exact for values of magnitude up to 2**24 |
| `torch.minimum` | Y | Y | Spyre | Compiled: integer inputs are computed in float32, exact for values of magnitude up to 2**24 |
| `torch.bitwise_and` | Y | Y | Spyre | int32 (and int64, held in 32 bits on device) and int16 run natively via `bitwiseand`, also on int32 views of float32 and int16 views of float16 data (whose bits are DLFloat16 on device); bool runs as `logical_and`; other integer dtypes raise `Unsupported` |
| `torch.bitwise_or` | Y | Y | Spyre | int32 (and int64, held in 32 bits on device) and int16 run natively via `bitwiseor`, also on int32 views of float32 and int16 views of float16 data (whose bits are DLFloat16 on device); bool runs as `logical_or`; other dtypes raise `Unsupported` |
| `torch.bitwise_xor` | Y | Y | Spyre | int32 (and int64, held in 32 bits on device) and int16 run natively via `bitwisexor`, also on int32 views of float32 and int16 views of float16 data (whose bits are DLFloat16 on device); bool runs as `ne`; other dtypes raise `Unsupported` |
| `torch.bitwise_left_shift` / `<<` | Y | Y | Spyre | int32 and int16 by a constant amount (custom op `spyre::shift_left`), also on int32 views of float32 and int16 views of float16 data; an amount outside the lane width gives 0, as in torch; int8/int64 inputs and a tensor amount raise |
| `torch.bitwise_right_shift` / `>>` | Y | Y | Spyre | int32 and int16 by a constant amount (custom op `spyre::shift_right`), sign-filling, also on int32 views of float32 and int16 views of float16 data; an amount outside the lane width acts as one less than the width, as in torch; int8/int64 inputs and a tensor amount raise |
| `torch.where` | Y | Y | Spyre | `where.self` registered eagerly; `where.Scalar*` overloads via custom decomposition; `where.default` (condition-only form) falls back to CPU. A host bool mask with fp32 or int32 values is refused as mixed EA (#5495) |
| `torch.masked_fill` | Y | Y | Spyre | Lowers to `where`, so the same limitation applies: a host bool mask with fp32 or int32 values is refused as mixed EA (#5495) |
| **Comparison** | | | | |
| `torch.eq` | Y | Y | Spyre | |
| `torch.ne` | Y | Y | Spyre | |
| `torch.gt` | Y | Y | Spyre | |
| `torch.lt` | Y | Y | Spyre | |
| `torch.ge` | Y | Y | Spyre | |
| `torch.le` | Y | Y | Spyre | |
| **Reduction** | | | | |
| `torch.sum` | Y | Y | Spyre | |
| `torch.mean` | Y | Y | Spyre | |
| `torch.amax` | Y | Y | Spyre | Compiled: integer inputs are reduced in float32, exact for values of magnitude up to 2**24 |
| `torch.amin` | | Y | Spyre | Custom decomposition; integer inputs are reduced in float32, exact for values of magnitude up to 2**24 |
| `torch.prod` | | Y | Spyre | Requires `dim` argument; custom decomposition + lowering; integer inputs are computed in float32, exact for values of magnitude up to 2**24 |
| `torch.max` | Y | Y | Spyre | `max.dim` via custom decomposition, its index as `torch.argmax`; integer inputs are reduced in float32, exact for values of magnitude up to 2**24 |
| `torch.min` | | Y | Spyre | `min.dim` via custom decomposition, its index as `torch.argmin`; `torch.min(x)` as `torch.amin`; eager `aten::min.dim_min` is not yet supported; integer inputs are reduced in float32, exact for values of magnitude up to 2**24 |
| `torch.topk` | Y | Y | Spyre | Custom decomposition + custom ops (`spyre::topkvalue`, `spyre::topkindex`). Indices are returned as `torch.int64` (#5847), or in a caller-selected `dtype` via `spyre::topk(..., dtype=...)`. `largest=False` runs `topk` on the negated input. Any rank, `dim` and `k`: a `k` over 128 is rounded up to a multiple of 128, peeled in chunks of 128 by one `for_each_tile` loop (so the graph does not grow with `k`), and narrowed back. A `k` of 128 or less that cannot split across cores is padded up to a size that can and narrowed back (`Unsupported` if no size up to 128 splits). A search dim shorter than the padded `k` is back-padded with `-inf`. Float16/bfloat16 inputs over their index limit (1024 for float16, 256 for bfloat16) are ranked in float32. Limit: when more than one chunk is peeled (`k` or the search dim over 128) and the data holds `-inf` (`+inf` for `largest=False`), an already-taken element ties with a real `-inf`, so its index is emitted twice and the real one's is lost (#7012). The values are right. |
| `spyre::topk` | | Y | Spyre | Compiled only; `torch.topk` with the index returned in a caller-selected `dtype` (`torch.int64`, `torch.int32`, `torch.float32`, or `input.dtype`), mirroring `spyre::argmax`. Asking for a float dtype skips integer conversion. Nothing in the tree calls it: it is for callers that use the index as a float and want to skip the round trip through an integer. |
| `torch.sort` | Y | Y | Spyre | Custom decomposition: a full-length `topk` (`k` = size of `dim`), so it takes the same sizes and search dimension limits. Always stable (`stable` changes nothing). float16, bfloat16, float32, int32 and int64 input; integers are sorted as float32 and cast back. Limits: integers are exact only within float32's 24-bit significand, the same design point as the integer compares and `div`, so past ±`2**24` neighbouring values round together and the sort returns the rounded values, in index order among the ties. #7012: A peeled sort (dim over 128) over `-inf` (descending) or `+inf` (ascending) gives right values but duplicated and lost indices, as for `topk`. NaN in an ascending peeled sort comes back as `+inf` with a duplicated index (#7012). |
| `spyre::non_zero_pos_to_idx` | | Y | Spyre | Compiled only; custom op; needs at least 2 dims and a static scan dim of 2 to 1024 (fp16, DL16 counter) or 2 to 2²⁴ (fp32); a length-1 scan dim is rejected. For an fp32 input with an integral `padval` of magnitude at most 2²⁴ the result is an index: host int32, device fp32, with no conversion, so it indexes `index_put`, `index_copy_`, `o[idx] = v` and a gather directly and reads back as int32 (the read blocks even with `non_blocking=True`, so read such an index back once, not per step). With any other `padval` (the RFC prefill's `-inf`, NaN, a fraction such as `0.5`, or a magnitude over 2²⁴) the result keeps the input dtype, so the same op gives float32 for `padval=-inf` and int32 for `padval=-1`. Adding to the result needs a float constant (`+ 1.0`): an int constant makes a real int32 operand, which raises `IEEE_INT32 operand mixed with other operands`. A 2-D index (`[E, 32]`, `[Tq, K]`) works with `index_put` since #6830 (#6719) |
| `spyre::count_non_zero_round_up`, `spyre::count_non_zero_div_ceil` | | Y | Spyre | Custom ops with no aten counterpart. Count the non-zeros along `dim` (kept with size 1), then round up to a multiple of `roundup`, or divide by `divisor` and round up. The constant must be a power of two. fp16 or fp32. In fp16 at most 1023 elements can be reduced and the constant is at most 1024. Reducing along the stick dim is supported; the input is restickified first, as for `prod` |
| `spyre::topkvalue` (`host_int32=True`) | | Y | Spyre | Compiled only; internal flag of the `topk` values op, off by default (`torch.topk` values stay float32). fp32 input only (`Unsupported` otherwise). The values are returned as host int32 and device fp32, with no conversion, so the top-`k` keys index `index_put` and the like directly (the RFC's `addr_k`). The keys must be integers below `2**24`, and every one of the `k` results must be finite: a `-inf` result is not an index (it reads back to the host as `INT32_MIN`), and it is not checked. Called as `torch.ops.spyre.topkvalue(x, k, dim, True)`, it skips the `spyre_topk` decomposition, so `k` must already split across the cores and be at most 128 |
| `torch.histc` | Y | Y | Spyre | Custom decomposition + `spyre::histc_count`. 1-D int32, int64, float32 or float16 input; counts have the input's dtype. float16: at most 1024 elements and 1024 bins. The device counts with a compare table of N x bins (bins rounded up to a full stick) x the element size (4 bytes; 2 for float16), and its time grows with that table. A table over 16 MB, or an input whose length is not known at compile time, is counted on the CPU instead (`spyre::histc_cpu`). On the device a value within a float step of a bin edge may fall in the neighbouring bin, while the CPU applies torch's rule exactly, so the bin of such a value can depend on the input's size; integers are exact below `2**24`. DL16 host input rounding applies to float16. N-D input raises `Unsupported` |
| `torch.argmax` | Y | Y | Spyre | Via k=1 `spyre::topkindex`, in chunks of 1024 past 1024 elements. float32, float16 and bfloat16; integer inputs are ranked in float32, exact for values of magnitude up to 2**24. Dims (or `dim=None` tensors) of more than 2**24 elements raise, as does a float16/bfloat16 dim of more than 1,049,599 elements that is not a multiple of 1024, and a dim of more than 1024 elements ranked in float32 (float32 and integer inputs, and float16/bfloat16 past 1,049,599 elements) whose float32 chunked buffer, about rows × elements × 4 bytes, exceeds 256 MiB: the chunk topk walks the whole buffer on every core (#6972) |
| `torch.argmin` | Y | Y | Spyre | As `torch.argmax` |
| `torch.linalg.vector_norm` | | Y | Spyre | Compiled only; eager misroutes the `ord` argument |
| `torch.linalg.matrix_norm` | | Y | Spyre | Compiled only; eager misroutes the `ord` argument |
| `torch.linalg.norm` | | Y | Spyre | Compiled only; eager misroutes the `ord` argument |
| `torch.aminmax` | | Y | Spyre | Compiled only; eager not yet supported |
| `torch.any` | Y | Y | Spyre | Custom lowering; reduces over `dim`/`dims` or the full tensor |
| `torch.all` | Y | Y | Spyre | Custom decomposition (`abs` + `amin`) |
| `torch.cumsum` | Y | Y | Spyre | Custom decomposition: matmul with a triangular matrix for fp16/bf16, a parallel prefix scan for fp32/int32/int64. A bool input, or a dtype conversion that changes the element width, falls back to CPU |
| **View Ops** [^views] | | | | |
| `torch.reshape` / `torch.view` | | Y | Spyre | Includes `_reshape_alias` (a C++ device view, not an Inductor lowering) |
| `torch.Tensor.view(dtype)` | | Y | Spyre | A same-width bit view between float32, int32, float16 and int16, which reads the device's bytes. For float32 and int32 these are PyTorch's bits. float16 is held as DLFloat16 on device, so `h.view(torch.int16)` gives DLFloat16 bit patterns, not the IEEE fp16 bits a view on the CPU gives: this is Spyre-specific. Views of other dtypes raise `Unsupported` |
| `torch.transpose` | Y | Y | Spyre | |
| `torch.t` | Y | Y | Spyre | View op |
| `torch.permute` | Y | Y | Spyre | |
| `torch.clone` | | Y | Spyre | Compiled-tested as `clone().contiguous()`; standalone `clone` is also lowered and used by many decompositions |
| `torch.contiguous` | | Y | Spyre | Compiled only |
| `torch.squeeze` | | Y | Spyre | Partial; some shapes trigger internal recompile |
| `torch.unsqueeze` | | Y | Spyre | Partial; some shapes trigger internal recompile |
| `torch.flatten` | | Y | Spyre | Compiled only (lowers via `reshape`) |
| `torch.cat` | Y | Y | Spyre | |
| `torch.stack` | Y | Y | Spyre | Registered on the compiled path (`ops/eager.py` `COMPILED_OPS`); the eager kernel dispatches through `torch.compile` |
| `torch.repeat` | Y | Y | Spyre | Registered on the compiled path (`ops/eager.py` `COMPILED_OPS`); the eager kernel dispatches through `torch.compile` |
| `torch.unbind` | Y | Y | Spyre | |
| `torch.Tensor.unfold` | Y | Y | Spyre | View op |
| `torch.flip` | Y | Y | Spyre | Custom decomposition to `index_select` gathers; reversing the last (stick) dimension is unsupported and raises |
| `torch.index_copy` | Y | Y | Spyre | `index_copy.out` is registered on the compiled path (`ops/eager.py` `COMPILED_OPS`), which also serves `index_copy` and `index_copy_`. Scattering along the last (stick) dimension is unsupported and raises |
| `torch.split` | | Y | Spyre | Compiled only (lowers via `aten.slice`) |
| `torch.slice_scatter` | | Y | Spyre | Compiled only (`lower_slice_scatter`); unit-step slices only, strided writes raise `Unsupported` |
| `torch.expand` | | Y | Spyre | Compiled only; supported when followed by a materializing op (e.g. `clone`, `contiguous`). Used internally by `ones`, `pad`, and SDPA decompositions |
| `torch.narrow` / `torch.select` | | Y | Spyre | Compiled only; basic slicing works (see `test_slice` / `test_split`); broader `narrow`/`select` coverage in development |
| **Tensor Creation** | | | | |
| `torch.ones` | Y | Y | Spyre | Custom decomposition |
| `torch.new_ones` | Y | Y | Spyre | Custom decomposition |
| `torch.zeros` | Y | Y | Spyre | Eager via `aten::zero_` (`ops/eager.py`) |
| `torch.empty_like` | Y | Y | Spyre | |
| `torch.full` | Y | Y | Spyre | Custom decomposition |
| `torch.arange` | Y | Y | Spyre | Custom decomposition for float16, bfloat16, float32, int32 and int64; integer values past 2**24 raise `Unsupported` |
| `torch.eye` | Y | Y | Spyre | Custom decomposition for float16, bfloat16, float32, int32, int64 and bool |
| `torch.nn.functional.pad` / `torch.constant_pad_nd` | Y | Y | Spyre | Custom lowering |
| **In-place / Initialization** | | | | |
| `torch.Tensor.fill_` | | Y | Spyre | Compiled only; eager kernel registered but not yet stable. Eager `fill_`/`zero_` raise on a partial, broadcast or overlapping view; sharded tensors are filled one shard at a time |
| `torch.Tensor.normal_` | Y | Y | CPU fallback | Runs on CPU, result transferred back |
| `torch.Tensor.uniform_` | Y | | CPU fallback | Eager only; random values generated on CPU, copied back |
| `torch.Tensor.random_` | Y | | CPU fallback | Eager only; `from` overload |
| `torch.is_nonzero` | | Y | Spyre | Compiled only |
| **Indexing** | | | | |
| `torch.embedding` | Y | Y | Spyre | Registered on the compiled path (`ops/eager.py`) |
| `torch.index_select` | Y | Y | Spyre | Registered on the compiled path (`ops/eager.py`) |
| `x[index]` (`aten.index.Tensor`) | Y | Y | Spyre | Eager supports one 1-D int32/int64 index on dim 0 (CPU or Spyre), run as `index_select`; an index dtype other than long/int/byte/bool raises `IndexError` as on CPU, and other index forms (including boolean/uint8 masks) and bool source tensors raise `NotImplementedError`. The index is bounds-checked on the host, so a Spyre index takes a D2H round trip; `out=` is not supported. Inherits `index_select`'s limits and compiles once per index length and source shape/layout |
| `torch.index_add` | | Y | Spyre | Compiled only; custom decomposition (gather + add + overwrite-scatter); requires unique indices |
| `torch.masked_scatter` | Y | Y | Spyre | Custom decomposition; supported for masks that broadcast along the last (stick) dimension, other masks raise `Unsupported` |
| **Utility** | | | | |
| `torch.item` | Y | Y | Spyre | Copies to CPU, returns Python scalar |
| `torch.Tensor.to` (dtype cast) | | Y | Spyre | Compiled only; eager dtype casts not yet supported. Converts fp16, bf16, int32, int64, and bool on device; int32 and int64 share one storage layout, so a cast between them is an identity |
| **CPU Fallback** | | | | |
| `torch.isin` | Y | Y | CPU fallback | Runs on CPU, result transferred back |

> **Column key:**
>
> - **Eager**: supported when running operations directly on a Spyre
>   tensor without `torch.compile`. Eager ops are registered via
>   `torch_spyre/ops/eager.py`, `torch_spyre/ops/fallbacks.py`, and the
>   Spyre decomposition table, which installs a PrivateUse1 eager kernel
>   for every aten-namespace decomposition (`decompositions.py`).
> - **Compiled**: supported when using `torch.compile(model)` with the
>   model on a Spyre device (Inductor routes to the Spyre backend
>   automatically).
> - **Execution**: whether the op runs natively on the Spyre accelerator
>   or falls back to CPU. CPU fallback ops are automatically handled by
>   the compiler; a warning is emitted when fallback occurs.
>
> View ops have **partial support**: some shapes and dimension
> combinations may trigger internal recompilation, and a few
> operand patterns raise `Unsupported` (for example, reversing the
> stick dimension with `flip`, or `expand` without a following
> materializing op). This is an active area of development.
>
> This table reflects the operations validated in the torch-spyre test
> suite (`tests/inductor/test_inductor_ops.py`). Coverage
> grows continuously; check the
> [test suite](https://github.com/torch-spyre/torch-spyre/tree/main/tests)
> for the latest state.

[^views]: View ops are implemented without cloning whenever the compiler
    can express the new layout as a different read pattern over the same
    storage. The translation happens during layout propagation in the
    pre-scheduling pipeline; the "Views and Index Translation" section
    of the [Inductor Front-End](../compiler/inductor_frontend.md) walks
    through how this works.

## Sliding-window attention custom op

`torch.ops.spyre.sliding_window_attention` has the schema:

```python
sliding_window_attention(
    query, key, value, attention_mask, window_size, is_causal, scale=None
) -> Tensor
```

The query shape is `[B, Hq, Lq, D]`; key and value are
`[B, Hkv, Lk, D]`; and the additive attention mask is
`[B, 1, Lq, Lk]`, with the same dtype and device as the query. `Hq` must be a
whole multiple of `Hkv`. Grouped-query attention keeps K/V at their native
head count and broadcasts them over query-head groups inside the kernel.
`window_size`, `is_causal`, and `scale` are static model configuration, while
all position-dependent state belongs in `attention_mask`. Changing mask values
therefore reuses the compiled graph.

For causal square prefill, the kernel uses static narrow K/V reads.
Non-causal attention, decode, and chunked prefill scan the full physical cache
allocation in bounded chunks and let the mask select valid tokens. Decode
caches should consequently be compact and approximately window-sized; a
full-context allocation is correct but makes work proportional to its full
capacity. Unwritten cache rows must be zero-filled because their masked scores
are still computed before the additive mask is applied.

The cache capacity must be positive and a multiple of 64, and `Lq` must be in
`[1, Lk]`. The op has no eager implementation and must be called on Spyre under
`torch.compile(backend="inductor")`.

## Linear attention custom op

`torch.ops.spyre.linear_attention` has the schema:

```python
linear_attention(
    query, key, value, initial_state=None, chunk_size=64, is_causal=True, scale=None
) -> tuple[Tensor, Tensor]  # (output, final_state)
```

Linear attention drops the softmax. With the feature map already applied by
the caller, the causal form is the recurrence `S_t = S_{t-1} + k_tᵀ v_t`,
`o_t = scale · q_t S_t`, where the current token is included. The state `S` has
a fixed `[Dk, Dv]` size per head, so decode costs the same at any context
length, unlike a KV cache.

The query and key shape is `[B, H, L, Dk]` and the value shape is
`[B, H, L, Dv]`. The result is `output` with shape `[B, H, L, Dv]` and
`final_state` with shape `[B, H, Dk, Dv]`. Pass one call's `final_state` as the
next call's `initial_state` (same dtype as the query) to continue a sequence,
which is how chunked prefill and token-by-token decode work. `scale` defaults
to `Dk ** -0.5`. With `is_causal=False` every row reads the state summed over
the whole sequence.

`chunk_size` is static configuration: a multiple of 64, at most 512. The
sequence is padded at the end to a whole number of chunks and processed one
chunk per step with plain matmuls plus a `[chunk_size, chunk_size]` lower
triangular mask. Padding at the end leaves the output and final state exact.

The caller owns the feature map (for example `elu(x) + 1`) and any
normalization. [`linear_attention.py`](examples/linear_attention.py) shows how
to get the normalizer from the same call by appending a block of ones to the
value.

Spyre has no kernel for `expm1`, and Inductor decomposes `F.elu` through it, so
compiling `F.elu(x) + 1` on device fails with `unimplemented operation expm1`.
For the default `alpha=1` feature map use operations Spyre already supports:

```python
def feature_map(x):
    return torch.exp(torch.minimum(x, torch.zeros_like(x))) + torch.relu(x)
```

This equals `exp(x)` for negative inputs and `x + 1` for nonnegative ones. The
argument of `exp` never exceeds zero, so a large positive input cannot
overflow in the branch that is not selected. It computes `elu(x) + 1` directly,
so it does not need the numerical care that replacing a general `expm1(x)` with
`exp(x) - 1` would near zero.

Phase 1 limits, each rejected with an `Unsupported` error that names the
problem:

- Query, key and value must share a dtype, device, batch, heads and length;
  there is no grouped-query form and no cross-length form.
- No gating or decay (so not GLA, RetNet, Mamba-2, or the delta-rule family).
- The chunk loop is a `for_each_tile` loop with the state as its carry, so the
  traced graph does not grow with `ceil(L / chunk_size)` and the number of
  chunks is not capped. The backend compiler unrolls counted loops by default
  (`SPYRE_BACKEND_LOOP_UNROLL`). On 1p0, compile time did not grow noticeably
  between 64 and 512 chunks (about 14-20 s either way, with unrolling on or
  off).
- Precision: each chunk's matmuls accumulate in FP32, but the carried state is
  stored in the 16-bit device format between chunks, so its relative error
  grows slowly with the number of chunks. The IEEE fp16 overflow limit of 65504
  does not apply on device; it matters only when `final_state` is read back to
  the host as IEEE fp16. The 16-bit format has fewer mantissa bits on newer
  hardware generations (BF16 on 1p5), where the drift is larger. This path has
  been validated on 1p0 only; an FP32 carry is a possible follow-up.
- Dtypes: on a Spyre device only `torch.float16` is accepted; other dtypes are
  rejected with an `Unsupported` error. CPU calls accept any floating dtype.

The op has no eager implementation on Spyre and must be called under
`torch.compile(backend="inductor")`; an eager call on a Spyre device raises
`Unsupported`. A single-token call (`L == 1`) is one state update plus one
matmul, with no chunk loop, mask or score matmul. The update pads the token axis
to one stick (a contraction-1 matmul does not lower yet), so decode costs a
stick of rows per token, a constant factor above the ideal `O(Dk * Dv)`. On CPU
it runs the fp32 token-by-token reference, which is the accuracy yardstick for
the device path.

## Unsupported Operations

Operations not listed above will either:
- **Fall back to CPU**: if Inductor cannot lower the op to a Spyre
  kernel, it falls back to CPU execution. A warning is emitted.
- **Raise a compile-time error**: if the op produces a tensor layout
  that is incompatible with downstream Spyre ops.

To request support for a new operation or to contribute one yourself,
see [Adding Operations](../compiler/adding_operations.md).

# Trace Analysis

**Stack:** torch-spyre (new, Inductor-based).

Traces written by `torch.profiler` (see [PyTorch Profiler](pytorch_profiler.md))
are Chrome-trace JSON files. They open in any of three viewers:

- **PyTorch Profiler TensorBoard Plugin** (preferred): AIU-aware
  views on top of the raw trace. Source and install instructions:
  <https://github.com/IBM/kineto-spyre/tree/main/tb_plugin>
- **Perfetto**: drag and drop the JSON onto <https://ui.perfetto.dev/>
- **Chrome Trace Viewer**: `chrome://tracing` in Chrome

## Quick start

```python
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1],
    record_shapes=True,
    on_trace_ready=torch.profiler.tensorboard_trace_handler("./logs/my_run"),
) as prof:
    output = model(inputs)
```

`tensorboard_trace_handler` writes the trace to `./logs/my_run/` for
TensorBoard. For Perfetto / Chrome, call `prof.export_chrome_trace("trace.json")`
and load the file directly.

## What the trace contains

The exported file is [Chrome Trace Event Format][ctf] JSON: a top-level
object with a `traceEvents` array. Each entry is one timed span. A
trimmed excerpt looks like this:

```json
{
  "traceEvents": [
    {"ph": "X", "cat": "user_annotation", "name": "iteration_0",
     "pid": 3153, "tid": 3153, "ts": 1707279511678052, "dur": 1800},
    {"ph": "X", "cat": "cpu_op", "name": "aten::mm",
     "pid": 3153, "tid": 3153, "ts": 1707279511678215, "dur": 40},
    {"ph": "X", "cat": "kernel", "name": "spyre_matmul",
     "pid": 3153, "tid": 7, "ts": 1707279511678260, "dur": 96,
     "args": {"device": 0,
              "cycles_ts": [3463433774,3463433774,3463434222,3463440085,3463440094]}}
  ]
}
```

The values above are illustrative. The fields that matter when reading a
trace by hand:

- `cat` classifies the span. `user_annotation` marks a `record_function`
  region, `cpu_op` is a host-side ATen call, and `kernel` is a device-side
  Spyre kernel.
- `ts` and `dur` are the start time and duration in microseconds.
- `tid` separates the trace rows in the viewer. Compute kernels render on
  device rows named `Stream {N}`. Host-side runtime activities, including
  `aiuSubmitToHardware` and the `aiuComms*` collective spans emitted by
  spyre-comms, render on host-thread rows named `Thread {N}`.

Filtering `traceEvents` to `cat == "kernel"` isolates device-side work
for scripted analysis.

### Collective metadata args

Device-side `kernel` and `gpu_memcpy` events that belong to a collective carry extra `args` naming the collective they serve:

| Arg | Type | Meaning |
|---|---|---|
| `coll_group` | string | Collective type, such as `"Allreduce"` or `"Allgather"`. |
| `coll_algo` | string | Full collective algorithm name, such as `"AllReduce_Offload_GatherSumBcast"`. |
| `coll_bytes` | number or `""` | Total transfer size of the collective, in bytes; `""` when unknown. |

```json
{"ph": "X", "cat": "kernel", "name": "...",
 "args": {"coll_group": "Allreduce", "coll_algo": "AllReduce_Offload_GatherSumBcast", "coll_bytes": 256}}
```

When each arg appears:

- Events outside a collective carry none of the `coll_*` args.
- Every collective event carries `coll_group` and `coll_bytes`.
- `coll_algo` is present only when the collective names an algorithm.
  Without one, `coll_bytes` is `""` when the size is zero, because a zero
  there cannot be told apart from an unknown size.
- Algorithm names have no length limit. A name that reads `algo_0x` followed
  by eight hex digits is an algorithm ID the communication library never
  registered, which points to a missing table entry.
- A numeric `coll_bytes` of `0` is a real zero-byte transfer, not an
  unknown size.

#### Protocol event class and peer

spyre-comms also tags individual collective events with their role in the
protocol (RFC 2973 §3.4) and, where one is involved, the peer rank:

| Arg | Type | Meaning |
|---|---|---|
| `coll_event` | string | `SEND_DATA`, `RECV_DATA`, `SIGNAL_DATA`, `SIGNAL_ACK`, `WAIT_DATA`, `WAIT_ACK`, `MONITOR_NOTICE` or `COMPUTE`; or `RESET_SEND` / `RESET_WAIT` for the HDMA thread reset that ends each schedule, which is not part of the protocol. |
| `coll_peer` | number | Copies only (`gpu_memcpy`). Peer rank of a `SEND_DATA`, `RECV_DATA`, `SIGNAL_DATA` or `SIGNAL_ACK` copy, such as the rank an HDMA signal is sent to. |
| `peer_rank` | number | Kernels only. The single peer a control block names, such as the destination of an RDMA singlecast tagged `SEND_DATA`. Absent when the control block names no single peer. |
| `peer_mask` | string | Kernels only. The raw list bitmask of the control block's RDMA WDone-barrier (DMI) or set-BC-list (DMO) section, in hex, such as `"0x20"`. Absent when it is 0. The meaning of each bit depends on the transport; on the host-DMA waits of a PF collective the bits are not rank numbers, so do not read the mask as a peer set there. |

```json
{"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy (DtoH)",
 "args": {"coll_group": "Allreduce", "coll_event": "SIGNAL_ACK", "coll_peer": 1, "bytes": 128}}
```

- `SIGNAL_DATA` / `SIGNAL_ACK` are the one-flit host-DMA signals that unblock
  a peer's recv or buffer reuse; they are otherwise indistinguishable from
  data copies by name or `dmi_type`/`dmo_type`.
- `MONITOR_NOTICE` (Host DMA, PF only) is the card's wait, after posting a
  signal, for the host's HDMA thread to confirm it took the instruction.
- Either arg is absent when the producer did not tag that event. As in
  RFC 2973 §3.4, waits and `COMPUTE` carry no `coll_peer`, and neither does a
  transfer with several peers (an RDMA wait's peers are in `peer_mask`).
- Kernels never carry `coll_peer`. A kernel's peer, whatever its
  `coll_event`, is in `peer_rank` or `peer_mask`.

### Host runtime span args

Host-side runtime spans carry the payload of their callback in a named arg.
These are the ones most useful for joining host and device work:

| Arg | On | Meaning |
|---|---|---|
| `bytes` | `aiuSubmitDMA`, `aiuP2PRdmaSend`, `aiuCommsArtifactLoad`, `aiuDataConvert`, and the other data-transfer, DMA, fill and file-transfer spans | Transfer size in bytes. For `aiuDataConvert` it is the converted size. |
| `cb_idx` | `flexRoundTrip` | Index of the control block within its batch; with `correlation` it names the CB's device record. |
| `wsi_id` | `aiuCommsColl*` setup and invocation spans, `aiuCommsBundleGen` | spyre-comms WorkScheduleInfo ID, which joins a collective's setup and bundle generation to each of its invocations. Not on barriers, which have none. |
| `collective_id` | `aiuCommsColl*` invocation spans, `aiuCommsArtifactLoad` | Collective ID, the same value device events of that collective carry. An invocation span's is its own `correlation`; an artifact load's is the collective that triggered it. Filtering on one `collective_id` finds all of them. |
| `direction` | `aiuDataConvert` | `"HtoD"` or `"DtoH"`. |
| `dtype` | `aiuDataConvert` | Source and destination data formats, as `"SRC->DST"`. A side with no format is `none`. |

flex reports `bytes` for `aiuSubmitDMA` and `aiuP2PRdmaSend` as a 32-bit
value that saturates, so a transfer of 4 GiB or more shows
`bytes: 4294967295`.

## `aiu-trace-analyzer`

[`aiu-trace-analyzer`][ata] is an open-source post-processing tool for
traces from the PyTorch profiler. The repository README is the
authoritative guide; minimum setup follows.

Install from source:

```bash
git clone https://github.com/torch-spyre/aiu-trace-analyzer.git
cd aiu-trace-analyzer
pip install --editable .
```

Run the workload with profiling enabled (see
[PyTorch Profiler](pytorch_profiler.md)) and the runtime env vars that
expose compiler exports:

```bash
export DTCOMPILER_KEEP_EXPORT=true
export DEEPRT_EXPORT_DIR=<workload-directory>
export DTCOMPILER_EXPORT_DIR=<workload-directory>
export DT_DEEPRT_VERBOSE=0

python3 workload.py > logs.txt
```

Post-process the trace:

```bash
acelyzer -i <trace_file_json> -c logs.txt
```

### Known issues (from torch-spyre-docs)

- On the new stack, `logs.txt` can end up empty, in which case the
  processed output files are created but contain no additional
  information beyond the input trace.

## See also

- [PyTorch Profiler](pytorch_profiler.md): generating the traces
- [Performance analysis methodology](performance_analysis_methodology.md):
  using a loaded trace

[ata]: https://github.com/torch-spyre/aiu-trace-analyzer
[ctf]: https://docs.google.com/document/d/1CvAClvFfyA5R-PhYUmn5OOQtYMH4h6I0nSsKchNAySU/preview

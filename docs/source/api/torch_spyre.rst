torch\_spyre
============

When the ``torch_spyre`` package is installed, PyTorch picks it up
through the ``torch.backends`` autoload entry point; no explicit
``import torch_spyre`` is needed. The Spyre backend registers itself
on first use of ``torch`` and the public API is available under
``torch.spyre``, mirroring the ``torch.cuda`` surface.

.. code-block:: python

   import torch

   torch.spyre.is_available()
   torch.spyre.device_count()

Device Management
-----------------

.. function:: torch.spyre.is_available() -> bool

   Returns ``True`` if at least one Spyre device is available.

   .. code-block:: python

      >>> torch.spyre.is_available()
      True

.. function:: torch.spyre.device_count() -> int

   Returns the number of Spyre devices available.

   .. code-block:: python

      >>> torch.spyre.device_count()
      1

.. function:: torch.spyre.current_device() -> int

   Returns the index of the Spyre device selected on this thread. A thread
   first used after the runtime started is on the runtime's card.

   .. code-block:: python

      >>> torch.spyre.current_device()
      0

.. function:: torch.spyre.set_device(idx)

   Sets the current Spyre device of this thread.

   :param int idx: Device index to set as current.

.. function:: torch.spyre.is_initialized() -> bool

   Returns ``True`` if the Spyre runtime has been initialized.

.. function:: torch.spyre.get_amp_supported_dtype() -> list[torch.dtype]

   Returns the dtypes supported by ``torch.autocast`` on Spyre. Used by the
   PyTorch AMP machinery to validate the autocast dtype.

   .. code-block:: python

      >>> torch.spyre.get_amp_supported_dtype()
      [torch.float16, torch.bfloat16]

.. note::

   ``torch.spyre.get_device_properties()`` is not yet exposed on the public
   ``torch.spyre`` namespace. The ``SpyreDeviceProperties`` dataclass and
   ``SpyreInterface.get_device_properties()`` exist internally and are used
   by the Inductor device interface (see ``torch_spyre/device/interface.py``).

Random Number Generation
------------------------

**Preferred (device-agnostic):** Use the PyTorch ``torch.accelerator`` API so
that your code is portable across backends (CUDA, Spyre, etc.):

.. code-block:: python

   torch.accelerator.manual_seed(42)      # current device
   torch.accelerator.manual_seed_all(42)  # all devices

**Backend-specific alternative:**

.. function:: torch.spyre.manual_seed(seed)

   Sets the seed for generating random numbers on the current Spyre device.

   :param int seed: The desired seed.

   .. note::

      The public binding accepts a single ``seed`` argument. To target a
      specific device, either call ``set_device`` first, or use
      ``torch.spyre.manual_seed_all``, which seeds every visible Spyre
      device.

.. function:: torch.spyre.manual_seed_all(seed)

   Sets the seed for generating random numbers on all Spyre devices.

   :param int seed: The desired seed.

.. function:: torch.spyre.get_rng_state(device="spyre") -> torch.Tensor

   Returns the random number generator state for the given Spyre device
   as a ``torch.ByteTensor``.

   :param device: Device to query. Accepts ``int``, ``str``, or
       ``torch.device``. Default: ``"spyre"``.
   :type device: int or str or torch.device, optional

.. function:: torch.spyre.set_rng_state(new_state, device="spyre")

   Sets the random number generator state for the given Spyre device.

   :param torch.Tensor new_state: The desired state (a ``ByteTensor``).
   :param device: Target device. Accepts ``int``, ``str``, or
       ``torch.device``. Default: ``"spyre"``.
   :type device: int or str or torch.device, optional

.. function:: torch.spyre.initial_seed(device="spyre") -> int

   Returns the initial seed used to initialize the random number generator
   on the given Spyre device.

   :param device: Device to query. Accepts ``int``, ``str``, or
       ``torch.device``. Default: ``"spyre"``.
   :type device: int or str or torch.device, optional

Streams
-------

Streams allow overlapping execution of operations. The API mirrors
``torch.cuda`` streams.

.. class:: torch.spyre.Stream(device=None, priority=0)

   Wrapper around a Spyre stream.

   A stream is a linear sequence of execution that belongs to a specific
   device. Operations on different streams can run concurrently. The
   ``Stream`` object is itself a context manager: putting it in a
   ``with`` block sets it as the current stream for that block.

   :param device: Device for the stream. Accepts ``torch.device``,
       ``int``, or a string like ``"spyre"`` or ``"spyre:0"``. If
       ``None``, the current device is used.
   :type device: torch.device or int or str, optional
   :param int priority: Priority class for the stream. ``0`` selects
       the low-priority pool; any non-zero value selects the
       high-priority pool. Each pool has 32 streams per device,
       allocated round-robin. Default: ``0``.

       The constructor input and the ``.priority`` getter use different
       conventions: a stream constructed with ``priority=5`` is placed
       in the high-priority pool, and its ``.priority`` attribute then
       reports ``-1`` rather than ``5``. See the ``priority`` attribute
       below.

   .. code-block:: python

      >>> s = torch.spyre.Stream()
      >>> with torch.spyre.stream(s):
      ...     x = torch.randn(100, device="spyre", dtype=torch.float16)

   .. method:: synchronize()

      Wait for all operations on this stream to complete.

   .. method:: query() -> bool

      Returns ``True`` if all operations on this stream have completed.

   .. method:: device() -> torch.device

      Returns the device associated with this stream. Unlike
      ``torch.cuda.Stream.device``, this is a method, not a property.

   .. attribute:: id
      :type: int

      The stream ID (read-only). ``0`` is the default stream, ``1`` to
      ``32`` are the low-priority streams, and ``33`` to ``64`` are the
      high-priority streams.

   .. attribute:: priority
      :type: int

      The stream priority class (read-only). Reports ``0`` for low-priority
      streams (IDs 0--32) and ``-1`` for high-priority streams (IDs 33--64),
      matching the convention used by ``torch.cuda.Stream.priority``. The
      attribute does not echo the integer passed to the constructor.

.. function:: torch.spyre.stream(stream)

   Pass-through helper for use inside a ``with`` block. The actual swap
   of the current stream is done by ``Stream.__enter__`` and
   ``Stream.__exit__``; calling ``stream(s)`` just returns ``s`` so the
   ``with`` form reads naturally.

   :param Stream stream: The stream to use.

   .. code-block:: python

      >>> s = torch.spyre.Stream()
      >>> with torch.spyre.stream(s):
      ...     x = torch.randn(100, device="spyre", dtype=torch.float16)

.. function:: torch.spyre.current_stream(device=None) -> Stream

   Returns the currently active stream for the given device.

   :param device: Device to query. If ``None``, uses the current device.
   :type device: torch.device or int, optional

.. function:: torch.spyre.default_stream(device=None) -> Stream

   Returns the default stream (stream ID 0) for the given device.

   :param device: Device to query. If ``None``, uses the current device.
   :type device: torch.device or int, optional

.. function:: torch.spyre.synchronize(device=None)

   Waits for all operations on all streams to complete. If a device
   is specified, synchronizes only that device.

   :param device: Device to synchronize. If ``None``, synchronizes all
       devices.
   :type device: torch.device or int or str, optional

   .. code-block:: python

      >>> torch.spyre.synchronize()          # sync all devices
      >>> torch.spyre.synchronize("spyre:0") # sync device 0

Distributed
-----------

Torch-Spyre registers a ``c10d::Backend`` named ``spyreccl`` for cross-card
collective communication. Standard PyTorch distributed setup applies:

.. code-block:: python

   import torch
   import torch.distributed as dist

   dist.init_process_group(backend="cpu:gloo,spyre:spyreccl")

   x = torch.zeros(1024, dtype=torch.float16, device="spyre")
   dist.broadcast(x, src=0)

The backend follows a one-device-per-process model: each rank attaches to a
single Spyre device and reuses the rank's existing flex runtime instance.
Supported collectives, the list of process-group entries that raise
``SpyreCCLNotSupportedException``, and the placement of
``SpyreCCLBackend`` in the runtime stack are documented in
:doc:`../runtime/index`.

Memory
------

``torch.spyre.memory`` re-exports ``torch.accelerator.memory``, so the
standard accelerator memory API is available against Spyre devices:

.. code-block:: python

   torch.spyre.memory.memory_allocated()        # bytes currently allocated
   torch.spyre.memory.max_memory_allocated()    # peak since the last reset
   torch.spyre.memory.reset_peak_memory_stats()

A worked example is in :doc:`../user_guide/profiling/index`.

Profiler
--------

Device presence is ``torch.spyre.is_available()``. Device-side timing uses
upstream ``torch.profiler`` (see :doc:`../user_guide/profiling/index`).
``torch_spyre.profiler`` exports FFDC retrieval only:

.. function:: torch_spyre.profiler.get_diagnostic_report(output_dir=None) -> dict | None

   Same function as ``torch.spyre.get_diagnostic_report`` below.

FFDC (First Failure Data Capture)
---------------------------------

.. function:: torch.spyre.get_diagnostic_report(output_dir=None) -> dict | None

   Return the most recent valid FFDC diagnostic report written by the
   torch-spyre failure hooks, or ``None`` if no valid report remains.

   Reports are JSON documents with these top-level sections: capture
   context (``metadata``), the exception itself (``failure``), environment
   variables (``environment``), compiler artifact paths (``artifacts``),
   runtime context (``runtime``), hardware availability
   (``hardware_state``), and collector completeness (``collector``). The
   returned dict also includes ``_report_path`` with the absolute path of the
   loaded report file. That path is local to the host that produced the
   report (for example a developer machine or CI pod filesystem). It is not
   published to CI web UIs unless a workflow explicitly prints the report or
   uploads the report directory as an artifact.

   Reports are written automatically when a failure is captured and
   ``TORCH_SPYRE_FFDC=1`` is set. Retrieval via this function does not
   require that environment variable. ``TORCH_SPYRE_FFDC`` is intentionally
   separate from ``USE_SPYRE_PROFILER`` (the CMake / Kineto profiler build
   flag).

   Each successful capture writes a new file named
   ``ffdc_<category>_<YYYYMMDDTHHMMSS>_<microseconds>_<pid>.json``; earlier
   reports are not overwritten. Categories include ``compile_frontend``,
   ``compile_backend``, ``runtime_launch``, ``unimplemented``, and
   ``unknown``. The directory retains the newest 50 files (by modification
   time) and deletes older ones. Identify a report by that filename
   (category, UTC timestamp, process id) or by fields inside the JSON such
   as ``metadata.timestamp``, ``metadata.pid``, ``metadata.host``,
   ``failure.category``, ``failure.file``, and ``failure.lineno``.

   "Most recent" is the largest UTC timestamp embedded in the filename
   (``YYYYMMDDTHHMMSS_microseconds``), not ``st_mtime`` and not scoped to
   the current process. Unreadable or structurally invalid files (for
   example corrupted JSON, non-UTF-8 content, invalid filenames, a
   missing string ``failure.category``, FIFOs, or symlinks) are skipped,
   and ``None`` is returned when no valid report remains. See
   :ref:`ffdc-selecting-reports` for the full selection rules.

   Capture is gated by ``TORCH_SPYRE_FFDC=1`` at **write** time only.
   Retrieval does not require that variable, even if it was unset in a
   later session. The directory **does** have to match: if
   ``TORCHINDUCTOR_CACHE_DIR`` (or ``TMPDIR``) differs between capture
   and retrieval, pass the original **report** directory as
   ``output_dir`` — ``<cache-root>/torch-spyre/ffdc_reports`` (or
   ``<tempdir>/torch-spyre-ffdc`` on the fallback path), **not** the
   cache or ``TMPDIR`` root. This function searches ``output_dir`` for
   JSON files; it does not append ``torch-spyre/ffdc_reports``.

   :param output_dir: Directory containing FFDC JSON files. If ``None``,
       uses ``<Inductor cache root>/torch-spyre/ffdc_reports``, where the
       cache root is ``$TORCHINDUCTOR_CACHE_DIR`` or else
       ``<tempdir>/torchinductor_<user>`` from Inductor ``cache_dir()``
       (not ``~/.cache/torch/inductor``). ``<tempdir>`` is
       ``tempfile.gettempdir()``, typically ``/tmp`` on Linux, or
       ``$TMPDIR`` when that is set. Falls back to
       ``<tempdir>/torch-spyre-ffdc`` if that root cannot be resolved.
   :type output_dir: str, optional

   .. code-block:: python

      import torch
      import torch_spyre

      # After a Spyre compile / launch / unimplemented failure in this
      # process (do not wrap arbitrary user code in a bare except):
      report = torch.spyre.get_diagnostic_report()
      if report is not None:
          print(report["failure"]["category"])
          print(report["_report_path"])

   The same function is also available as
   ``torch_spyre.profiler.get_diagnostic_report``. For the enable →
   fail → retrieve → triage workflow, report schema, and
   interpretation notes, see
   :doc:`../user_guide/profiling/ffdc`.

Tensor Operations
-----------------

Spyre tensors are created using the ``device="spyre"`` argument:

.. code-block:: python

   # Create a tensor on Spyre
   x = torch.tensor([1, 2], dtype=torch.float16, device="spyre")

   # Move an existing tensor to Spyre
   y = cpu_tensor.to("spyre")

   # Move back to CPU
   z = x.cpu()

The default dtype for Spyre is ``torch.float16``. See
:doc:`../user_guide/tensors_and_layouts` for details on how tensors are
laid out in device memory.

Compilation
-----------

Spyre models are compiled using ``torch.compile``. Inductor routes to
the Spyre backend automatically when the model is on a Spyre device:

.. code-block:: python

   model = MyModel().to("spyre")
   compiled = torch.compile(model)
   output = compiled(inputs)

See :doc:`../user_guide/running_models` for details and
:doc:`../user_guide/supported_operations` for the list of supported ops.

Model Loading Utilities
-----------------------

The ``torch_spyre.model_utils`` module provides utilities that transfer a
model to Spyre with an optimal per-weight layout. For ``nn.Linear`` layers,
weights are stickified along ``out_features`` (using ``dim_order=[1, 0]``) so
that matrix multiplications can run at full throughput without a host-side
transpose. For ``nn.Embedding`` layers, tables get a gather-optimal
"indirect access" layout (vocab dim outermost) because they are read as a
gather rather than a matmul.

.. function:: torch_spyre.model_utils.load_model_to_spyre(model, dtype=None, use_fp8_weights=False)

   Transfer all parameters and buffers of *model* to Spyre. ``nn.Linear``
   weights use a dimension-swapped layout (``dim_order=[1, 0]``);
   ``nn.Embedding`` tables use a gather-optimal "indirect access" layout
   (vocab dim outermost, hidden dim split into sticks); all other tensors
   use the default layout. Idempotent: parameters already on Spyre are
   skipped.

   When *use_fp8_weights* is ``True``, ``nn.Linear`` weights that are already
   ``torch.float8_e4m3fn`` are loaded directly into KERNEL layout with 2D stick
   ``[2, 64]`` and ``ElementArrangement.QFP8WT``, bypassing any runtime
   quantization step. Non-FP8 parameters are transferred with their normal
   optimal layouts regardless of this flag.

   :param model: The model to transfer.
   :type model: torch.nn.Module
   :param dtype: Target dtype for non-FP8 weight conversion (default: the
       parameter's existing dtype). Ignored for FP8 weights when
       *use_fp8_weights* is ``True``.
   :type dtype: torch.dtype or None
   :param use_fp8_weights: If ``True``, ``torch.float8_e4m3fn`` Linear weights
       are loaded with KERNEL layout and ``QFP8WT`` arrangement. Use this for
       pre-quantized FP8 model checkpoints.
   :type use_fp8_weights: bool
   :returns: The model with all parameters on Spyre.
   :rtype: torch.nn.Module

   Example:

   .. code-block:: python

      from torch_spyre.model_utils import load_model_to_spyre

      model = MyModel()
      load_model_to_spyre(model)
      compiled = torch.compile(model)

.. function:: torch_spyre.model_utils.load_fp8_model_to_spyre(model)

   Convenience wrapper around :func:`load_model_to_spyre` for models whose
   ``nn.Linear`` weights are already quantized to ``torch.float8_e4m3fn``.
   Each FP8 weight is DMA'd directly into KERNEL layout with 2D stick ``[2, 64]``
   and ``ElementArrangement.QFP8WT``, so ``_scaled_mm`` can consume it without
   any runtime quantization overhead.

   Non-FP8 parameters (biases, layer norms, embeddings) are transferred with
   their normal optimal layouts.

   :param model: The pre-quantized FP8 model to transfer.
   :type model: torch.nn.Module
   :returns: The model with all parameters on Spyre.
   :rtype: torch.nn.Module

   Example:

   .. code-block:: python

      from transformers import AutoModelForCausalLM
      from torch_spyre.model_utils import load_fp8_model_to_spyre

      model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-3.3-8b-instruct-fp8")
      model = load_fp8_model_to_spyre(model)
      compiled = torch.compile(model)

.. function:: torch_spyre.model_utils.patch_module_to_for_spyre()

   Monkeypatch ``nn.Module.to`` so that ``model.to("spyre")`` automatically
   applies the optimal weight layout described above. Non-Spyre destinations
   fall through to the original ``to`` implementation.

   Call this once at program startup before any ``.to("spyre")`` call.

   Example:

   .. code-block:: python

      from torch_spyre.model_utils import patch_module_to_for_spyre

      patch_module_to_for_spyre()
      model = MyModel().to("spyre")  # uses optimal layout automatically

Per-tensor upload
~~~~~~~~~~~~~~~~~

:func:`load_model_to_spyre` is built from the functions below. A loader that
uploads each tensor as it reads it, instead of loading the whole model on the
host first, can use them to place every tensor as ``model.to("spyre")`` does.

.. function:: torch_spyre.model_utils.upload_thread_count(num_threads=None)

   The number of upload threads: *num_threads*, else
   ``min(8, torch.get_num_threads())``, kept within 1 to 16.

.. function:: torch_spyre.model_utils.start_upload_thread(device_index)

   Set up the calling thread to upload: set its device to *device_index* and
   give it its own stream from the pool. Use it as a ``ThreadPoolExecutor``
   ``initializer``, with the caller's ``torch.spyre.current_device()``.

.. function:: torch_spyre.model_utils.module_overrides_apply(model, module_path="")

   True if any module from *model* down to *module_path* (a dotted path, both
   ends included) overrides ``_apply``. :func:`load_model_to_spyre` hands such a
   subtree to its ``_apply``, so a per-tensor caller must not upload its tensors.

.. function:: torch_spyre.model_utils.module_tensor_layout(module, name, tensor, dtype=None, use_fp8_weights=False)

   The layout that :func:`upload_module_tensor` gives *tensor* as
   ``module.<name>`` for the same arguments: ``"fp8_kernel"``, ``"linear"``,
   ``"embedding"``, ``"other"`` or ``"buffer"``. An ``nn.Embedding`` table whose
   hidden dim does not tile into sticks warns and gets ``"other"``; call this on
   the thread that walks the model to get the warning there. An upload does not
   need this call.

.. function:: torch_spyre.model_utils.upload_module_tensor(module, name, tensor, dtype=None, use_fp8_weights=False, *, path=None)

   Choose that layout, without the warning, upload *tensor* to Spyre in it and
   return the device tensor, without putting it into *module*. Safe to call on an
   upload thread. *dtype* applies to floating-point and complex tensors only, as
   in ``nn.Module.to``; other tensors, and ``"fp8_kernel"`` weights, keep their
   dtype. *path* names the tensor in the debug log.

.. function:: torch_spyre.model_utils.install_module_tensor(module, name, device_tensor, *, ties=(), path=None)

   Put *device_tensor* into ``module.<name>`` on the calling thread. A buffer is
   replaced; a parameter keeps its Python object. A parameter that cannot keep
   it is replaced, with a warning, in *module* and in each ``(module, name)`` of
   *ties*.

   Example:

   .. code-block:: python

      from concurrent.futures import ThreadPoolExecutor

      import torch
      from torch_spyre.model_utils import (
          install_module_tensor,
          module_overrides_apply,
          module_tensor_layout,
          start_upload_thread,
          upload_module_tensor,
          upload_thread_count,
      )

      with ThreadPoolExecutor(
          upload_thread_count(),
          initializer=start_upload_thread,
          initargs=(torch.spyre.current_device(),),
      ) as pool:
          if not module_overrides_apply(model, module_path):
              module = model.get_submodule(module_path)
              # Optional: raises the embedding warning on this thread.
              module_tensor_layout(module, "weight", host, dtype)
              future = pool.submit(
                  upload_module_tensor, module, "weight", host, dtype
              )
              install_module_tensor(module, "weight", future.result())

Tensor Layouts
--------------

Spyre uses a tiled memory layout that differs from PyTorch's standard
strided layout. The following classes and functions allow inspection and
manipulation of device tensor layouts. See
:doc:`../user_guide/tensors_and_layouts` for background.

.. class:: torch_spyre._C.SpyreTensorLayout

   Describes how a tensor is laid out in Spyre device memory. Each
   ``SpyreTensorLayout`` captures the tiling, padding, and dimension
   mapping required by the hardware.

   Can be constructed in three ways:

   .. code-block:: python

      # From host tensor metadata (automatic layout computation)
      layout = SpyreTensorLayout(host_size=[4, 128], dtype=torch.float16)

      # From host metadata with explicit dimension order
      layout = SpyreTensorLayout(
          host_size=[512, 768],
          host_strides=[768, 1],
          dtype=torch.float16,
          dim_order=[1, 0],  # stickify along the second dimension
      )

      # From explicit device layout parameters
      layout = SpyreTensorLayout(
          device_size=[4, 2, 64],
          stride_map=[128, 64, 1],
          device_dtype=DataFormats.SEN169_FP16,
          valid_elements={(0,): 4, (1, 2): 128},  # host [4, 128]
      )

   The ``dim_order`` parameter controls which logical dimension is
   stickified first. For example, ``dim_order=[1, 0]`` stickifies the
   second dimension, which is the optimal layout for ``nn.Linear`` weights
   on Spyre (see :func:`torch_spyre.model_utils.load_model_to_spyre`).

   .. attribute:: device_size
      :type: list[int]

      Shape on device, including tiling dimensions and padding.

   .. attribute:: stride_map
      :type: list[int]

      Host stride for each device dimension. A value of -1 indicates a
      synthetic or padded dimension with no corresponding host stride.

   .. attribute:: device_dtype
      :type: DataFormats

      The on-device data format (e.g., ``SEN169_FP16``).

   .. attribute:: element_arrangement
      :type: ElementArrangement

      How elements are packed within a stick. Defaults to ``STANDARD``
      and appears in the ``repr`` only when it is non-standard.

   .. method:: elems_per_stick() -> int

      Returns the number of elements per stick for this layout's dtype.

   .. method:: with_element_arrangement(element_arrangement) -> SpyreTensorLayout

      Return a new layout with the given element arrangement, preserving
      all other fields.

      :param element_arrangement: The new element arrangement.
      :type element_arrangement: ElementArrangement
      :rtype: SpyreTensorLayout

.. class:: torch_spyre._C.DataFormats

   Enumeration of Spyre on-device data formats. Each format defines the
   bit-level encoding used in device memory.

   Common values:

   .. attribute:: SEN169_FP16

      Spyre native 16-bit floating point (default for ``torch.float16``).

   .. attribute:: IEEE_FP32

      IEEE 754 single-precision floating point.

   .. attribute:: IEEE_FP16

      IEEE 754 half-precision floating point.

   .. attribute:: BFLOAT16

      Brain floating-point 16-bit format.

   .. attribute:: SEN143_FP8

      Spyre native 8-bit floating point (E4M3 variant).

   .. attribute:: SEN152_FP8

      Spyre native 8-bit floating point (E5M2 variant).

   .. attribute:: SENINT8

      Spyre native 8-bit integer.

   .. method:: elems_per_stick() -> int

      Returns the number of elements that fit in a single 128-byte stick
      for this data format.

.. function:: torch_spyre._C.get_spyre_tensor_layout(tensor) -> SpyreTensorLayout

   Returns the ``SpyreTensorLayout`` for a tensor that resides on a Spyre
   device.

   :param torch.Tensor tensor: A Spyre device tensor.
   :returns: The device layout of the tensor.
   :rtype: SpyreTensorLayout

   .. code-block:: python

      >>> x = torch.randn(4, 128, dtype=torch.float16, device="spyre")
      >>> layout = torch_spyre._C.get_spyre_tensor_layout(x)
      >>> print(layout.device_size)
      [4, 2, 64]

.. function:: torch_spyre._C.set_spyre_tensor_layout(tensor, layout)

   Sets the ``SpyreTensorLayout`` on a Spyre device tensor.

   :param torch.Tensor tensor: A Spyre device tensor.
   :param SpyreTensorLayout layout: The layout to assign.

Warnings
--------

.. function:: torch_spyre._C.get_downcast_warning() -> bool

   Returns whether int64 → int32 downcast warnings are enabled.

.. function:: torch_spyre._C.set_downcast_warning(enabled)

   Enable or disable int64 → int32 downcast warnings.

   :param bool enabled: ``True`` to enable warnings, ``False`` to suppress.

   Can also be controlled via the ``TORCH_SPYRE_DOWNCAST_WARN`` environment
   variable.

Constants
---------

.. data:: torch_spyre.constants.DEVICE_NAME
   :value: "spyre"

   The device name string used to register Spyre with PyTorch.

.. data:: torch_spyre.constants.DISTRIBUTED_BACKEND_NAME
   :value: "spyreccl"

   The backend name used to register the Spyre distributed backend with
   ``torch.distributed``. Pass this string to ``init_process_group(backend=...)``.

Environment Variables
---------------------

**Spyre runtime and compiler:**

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Variable
     - Purpose
   * - ``TORCH_SPYRE_DEBUG=1``
     - Build-time: enable C++ debug logging and ``-O0`` builds.
       Runtime: deprecated, use ``TORCH_LOGS='+torch_spyre'`` instead
       (see ``torch_spyre.logging_config``)
   * - ``TORCH_SPYRE_DOWNCAST_WARN=0``
     - Suppress int64 → int32 downcast warnings
   * - ``TORCH_SPYRE_FFDC=1``
     - Enable first-failure data capture at write time. Retrieve the report
       with :func:`torch.spyre.get_diagnostic_report`
   * - ``TORCH_SPYRE_NUM_HOST_COMPUTE_STREAMS``
     - Size of the host-compute stream pool used by program correction
       (default ``4``, maximum ``8``)
   * - ``SPYRE_HAZARD_TRACKER``
     - Split the program-correction triple across the ``S_prep`` and
       ``S_dev`` streams and let flex insert the cross-stream H2D-to-compute
       edge, overlapping the two stages. Off by default, which keeps the
       single-stream FIFO ordering. On values match flex's grammar exactly:
       ``1``, ``true``, ``t``, ``yes``, ``y``
   * - ``SPYRE_LOG_FILE=path``
     - *Deprecated*. Mapped to the top-level ``spyre`` logger file handler.
       Redirects Spyre Inductor logs to a file
   * - ``TORCH_SENDNN_LOG``
     - SendNN library logging level (default: ``CRITICAL``)
   * - ``DT_DEEPRT_VERBOSE``
     - DeepTools runtime verbosity (default: ``-1``, disabled)
   * - ``DTLOG_LEVEL``
     - DeepTools log level (default: ``error``)

**Compiler / Inductor configuration** (``torch_spyre/_inductor/config.py``):

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Variable
     - Purpose
   * - ``SENCORES``
     - Number of Spyre cores (1--32, default 32)
   * - ``DXP_LX_FRAC_AVAIL``
     - Fraction of LX scratchpad available to the planner (default ``0.2``)
   * - ``LX_PLANNING``
     - Enable LX scratchpad planning (default ``1``; set ``0`` to skip the
       ``scratchpad_planning`` pass)
   * - ``SPYRE_LX_PLANNER_RELAYOUT``
     - Enable certified LX-to-LX movement, exact fused-axis views,
       consumer-compatible producer ordering and same-core restickify
       residency (default ``1``). Set ``0`` to disable these optional
       optimizations; ownership and capacity checks remain active. Allocator
       selection and the LX budget are unchanged. Unsupported ownership or
       insufficient space still uses HBM.
   * - ``CO_OPTIMIZING_LX_PLANNING``
     - Use the co-optimizing LX allocator strategy (default ``1``)
   * - ``CPSAT_TIME_LIMIT_SECONDS``
     - Wall-clock budget for one CP-SAT solve (default ``60``; ``0``
       disables the limit). Applies to the cost-objective solve, or to each
       stage of the lexicographic ladder separately (the ladder runs without
       a cost objective, or in its place under
       ``CPSAT_TABLE_LOWERING_FALLBACK``). A solve that stops at the limit
       with an incumbent returns a feasible plan not proven optimal and logs a
       warning naming the solve: ``cost objective``, or the ladder stage
       (``residency``, ``cut tiebreak``, ``parallelism``, ``division shape``,
       ``tile count``).
   * - ``CPSAT_TABLE_CAP``
     - The largest table, in entries, that the table lowering of the CP-SAT
       cost objective (``scratchpad/cpsat_table_lowering.py``) makes
       (``config.cpsat_table_cap``; default ``8192``). By default an
       objective that needs a larger table is refused with
       ``TableLoweringError``, which fails the compile: raise the cap, or
       set ``CPSAT_TABLE_LOWERING_FALLBACK``
   * - ``CPSAT_TABLE_LOWERING_FALLBACK``
     - What a CP-SAT solve does when the table lowering refuses its cost
       objective, for a table past ``CPSAT_TABLE_CAP`` or a node it has no
       lowering for (``config.cpsat_table_lowering_fallback``; default
       ``0``). ``0`` fails the compile with ``TableLoweringError``. ``1``
       logs a warning that names the refusal and solves by the
       lexicographic ladder objective instead, which prices no relayout
   * - ``HBM_POOL_PLANNING``
     - Enable HBM-pool planning for intermediates not in LX
       (default ``1``)
   * - ``FRONTEND_POOL_ALLOCATION``
     - Allocate each SDSC bundle's HBM pool as a front-end PyTorch tensor
       passed in as ``%pool_base_addr``, instead of the backend
       self-allocating via ``sdscbundle.device_mem_allocate``
       (default ``0``)
   * - ``SPYRE_BACKEND_LOOP_UNROLL``
     - Enable SDSC-bundle backend loop unrolling (default ``1``). Set ``0``
       to preserve counted device loops; this requires autopilot. Set before
       importing torch-spyre. Accepts case-insensitive ``1``/``true``/``yes``
       and ``0``/``false``/``no``; invalid values raise an error. The resolved
       boolean is part of the kernel cache key. See
       :doc:`/compiler/working_set_reduction` for Python configuration.
   * - ``SPYRE_K_FAST_PLAIN_REDUCTIONS``
     - Give split plain reductions (sum, mean, max, min, prod, exx2, absmax and
       quantscalepertokenfp8) the K-fast core order of split-K matmuls, so the
       cores that share one output slice get adjacent core IDs (default ``1``)
   * - ``SPYRE_K_FAST_CONV2D``
     - Give direct conv2d and conv1d (``SPYRE_CONV2D_DIRECT=1``) the same order
       when they split their in-channel loop (default ``1``)
   * - ``SPYRE_K_FAST_TOPK``
     - Give topk and the index-masking ops (keep_by_index, mask_by_index) the
       same order when they split k (default ``1``)
   * - ``BUNDLE_SYMBOLIC_ARGS``
     - Emit LPDDR5 tensor addresses as runtime symbols rather than baked
       integers (default ``1``)
   * - ``LAYOUT_SOLVER``
     - LX scratchpad layout solver strategy: ``cpsat`` (default),
       ``bestfit``, ``firstfit``, ``simulated_annealing``.
       See :doc:`/compiler/scratchpad_planning`
   * - ``SPYRE_INDUCTOR_ENABLE_REDUCTION_TILING``
     - Enable reduction tiling in the pre-scheduling pipeline (default
       ``1``)
   * - ``SPYRE_LOG_PASSES``
     - Comma-separated list of pass names after which to log the
       op-spec IR at pipeline stage boundaries (default empty)
   * - ``TORCH_SPYRE_TIMING``
     - Record structured per-compile frontend timings: one JSON event per
       pass pipeline and per pass, with input/output graph sizes and
       analysis-call counts, plus PyTorch's own compile phases (default
       ``0``)
   * - ``TORCH_SPYRE_TIMING_OUT``
     - Destination for the ``TORCH_SPYRE_TIMING`` record. The pid is
       inserted before the suffix, so ``rec.json`` is written as
       ``rec.<pid>.json``. Empty writes nothing (default empty)
   * - ``TORCH_SPYRE_TIMING_TRACE``
     - Also open each ``TORCH_SPYRE_TIMING`` region (pipelines, passes,
       per-kernel stages) as a span of the same name in a recording
       ``torch.profiler`` trace. Works without ``TORCH_SPYRE_TIMING``
       (default ``0``)
   * - ``TORCH_SPYRE_FRONTEND_ONLY``
     - Measurement mode: run a compile through backend-input generation and
       stop before the backend compiler. Produces no runnable kernel --
       calling one raises (default ``0``)
   * - ``SPYRE_DUMP_COST``
     - Print the predicted-runtime report after pre-scheduling: one total
       plus a per-kernel breakdown (default ``0``).
       See :doc:`/compiler/cost_model`
   * - ``MAX_BUCKETS``
     - Maximum number of buckets, ``max / granularity``, a declared dimension
       may have (default ``256``)
   * - ``SPYRE_INDUCTOR_IGNORE_WORK_DIV_HINTS``
     - Ignore ``spyre_hint(work_div={...})`` work-division hints and use
       the automatic work-distribution planner (default ``0``)
   * - ``SPYRE_INDUCTOR_IGNORE_SPAN_OVERFLOW_HINTS``
     - Ignore the compiler-generated span-overflow coarse-tiling hints.
       Defaults to ``1`` (disabled/opt-in): set to ``0`` to enable
       automatic span-overflow coarse tiling. A tiling that nests more than
       one loop level, which a very large matmul can need, raises
       ``Unsupported`` (#6088).
   * - ``SPYRE_INDUCTOR_SDSC_CACHE``
     - Cache and reuse ``sdsc.json`` files during codegen when two OpSpecs
       produce identical SuperDSC content, reducing bundle size for
       programs with loops (default ``1``; set ``0`` to disable)
   * - ``SPYRE_VALIDATE_OP_SPECS``
     - Validate OpSpecs at pipeline stage boundaries to catch invariant
       violations early (default ``1``; set ``0`` to disable)
   * - ``SPYRE_VALIDATE_EVERY_PASS``
     - Check the topological order of ``graph.operations`` after every
       pre-scheduling pass, to name the pass that broke it. The check
       after the last pass always runs (default ``0``; set ``1`` to
       enable)
   * - ``SPYRE_CONV2D_DIRECT``
     - Emit a native conv2d SDSC (``opFuncName="conv2d"`` on the ``pt``
       unit) instead of the im2col + matmul decomposition. Off by default
       (``0``); the decomposition remains the default path and the fallback
       for grouped, transposed, or non-fp16 cases. Despite the name, it also
       lowers conv1d (3D input)
   * - ``SPYRE_INDUCTOR_DISABLE_CONV2D_SPATIAL_SPLIT``
     - For a strided direct-lowered conv2d, forbid splitting the output
       spatial dims across cores so each core computes whole spatial rows
       and columns (default ``1``; set ``0`` to opt out)
   * - ``TORCH_SPYRE_KTIR``
     - Opt-in OpSpec-to-KTIR emitter (experimental). When enabled the
       scheduler emits ``async_compile.ktir(...)`` instead of the SDSC
       bundle; inert by default (``0``), leaving the SDSC path unchanged
   * - ``KTIR_DEVICE_MLIR``
     - Path to a ``.mlir`` file declaring the target device for the KTIR
       execution path (default empty)
   * - ``SPYRE_BACKEND_COMPILE_TIMEOUT_SECONDS``
     - Wall-clock limit on one backend-compiler (``dbo-opt``) invocation,
       on both the SDSC bundle and KTIR paths (default ``60``;
       non-positive values disable the limit)
   * - ``SPYRE_BACKEND_PASS_TIMING``
     - Record each ``dbo-opt`` run in ``<temp
       dir>/spyre-pass-timing-<uid>/<pid>-<ns>/<kernel>/<bundle dir name>/``,
       one ``<pid>-<ns>`` directory per process: its start, end,
       duration and exit status as ``dbo-opt.span.rank<RANK>.json`` and,
       through ``dbo-opt``'s ``--dbo-pass-trace-to`` (newer deeptools only),
       each pass execution with its start, duration and thread as
       ``dbo-opt.passes.rank<RANK>.json``; a profiler trace exported with
       ``export_chrome_trace`` gets the runs of its process that it overlaps.
       Debug aid; ``1``/``true``/``yes`` or ``0``/``false``/``no`` (default
       ``0``), and not part of the cache key
   * - ``ENABLE_LX_CONTEXT_SWITCHING``
     - Bracket opaque ``FallbackKernel`` calls that have no native Spyre
       lowering with per-buffer LX dump and restore clones, so LX-resident
       buffers survive the call (default ``1``; set ``0`` to disable)
   * - ``SPYRE_LX_SOLVER_RELAYOUT``
     - Let a co-optimizing solver that decides LX relayouts (today only
       CP-SAT) choose them (default ``1``). Set ``0`` to offer it no relayout
       candidates, so an edge whose views differ spills to HBM and nothing
       else about the plan changes. Unlike ``SPYRE_LX_PLANNER_RELAYOUT=0``,
       restickify residency and fused-axis views stay on. Used by the
       cost-model sweep to measure the spill side of an edge
   * - ``SPYRE_LX_COMPLETED_REDUCTION_RELAYOUT``
     - Let a split reduction's finished value stay in LX as the source of a
       relayout copy that reads only the finishing cores (default ``1``). Set
       ``0`` to keep those results in HBM while ordinary relayouts stay on,
       rolling back only this feature
   * - ``SPYRE_LX_SOLVER_RELAYOUT_GROUPS_PER_EDGE``
     - Number of destination views the CP-SAT relayout enumeration keeps per
       (source, consumer) edge, cheapest first (default ``4``; ``0`` keeps
       every view)
   * - ``SPYRE_LX_SOLVER_RELAYOUT_PRESOLVE_MAX_COPIES``
     - For unpriced CP-SAT solves, skip presolve above this many relayout
       copies (default ``0``, which disables the threshold)
   * - ``SPYRE_READ_COPY_ELISION``
     - Remove a proven-redundant read copy after LX planning, including a
       nested ``for_each_tile``'s per-trip tile copy of a graph input; a failed
       proof leaves the graph unchanged (default ``1``; set ``0`` to disable)
   * - ``SPYRE_DUMP_COST_EXPR_FILE``
     - Append one JSON record per co-optimized graph with the symbolic cost
       objective, the chosen symbol values, each term evaluated under them,
       the terms the solver adds outside the expression, and the total it
       minimized (default empty)
   * - ``SPYRE_DUMP_COST_FILE``
     - Destination file for the ``SPYRE_DUMP_COST`` output. Empty writes to
       stderr (default empty)
   * - ``SPYRE_KERNEL_CACHE``
     - Cache compiled Spyre kernels on disk and reuse them across
       invocations (default ``0``; set ``1`` to enable). When enabled,
       ``LIB_VERSION_FILE`` must point at the compiler version file, which
       supplies the compiler version for the cache key. If it is unset, the
       cache key cannot be computed: torch-spyre logs a warning and compiles
       that kernel without caching instead of failing. Set
       ``SPYRE_KERNEL_CACHE=0`` to run without caching when no version file is
       available
   * - ``LIB_VERSION_FILE``
     - Path to the compiler version file read to form the kernel-cache key.
       Used when ``SPYRE_KERNEL_CACHE=1``; if it is unset while caching is on,
       that kernel is compiled without caching and a warning is logged
   * - ``TORCH_SPYRE_PRECOMPUTED_KERNEL_KEY``
     - Reuse the kernel-cache key that codegen stored in the generated
       wrapper, instead of building the SDSC JSON of every OpSpec again just
       to compute the key when a cached wrapper is loaded (default ``0``; set
       ``1``, ``true`` or ``yes`` to enable). Needs ``SPYRE_KERNEL_CACHE=1``.
       The stored key is used only when its fingerprint (versions, config,
       torch-spyre sources and ``_C`` file) matches the running process;
       otherwise the key is computed as usual. Any edit under
       ``torch_spyre/_inductor`` changes the fingerprint, so a build with
       local edits computes its keys again. ``verify`` computes both and
       raises ``PrecomputedKernelKeyMismatch`` if they differ. Any other value
       warns and leaves it off. Generated wrappers now pass a
       ``precomputed_key`` keyword to ``async_compile.sdsc()``, so code that
       replaces ``sdsc`` must accept it
   * - ``TORCH_SPYRE_CACHE_SCAN``
     - Let the FX graph and AOTAutograd caches keep graphs that use the
       ``scan`` op, such as attention built on ``for_each_tile`` (default
       ``1``; set ``0`` to disable). Without it, these graphs compile again in
       every process. It uses Inductor's ``unsafe_marked_cacheable_functions``
       (see ``_allow_scan_graph_caching``). With ``SPYRE_KERNEL_CACHE=1`` too,
       a restart also reuses the compiled Spyre kernels for these graphs
   * - ``SPYRE_NUM_CPUS``
     - CPUs CP-SAT uses to size its search worker pool (config
       ``num_cpus``; ``config.patch(num_cpus=1)`` gives one worker). When
       unset, or not a positive integer, ``num_cpus`` is ``None`` and the
       count is derived from the cgroup v2 quota, then ``psutil``, then
       ``os.cpu_count()``. Not part of the compile cache key, so a cached
       compile is reused whatever the value
   * - ``AUTO_COARSE_TILING``
     - Let the co-optimizing solver choose coarse tiling for ops the search
       deems tileable (default ``0``)
   * - ``SPYRE_SINK_COLLECTIVE_WAITS``
     - Schedule each collective wait as late as its consumers allow, so
       compute that does not depend on the collective runs in its own bundle
       rather than being fused behind the wait (default ``0``)
   * - ``SPYRE_LX_EXTENDED_OWNERSHIP``
     - Enable the optional ownership proofs and local reads added after prefix
       support (default ``1``; set ``0`` to keep the earlier ownership and
       prefix rules)
   * - ``SPYRE_NDO_MATMUL_OUTPUT_REORDER``
     - Extend the phase-2 matmul perf reorder (NDO) to the matmul's own output
       buffer in addition to its input buffers (default ``0``)
   * - ``MIN_RESERVED_DIM_SIZE``
     - Minimum size a reserved dimension is held to when reserving HBM for a
       dynamic shape (default ``8``)

**Device enumeration** (``torch_spyre/csrc/spyre_device_enum.cpp``):

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Variable
     - Purpose
   * - ``AIU_WORLD_SIZE``
     - Override the visible Spyre device count
   * - ``SPYRE_DEVICES``
     - Comma-separated list of device indices to expose
   * - ``FLEX_DEVICE``
     - Select the underlying flex runtime mode (``PF``, ``VF``, or
       ``MOCK``)
   * - ``LOCAL_RANK``
     - Per-process rank set by torchrun. Seeds the logical Spyre device
       index of a thread first used before the runtime starts, when
       ``set_device()`` has not been called (0 when unset; invalid or
       out-of-range values raise). A thread first used after it starts
       gets the runtime's card

**Internal:**

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Variable
     - Purpose
   * - ``IS_INDUCTOR_SPAWNED_SUBPROCESS``
     - Marker set by Inductor when spawning compile subprocesses

**Useful PyTorch knobs (not defined by torch-spyre):**

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Variable
     - Purpose
   * - ``TORCH_LOGS="+inductor"``
     - Verbose PyTorch Inductor logging
   * - ``TORCH_COMPILE_DEBUG=1``
     - Dump Inductor debug artifacts
   * - ``TORCHINDUCTOR_COMPILE_THREADS``
     - Number of Inductor compile workers. Independent backend kernels
       compile in parallel when this is greater than ``1``; a value of
       ``1`` executes compilation inline

Compiler Stack
==============

This section describes the full compilation pipeline that transforms
PyTorch models into programs executable on the Spyre hardware.

The pipeline consists of two compilers:

* **Inductor front-end** — an open-source PyTorch Inductor extension
  implemented as part of Torch-Spyre. It maps FX graphs to Spyre
  operations and generates SuperDSC specifications.
* **DeepTools back-end** — a proprietary compiler that translates
  SuperDSC into optimized Spyre program binaries.

The documentation is organized in four parts:

* **Overview** — the big-picture architecture of the compilation
  pipeline.
* **Compilers** — deep dives on the Inductor front-end and the DeepTools
  back-end.
* **Operations** — how to add new operations to the Spyre backend.
* **Optimization passes** — the transformations applied by the
  front-end. These are presented in pipeline order: working set
  reduction first (the design concept), then coarse-tiling (the IR
  rewrite that implements it), then work-division across cores, then
  scratchpad placement (all pre-scheduling), then HBM pool planning
  (post-fusion, after bundle boundaries are final).

For the project workflow around enabling and triaging new ops (issues,
test coverage, bug classification), see :doc:`/contributing/op_enablement`.

.. toctree::
   :maxdepth: 2
   :caption: Overview

   architecture
   sharded_tensors

.. toctree::
   :maxdepth: 2
   :caption: Compilers

   inductor_frontend
   backend
   ktir

.. toctree::
   :maxdepth: 2
   :caption: Operations

   adding_operations
   indirect_access
   indirect_access_work_division
   element_arrangement

.. toctree::
   :maxdepth: 2
   :caption: Optimization passes

   working_set_reduction
   loop_nodes
   marker_resolution
   layout_optimization
   cost_model
   restickify_cost_model
   span_overflow_hint_analysis
   work_division_planning
   scratchpad_planning
   co_optimizer
   simulated_annealing_layout
   sa_co_optimization
   native_packer_performance
   hbm_pool_planning

.. toctree::
   :maxdepth: 2
   :caption: Validation

   graph_invariants

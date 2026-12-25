# This repository's half of the bench-* targets; the generic ones and the
# BENCH_* plumbing ship with the engine. See `spyre-bench mk`.
# Advisory only: nothing here depends on the architecture, card count or queue.
#   make bench-validate | bench-list | bench-cases | bench-explain CASE=... | bench-plan
#        bench-verdict | bench-smoke | bench-nightly-smoke | bench-kernel-cost
#        bench-case BENCH_CASE_OP=... (the adapter a case's run.command calls)

# Defaults we differ on; set before the include, which uses ?= throughout.
BENCH_ENVIRONMENT ?= spyre-1card
BENCH_RESULTS_DIR ?= bench-results
# Also the fragment's default, set here too so bench-case needs no engine.
BENCH_DIR ?= benchmarks

BENCH_MK ?= spyre-bench
_bench_fragment := $(shell $(BENCH_MK) mk --path 2>/dev/null)
-include $(_bench_fragment)

# BENCH_MK, not BENCH: a target may swap BENCH for a stub with no `mk` verb.
# Without the engine the fragment is absent, so the generic targets would not
# exist and `make bench-validate` would die. Keep the graceful skip.
ifeq ($(_bench_fragment),)
bench-validate bench-list bench-cases bench-explain bench-plan bench-run bench-verdict bench-smoke:
	@echo "bench: '$@' needs spyre-bench, which is not installed." >&2; \
	if [ -n "$(BENCH_REQUIRED)" ] || [ -z "$(BENCH_OPTIONAL)" ]; then \
		echo "bench: set BENCH_OPTIONAL=1 to skip instead of failing" >&2; exit 2; \
	else echo "bench: skipped (BENCH_OPTIONAL=1)" >&2; fi
endif

# Where run_kernel_case.py put the cost sidecars; bench-kernel-cost folds them.
BENCH_KERNEL_COST_DIR ?= $(BENCH_RESULTS_DIR)/suite/kernel_cost
BENCH_KERNEL_COST_OUT ?= $(BENCH_RESULTS_DIR)/kernel-cost
# The interpreter with spyre-clickhouse-ingest; CI points it at its own venv.
BENCH_KERNEL_COST_PY ?= python3
# Where the suite put its compile summaries; bench-compile-cost folds them.
BENCH_COMPILE_COST_DIR ?= $(BENCH_RESULTS_DIR)/suite/compile
BENCH_COMPILE_COST_OUT ?= $(BENCH_RESULTS_DIR)/compile-cost
BENCH_COMPILE_COST_PY ?= $(BENCH_KERNEL_COST_PY)
BENCH_STUB ?= python3 $(BENCH_DIR)/tools/bench_stub.py
# The one path from a case to the runner, so the catalog names no private flag.
BENCH_CASE_PY ?= python3

.PHONY: bench-nightly-smoke bench-kernel-cost bench-compile-cost bench-case

bench-case: ## Run one kernel-ops or model-layer case (used by the adopted bundles' run.command).
	@test -n "$(BENCH_CASE_OP)$(BENCH_CASE_MODEL)" || { \
		echo "usage: make bench-case BENCH_CASE_OP=<op> BENCH_CASE_SHAPE=<shapes>" >&2; \
		echo "   or: make bench-case BENCH_CASE_MODEL=<model> BENCH_CASE_CONFIG=<config> BENCH_CASE_MODE=<mode>" >&2; \
		echo "  plus: BENCH_SUITE_DIR=<dir> BENCH_RAW_DIR=<dir> [BENCH_REPEAT_DIR=<dir>]" >&2; \
		exit 2; }
	$(BENCH_CASE_PY) $(BENCH_DIR)/tools/run_kernel_case.py \
		$(if $(BENCH_CASE_OP),--op '$(BENCH_CASE_OP)' --shape '$(BENCH_CASE_SHAPE)') \
		$(if $(BENCH_CASE_MODEL),--model '$(BENCH_CASE_MODEL)' --config '$(BENCH_CASE_CONFIG)' --mode '$(BENCH_CASE_MODE)') \
		--suite-dir '$(BENCH_SUITE_DIR)' \
		--raw-dir '$(BENCH_RAW_DIR)' \
		--repeat-dir '$(BENCH_REPEAT_DIR)'

bench-kernel-cost: ## Fold the suite's per-kernel cost sidecars into one results file (record_type kernel_cost); BENCH_INGEST=1 records it, needing BENCH_SUBJECT_ID. Run after bench-run.
	@if [ ! -d '$(BENCH_KERNEL_COST_DIR)' ]; then \
		echo "bench: no $(BENCH_KERNEL_COST_DIR): the suite ran with BENCH_KERNEL_COST=0, or compiled no kernel" >&2; \
		exit 0; \
	fi; \
	$(BENCH_KERNEL_COST_PY) -c 'import spyre_clickhouse_ingest' 2>/dev/null || { \
		echo "bench: 'kernel-cost' skipped: $(BENCH_KERNEL_COST_PY) has no spyre-clickhouse-ingest. Install it: uv pip install ./extensions/clickhouse-ingest, or set BENCH_KERNEL_COST_PY" >&2; \
		test -n '$(_bench_soft)' || exit 2; exit 0; \
	}; \
	$(BENCH_KERNEL_COST_PY) -m spyre_clickhouse_ingest.kernel_cost '$(BENCH_KERNEL_COST_DIR)' --out '$(BENCH_KERNEL_COST_OUT)' --force || exit $$?; \
	if [ '$(BENCH_INGEST)' != '1' ]; then \
		echo "bench: wrote $(BENCH_KERNEL_COST_OUT) (BENCH_INGEST=1 to record it in spyre_v2)"; \
		exit 0; \
	fi; \
	if [ -z '$(BENCH_SUBJECT_ID)' ]; then \
		echo "bench-kernel-cost: recording needs BENCH_SUBJECT_ID (the subject artifact)" >&2; \
		exit 2; \
	fi; \
	$(BENCH_KERNEL_COST_PY) -m spyre_clickhouse_ingest results --kind benchmarks --benchmarks-dir '$(BENCH_KERNEL_COST_OUT)' \
		--component torch-spyre --artifact-id '$(BENCH_SUBJECT_ID)' --arch '$(or $(BENCH_ARCH),$(shell uname -m))' \
		--trigger-type perf

bench-compile-cost: ## Fold the suite's per-process compile summaries into one results file (record_type compile_pass); BENCH_INGEST=1 records it, needing BENCH_SUBJECT_ID. Run after bench-run.
	@if [ ! -d '$(BENCH_COMPILE_COST_DIR)' ]; then \
		echo "bench: no $(BENCH_COMPILE_COST_DIR): the suite ran without SPYRE_PERF_COMPILE_REPORT=1, or compiled nothing" >&2; \
		exit 0; \
	fi; \
	$(BENCH_COMPILE_COST_PY) -c 'import spyre_clickhouse_ingest' 2>/dev/null || { \
		echo "bench: 'compile-cost' skipped: $(BENCH_COMPILE_COST_PY) has no spyre-clickhouse-ingest. Install it: uv pip install ./extensions/clickhouse-ingest, or set BENCH_COMPILE_COST_PY" >&2; \
		test -n '$(_bench_soft)' || exit 2; exit 0; \
	}; \
	$(BENCH_COMPILE_COST_PY) -m spyre_clickhouse_ingest.compile_cost '$(BENCH_COMPILE_COST_DIR)' --out '$(BENCH_COMPILE_COST_OUT)' --force || exit $$?; \
	if [ '$(BENCH_INGEST)' != '1' ]; then \
		echo "bench: wrote $(BENCH_COMPILE_COST_OUT) (BENCH_INGEST=1 to record it in spyre_v2)"; \
		exit 0; \
	fi; \
	if [ -z '$(BENCH_SUBJECT_ID)' ]; then \
		echo "bench-compile-cost: recording needs BENCH_SUBJECT_ID (the subject artifact)" >&2; \
		exit 2; \
	fi; \
	$(BENCH_COMPILE_COST_PY) -m spyre_clickhouse_ingest results --kind benchmarks --benchmarks-dir '$(BENCH_COMPILE_COST_OUT)' \
		--component torch-spyre --artifact-id '$(BENCH_SUBJECT_ID)' --arch '$(or $(BENCH_ARCH),$(shell uname -m))' \
		--trigger-type perf

bench-nightly-smoke: ## The nightly's plan -> run -> verdict with a card-free stub; nothing is measured or ingested.
	@$(MAKE) --no-print-directory bench-run bench-verdict BENCH='$(BENCH_STUB)' BENCH_REQUIRED=1 \
		BENCH_INGEST=0 BENCH_PREFIX= BENCH_RUN_ID=stub BENCH_PURPOSE=nightly BENCH_SELECTION=$(or $(BENCH_SELECTION),ops-core)

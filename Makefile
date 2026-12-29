# HELP
# This will output the help for each task
.PHONY: help
help: ## Show this help message
	@awk 'BEGIN {FS = ":.*?## "} /^[0-9a-zA-Z_-]+:.*?## / {printf "\033[36m%-30s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

.DEFAULT_GOAL := help

PYTEST_ARGS ?= -v
TEST_CONFIGS ?= tests/configs/torch_spyre_tests

# TEST_TYPE selects which suite subset to run. These tier names ARE the
# test_suite_config.labels vocabulary directly -- there is no alias layer,
# and a config only runs under a tier if it explicitly carries that label
# (configs with no labels field run under nothing):
#   smoke            — fast sanity checks (~4 suites)
#   unit             — all functional tests, excludes special-purpose hardware
#   integration      — device-layer surfaces flex and deeptools/dxp_standalone
#                       exercise most: streams, job launch plans, codegen,
#                       LX/scratchpad planning, tensor layout, allocator/GC,
#                       D2D copies (used as the default in integration-tests.yaml,
#                       triggered by those upstream repos)
#   regression       — everything (unit + LX-planning) under TEST_CONFIGS;
#                      default for `make tests`
#   trunk            — everything torch-spyre's four push-to-main workflows
#                      cover across tests/configs/ (torch_spyre_tests,
#                      distributed_tests, model_ops_tests, upstream_tests,
#                      upstream_tests_beta), not just TEST_CONFIGS -- so
#                      `make tests TEST_TYPE=trunk` matches what actually
#                      runs on a push to main. Filtered by the trunk label,
#                      same as every other tier -- no directory list to
#                      maintain here.
#   perf             — spyre-perf-suite benchmark (shells out, not a pytest
#                      config suite); writes report.xml into RESULTS_DIR
#   suite_<group>    — all configs inside the <group>/ sub-directory
#                      (e.g. suite_inductor, suite_tensors)
#   <label>          — any arbitrary label defined in test_suite_config.labels
#
# Empty / unset defaults to "regression" (all configs under TEST_CONFIGS
# labeled for full functional coverage).
TEST_TYPE ?= regression

# Tiers whose results already exist for the artifact under test, so their configs
# need not run again. Empty by default, which keeps every existing invocation
# byte-identical -- a delta only happens when a caller deliberately asks for one.
# CI fills it from .github/scripts/resolve_covered_tiers.py; set it by hand to
# reproduce a CI delta locally:
#   make tests TEST_TYPE=regression TEST_EXCLUDE_TIERS=integration
TEST_EXCLUDE_TIERS ?=

# Where TEST_TYPE=perf writes its benchmark report. Flat /tmp/results so the CI
# ClickHouse push step (`spyre_clickhouse_ingest results` globs *.xml non-recursively) finds it
# alongside every other suite's JUnit XML, with no per-suite subdirectory.
RESULTS_DIR ?= /tmp/results

# Path to the OOT config checker script (relative to repo root)
CHECK_SCRIPT  := tests/scripts/check_oot_configs.py

# Path to the config filter script (relative to repo root)
FILTER_SCRIPT := tests/oot_framework/utils/filter_configs.py

# Expands to nothing when TEST_EXCLUDE_TIERS is empty, so the filter command line
# is unchanged for a full run.
_EXCLUDE_ARG = $(if $(strip $(TEST_EXCLUDE_TIERS)),--exclude-tiers "$(strip $(TEST_EXCLUDE_TIERS))")

# Config directory to scan (override to narrow/broaden the scope)
CHECK_CONFIGS ?= tests/configs/torch_spyre_tests

# Optional: scope checks to one test file. Unset = auto-discover all.
TEST_FILE ?=

# Internal: only pass --test-file when TEST_FILE is set
_TEST_FILE_ARG := $(if $(TEST_FILE),--test-file $(TEST_FILE),)

# ---------------------------------------------------------------------------
# Developer tooling
# ---------------------------------------------------------------------------

.PHONY: setup
setup: ## Reinstall torch-spyre into the active venv (uv sync --all-extras --reinstall-package torch-spyre)
	uv sync --all-extras --active --inexact --reinstall-package torch-spyre -v

.PHONY: precommit
precommit: ## Run all pre-commit hooks against every file
	pre-commit run --all-files

# Advisory benchmark wrappers (bench-validate, bench-run, ...); see benchmarks/README.md.
# SENPERFORMANCE=2 is what TEST_TYPE=perf sets for pt_util; here it prefixes `bench-run` only.
BENCH_PREFIX = SENPERFORMANCE="$${SENPERFORMANCE:-2}"
include mk/bench.mk

.PHONY: bench-check-ids
bench-check-ids: ## Check the benchmarks/ identity blocks against the ingest derivation (needs spyre-bench, pyyaml, regex, lxml, clickhouse-connect)
	@python3 benchmarks/tools/check_identity_ids.py

# ---------------------------------------------------------------------------
# Test suites
# ---------------------------------------------------------------------------

.PHONY: tests
tests: ## Run torch spyre tests, fanning out into tests-single-card + tests-multi-card (see below) so distributed configs always run on the right card count. Narrow scope with TEST_TYPE=smoke|unit|integration|regression|trunk|perf|suite_<group>. TEST_CONFIGS may point at a config directory (filtered by TEST_TYPE, then split by card count) or a single config yaml file (run directly, no split); ignored when TEST_TYPE=trunk (scans tests/configs/ directly, filtered by the trunk label).
# TEST_TYPE=perf is a benchmark mode, not a pytest-config suite: it does not
# run the OOT config machinery below. It shells out to the installed
# spyre-perf-suite console script (a wheel dependency of the dev image) and
# writes report.xml into RESULTS_DIR. Keeping it a mode of `tests` lets CI call
# it through the same `make tests TEST_TYPE=...` entry point as every other
# suite, so no new Makefile target or Jenkins wiring is needed.
#
# SENPERFORMANCE=2 must be in the environment before spyre-perf-suite launches
# its benchmark subprocesses (which import torch and initialize the Spyre
# runtime). Only then does the compiler emit the per-kernel ideal_cycles.json
# that PT-active utilization (pt_util%) is computed from; without it that metric
# is absent or zero. The ${VAR:-2} default leaves an inherited value (base
# image or caller) untouched, and prefixing the command scopes the export to
# this one invocation rather than every `make tests` target.
ifeq ($(TEST_TYPE),perf)
	@mkdir -p "$(RESULTS_DIR)"
	@# --ops-only: OPS here; models run in hf-adapters-dev (--hf-only), which has the
	@# transformers pin they need. Needs a spyre-perf-suite wheel declaring the flag.
	@# The suite collects compile cost by default; that is cadence work, so opt out.
	@# Probed: an image older than spyre-perf-suite #301 knows neither flag.
	set -e; \
	set -- --no-experimental --stacks torch-spyre --ops-only; \
	if spyre-perf-suite --help 2>/dev/null | grep -q -- '--no-compile-report'; then \
		if [ "$(SPYRE_PERF_COMPILE_REPORT)" = "1" ]; then \
			set -- "$$@" --compile-dir "$(RESULTS_DIR)/compile"; \
		else \
			set -- "$$@" --no-compile-report; \
		fi; \
	elif [ "$(SPYRE_PERF_COMPILE_REPORT)" = "1" ]; then \
		echo "WARNING: this spyre-perf-suite has no compile report (needs #301); no compile cost this run" >&2; \
	fi; \
	SENPERFORMANCE="$${SENPERFORMANCE:-2}" spyre-perf-suite "$$@" \
		--report "$(RESULTS_DIR)/report.txt"
	@test -f "$(RESULTS_DIR)/report.xml" || \
		{ echo "ERROR: spyre-perf-suite did not emit $(RESULTS_DIR)/report.xml" >&2; \
		  exit 1; }
# The single-card and multi-card legs run as two separate run_test.sh
# invocations, and run_test.sh writes the caller's --junit-xml destination with
# a truncating merge once per invocation. If both legs share one
# --junit-xml=FILE the second leg overwrites the first, so only one leg's
# results survive. Give each leg its own file when the caller asked for a
# report: the single-card leg keeps the requested path (so existing consumers
# see the same name), and the multi-card leg writes a "<stem>-multi-card.xml"
# sibling. CI ingesters glob *.xml, so both files are collected. With no
# --junit-xml the sed is a no-op and both legs run with PYTEST_ARGS unchanged.
else ifneq ($(wildcard $(TEST_CONFIGS)/.),)
	@rc=0; \
	_single_args='$(PYTEST_ARGS)'; \
	_multi_args="$$(printf '%s' '$(PYTEST_ARGS)' | sed -E 's#(--junit-xml[= ]+[^ ]*)\.xml#\1-multi-card.xml#')"; \
	$(MAKE) tests-single-card TEST_TYPE="$(TEST_TYPE)" TEST_CONFIGS="$(TEST_CONFIGS)" TEST_EXCLUDE_TIERS="$(TEST_EXCLUDE_TIERS)" PYTEST_ARGS="$$_single_args" || rc=1; \
	$(MAKE) tests-multi-card TEST_TYPE="$(TEST_TYPE)" TEST_EXCLUDE_TIERS="$(TEST_EXCLUDE_TIERS)" PYTEST_ARGS="$$_multi_args" || rc=1; \
	exit $$rc
else
	@if [ ! -f "$(TEST_CONFIGS)" ]; then \
		echo "ERROR: TEST_CONFIGS not found (expected a directory or a config file): $(TEST_CONFIGS)" >&2; \
		exit 1; \
	fi
	@TORCH_SPYRE_TEST_TYPE="$(TEST_TYPE)" bash tests/run_test.sh $(TEST_CONFIGS) $(PYTEST_ARGS)
endif

# Single-card / multi-card split, by scoping the scan to (or excluding) tests/configs/distributed_tests/.
#   make tests-single-card TEST_TYPE=integration  # 45 configs, torch_spyre_tests, 1 card
#   make tests-multi-card  TEST_TYPE=integration  # 9 configs, distributed_tests, 2 cards
#   make tests-single-card TEST_TYPE=regression   # 103 configs, torch_spyre_tests, 1 card
#   make tests-multi-card  TEST_TYPE=regression   # 9 configs, distributed_tests, 2 cards
#   make tests-single-card TEST_TYPE=trunk        # 177 configs, full tree minus distributed_tests, 1 card
#   make tests-multi-card  TEST_TYPE=trunk        # 9 configs, distributed_tests, 2 cards
.PHONY: tests-single-card tests-multi-card
tests-single-card: ## Run TEST_TYPE's non-distributed slice only (distributed_tests excluded from the scan). Needs 1 card.
ifeq ($(TEST_TYPE),trunk)
	$(eval _ALL := $(shell python3 $(FILTER_SCRIPT) --config-dir tests/configs --test-type trunk $(_EXCLUDE_ARG) --format paths))
else
	$(eval _ALL := $(shell python3 $(FILTER_SCRIPT) --config-dir $(TEST_CONFIGS) --test-type "$(TEST_TYPE)" $(_EXCLUDE_ARG) --format paths))
# The default scan also takes upstream PyTorch configs carrying this label, as integration-tests.yaml does on amd64.
ifeq ($(TEST_CONFIGS),tests/configs/torch_spyre_tests)
	$(eval _ALL += $(shell python3 $(FILTER_SCRIPT) --config-dir tests/configs/upstream_tests --test-type "$(TEST_TYPE)" $(_EXCLUDE_ARG) --format paths 2>/dev/null))
endif
endif
	$(eval _DISTRIBUTED := $(abspath $(wildcard tests/configs/distributed_tests/*.yaml)))
	$(eval _PATHS := $(filter-out $(_DISTRIBUTED),$(_ALL)))
	@if [ -z "$(_PATHS)" ]; then \
		echo "ERROR: no non-distributed configs matched TEST_TYPE=$(TEST_TYPE)" >&2; \
		exit 1; \
	fi
	@TORCH_SPYRE_TEST_TYPE="$(TEST_TYPE)" bash tests/run_test.sh $(_PATHS) $(PYTEST_ARGS)

tests-multi-card: ## Run TEST_TYPE's distributed slice only (tests/configs/distributed_tests). Needs 2 cards.
	$(eval _PATHS := $(shell python3 $(FILTER_SCRIPT) --config-dir tests/configs/distributed_tests --test-type "$(TEST_TYPE)" $(_EXCLUDE_ARG) --format paths))
	@if [ -z "$(_PATHS)" ]; then \
		echo "ERROR: no configs matched TEST_TYPE=$(TEST_TYPE) under tests/configs/distributed_tests" >&2; \
		exit 1; \
	fi
	@TORCH_SPYRE_TEST_TYPE="$(TEST_TYPE)" bash tests/run_test.sh $(_PATHS) $(PYTEST_ARGS)


# ---------------------------------------------------------------------------
# OOT config checks (duplicates + missing + dead patterns)
# ---------------------------------------------------------------------------
 
.PHONY: check-all-configs
check-all-configs: ## Check OOT configs for duplicates, missing tests, and dead patterns. Oveeride with make check-all-configs TEST_FILE=tests/test_launch_jobplan.py for specific test file
	@python $(CHECK_SCRIPT) --config-dir $(CHECK_CONFIGS) $(_TEST_FILE_ARG)
 

.PHONY: clean
clean: ## Remove auto-generated OOT wrappers, conftest files, merged configs, and __pycache__ under tests/
	@find tests/ -name '*__oot_wrapper.py' -delete
	@find tests/ -name '__oot_conftest_*.py' -delete
	@find tests/ -name '_oot_merged_config_*.yaml' -delete
	@find tests/ -name '_spyre_merged_config_*.yaml' -delete
	@find tests/ -name '*.markers.json' -delete
	@find tests/ -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
	@rm -rf torch_spyre.egg-info
	@rm -rf tests/oot_framework/oot_framework.egg-info
	@echo "Cleaned auto-generated files under tests/"

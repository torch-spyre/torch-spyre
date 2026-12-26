# The generic bench-* targets, shipped with the engine so products act alike.
# Include it, then add your own per-case runners. See `spyre-bench mk`.
# Locate it with BENCH_MK, never BENCH: a target may swap BENCH for a stub.
# Every variable is ?=, so a repo setting one BEFORE the include wins.
#   make bench-validate | bench-list | bench-cases | bench-explain CASE=... | bench-plan
#        bench-verdict | bench-smoke

BENCH ?= spyre-bench
# The real engine, for the metadata queries a stub cannot answer; see line 3.
BENCH_MK ?= spyre-bench
BENCH_DIR ?= benchmarks
BENCH_CENTRAL ?=
BENCH_BASE ?=
BENCH_BASE_DIR ?=
BENCH_REQUIRED ?=
BENCH_OPTIONAL ?=
BENCH_PURPOSE ?= on-demand
BENCH_ENVIRONMENT ?=
BENCH_REUSE ?= never
BENCH_INGEST ?= 0
BENCH_INVOKER ?= shell
BENCH_ARCH ?=
BENCH_CARDS ?=
BENCH_QUEUE ?=
BENCH_SELECTION ?=
BENCH_CASES ?=
BENCH_TIER ?=
BENCH_TYPE ?=
BENCH_SUITES ?=
BENCH_SUBJECT ?=
BENCH_SUBJECT_ID ?=
BENCH_PLAN ?=
BENCH_SET ?=
BENCH_CLEAN ?=
BENCH_MAX_WAIT ?=
BENCH_MAX_HOLD ?=
BENCH_LEASE_FILE ?=
# The probe's env.json (node, qualified, cleanliness, fingerprint). Exported like the rest: the
# engine reads it from the environment, so a caller setting it as a make variable alone is silently
# ignored and the run records cleanliness `unknown`.
BENCH_ENV_FILE ?=
BENCH_RUN_ID ?=
BENCH_PREFIX ?=
# The pinning request; the engine applies it when it runs the plan.
BENCH_CPU_PINNING ?=
BENCH_CPU_SET ?=
BENCH_PIN_OPTS ?=
BENCH_REQUIRE_PINNING ?=
BENCH_PASS_ENV ?=
BENCH_QUIET ?= $(if $(CI),1,0)
BENCH_ENGINE_REF ?= main
BENCH_RESULTS_DIR ?= bench-results
BENCH_PLAN_FILE ?= $(BENCH_RESULTS_DIR)/plan/plan.json
# How bench-verdict finds the stored run id of a results directory.
BENCH_STORED_RUN_ID ?= python3 $(BENCH_DIR)/tools/stored_run_id.py
CASE ?=

export BENCH_PURPOSE BENCH_ENVIRONMENT BENCH_SELECTION BENCH_CASES BENCH_TIER BENCH_TYPE BENCH_SUITES \
	BENCH_SUBJECT BENCH_SUBJECT_ID BENCH_REUSE BENCH_PLAN BENCH_SET BENCH_INGEST BENCH_INVOKER \
	BENCH_ARCH BENCH_CARDS BENCH_QUEUE BENCH_CLEAN BENCH_MAX_WAIT BENCH_MAX_HOLD BENCH_LEASE_FILE \
	BENCH_ENV_FILE \
	BENCH_RUN_ID BENCH_QUIET BENCH_CPU_PINNING BENCH_CPU_SET BENCH_PIN_OPTS BENCH_REQUIRE_PINNING \
	BENCH_PASS_ENV

_bench_install = uv pip install 'spyre-bench @ git+https://github.com/torch-spyre/torch-spyre@$(BENCH_ENGINE_REF)\#subdirectory=extensions/spyre-bench'
# The shared catalog and a leg's BENCH_CENTRAL compose, never replace.
# BENCH_MK, not BENCH: a stub answers no `catalogs` verb, and silently losing the
# shared catalog leaves a Project that names one of its Environments unresolvable.
_bench_shared ?= $(shell $(BENCH_MK) catalogs --path llm 2>/dev/null)
_bench_central = $(if $(_bench_shared),--central '$(_bench_shared)')$(if $(BENCH_CENTRAL), --central '$(BENCH_CENTRAL)')
# Soft mode (BENCH_OPTIONAL set, BENCH_REQUIRED empty): never fail on no engine.
_bench_soft = $(if $(BENCH_REQUIRED),,$(BENCH_OPTIONAL))
# $(call _bench_if,VERB,CMD): run CMD if the engine has VERB, else exit 2 or 0.
_bench_if = if command -v $(firstword $(BENCH)) >/dev/null 2>&1 && $(BENCH) --help 2>&1 | grep -q '^  $(1) '; then \
		$(2); \
	else \
		echo "bench: '$(1)' skipped: '$(BENCH)' is not installed or has no such verb. Install spyre-bench: $(_bench_install)" >&2; \
		if [ -n "$(_bench_soft)" ]; then echo "bench: skipped (BENCH_OPTIONAL=1)" >&2; else \
			echo "bench: set BENCH_OPTIONAL=1 to skip silently when the engine is absent" >&2; exit 2; fi; \
	fi
_bench_plan_cmd = $(BENCH) plan --catalog '$(BENCH_DIR)' $(_bench_central) --out '$(BENCH_PLAN_FILE)'

.PHONY: bench-validate bench-list bench-cases bench-explain bench-plan bench-run bench-verdict bench-smoke

bench-validate: ## Validate BENCH_DIR (BENCH_BASE=<ref> or BENCH_BASE_DIR=<dir> adds the identity diff).
	@$(call _bench_if,validate,$(BENCH) validate '$(BENCH_DIR)' $(_bench_central)$(if $(BENCH_BASE), --base-ref '$(BENCH_BASE)')$(if $(BENCH_BASE_DIR), --base-dir '$(BENCH_BASE_DIR)'))

# `ids` lists the cases with their stored ids; the engine has no `list` verb.
bench-list: ## List the cases of BENCH_DIR with their stored ids. Hardware-free.
	@$(call _bench_if,ids,$(BENCH) ids --catalog '$(BENCH_DIR)' $(_bench_central))

# The same resolver a plan uses, so a second stack measuring "the same cases" cannot
# disagree with the plan about what the name means. `disc` is how a row of a report is
# attributed back to a case.
bench-cases: ## The cases BENCH_SELECTION resolves to, with the report keys their rows carry (JSON). Hardware-free.
	@$(call _bench_if,list,$(BENCH) list --cases --catalog '$(BENCH_DIR)' $(_bench_central)$(if $(BENCH_SELECTION), --selection '$(BENCH_SELECTION)')$(if $(BENCH_TYPE), --type '$(BENCH_TYPE)') --json)

bench-explain: ## Show one case with its ids and resolved request: make bench-explain CASE=<name>.
	@test -n "$(CASE)" || { echo "usage: make bench-explain CASE=<case name>" >&2; exit 2; }
	@$(call _bench_if,explain,$(BENCH) explain '$(CASE)' --catalog '$(BENCH_DIR)' $(_bench_central))

bench-plan: ## Write the plan for the BENCH_* request to BENCH_PLAN_FILE. Hardware-free.
	@$(call _bench_if,plan,mkdir -p '$(dir $(BENCH_PLAN_FILE))' && $(_bench_plan_cmd))

bench-run: ## Plan (unless BENCH_PLAN=<file>), then run on this job's devices; BENCH_INGEST=1 ingests.
	@$(call _bench_if,run,$(if $(BENCH_PLAN),:,mkdir -p '$(dir $(BENCH_PLAN_FILE))' && $(_bench_plan_cmd)) && mkdir -p '$(BENCH_RESULTS_DIR)' && $(BENCH_PREFIX) $(BENCH) run --catalog '$(BENCH_DIR)' $(_bench_central) --plan '$(or $(BENCH_PLAN),$(BENCH_PLAN_FILE))' --out '$(BENCH_RESULTS_DIR)')

bench-verdict: ## Verdict words for the run (BENCH_RUN_ID, else run.json stored_run_ids).
	@$(call _bench_if,verdict,id='$(BENCH_RUN_ID)'; [ -n "$$id" ] || id=$$($(BENCH_STORED_RUN_ID) '$(BENCH_RESULTS_DIR)') || exit 2; $(BENCH) verdict --run-id "$$id" --json > '$(BENCH_RESULTS_DIR)/verdict.json' && $(BENCH_STORED_RUN_ID) --check-verdict '$(BENCH_RESULTS_DIR)/verdict.json')

bench-smoke: ## Selection 'smoke': one case, one repeat, never ingested.
	@$(MAKE) --no-print-directory bench-run BENCH_SELECTION=smoke BENCH_CASES= BENCH_TIER= \
		BENCH_PURPOSE=on-demand BENCH_REUSE=never BENCH_SET=run.repeats=1 BENCH_INGEST=0

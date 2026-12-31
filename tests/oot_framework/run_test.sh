#!/usr/bin/env bash
# Copyright Author: Anubhav Jana (Anubhav.Jana97@ibm.com)
# run_test.sh -- Single-entry-point test runner for torch-spyre OOT tests.
#
# Usage (single config):
#   bash run_test.sh /path/to/yaml/config [extra pytest args...]
#
# Usage (multiple configs -- merged at runtime, temp file cleaned up on exit):
#   bash run_test.sh config_a.yaml config_b.yaml [config_c.yaml ...] [extra pytest args...]
#   bash run_test.sh configs/                            # all YAMLs in a directory
#   bash run_test.sh configs/ extra.yaml -- [extra pytest args...]
#
# Usage (parallel -- split the tests across all available Spyre cards automatically to run parallely):
#   bash run_test.sh config.yaml --parallel
#   bash run_test.sh configs/ --parallel --junit-xml=report.xml
#   bash run_test.sh config_a.yaml config_b.yaml --parallel -v
#
# --parallel detects the number of Spyre cards from PCIDEVICE_IBM_COM_AIU_PF
# (comma count+1) or torch.spyre.device_count(), then distributes the resolved
# test files round-robin across cards, running each card's slice in a
# background subshell with SPYRE_DEVICES=<physical_device_id> (honouring an
# already-set SPYRE_DEVICES list such as "1,5,7" rather than assuming
# 0..N-1).  Falls back to serial
# execution when only one card is detected.  JUnit XML shards from all cards
# are merged into the single --junit-xml destination at the end.

# When more than one YAML file is supplied the configs are merged in order via
# oot_test_utilities.py
#   - `files` entries with the same path are combined (tests deduplicated).
#   - `global` list keys form a superset; identical items are deduplicated.
#   - Conflicting scalar globals raise an error.
#   - Each file entry also carries its source config's own `global` section
#     (FileEntry.suite_global) and runs under THAT, not the merged union, so
#     merging suites with different dtype support (e.g. an upstream-beta
#     config with bfloat16/bool/float16/float32/int64 and a model-ops config
#     listing all dtypes) cannot silently disable the narrower suite's
#     supported_dtypes filter (issues #7039/#7040). Files from configs that
#     declare no global at all fall back to the merged top-level global.
# The merged temp file is removed by the EXIT trap at the end of the run.
#
# For each test file, any TestCase subclass that is NOT already passed to
# instantiate_device_type_tests() is automatically wrapped: a temporary
# wrapper script is generated that imports the original file and appends
# the missing instantiate_device_type_tests() calls so the OOT framework
# can control those classes via the YAML config.  The wrapper is deleted
# after the run.  No upstream files are modified.
#
# Additionally, classes that ARE passed to instantiate_device_type_tests()
# upstream but with an `only_for` kwarg restricting them to specific devices
# (e.g. only_for=DEVICE_LIST_SUPPORT_PROFILING_TEST) are re-injected into
# the wrapper without `only_for`, so the spyre/privateuse1 device is included.

# YAML tag --> JUnit XML <properties>
# ------------------------------------
# Tags defined under yaml tags in the YAML are
# injected as <properties> elements directly into the JUnit XML after pytest
# finishes writing it.  This post-processing approach is used because pytest
# does not emit marker <properties> for unittest.TestCase items even with
# junit_family=xunit2 -- which seems to be a pytest limitation.

# Segfault resilience
# -------------------
# If a file-level pytest run exits with any signal (exit >= 128, e.g. SIGSEGV/139
# or C-level abort/255), the file is automatically retried with one
# pytest-xdist worker (_XDIST_ISOLATION_ARGS).  xdist spawns each test in a
# worker subprocess; when a worker crashes the xdist controller catches the
# worker death, records that test as ERROR, and continues with the remaining
# tests.
#
# --collect-only is NOT used as the fallback strategy: the process that crashes
# during test execution often also crashes during collection, yielding zero IDs.
# xdist's forking model sidesteps this entirely — collection runs in the
# controller (which stays alive) and execution runs in workers (which can crash
# safely).  Requires pytest-xdist: pip install pytest-xdist.

set -euo pipefail

# Resolve the tests/ directory from this script's own location so that
# oot_framework is importable as a module even before TORCH_DEVICE_ROOT is
# resolved later. This is needed for the multi-config merge step below.
_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_SCRIPT_TESTS_DIR="$(dirname "$_SCRIPT_DIR")"
case ":${PYTHONPATH:-}:" in
    *":$_SCRIPT_TESTS_DIR:"*) ;;
    *) export PYTHONPATH="$_SCRIPT_TESTS_DIR:${PYTHONPATH:-}" ;;
esac

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <config.yaml | config_dir/> [config2.yaml ...] [extra pytest args...]" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# --skip-slow / --include-slow flag parsing
#
# Controls whether platform-specific slow tests are skipped or run.
# Default: include all tests (no filtering).
#
# --skip-slow    : skip tests tagged slow__plat_<arch> for the current platform.
#                  On platforms with no slow tag defined, this is a no-op.
# --include-slow : explicit no-op (default behaviour, for clarity in scripts).
#
# --parallel     : run test files in parallel across all available Spyre cards.
#                  Each card receives a round-robin slice of the resolved file
#                  list.  Card count is detected from PCIDEVICE_IBM_COM_AIU_PF
#                  (comma count + 1) or torch.spyre.device_count() as fallback.
#                  Falls back to serial execution when only one card is found.
#
# --mode=<gating|validate>
#                  Mode of running this script
#                    gating   (default) -- current behaviour: failed tests
#                              propagates to a non-zero exit code (e.g. for CI jobs
#                              that needing gating on all tests passed).
#                    validate -- test failures are recorded in the printed
#                              summary as usual but won't gate a CI job. 
#                              All other non-zero exits are captured anyway.
#
# Usage:
#   run_test.sh config.yaml                 # default: all tests run serially
#   run_test.sh config.yaml --include-slow  # same, explicit
#   run_test.sh config.yaml --skip-slow     # skip slow tests on this platform
#   run_test.sh config.yaml --parallel      # parallelize tests across all Spyre cards
#   run_test.sh config.yaml --mode=validate # test failures don't fail the script
# ------------------------------------------------------------------------------------
_SKIP_SLOW=0
_PARALLEL=0
_MODE="gating"
_FILTERED_ARGS=()
_take_next_mode=0
for _arg in "$@"; do
    if [[ $_take_next_mode -eq 1 ]]; then
        _MODE="$_arg"
        _take_next_mode=0
        continue
    fi
    case "$_arg" in
        --skip-slow)    _SKIP_SLOW=1 ;;
        --include-slow) _SKIP_SLOW=0 ;;
        --parallel)     _PARALLEL=1 ;;
        --mode=*)       _MODE="${_arg#--mode=}" ;;
        --mode)         _take_next_mode=1 ;;
        *)              _FILTERED_ARGS+=("$_arg") ;;
    esac
done
set -- "${_FILTERED_ARGS[@]+"${_FILTERED_ARGS[@]}"}"

case "$_MODE" in
    gating|validate) ;;
    *)
        echo "ERROR: --mode must be 'gating' or 'validate' (got: '$_MODE')" >&2
        exit 1
        ;;
esac
# ---------------------------------------------------------------------------
# Multi-config support
#
# Collect all leading positional arguments that are YAML files or directories
# as YAML configs.  The first non-YAML / non-directory argument (or anything
# after "--") is the start of extra pytest args.  A single YAML argument is
# the original backward-compatible path and behaves exactly as before.
#
# Supported forms (mixable in any order before pytest args):
#   run_test.sh config.yaml                    # single file (original)
#   run_test.sh a.yaml b.yaml                  # explicit list
#   run_test.sh configs/                       # all YAMLs in a directory
#   run_test.sh configs/ extra.yaml            # directory + extra file
#   run_test.sh a.yaml configs/ b.yaml -- -v   # mixed, "--" boundary
#
# Directory expansion: all *.yaml / *.yml files directly inside the directory
# are collected in sorted order.
# ---------------------------------------------------------------------------
YAML_CONFIGS=()
EXTRA_PYTEST_ARGS=()
_parsing_yamls=1

for _arg in "$@"; do
    if [[ "$_arg" == "--" ]]; then
        _parsing_yamls=0
        continue
    fi
    if [[ $_parsing_yamls -eq 1 && -d "$_arg" ]]; then
        _dir_yamls=()
        while IFS= read -r -d '' _f; do
            _dir_yamls+=("$(realpath "$_f")")
        done < <(find "$(realpath "$_arg")" \
                     \( -name '*.yaml' -o -name '*.yml' \) \
                     -type f -print0 | sort -z)
        if [[ ${#_dir_yamls[@]} -eq 0 ]]; then
            echo "WARNING: No YAML files found in directory: $_arg" >&2
        else
            echo "[torch_oot_device_tests_run] Expanded directory '$_arg' -> ${#_dir_yamls[@]} config(s):"
            for _f in "${_dir_yamls[@]}"; do echo "[torch_oot_device_tests_run]   $_f"; done
            YAML_CONFIGS+=("${_dir_yamls[@]}")
        fi
    elif [[ $_parsing_yamls -eq 1 && ( "$_arg" == *.yaml || "$_arg" == *.yml ) && -f "$_arg" ]]; then
        YAML_CONFIGS+=("$(realpath "$_arg")")
    else
        _parsing_yamls=0
        EXTRA_PYTEST_ARGS+=("$_arg")
    fi
done

if [[ ${#YAML_CONFIGS[@]} -eq 0 ]]; then
    echo "ERROR: No YAML config file(s) found in the arguments." >&2
    echo "Usage: $0 <path/to/test_suite_config.yaml> [extra pytest args...]" >&2
    exit 1
fi

# MERGED_CONFIG_IS_TEMP=1 means we created the file and must delete it on EXIT.
MERGED_CONFIG_IS_TEMP=0

if [[ ${#YAML_CONFIGS[@]} -eq 1 ]]; then
    # -----------------------------------------------------------------------
    # Single-config path
    # -----------------------------------------------------------------------
    YAML_CONFIG="${YAML_CONFIGS[0]}"

    if [[ ! -f "$YAML_CONFIG" ]]; then
        echo "ERROR: YAML config not found: $YAML_CONFIG" >&2
        exit 1
    fi

    echo "[torch_oot_device_tests_run] Using YAML config: $YAML_CONFIG"
else
    # -----------------------------------------------------------------------
    # Multi-config path -- merge via oot_test_utilities.py
    # -----------------------------------------------------------------------
    echo "[torch_oot_device_tests_run] Merging ${#YAML_CONFIGS[@]} YAML config(s):"
    for _c in "${YAML_CONFIGS[@]}"; do
        echo "[torch_oot_device_tests_run]   $_c"
    done

    # oot_framework is an installed package; invoke oot_test_utilities as a module
    # so no file-path discovery is needed regardless of where run_test.sh lives.

    # -----------------------------------------------------------------------
    # Pre-merge: record which raw path tokens each YAML contributes.
    # Used later to assign a per-YAML label to every entry in TEST_FILES so
    # we can print per-suite result summaries at the end of the run.
    #
    # _YAML_FILE_SETS[k] is a newline-free space-joined string of the raw
    # path tokens from YAML_CONFIGS[k] (before variable expansion/glob).
    # Matching against TEST_FILES (which ARE expanded) is done in step 7b.
    # -----------------------------------------------------------------------
    _YAML_FILE_SETS=()
    for _yc in "${YAML_CONFIGS[@]}"; do
        _raw_tokens=$(grep -E '^\s*(- )?path:\s' "$_yc" 2>/dev/null \
            | sed 's/.*path:[[:space:]]*//' \
            | sed 's/[[:space:]]*#.*//' \
            | sed '/^[[:space:]]*$/d' \
            | tr '\n' '|')
        _YAML_FILE_SETS+=("${_raw_tokens:-}")
    done

    YAML_CONFIG=$(python3 -m oot_framework.oot_test_utilities "${YAML_CONFIGS[@]}") || {
        echo "ERROR: Failed to merge YAML configs." >&2
        exit 1
    }
    MERGED_CONFIG_IS_TEMP=1
    echo "[spyre_run] Merged config written to: $YAML_CONFIG"
fi

YAML_DIR="$(dirname "$YAML_CONFIG")"

# ---------------------------------------------------------------------------
# Discovery helpers
# ---------------------------------------------------------------------------

_walk_up_for_sentinel() {
    local dir sentinel
    dir="$(realpath "$1")"
    sentinel="$2"
    for _ in $(seq 1 12); do
        if [[ -e "$dir/$sentinel" ]]; then
            echo "$dir"
            return 0
        fi
        [[ "$dir" == "/" ]] && break
        dir="$(dirname "$dir")"
    done
    return 1
}

_find_sibling_with_sentinel() {
    local dir sentinel
    dir="$(realpath "$1")"
    sentinel="$2"
    for _ in $(seq 1 6); do
        dir="$(dirname "$dir")"
        [[ "$dir" == "/" ]] && break
        for sibling in "$dir"/*/; do
            [[ -f "${sibling}${sentinel}" ]] && { echo "${sibling%/}"; return 0; }
        done
    done
    return 1
}

# ---------------------------------------------------------------------------
# 2. Resolve and export TORCH_ROOT (only when referenced in YAML paths)
# ---------------------------------------------------------------------------
_check_torch_root_needed() {
    grep -qE 'path:\s.*\$\{TORCH_ROOT\}' "$1" 2>/dev/null && return 0
    if grep -E '^\s*(- )?path:\s' "$1" | grep -qE '\$\{TORCH_ROOT\}'; then
        return 0
    fi
    return 1
}

if _check_torch_root_needed "$YAML_CONFIG"; then
    _TORCH_ROOT_NEEDED=1
    echo "[spyre_run]   YAML config references \${TORCH_ROOT} root — resolving..."
else
    _TORCH_ROOT_NEEDED=0
    echo "[spyre_run]   YAML config does not reference \${TORCH_ROOT} — skipping resolution."
fi

if [[ $_TORCH_ROOT_NEEDED -eq 1 ]]; then
    echo "[spyre_run] Resolving TORCH_ROOT..."
    if [[ -n "${TORCH_ROOT:-}" && -d "$TORCH_ROOT" ]]; then
        echo "[spyre_run]   already set: $TORCH_ROOT"
    else
        TORCH_ROOT=""

        _found=$(python3 -c "
import torch, os
candidate = os.path.dirname(os.path.dirname(os.path.abspath(torch.__file__)))
if os.path.isfile(os.path.join(candidate, 'test', 'test_binary_ufuncs.py')):
    print(candidate)
" 2>/dev/null) || true
        [[ -n "$_found" ]] && TORCH_ROOT="$_found"

        if [[ -z "$TORCH_ROOT" ]]; then
            TORCH_ROOT=$(_find_sibling_with_sentinel "$YAML_DIR" "test/test_binary_ufuncs.py" 2>/dev/null) || true
        fi

        if [[ -z "$TORCH_ROOT" ]]; then
            echo "ERROR: Could not locate PyTorch source root." >&2
            echo "       Expected pytorch/ as a sibling of your torch-spyre repo, or" >&2
            echo "       an editable install (pip install -e .)." >&2
            echo "       Set TORCH_ROOT explicitly if the layout differs." >&2
            exit 1
        fi
    fi
else
    TORCH_ROOT="${TORCH_ROOT:-}"
fi
export TORCH_ROOT
export PYTORCH_ROOT="$TORCH_ROOT"
echo "[spyre_run]   TORCH_ROOT=$TORCH_ROOT"

# ---------------------------------------------------------------------------
# 3. Resolve and export TORCH_DEVICE_ROOT
# ---------------------------------------------------------------------------
echo "[spyre_run] Resolving TORCH_DEVICE_ROOT..."
if [[ -n "${TORCH_DEVICE_ROOT:-}" && -d "$TORCH_DEVICE_ROOT" ]]; then
    echo "[spyre_run]   already set: $TORCH_DEVICE_ROOT"
else
    TORCH_DEVICE_ROOT=""

    _found=$(python3 -c "
import importlib.metadata, json, os
try:
    dist = importlib.metadata.distribution('torch_spyre')
    direct_url = os.path.join(str(dist._path), 'direct_url.json')
    if os.path.isfile(direct_url):
        data = json.load(open(direct_url))
        url = data.get('url', '')
        if url.startswith('file://'):
            candidate = url[len('file://'):]
            if os.path.isfile(os.path.join(candidate, 'tests', 'oot_framework', 'oot_test_base_common.py')):
                print(candidate)
except Exception:
    pass
" 2>/dev/null) || true
    [[ -n "$_found" ]] && TORCH_DEVICE_ROOT="$_found"

    if [[ -z "$TORCH_DEVICE_ROOT" ]]; then
        _found=$(python3 -c "
import importlib.util, os
spec = importlib.util.find_spec('oot_framework.oot_test_base_common')
if spec:
    # oot_framework/oot_test_base_common.py -> oot_framework/ -> tests/ -> repo root
    print(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(spec.origin)))))
" 2>/dev/null) || true
        [[ -n "$_found" ]] && TORCH_DEVICE_ROOT="$_found"
    fi

    if [[ -z "$TORCH_DEVICE_ROOT" ]]; then
        TORCH_DEVICE_ROOT=$(_walk_up_for_sentinel "$YAML_DIR" "tests/oot_framework/oot_test_base_common.py" 2>/dev/null) || true
    fi

    if [[ -z "$TORCH_DEVICE_ROOT" ]]; then
        echo "ERROR: Could not locate torch-spyre source root." >&2
        echo "       Expected torch_spyre to be installed as an editable install" >&2
        echo "       (pip install -e .), or the repo adjacent to your YAML." >&2
        echo "       Set TORCH_DEVICE_ROOT explicitly if the layout differs." >&2
        exit 1
    fi
fi
export TORCH_DEVICE_ROOT
export TORCH_OOT_ROOT="$TORCH_DEVICE_ROOT"
echo "[torch_oot_device_tests_run]   TORCH_OOT_ROOT=$TORCH_DEVICE_ROOT"

# ---------------------------------------------------------------------------
# 4. Export all framework environment variables
# ---------------------------------------------------------------------------
export PYTORCH_TESTING_DEVICE_ONLY_FOR="privateuse1"
# Resolve TORCH_TEST_DEVICES from the installed oot_framework package so this
# works when TORCH_DEVICE_ROOT points to a repo without oot_framework sources
# (e.g. hf-adapters). Fall back to the legacy path for uninstalled source-tree
# runs. A pre-set TORCH_TEST_DEVICES env var is always honoured as-is.
if [[ -z "${TORCH_TEST_DEVICES:-}" ]]; then
    _oot_base=$(python3 -c "
import oot_framework, os
p = os.path.join(os.path.dirname(oot_framework.__file__), 'oot_test_base_common.py')
if os.path.isfile(p):
    print(p)
" 2>/dev/null) || true
    if [[ -n "$_oot_base" ]]; then
        export TORCH_TEST_DEVICES="$_oot_base"
    else
        export TORCH_TEST_DEVICES="${TORCH_DEVICE_ROOT}/tests/oot_framework/oot_test_base_common.py"
    fi
fi
export PYTORCH_TEST_CONFIG="$YAML_CONFIG"

_spyre_tests_path="${TORCH_DEVICE_ROOT}/tests"
case ":${PYTHONPATH:-}:" in
    *":$_spyre_tests_path:"*) ;;
    *) export PYTHONPATH="$_spyre_tests_path:${PYTHONPATH:-}" ;;
esac

echo ""
echo "[torch_oot_device_tests_run] Environment set:"
echo "  TORCH_ROOT                      = $TORCH_ROOT"
echo "  TORCH_DEVICE_ROOT               = $TORCH_DEVICE_ROOT"
echo "  PYTORCH_TESTING_DEVICE_ONLY_FOR = $PYTORCH_TESTING_DEVICE_ONLY_FOR"
echo "  TORCH_TEST_DEVICES              = $TORCH_TEST_DEVICES"
echo "  PYTORCH_TEST_CONFIG             = $PYTORCH_TEST_CONFIG"
echo "  PYTHONPATH                      = $PYTHONPATH"
echo ""

# ---------------------------------------------------------------------------
# Platform-specific slow test filtering.
#
# Slow tests are tagged slow__plat_<arch> in the YAML config.
# Filtering is opt-in: pass --skip-slow to activate.
# Default behaviour (no flag): all tests run regardless of platform.
#
# To mark a test as slow on a platform, add the tag in the YAML config:
#   tags: [slow__plat_ppc64]   # skipped on ppc64le when --skip-slow is passed
# ---------------------------------------------------------------------------
_machine="$(uname -m 2>/dev/null || true)"
case "$_machine" in
    ppc64*)        _PLATFORM_SLOW_TAG="slow__plat_ppc64"   ;;
    s390x*)        _PLATFORM_SLOW_TAG="slow__plat_s390x"   ;;
    x86_64*)        _PLATFORM_SLOW_TAG="slow__plat_x86_64"   ;;
    aarch64|arm64) _PLATFORM_SLOW_TAG="slow__plat_aarch64" ;;
    *)             _PLATFORM_SLOW_TAG="" ;;
esac

if [[ $_SKIP_SLOW -eq 1 ]]; then
    if [[ -n "$_PLATFORM_SLOW_TAG" ]]; then
        echo "[torch_oot_device_tests_run] --skip-slow: skipping tests tagged '${_PLATFORM_SLOW_TAG}' on ${_machine}"
        EXTRA_PYTEST_ARGS+=("-m" "not ${_PLATFORM_SLOW_TAG}")
    else
        echo "[torch_oot_device_tests_run] --skip-slow: no slow tag defined for ${_machine}, all tests will run"
    fi
else
    if [[ -n "$_PLATFORM_SLOW_TAG" ]]; then
        echo "[torch_oot_device_tests_run] Platform ${_machine}: slow tag '${_PLATFORM_SLOW_TAG}' exists — pass --skip-slow to skip those tests"
    else
        echo "[torch_oot_device_tests_run] Platform ${_machine}: no slow tag defined, all tests will run"
    fi
fi
echo ""

# ---------------------------------------------------------------------------
# 5. Extract raw file paths from YAML
# ---------------------------------------------------------------------------
_extract_file_paths_from_yaml() {
    grep -E '^\s*(- )?path:\s' "$1" \
        | sed 's/.*path:[[:space:]]*//' \
        | sed 's/[[:space:]]*#.*//' \
        | sed '/^[[:space:]]*$/d'
}

echo "[torch_oot_device_tests_run] Parsing YAML for test file paths..."
RAW_PATHS=()
while IFS= read -r line; do
    RAW_PATHS+=("$line")
done < <(_extract_file_paths_from_yaml "$YAML_CONFIG")

if [[ ${#RAW_PATHS[@]} -eq 0 ]]; then
    echo "ERROR: No file paths found in YAML config." >&2
    exit 1
fi

echo "[torch_oot_device_tests_run] Found ${#RAW_PATHS[@]} path entry(s):"
for p in "${RAW_PATHS[@]}"; do
    echo "  $p"
done

# ---------------------------------------------------------------------------
# 6. Token expansion
# ---------------------------------------------------------------------------
_expand_path() {
    local p="$1"
    p="${p//\$\{TORCH_ROOT\}/$TORCH_ROOT}"
    p="${p//\$\{TORCH_DEVICE_ROOT\}/$TORCH_DEVICE_ROOT}"
    if command -v envsubst &>/dev/null; then
        p=$(echo "$p" | envsubst)
    fi
    echo "$p"
}

# ---------------------------------------------------------------------------
# 7. Expand globs and collect resolved test files
# ---------------------------------------------------------------------------
shopt -s globstar nullglob 2>/dev/null || true

TEST_FILES=()
for raw in "${RAW_PATHS[@]}"; do
    expanded=$(_expand_path "$raw")
    if [[ "$expanded" == *'*'* || "$expanded" == *'?'* ]]; then
        matched=( $expanded )
        if [[ ${#matched[@]} -eq 0 ]]; then
            echo "WARNING: Glob pattern matched no files: $expanded" >&2
        fi
        for f in "${matched[@]}"; do
            [[ -f "$f" ]] && TEST_FILES+=("$f")
        done
    else
        if [[ -f "$expanded" ]]; then
            TEST_FILES+=("$expanded")
        else
            echo "WARNING: Resolved path does not exist, skipping: $expanded" >&2
        fi
    fi
done

if [[ ${#TEST_FILES[@]} -eq 0 ]]; then
    echo "ERROR: No test files resolved from YAML paths." >&2
    exit 1
fi

echo ""
echo "[torch_oot_device_tests_run] Resolved test file(s):"
for f in "${TEST_FILES[@]}"; do
    echo "  $f"
done
echo ""

# ---------------------------------------------------------------------------
# 7b. Per-YAML file-index mapping (multi-config only)
#
# Build _FILE_YAML_LABEL[i] = human-readable label for TEST_FILES[i].
# For single-config runs every entry gets the config basename.
# For multi-config runs each entry is labelled with the basename of the first
# YAML whose raw path token list contains a substring that matches the
# resolved absolute path of that file.  Deduplication inside merge means a
# file shared by two YAMLs is credited to whichever YAML appeared first.
# ---------------------------------------------------------------------------
_FILE_YAML_LABEL=()
if [[ ${#YAML_CONFIGS[@]} -le 1 ]]; then
    # Single config — label every file the same.
    _single_label="$(basename "${YAML_CONFIGS[0]:-$YAML_CONFIG}")"
    for _fi in "${!TEST_FILES[@]}"; do
        _FILE_YAML_LABEL+=("$_single_label")
    done
else
    for _fi in "${!TEST_FILES[@]}"; do
        _abs_f="${TEST_FILES[$_fi]}"
        _label=""
        for _yi in "${!YAML_CONFIGS[@]}"; do
            _token_str="${_YAML_FILE_SETS[$_yi]:-}"
            # Each token is separated by '|'. Check if the expanded file
            # path matches any token after variable substitution.
            IFS='|' read -ra _tokens <<< "$_token_str"
            for _tok in "${_tokens[@]}"; do
                [[ -z "$_tok" ]] && continue
                # Expand the same two root variables used in step 6.
                _etok="${_tok//\$\{TORCH_ROOT\}/$TORCH_ROOT}"
                _etok="${_etok//\$\{TORCH_DEVICE_ROOT\}/$TORCH_DEVICE_ROOT}"
                # Strip glob wildcards for prefix/substring matching.
                _etok_base="${_etok%%\**}"
                _etok_base="${_etok_base%%\?*}"
                if [[ -n "$_etok_base" && "$_abs_f" == *"$_etok_base"* ]]; then
                    _label="$(basename "${YAML_CONFIGS[$_yi]}")"
                    break 2
                fi
            done
        done
        # Fallback: label unknown files with the merged config basename.
        _FILE_YAML_LABEL+=("${_label:-$(basename "$YAML_CONFIG")}")
    done
fi

# ---------------------------------------------------------------------------
# 8. AST analyzer
#    Returns JSON with these keys:
#      all                   - ALL TestCase subclass names found in the file
#      device_type           - classes passed to instantiate_device_type_tests()
#                              WITHOUT an only_for kwarg (fully open; already
#                              handled for all devices including spyre)
#      device_type_restricted
#                            - classes passed to instantiate_device_type_tests()
#                              WITH an only_for kwarg (restricted to specific
#                              devices; privateuse1/spyre is typically excluded,
#                              so these classes need re-injection without only_for)
#      parametrized          - classes passed to instantiate_parametrized_tests()
#      uncontrolled          - TestCase subclasses not passed to ANY instantiate_*
#                              call at all (need fresh injection)
#      needs_injection       - union of uncontrolled + device_type_restricted
#                              (all classes that require a wrapper injection)
#      plain_no_device       - subset of needs_injection whose test methods have
#                              no `device` parameter
#
#   Re-inject restricted classes
#     When upstream calls:
#     instantiate_device_type_tests(Cls, globals(), only_for=SOME_LIST)
#     the framework only generates device-specific subclasses for the devices
#     listed in SOME_LIST.  If "privateuse1"/"spyre" is absent from that list,
#     no spyre variant is ever created and TorchTestBase never sees the class.
#     Re-injecting via the wrapper (without only_for) lets TorchTestBase
#     control the class through the YAML config like any other test class.
#     Example: TestMemoryProfilerTimeline is called with
#       only_for=DEVICE_LIST_SUPPORT_PROFILING_TEST
#     which typically excludes privateuse1.
# ---------------------------------------------------------------------------
_ANALYZER_PY='
import ast, sys, json
from pathlib import Path

def _get_parametrize_names(tree):
    """Return the set of names assigned from parametrize(...) calls at module level.

    Handles patterns like:
        parametrize_unary_ufuncs = parametrize("ufunc", [np.sin])
        parametrize_casting = parametrize("casting", [...])

    These names are used as decorators (@parametrize_unary_ufuncs) and must be
    treated identically to @parametrize when determining if a class is pure-parametrize.
    """
    parametrize_names = {"parametrize"}  # always include the base name
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            # Look for: name = parametrize(...) or name = parametrize_something(...)
            if isinstance(node.value, ast.Call):
                fn = node.value.func
                fn_name = ""
                if isinstance(fn, ast.Name):        fn_name = fn.id
                elif isinstance(fn, ast.Attribute): fn_name = fn.attr
                if fn_name == "parametrize":
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            parametrize_names.add(target.id)
    return parametrize_names


def class_methods_info(classdef, parametrize_names):
    """Return (has_device, all_test_methods_parametrized, [method_names]) for a ClassDef.

    has_device                    -- any test method has a `device` parameter
    all_test_methods_parametrized -- True only when EVERY test method carries a
                                     @parametrize decorator (or a variable assigned
                                     from parametrize(...)). Used to distinguish
                                     pure instantiate_parametrized_tests classes
                                     (e.g. TestUnaryUfuncs — all methods @parametrize)
                                     from mixed classes (e.g. TestProfiler — only some
                                     methods @parametrize). Pure classes must not be
                                     injected into instantiate_device_type_tests().
    """
    methods = []
    has_device = False
    parametrized_count = 0
    for node in ast.walk(classdef):
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test"):
            if any(a.arg == "device" for a in node.args.args):
                has_device = True
            methods.append(node.name)
            # Scan ALL decorators on this method to find if any is @parametrize
            # or a variable assigned from parametrize(...) (e.g. parametrize_unary_ufuncs).
            # Do not break early — a method may have @skip as outermost decorator
            # followed by @parametrize, and we must not miss the @parametrize.
            method_has_parametrize = False
            for dec in node.decorator_list:
                dec_name = ""
                if isinstance(dec, ast.Name):
                    dec_name = dec.id
                elif isinstance(dec, ast.Attribute):
                    dec_name = dec.attr
                elif isinstance(dec, ast.Call):
                    fn = dec.func
                    if isinstance(fn, ast.Name):        dec_name = fn.id
                    elif isinstance(fn, ast.Attribute): dec_name = fn.attr
                if dec_name in parametrize_names:
                    method_has_parametrize = True
                    break
            if method_has_parametrize:
                parametrized_count += 1
    # True only when ALL test methods use @parametrize (or a parametrize alias) —
    # indicates this class belongs to instantiate_parametrized_tests, not
    # instantiate_device_type_tests. Mixed classes (some @parametrize, some plain)
    # like TestProfiler are NOT treated as parametrize-only and must still be injected.
    all_parametrized = bool(methods) and (parametrized_count == len(methods))
    return has_device, all_parametrized, methods

def _call_has_only_for_kwarg(call_node):
    """Return True if the Call node has an `only_for` keyword argument."""
    return any(kw.arg == "only_for" for kw in call_node.keywords)

def analyze(path):
    try:
        source = Path(path).read_text()
    except OSError as e:
        print(json.dumps({"error": str(e)})); return
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as e:
        print(json.dumps({"error": f"SyntaxError: {e}"})); return
    
    # Pre-scan for names assigned from parametrize(...) calls (e.g. parametrize_unary_ufuncs).
    # These are used as decorators and must be recognised as equivalent to @parametrize.
    parametrize_names = _get_parametrize_names(tree)


    # ALL TestCase subclasses in this file
    all_classes = {}   # name -> has_device_method
    # class_level_parametrized_pure: classes with @instantiate_parametrized_tests
    # decorator where ALL test methods are also @parametrize-decorated.
    # These are pure parametrize classes (e.g. TestUnaryUfuncs, TestBinaryUfuncs)
    # that must never be injected into instantiate_device_type_tests() — their
    # @parametrize args (e.g. np.sin) are not torch.dtype objects and would crash
    # upstream dtype_name(). Kept in fully_handled so they are excluded from injection.
    class_level_parametrized_pure = set()
    # class_level_parametrized_mixed: classes with @instantiate_parametrized_tests
    # decorator where only SOME test methods are @parametrize-decorated (e.g. TestProfiler).
    # These still need injection into instantiate_device_type_tests() so TorchTestBase
    # can gate them via the YAML config, AND need cleanup so the raw star-imported
    # instance is not collected by pytest as a plain TestCase.
    class_level_parametrized_mixed = set()
    # is_upstream/is_oot for THIS file, computed once up front (reused below).
    import os as _os
    _torch_root = _os.environ.get("TORCH_ROOT", "")
    _torch_device_root = _os.environ.get("TORCH_DEVICE_ROOT", "")
    _is_upstream_file = bool(
        _torch_root
        and _os.path.abspath(path).startswith(_os.path.abspath(_torch_root))
    )
    _is_oot_file = bool(
        _torch_device_root
        and _os.path.abspath(path).startswith(_os.path.abspath(_torch_device_root))
    )
    _apply_transitive_closure = _is_upstream_file and not _is_oot_file

    # Transitive closure: a class counts as a TestCase subclass if any of its
    # bases (directly or transitively, through locally-defined intermediate
    # classes) is TestCase-like. This catches chains like
    # `class FooBase(TestCase)` -> `class Foo(FooBase)` regardless of naming,
    # e.g. TestPatternMatcher(TestPatternMatcherBase) in
    # test_mkldnn_pattern_matcher.py, whose base name does not literally end
    # in "TestBase" and was previously invisible to this scan entirely
    # (see issue #3188).
    #
    # Scoped to upstream-only files: OOT-native files under TORCH_DEVICE_ROOT
    # commonly use non-"TestCase"/"TestBase"-named helper base classes on
    # purpose for classes that already hand-roll direct Spyre-device testing
    # without any instantiate_device_type_tests() dispatch (e.g.
    # BaseTestScratchpadUsage in test_scratchpad_use.py). Making those newly
    # "visible" here sweeps them into needs_injection/uncontrolled below, and
    # instantiate_device_type_tests() rebuilding them via multiple inheritance
    # silently changes their setUp()/MRO — verified this regressed
    # test_scratchpad_use.py from 109 passed (main) to 39 failed when the
    # transitive check was applied unconditionally. So for non-upstream files
    # we keep the original direct-only check.
    _local_bases = {}
    if _apply_transitive_closure:
        for _n in ast.iter_child_nodes(tree):
            if isinstance(_n, ast.ClassDef):
                _names = []
                for _b in _n.bases:
                    if isinstance(_b, ast.Name):        _names.append(_b.id)
                    elif isinstance(_b, ast.Attribute): _names.append(_b.attr)
                _local_bases[_n.name] = _names

    def _is_testcase_like(name, _seen=None):
        if "TestCase" in name or name.endswith("TestBase"):
            return True
        if not _apply_transitive_closure:
            return False
        _seen = _seen or set()
        if name in _seen:
            return False
        _seen.add(name)
        return any(_is_testcase_like(_b, _seen) for _b in _local_bases.get(name, []))

    # Classes whose TestCase-ness is established ONLY via the transitive
    # closure above (their immediate base name does not itself contain
    # "TestCase" / end in "TestBase") — e.g. TestPatternMatcher, whose direct
    # base "TestPatternMatcherBase" does not match the direct check. These are
    # newly-visible classes (see issue #3188) and are treated more carefully
    # below when classifying standalone instantiate_parametrized_tests() calls,
    # since long-established directly-visible classes (e.g. TestConvolutionNN
    # in test_convolution.py, based directly on NNTestCase) must keep their
    # existing classification to avoid changing behavior for unrelated suites.
    transitive_only_classes = set()

    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                base_name = ""
                if isinstance(base, ast.Name):        base_name = base.id
                elif isinstance(base, ast.Attribute): base_name = base.attr
                if _is_testcase_like(base_name):
                    if not ("TestCase" in base_name or base_name.endswith("TestBase")):
                        transitive_only_classes.add(node.name)
                    has_device, all_parametrized, _ = class_methods_info(node, parametrize_names)
                    all_classes[node.name] = has_device
                    # Check for @instantiate_parametrized_tests as a class decorator.
                    for dec in node.decorator_list:
                        dec_name = ""
                        if isinstance(dec, ast.Name):
                            dec_name = dec.id
                        elif isinstance(dec, ast.Attribute):
                            dec_name = dec.attr
                        elif isinstance(dec, ast.Call):
                            fn = dec.func
                            if isinstance(fn, ast.Name):        dec_name = fn.id
                            elif isinstance(fn, ast.Attribute): dec_name = fn.attr
                        if dec_name == "instantiate_parametrized_tests":
                            if all_parametrized:
                                class_level_parametrized_pure.add(node.name)
                            else:
                                # Mixed class: needs injection only if this is an
                                # upstream PyTorch file (under TORCH_ROOT). For
                                # OOT-native files (under TORCH_DEVICE_ROOT),
                                # @instantiate_parametrized_tests is sufficient
                                # and injection into instantiate_device_type_tests
                                # would produce unwanted device-type subclasses.
                                import os as _os
                                torch_root = _os.environ.get("TORCH_ROOT", "")
                                torch_device_root = _os.environ.get("TORCH_DEVICE_ROOT", "")
                                is_upstream = (
                                    torch_root
                                    and _os.path.abspath(path).startswith(
                                        _os.path.abspath(torch_root)
                                    )
                                )
                                is_oot = (
                                    torch_device_root
                                    and _os.path.abspath(path).startswith(
                                        _os.path.abspath(torch_device_root)
                                    )
                                )
                                if is_upstream and not is_oot:
                                    class_level_parametrized_mixed.add(node.name)
                                else:
                                    # OOT-native mixed class: fully handled by
                                    # @instantiate_parametrized_tests, no injection needed.
                                    class_level_parametrized_pure.add(node.name)
                    break

    # Classify instantiate_device_type_tests() calls:
    #   without only_for  -> fully open, framework already controls all devices
    #   with    only_for  -> restricted; spyre/privateuse1 likely excluded
    device_type_open       = set()   # no only_for kwarg
    device_type_restricted = set()   # has only_for kwarg
    parametrized_instantiated = set()

    for stmt in ast.iter_child_nodes(tree):
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue  # skip class and function bodies — only module-level calls
        for node in ast.walk(stmt):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            fname = ""
            if isinstance(func, ast.Name):        fname = func.id
            elif isinstance(func, ast.Attribute): fname = func.attr

            if fname == "instantiate_device_type_tests" and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Name):
                    cls_name = arg.id
                    if _call_has_only_for_kwarg(node):
                        device_type_restricted.add(cls_name)
                    else:
                        device_type_open.add(cls_name)
            elif fname == "instantiate_parametrized_tests" and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Name):
                    cls_name = arg.id
                    # Standalone-call form only expands @parametrize methods; it
                    # says nothing about per-device dispatch. Treating it alone as
                    # "fully handled" leaves upstream classes that are NEVER also
                    # passed to instantiate_device_type_tests() completely
                    # unwrapped, so TorchTestBase never sees them and YAML
                    # mode:skip/xfail entries are silently ignored (see issue
                    # #3188: TestPatternMatcher in test_mkldnn_pattern_matcher.py
                    # hardcodes device="cpu" and is only ever passed to
                    # instantiate_parametrized_tests()).
                    #
                    # Scope this correction to transitive_only_classes: classes
                    # that are only newly visible to this analyzer via the
                    # transitive-closure TestCase check above (itself already
                    # scoped to upstream-only files via _apply_transitive_closure).
                    # Long-established directly-visible classes using this same
                    # standalone-call pattern (e.g. TestConvolutionNN in
                    # test_convolution.py, TestLRScheduler in
                    # test_lrscheduler.py) keep their prior "fully handled"
                    # classification unchanged, since other YAML suites already
                    # depend on that behavior and default to unlisted_test_mode:
                    # skip — reclassifying them here would silently drop
                    # coverage for tests not explicitly listed in those
                    # unrelated configs.
                    if cls_name in transitive_only_classes:
                        continue  # leave out of parametrized_instantiated -> uncontrolled
                    parametrized_instantiated.add(cls_name)
    # A class that appears in BOTH open and restricted sets (e.g. the file
    # calls instantiate_device_type_tests twice for the same class, once with
    # only_for and once without) is treated as open: the open call already
    # covers all devices including spyre.
    device_type_restricted -= device_type_open

    # "Fully handled" = open device_type + parametrized (standalone call form)
    #                 + class_level_parametrized_pure (decorator form, all methods @parametrize).
    # class_level_parametrized_mixed is intentionally excluded: those classes still
    # need injection into instantiate_device_type_tests() so TorchTestBase can gate
    # them via the YAML config (they land in uncontrolled below).
    # (restricted is NOT fully handled for spyre)
    fully_handled = device_type_open | parametrized_instantiated | class_level_parametrized_pure

    # uncontrolled: never passed to any instantiate_* call
    uncontrolled = sorted(set(all_classes) - fully_handled - device_type_restricted)

    # needs_injection: everything the wrapper must re-inject
    needs_injection = sorted(set(uncontrolled) | device_type_restricted)

    # needs_cleanup: classes whose original name survives the star-import in the
    # wrapper globals() and would be collected by pytest as a plain TestCase,
    # bypassing TorchTestBase._should_run() entirely. This causes YAML mode:skip
    # entries to be ignored and the raw test body to execute (potentially hitting
    # hardware or crashing). Two sources:
    #   1. uncontrolled classes: injected fresh; star-import leaves original in globals.
    #   2. class_level_parametrized_mixed classes: @instantiate_parametrized_tests
    #      decorator leaves the class in globals() after the star-import just like
    #      uncontrolled classes; they are injected (via uncontrolled above) and need
    #      cleanup so pytest does not also collect the raw star-imported instance.
    # Restricted classes are NOT in this set — their name is already removed
    # from globals() by the upstream only_for instantiate_device_type_tests call.
    needs_cleanup = sorted(set(uncontrolled) | class_level_parametrized_mixed)

    # Plain classes (no device arg in any test method) within needs_injection
    plain_no_device = sorted(
        cls for cls in needs_injection if not all_classes.get(cls, False)
    )

    print(json.dumps({
        "all":                    sorted(all_classes),
        "device_type":            sorted(device_type_open),
        "device_type_restricted": sorted(device_type_restricted),
        "parametrized":           sorted(parametrized_instantiated),
        "uncontrolled":           uncontrolled,
        "needs_injection":        needs_injection,
        "needs_cleanup":          needs_cleanup,
        "plain_no_device":        plain_no_device,
    }))

analyze(sys.argv[1])
'

# ---------------------------------------------------------------------------
# 9. Wrapper generator
#
#    For any test file that has classes needing injection (uncontrolled OR
#    device_type_restricted), generate a temporary wrapper .py placed beside
#    the original so that conftest.py discovery, relative imports, and
#    sys.path all work identically.
#
#    The wrapper star-imports the original module (picking up all existing
#    instantiate_* calls) then appends one instantiate_device_type_tests()
#    call per class that needs injection.
#
#    Two categories of injected classes:
#
#    1. uncontrolled  -- classes never passed to any instantiate_* call.
#       Fresh injection; TorchTestBase sees them for the first time.
#
#    2. device_type_restricted -- classes already called upstream with
#       only_for=..., but that only_for list excludes privateuse1/spyre.
#       The upstream call produced zero spyre-device subclasses.  The wrapper
#       re-calls instantiate_device_type_tests() without only_for so
#       TorchTestBase generates the spyre variant and can apply YAML config.
#       The upstream subclasses for other devices (cuda, cpu, etc.) remain
#       untouched in the global scope from the star-import; our call adds
#       the spyre variant alongside them.
#
#    Safety for plain (no-device) classes:
#      TorchTestBase._should_run() replaces test methods with a SkipTest
#      wrapper BEFORE the test body executes.  The `device` arg injected
#      by instantiate_device_type_tests() is therefore never seen by the
#      original method body when YAML mode is skip.  If a plain test is
#      listed as mandatory_success/xfail a warning is emitted (it would
#      fail at runtime with a device-arg TypeError).
#
#    Naming:  <original_stem>__oot_wrapper.py  (cleaned up by EXIT trap)
# ---------------------------------------------------------------------------

WRAPPER_FILES=()

_cleanup_wrappers() {
    for wf in "${WRAPPER_FILES[@]+"${WRAPPER_FILES[@]}"}"; do
        [[ -f "$wf" ]] && rm -f "$wf" && \
            echo "[torch_oot_device_tests_run] Cleaned up wrapper: $wf"
    done
    # Remove merged config temp file (only if we created it)
    if [[ $MERGED_CONFIG_IS_TEMP -eq 1 && -n "${YAML_CONFIG:-}" && -f "$YAML_CONFIG" ]]; then
        rm -f "$YAML_CONFIG"
        echo "[torch_oot_device_tests_run] Removed merged temp config: $YAML_CONFIG"
    fi
    # Remove the per-process marker sidecars written by TorchTestBase.instantiate_test.
    local _sidecar
    for _sidecar in "${YAML_CONFIG:-}".markers.*.json; do
        [[ -f "$_sidecar" ]] || continue
        rm -f "$_sidecar"
        echo "[torch_oot_device_tests_run] Cleaned up marker sidecar: $_sidecar"
    done
}
trap _cleanup_wrappers EXIT

# _is_upstream_pytorch_test <test_file>
# True when the nearest checkout enclosing the file is PyTorch rather than
# torch-spyre (same sentinels used to resolve TORCH_ROOT / TORCH_DEVICE_ROOT),
# so it holds however the two checkouts are nested.
_is_upstream_pytorch_test() {
    local dir
    dir="$(realpath "$(dirname "$1")")"
    while [[ "$dir" != "/" ]]; do
        [[ -e "$dir/tests/oot_framework/oot_test_base_common.py" ]] && return 1
        [[ -e "$dir/test/test_binary_ufuncs.py" ]] && return 0
        dir="$(dirname "$dir")"
    done
    return 1
}

# generate_wrapper_if_needed <test_file>
# Sets global _RUN_FILE to the path pytest should actually run.
# generate_wrapper_if_needed <test_file>
# Sets global _RUN_FILE to the path pytest should actually run.
_RUN_FILE=""
generate_wrapper_if_needed() {
    local test_file="$1"
    _RUN_FILE="$test_file"

    local result
    if ! result=$(python3 -c "$_ANALYZER_PY" "$test_file" 2>/dev/null); then
        echo "[torch_oot_device_tests_run] WARNING: could not analyze $test_file -- running as-is" >&2
        return 0
    fi

    local err
    err=$(echo "$result" | python3 -c "
import json,sys; d=json.load(sys.stdin); print(d.get('error',''))
" 2>/dev/null) || true
    if [[ -n "$err" ]]; then
        echo "[torch_oot_device_tests_run] WARNING: parse error in $test_file: $err -- running as-is" >&2
        return 0
    fi

    local needs_injection_str plain_str restricted_str uncontrolled_str cleanup_str
    needs_injection_str=$(echo "$result" | python3 -c "
import json,sys; d=json.load(sys.stdin); print(' '.join(d['needs_injection']))
")
    plain_str=$(echo "$result" | python3 -c "
import json,sys; d=json.load(sys.stdin); print(' '.join(d['plain_no_device']))
")
    restricted_str=$(echo "$result" | python3 -c "
import json,sys; d=json.load(sys.stdin); print(' '.join(d['device_type_restricted']))
")
    uncontrolled_str=$(echo "$result" | python3 -c "
import json,sys; d=json.load(sys.stdin); print(' '.join(d['uncontrolled']))
")
    cleanup_str=$(echo "$result" | python3 -c "
import json,sys; d=json.load(sys.stdin); print(' '.join(d['needs_cleanup']))
")

    if [[ -z "$needs_injection_str" ]]; then
        return 0   # all classes already fully framework-controlled for spyre
    fi

    read -r -a NEEDS_INJECTION_CLASSES <<< "$needs_injection_str"
    local -a PLAIN_CLASSES=()
    [[ -n "$plain_str" ]] && read -r -a PLAIN_CLASSES <<< "$plain_str"
    local -a RESTRICTED_CLASSES=()
    [[ -n "$restricted_str" ]] && read -r -a RESTRICTED_CLASSES <<< "$restricted_str"
    local -a UNCONTROLLED_CLASSES=()
    [[ -n "$uncontrolled_str" ]] && read -r -a UNCONTROLLED_CLASSES <<< "$uncontrolled_str"
    local -a CLEANUP_CLASSES=()
    [[ -n "$cleanup_str" ]] && read -r -a CLEANUP_CLASSES <<< "$cleanup_str"
    # Warn about plain classes -- they are safe only when YAML skips them.
    if [[ ${#PLAIN_CLASSES[@]} -gt 0 ]]; then
        echo "[torch_oot_device_tests_run] NOTE: the following classes have no 'device' arg in their"
        echo "[torch_oot_device_tests_run]       test methods. They are safe under mode:skip but will"
        echo "[torch_oot_device_tests_run]       fail at runtime if listed as mandatory_success/xfail:"
        for cls in "${PLAIN_CLASSES[@]}"; do
            echo "[torch_oot_device_tests_run]         $cls"
        done
    fi

    local original_dir original_stem module_name wrapper_path
    original_dir="$(dirname "$test_file")"
    original_stem="$(basename "$test_file" .py)"
    module_name="$original_stem"
    wrapper_path="${original_dir}/${original_stem}__oot_wrapper.py"
    # Report uncontrolled classes (never instantiated upstream at all)
    if [[ ${#UNCONTROLLED_CLASSES[@]} -gt 0 ]]; then
        echo "[torch_oot_device_tests_run] Injecting instantiate_device_type_tests for uncontrolled classes in: $(basename "$test_file")"
        for cls in "${UNCONTROLLED_CLASSES[@]}"; do
            echo "[torch_oot_device_tests_run]   -> $cls"
        done
    fi
    # Report restricted classes (instantiated upstream with only_for, excluding spyre)
    if [[ ${#RESTRICTED_CLASSES[@]} -gt 0 ]]; then
        echo "[torch_oot_device_tests_run] Re-injecting instantiate_device_type_tests (dropping only_for) for restricted classes in: $(basename "$test_file")"
        for cls in "${RESTRICTED_CLASSES[@]}"; do
            echo "[torch_oot_device_tests_run]   -> $cls  (upstream: only_for=... excluded privateuse1)"
        done
    fi

    local conftest_path
    conftest_path="${original_dir}/__oot_conftest_${original_stem}.py"

    echo "[torch_oot_device_tests_run] Generating wrapper: $(basename "$wrapper_path")"
    # Build the per-class injection block first (pure bash, no heredoc nesting issue).
    # All classes use _pre_import_classes which is populated before the star-import.
    local injection_block=""
    for cls in "${NEEDS_INJECTION_CLASSES[@]}"; do
        injection_block+="
_cls_${cls} = _pre_import_classes.get('${cls}')
if _cls_${cls} is None:
    raise RuntimeError('Could not find original class ${cls} in pre-import of module ${module_name}')
globals().setdefault('${cls}', _cls_${cls})
_flatten_same_named_bases(_cls_${cls})
_instantiate_with_stable_names(_cls_${cls}, globals())
_restore_staticmethods(_cls_${cls}, globals())
"
    done

    # ---------------------------------------------------------------------------
    # Build cleanup block: delete injected uncontrolled classes from wrapper
    # globals() after injection so pytest only sees the OOT-controlled
    # device-type subclass (e.g. TestProfilerPRIVATEUSE1), not the raw
    # star-imported TestCase (e.g. TestProfiler) which would bypass
    # TorchTestBase._should_run() and ignore YAML mode:skip entries entirely.
    # Only uncontrolled classes need this — restricted classes are already
    # removed from globals() by the upstream only_for call.
    # ---------------------------------------------------------------------------
    local cleanup_block=""
    for cls in "${CLEANUP_CLASSES[@]}"; do
        cleanup_block+="
# Remove original class from wrapper scope — pytest must only collect the
# OOT-controlled device-type subclass generated above, not the raw TestCase
# left in globals() by the star-import.
if '${cls}' in globals():
    del globals()['${cls}']
"
    done
    # injection_block also binds _cls_${cls} as its own module-level global for
    # every class in NEEDS_INJECTION_CLASSES. It is still the raw TestCase, so
    # pytest's unittest plugin collects it too unless it is deleted here.
    for cls in "${NEEDS_INJECTION_CLASSES[@]}"; do
        cleanup_block+="
if '_cls_${cls}' in globals():
    del globals()['_cls_${cls}']
"
    done

    # Separate quoted lists for restricted vs uncontrolled classes --
    # each is retrieved differently from the private module.
    local quoted_restricted_list=""
    for cls in "${RESTRICTED_CLASSES[@]}"; do
        quoted_restricted_list+="'${cls}', "
    done
    local quoted_uncontrolled_list=""
    for cls in "${UNCONTROLLED_CLASSES[@]}"; do
        quoted_uncontrolled_list+="'${cls}', "
    done
    # Write the wrapper using a heredoc — no quoting issues with embedded text.
    # WRAPPER_EOF is unquoted so shell variables ($module_name, $test_file,
    # $quoted_class_list, $injection_block) expand; all other Python lines
    # contain no $ and are passed through literally.
    cat > "$wrapper_path" <<WRAPPER_EOF
# Auto-generated by run_test.sh -- DO NOT EDIT -- deleted after run
# Wrapper for: $test_file
#
# Injects instantiate_device_type_tests() for:
#   - uncontrolled classes: never passed to any instantiate_* upstream.
#   - restricted classes: passed upstream with only_for=... that excluded
#     privateuse1/spyre. Re-injected here WITHOUT only_for so TorchTestBase
#     can generate the spyre variant and control it via the YAML config.
# Classes with no 'device' arg are safe when YAML mode is 'skip'.
 
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

# Loads the generated __oot_conftest_${original_stem}.py as a plugin -- it isn't named conftest.py, so pytest won't auto-discover it here (outside any repo's tree).
pytest_plugins = ["__oot_conftest_${original_stem}"]

# Ensure the spyre tests directory is on sys.path before any torch imports.
# torch.testing._internal.common_device_type uses runpy to load
# TORCH_TEST_DEVICES (oot_test_base_common.py), which imports spyre_*
# modules.  Those modules must be findable on sys.path at that point.
# PYTHONPATH is set by run_test.sh but Python only applies it at interpreter
# startup -- subsequent imports don't re-read it, so we inject it explicitly.
for _p in reversed(_os.environ.get('PYTHONPATH', '').split(_os.pathsep)):
    if _p and _p not in _sys.path:
        _sys.path.insert(0, _p)
# ---------------------------------------------------------------------------
# Pre-import: capture original class objects BEFORE the star-import runs the
# upstream instantiate_device_type_tests() calls that delete them from scope.
#
# Two categories require different retrieval strategies:
#
# RESTRICTED classes (had only_for=... upstream):
#   instantiate_device_type_tests deletes the class name from the module
#   dict at the end of its run, so by the time exec_module() returns the
#   name is gone.
#
#   The module does "from torch.testing._internal.common_device_type import
#   instantiate_device_type_tests" at the top, binding the real function
#   directly into the module's namespace at import time.  Patching
#   _pre_mod.instantiate_device_type_tests after module_from_spec() has no
#   effect because the binding is resolved during exec_module(), not looked
#   up dynamically.
#
#   Solution: patch the function on the SOURCE MODULE
#   (torch.testing._internal.common_device_type) before exec_module() runs,
#   then restore it immediately after.  This intercepts every call site
#   regardless of how the function was imported.
#
# UNCONTROLLED classes (never passed to instantiate_device_type_tests):
#   Nothing deletes them, so they are still present on _pre_mod after
#   exec_module() completes.  A plain getattr suffices.
# ---------------------------------------------------------------------------

import importlib.util as _ilu

_pre_import_classes = {}
_restricted_names: set[str] = set([${quoted_restricted_list}])

def _do_pre_import():
    """Capture original class objects before the star-import deletes them."""
    import torch.testing._internal.common_device_type as _cdtype
    
    real_fn = _cdtype.instantiate_device_type_tests

    def _capturing_instantiate(cls, *args, **kwargs):
        if cls.__name__ in _restricted_names:
            # Save the class AND copies of all its test methods BEFORE
            # the real call deletes them via delattr(generic_test_class, name).
            # instantiate_device_type_tests mutates the original class by
            # removing all test methods from it at the end of its run.
            # We must copy them now so our later re-injection has methods to work with.
            import copy as _copy
            _pre_import_classes[cls.__name__] = cls
            _saved_methods = cls.__name__ + '__saved_tests'
            _pre_import_classes[_saved_methods] = {
                name: getattr(cls, name)
                for name in list(cls.__dict__.keys())
                if name.startswith('test')
            }
        return real_fn(cls, *args, **kwargs)
    # Patch at source so every from-import of instantiate_device_type_tests
    # picks up the shim during exec_module.
    _cdtype.instantiate_device_type_tests = _capturing_instantiate
    try:
        _private_spec = _ilu.spec_from_file_location(
            '_oot_pre_${module_name}',
            _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '${module_name}.py'),
        )
        _pre_mod = _ilu.module_from_spec(_private_spec)
        # Register before exec so the synthetic name is importable for as long as
        # the captured classes live. Their functions keep _pre_mod's dict as
        # __globals__, and anything that resolves a global through the module name
        # -- torch.compile, pickle, dataclasses, typing.get_type_hints -- does
        # importlib.import_module(__globals__['__name__']) and fails on an
        # unregistered module.
        _sys.modules[_private_spec.name] = _pre_mod
        _private_spec.loader.exec_module(_pre_mod)
    finally:
        _cdtype.instantiate_device_type_tests = real_fn
    # Restricted classes captured via shim; uncontrolled still on _pre_mod.
    for _name in [${quoted_uncontrolled_list}]:
        if hasattr(_pre_mod, _name):
            _pre_import_classes[_name] = getattr(_pre_mod, _name)

_do_pre_import()

# Restore test methods that the real instantiate_device_type_tests deleted
# from restricted classes via delattr(). Without this, our re-injection call
# finds an empty class and generates no test variants.
for _rname in _restricted_names:
    _saved_key = _rname + '__saved_tests'
    _saved = _pre_import_classes.get(_saved_key, {})
    _cls = _pre_import_classes.get(_rname)
    if _cls is not None and _saved:
        for _mname, _mfn in _saved.items():
            if not hasattr(_cls, _mname):
                setattr(_cls, _mname, _mfn)

# ---------------------------------------------------------------------------
# Star-import: executes the original module in THIS file's global scope,
# running all upstream instantiate_* calls (including restricted only_for
# ones).  After this line, restricted class names are deleted from globals()
# by the upstream instantiate_device_type_tests(), but _pre_import_classes
# still holds the original class objects captured above.
# ---------------------------------------------------------------------------
from ${module_name} import *  # noqa: F401,F403

import inspect as _inspect
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests as _instantiate,
)

# ---------------------------------------------------------------------------
# @staticmethod preservation
#
# instantiate_device_type_tests copies non-test class members via
# getattr(), which UNWRAPS @staticmethod descriptors into plain functions.
# When test methods subsequently call self.static_helper(), Python treats
# the plain function as an instance method and injects self as the first
# positional arg, causing:
#   TypeError: Cls.method() takes 0 positional arguments but 1 was given
#
# _restore_staticmethods() uses inspect.getattr_static (which does NOT
# unwrap descriptors) to find all @staticmethod members on the original
# class, then re-applies them on every generated device-specific subclass.
# ---------------------------------------------------------------------------
def _restore_staticmethods(original_cls, scope):
    prefix = original_cls.__name__
    for name, obj in list(scope.items()):
        if (isinstance(obj, type)
                and name.startswith(prefix)
                and name != prefix):
            for attr in dir(original_cls):
                desc = _inspect.getattr_static(original_cls, attr, None)
                if isinstance(desc, staticmethod):
                    setattr(obj, attr, desc)

# ---------------------------------------------------------------------------
# @<config>.patch(...)-as-class-decorator flattening
#
# Some upstream test files decorate a TestCase subclass itself, e.g.:
#   @inductor_config.patch(fx_graph_cache=False)
#   class TestPatternMatcherLogging(LoggingTestCase):
#       def test_foo(self, records): ...
#
# torch._inductor.config.patch's ContextDecorator, applied to a class,
# returns a NEW class -- also named "TestPatternMatcherLogging" -- that
# subclasses the original and only adds config-patching setUp/tearDown.
# All the real test_* methods stay on the ORIGINAL (inner) class; the name
# bound at module level after the decorator runs is the OUTER (wrapper)
# class, whose OWN __dict__ has no test methods at all.
#
# instantiate_device_type_tests() computes its test list from
# generic_test_class.__dict__.keys() -- the outer class's OWN dict only,
# never inherited members. For a class shaped like this, that list comes
# back empty, so instantiate_device_type_tests() silently does nothing:
# no suffixing, no YAML mode:skip/mandatory_success/xfail filtering. The
# raw, unsuffixed test methods still end up reachable on the generated
# PRIVATEUSE1 subclass purely through Python inheritance (outer -> inner),
# so pytest collects and runs them completely unfiltered -- e.g. hitting a
# hardcoded GPU_TYPE="cuda" in the test body with
# "AssertionError: Torch not compiled with CUDA enabled", regardless of
# what the YAML config says.
#
# Fix: before injection, walk the class's MRO for any ancestor sharing the
# exact same __name__ (i.e. a decorator-inserted same-named wrapper) and
# copy its test_* methods onto the target class's own __dict__ so
# instantiate_device_type_tests() actually sees them.
# ---------------------------------------------------------------------------
def _flatten_same_named_bases(cls):
    for base in cls.__mro__[1:]:
        if base.__name__ != cls.__name__:
            continue
        for name, obj in list(base.__dict__.items()):
            if not name.startswith("test"):
                continue
            if name not in cls.__dict__:
                setattr(cls, name, obj)
            # Remove from the pre-decorator ancestor too -- otherwise it
            # stays reachable through inheritance even after
            # instantiate_device_type_tests()'s own cleanup deletes the
            # (now correctly suffixed and filtered) copy on cls itself.
            delattr(base, name)

# ---------------------------------------------------------------------------
# Class-level device_type on the generic class
#
# Some upstream classes pin a device on the class itself, e.g.
#   class TestFxGraphCache(TestCase):
#       device_type = GPU_TYPE
# instantiate_device_type_tests() walks set(generic_test_class.__dict__) and
# copies non-test members onto the generated <Class>SPYRE class as it goes.
# Set order follows the per-process string hash seed, so device_type ("cuda")
# is copied part-way through the walk: tests instantiated before it get the
# "_spyre" suffix, tests after it "_cuda", and the split differs in every
# process. --parallel collects node IDs in one process and runs them in
# another, so pytest rejects the run ("ERROR: not found", exit 4) and that
# card's whole slice of the file never runs.
#
# Fix: hide the attribute while instantiating so every name uses the device
# base's suffix, then restore it and set it on each generated class -- the
# value the upstream copy always ends up leaving there, so runtime behaviour
# is unchanged and only the names become deterministic.
# ---------------------------------------------------------------------------
_NO_DEVICE_TYPE = object()

def _instantiate_with_stable_names(cls, scope):
    own = cls.__dict__.get('device_type', _NO_DEVICE_TYPE)
    if own is _NO_DEVICE_TYPE:
        _instantiate(cls, scope)
        return
    before = dict(scope)
    delattr(cls, 'device_type')
    try:
        _instantiate(cls, scope)
    finally:
        cls.device_type = own
    for name, obj in scope.items():
        if obj is not before.get(name) and isinstance(obj, type) and issubclass(obj, cls):
            obj.device_type = own

# ---------------------------------------------------------------------------
# Inject instantiate_device_type_tests for all classes needing injection,
# using pre-captured class objects from _pre_import_classes.
#
# For *restricted* classes: the upstream only_for call produced no spyre
# subclass. We call again WITHOUT only_for so TorchTestBase generates the
# privateuse1/spyre variant alongside the existing cuda/cpu ones.
#
# For *uncontrolled* classes: first-time injection; TorchTestBase sees them
# for the first time here.
#
# After each injection, restore @staticmethod descriptors that
# instantiate_device_type_tests unwrapped during member copying.
#
${injection_block}

# ---------------------------------------------------------------------------
# Cleanup: remove original uncontrolled class names from wrapper globals()
# so pytest does not collect them as plain TestCase instances in addition to
# the OOT-controlled device-type subclasses generated above. Without this,
# the raw star-imported class (e.g. TestProfiler) would be collected and run
# directly, bypassing TorchTestBase._should_run() and ignoring YAML mode:skip.
# Restricted classes are excluded here — the upstream only_for call already
# removed them from globals() before the star-import.
# ---------------------------------------------------------------------------
${cleanup_block}

WRAPPER_EOF

    # Upstream PyTorch tests never mean their subprocesses to use Spyre (e.g.
    # test_codecache's "python -c" CPU compile steps), but torch-spyre's own
    # tests do (spyreccl_backend.py checks LOCAL_RANK validation in a child that
    # starts the runtime), so only upstream files get this hook.
    local subprocess_hook=""
    if _is_upstream_pytorch_test "$test_file"; then
        subprocess_hook=$(cat <<'HOOK_EOF'


import pytest


# This pytest process owns its Spyre card and a card serves one process, so a
# subprocess a test starts must not try to open it -- it fails with "Device or
# resource busy". torch_spyre treats IS_INDUCTOR_SPAWNED_SUBPROCESS=1 as "not
# the owner" (no runtime, no device) and reads it once at import, so setting it
# only while a test runs reaches child processes and never this one.
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    prev = os.environ.get("IS_INDUCTOR_SPAWNED_SUBPROCESS")
    os.environ["IS_INDUCTOR_SPAWNED_SUBPROCESS"] = "1"
    yield
    if prev is None:
        os.environ.pop("IS_INDUCTOR_SPAWNED_SUBPROCESS", None)
    else:
        os.environ["IS_INDUCTOR_SPAWNED_SUBPROCESS"] = prev
HOOK_EOF
)
    fi

    # Generate a conftest.py that patches DEVICE_LIST_SUPPORT_PROFILING_TEST
    # before pytest collects any tests. This is the only reliable point to
    # patch it: conftest.py runs before module import during collection, so
    # the from-import in test_memory_profiler.py has not yet bound the
    # original tuple. By patching here, every subsequent from-import binds
    # the list that includes 'privateuse1'.
    cat > "$conftest_path" <<CONFTEST_EOF
# Auto-generated by run_test.sh -- DO NOT EDIT -- deleted after run
import torch.testing._internal.common_utils as _cu
_dl = getattr(_cu, 'DEVICE_LIST_SUPPORT_PROFILING_TEST', None)
if _dl is not None and 'privateuse1' not in _dl:
    _cu.DEVICE_LIST_SUPPORT_PROFILING_TEST = list(_dl) + ['privateuse1']

import os

# pytest's own summary only shows the xfail marker's static reason, hiding the actual error -- print it too.
def _xfail_failure_message(report):
    longrepr = report.longrepr
    reprcrash = getattr(longrepr, "reprcrash", None)
    message = reprcrash.message if reprcrash is not None else str(longrepr)
    message = " ".join(message.split())
    return message[:300] + "..." if len(message) > 300 else message


def pytest_runtest_logreport(report):
    if report.when == "call" and report.skipped and getattr(report, "wasxfail", None) is not None:
        os.write(1, f"  [XFAIL ERROR = {_xfail_failure_message(report)}]\n".encode())
${subprocess_hook}
CONFTEST_EOF

    WRAPPER_FILES+=("$wrapper_path" "$conftest_path")
    _RUN_FILE="$wrapper_path"
}

# ---------------------------------------------------------------------------
# 10. Clean up any stale wrappers from previous crashed/interrupted runs
#     before generating new ones, so pytest never picks up an old wrapper.
# ---------------------------------------------------------------------------
echo "[torch_oot_device_tests_run] Cleaning up any stale OOT wrappers from previous runs..."
for test_file in "${TEST_FILES[@]}"; do
    original_dir="$(dirname "$test_file")"
    original_stem="$(basename "$test_file" .py)"
    stale_wrapper="${original_dir}/${original_stem}__oot_wrapper.py"
    stale_conftest="${original_dir}/__oot_conftest_${original_stem}.py"
    if [[ -f "$stale_wrapper" ]]; then
        echo "[torch_oot_device_tests_run]   Removing stale wrapper: $stale_wrapper"
        rm -f "$stale_wrapper"
    fi
    if [[ -f "$stale_conftest" ]]; then
        echo "[torch_oot_device_tests_run]   Removing stale conftest: $stale_conftest"
        rm -f "$stale_conftest"
    fi
done

# ---------------------------------------------------------------------------
# 11. Build the final run list (original or wrapper per file)
# ---------------------------------------------------------------------------
echo "[torch_oot_device_tests_run] Checking for uncontrolled/restricted TestCase classes..."
echo ""

RUN_FILES=()
for test_file in "${TEST_FILES[@]}"; do
    generate_wrapper_if_needed "$test_file"
    RUN_FILES+=("$_RUN_FILE")
done

echo ""

# ---------------------------------------------------------------------------
# 12. Run pytest for each file - original / wrapper depending on TestClass
#
# After pytest writes the JUnit XML, a Python post-processor injects YAML
# tags as <properties> elements directly into the XML. Tests the OOT
# instantiation never marks (plain pytest files) get their file's
# testtype__<label> tags here, so every case names the tiers it ran under.
# ---------------------------------------------------------------------------

_XML_INJECT_PY='
import sys, re, json, os, fnmatch
import xml.etree.ElementTree as ET
from pathlib import Path
try:
    import yaml
except ImportError:
    sys.exit(0)

xml_path, yaml_path = sys.argv[1], sys.argv[2]

# Sidecars written by TorchTestBase.instantiate_test, one per pytest process.
# Keys are bare method names matching the XML `name=` attribute exactly.
# Values are already-merged lists of all tags (YAML tests tags + op__ + dtype__ + module__ markers).
# Left in place for later shards of the same config; the EXIT trap removes them.
_sidecar: dict = {}
for _sidecar_path in sorted(Path(yaml_path).parent.glob(Path(yaml_path).name + ".markers.*.json")):
    try:
        with open(_sidecar_path) as _f:
            _sidecar.update(json.load(_f))
    except Exception:
        pass

# Fallback YAML-only tag_map for tests not in sidecar
data = yaml.safe_load(open(yaml_path)) or {}
suite_cfg = data.get("test_suite_config", {}) or {}

def _testtype_tags(labels):
    safe = (re.sub(r"[^a-zA-Z0-9_]", "_", str(l)).strip("_") for l in labels or [])
    return {f"testtype__{l}" for l in safe if l}

# Same precedence as TEST_SUITE_LABELS: a merged config carries labels per file.
suite_testtypes = _testtype_tags(suite_cfg.get("labels"))
file_testtypes = {}
for fe in suite_cfg.get("files", []) or []:
    stem = Path(str(fe.get("path", ""))).stem
    if stem and fe.get("labels"):
        file_testtypes[stem] = _testtype_tags(fe["labels"])

def _file_testtypes(classname):
    for part in classname.split("."):
        for stem, tags in file_testtypes.items():
            if part == stem or part.startswith(stem + "__"):
                return tags
    return suite_testtypes

tag_map: dict = {}
for fe in suite_cfg.get("files", []):
    for te in fe.get("tests", []):
        tags = sorted(set(te.get("tags", []) or []))
        if not tags:
            continue
        for name in te.get("names", []):
            name = name.strip()
            if name:
                tag_map.setdefault(name, set()).update(tags)

# YAML names are literal, regex (LxPlanning.*) or glob (*TestModule*). The XML name
# carries variant suffixes, so a method pattern need only match its start.
def _matches(pattern, value, prefix=False):
    if value.startswith(pattern) if prefix else value == pattern:
        return True
    if fnmatch.fnmatchcase(value, pattern + "*" if prefix else pattern):
        return True
    try:
        return bool((re.match if prefix else re.fullmatch)(pattern, value))
    except re.error:
        return False

def _all_tags(classname, testname):
    # Sidecar has the full merged tag list -- use it when available.
    if testname in _sidecar:
        return sorted(_sidecar[testname])
    # Fallback: YAML tests `tags` only lookup.
    matched = set()
    for yaml_name, tags in tag_map.items():
        if "::" in yaml_name:
            yaml_class, yaml_method = yaml_name.split("::", 1)
        else:
            yaml_class, yaml_method = "", yaml_name
        if yaml_method and _matches(yaml_method, testname, prefix=True) and (
                not yaml_class or yaml_class in classname
                or any(_matches(yaml_class, part) for part in classname.split("."))):
            matched.update(tags)
    return sorted(matched)

tree = ET.parse(xml_path)
for tc in tree.getroot().iter("testcase"):
    cn, tn = tc.get("classname", ""), tc.get("name", "")
    if not tn:
        continue
    tags = set(_all_tags(cn, tn))
    if not any(t.startswith("testtype__") for t in tags):
        tags |= _file_testtypes(cn)
    if not tags:
        continue
    props = tc.find("properties")
    if props is None:
        props = ET.Element("properties")
        tc.insert(0, props)
    existing = {p.get("value") for p in props.findall("property") if p.get("name") == "tag"}
    for t in sorted(tags - existing):
        ET.SubElement(props, "property", name="tag", value=t)
tree.write(xml_path, encoding="utf-8", xml_declaration=True)

print(f"[torch_oot_device_tests_run] Tags injected into XML: {xml_path}", flush=True)
'

OVERALL_EXIT=0

# Test IDs the --parallel collect phase found, and results the card runs reported for them.
_PARALLEL_COLLECTED=0
_PARALLEL_REPORTED=0

# ---------------------------------------------------------------------------
# Extract the caller-supplied --junit-xml destination BEFORE the
# per-file loop so we can:
#   1. Route each per-file pytest run to a shard XML (e.g. report__shard_0.xml)
#      instead of the shared final path, preventing later runs from overwriting
#      the XML and the already-injected <properties> tags of earlier runs.
#   2. Merge all shards into the original --junit-xml path after all runs finish.
# ---------------------------------------------------------------------------
_FINAL_XML_PATH=""
_prev_arg=""
for _arg in "${EXTRA_PYTEST_ARGS[@]+"${EXTRA_PYTEST_ARGS[@]}"}"; do
    case "$_arg" in
        --junit-xml=*) _FINAL_XML_PATH="${_arg#--junit-xml=}" ;;
        --junit-xml)   : ;;
        *)  [[ "$_prev_arg" == "--junit-xml" ]] && _FINAL_XML_PATH="$_arg" ;;
    esac
    _prev_arg="$_arg"
done

# Build a copy of EXTRA_PYTEST_ARGS with --junit-xml stripped out.
# Each per-file run injects its own shard path instead.
_EXTRA_NO_XML=()
_skip_next=0
for _arg in "${EXTRA_PYTEST_ARGS[@]+"${EXTRA_PYTEST_ARGS[@]}"}"; do
    if [[ $_skip_next -eq 1 ]]; then
        _skip_next=0
        continue
    fi
    case "$_arg" in
        --junit-xml=*) ;;                  # drop combined form
        --junit-xml)   _skip_next=1 ;;     # drop flag; value dropped next iteration
        *)             _EXTRA_NO_XML+=("$_arg") ;;
    esac
done

# Accumulate shard paths for the final merge step.
_XML_SHARDS=()

# ---------------------------------------------------------------------------
# Per-suite result tracking (multi-config only).
#
# _SUITE_LABELS[]   - unique YAML labels in first-seen order
# _SUITE_COUNTS[]   - parallel to _SUITE_LABELS; each entry is a
#                     space-separated string: "passed failed error skipped xfailed xpassed"
#                     Counts are accumulated across all files belonging to that suite.
#
# _add_suite_counts <label> <passed> <failed> <error> <skipped> <xfailed> <xpassed>
#   Looks up <label> in _SUITE_LABELS; appends if new, then adds the counts.
# ---------------------------------------------------------------------------
_SUITE_LABELS=()
_SUITE_COUNTS=()

_add_suite_counts() {
    local _lbl="$1" _p="$2" _f="$3" _e="$4" _s="$5" _xf="$6" _xp="$7" _t="${8:-0}"
    local _idx=-1
    for _ci in "${!_SUITE_LABELS[@]}"; do
        [[ "${_SUITE_LABELS[$_ci]}" == "$_lbl" ]] && { _idx=$_ci; break; }
    done
    if [[ $_idx -eq -1 ]]; then
        _SUITE_LABELS+=("$_lbl")
        _SUITE_COUNTS+=("$_p $_f $_e $_s $_xf $_xp $_t")
    else
        local _cur="${_SUITE_COUNTS[$_idx]}"
        read -r _cp _cf _ce _cs _cxf _cxp _ct <<< "$_cur"
        local _new_t
        _new_t=$(python3 -c "print('%.2f' % (${_ct:-0} + ${_t:-0}))" 2>/dev/null || echo "0")
        _SUITE_COUNTS[$_idx]="$(( _cp+_p )) $(( _cf+_f )) $(( _ce+_e )) $(( _cs+_s )) $(( _cxf+_xf )) $(( _cxp+_xp )) $_new_t"
    fi
}

# ---------------------------------------------------------------------------
# Per-file result tracking — always collected (not just multi-config).
# _FILE_SUMMARY_LABELS[i]  : display name (basename of original test file)
# _FILE_SUMMARY_STATUS[i]  : PASS | FAIL | SIGNAL | KILLED | NOTEST | ERROR
# _FILE_SUMMARY_COUNTS[i]  : "passed failed error skipped xfailed xpassed time"
# _ALL_FAILED_TESTS[]      : accumulated failed test node IDs, one per entry
# ---------------------------------------------------------------------------
_FILE_SUMMARY_LABELS=()
_FILE_SUMMARY_STATUS=()
_FILE_SUMMARY_COUNTS=()
_ALL_FAILED_TESTS=()

# _extract_failed_tests <output_file>
# Prints one failed test node ID per line from pytest short summary section.
_extract_failed_tests() {
    local _f="$1"
    [[ -f "$_f" ]] || return
    grep -E '^FAILED ' "$_f" \
        | sed 's/^FAILED //' \
        | sed 's/ -.*//' \
        | sed 's/^\[TAGS[^]]*\] //' \
        | sed 's/__oot_wrapper//' \
        | grep '::'
}

# ---------------------------------------------------------------------------
# _parse_pytest_summary_line <output_file>
#
# Reads the captured pytest output file, finds the terminal summary line
# (e.g. "5 passed, 2 failed, 1 skipped, 1 xfailed in 3.14s"), and prints
# space-separated: passed failed error skipped xfailed xpassed
# Prints "0 0 0 0 0 0" when no summary line is found.
# ---------------------------------------------------------------------------
_parse_pytest_summary_line() {
    local _f="$1"
    [[ -f "$_f" ]] || { echo "0 0 0 0 0 0 0"; return; }
    # The summary line is the last line matching one of the known result words.
    local _line
    _line=$(grep -E '(passed|failed|error|skipped|xfailed|xpassed)' "$_f" \
            | grep -v '^\s*#' | tail -1) || true
    if [[ -z "$_line" ]]; then
        echo "0 0 0 0 0 0 0"; return
    fi
    # Extract each counter with a portable sed; default to 0 when absent.
    local _p _f2 _e _s _xf _xp _t
    _p=$(echo  "$_line" | grep -oE '[0-9]+ passed'  | grep -oE '[0-9]+' || echo 0)
    _f2=$(echo "$_line" | grep -oE '[0-9]+ failed'  | grep -oE '[0-9]+' || echo 0)
    _e=$(echo  "$_line" | grep -oE '[0-9]+ error'   | grep -oE '[0-9]+' || echo 0)
    _s=$(echo  "$_line" | grep -oE '[0-9]+ skipped' | grep -oE '[0-9]+' || echo 0)
    _xf=$(echo "$_line" | grep -oE '[0-9]+ xfailed' | grep -oE '[0-9]+' || echo 0)
    _xp=$(echo "$_line" | grep -oE '[0-9]+ xpassed' | grep -oE '[0-9]+' || echo 0)
    # Extract the "in X.XXs" duration reported by pytest at the end of the summary line.
    _t=$(echo  "$_line" | grep -oE 'in [0-9]+(\.[0-9]+)?s' | grep -oE '[0-9]+(\.[0-9]+)?' || echo 0)
    echo "${_p:-0} ${_f2:-0} ${_e:-0} ${_s:-0} ${_xf:-0} ${_xp:-0} ${_t:-0}"
}

# ---------------------------------------------------------------------------
# XML shard merger: combines N JUnit XML files (each produced by a separate
# pytest run) into one, summing suite-level counters and concatenating all
# <testcase> elements (which already carry their injected <properties> tags).
# Parsed, not regex-matched: a self-closing <testcase/> followed by a full one
# otherwise matches both patterns and lands in the output twice.
# ---------------------------------------------------------------------------
_XML_MERGE_PY='
import sys
import xml.etree.ElementTree as ET

out_path    = sys.argv[1]
shard_paths = sys.argv[2:]

counters = {"tests": 0, "errors": 0, "failures": 0, "skipped": 0}
total_time = 0.0
merged_suite = ET.Element("testsuite", name="pytest")

for sp in shard_paths:
    try:
        root = ET.parse(sp).getroot()
    except ET.ParseError as e:
        print(f"[torch_oot_device_tests_run] WARNING: skipping unparsable shard {sp}: {e}", file=sys.stderr)
        continue
    for suite in root.iter("testsuite"):
        for k in counters:
            counters[k] += int(suite.get(k, "0") or 0)
        try:
            total_time += float(suite.get("time", "0") or 0)
        except ValueError:
            pass
        for k in ("timestamp", "hostname"):
            if suite.get(k) and merged_suite.get(k) is None:
                merged_suite.set(k, suite.get(k))
        merged_suite.extend(suite.findall("testcase"))

for k, v in counters.items():
    merged_suite.set(k, str(v))
merged_suite.set("time", f"{total_time:.3f}")
root = ET.Element("testsuites")
root.append(merged_suite)
ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)
print(f"[torch_oot_device_tests_run] Merged {len(shard_paths)} XML shard(s) -> {out_path}", flush=True)
'

# Command prefix _run_pytest_isolated applies to the pytest/torchrun invocation.
# Empty for normal runs; the signal-retry path sets it to keep the xdist
# controller off the card and to bound its re-run.
_OOT_TIMEOUT_PREFIX=()

# ---------------------------------------------------------------------------
# pytest-xdist arguments for the crash-isolation retries (serial and --parallel).
#
# Plain -n1 cannot work on Spyre: the xdist controller also runs the upstream
# conftest's pytest_configure, whose RNG seeding (torch.manual_seed ->
# torch.spyre.manual_seed_all) opens the card. The controller then holds the
# card and its own worker dies with "Failed to open the IBM Spyre VFIO device
# ... Device or resource busy" before running a single test.
#
# The controller never collects or runs tests, so callers start it with
# _XDIST_CONTROLLER_ENV (device backend autoload off) and the worker turns
# autoload back on through its --tx spec, which execnet applies before the
# worker imports torch. -n would overwrite --tx, so the single worker is
# spelled out with --tx and --dist load instead.
# ---------------------------------------------------------------------------
_XDIST_CONTROLLER_ENV=("TORCH_DEVICE_BACKEND_AUTOLOAD=0")
_XDIST_ISOLATION_ARGS=("--dist" "load" "--tx" "popen//env:TORCH_DEVICE_BACKEND_AUTOLOAD=${TORCH_DEVICE_BACKEND_AUTOLOAD:-1}")

# ---------------------------------------------------------------------------
# _run_pytest_isolated <run_dir> <run_basename> <exit_tmp> <output_tmp> \
#                      [pytest_args...]
#
# Runs a single pytest invocation inside a subshell that is fully isolated
# from the parent process's errexit/pipefail settings.  The real pytest exit
# code is written to <exit_tmp>.
#
# <output_tmp>: path to capture combined stdout+stderr via tee while still
#   streaming to the terminal.  Pass "" to skip capture.
#
# Returns 0 always; caller reads <exit_tmp> for the real exit code.
# ---------------------------------------------------------------------------
_run_pytest_isolated() {
    local _dir="$1" _base="$2" _exit_tmp="$3" _out_tmp="$4"
    shift 4
    local _args=("$@")
    # Empty unless the caller is the signal-retry path, which bounds its re-run
    # against a wedged device (see _run_xdist_fallback). Normal runs are unbounded
    # so a legitimately long suite is never cut short.
    local _tmo=("${_OOT_TIMEOUT_PREFIX[@]+"${_OOT_TIMEOUT_PREFIX[@]}"}")
    (
        set +euo pipefail
        cd "$_dir"

        # Helper: run a command, tee its output when _out_tmp is set.
        _run_cmd() {
            if [[ -n "$_out_tmp" ]]; then
                "$@" 2>&1 | tee "$_out_tmp"; echo "${PIPESTATUS[0]}" > "$_exit_tmp"
            else
                "$@"; echo $? > "$_exit_tmp"
            fi
        }

        if [[ "$_dir" == *"/distributed"* ]] || [[ "$_dir" == *"/distributed" ]]; then
            # Determine _NPROC from SPYRE_DEVICES if set, otherwise fall back to
            # AIU_WORLD_SIZE.  SPYRE_DEVICES is a comma-separated list of device
            # indices (e.g. "0,2,3").

            # Only used for count
            local -a _SPYRE_DEVICE_IDS=()
            if [[ -n "${SPYRE_DEVICES:-}" ]]; then
                IFS=',' read -r -a _SPYRE_DEVICE_IDS <<< "${SPYRE_DEVICES}"
                _NPROC="${#_SPYRE_DEVICE_IDS[@]}"
                # Cache the original AIU_WORLD_SIZE so it can be restored after torchrun exits
                _AIU_WORLD_SIZE_ORIG="${AIU_WORLD_SIZE:-}"
                export AIU_WORLD_SIZE="$_NPROC"
                echo "[torch_oot_device_tests_run] SPYRE_DEVICES='${SPYRE_DEVICES}' -> nproc=${_NPROC} (AIU_WORLD_SIZE overridden for this run)"
            else
                # SPYRE_DEVICES not set: require AIU_WORLD_SIZE.
                if [[ -z "${AIU_WORLD_SIZE:-}" ]]; then
                    echo "Error: neither SPYRE_DEVICES nor AIU_WORLD_SIZE is set" >&2
                    exit 1
                fi
                _NPROC="${AIU_WORLD_SIZE}"
                _AIU_WORLD_SIZE_ORIG="${AIU_WORLD_SIZE}"
                echo "[torch_oot_device_tests_run] AIU_WORLD_SIZE='${AIU_WORLD_SIZE}' -> nproc=${_NPROC}"
            fi
            echo "[torch_oot_device_tests_run] Running distributed test with torchrun (nproc=$_NPROC)"

            # Set environment variables for split_output.sh
            export _LOGDIR=/tmp/pytest-torch-spyre-dist
            export _SHOW_PROGRESS=1

            # Create log directory
            mkdir -p "${_LOGDIR}"

            # Run with split_output.sh wrapper.
            #
            # torchrun's elastic agent can keep running for a while AFTER every
            # rank's pytest worker has already exited (rendezvous / c10d store
            # teardown), emitting no stdout during that window. The run-test
            # harness stall-watcher only sees "no new output" and, on a suite
            # that has actually finished (e.g. "13 passed"), kills the whole
            # process group at STALL_TIMEOUT_SECS and reports a spurious
            # exit 147 for a run that passed. Bound the agent so a lingering
            # teardown is reaped in seconds instead of stalling for minutes.
            #
            # The optional _tmo prefix is the signal-retry path's own tighter
            # bound (empty on a normal run); the two nest and the inner one
            # here bounds teardown for every distributed run.
            #
            # The limit only guards the POST-completion teardown: it is set far
            # above any real distributed test runtime, and the harness
            # stall-watcher still guards genuine mid-test hangs, so this never
            # truncates a test that is doing work. timeout returns the child's
            # own exit code when the child exits first, so a passing run stays
            # passing; a real timeout surfaces as 124 (and --kill-after forces
            # SIGKILL if the agent ignores SIGTERM).
            _DIST_RUN_TIMEOUT="${TORCH_SPYRE_DIST_RUN_TIMEOUT:-30m}"
            _DIST_KILL_AFTER="${TORCH_SPYRE_DIST_KILL_AFTER:-30s}"
            # --foreground: without it, torchrun ends up outside the stall-watcher's killable process group (see serial `timeout` call below).
            _run_cmd "${_tmo[@]+"${_tmo[@]}"}" timeout --foreground --kill-after="${_DIST_KILL_AFTER}" "${_DIST_RUN_TIMEOUT}" \
                torchrun --nproc-per-node "$_NPROC" --no-python bash "${_dir}/split_output.sh" python3 -u -m pytest "$_base" "${_args[@]}"

            # split_output.sh tees only rank 0 to stdout, so on failure the
            # non-zero ranks' output is the only record of the root cause --
            # torchrun reports their exit code but not why (e.g. a card that
            # failed to open). Emit them before the directory is removed.
            if [[ "$(cat "$_exit_tmp" 2>/dev/null || echo 1)" != "0" ]]; then
                for _rank_log in "${_LOGDIR}"/output-at-rank-*.txt; do
                    [[ -f "$_rank_log" ]] || continue
                    [[ "$_rank_log" == *output-at-rank-0.txt ]] && continue
                    echo "===== BEGIN $(basename "$_rank_log") ====="
                    cat "$_rank_log"
                    echo "===== END $(basename "$_rank_log") ====="
                done
            fi

            # Clean up log directory
            rm -rf "${_LOGDIR}"

            # Restore AIU_WORLD_SIZE to its original value now that torchrun has exited.
            # If it was unset before we overrode it, unset it again.
            if [[ -z "$_AIU_WORLD_SIZE_ORIG" ]]; then
                unset AIU_WORLD_SIZE
            else
                export AIU_WORLD_SIZE="$_AIU_WORLD_SIZE_ORIG"
            fi
        else
            echo "[torch_oot_device_tests_run] Running serial test"
            # Regular pytest for non-distributed tests.
            #
            # Wall-clock cap. The harness stall-watcher only fires after N seconds
            # of NO output, so a suite wedged while still emitting -- or stuck
            # before pytest prints anything -- runs to GitHub's 6h job timeout and
            # blocks the merge queue on an otherwise-green run. Set far above any
            # real suite runtime, so a healthy run is never truncated; timeout
            # passes the child's own exit code through when it exits first.
            _SERIAL_RUN_TIMEOUT="${TORCH_SPYRE_SERIAL_RUN_TIMEOUT:-60m}"
            _SERIAL_KILL_AFTER="${TORCH_SPYRE_SERIAL_KILL_AFTER:-30s}"
            _serial_tmo=()
            if [[ -n "$_SERIAL_RUN_TIMEOUT" ]] && command -v timeout >/dev/null 2>&1; then
                # --foreground: without it, `timeout` reparents pytest into a new pgid the stall-watcher's -pgid kill can't reach, leaking the VFIO fd.
                _serial_tmo=(timeout --foreground --kill-after="$_SERIAL_KILL_AFTER" "$_SERIAL_RUN_TIMEOUT")
            fi
            _run_cmd "${_tmo[@]+"${_tmo[@]}"}" "${_serial_tmo[@]+"${_serial_tmo[@]}"}" python3 -m pytest "$_base" "${_args[@]}"
        fi
    ) || true
}

# ---------------------------------------------------------------------------
# _run_xdist_fallback <run_dir> <run_basename> <original_file>
#                     <exit_tmp> <shard_xml> [pytest_args...]
#
# Called when a file-level pytest run exits with a signal (exit >= 128, most
# commonly SIGSEGV or exit 255 from a C-level abort).
#
# Re-runs the same file under pytest-xdist with one worker subprocess
# (_XDIST_ISOLATION_ARGS -- not -n1, see there).
# xdist spawns each test in a worker process; when a worker crashes the
# xdist controller catches the worker death, marks that test as ERROR, and
# continues with the remaining tests
#
#   The process that segfaults during test execution is often the same Python
#   interpreter that would run --collect-only, so collection itself crashes
#   and yields zero IDs.  xdist's forking model sidesteps this entirely.
#
# Arguments:
#   $1  run_dir       -- directory to cd into for pytest
#   $2  run_basename  -- pytest target (wrapper or original filename)
#   $3  original_file -- original source path (logging only)
#   $4  exit_tmp      -- temp file path for exit code (reused from caller)
#   $5  shard_xml     -- destination XML path (empty if no --junit-xml)
#   $6  suite_label   -- YAML label for per-suite accumulation (may be "")
#   rest              -- extra pytest args (already stripped of --junit-xml)
#
# Side-effects:
#   - Updates global OVERALL_EXIT.
#   - Injects XML tags into shard_xml when present.
#   - Accumulates per-suite counts into _SUITE_LABELS/_SUITE_COUNTS.
# ---------------------------------------------------------------------------
_run_xdist_fallback() {
    local _dir="$1" _base="$2" _orig="$3" _exit_tmp="$4" _shard_xml="$5" _suite_lbl="$6"
    shift 6
    local _extra=("$@")

    export SPYRE_TEST_FILE="${_dir}/${_base}"
    export OOT_TEST_FILE="${_dir}/${_base}"

    echo ""
    echo "[torch_oot_device_tests_run] *** SIGNAL EXIT — retrying under xdist (one worker, crash isolation) ***"
    echo "[torch_oot_device_tests_run]     File: $_orig"
    echo "[torch_oot_device_tests_run]     Each test runs in its own worker; crashes are contained."
    echo ""

    # Check pytest-xdist is available before proceeding.
    if ! python3 -m pytest --co -q --no-header -p xdist /dev/null &>/dev/null 2>&1; then
        if ! python3 -c "import xdist" 2>/dev/null; then
            echo "[torch_oot_device_tests_run] WARNING: pytest-xdist not installed — cannot use the xdist fallback." >&2
            echo "[torch_oot_device_tests_run]          Install with: pip install pytest-xdist" >&2
            echo "[torch_oot_device_tests_run]          Skipping remaining tests in: $_orig" >&2
            [[ $OVERALL_EXIT -eq 0 ]] && OVERALL_EXIT=1
            _FILE_SUMMARY_LABELS+=("$(basename "$_orig") [signal/no-xdist]")
            _FILE_SUMMARY_STATUS+=("SIGNAL")
            _FILE_SUMMARY_COUNTS+=("0 0 0 0 0 0 0")
            return
        fi
    fi

    local _xdist_args=("${_XDIST_ISOLATION_ARGS[@]}" "${_extra[@]+"${_extra[@]}"}")
    [[ -n "$_shard_xml" ]] && _xdist_args+=("--junit-xml=${_shard_xml}")

    # This retry re-runs on the SAME device that just killed pytest with a signal.
    # When the cause is a wedged AIU card (VFIO/RAS stall) rather than a software
    # crash, the re-run blocks on the device forever: no output, and on CI the
    # /dev/vfio card stays locked for the whole outer job cap. Bound it so a dead
    # card costs one shard instead of the pool. Override via OOT_FALLBACK_TIMEOUT
    # (0 or "" disables); SIGKILL because a VFIO-blocked process ignores SIGTERM.
    local _fb_timeout="${OOT_FALLBACK_TIMEOUT-15m}"
    local _xdist_out_tmp="/tmp/_spyre_xdist_out_${$}_$$.tmp"
    if [[ -n "$_fb_timeout" && "$_fb_timeout" != "0" ]] && command -v timeout >/dev/null 2>&1; then
        echo "[torch_oot_device_tests_run]     Retry bounded to ${_fb_timeout} (wedged-device guard)."
        # --foreground: this prefix wraps the calls above, so it needs the same fix or it reintroduces the escape one level up.
        _OOT_TIMEOUT_PREFIX=("env" "${_XDIST_CONTROLLER_ENV[@]}" "timeout" "--foreground" "--signal=KILL" "$_fb_timeout")
    else
        _OOT_TIMEOUT_PREFIX=("env" "${_XDIST_CONTROLLER_ENV[@]}")
    fi
    _run_pytest_isolated "$_dir" "$_base" "$_exit_tmp" "$_xdist_out_tmp" "${_xdist_args[@]}"
    _OOT_TIMEOUT_PREFIX=()

    local _xexit=139
    if [[ -f "$_exit_tmp" ]]; then
        _xexit=$(< "$_exit_tmp")
        rm -f "$_exit_tmp"
    else
        echo "[torch_oot_device_tests_run] WARNING: xdist fallback subshell exited abnormally for $_orig" >&2
    fi

    # Track per-file results and collect failed test names from xdist run.
    _xdist_display="$(basename "$_orig")"
    # Set when pytest printed a real summary accounting for tests, none of them bad.
    local _xdist_ran_clean=0
    if [[ -f "$_xdist_out_tmp" ]]; then
        read -r _sp _sf _se _ss _sxf _sxp _st <<< "$(_parse_pytest_summary_line "$_xdist_out_tmp")"
        if [[ ${_sf:-0} -eq 0 && ${_se:-0} -eq 0 \
              && $(( ${_sp:-0} + ${_ss:-0} + ${_sxf:-0} + ${_sxp:-0} )) -gt 0 ]]; then
            _xdist_ran_clean=1
        fi
        # Accumulate per-suite counts (multi-config).
        if [[ ${#YAML_CONFIGS[@]} -ge 2 && -n "$_suite_lbl" ]]; then
            _add_suite_counts "$_suite_lbl" "${_sp:-0}" "${_sf:-0}" "${_se:-0}" "${_ss:-0}" "${_sxf:-0}" "${_sxp:-0}" "${_st:-0}"
        fi
        # Record per-file result for end-of-run summary.
        case $_xexit in
            0) _xfstatus="PASS" ;;
            1) _xfstatus="FAIL" ;;
            5) _xfstatus="NOTEST" ;;
            # KILLED: ran to completion, then killed. SIGNAL: died with results incomplete.
            *) if [[ $_xdist_ran_clean -eq 1 ]]; then _xfstatus="KILLED"; else _xfstatus="SIGNAL"; fi ;;
        esac
        _FILE_SUMMARY_LABELS+=("${_xdist_display} [xdist]")
        _FILE_SUMMARY_STATUS+=("$_xfstatus")
        _FILE_SUMMARY_COUNTS+=("${_sp:-0} ${_sf:-0} ${_se:-0} ${_ss:-0} ${_sxf:-0} ${_sxp:-0} ${_st:-0}")
        # Collect failed test names.
        while IFS= read -r _fn; do
            [[ -n "$_fn" ]] && _ALL_FAILED_TESTS+=("$_fn")
        done < <(_extract_failed_tests "$_xdist_out_tmp")
    else
        _FILE_SUMMARY_LABELS+=("${_xdist_display} [signal]")
        _FILE_SUMMARY_STATUS+=("SIGNAL")
        _FILE_SUMMARY_COUNTS+=("0 0 0 0 0 0 0")
    fi
    rm -f "$_xdist_out_tmp"

    # Propagate test failures from the xdist fallback run. As above, in
    # --mode=validate a test-failure exit (1) is recorded in the summary but
    # does not fail the script; other non-zero exits are unaffected by mode.
    if [[ $_xexit -eq 1 ]]; then
        if [[ "$_MODE" != "validate" ]]; then
            [[ $OVERALL_EXIT -eq 0 ]] && OVERALL_EXIT=1
        fi
    elif [[ $_xexit -ne 0 && $_xexit -ne 5 ]]; then
        if [[ $_xdist_ran_clean -eq 1 ]]; then
            # Killed only after every collected test was accounted for, so the results stand.
            echo "[torch_oot_device_tests_run] WARNING: xdist run for ${_xdist_display} was killed (exit $_xexit) AFTER pytest reported a clean summary (${_sp:-0} passed, ${_ss:-0} skipped, 0 failed, 0 error) — not counting it as a test failure." >&2
            echo "[torch_oot_device_tests_run]          The shard stays marked 'signal' in the XML; chase the kill itself (teardown OOM, harness timeout) separately." >&2
        else
            OVERALL_EXIT=$_xexit
        fi
    fi

    # Inject XML tags into the shard produced by the xdist run, and mark it a retry: the
    # re-run overwrote the first attempt's XML.
    if [[ -n "$_shard_xml" && -f "$_shard_xml" ]]; then
        python3 -c "$_XML_INJECT_PY" "$_shard_xml" "$YAML_CONFIG" || true
        python3 "${_SCRIPT_DIR}/../../extensions/clickhouse-ingest/spyre_clickhouse_ingest/mark_retried.py" signal "$_shard_xml" || true
    fi
}

# ---------------------------------------------------------------------------
# _detect_spyre_card_count
#
# Returns the number of physical Spyre cards visible to this process.
#
# Detection order (first non-zero result gets the priority):
#   1. PCIDEVICE_IBM_COM_AIU_PF: contains a comma-separated list of PCI bus IDs per card.
#      Card count = number of commas + 1.
#   2. torch.spyre.device_count(): runtime query via the flex driver.
#      Inherits AIU_WORLD_SIZE / SPYRE_DEVICES from the environment as-is.
#      flex::getNumDevices() (see spyre_device_enum.cpp) already narrows its
#      count to those vars when either is set, so if the caller has
#      restricted visible devices that restriction is naturally honoured
#      here. Clearing them before the probe (as this used to do) would let
#      --parallel spread tests across cards the caller never authorized for
#      this run.
#   3. Returns 0 (no device) before probing when PCIDEVICE_IBM_COM_AIU_PF is
#      unset and /dev/vfio holds no device node besides "vfio": nothing for
#      the probe to count, and running it would emit a RAS line the
#      hw-diagnostics ingest records as a device fault.
#   4. Falls back to 1 (serial) when devices exist but the probe fails. The 1
#      is a parallelism lane count (run serially), not a claim a card exists.
#      The probe's stderr is echoed so a real enumeration failure stays
#      diagnosable.
#
# ---------------------------------------------------------------------------
_detect_spyre_card_count() {
    # PCIDEVICE_IBM_COM_AIU_PF
    if [[ -n "${PCIDEVICE_IBM_COM_AIU_PF:-}" ]]; then
        local _ids="${PCIDEVICE_IBM_COM_AIU_PF//[^,]/}"   # keep only commas
        echo $(( ${#_ids} + 1 ))
        return
    fi

    # No DRA allocation and nothing under /dev/vfio but the vfio node itself:
    # cardless runner. Return 0 without probing; a probe here emits a RAS line
    # the hw-diagnostics ingest records as a device fault.
    local _vfio_dev
    _vfio_dev=$(ls /dev/vfio 2>/dev/null | grep -vx vfio || true)
    if [[ -z "${_vfio_dev}" ]]; then
        echo 0
        return
    fi

    local _count _probe_err
    _probe_err="/tmp/_spyre_card_probe_err_${$}.tmp"
    _count=$(
        python3 -c "
import sys
import torch
try:
    print(torch.spyre.device_count())
except Exception as e:
    print(e, file=sys.stderr)
    print(0)
" 2>"$_probe_err"
    ) || true
    if [[ "$_count" =~ ^[0-9]+$ && "$_count" -gt 0 ]]; then
        rm -f "$_probe_err"
        echo "$_count"
        return
    fi

    if [[ -s "$_probe_err" ]]; then
        echo "[torch_oot_device_tests_run] WARNING: Spyre card-count probe failed -- falling back to serial execution. Error was:" >&2
        sed 's/^/[torch_oot_device_tests_run]     /' "$_probe_err" >&2
    fi
    rm -f "$_probe_err"

    echo 1
}

# Sets the caller's _probe_slot to a card slot in [0, $1) not held by a running probe, waiting if all are busy.
_claim_probe_slot() {
    local _n="$1" _s _pid _running
    while :; do
        _running=" $(jobs -rp | tr '\n' ' ') "
        for (( _s=0; _s<_n; _s++ )); do
            _pid="${_probe_slot_pids[$_s]:-}"
            if [[ -z "$_pid" || "$_running" != *" $_pid "* ]]; then
                _probe_slot=$_s
                return
            fi
        done
        wait -n 2>/dev/null || true
    done
}

# ---------------------------------------------------------------------------
# _run_parallel_across_cards
#
# Collects every test node ID from ALL resolved files, distributes them
# round-robin across N Spyre cards, and runs each card's slice in a
# background subshell with SPYRE_DEVICES=<physical_device_id> -- the actual
# device index (e.g. from an already-set SPYRE_DEVICES list such as
# "1,5,7"), not the 0..N-1 round-robin slot.
#
# Splitting at the test-ID level (not the file level) is essential: when
# multiple configs share a single test file (e.g. all inductor shard configs
# point to test_inductor_ops.py), merging reduces RUN_FILES to one entry.
# File-level round-robin would assign everything to card 0.  Test-level
# round-robin splits individual test cases across cards regardless of how
# many files there are.
#
# Collection uses `pytest --collect-only -q` run from the file's directory
# so conftest.py and SPYRE_TEST_FILE / OOT_TEST_FILE are set up identically
# to a real run.
# Collection opens a card (upstream conftest seeds the RNG), so each concurrent probe gets its own card (#5150).
#
# Globals read:   RUN_FILES TEST_FILES _EXTRA_NO_XML _FINAL_XML_PATH
#                 YAML_CONFIG _XML_INJECT_PY
# Globals written: _XML_SHARDS OVERALL_EXIT
# ---------------------------------------------------------------------------
_run_parallel_across_cards() {
    local _n_cards="$1"
    # The caller now passes only the RUN_FILES indices eligible for round-robin (distributed tests are excluded, see below).
    shift
    local -a _target_idx=("$@")
    # An empty target set (e.g. a distributed-only invocation) means there is nothing to parallelize.
    if [[ ${#_target_idx[@]} -eq 0 ]]; then
        echo "[torch_oot_device_tests_run_parallel] No non-distributed files to parallelize -- skipping."
        return
    fi

    echo ""
    echo "[torch_oot_device_tests_run_parallel] --parallel: collecting test IDs from ${#_target_idx[@]} file(s) to distribute across ${_n_cards} card(s)..."

    # Timestamp the collection phase so its cost is visible in the run log.
    # Collection re-imports torch + each OOT wrapper per file, so this phase
    # can dominate --parallel wall-clock; the elapsed line lets a pod run
    # confirm the fan-out speedup empirically. SECONDS is a bash builtin
    # (seconds since shell start) — no external `date` dependency.
    local _collect_start=$SECONDS

    # -----------------------------------------------------------------------
    # Card-slot -> physical SPYRE_DEVICES index mapping.
    #
    # _n_cards is a count (e.g. 3), not a list of physical device indices.
    # When the caller restricted visible devices with SPYRE_DEVICES (e.g.
    # "1,5,7"), device_count() already narrows the detected count to match,
    # but the physical indices are NOT 0..N-1 -- they are exactly the values
    # listed. Each per-card subshell must export its real index, not its
    # position in the round-robin loop, or it ends up targeting cards the
    # caller never listed (e.g. card 0 when only 1,5,7 were authorized).
    # -----------------------------------------------------------------------
    local -a _CARD_DEVICE_IDS=()
    local _k
    if [[ -n "${SPYRE_DEVICES:-}" ]]; then
        IFS=',' read -r -a _CARD_DEVICE_IDS <<< "${SPYRE_DEVICES}"
    fi
    if [[ "${#_CARD_DEVICE_IDS[@]}" -ne "$_n_cards" ]]; then
        # No restriction (or a mismatched one) -- fall back to the natural
        # 0..N-1 physical indexing.
        _CARD_DEVICE_IDS=()
        for (( _k=0; _k<_n_cards; _k++ )); do
            _CARD_DEVICE_IDS+=("$_k")
        done
    fi

    # -----------------------------------------------------------------------
    # Step 1: collect all test node IDs across every resolved file.
    #
    # Output of `pytest --collect-only -q` looks like:
    #   TestOpsPRIVATEUSE1::test_add_spyre_float16
    #   TestOpsPRIVATEUSE1::test_bmm_spyre_float16
    #   ...
    #   <N> tests collected
    #
    # We keep only lines that contain "::" (node IDs), discarding the
    # summary line and any warnings.
    #
    # Per-file collection sets SPYRE_TEST_FILE so the OOT framework can identify the config.
    #
    # The per-file `--collect-only` probes
    # are fanned out as background jobs (bounded to _n_cards concurrent) and
    # each writes its raw node IDs to a per-file temp file. Running them
    # serially and foreground here was the dominant cost of --parallel (every
    # OOT wrapper re-imports torch + re-execs the module + regenerates the
    # full device-type variant matrix), so parallelising the probes removes
    # that serial bottleneck. The results are then read back in file order so
    # _all_node_ids / _all_node_file_idx ordering is identical to the serial
    # collection this replaces.
    # -----------------------------------------------------------------------
    # _all_node_ids: parallel arrays — node_id, file_idx (into RUN_FILES)
    local -a _all_node_ids=()
    local -a _all_node_file_idx=()

    # Build the -m probe args once (identical for every file, same as serial path).
    local -a _collect_args=()
    local _has_m=0
    for _a in "${_EXTRA_NO_XML[@]+"${_EXTRA_NO_XML[@]}"}"; do
        [[ "$_a" == "-m" ]] && { _has_m=1; break; }
    done
    if [[ $_has_m -eq 1 ]]; then
        local _take_next=0
        for _a in "${_EXTRA_NO_XML[@]+"${_EXTRA_NO_XML[@]}"}"; do
            if [[ $_take_next -eq 1 ]]; then
                _collect_args+=("$_a"); _take_next=0; continue
            fi
            [[ "$_a" == "-m" ]] && { _collect_args+=("$_a"); _take_next=1; }
        done
    fi

    # Fan out collection: one background probe per file, each pinned to a free card slot.
    local -a _probe_slot_pids=()
    local _probe_slot
    local -a _collect_out_files=()
    # Parallel array to _collect_out_files, indexed the same way, holding each probe's stderr path.
    local -a _collect_err_files=()
    # Parallel array holding each probe's own exit code, to catch a signal kill (e.g. OOM) even when stdout/stderr are both empty.
    local -a _collect_exit_files=()
    local -a _collect_pids=()
    # Only walk the non-distributed subset handed in by the caller, not every resolved file.
    for i in "${_target_idx[@]}"; do
        local _rf="${RUN_FILES[$i]}"
        local _rd _rb
        _rd="$(dirname "$_rf")"
        _rb="$(basename "$_rf")"
        local _cout="/tmp/_spyre_collect_ids_${$}_${i}.tmp"
        # Assigned by RUN_FILES index, not appended -- _target_idx can skip values (distributed files excluded), so a plain += would misalign once any index is missing.
        _collect_out_files[$i]="$_cout"
        # Captured instead of discarded, so a probe that collects nothing can say why.
        local _cerr="/tmp/_spyre_collect_err_${$}_${i}.tmp"
        _collect_err_files[$i]="$_cerr"
        # Same index-alignment reasoning as _collect_out_files above.
        local _cexit="/tmp/_spyre_collect_exit_${$}_${i}.tmp"
        _collect_exit_files[$i]="$_cexit"

        echo "[torch_oot_device_tests_run]   collecting: $(basename "${TEST_FILES[$i]}")"

        # Blocks until a card slot is free -- this is also the concurrency throttle.
        _claim_probe_slot "$_n_cards"
        (
            # A 0-match --collect-only (or a killed probe) is expected/handled below, not a script-ending error.
            set +euo pipefail
            export SPYRE_TEST_FILE="$_rf"
            export OOT_TEST_FILE="$_rf"
            export SPYRE_DEVICES="${_CARD_DEVICE_IDS[$_probe_slot]}"
            # One Inductor cache dir per slot (per-file dirs were measurably slower: cold cache each probe).
            _probe_base_cache="${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor_${USER:-$(id -un)}}"
            export TORCHINDUCTOR_CACHE_DIR="${_probe_base_cache}__collect_slot${_probe_slot}"
            cd "$_rd" && python3 -m pytest "$_rb" \
                "${_collect_args[@]+"${_collect_args[@]}"}" \
                --collect-only -q --no-header 2>"$_cerr" \
            | grep '\.py::' > "$_cout"
            # python3's own exit code (PIPESTATUS[0], not grep's), so a signal kill shows up even with empty stdout/stderr.
            echo "${PIPESTATUS[0]}" > "$_cexit"
        ) &
        _collect_pids+=($!)
        _probe_slot_pids[$_probe_slot]=$!
    done

    # Wait for any remaining probes to finish before reading their output.
    for _cpid in "${_collect_pids[@]+"${_collect_pids[@]}"}"; do
        wait "$_cpid" 2>/dev/null || true
    done

    # Read back each probe's output and figure out which files need a retry (signal-killed
    # or interrupted -- exit >=128 or exit 2, with empty stdout/stderr, same as before).
    declare -A _raw_ids_map=()
    declare -A _err_file_map=()
    local -a _retry_idx=()
    for i in "${_target_idx[@]}"; do
        local _cout="${_collect_out_files[$i]}"
        local _cerr="${_collect_err_files[$i]}"
        local _cexit="${_collect_exit_files[$i]}"

        local _raw_ids=""
        [[ -f "$_cout" ]] && _raw_ids="$(< "$_cout")"
        rm -f "$_cout"
        _raw_ids_map[$i]="$_raw_ids"
        _err_file_map[$i]="$_cerr"

        if [[ -z "$_raw_ids" && ! -s "$_cerr" ]]; then
            local _pexit=""
            [[ -f "$_cexit" ]] && _pexit="$(< "$_cexit")"
            if [[ "$_pexit" =~ ^[0-9]+$ && ( "$_pexit" -ge 128 || "$_pexit" -eq 2 ) ]]; then
                _retry_idx+=("$i")
                # Keep _collect_exit_files[$i] pointing at the triggering exit file
                # so the retry log message can report the exact exit code.
                _collect_exit_files[$i]="$_cexit"
            fi
        fi
    done

    # Retry every still-failing candidate concurrently (with progressively lower concurrency
    # to reduce memory/import pressure after the first failure), for up to _MAX_RETRY_ROUNDS
    # rounds.  Worker limit per round:
    #   round 1  -> _n_cards  (full concurrency; preserves throughput on the first retry)
    #   round 2  -> ceil(_n_cards / 2)  (half slots)
    #   round 3+ -> 1  (serial; maximally safe for repeated signal-kill candidates)
    # The candidate set only shrinks between rounds (a file drops out as soon as it succeeds
    # or reports a real error), so later rounds cost less than the first, not more.
    local _MAX_RETRY_ROUNDS=5
    local _retry_round=0
    # Declared once outside the loop; reset with plain =() each round inside.
    # declare -A inside a loop re-initialises (wipes) the array on every iteration
    # because declare is function-scoped in bash -- the fold loop would always read
    # empty paths from round N+1 onwards, making every retry round after the first
    # a silent no-op.
    declare -A _retry_out_files=()
    declare -A _retry_err_files=()
    declare -A _retry_exit_files=()
    while [[ ${#_retry_idx[@]} -gt 0 && $_retry_round -lt $_MAX_RETRY_ROUNDS ]]; do
        _retry_round=$(( _retry_round + 1 ))
        # Derive per-round worker limit: full -> half -> serial.
        local _retry_workers
        if   [[ $_retry_round -eq 1 ]]; then
            _retry_workers=$_n_cards
        elif [[ $_retry_round -eq 2 ]]; then
            _retry_workers=$(( (_n_cards + 1) / 2 ))
        else
            _retry_workers=1
        fi
        echo "[torch_oot_device_tests_run_parallel]   retry round ${_retry_round}/${_MAX_RETRY_ROUNDS}: ${#_retry_idx[@]} candidate(s), workers=${_retry_workers}" >&2
        _retry_out_files=()
        _retry_err_files=()
        _retry_exit_files=()
        local -a _retry_pids=()
        for i in "${_retry_idx[@]}"; do
            local _pexit_prev=""
            local _cexit_prev="${_collect_exit_files[$i]}"
            [[ -f "$_cexit_prev" ]] && _pexit_prev="$(< "$_cexit_prev")"
            echo "[torch_oot_device_tests_run_serial]   $(basename "${TEST_FILES[$i]}") collect-only was signal-killed or interrupted (exit ${_pexit_prev:-unknown}) -- retrying (round ${_retry_round})." >&2
            local _rf2="${RUN_FILES[$i]}"
            local _rout="/tmp/_spyre_collect_retry_ids_${$}_${i}.tmp"
            local _rerr="/tmp/_spyre_collect_retry_err_${$}_${i}.tmp"
            local _rexit="/tmp/_spyre_collect_retry_exit_${$}_${i}.tmp"
            _retry_out_files[$i]="$_rout"
            _retry_err_files[$i]="$_rerr"
            _retry_exit_files[$i]="$_rexit"
            # Same card pinning as the first pass, capped at this round's worker limit.
            _claim_probe_slot "$_retry_workers"
            (
                set +euo pipefail
                export SPYRE_TEST_FILE="$_rf2"
                export OOT_TEST_FILE="$_rf2"
                export SPYRE_DEVICES="${_CARD_DEVICE_IDS[$_probe_slot]}"
                # A dedicated cache dir for the retry too, so it can't collide with whatever else is still running.
                export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor_${USER:-$(id -un)}}__retry_${i}"
                cd "$(dirname "$_rf2")" && python3 -m pytest "$(basename "$_rf2")" \
                    "${_collect_args[@]+"${_collect_args[@]}"}" \
                    --collect-only -q --no-header 2>"$_rerr" \
                | grep '\.py::' > "$_rout"
                echo "${PIPESTATUS[0]}" > "$_rexit"
            ) &
            _retry_pids+=($!)
            _probe_slot_pids[$_probe_slot]=$!
        done
        for _rpid in "${_retry_pids[@]+"${_retry_pids[@]}"}"; do
            wait "$_rpid" 2>/dev/null || true
        done

        # Fold this round's results back in; anything still empty (stdout AND stderr) carries
        # over into the next round's candidate set instead of a separate serial fallback.
        local -a _next_retry_idx=()
        for i in "${_retry_idx[@]}"; do
            local _rout="${_retry_out_files[$i]}"
            local _rerr="${_retry_err_files[$i]}"
            local _rexit="${_retry_exit_files[$i]}"
            local _raw_ids=""
            [[ -f "$_rout" ]] && _raw_ids="$(< "$_rout")"
            rm -f "$_rout"
            if [[ -n "$_raw_ids" ]]; then
                echo "[torch_oot_device_tests_run_serial]   retry succeeded for $(basename "${TEST_FILES[$i]}") (round ${_retry_round})." >&2
                _raw_ids_map[$i]="$_raw_ids"
                rm -f "$_rerr" "$_rexit"
            elif [[ -s "$_rerr" ]]; then
                # The retry's own stderr is more relevant than the original (empty) one if it failed for a different reason.
                _err_file_map[$i]="$_rerr"
                # Update to this round's exit code so the finalize block reflects the last attempt, not round 0.
                rm -f "${_collect_exit_files[$i]}"
                _collect_exit_files[$i]="$_rexit"
            else
                # Still failing: carry over, updating exit code to this round's value.
                _next_retry_idx+=("$i")
                rm -f "$_rerr"
                rm -f "${_collect_exit_files[$i]}"
                _collect_exit_files[$i]="$_rexit"
            fi
        done
        _retry_idx=("${_next_retry_idx[@]+"${_next_retry_idx[@]}"}")
    done

    # Finalize in file order, preserving the exact ordering the original serial loop produced.
    for i in "${_target_idx[@]}"; do
        local _of="${TEST_FILES[$i]}"
        local _raw_ids="${_raw_ids_map[$i]}"
        local _cerr="${_err_file_map[$i]}"
        local _cexit="${_collect_exit_files[$i]}"

        if [[ -z "$_raw_ids" ]]; then
            echo "[torch_oot_device_tests_run_serial]   WARNING: no test IDs collected from $(basename "$_of") -- it will be skipped in parallel mode." >&2
            # The probe's own stderr is the only record of why -- print it here instead of losing it.
            if [[ -s "$_cerr" ]]; then
                echo "[torch_oot_device_tests_run_serial]   ----- collect-only stderr for $(basename "$_of") -----" >&2
                sed 's/^/[torch_oot_device_tests_run_serial]   /' "$_cerr" >&2
                echo "[torch_oot_device_tests_run_serial]   ----- end stderr -----" >&2
            else
                # Empty stdout AND empty stderr means the probe never got to print anything -- almost
                # always a signal kill (SIGKILL/OOM being the common case), not a catchable Python error.
                local _pexit=""
                [[ -f "$_cexit" ]] && _pexit="$(< "$_cexit")"
                if [[ "$_pexit" =~ ^[0-9]+$ && "$_pexit" -ge 128 ]]; then
                    echo "[torch_oot_device_tests_run_serial]   collect-only produced no stderr either -- python3 exited with code ${_pexit} (signal $(( _pexit - 128 )), likely OOM-killed if that's SIGKILL/9)." >&2
                elif [[ "$_pexit" == "2" ]]; then
                    echo "[torch_oot_device_tests_run_serial]   collect-only produced no stderr either -- python3 exit code: 2 (pytest: collection interrupted, e.g. an import/collection error), even after ${_MAX_RETRY_ROUNDS} retry round(s)." >&2
                else
                    echo "[torch_oot_device_tests_run_serial]   collect-only produced no stderr either -- python3 exit code: ${_pexit:-unknown}." >&2
                fi
            fi
            rm -f "$_cerr" "$_cexit"
            continue
        fi
        rm -f "$_cerr" "$_cexit"

        while IFS= read -r _id; do
            [[ -z "$_id" ]] && continue
            # Strip any leading directory path from the file component so IDs
            # are always in the form  basename.py::Class::method.
            # pytest --collect-only outputs paths relative to rootdir (set by
            # pyproject.toml), not relative to cwd, e.g.:
            #   tests/inductor/test_inductor_ops__oot_wrapper.py::Class::method
            # We run pytest from run_dir so we need just:
            #   test_inductor_ops__oot_wrapper.py::Class::method
            local _file_part _rest
            _file_part="${_id%%::*}"          # everything before first ::
            _rest="${_id#*::}"                # everything after first ::
            _file_part="${_file_part##*/}"    # strip directory — keep basename
            _id="${_file_part}::${_rest}"
            _all_node_ids+=("$_id")
            _all_node_file_idx+=("$i")
        done <<< "$_raw_ids"
    done

    local _collect_elapsed=$(( SECONDS - _collect_start ))
    # Report against the actual candidate set rather than every resolved file, now that distributed files are routed elsewhere.
    echo "[torch_oot_device_tests_run_parallel] Collection phase completed in ${_collect_elapsed}s (${#_target_idx[@]} file(s), up to ${_n_cards} concurrent probe(s))."

    local _total="${#_all_node_ids[@]}"
    if [[ $_total -eq 0 ]]; then
        echo "[torch_oot_device_tests_run_warning] WARNING: no test IDs collected across all files -- nothing to run." >&2
        return
    fi

    echo "[torch_oot_device_tests_run]   total test IDs collected: ${_total}"
    _PARALLEL_COLLECTED=$_total
    echo ""

    # -----------------------------------------------------------------------
    # Step 2: distribute node IDs round-robin across cards.
    #
    # Each card gets a temp file listing its assigned node IDs, one per line,
    # prefixed by the file index so the subshell knows which RUN_FILES entry
    # to reference (for run_dir, SPYRE_TEST_FILE, shard XML naming, etc.).
    # Format per line:  <file_idx>:<node_id>
    # -----------------------------------------------------------------------
    local -a _card_id_files=()
    for (( _k=0; _k<_n_cards; _k++ )); do
        local _f="/tmp/_spyre_card_ids_${$}_${_k}.tmp"
        : > "$_f"
        _card_id_files+=("$_f")
    done

    for (( j=0; j<_total; j++ )); do
        _k=$(( j % _n_cards ))
        echo "${_all_node_file_idx[$j]}:${_all_node_ids[$j]}" >> "${_card_id_files[$_k]}"
    done

    # Print the assignment summary (card -> physical index from _CARD_DEVICE_IDS above).
    for (( _k=0; _k<_n_cards; _k++ )); do
        local _cnt
        _cnt=$(wc -l < "${_card_id_files[$_k]}" 2>/dev/null || echo 0)
        _cnt="${_cnt// /}"   # trim whitespace
        echo "[torch_oot_device_tests_run_parallel_info]   card ${_k} (SPYRE_DEVICES=${_CARD_DEVICE_IDS[$_k]}): ${_cnt} test(s)"
    done
    echo ""

    # -----------------------------------------------------------------------
    # Step 3: launch one background subshell per card.
    #
    # Each subshell groups its assigned node IDs by file index, then runs one
    # pytest invocation per file (passing only that card's node IDs as
    # positional args).
    # -----------------------------------------------------------------------
    local -a _card_pids=()
    local -a _card_exit_files=()
    local -a _card_shard_list_files=()
    local -a _card_counts_files=()
    local -a _card_summary_files=()

    for (( _k=0; _k<_n_cards; _k++ )); do
        local _card_exit_tmp="/tmp/_spyre_card_exit_${$}_${_k}.tmp"
        local _card_shard_list="/tmp/_spyre_card_shards_${$}_${_k}.tmp"
        local _card_counts_file="/tmp/_spyre_card_counts_${$}_${_k}.tmp"
        local _card_summary_file="/tmp/_spyre_card_summary_${$}_${_k}.tmp"
        _card_exit_files+=("$_card_exit_tmp")
        _card_shard_list_files+=("$_card_shard_list")
        _card_counts_files+=("$_card_counts_file")
        _card_summary_files+=("$_card_summary_file")
        : > "$_card_shard_list"
        : > "$_card_counts_file"
        : > "$_card_summary_file"

        local _subshell_card="$_k"
        local _subshell_device_id="${_CARD_DEVICE_IDS[$_k]}"
        local _subshell_id_file="${_card_id_files[$_k]}"
        local _subshell_exit_tmp="$_card_exit_tmp"
        local _subshell_shard_list="$_card_shard_list"
        local _subshell_counts_file="$_card_counts_file"
        local _subshell_summary_file="$_card_summary_file"

        (
            set +euo pipefail
            export SPYRE_DEVICES="${_subshell_device_id}"
            # Isolate the Inductor / FxGraph cache per card so that concurrent
            # shutil.rmtree() calls from FxGraphCache.clear() in different card
            # subshells do not race on the same /tmp/torchinductor_*/fxgraph/
            # directory (OSError ENOTEMPTY).
            _base_cache="${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor_${USER:-$(id -un)}}"
            export TORCHINDUCTOR_CACHE_DIR="${_base_cache}__card_${_subshell_card}"
            local _card_overall=0

            # Group the assigned lines by file index using an associative array.
            # Keys are file indices; values are newline-separated node IDs.
            declare -A _file_to_ids=()
            declare -a _file_order=()   # preserve first-seen order
            while IFS=: read -r _fidx _nid; do
                [[ -z "$_fidx" ]] && continue
                if [[ -z "${_file_to_ids[$_fidx]+set}" ]]; then
                    _file_order+=("$_fidx")
                    _file_to_ids[$_fidx]=""
                fi
                _file_to_ids[$_fidx]+="${_nid}"$'\n'
            done < "$_subshell_id_file"

            for _fidx in "${_file_order[@]}"; do
                local run_file="${RUN_FILES[$_fidx]}"
                local original_file="${TEST_FILES[$_fidx]}"
                local run_dir run_basename
                run_dir="$(dirname "$run_file")"
                run_basename="$(basename "$run_file")"

                # Convert the newline-separated ID block to an array.
                local -a _node_ids=()
                while IFS= read -r _nid; do
                    [[ -n "$_nid" ]] && _node_ids+=("$_nid")
                done <<< "${_file_to_ids[$_fidx]}"

                echo "========================================================================"
                echo "[torch_oot_device_tests_run] card ${_subshell_card} | SPYRE_DEVICES=${_subshell_device_id} | ${#_node_ids[@]} test(s)"
                if [[ "$run_file" != "$original_file" ]]; then
                    echo "[torch_oot_device_tests_run] Running (via OOT wrapper): $original_file"
                else
                    echo "[torch_oot_device_tests_run] Running: $run_file"
                fi
                echo "========================================================================"

                # Shard XML path — card+file namespaced.
                local _shard_xml=""
                if [[ -n "$_FINAL_XML_PATH" ]]; then
                    _shard_xml="${_FINAL_XML_PATH%.xml}__card_${_subshell_card}__shard_${_fidx}.xml"
                    echo "$_shard_xml" >> "$_subshell_shard_list"
                fi

                # Build pytest args: base args + node IDs as positional args.
                # Node IDs are passed as bare names (no file prefix) because
                # pytest is invoked from run_dir with run_basename as the target.
                local -a _file_args
                if [[ -n "$_shard_xml" ]]; then
                    _file_args=("${_EXTRA_NO_XML[@]+"${_EXTRA_NO_XML[@]}"}" "--junit-xml=${_shard_xml}")
                else
                    _file_args=("${_EXTRA_NO_XML[@]+"${_EXTRA_NO_XML[@]}"}")
                fi

                export SPYRE_TEST_FILE="$run_file"
                export OOT_TEST_FILE="$run_file"

                local _exit_tmp="/tmp/_spyre_pytest_exit_${$}_card${_subshell_card}_${_fidx}.tmp"

                # Run pytest with this card's node IDs appended after the file.
                # _run_pytest_isolated runs `python3 -m pytest <basename> <args...>`;
                # we append the node IDs as deselect-safe extra positional args via
                # the args list: pytest file.py::TestClass::test_foo ... works when
                # each ID is a full node ID string.
                # However _run_pytest_isolated prefixes run_basename itself, so we
                # pass the IDs as additional pytest args (pytest accepts them as
                # node-ID filters when they contain "::").
                # Node IDs are already normalised to basename::Class::method by
                # the collection step above.  Pass them directly as pytest
                # collection targets (run from run_dir).
                local -a _id_args=("${_node_ids[@]}")
                local _par_out_tmp="/tmp/_spyre_par_out_${$}_card${_subshell_card}_${_fidx}.tmp"
                # Run pytest with this card's node IDs as the collection targets
                # instead of the bare filename so only this card's slice runs.
                (
                    set +euo pipefail
                    cd "$run_dir"
                    python3 -m pytest "${_id_args[@]}" "${_file_args[@]}" 2>&1 | tee "$_par_out_tmp"
                    echo "${PIPESTATUS[0]}" > "$_exit_tmp"
                ) || true

                local _exit=0
                if [[ -f "$_exit_tmp" ]]; then
                    _exit=$(< "$_exit_tmp")
                    rm -f "$_exit_tmp"
                else
                    _exit=139
                    echo "[torch_oot_device_tests_run] ERROR: pytest subshell exited abnormally for $original_file" >&2
                fi

                # Retry crashes / abnormal exits under xdist. The retry re-runs the
                # whole slice and overwrites its XML, so its results replace the
                # first attempt's below instead of being added to them.
                local _res_out="$_par_out_tmp" _res_exit="$_exit" _retried=0
                local _xdist_par_out="/tmp/_spyre_par_xdist_out_${$}_card${_subshell_card}_${_fidx}.tmp"
                case $_exit in
                    0|1|5|127|130) ;;
                    4)
                        # Usage error: pytest ran nothing. An xdist retry would pass the
                        # same node IDs and fail the same way, so report it instead.
                        echo "[torch_oot_device_tests_run] ERROR: pytest rejected card ${_subshell_card}'s slice of $(basename "$original_file") (exit 4) -- none of its ${#_node_ids[@]} test(s) ran." >&2
                        echo "[torch_oot_device_tests_run]        Usually a collected node ID does not exist in this run -- see 'ERROR: not found' above." >&2
                        ;;
                    *)
                        echo "[torch_oot_device_tests_run] WARNING: pytest exited abnormally (code $_exit) on card ${_subshell_card} -- retrying its slice under xdist" >&2
                        if python3 -c "import xdist" 2>/dev/null; then
                            local -a _xdist_args=("${_XDIST_ISOLATION_ARGS[@]}" "${_file_args[@]+"${_file_args[@]}"}")
                            (
                                set +euo pipefail
                                cd "$run_dir"
                                env "${_XDIST_CONTROLLER_ENV[@]}" python3 -m pytest "${_id_args[@]}" "${_xdist_args[@]}" 2>&1 | tee "$_xdist_par_out"
                                echo "${PIPESTATUS[0]}" > "$_exit_tmp"
                            ) || true
                            _retried=1
                            _res_out="$_xdist_par_out"
                            _res_exit=139
                            if [[ -f "$_exit_tmp" ]]; then
                                _res_exit=$(< "$_exit_tmp")
                                rm -f "$_exit_tmp"
                            fi
                            if [[ -n "$_shard_xml" && -f "$_shard_xml" ]]; then
                                python3 -c "$_XML_INJECT_PY" "$_shard_xml" "$YAML_CONFIG" || true
                                python3 "${_SCRIPT_DIR}/../../extensions/clickhouse-ingest/spyre_clickhouse_ingest/mark_retried.py" signal "$_shard_xml" || true
                            fi
                        else
                            echo "[torch_oot_device_tests_run] WARNING: pytest-xdist not installed — skipping xdist fallback for card ${_subshell_card}." >&2
                            [[ $_card_overall -eq 0 ]] && _card_overall=1
                        fi
                        ;;
                esac

                # Track per-file results and collect failed test names, from the final attempt.
                _p_file_display="$(basename "$original_file")"
                if [[ -f "$_res_out" && $_res_exit -lt 128 ]]; then
                    read -r _sp _sf _se _ss _sxf _sxp _st <<< "$(_parse_pytest_summary_line "$_res_out")"
                    # Accumulate per-suite counts (multi-config).
                    if [[ ${#YAML_CONFIGS[@]} -ge 2 ]]; then
                        _p_suite_label="${_FILE_YAML_LABEL[$_fidx]:-unknown}"
                        echo "${_p_suite_label} ${_sp:-0} ${_sf:-0} ${_se:-0} ${_ss:-0} ${_sxf:-0} ${_sxp:-0} ${_st:-0}" >> "$_subshell_counts_file"
                    fi
                    # Record per-file result for end-of-run summary.
                    case $_res_exit in
                        0) _pfstatus="PASS" ;;
                        1) _pfstatus="FAIL" ;;
                        5) _pfstatus="NOTEST" ;;
                        *) _pfstatus="ERROR" ;;
                    esac
                    echo "FILE_RESULT ${_p_file_display} ${_pfstatus} ${_sp:-0} ${_sf:-0} ${_se:-0} ${_ss:-0} ${_sxf:-0} ${_sxp:-0} ${_st:-0}" >> "$_subshell_summary_file"
                    # Collect failed test names.
                    while IFS= read -r _pfn; do
                        [[ -n "$_pfn" ]] && echo "FAILED_TEST ${_pfn}" >> "$_subshell_summary_file"
                    done < <(_extract_failed_tests "$_res_out")
                else
                    echo "FILE_RESULT ${_p_file_display} SIGNAL 0 0 0 0 0 0 0" >> "$_subshell_summary_file"
                fi
                rm -f "$_par_out_tmp" "$_xdist_par_out"

                # XML tag injection for runs that were not retried (the retry injected its own).
                if [[ $_retried -eq 0 && -n "$_shard_xml" && -f "$_shard_xml" && $_exit -lt 128 ]]; then
                    python3 -c "$_XML_INJECT_PY" "$_shard_xml" "$YAML_CONFIG" || true
                fi

                # Exit-code handling, from the final attempt.
                case $_res_exit in
                    0) ;;
                    1)
                        # Test failure — masked in --mode=validate (see serial
                        # loop above for the equivalent, non-parallel path).
                        if [[ "$_MODE" != "validate" ]]; then
                            [[ $_card_overall -eq 0 ]] && _card_overall=1
                        fi
                        ;;
                    5)  echo "[torch_oot_device_tests_run] WARNING: no tests collected for card ${_subshell_card} slice of $(basename "$original_file")" >&2 ;;
                    127)
                        echo "[torch_oot_device_tests_run_err] FATAL: python3/pytest not found for $original_file" >&2
                        _card_overall=$_res_exit ;;
                    130)
                        echo "[torch_oot_device_tests_run_err] FATAL: interrupted (card ${_subshell_card}) -- aborting." >&2
                        _card_overall=$_res_exit
                        break ;;
                    *)  [[ $_card_overall -eq 0 ]] && _card_overall=$_res_exit ;;
                esac
            done

            echo "$_card_overall" > "$_subshell_exit_tmp"
        ) &

        _card_pids+=($!)
    done

    # -----------------------------------------------------------------------
    # Step 4: wait for all card subshells; collect exit codes and XML shards.
    #
    # Per-file results are aggregated across cards: a single test file may have
    # its tests split round-robin across N cards, so each card writes its own
    # FILE_RESULT entry.  The associative arrays below accumulate those slices
    # and produce one consolidated row per file in the final summary.
    # -----------------------------------------------------------------------
    local -A _par_agg_p=()
    local -A _par_agg_f=()
    local -A _par_agg_e=()
    local -A _par_agg_s=()
    local -A _par_agg_xf=()
    local -A _par_agg_xp=()
    local -A _par_agg_t=()
    local -A _par_agg_status=()
    local -a _par_agg_order=()

    echo "[torch_oot_device_tests_run] Waiting for all card jobs to finish..."
    for (( _k=0; _k<_n_cards; _k++ )); do
        wait "${_card_pids[$_k]}" || true

        local _card_exit=0
        local _exit_file="${_card_exit_files[$_k]}"
        if [[ -f "$_exit_file" ]]; then
            _card_exit=$(< "$_exit_file")
            rm -f "$_exit_file"
        else
            _card_exit=1
            echo "[torch_oot_device_tests_run] WARNING: card ${_k} did not write an exit code." >&2
        fi
        echo "[torch_oot_device_tests_run] card ${_k} finished with exit code: ${_card_exit}"

        case $_card_exit in
            0) ;;
            1)   [[ $OVERALL_EXIT -eq 0 ]] && OVERALL_EXIT=1 ;;
            5)   : ;;
            *)   OVERALL_EXIT=$_card_exit ;;
        esac

        local _shard_list="${_card_shard_list_files[$_k]}"
        if [[ -f "$_shard_list" ]]; then
            while IFS= read -r _s; do
                [[ -n "$_s" ]] && _XML_SHARDS+=("$_s")
            done < "$_shard_list"
            rm -f "$_shard_list"
        fi

        # Read per-suite counts written by the card subshell.
        local _counts_file="${_card_counts_files[$_k]}"
        if [[ -f "$_counts_file" ]]; then
            while IFS= read -r _cline; do
                [[ -z "$_cline" ]] && continue
                read -r _clbl _cp _cf _ce _cs _cxf _cxp _ct <<< "$_cline"
                _add_suite_counts "$_clbl" "${_cp:-0}" "${_cf:-0}" "${_ce:-0}" "${_cs:-0}" "${_cxf:-0}" "${_cxp:-0}" "${_ct:-0}"
            done < "$_counts_file"
            rm -f "$_counts_file"
        fi

        # Read per-file results and failed test names written by the card subshell.
        # FILE_RESULT entries are accumulated into _par_agg_* rather than written
        # directly to _FILE_SUMMARY_* so that slices from different cards for the
        # same file are merged into one consolidated row.
        local _summary_file="${_card_summary_files[$_k]}"
        if [[ -f "$_summary_file" ]]; then
            while IFS= read -r _sline; do
                [[ -z "$_sline" ]] && continue
                _stype="${_sline%% *}"
                _srest="${_sline#* }"
                if [[ "$_stype" == "FILE_RESULT" ]]; then
                    read -r _slbl _sstatus _sp _sf _se _ss _sxf _sxp _st <<< "$_srest"
                    _slbl="${_slbl:-unknown}"
                    # First time we see this file: initialise aggregation slots.
                    if [[ -z "${_par_agg_status[$_slbl]+set}" ]]; then
                        _par_agg_order+=("$_slbl")
                        _par_agg_p[$_slbl]=0
                        _par_agg_f[$_slbl]=0
                        _par_agg_e[$_slbl]=0
                        _par_agg_s[$_slbl]=0
                        _par_agg_xf[$_slbl]=0
                        _par_agg_xp[$_slbl]=0
                        _par_agg_t[$_slbl]="0"
                        _par_agg_status[$_slbl]="NOTEST"
                    fi
                    # Sum counts across card slices.
                    _par_agg_p[$_slbl]=$(( ${_par_agg_p[$_slbl]} + ${_sp:-0} ))
                    _par_agg_f[$_slbl]=$(( ${_par_agg_f[$_slbl]} + ${_sf:-0} ))
                    _par_agg_e[$_slbl]=$(( ${_par_agg_e[$_slbl]} + ${_se:-0} ))
                    _par_agg_s[$_slbl]=$(( ${_par_agg_s[$_slbl]} + ${_ss:-0} ))
                    _par_agg_xf[$_slbl]=$(( ${_par_agg_xf[$_slbl]} + ${_sxf:-0} ))
                    _par_agg_xp[$_slbl]=$(( ${_par_agg_xp[$_slbl]} + ${_sxp:-0} ))
                    _par_agg_t[$_slbl]=$(python3 -c "print('%.2f' % (${_par_agg_t[$_slbl]:-0} + ${_st:-0}))" 2>/dev/null || echo "${_par_agg_t[$_slbl]}")
                    # Merge status: SIGNAL > FAIL > ERROR > PASS > NOTEST
                    case "$_sstatus" in
                        SIGNAL) _par_agg_status[$_slbl]="SIGNAL" ;;
                        FAIL)   [[ "${_par_agg_status[$_slbl]}" != "SIGNAL" ]] && \
                                    _par_agg_status[$_slbl]="FAIL" ;;
                        ERROR)  [[ "${_par_agg_status[$_slbl]}" != "SIGNAL" && \
                                    "${_par_agg_status[$_slbl]}" != "FAIL" ]] && \
                                    _par_agg_status[$_slbl]="ERROR" ;;
                        PASS)   [[ "${_par_agg_status[$_slbl]}" == "NOTEST" ]] && \
                                    _par_agg_status[$_slbl]="PASS" ;;
                    esac
                elif [[ "$_stype" == "FAILED_TEST" ]]; then
                    _ALL_FAILED_TESTS+=("$_srest")
                fi
            done < "$_summary_file"
            rm -f "$_summary_file"
        fi

        rm -f "${_card_id_files[$_k]}"
    done

    # Populate _FILE_SUMMARY_* from the aggregated per-file results (one row per
    # unique file, counts summed across all card slices).
    for _slbl in "${_par_agg_order[@]+"${_par_agg_order[@]}"}"; do
        _FILE_SUMMARY_LABELS+=("$_slbl")
        _FILE_SUMMARY_STATUS+=("${_par_agg_status[$_slbl]}")
        _FILE_SUMMARY_COUNTS+=("${_par_agg_p[$_slbl]} ${_par_agg_f[$_slbl]} ${_par_agg_e[$_slbl]} ${_par_agg_s[$_slbl]} ${_par_agg_xf[$_slbl]} ${_par_agg_xp[$_slbl]} ${_par_agg_t[$_slbl]}")
        _PARALLEL_REPORTED=$(( _PARALLEL_REPORTED + ${_par_agg_p[$_slbl]} + ${_par_agg_f[$_slbl]} + ${_par_agg_e[$_slbl]} + ${_par_agg_s[$_slbl]} + ${_par_agg_xf[$_slbl]} + ${_par_agg_xp[$_slbl]} ))
    done
}

# ---------------------------------------------------------------------------
# 13. Parallel or serial execution
# ---------------------------------------------------------------------------
# Collective-comm tests need torchrun to assign RANK/WORLD_SIZE per rank, so they can't be split as independent single-card pytest runs the way --parallel splits everything else.
_DIST_FILE_IDX=()
# Everything that isn't a distributed test stays eligible for the round-robin card split.
_NONDIST_FILE_IDX=()
# Classify every resolved file once, up front, so both execution paths below agree on the split.
for i in "${!RUN_FILES[@]}"; do
    _fdir="$(dirname "${RUN_FILES[$i]}")"
    # Mirrors the distributed check _run_pytest_isolated already uses to decide when to invoke torchrun.
    if [[ "$_fdir" == *"/distributed"* ]] || [[ "$_fdir" == *"/distributed" ]]; then
        _DIST_FILE_IDX+=("$i")
    else
        _NONDIST_FILE_IDX+=("$i")
    fi
done

if [[ $_PARALLEL -eq 1 ]]; then
    _N_CARDS=$(_detect_spyre_card_count)
    if [[ $_N_CARDS -eq 0 ]]; then
        echo "[torch_oot_device_tests_run] No Spyre device detected -- serial execution."
        _PARALLEL=0
    else
        echo "[torch_oot_device_tests_run_info] Detected ${_N_CARDS} Spyre card(s)."
        if [[ $_N_CARDS -le 1 ]]; then
            echo "[torch_oot_device_tests_run] Only 1 card detected --> falling back to serial execution."
            _PARALLEL=0
        fi
    fi
fi

# Only the non-distributed subset ever goes through the round-robin card split.
if [[ $_PARALLEL -eq 1 && ${#_NONDIST_FILE_IDX[@]} -gt 0 ]]; then
    _run_parallel_across_cards "$_N_CARDS" "${_NONDIST_FILE_IDX[@]}"
fi

# Distributed files always run here via the torchrun-aware path; everything runs here when --parallel was never requested.
if [[ $_PARALLEL -eq 1 ]]; then
    _SERIAL_FILE_IDX=("${_DIST_FILE_IDX[@]+"${_DIST_FILE_IDX[@]}"}")
else
    _SERIAL_FILE_IDX=("${!RUN_FILES[@]}")
fi

for i in "${_SERIAL_FILE_IDX[@]+"${_SERIAL_FILE_IDX[@]}"}"; do
    run_file="${RUN_FILES[$i]}"
    original_file="${TEST_FILES[$i]}"
    run_dir="$(dirname "$run_file")"
    run_basename="$(basename "$run_file")"

    echo "========================================================================"
    if [[ "$run_file" != "$original_file" ]]; then
        echo "[torch_oot_device_tests_run] Running (via OOT wrapper): $original_file"
    else
        echo "[torch_oot_device_tests_run] Running: $run_file"
    fi
    echo "========================================================================"

    # Derive a shard XML path for this file's pytest run.
    _SHARD_XML=""
    if [[ -n "$_FINAL_XML_PATH" ]]; then
        _SHARD_XML="${_FINAL_XML_PATH%.xml}__shard_${i}.xml"
        _XML_SHARDS+=("$_SHARD_XML")
    fi

    # Build per-file args: base args (--junit-xml stripped) + shard path.
    if [[ -n "$_SHARD_XML" ]]; then
        _FILE_PYTEST_ARGS=("${_EXTRA_NO_XML[@]+"${_EXTRA_NO_XML[@]}"}" "--junit-xml=${_SHARD_XML}")
    else
        _FILE_PYTEST_ARGS=("${_EXTRA_NO_XML[@]+"${_EXTRA_NO_XML[@]}"}")
    fi

    # ---------------------------------------------------------------------------
    # -m is intentionally NOT pre-flighted here.
    #
    # This used to run a --collect-only probe first and strip -m from the real
    # invocation whenever the probe reported 0 collected (exit code 5), on the
    # theory that a 0-match probe means "this marker family isn't used in this
    # file". That inference is unsound: a 0-collected probe can also mean the
    # probe itself failed to complete cleanly (e.g. a slow cold collection of a
    # large merged file), which is indistinguishable from a real 0-match once
    # stderr is discarded. On a merged multi-config run, this silently dropped
    # --skip-slow's `-m not slow__plat_<arch>` filter for large files like
    # test_inductor_ops.py, letting ~1hr `test_large_matmul*` tests run
    # unfiltered — see issue where standalone runs correctly filtered while
    # `make tests TEST_TYPE=unit` did not.
    #
    # -m is always left in place; a genuine 0-match on the real run below
    # already reports exit code 5, which the exit-code handling further down
    # treats as NOTEST/warning-only, not a failure.
    # ---------------------------------------------------------------------------

    # -----------------------------------------------------------------------
    # Run pytest for this file.
    #
    # SPYRE_TEST_FILE is exported so xdist worker processes can determine
    # the current test file during collection.  Workers inherit the parent
    # environment but receive an empty sys.argv[], and PYTEST_CURRENT_TEST
    # is only set during execution (not collection), so this env var is the
    # only reliable source for resolve_current_file() in all scenarios.
    # spyre_test_parsing.py strips the __oot_wrapper suffix automatically.
    #
    # The exit code is written to a temp file from inside the subshell so it
    # survives even when the process exits abnormally (SIGSEGV, OOM, etc.).
    # Using a PID-namespaced temp file prevents collisions across parallel
    # invocations of run_test.sh.
    # -----------------------------------------------------------------------
    export SPYRE_TEST_FILE="$run_file"
    export OOT_TEST_FILE="$run_file"

    _EXIT_TMP="/tmp/_spyre_pytest_exit_${$}_${i}.tmp"
    _OUT_TMP="/tmp/_spyre_pytest_out_${$}_${i}.tmp"
    _exit=0

    _run_pytest_isolated "$run_dir" "$run_basename" "$_EXIT_TMP" "$_OUT_TMP" "${_FILE_PYTEST_ARGS[@]}"

    if [[ -f "$_EXIT_TMP" ]]; then
        _exit=$(< "$_EXIT_TMP")
        rm -f "$_EXIT_TMP"
    else
        # Subshell died before writing the exit code (segfault, OOM, SIGKILL).
        _exit=139
        echo "[torch_oot_device_tests_run] ERROR: pytest subshell exited abnormally (segfault or signal?) for $original_file" >&2
    fi

    # Track per-file results and collect failed test names (always).
    _file_display="$(basename "$original_file")"
    if [[ -f "$_OUT_TMP" && $_exit -lt 128 ]]; then
        read -r _sp _sf _se _ss _sxf _sxp _st <<< "$(_parse_pytest_summary_line "$_OUT_TMP")"
        # Accumulate per-suite counts (multi-config).
        if [[ ${#YAML_CONFIGS[@]} -ge 2 ]]; then
            _suite_label="${_FILE_YAML_LABEL[$i]:-unknown}"
            _add_suite_counts "$_suite_label" "${_sp:-0}" "${_sf:-0}" "${_se:-0}" "${_ss:-0}" "${_sxf:-0}" "${_sxp:-0}" "${_st:-0}"
        fi
        # Record per-file result for end-of-run summary.
        case $_exit in
            0) _fstatus="PASS" ;;
            1) _fstatus="FAIL" ;;
            5) _fstatus="NOTEST" ;;
            *) _fstatus="ERROR" ;;
        esac
        _FILE_SUMMARY_LABELS+=("$_file_display")
        _FILE_SUMMARY_STATUS+=("$_fstatus")
        _FILE_SUMMARY_COUNTS+=("${_sp:-0} ${_sf:-0} ${_se:-0} ${_ss:-0} ${_sxf:-0} ${_sxp:-0} ${_st:-0}")
        # Collect failed test names.
        while IFS= read -r _fn; do
            [[ -n "$_fn" ]] && _ALL_FAILED_TESTS+=("$_fn")
        done < <(_extract_failed_tests "$_OUT_TMP")
    fi
    rm -f "$_OUT_TMP"

    # Post-process XML to inject YAML tags as <properties>.
    # Only do this for a clean or test-failure run (not for signal exits that
    # triggered the fallback path below, which handles XML injection itself).
    if [[ -n "$_SHARD_XML" && -f "$_SHARD_XML" && $_exit -lt 128 ]]; then
        python3 -c "$_XML_INJECT_PY" "$_SHARD_XML" "$YAML_CONFIG" || true
    elif [[ -n "$_SHARD_XML" && -f "$_SHARD_XML" && $_exit -ge 128 ]]; then
        # Say so explicitly. Otherwise a signal exit is visible only as a MISSING
        # "Tags injected" line for one shard, which reads as a hang in the injector
        # rather than as pytest having been killed.
        echo "[torch_oot_device_tests_run] XML tag injection SKIPPED for $(basename "$_SHARD_XML") (signal exit $_exit) — retrying below."
    fi

    # -----------------------------------------------------------------------
    # Exit code handling
    #
    #   0   = all tests passed
    #   1   = tests ran, some failed/errored  (propagated → OVERALL_EXIT=1)
    #   5   = no tests collected              (warning only; does not fail run)
    #   127 = command not found (python3/pytest missing) — fatal
    #   128+= signal/abnormal termination    — retry under xdist (one worker)
    #         Common: 139 (SIGSEGV), 255 (C abort).  130 (Ctrl-C) breaks loop.
    # -----------------------------------------------------------------------
    case $_exit in
        0)
            # All tests passed.
            ;;
        1)
            # Some tests failed or errored — pytest already reported them.
            # Propagate so CI marks the job as failed when mandatory_success
            # tests do not pass. In --mode=validate this is intentionally not
            # propagated: the failure is still visible in the printed
            # summary, but the script itself exits 0 for this case.
            if [[ "$_MODE" != "validate" ]]; then
                [[ $OVERALL_EXIT -eq 0 ]] && OVERALL_EXIT=1
            fi
            ;;
        5)
            # No tests collected — warn but do not fail the overall run.
            echo "[torch_oot_device_tests_run] WARNING: no tests collected for $original_file" >&2
            ;;
        127)
            echo "[torch_oot_device_tests_run] FATAL: python3 or pytest not found (exit 127) for $original_file" >&2
            OVERALL_EXIT=$_exit
            ;;
        130)
            echo "[torch_oot_device_tests_run] FATAL: interrupted (exit 130) — aborting run." >&2
            OVERALL_EXIT=$_exit
            # Propagate immediately; no point continuing after Ctrl-C.
            break
            ;;
        *)
            # Exit >= 128 (excluding 130): signal termination — most likely SIGSEGV
            # (139) or a C-level abort (255).  Re-run the same file under xdist so
            # pytest-xdist spawns each test in a worker subprocess; a crashing
            # worker is caught by the xdist controller and the remaining tests
            # continue.  --collect-only is not used: the same process that crashes
            # during execution often also crashes during collection.
            echo "[torch_oot_device_tests_run] WARNING: pytest exited with signal (code $_exit) for $original_file" >&2

            # Strip --junit-xml from _FILE_PYTEST_ARGS; _run_xdist_fallback
            # re-adds _SHARD_XML itself so it owns the XML output path.
            _FALLBACK_ARGS=()
            _skip_xml=0
            for _a in "${_FILE_PYTEST_ARGS[@]+"${_FILE_PYTEST_ARGS[@]}"}"; do
                if [[ $_skip_xml -eq 1 ]]; then _skip_xml=0; continue; fi
                case "$_a" in
                    --junit-xml=*) ;;
                    --junit-xml)   _skip_xml=1 ;;
                    *)             _FALLBACK_ARGS+=("$_a") ;;
                esac
            done

            _run_xdist_fallback \
                "$run_dir" "$run_basename" "$original_file" \
                "$_EXIT_TMP" "$_SHARD_XML" \
                "${_FILE_YAML_LABEL[$i]:-unknown}" \
                "${_FALLBACK_ARGS[@]+"${_FALLBACK_ARGS[@]}"}"

            # OVERALL_EXIT updated inside _run_xdist_fallback.
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Merge all XML shards into the final output path requested by the caller.
# ---------------------------------------------------------------------------
if [[ -n "$_FINAL_XML_PATH" && ${#_XML_SHARDS[@]} -gt 0 ]]; then
    _existing_shards=()
    for _s in "${_XML_SHARDS[@]}"; do
        [[ -f "$_s" ]] && _existing_shards+=("$_s")
    done

    if [[ ${#_existing_shards[@]} -eq 1 ]]; then
        # Single file run: just rename the shard, no merge needed.
        mv "${_existing_shards[0]}" "$_FINAL_XML_PATH"
        echo "[torch_oot_device_tests_run] Single XML shard moved to: $_FINAL_XML_PATH"
    elif [[ ${#_existing_shards[@]} -gt 1 ]]; then
        python3 -c "$_XML_MERGE_PY" "$_FINAL_XML_PATH" "${_existing_shards[@]}" || true
        # Clean up shards after successful merge.
        for _s in "${_existing_shards[@]}"; do
            rm -f "$_s"
        done
    else
        echo "[torch_oot_device_tests_run] WARNING: No XML shards found to merge." >&2
    fi
fi

# ---------------------------------------------------------------------------
# Per-suite (per-YAML) result summary — printed when >= 2 YAMLs were given.
# Counts come from pytest's own terminal output, parsed by
# _parse_pytest_summary_line and accumulated in _SUITE_LABELS/_SUITE_COUNTS.
# ---------------------------------------------------------------------------
if [[ ${#YAML_CONFIGS[@]} -ge 2 ]]; then
    echo ""
    echo "========================================================================"
    echo "[torch_oot_device_tests_run] Per-suite result summary:"
    echo "========================================================================"
    if [[ ${#_SUITE_LABELS[@]} -eq 0 ]]; then
        # No counts (no runs completed or all signal-crashed before tee).
        # Fall back to listing known labels.
        _seen_labels=()
        for _fi in "${!TEST_FILES[@]}"; do
            _lbl="${_FILE_YAML_LABEL[$_fi]:-unknown}"
            _already=0
            for _sl in "${_seen_labels[@]+"${_seen_labels[@]}"}"; do
                [[ "$_sl" == "$_lbl" ]] && { _already=1; break; }
            done
            [[ $_already -eq 0 ]] && _seen_labels+=("$_lbl")
        done
        for _lbl in "${_seen_labels[@]}"; do
            printf "  %-52s  (no results)\n" "$_lbl"
        done
    else
        for _ci in "${!_SUITE_LABELS[@]}"; do
            _lbl="${_SUITE_LABELS[$_ci]}"
            read -r _cp _cf _ce _cs _cxf _cxp _ct <<< "${_SUITE_COUNTS[$_ci]}"
            _parts=()
            [[ "${_cp:-0}"  -gt 0 ]] && _parts+=("${_cp} passed")
            [[ "${_cf:-0}"  -gt 0 ]] && _parts+=("${_cf} failed")
            [[ "${_ce:-0}"  -gt 0 ]] && _parts+=("${_ce} error")
            [[ "${_cs:-0}"  -gt 0 ]] && _parts+=("${_cs} skipped")
            [[ "${_cxf:-0}" -gt 0 ]] && _parts+=("${_cxf} xfailed")
            [[ "${_cxp:-0}" -gt 0 ]] && _parts+=("${_cxp} xpassed")
            if [[ ${#_parts[@]} -eq 0 ]]; then
                _summary="0 tests"
            else
                _summary="$(IFS=', '; echo "${_parts[*]}")"
            fi
            if [[ -n "${_ct:-}" && "$_ct" != "0" ]]; then
                _summary="${_summary} in ${_ct}s"
            fi
            printf "  %-52s  %s\n" "$_lbl" "$_summary"
        done
    fi
    echo "========================================================================"
fi

# ---------------------------------------------------------------------------
# Per-file result summary — always printed.
# ---------------------------------------------------------------------------
echo ""
echo "========================================================================"
echo "[torch_oot_device_tests_run] Per-file result summary:"
echo "========================================================================"
if [[ ${#_FILE_SUMMARY_LABELS[@]} -eq 0 ]]; then
    echo "  (no file results recorded)"
else
    _tot_passed=0
    _tot_failed=0
    _tot_error=0
    _tot_skipped=0
    _tot_xfailed=0
    _tot_xpassed=0
    for _fi in "${!_FILE_SUMMARY_LABELS[@]}"; do
        _flbl="${_FILE_SUMMARY_LABELS[$_fi]}"
        _fstat="${_FILE_SUMMARY_STATUS[$_fi]}"
        read -r _fp _ff _fe _fs _fxf _fxp _ft <<< "${_FILE_SUMMARY_COUNTS[$_fi]}"
        _tot_passed=$(( _tot_passed + ${_fp:-0} ))
        _tot_failed=$(( _tot_failed + ${_ff:-0} ))
        _tot_error=$(( _tot_error + ${_fe:-0} ))
        _tot_skipped=$(( _tot_skipped + ${_fs:-0} ))
        _tot_xfailed=$(( _tot_xfailed + ${_fxf:-0} ))
        _tot_xpassed=$(( _tot_xpassed + ${_fxp:-0} ))
        _fparts=()
        [[ "${_fp:-0}"  -gt 0 ]] && _fparts+=("${_fp} passed")
        [[ "${_ff:-0}"  -gt 0 ]] && _fparts+=("${_ff} failed")
        [[ "${_fe:-0}"  -gt 0 ]] && _fparts+=("${_fe} error")
        [[ "${_fs:-0}"  -gt 0 ]] && _fparts+=("${_fs} skipped")
        [[ "${_fxf:-0}" -gt 0 ]] && _fparts+=("${_fxf} xfailed")
        [[ "${_fxp:-0}" -gt 0 ]] && _fparts+=("${_fxp} xpassed")
        if [[ ${#_fparts[@]} -eq 0 ]]; then
            case "$_fstat" in
                NOTEST) _fsummary="no tests collected" ;;
                SIGNAL) _fsummary="signal/crash (see above)" ;;
                *)      _fsummary="0 tests" ;;
            esac
        else
            _fsummary="$(IFS=', '; echo "${_fparts[*]}")"
            if [[ -n "${_ft:-}" && "$_ft" != "0" ]]; then
                _fsummary="${_fsummary} in ${_ft}s"
            fi
        fi
        printf "  %-8s  %-52s  %s\n" "$_fstat" "$_flbl" "$_fsummary"
    done
    _tot_all=$(( _tot_passed + _tot_failed + _tot_error + _tot_skipped + _tot_xfailed + _tot_xpassed ))
fi
echo "========================================================================"
if [[ ${#_FILE_SUMMARY_LABELS[@]} -gt 0 ]]; then
    echo "[torch_oot_device_tests_run] Totals: ${_tot_all} tests (${_tot_passed} passed, ${_tot_failed} failed, ${_tot_error} error, ${_tot_skipped} skipped, ${_tot_xpassed} xpassed, ${_tot_xfailed} xfailed)"
fi
# Every test ID --parallel collected should come back with a result.
if [[ $_PARALLEL_COLLECTED -gt 0 ]]; then
    echo "[torch_oot_device_tests_run] --parallel: ${_PARALLEL_COLLECTED} test ID(s) collected, ${_PARALLEL_REPORTED} result(s) reported."
    if [[ $_PARALLEL_REPORTED -lt $_PARALLEL_COLLECTED ]]; then
        echo "[torch_oot_device_tests_run] WARNING: $(( _PARALLEL_COLLECTED - _PARALLEL_REPORTED )) collected test(s) have no result -- deselected (e.g. -k), or lost; see the per-card errors above." >&2
    fi
fi

# ---------------------------------------------------------------------------
# Failed test names — printed when any failures were recorded.
# ---------------------------------------------------------------------------
if [[ ${#_ALL_FAILED_TESTS[@]} -gt 0 ]]; then
    echo ""
    echo "========================================================================"
    echo "[torch_oot_device_tests_run] Failed tests (${#_ALL_FAILED_TESTS[@]}):"
    echo "========================================================================"
    for _failed in "${_ALL_FAILED_TESTS[@]}"; do
        echo "  $_failed"
    done
    echo "========================================================================"
fi

echo ""
echo "[torch_oot_device_tests_run] Done. Overall exit code: $OVERALL_EXIT"
exit $OVERALL_EXIT
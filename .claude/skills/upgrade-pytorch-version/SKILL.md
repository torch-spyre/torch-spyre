---
name: upgrade-pytorch-version
description: "Upgrade the pinned PyTorch version across torch-spyre and torch-spyre-docs. Use when asked to bump, upgrade, or update the PyTorch dependency. Accepts target version as argument (e.g., '2.13')."
---

# Upgrading PyTorch Version in torch-spyre

This skill walks through upgrading the pinned PyTorch version across the
torch-spyre ecosystem. It covers all files that reference the version, in
the correct order.

The user specifies the **target version** (e.g., `2.13`). The current
version is auto-detected from `pyproject.toml`. Skipping versions is
fully supported — the upgrade goes directly from whatever is current to
the specified target.

> **Scope:** This skill covers the torch-spyre repo and its companion
> torch-spyre-docs repo. The PyTorch source tree itself must already be
> checked out and built at the target version before running this procedure.

---

## Determining OLD and NEW

**NEW** (target version): Provided by the user as the skill argument.
If no argument is given, ask the user which PyTorch version to target.

**OLD** (current version): Auto-detect from `pyproject.toml`:
```bash
grep 'torch~=' $TORCH_SPYRE_DIR/pyproject.toml | head -1 | sed 's/.*torch~=\([0-9.]*\).*/\1/' | cut -d. -f1,2
```

Example: if pyproject.toml has `torch~=2.11.0` and the user says `2.13`,
then `OLD=2.11` and `NEW=2.13`. We skip `2.12` entirely — that's fine.

**Important:** `OLD` and `NEW` refer to major.minor only (e.g., `2.11`).
The full constraint uses `$OLD.0` / `$NEW.0` (e.g., `2.11.0`).

---

## Inputs

| Variable | How to determine |
|----------|-----------------|
| `NEW` | User-provided argument (e.g., `2.13`) |
| `OLD` | Auto-detect from `pyproject.toml` (current `torch~=X.Y.0`) |
| `TORCH_SPYRE_DIR` | `$DTI_PROJECT_ROOT/torch-spyre` (or locate via git root) |
| `DOCS_DIR` | `$DTI_PROJECT_ROOT/torch-spyre-docs` |
| `PYTORCH_DIR` | `$DTI_PROJECT_ROOT/pytorch` |

If `DTI_PROJECT_ROOT` is not set, look for the torch-spyre checkout by
finding the repo root of the current working directory or check common
locations (`~/dt-inductor`, `~/torch-spyre`).

---

## Prerequisites

Before making changes, verify:

1. **Target version is valid** — the `v$NEW.0` tag (or `release/$NEW`
   branch) exists upstream. Check the remote, not just local refs, since
   a local clone may not have fetched it yet:
   ```bash
   cd $PYTORCH_DIR && git ls-remote origin "refs/tags/v$NEW.0" "refs/heads/release/$NEW"
   ```
   To move an existing checkout, fetch the tag and update submodules:
   ```bash
   git fetch origin tag v$NEW.0 --no-tags
   git checkout v$NEW.0 && git submodule update --init --recursive
   ```
   **Pitfall:** if a submodule directory holds its own embedded `.git`
   (e.g. a local fork checked out in place), `git checkout` with
   `submodule.recurse=true` can abort halfway ("could not migrate git
   directory ... File exists"), leaving HEAD at the old tag and the work
   tree half-updated. Move that directory out of the tree first (it may
   hold unpushed branches — never delete it), then re-run the checkout and
   `git submodule update`.

2. **PyTorch source is at target version:**
   ```bash
   cd $PYTORCH_DIR && git describe --tags
   ```
   Should show `v$NEW.0` or a release candidate thereof. If not, inform
   the user that `$PYTORCH_DIR` needs to be checked out and built at
   `release/$NEW` first.

3. **PyTorch was built from source** (libtorch, headers, libgomp shim):
   ```bash
   ls $PYTORCH_DIR/torch/lib/libtorch.so
   ls $PYTORCH_DIR/torch/lib/libgomp.so.1   # see Step 9 pitfall
   ```

4. **Version jump is intentional** — if `NEW` is more than one minor
   version ahead of `OLD` (e.g., `2.10` → `2.13`), confirm with the user:
   "Upgrading from $OLD to $NEW (skipping intermediate versions). Proceed?"

If any prerequisite is not met, stop and inform the user what is missing.

---

## Step 1: `pyproject.toml` — Version Dependencies

**File:** `$TORCH_SPYRE_DIR/pyproject.toml`

There are **three** sections that declare `torch` as a dependency. Each
has an active line and a commented alternative (used by the LOCAL_PYTORCH
build mode). Update all six lines:

```
# Active dependency (3 locations):
"torch~=$OLD.0"  →  "torch~=$NEW.0"

# Commented alternative (3 locations):
#    "torch>=$OLD.0"  →  #    "torch>=$NEW.0"
```

The three sections are:
- `[build-system] requires`
- `[project] dependencies`
- `[project.optional-dependencies] build`

**Important:** The commented `#    "torch>=..."` lines MUST exist and match
the version. They are toggled by `build-torch-spyre.sh` when building with
a local PyTorch source tree.

---

## Step 2: `pyproject.toml` — Comments

**File:** `$TORCH_SPYRE_DIR/pyproject.toml`

In the `[tool.pytest.ini_options] filterwarnings` section:

```
# PyTorch $OLD.0+: ...  →  # PyTorch $NEW.0+: ...
# https://github.com/pytorch/pytorch/blob/v$OLD.0/...  →  .../blob/v$NEW.0/...
```

Note: If an intermediate version was skipped, the comment URL may reference
a version older than `$OLD` (e.g., we're at 2.11 but the URL still says
v2.10.0 from a previous incomplete upgrade). Always replace whatever
version is currently there with `v$NEW.0`.

---

## Step 3: Eager-op Registrations (upstream/main and later)

As of upstream commit `faad75c` ("Simplify codegen (#1875)"), the
top-level `codegen/` directory was **removed** from torch-spyre. Eager
ATen ops are now registered by the hand-written module
`torch_spyre/ops/eager.py`, which iterates over op overloads dynamically
via `register_torch_compile_kernel()`. There is no longer any generated
`torch_spyre/codegen_ops.py`, no `codegen/inputs/Declarations.yaml`,
and no `codegen/inputs/RegistrationDeclarations.h` to keep in sync with
PyTorch.

**Action for modern upgrades:** no codegen-metadata step is needed.
Skip to the next step.

**When `eager.py` may need updates:** if PyTorch renames, adds, or
changes the signature of a specific ATen op that torch-spyre registers,
hand-edit `torch_spyre/ops/eager.py`. Read the upstream PyTorch release
notes or grep `aten::<name>` in
`$PYTORCH_DIR/aten/src/ATen/native/native_functions.yaml` to confirm.

### Legacy: PyTorch ≤ 2.10 codegen pipeline (for historical reference)

Before `faad75c`, the repo contained a top-level `codegen/` pipeline
that consumed PyTorch build outputs (`Declarations.yaml`,
`RegistrationDeclarations.h`) to generate `torch_spyre/codegen_ops.py`
at install time. The PT 2.11 upgrade on the pre-faad75c branch required
copying those two files from the PyTorch build tree into
`codegen/inputs/` and patching two bugs:

1. **`codegen/gen.py`** used a hardcoded `schemas[19:]` to skip the
   `RegistrationDeclarations.h` frontmatter. PT 2.11 shipped only 3
   frontmatter lines, silently dropping 16 real entries → `IndexError`
   in `template_tools.py:generate_replacements`. Fix: content-based
   filter (`if '"schema"' in line`) rather than line-count.
2. **`codegen/utils/template_tools.py`** mapped C++ types via
   substring replacement. New `aten::bmm.dtype` / `baddbmm.dtype` /
   `addmm.dtype` ops used `at::ScalarType`; `"Scalar"` substring-matched
   inside `"ScalarType"`, producing invalid `complexType` identifier
   → `NameError` at import. Fix: add `"ScalarType": "torch.dtype"`
   entry BEFORE `"Scalar"` in the ordered dict.

These pitfalls are now irrelevant on upstream/main but documented here
so anyone maintaining an older release branch knows what to look for.

---

## Step 4: `.github/workflows/upstream_tests.yaml` — Comments

**File:** `$TORCH_SPYRE_DIR/.github/workflows/upstream_tests.yaml`

The code logic in this workflow is **version-agnostic** (it reads
`pyproject.toml` dynamically). Only the **comments** contain hardcoded
version examples. Update them:

```yaml
# Old examples:
# pyproject.toml declares:  torch~=$OLD.0
# This step extracts "$OLD.0", strips the patch -> "$OLD", and builds
# the branch name "release/$OLD".
# Extract the version constraint, e.g. "$OLD.0" from "torch~=$OLD.0"
# version = torch_dep.removeprefix('torch~=')   # e.g. "$OLD.0"
# print('.'.join(version.split('.')[:2]))        # --> "$OLD"

# Replace all $OLD with $NEW in these comment lines.
```

Note: Search broadly for the OLD version — if a version was previously
skipped, some comments may still reference an even older version. As of
the 2.14 upgrade these example comments no longer exist; if the grep in
Step 10 finds nothing here, there is nothing to do.

---

## Step 5: Internal Docs and Skills in torch-spyre

### `.claude/skills/project-overview/SKILL.md`

**File:** `$TORCH_SPYRE_DIR/.claude/skills/project-overview/SKILL.md`

Replace all occurrences:
```
torch~=$OLD.0  →  torch~=$NEW.0
```

### `docs/source/getting_started/installation.md`

**File:** `$TORCH_SPYRE_DIR/docs/source/getting_started/installation.md`

The requirements table has a PyTorch row:
```
| PyTorch | ~= $OLD.0 |
→
| PyTorch | ~= $NEW.0 |
```

### `.github/actions/build-torch-spyre-local-pytorch/action.yml`

**File:** `$TORCH_SPYRE_DIR/.github/actions/build-torch-spyre-local-pytorch/action.yml`

This CI action carries its own copy of the LOCAL_PYTORCH `sed` patterns
(forward substitution **and** the trap/revert), matching Step 6's
`build-torch-spyre.sh`. Update every `torch~=$OLD.0` and `torch>=$OLD.0`
to `$NEW.0`. If missed, the patterns silently stop matching and CI's
local-PyTorch build keeps the pinned wheel instead of the source build.

### `.github/workflows/push-pytorch-dispatch-to-clickhouse.yaml`

Comment-only examples (`"release/$OLD"`, `"$OLD"`, `"torch~=$OLD.0"`);
the logic reads `pyproject.toml`. Update the examples to `$NEW`.

### `.github/workflows/upstream_tests_beta.yaml` (if present)

Mirror the same comment-only updates as Step 4 (`upstream_tests.yaml`).
The "beta" workflow has the same dynamic-version-derivation logic with
its own copy of the `torch~=X.Y.0` example comments.

---

## Step 6: `torch-spyre-docs` Scripts

### `scripts/checkout-pytorch-src.sh`

**File:** `$DOCS_DIR/scripts/checkout-pytorch-src.sh`

```bash
# Comment (match any version number, not just $OLD):
# This script automates the initial checkout of PyTorch X.Y.
→
# This script automates the initial checkout of PyTorch $NEW.

# Branch:
git clone git@github.com:pytorch/pytorch.git -b release/X.Y
→
git clone git@github.com:pytorch/pytorch.git -b release/$NEW
```

### `scripts/build-torch-spyre.sh`

**File:** `$DOCS_DIR/scripts/build-torch-spyre.sh`

Update all sed patterns in the LOCAL_PYTORCH block. There are two groups:

1. **Forward substitution** (commenting out pinned, enabling flexible):
   ```
   torch~=$OLD.0  →  torch~=$NEW.0
   torch>=$OLD.0  →  torch>=$NEW.0
   ```

2. **Trap/revert** (restoring original state on exit):
   ```
   torch~=$OLD.0  →  torch~=$NEW.0
   torch>=$OLD.0  →  torch>=$NEW.0
   ```

**Important:** The `>=` version on BOTH sides of the trap sed must be
`$NEW.0` (not `$NEW` with a typo like `2.1.0`). A mismatch causes the
trap to silently mangle `pyproject.toml` on every `--local-pytorch`
build, leaving a bad commented version that gradually drifts from the
active dep. Diff the script carefully.

---

## Step 7: `torch-spyre-docs` Documentation

### `docs/dev_install.md`

**File:** `$DOCS_DIR/docs/dev_install.md`

```
## Install or Build PyTorch $OLD
→
## Install or Build PyTorch $NEW

...unmodified PyTorch $OLD, which is installed...
→
...unmodified PyTorch $NEW, which is installed...
```

### `docs/profiling_tools.md`

**File:** `$DOCS_DIR/docs/profiling_tools.md`

As of PyTorch 2.13, `ProfilerActivity.PrivateUse1` profiling no longer
needs a separate `kineto-spyre` wheel — Kineto headers ship with PyTorch
itself, and the AIUPTI activity-tracing support is built directly into
`torch_spyre`'s native extension (`USE_SPYRE_PROFILER`, on by default,
linking `libaiupti`). If this page still documents a `kineto-spyre`
wheel install for the new version, remove that section rather than
bumping its URL; there is no wheel to point at anymore.

---

## Step 8: Lock Files (Manual — Requires Network)

`uv.lock` and `requirements/*.txt` cannot be text-edited — they must be
regenerated. The repo ships `tools/update-requirements.sh` which does
both in the correct order with the exact `uv export` flags the project
uses (including `--no-emit-package torch` for `lint.txt`):

```bash
cd $TORCH_SPYRE_DIR
./tools/update-requirements.sh
```

Do not run `uv lock` / `uv export` commands by hand — the script is
the source of truth; running the commands yourself risks flag drift.

After running, commit `uv.lock` and the four `requirements/*.txt`
files. A pre-commit hook (`tools/check-requirements.sh`) will flag any
divergence.

**Prerequisite:** PyTorch `$NEW.0` wheels must be available on the CPU
index (`https://download.pytorch.org/whl/cpu`). If they are not yet
published, skip this step and inform the user — the active dep in
`pyproject.toml` is enough for `--local-pytorch` builds, lock
regeneration can wait for the wheel.

---

## Step 9: Rebuild Downstream C++ Extensions

**Any Python package with a compiled `*.so` that links against
`libtorch` / `libc10` must be rebuilt against PyTorch `$NEW`.** PyTorch
does not maintain C++ ABI stability across minor releases, so extensions
built for `$OLD` will fail to load with undefined-symbol errors against
`$NEW`.

Typical downstream extensions in a torch-spyre environment:

| Extension | Location | Rebuild command |
|-----------|----------|-----------------|
| vllm `_C.abi3.so` | `$VLLM_SRC/vllm/_C.abi3.so` | `cd $VLLM_SRC && uv pip install -e . --torch-backend=auto` |
| torch-spyre `_C.so` / `_hooks.so` | `$TORCH_SPYRE_DIR/torch_spyre/` | `$DOCS_DIR/scripts/build-torch-spyre.sh` |
| torchvision, torchaudio, etc. | venv site-packages | Reinstall from source or matching 2.11 wheel |

**Symptom of a stale extension:**
```
ImportError: .../extension.so: undefined symbol: _ZN3c10...
# or at op lookup time:
AttributeError: '_OpNamespace' '_C' object has no attribute 'gelu_fast'
```

The undefined symbol almost always starts with `_ZN3c10` (mangled
`c10::...`) or `_ZN5torch...` (mangled `torch::...`). If you see this
pattern, the extension that provides that symbol was built against a
different libtorch.

**Diagnostic** — list extensions with unresolved symbols:
```bash
for so in $(find $VENV/lib/python*/site-packages -name "*.so" 2>/dev/null); do
    sym=$(nm -D --undefined-only "$so" 2>/dev/null | grep -E "_ZN3c10|_ZN5torch" | head -1)
    [ -n "$sym" ] && echo "$so: $sym"
done
```

Loading any one of them against the new libtorch will fail if the
symbol is absent in `$NEW`.

### Known Pitfall: vllm CPU build fails with `Could not find OPEN_MP using the following names: gomp`

`vllm/cmake/cpu_extension.cmake` deliberately uses `NO_DEFAULT_PATH` and
only searches for libgomp inside PyTorch's lib directory
(`site-packages/torch.libs/libgomp-<hash>.so.1.0.0` or
`site-packages/torch/lib/libgomp*.so*`). This is fine for binary
PyTorch wheels (which bundle libgomp) but **breaks with a source-built
PyTorch**, which does not ship libgomp — it expects to link against the
system toolchain's libgomp.

**Symptom:**
```
CMake Error at cmake/cpu_extension.cmake:38 (find_library):
  Could not find OPEN_MP using the following names: gomp
```

**Fix:** symlink the system libgomp into PyTorch's lib dir so the
CMake glob `libgomp*.so*` finds it. **Point at the actual runtime
library** (`libgomp.so.1`), NOT the gcc-toolset sibling `libgomp.so`
which is just a linker script (ASCII text), nor `.a` (static archive):

```bash
# Find the real runtime libgomp (must be a real .so file, not a text script)
SYS_GOMP=$(find / -name "libgomp.so.1" -xtype f 2>/dev/null | head -1)
# Typical location: /usr/lib64/libgomp.so.1

# Create BOTH symlinks — CMake's find_library(NAMES gomp) looks for
# `libgomp.so`, while the probe globs `libgomp*.so*`:
ln -sf "$SYS_GOMP" $PYTORCH_DIR/torch/lib/libgomp.so.1
ln -sf "$SYS_GOMP" $PYTORCH_DIR/torch/lib/libgomp.so

# Verify CMake can stat() through the symlinks (EXISTS in CMake follows
# symlinks and returns FALSE if the target is missing):
cmake -E echo "$(cmake -DP=$PYTORCH_DIR/torch/lib/libgomp.so.1 -P /dev/stdin <<'CM'
if(EXISTS "${P}")
  message(STATUS "ok: ${P}")
else()
  message(FATAL_ERROR "broken symlink: ${P}")
endif()
CM
)"
```

**Pitfall we hit:** The gcc-toolset path `/opt/rh/gcc-toolset-14/.../libgomp.so`
looks plausible but is an 82-byte linker script; `libgomp.so.1` does NOT
exist alongside it. Symlinking to that path creates a broken symlink —
the CMake probe returns it, then `if(EXISTS "${PATH}")` in
`vllm_prepare_torch_gomp_shim` returns FALSE (because CMake follows
symlinks), the shim is skipped, and `find_library` eventually fails
with "Could not find OPEN_MP". Always verify the target with
`stat` / `ls -L` before assuming it works.

**Recurrence:** If PyTorch is rebuilt from source (a clean `torch/lib/`
gets produced), re-create both symlinks. Consider adding this step to
`build-pytorch.sh` post-build so it is automatic.

---

## Step 10: Verification

After all changes:

1. **Grep for stale references** (should return nothing outside lock files):
   ```bash
   grep -rn "$OLD" $TORCH_SPYRE_DIR/ --include="*.toml" --include="*.yaml" \
     --include="*.yml" --include="*.md" --include="*.sh" --include="*.py" \
     | grep -v ".git/" | grep -v __pycache__ | grep -v "uv.lock" | grep -v "requirements/"
   ```

2. **Same for docs repo:**
   ```bash
   grep -rn "$OLD" $DOCS_DIR/ --include="*.toml" --include="*.yaml" \
     --include="*.yml" --include="*.md" --include="*.sh" --include="*.py" \
     | grep -v ".git/"
   ```

3. **Also check for any version between OLD and NEW** (catches leftovers
   from skipped versions). For example, if upgrading from 2.10 to 2.13:
   ```bash
   grep -rn "2\.11\|2\.12" $TORCH_SPYRE_DIR/ --include="*.toml" \
     --include="*.yaml" --include="*.yml" --include="*.md" \
     --include="*.sh" --include="*.py" \
     | grep -v ".git/" | grep -v __pycache__ | grep -v "uv.lock" | grep -v "requirements/"
   ```

4. **Rebuild torch-spyre** (C++ extension + eager op registrations):
   ```bash
   export LOCAL_PYTORCH=1
   $DOCS_DIR/scripts/build-torch-spyre.sh --local-pytorch
   ```

5. **Run tests:**
   ```bash
   cd $TORCH_SPYRE_DIR
   python -m pytest tests/inductor/test_inductor_ops.py -q -rf
   ```
   - The full file takes longer than a typical tool timeout; run it in the
     background. `pytest-timeout` is not installed, so don't pass
     `--timeout`.
   - A test that faults the device leaves it in an error state
     (`StreamError`) and `conftest.py` then reports later tests in that
     process as device errors. Restart the process before rerunning the
     affected tests.
   - CI runs tests through the OOT runner (`tests/run_test.sh <config>.yaml`),
     which can differ from plain pytest (test order within a process,
     generated wrapper classes). Reproduce CI failures with the same
     config.

6. **Re-calibrate the frontend work bounds** (needs a Spyre device).
   `tests/inductor/test_frontend_work_bounds.py` bounds read-writes
   extractions per operation, and upstream's own `get_read_writes` calls
   are part of that count, so a torch bump can move it. Re-measure, then
   update `MAX_EXTRACTIONS_PER_OP` and the calibration table in the
   module docstring if the figures moved:
   ```bash
   cd $TORCH_SPYRE_DIR
   python3 -c "import sys; sys.argv=[sys.argv[0]]; \
       sys.path.insert(0, 'tests/inductor'); import torch, torch_spyre; \
       from test_frontend_work_bounds import _calibrate; _calibrate()"
   ```

6a. **Re-verify the LoopNode scheduler patch** (`torch_spyre/_inductor/loop_scheduler.py`).
   Counted loops reach Inductor's scheduler as one node through a patch of
   private Inductor code, and the patch is supported on exactly one torch
   release (`SUPPORTED_RELEASES`). A torch bump can change any function it
   replaces or relies on, and it fails by silently running a loop body the
   wrong number of times, not by an error, so do this before trusting a green
   run. It needs the NEW torch installed and the OLD release's
   `torch/_inductor/{scheduler,ir}.py`; the tool does not import `torch` or
   `torch_spyre`, so it runs before the native extension is rebuilt.
   ```bash
   cd $TORCH_SPYRE_DIR
   # The old release's files, if you no longer have an environment for it:
   mkdir -p /tmp/inductor-$OLD && for f in scheduler.py ir.py; do
     curl -sSfLo /tmp/inductor-$OLD/$f \
       https://raw.githubusercontent.com/pytorch/pytorch/v$OLD.0/torch/_inductor/$f
   done
   NEW_INDUCTOR=$(python3 -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), '_inductor'))")
   python3 tools/diff_inductor_surface.py /tmp/inductor-$OLD $NEW_INDUCTOR
   ```
   - Exit status 0 means no function in `PATCHED_SURFACE` changed. Exit 1 means
     read every `CHANGED` diff (the tool already ignores the `assert` to
     `raise AssertionError` rewrite). For a method the patch **replaces**
     (`create_scheduler_node`, `update_zero_dim_cpu_tensor`, `compute_ancestors`,
     `dead_node_elimination`), check that the wrapper in `loop_scheduler.py`
     still matches the new body. For one it only **relies on**, check the
     assumption listed beside it in `PATCHED_SURFACE`.
   - `NOT FOUND` for a name present in the new release only is a new function,
     not an error; one missing from both trees means `PATCHED_SURFACE` has a
     typo or the function was renamed.
   - A new attribute that Inductor asserts on every node (as `mempool` was for
     2.14: `ir.Operation.get_mempool` asserts `hasattr(self, "mempool")`) must
     be added to `LoopNode` in `loop_node.py`.
   - Update `SUPPORTED_RELEASES` in `loop_scheduler.py` to the new release, and
     the faked versions in `tests/inductor/test_loop_scheduler.py` (the
     release-gate tests pin the new release as supported and the old one as
     refused).
   - Run, serially (the device is exclusive):
     ```bash
     python -m pytest tests/inductor/test_loop_scheduler.py \
       tests/inductor/test_loop_scheduler_readers.py \
       tests/inductor/test_loop_scheduler_review.py -q
     ```
     `test_loop_scheduler_review.py` is the gate: it compiles real loops on
     the device and checks the scheduler's structure (the loop tree, the
     once-run nodes, the work division) as well as the numerics against a CPU
     reference. A numerics-only test cannot stand in for it: a loop wrapped
     twice still matches a CPU reference for online softmax.

7. **Run the full CI.** Local runs cover only a slice, and the local lower
   stack may differ from CI's. The fastest full signal is a draft PR.
   Before calling a failure local-only, confirm it passes in CI.

---

## Output Summary

After completing all steps, report:

```
✅ Completed (upgraded $OLD → $NEW):
   - pyproject.toml: active deps (3) + commented alternatives (3) + comments (2)
   - upstream_tests.yaml: comments updated
   - upstream_tests_beta.yaml (if present): comments updated
   - SKILL.md (project-overview): version references updated
   - docs/source/getting_started/installation.md: version table updated
   - checkout-pytorch-src.sh: comment + branch updated
   - build-torch-spyre.sh: sed patterns updated (both forward + trap)
   - build-torch-spyre-local-pytorch/action.yml: sed patterns updated (both forward + trap)
   - dev_install.md: version references updated
   - profiling_tools.md: stale kineto-spyre wheel section removed (not needed since PyTorch 2.13)
   - libgomp shim symlinks created under $PYTORCH_DIR/torch/lib/

⏳ Remaining (manual/network-dependent):
   - [ ] Regenerate uv.lock + requirements/*.txt via `./tools/update-requirements.sh` (needs wheels on index)
   - [ ] Rebuild torch-spyre + any downstream C++ extensions (vllm, ...)
   - [ ] Run test suite
   - [ ] Re-calibrate test_frontend_work_bounds.py (Step 10.6)
   - [ ] Re-verify the LoopNode scheduler patch: `tools/diff_inductor_surface.py`,
         `SUPPORTED_RELEASES`, the four `test_loop_scheduler*` files (Step 10.6a)
   - [ ] Check torch_spyre/_monkey_patch.py & torch_spyre/ops/eager.py
         for API drift against the new PyTorch (Dynamo guards, ATen ops)
```

---

## Files That Do NOT Need Changes

| File | Reason |
|------|--------|
| `torch_spyre/ops/eager.py` | Iterates op overloads dynamically; usually version-independent — only touch if an ATen op renamed/changed |
| `torch_spyre/ops/fallbacks.py` | CPU-fallback registrations |
| `.github/workflows/upstream_tests.yaml` (logic) | Reads pyproject.toml dynamically for release branch |
| `scripts/build-pytorch.sh` | Builds whatever is in the pytorch dir |
| `scripts/checkout-required-src.sh` | No version references |
| `requirements/*.txt`, `uv.lock` | Auto-generated by `./tools/update-requirements.sh`; must be regenerated, not edited |

**Removed upstream (as of `faad75c`):** top-level `codegen/` directory
including `codegen/gen.py`, `codegen/inputs/*.yaml`/`*.h`,
`codegen/utils/template_tools.py`, `codegen/templates/*`. If you still
see these files in your checkout, you are on an older branch — see the
"Legacy" note under Step 3.

---

## Potential Breakage

After upgrading, watch for:

1. **Op signature changes** — ATen ops may have changed arguments or
   overloads. `torch_spyre/ops/eager.py` skips ops that don't take a
   Tensor or that include `"dtype"` in the overload name, but any other
   signature shift may surface as a `TypeError` at runtime.
2. **New ATen ops we don't yet register** — If the new PyTorch adds an
   op that torch-spyre needs to support, add it via
   `register_torch_compile_kernel(...)` in `torch_spyre/ops/eager.py`
   or `@register_fallback` in `torch_spyre/ops/fallbacks.py`.
3. **Removed / renamed ops** — Grep `torch_spyre/` for direct references
   to `aten.<name>` and confirm each still exists in the new PyTorch's
   `native_functions.yaml`.
4. **Inductor API changes** — `torch._inductor` internals may have changed.
   Watch for import errors or API mismatches in `torch_spyre/_inductor/`.
   `torch_spyre/_inductor/loop_scheduler.py` patches four `Scheduler`
   methods and depends on about two dozen more; `python3
   tools/diff_inductor_surface.py <old> <new>` lists the ones that changed
   (Step 10.6a). A loop that compiles but runs its body the wrong number of
   times is this, not an op bug.
5. **Deprecation warnings** — New deprecations may need filterwarnings entries
   in `pyproject.toml`.
5a. **Dynamo / guard API changes** — `torch._C._dynamo.guards.GuardManager`
   method signatures occasionally gain/lose arguments. Monkey-patches in
   `torch_spyre/_monkey_patch.py` (e.g. `TENSOR_MATCH` override calling
   `add_lambda_guard`) may need updating. Example: PyTorch 2.11 added a
   required `user_stack` parameter to `add_lambda_guard` — calls with the
   old 2-arg form fail at runtime with
   `TypeError: add_lambda_guard(): incompatible function arguments`.
   Fix: pass `guard.user_stack` (or `None`) as the third argument. Check
   signatures in `torch/_C/_dynamo/guards.pyi` after the upgrade and
   cross-reference against torch-spyre's patches.
   Also re-check `torch._dynamo.eval_frame._is_eager_on_nested_compile`, used
   by `spyre__copy_from` to avoid recursively compiling a device copy during
   compiler-internal tracing. This flag can be set while the Python dispatch
   key remains enabled, so it is distinct from `no_dispatch()`. Run
   `TestCopyFromD2DNestedCompile` in `test_copy_from_d2d_offsets.py` on supported
   patch releases; it exercises the private `_use_eager_on_nested_compile`
   context as well as the predicate.
5b. **Compile phase timing** — `torch_spyre/_inductor/torch_phases.py`
   wraps `ChromiumEventLogger.log_event_start` and `log_event_end` in
   `torch/_dynamo/utils.py` with `*args`, so a change in their positional
   order raises no error. Check that `event_name` is still the first
   argument of both and `metadata` the third of `log_event_start` (the
   wrapper reads `args[2]`). `tests/inductor/test_torch_phases.py` fails on
   a renamed phase or on metadata that is no longer read, but only on a
   runner that has the new torch.
5c. **Profiler spans for compile timing** — `TORCH_SPYRE_TIMING_TRACE` in
   `torch_spyre/_inductor/timing_recorder.py` uses two private names:
   `torch.autograd.profiler._is_profiler_enabled` and
   `torch._C._profiler._RecordFunctionFast(name, (), args)`. Both fail soft, so a
   rename or signature change drops the spans without an error;
   `TestProfilerSpans` in `tests/inductor/test_timing_recorder.py` runs a real
   profiler and is what fails. Also re-check what the sanitizer in `_span_arg`
   works around: an int outside int64 raising when the span opens, and string
   args written to the exported trace without escaping.
   `torch_spyre/execution/kernel_runner.py` (`SpyreSDSCKernelRunner.run`) also
   reads `torch.autograd.profiler._is_profiler_enabled`, with a `True` default,
   so a rename re-enables the per-launch `launch_jobplan:` record rather than
   dropping it; `tests/test_kernel_runner_launch_record.py` fails on a rename.
5d. **dbo-opt runs on exported traces** — `SPYRE_BACKEND_PASS_TIMING` in
   `torch_spyre/profiler/_dbo_opt_trace.py` uses two private names: it replaces
   `torch.profiler.profiler._KinetoProfile.export_chrome_trace` (which
   `tensorboard_trace_handler` also calls), and reads
   `prof.profiler.kineto_results.trace_start_ns()`, which must stay nanoseconds
   since the epoch. Both fail soft, so a move, a signature change or another
   clock drops the runs from traces without an error;
   `test_exported_trace_gets_the_runs` and `test_trace_start_is_on_the_epoch_clock`
   in `tests/profiler/test_dbo_opt_trace.py` run a real profiler and are what
   fail.
6. **Skipped-version accumulation** — If skipping versions, multiple breaking
   changes may compound. Consider reading PyTorch release notes for each
   skipped version to anticipate issues.
7. **Legacy codegen drift (pre-`faad75c` branches only)** — Old release
   branches that still contain the top-level `codegen/` pipeline may
   hit `IndexError` or `NameError` in `codegen_ops.py` generation due
   to changes in `RegistrationDeclarations.h` frontmatter or new C++
   types in schemas. See "Legacy" note under Step 3. On
   upstream/main and later this is a non-issue.
8. **Downstream C++ extensions must be rebuilt** — PyTorch's C++ ABI changes
   across minor versions. Any extension linked against `libtorch` /
   `libc10` (vllm `_C.abi3.so`, torchvision, torchaudio, custom kernels)
   must be rebuilt against the new PyTorch. See dedicated section below.
9. **Inductor IR shape changes** — torch-spyre's passes pattern-match
   upstream IR. Example (2.14, pytorch#184279): single-output
   `FallbackKernel`s stopped producing a `MultiOutputLayout` + `MultiOutput`
   and now carry a `FixedLayout` themselves. `propagate_layouts` skipped
   `FallbackKernel`, so the output never got a device layout and every
   consumer raised `<buf> does not have FixedTiledLayout`. When many
   unrelated ops fail with the same pass error, `git log` the upstream
   `torch/_inductor/ir.py` between the two tags for the node type involved.
10. **Test framework validation** — upstream `torch.testing` tightens
    checks. Example (2.14, pytorch#192648): generated test names may not
    contain `.`, which aborted collection of whole files (every OOT wrapper
    job failed at collection). Fixed centrally in `ParameterizedTestMeta`
    (`_safe_test_name`).
11. **Tests that depend on Dynamo/Inductor internals** — placeholder
    numbering (`arg0_1`, `arg1_1`) followed Dynamo's input order, which
    changed in 2.14; tests hard-coding generated buffer names broke (and
    one inverted assertion passed vacuously). Identify buffers by
    shape/role, not by number. Likewise `pytest.warns` records *every*
    warning raised in its block, so count by category.
12. **Upstream tests newly running on device** — the upstream-test configs
    (`tests/configs/upstream_tests/*.yaml`) list tests by name. When
    upstream drops `@onlyCPU` / `@onlyNativeDeviceTypes` or adds
    `device=` params, a test that "passed" trivially on CPU now runs on
    spyre. Diff the upstream test file between tags
    (`git diff v$OLD.0 v$NEW.0 -- test/<file>.py | grep -E "^[-+] +(@|def test_)"`)
    and move newly device-bound failures to `xfail` (or `skip` if they
    crash the process, since a crash kills the xdist worker and every
    remaining test in the file).

---

## Reference: GitHub Issue Template

When opening the upgrade issue:
```
Title: Upgrade to PyTorch $NEW
Labels: dependencies, good first issue

Body:
Upgrading to PT $NEW should be simple: update the dependency in
pyproject.toml, and updating the metadata files in eager codegen.
Sometimes things will break. This issue will track this.
```

See: https://github.com/torch-spyre/torch-spyre/issues/1315 (2.11 example)

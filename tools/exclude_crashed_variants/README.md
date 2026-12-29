# exclude_crashed_variants

Turns CI worker crashes, and with `--failures` test failures and errors, into
fixes to the upstream-beta test configs: it excludes just the variant (op or
dtype) that crashed or failed, only on the platform where it happened, keeps
the test's mode, and opens (or updates) one signed draft PR.

A test variant that crashes the pytest-xdist worker with a native signal
(SIGSEGV, SIGABRT, ...) can't be absorbed by `xfail`: CI reports it as
`FAILED ... worker 'gwN' crashed while running ...`. The fix is to exclude only
that variant and keep the test's mode, as #7416 did:

```yaml
        - names:
            - TestCommon::test_python_ref_executor
          mode: xfail
          edits:
            ops:
              exclude:
                - name: _refs_view_as_complex_executor_aten  # skip: float16 SIGABRT crashes the CI worker (#7141)
```

Run everything from the repository root. Needs Python with PyYAML and `regex`
(both in `requirements/dev.txt`), `git`, and for `--open-pr` the `gh` CLI.

## Input

| Input | Flag | Notes |
|---|---|---|
| A CI console log saved to a file | `--log [LABEL=]FILE` | e.g. `--log ppc64le=pytest.log --log s390x=s390x.log` |
| A Jenkins build URL | `--jenkins-url [LABEL=]URL` | reads `<URL>/consoleText`; needs `JENKINS_USER` and `JENKINS_TOKEN` in the environment |
| A list of crashed test ids (e.g. an issue's table) | `--list [LABEL=]FILE` | one file per platform; node ids (`test_ops__oot_wrapper.py::TestCommonSPYRE::test_x_spyre_float16`) or the dotted form (`test_ops__oot_wrapper.TestCommonSPYRE.test_x_spyre_float16`) |

**Label every input with its platform**: `ppc64le=` (also `power=`), `s390x=`
(also `z=`), `x86_64=` (also `x86=`), or a word in the label that names it
(`power-build-123=`). An exclude is then kept to the platforms its crashes were
seen on. A crash from an unlabelled input is excluded on **every** platform
(the script warns), as is everything with `--all-platforms`.

Also useful: `--issue N` puts a tracking issue into the config comments and the
PR, and `--pytorch-root PATH` (a local pytorch checkout) lets the script name
tests the configs don't list.

In a log, a test counts as crashed only when the log shows
`worker 'gwN' crashed while running <test>`, or `[gwN] node down` followed by
`[gwN] ... FAILED <test>`. Color codes, Jenkins timestamps and GitHub Actions
line prefixes are ignored. In a `--list`, every test id is taken as crashed.

### Failures (`--failures`)

Also handle tests that fail (`FAILED`) or error (pytest `ERROR`, e.g. a fixture
failing in setup) without crashing, from pytest's short summary
(`FAILED [0.02s] <test> - <message>`), whose message goes into the config
comment and the PR. Only `mandatory_success` tests are changed:

| In CI | Config change (on the platforms where it happened) |
|---|---|
| a variant fails or errors | exclude its op (or dtype), keep `mandatory_success` |
| a test with no variant fails or errors | `xfail` (pytest's xfail absorbs failures and setup errors; the test still runs and shows when it passes again) |
| a strict xfail now passes (`[XPASS(strict)]`) | not changed: reported, consider `mandatory_success` |
| an `xfail` or `skip` test is reported failed | not changed: reported (pytest would say XFAIL, so the log or the config is off) |

A crash wins over a failure of the same test, and crash excludes are kept even
where a test is xfailed (xfail can't absorb a crash). Failures can be real
regressions: the PR lists each with its message for the reviewer.

### What is not changed

As seen on the torch-spyre Jenkins builds:

- a variant whose dtype the target config doesn't run (not in its
  `global.supported_dtypes` and not in the entry's `dtypes.include`; each file
  runs under its own config's global, also in merged runs, #7144): reported as
  `DONE`, e.g. float64 / int16 / uint8 failures from a build whose config still
  ran those dtypes;
- failures that point at the machine, not the test: a device / RAS fault in
  the message (`"RAS"`, `/dev/vfio`, `StreamInErrorState`, ...), or the same
  message in 20+ tests: reported as `MANUAL` (one s390x build had 7,700 such
  errors);
- a test that would lose every dtype it runs to excludes becomes `xfail` on
  that platform (`skip` if a dtype crashed) instead, so it isn't silently
  switched off.

## Dry run (always first)

```bash
python3 tools/exclude_crashed_variants/crashed_variants.py \
    --log ppc64le=power.log --log s390x=s390x.log --issue 7141 \
    --pytorch-root <pytorch checkout> --json crash-excludes.json
```

It builds on the open crash-exclude PR if there is one (branch
`ci-crash-excludes` on your fork, into `main`; its excludes count as already
done), else on the latest `main` of `--repo` (default `torch-spyre/torch-spyre`).
It checks that out into a temporary worktree of this checkout (or
`--torch-spyre PATH`), edits the configs there, re-parses each edited config
(every other test must keep its mode and edits), runs the repo's pre-commit
hooks, prints the diff, and removes the worktree. Nothing is committed.

Only the upstream-beta configs (`tests/configs/upstream_tests_beta/*.yaml`) are
edited by default. Other configs can list the same test many times (e.g. one
per model), and a test id can't say which of them ran it; widen with
`--configs "tests/configs/**/*.yaml"` only when the crash clearly came from
those.

The output lists:

- `EDIT`: config, test, what is excluded, on which platforms, and the mode
  that is kept (or `-> skip` / `-> xfail` for a whole-test change);
- `MANUAL`: crashes and failures it will not edit, with the reason (the test is
  listed twice in one group or has several untagged entries; an existing
  platform entry covers platforms that crash differently; a failure that points
  at the machine; a test already `skip`; a test no config runs, or only a regex
  entry matches);
- `DONE`: already handled on `main` or in the open crash-exclude PR, or a
  variant the config doesn't run;
- the diff.

`--json FILE` writes the full plan. An edit's `platforms` lists the platforms
it applies to, and is empty (`[]`) when it applies to every platform.

## How a crash becomes an edit

- The op and dtype come from the test's method name exactly as the framework
  derives them (`oot_test_utilities._extract_op_name_from_method`,
  `oot_test_matching.extract_dtype_from_name`), so the exclude matches the
  crashing variant.
- A variant with an op gets `edits.ops.exclude: <op>` (all dtypes of that op,
  as in #7416); a variant with only a dtype gets `edits.dtypes.exclude: <dtype>`.
- A crashing test with no op or dtype variant (e.g.
  `test_dim_reduction_less_than_64_spyre`) has nothing narrower to exclude, so
  the whole test becomes `mode: skip` on the platforms where it crashed.
- **Some platforms** (the usual case): the test gets a sibling entry, a copy of
  its entry (same mode, tags and edits) plus the exclude, tagged
  `platform__<arch>`. On those platforms the framework uses the tagged entry
  instead of the untagged one (`oot_test_utilities._filter_entries_by_platform`);
  every other platform keeps running the variant. When a test's excludes come
  from different platforms, each platform gets its own entry, so tagged entries
  never overlap; a later crash on the same platform adds to its entry.
- **Every platform**: the exclude goes into the test's own entry; a test that
  shares a group with other tests is moved into its own group with the same
  mode and edits, so the others are not affected.
- A test not listed in its config gets a new entry with the config's
  `unlisted_test_mode` (only when that mode is not `skip`).

## Opening the PR

```bash
python3 tools/exclude_crashed_variants/crashed_variants.py <same inputs> --open-pr
```

It commits with `git commit -s -S` (it stops if `git config user.signingkey` is
not set, and refuses to push an unsigned commit) and pushes to the
`ci-crash-excludes` branch of your fork (`--fork-remote`, default `fork`;
`--branch` to change it):

- if a crash-exclude PR from that branch is open: a **new commit on it**, with
  an "Added <date>" section appended to its description;
- otherwise a **new draft PR** against `--repo`, whose description lists each
  change with its crash or failure message and the `MANUAL` items. An old branch
  left by a merged or closed PR is replaced, but only if it is unchanged since
  the script looked at it, so a concurrent run is never overwritten.

## Running it from Jenkins

The script needs no agent: it can run as a post step of the upstream-beta
Jenkins job, once per build, on that build's own pytest output.

1. In the test stage, save pytest's output: `... 2>&1 | tee pytest.log`.
2. After the tests, run it with the job's platform when the log shows a crash
   or failure:
  
```bash
   if grep -qE "crashed while running|node down|FAILED|ERROR" pytest.log; then
     python3 tools/exclude_crashed_variants/crashed_variants.py \
       --log ppc64le=pytest.log --failures --open-pr
   fi
   ```
  
(`--log s390x=pytest.log` on the s390x job. Use `if`, not `grep ... && ...`,
   so a build without crashes doesn't fail the step; the `grep` only decides
   whether to start the script, which decides what is a crash or a failure.
   Leave out `--open-pr` for a first trial: it then only prints the diff.)
3. The agent needs: a GitHub token that can push to the fork and open PRs
   (`gh auth`), the fork as a git remote of the checkout, a commit-signing key
   (`git config user.signingkey`), and Python with PyYAML and `regex`.

It exits 0 when there is nothing to change (every crash already handled, or the
build ran no tests), and non-zero when something needs a look: the log mentions
crashes it couldn't read, the log couldn't be downloaded completely (it retries
first), a check failed, there is no signing key, or the push was refused because
another run pushed first (the next build retries). New crashes are added to the
open crash-exclude PR as new commits, so the ppc64le and s390x jobs and later
builds all feed one PR, which a person reviews and merges.

## Modules

`crashed_variants.py` is the command; the other modules sit next to it and are
imported from this folder (like the other tools, it is not a package):

| Module | Does |
|---|---|
| `crashed_variants.py` | the command line: reads the input, picks the base (the open PR or `main`), applies and checks the edits, opens the PR |
| `crash_logs.py` | crashes and failures from console logs and test-id lists, the Jenkins download, platform labels, machine faults |
| `crash_naming.py` | op, dtype and test names, derived as the test framework does |
| `crash_configs.py` | reading the configs: file blocks, test entries, dtype rules, existing excludes |
| `crash_plan.py` | deciding the edits (`EDIT`, `MANUAL`, `DONE`) |
| `crash_edits.py` | editing the config YAML as text, so comments and layout survive, and verifying the result |
| `crash_pr.py` | git, the open crash-exclude PR, and its description |

## Tests

```bash
python -m pytest tests/test_exclude_crashed_variants.py
```

They need no Spyre device, torch or network: the configs are small fixtures,
and the log tests use excerpts of real pytest-xdist output and the CI output
pasted in #3653, kept in the test file. CI runs them through
`tests/configs/torch_spyre_tests/test_exclude_crashed_variants_config.yaml`.

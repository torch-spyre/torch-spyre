# Copyright 2026 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Decide the config edits for a set of crashes and failures.

``plan`` returns the edits, the items a human has to look at, and the items
that need no change (already excluded, or a dtype variant the config does not
run).
"""

from dataclasses import dataclass, field
from pathlib import Path

from crash_logs import crash_platforms, systemic_failures
from crash_naming import (
    base_test,
    DEFAULT_DEVICE,
    dtype_names,
    extract_dtype,
    extract_op,
    source_test_names,
    split_node,
)
from crash_configs import (
    canonical,
    entry_mode,
    excluded_items,
    platform_tags,
    config_blocks,
    CONFIG_GLOB,
    dtype_runs,
)


@dataclass
class Action:
    config: Path
    block: int
    name: str  # TestCommon::test_python_ref_executor
    items: dict  # kind (ops / dtypes) -> {excluded name: comment}
    mode: str
    how: str  # edit:    add the excludes to the test's entry
    # sibling: add a platform-tagged copy of the test's
    #          entry with the excludes
    # new:     the test is unlisted; add an entry
    platforms: tuple = ()  # () = every platform, else ('platform__ppc64le', ...)
    crashes: list = field(default_factory=list)
    new_mode: str | None = None  # skip / xfail: the whole test changes mode (no
    mode_note: str | None = None  # variant to exclude), with this comment

    def describe(self):
        where = (
            " on " + ", ".join(t[len("platform__") :] for t in self.platforms)
            if self.platforms
            else ""
        )
        if self.new_mode:
            extra = ""
            if self.items:
                parts = [f"{k[:-1]} {', '.join(v)}" for k, v in self.items.items()]
                extra = f", and exclude {'; '.join(parts)} (crash)"
            return (
                f"{self.new_mode} the whole test{where} (no op/dtype variant to "
                f"exclude){extra}"
            )
        parts = [
            f"{kind[:-1]} {', '.join(names)}" for kind, names in self.items.items()
        ]
        return f"exclude {'; '.join(parts)}{where}"


SKIP = ("mode", "skip")  # plan's keys for "skip / xfail the whole test"


XFAIL = ("mode", "xfail")


WHOLE = (SKIP, XFAIL)


def plan(
    crashes,
    root,
    pytorch_root=None,
    device=DEFAULT_DEVICE,
    issue=None,
    all_platforms=False,
    configs=CONFIG_GLOB,
):
    """(actions, manual, done): the config edits for the crashes, the crashes a
    human has to handle, and the crashes that are already excluded (each with
    the reason).

    Platforms: each exclude is kept to the platforms its crashes were seen on.
    Per test, when all its excludes share one set of platforms they go into one
    entry tagged with those platforms; otherwise into one entry per platform
    (holding that platform's excludes), so tagged entries never overlap. On a
    tagged platform the framework uses the tagged entry instead of the test's
    untagged one, so the tagged entry is a copy of it plus the excludes. A crash
    that names no platform (or --all-platforms) is excluded everywhere, in the
    test's untagged entry; then that test's other excludes go there too."""
    dtypes = dtype_names(root)
    blocks = config_blocks(root, configs)
    manual = []
    tests = {}  # (config, block, name) -> what that test needs
    systemic = systemic_failures(crashes)
    for c in crashes.values():
        stem, cls, meth = split_node(c.node, device)
        mine = [b for b in blocks if b.path.endswith(f"/{stem}.py")]
        if not mine:
            manual.append((c, f"no test config runs {stem}.py"))
            continue
        listed = [
            g_name
            for b in mine
            for g in b.groups
            for g_name in (g.get("names") or [])
            if g_name.startswith(cls + "::")
        ]
        # The test the variant was instantiated from: the longest matching name
        # among the pytorch source's test methods and the config's names (a
        # shorter listed test, e.g. test_lazy_clone, can prefix the real one,
        # test_lazy_clone_view_materialize, so the source matters).
        cands = {n.split("::", 1)[1] for n in listed} | set(
            source_test_names(pytorch_root, stem, cls)
        )
        base = base_test(meth, cands)
        if not base:
            manual.append((c, f"cannot tell which test {meth} was instantiated from"))
            continue
        name = f"{cls}::{base}"
        if c.kind == "xpass":
            manual.append(
                (
                    c,
                    f"{name} is a strict xfail that now passes: consider making "
                    "it mandatory_success",
                )
            )
            continue
        op, dtype = extract_op(meth, base, device), extract_dtype(meth, dtypes)
        if op:
            kind, item = "ops", op
        elif dtype:
            kind, item = "dtypes", dtype
        elif c.kind in ("failed", "error"):
            # a failure or setup error with nothing narrower to exclude: xfail the
            # test (pytest's xfail absorbs both, the test still runs, and it
            # shows when it passes again)
            kind, item = XFAIL
        else:
            # a crash with nothing narrower to exclude: skip the whole test (xfail
            # can't absorb a crash), on the platforms where it happened
            kind, item = SKIP
        plats = crash_platforms(c, all_platforms)  # () = every platform
        found = False
        for b in mine:
            groups = [g for g in b.groups if name in (g.get("names") or [])]
            if not groups and b.unlisted == "skip":
                continue
            found = True
            t = tests.setdefault(
                (str(b.config), b.index, name),
                {"block": b, "groups": groups, "items": {}, "crashes": []},
            )
            i = t["items"].setdefault(
                (kind, item),
                {
                    "plats": set(),
                    "all": False,
                    "dtypes": set(),
                    "signals": set(),
                    "crashes": [],
                    "kinds": set(),
                    "messages": set(),
                },
            )
            i["kinds"].add(c.kind)
            if c.message:
                i["messages"].add(c.message)
            if c not in i["crashes"]:
                i["crashes"].append(c)
            if plats:
                i["plats"].update(plats)
            else:
                i["all"] = True
            if dtype and kind == "ops":
                i["dtypes"].add(dtype)
            if c.kind == "crash" and c.signal != "worker crash":
                i["signals"].add(c.signal)
            t["crashes"].append(c)
        if not found:
            manual.append(
                (
                    c,
                    f"{name} is not listed and its config skips unlisted "
                    "tests (a regex entry may run it)",
                )
            )

    actions, done = [], []
    for (config, index, name), t in tests.items():
        b, groups, crashes_t, items = t["block"], t["groups"], t["crashes"], t["items"]
        why = None
        if any((g.get("names") or []).count(name) > 1 for g in groups):
            why = f"{name} is listed twice in one group of {b.config}"
        untagged = [g for g in groups if not platform_tags(g)]
        tagged = [g for g in groups if platform_tags(g)]
        if len(untagged) > 1:
            why = f"{name} has several untagged entries in {b.config}: edit by hand"
        if why:
            manual += [(c, why) for c in crashes_t]
            continue
        base_entry = untagged[0] if untagged else None
        unlisted = {"mode": b.unlisted}

        def entry_on(p):
            """The entry the framework uses for this test on platform p: its
            entry tagged for p, else the untagged one (None if ambiguous)."""
            tg = [g for g in tagged if f"platform__{p}" in platform_tags(g)]
            if len(tg) > 1:
                return None
            return tg[0] if tg else (base_entry or unlisted)

        def is_excluded(g, kind, item):
            if (kind, item) == SKIP:
                return entry_mode(g) == "skip"
            if (kind, item) == XFAIL:
                return entry_mode(g) in ("xfail", "skip")
            ex = excluded_items(g, kind)
            return item in ex or (
                kind == "ops" and any(item.startswith(e + "_") for e in ex)
            )

        # What still needs excluding, judged per platform on the entry the
        # framework actually uses there (so excludes already made in separate
        # platform entries count).
        need, every, stop = {}, [], False
        for k, i in items.items():
            plats = None if i["all"] else sorted(i["plats"])
            entries = (
                ([base_entry or unlisted] + tagged)
                if plats is None
                else [entry_on(p) for p in plats]
            )
            if any(g is None for g in entries):
                manual += [
                    (
                        c,
                        f"{name}: several platform entries apply on one platform in "
                        f"{b.config}: edit by hand",
                    )
                    for c in i["crashes"]
                ]
                stop = True
                break
            if k not in WHOLE and any(entry_mode(g) == "skip" for g in entries):
                manual += [
                    (c, f"{name} is already skip in {b.config}") for c in i["crashes"]
                ]
                continue
            # The checks below run in this order: a variant the config doesn't
            # run needs nothing, whatever made it fail; a machine fault is
            # reported as one before the mode check, so its reason isn't hidden
            # behind "is xfail but reported failed".
            #
            # variants of a dtype the config doesn't run (not in its supported
            # dtypes) need no exclude: e.g. a float64 crash on a build whose
            # config still ran float64
            vdtypes = (
                {k[1]}
                if k[0] == "dtypes"
                else set(i["dtypes"])
                if k[0] == "ops"
                else set()
            )
            if (
                vdtypes
                and not any(
                    dtype_runs(g, d, b.global_dtypes) for g in entries for d in vdtypes
                )
                and not all(is_excluded(g, *k) for g in entries)
            ):
                done += [
                    (
                        c,
                        f"{name} does not run {', '.join(sorted(vdtypes))} in {b.config} "
                        f"(not in its supported dtypes), so nothing to exclude",
                    )
                    for c in i["crashes"]
                ]
                continue
            if "crash" not in i["kinds"] and all(
                c.node in systemic for c in i["crashes"]
            ):
                manual += [
                    (c, systemic[c.node] + ": check the run, not the config")
                    for c in i["crashes"]
                ]
                continue
            if "crash" not in i["kinds"] and any(
                entry_mode(g) != "mandatory_success" for g in entries
            ):
                # pytest reports an xfail test's failure or setup error as XFAIL,
                # so FAILED/ERROR here means a stale log or a different config
                manual += [
                    (
                        c,
                        f"{name} is {entry_mode(entries[0])} but reported "
                        f"{c.kind}: check by hand",
                    )
                    for c in i["crashes"]
                ]
                continue
            if plats is None:
                if all(is_excluded(g, *k) for g in entries):
                    what = (
                        f"the whole test is already {k[1]}"
                        if k in WHOLE
                        else f"{k[1]} is already excluded"
                    )
                    done += [
                        (c, f"{what} for {name} in {b.config}") for c in i["crashes"]
                    ]
                else:
                    every.append(k)
                continue
            missing = [p for p, g in zip(plats, entries) if not is_excluded(g, *k)]
            if not missing:
                what = (
                    f"the whole test is already {k[1]}"
                    if k in WHOLE
                    else f"{k[1]} is already excluded"
                )
                done += [
                    (c, f"{what} for {name} on {', '.join(plats)} in {b.config}")
                    for c in i["crashes"]
                ]
            for p in missing:
                need.setdefault(p, set()).add(k)
        if stop or (not every and not need):
            continue
        # A whole-test skip covers every exclude on the same platforms; a
        # whole-test xfail covers the excludes of failures, but not of crashes
        # (xfail can't absorb a crash).
        crash_keys = {k for k, i in items.items() if "crash" in i["kinds"]}

        def reduce(ks):
            ks = set(ks)
            if SKIP in ks:
                return {SKIP}
            if XFAIL in ks:
                return {XFAIL} | (ks & crash_keys)
            return ks

        need = {p: reduce(ks) for p, ks in need.items()}
        if every:
            every = sorted(reduce(every))
        if SKIP in every:
            need = {}
        elif every and any(ks & set(WHOLE) for ks in need.values()):
            manual += [
                (
                    c,
                    f"{name}: fails everywhere and needs a mode change on some "
                    "platforms: edit by hand",
                )
                for c in crashes_t
            ]
            continue
        # the entries to write: (how, entry it starts from, platform tags, excludes)
        targets = []
        if every:
            if tagged:
                manual += [
                    (
                        c,
                        f"{name} has platform-specific entries in {b.config}, so an "
                        "everywhere-exclude would not reach them: edit by hand",
                    )
                    for c in crashes_t
                ]
                continue
            keys = sorted(
                set(every) | set().union(*need.values()) if need else set(every)
            )
            targets.append(
                ("edit" if base_entry else "new", base_entry or unlisted, (), keys)
            )
        else:
            covered, bad = set(), False
            for g in tagged:  # add to an existing platform entry
                ps = [tg[len("platform__") :] for tg in platform_tags(g)]
                wants = {frozenset(need.get(p, ())) for p in ps}
                covered |= set(ps)
                if wants == {frozenset()}:
                    continue
                if len(wants) > 1:  # its platforms need different excludes
                    bad = True
                    break
                targets.append(("edit", g, platform_tags(g), sorted(next(iter(wants)))))
            if bad:
                manual += [
                    (
                        c,
                        f"{name}: an existing platform entry in {b.config} covers "
                        "platforms that crash differently: edit by hand",
                    )
                    for c in crashes_t
                ]
                continue
            rest = {}  # platforms without an entry yet
            for p, ks in sorted(need.items()):
                if p not in covered:
                    rest.setdefault(frozenset(ks), []).append(p)
            for ks, ps in rest.items():
                tagset = tuple(f"platform__{p}" for p in sorted(ps))
                targets.append(
                    (
                        "sibling" if base_entry else "new",
                        base_entry or unlisted,
                        tagset,
                        sorted(ks),
                    )
                )
        for how, ref, tagset, keys in targets:
            # Excluding every dtype the entry runs turns the test off without
            # saying so: change its mode instead (xfail for failures, which
            # keeps it running; skip when a dtype crashes).
            dkeys = [k for k in keys if k[0] == "dtypes"]
            if dkeys and not any(k in WHOLE for k in keys):
                inc = {
                    canonical(x["name"])
                    for x in (
                        ((ref.get("edits") or {}).get("dtypes") or {}).get("include")
                        or []
                    )
                    if isinstance(x, dict)
                }
                runs = inc or b.global_dtypes
                gone = {canonical(x) for x in excluded_items(ref, "dtypes")} | {
                    canonical(k[1]) for k in dkeys
                }
                if runs and set(runs) <= gone:
                    whole = (
                        SKIP
                        if any("crash" in items[k]["kinds"] for k in dkeys)
                        else XFAIL
                    )
                    merged = {
                        "plats": set(),
                        "all": False,
                        "dtypes": set(),
                        "signals": set(),
                        "crashes": [],
                        "kinds": set(),
                        "messages": set(),
                    }
                    for k in dkeys:
                        for f in ("signals", "kinds", "messages"):
                            merged[f] |= items[k][f]
                        merged["crashes"] += [
                            c for c in items[k]["crashes"] if c not in merged["crashes"]
                        ]
                    items[whole] = merged
                    rest = (
                        []
                        if whole == SKIP
                        else [
                            k
                            for k in keys
                            if k[0] != "dtypes" and "crash" in items[k]["kinds"]
                        ]
                    )
                    keys = [whole] + rest
            a = Action(
                b.config,
                b.index,
                name,
                {},
                entry_mode(ref),
                how,
                tuple(sorted(tagset)),
            )
            where = (
                " on " + ", ".join(tg[len("platform__") :] for tg in a.platforms)
                if a.platforms
                else ""
            )
            for kind, item in keys:
                i = items[(kind, item)]
                dts = ", ".join(sorted(i["dtypes"]))
                sig = ", ".join(sorted(i["signals"]))
                head = "xfail" if (kind, item) == XFAIL else "skip"
                if "crash" in i["kinds"]:
                    what = f"{sig + ' ' if sig else ''}crashes the CI worker{where}"
                else:
                    verb = "errors in CI" if i["kinds"] == {"error"} else "fails in CI"
                    msg = sorted(i["messages"])[0] if i["messages"] else ""
                    msg = (msg[:90] + "...") if len(msg) > 90 else msg
                    what = f"{verb}{where}" + (f": {msg}" if msg else "")
                note = f"{head}: {dts + ' ' if dts else ''}{what}"
                if issue:
                    note += f" (#{issue})"
                if (kind, item) in WHOLE:
                    a.new_mode, a.mode_note = item, note
                else:
                    a.items.setdefault(kind, {})[item] = note
                for c in i["crashes"]:
                    if c not in a.crashes:
                        a.crashes.append(c)
            actions.append(a)
    return actions, manual, done

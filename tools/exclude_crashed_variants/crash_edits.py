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

"""Apply planned edits to config YAML as text, and verify the result.

The configs are edited as text, not re-dumped, so their comments and layout
survive. ``verify`` re-parses every edited config and checks that each planned
exclude, mode and platform tag is in place.
"""

import json

import regex as re
import yaml

from crash_configs import (
    DEFAULT_UNLISTED_MODE,
    entry_mode,
    excluded_items,
    platform_tags,
)


# ---------------------------------------------------------------------------
# 4. Text edits that keep the configs' comments and layout
# ---------------------------------------------------------------------------
def _indent(line):
    return len(line) - len(line.lstrip(" "))


def _is_content(line):
    s = line.strip()
    return bool(s) and not s.startswith("#")


def _block_range(lines, index):
    """[start, end) of the index-th `- path:` block of the files list."""
    starts = [i for i, ln in enumerate(lines) if re.match(r"^\s*- path:", ln)]
    if index >= len(starts):
        raise ValueError("files block not found")
    start = starts[index]
    end = starts[index + 1] if index + 1 < len(starts) else len(lines)
    # the block also ends where the files list does (e.g. at `global:`)
    item = _indent(lines[start])
    for k in range(start + 1, end):
        if _is_content(lines[k]) and _indent(lines[k]) < item:
            return start, k
    return start, end


def _group_bounds(lines, i_name):
    """(names line, last content line, group indent) of the group around a name."""
    j = i_name
    while j >= 0 and not re.match(r"^\s*- names:\s*(#.*)?$", lines[j]):
        j -= 1
    if j < 0:
        raise ValueError("group start not found")
    g = _indent(lines[j])
    last = j
    for k in range(j + 1, len(lines)):
        if not lines[k].strip():
            continue
        if _is_content(lines[k]) and _indent(lines[k]) <= g:
            break
        if _is_content(lines[k]):
            last = k
    return j, last, g


def _child_end(lines, start, end, indent):
    """Last line of the sub-block that starts at `start` (lines deeper than indent)."""
    last = start
    for k in range(start + 1, end + 1):
        if _is_content(lines[k]) and _indent(lines[k]) <= indent:
            break
        if _is_content(lines[k]):
            last = k
    return last


def _find(group, pat, a=0, b=None):
    b = len(group) - 1 if b is None else b
    return next((k for k in range(a, b + 1) if re.match(pat, group[k])), None)


def _group_tags(group, g):
    """The platform__ tags of a group, from its lines."""
    i = _find(group, rf"^{' ' * (g + 2)}tags:")
    if i is None:
        return ()
    m = re.match(r"^\s*tags:\s*\[(.*)\]", group[i])
    if m:
        tags = [t.strip().strip("'\"") for t in m.group(1).split(",") if t.strip()]
    else:
        tags = []
        for ln in group[i + 1 :]:
            if _is_content(ln) and _indent(ln) <= g + 2:
                break
            mm = re.match(r"^\s*-\s*([^\s#]+)", ln)
            if mm and _is_content(ln):
                tags.append(mm.group(1).strip("'\""))
    return tuple(sorted(t for t in tags if t.startswith("platform__")))


def _key_end(group, g, after_tags=True):
    """The line after which a new key of a group goes: the last line of its
    `names:` list, its `mode:` line and (after_tags) its `tags:` block, so the
    keys keep the repo's order `names:`, `mode:`, `tags:`, `edits:`. `mode:` is
    optional (the framework defaults it), so a group may have only names."""
    last = len(group) - 1
    ends = [_child_end(group, 0, last, g + 2)]  # the names list
    i_mode = _find(group, rf"^{' ' * (g + 2)}mode:")
    if i_mode is not None:
        ends.append(i_mode)
    i_tags = _find(group, rf"^{' ' * (g + 2)}tags:") if after_tags else None
    if i_tags is not None:
        ends.append(_child_end(group, i_tags, last, g + 2))
    return max(ends)


def add_excludes(group, g, kind, items):
    """Add `edits.<kind>.exclude` items to one group's lines (list of str)."""

    def pad(n):
        return " " * (g + n)

    item_lines = [f"{pad(8)}- name: {name}  # {note}" for name, note in items.items()]
    last = len(group) - 1
    i_edits = _find(group, rf"^{pad(2)}edits:\s*(#.*)?$")
    if i_edits is None:
        at = _key_end(group, g)
        new = [f"{pad(2)}edits:", f"{pad(4)}{kind}:", f"{pad(6)}exclude:"] + item_lines
        return group[: at + 1] + new + group[at + 1 :]
    e_end = _child_end(group, i_edits, last, g + 2)
    i_kind = _find(group, rf"^{pad(4)}{kind}:\s*(#.*)?$", i_edits, e_end)
    if i_kind is None:
        new = [f"{pad(4)}{kind}:", f"{pad(6)}exclude:"] + item_lines
        return group[: e_end + 1] + new + group[e_end + 1 :]
    k_end = _child_end(group, i_kind, e_end, g + 4)
    i_exc = _find(group, rf"^{pad(6)}exclude:\s*(#.*)?$", i_kind, k_end)
    if i_exc is None:
        return (
            group[: i_kind + 1]
            + [f"{pad(6)}exclude:"]
            + item_lines
            + group[i_kind + 1 :]
        )
    x_end = _child_end(group, i_exc, k_end, g + 6)
    return group[: x_end + 1] + item_lines + group[x_end + 1 :]


def add_tags(group, g, tags):
    """Add platform tags to a group: to its `tags:` list, or as a new one
    after its mode line, before any `edits:` (the layout torch-spyre's configs
    use)."""

    def pad(n):
        return " " * (g + n)

    i_tags = _find(group, rf"^{pad(2)}tags:")
    if i_tags is None:
        at = _key_end(group, g, after_tags=False)
        return (
            group[: at + 1]
            + [f"{pad(2)}tags:"]
            + [f"{pad(4)}- {t}" for t in tags]
            + group[at + 1 :]
        )
    m = re.match(r"^(\s*tags:\s*)\[(.*)\](.*)$", group[i_tags])
    if m:
        old = [t.strip() for t in m.group(2).split(",") if t.strip()]
        return (
            group[:i_tags]
            + [f"{m.group(1)}[{', '.join(old + list(tags))}]{m.group(3)}"]
            + group[i_tags + 1 :]
        )
    t_end = _child_end(group, i_tags, len(group) - 1, g + 2)
    return group[: t_end + 1] + [f"{pad(4)}- {t}" for t in tags] + group[t_end + 1 :]


def _own_group(group, g, name_line):
    """A copy of a group with only `name_line` as its names (same mode, tags
    and edits)."""
    own, in_names = [], False
    for k, ln in enumerate(group):
        if k == 0:
            own.append(ln)
            in_names = True
            continue
        if in_names and _indent(ln) == g + 4 and ln.strip().startswith("- "):
            continue
        if in_names and _is_content(ln) and _indent(ln) <= g + 2:
            own.append(name_line)
            in_names = False
        if not in_names:
            own.append(ln)
    if in_names:  # the group is only its names (`mode:` left to its default)
        own.append(name_line)
    return own


def _count_names(group, g):
    """Number of test names in a group's `names:` list."""
    n = 0
    for ln in group[1:]:
        if _is_content(ln) and _indent(ln) <= g + 2:
            break
        if _is_content(ln) and _indent(ln) == g + 4 and ln.strip().startswith("- "):
            n += 1
    return n


def set_mode(group, g, mode, note):
    """Change a group's mode, with the reason as the line's comment (or add the
    mode line, after the names, when the group leaves `mode:` to its default)."""
    line = f"{' ' * (g + 2)}mode: {mode}  # {note}"
    i = _find(group, rf"^{' ' * (g + 2)}mode:")
    if i is None:
        at = _key_end(group, g, after_tags=False)
        return group[: at + 1] + [line] + group[at + 1 :]
    return group[:i] + [line] + group[i + 1 :]


def _with_excludes(group, g, a):
    if a.new_mode:
        group = set_mode(group, g, a.new_mode, a.mode_note)
    for kind, items in a.items.items():
        group = add_excludes(group, g, kind, items)
    return group


def _expand_inline_names(lines, start, end, name):
    """Rewrite `- names: [A, B]` as a block list, for the groups in [start, end)
    that list `name`, so they can be edited line by line (same YAML)."""
    out = lines[:start]
    for k in range(start, end):
        m = re.match(r"^(\s*)- names:\s*\[(.*)\]\s*(#.*)?$", lines[k])
        names = [n.strip().strip("'\"") for n in m.group(2).split(",")] if m else []
        if m and name in names:
            g = len(m.group(1))
            out.append(f"{' ' * g}- names:" + (f"  {m.group(3)}" if m.group(3) else ""))
            out += [f"{' ' * (g + 4)}- {n}" for n in names if n]
        else:
            out.append(lines[k])
    return out + lines[end:]


def _add_tests_list(lines, start, end):
    """Give a files block that has no `tests:` list an empty one; returns
    (lines, index of the new `tests:` line)."""
    key_indent = _indent(lines[start]) + 2  # `- path:` -> its keys
    last = max([k for k in range(start, end) if _is_content(lines[k])] or [start])
    new = lines[: last + 1] + [f"{' ' * key_indent}tests:"] + lines[last + 1 :]
    return new, last + 1


def apply_action(text, a):
    """The config text with one action applied."""
    lines = text.split("\n")
    start, end = _block_range(lines, a.block)
    lines = _expand_inline_names(lines, start, end, a.name)
    start, end = _block_range(lines, a.block)
    if a.how == "new":
        i_tests = next(
            (
                k
                for k in range(start, end)
                if re.match(r"^\s*tests:\s*(#.*)?$", lines[k])
            ),
            None,
        )
        if i_tests is None:
            if any(
                re.match(r"^\s*tests:\s*\[\s*\]", lines[k]) for k in range(start, end)
            ):
                raise ValueError("block has an inline empty tests list: edit by hand")
            lines, i_tests = _add_tests_list(lines, start, end)
            start, end = _block_range(lines, a.block)
        first = next(
            (k for k in range(i_tests + 1, end) if re.match(r"^\s*- names:", lines[k])),
            None,
        )
        g = _indent(lines[first]) if first is not None else _indent(lines[i_tests]) + 2
        last = max(
            [k for k in range(i_tests, end) if _is_content(lines[k])] or [i_tests]
        )
        group = [
            f"{' ' * g}- names:",
            f"{' ' * (g + 4)}- {a.name}",
            f"{' ' * (g + 2)}mode: {a.mode}",
        ]  # set_skip rewrites it for a skip
        new = _with_excludes(group, g, a)
        if a.platforms:
            new = add_tags(new, g, a.platforms)
        return "\n".join(lines[: last + 1] + new + lines[last + 1 :])
    # the entry to start from: the tagged one for an edit of a platform entry,
    # the untagged one otherwise
    want = tuple(sorted(a.platforms)) if a.how == "edit" else ()
    pat = re.compile(rf"^\s*- {re.escape(a.name)}\s*(#.*)?$")
    hits = []
    for k in range(start, end):
        if pat.match(lines[k]):
            j, last, g = _group_bounds(lines, k)
            if _group_tags(lines[j : last + 1], g) == want:
                hits.append((k, j, last, g))
    if len(hits) != 1:
        raise ValueError(f"{a.name}: {len(hits)} entries found, expected 1")
    i_name, j, last, g = hits[0]
    group = lines[j : last + 1]
    if a.how == "sibling":
        # a platform-tagged copy right after the untagged entry, which stays
        own = _with_excludes(_own_group(group, g, lines[i_name]), g, a)
        own = add_tags(own, g, a.platforms)
        return "\n".join(lines[: last + 1] + own + lines[last + 1 :])
    if _count_names(group, g) <= 1:
        return "\n".join(lines[:j] + _with_excludes(group, g, a) + lines[last + 1 :])
    # Shared group: move the test into its own group (same mode and edits)
    # right after it, as torch-spyre PR #7416 does.
    rest = [ln for k, ln in enumerate(group) if j + k != i_name]
    own = _with_excludes(_own_group(group, g, lines[i_name]), g, a)
    return "\n".join(lines[:j] + rest + own + lines[last + 1 :])


def entry_map(text, index):
    """(name, platform tags) -> (mode, ops excludes, dtype excludes, the rest)
    for one files block."""
    cfg = yaml.safe_load(text) or {}
    f = cfg["test_suite_config"]["files"][index]
    out = {}
    for g in f.get("tests") or []:
        edits = dict(g.get("edits") or {})
        other = {k: v for k, v in edits.items() if k not in ("ops", "dtypes")}
        for kind in ("ops", "dtypes"):
            kv = dict(edits.get(kind) or {})
            kv.pop("exclude", None)
            if kv:
                other[kind] = kv
        rest = {
            k: v for k, v in g.items() if k not in ("names", "mode", "edits", "tags")
        }
        plain_tags = sorted(
            str(t) for t in (g.get("tags") or []) if not str(t).startswith("platform__")
        )
        if plain_tags:
            rest["tags"] = plain_tags
        for n in g.get("names") or []:
            out[(n, platform_tags(g))] = (
                entry_mode(g),
                frozenset(excluded_items(g, "ops")),
                frozenset(excluded_items(g, "dtypes")),
                json.dumps([other, rest], sort_keys=True, default=str),
            )
    return out, f.get("unlisted_test_mode", DEFAULT_UNLISTED_MODE)


def verify(before, after, actions_for_file):
    """Every entry keeps its mode and edits, except the targets, which gain
    exactly the intended excludes (and a platform-tagged copy, for platform-
    scoped excludes). Returns a list of problems."""
    problems = []
    by_block = {}
    for a in actions_for_file:
        by_block.setdefault(a.block, []).append(a)
    empty = json.dumps([{}, {}], sort_keys=True)
    for index, acts in by_block.items():
        old, unlisted = entry_map(before, index)
        new, _ = entry_map(after, index)
        want = {}
        for a in acts:
            dst = (a.name, tuple(sorted(a.platforms)))
            src = dst if a.how == "edit" else (a.name, ())
            if a.how == "new":
                base = (a.mode, frozenset(), frozenset(), empty)
            elif src in old:
                base = old[src]
            else:
                problems.append(
                    f"block {index}: {a.name}: no entry {src[1] or '(untagged)'} before"
                )
                continue
            mode, ops, dts, other = want.get(dst, base)
            if a.new_mode:
                mode = a.new_mode
            ops = ops | set(a.items.get("ops", {}))
            dts = dts | set(a.items.get("dtypes", {}))
            want[dst] = (mode, frozenset(ops), frozenset(dts), other)
        for key in set(old) | set(new) | set(want):
            expect = want.get(key, old.get(key))
            got = new.get(key)
            if got != expect:
                problems.append(
                    f"block {index}: {key[0]} {key[1] or ''}: expected "
                    f"{expect[:3] if expect else None}, got {got[:3] if got else None}"
                )
    return problems

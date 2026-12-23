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

"""gh_prs run sequences against real chdb tables: whatever failed is read again, and nothing is lost.

A fake GitHub holds a known set of PRs; random runs (poll, reconcile, backfill) fail at random places, the
clock steps, PRs are updated while a window is being paged and one second can hold more PRs than search
lists. After clean polls every PR must be stored at its latest updatedAt, except those in a recorded
truncated second, and the open-truncation view must agree with a model of what was covered since."""

import os
import random
from datetime import datetime, timedelta, timezone

import pytest
from gh_prs_fixture import FakeGitHub
from spyre_clickhouse_ingest import gh_prs
from spyre_clickhouse_ingest.apply_schema import SCHEMA_DIR, SchemaApplier
from spyre_clickhouse_ingest.gh_prs import GraphQLError, RateStop
from test_gh_prs_chdb import ChdbStore, _pr, _run

UTC = timezone.utc
T0 = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)
SEEDS = int(os.environ.get("GH_PRS_SEEDS", "300"))
CAP = 4


@pytest.fixture
def store():
    session = pytest.importorskip("chdb.session").Session()
    for stmt in SchemaApplier.statements(
        (SCHEMA_DIR / "92-gh-pull-requests.sql").read_text()
    ):
        session.query(stmt)
    yield ChdbStore(session)
    session.close()


def _iso(when):
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def test_an_older_failed_window_is_not_forgotten_by_a_later_failing_run(store):
    prs = [_pr(1, "2026-02-20T00:00:00Z"), _pr(2, "2026-02-25T00:00:00Z")]
    _run(store, FakeGitHub({"org/a": prs}), max_catchup_days=60)
    _run(store, FakeGitHub({"org/a": prs}, lie=1), now=T0 + timedelta(hours=1))
    _run(store, FakeGitHub({"org/a": prs}, lie=1), mode="reconcile", now=T0 + timedelta(hours=2), days=3)  # fmt: skip
    _run(store, FakeGitHub({"org/a": prs}, lie=1), mode="backfill", now=T0 + timedelta(hours=3), since=datetime(2026, 2, 28, tzinfo=UTC))  # fmt: skip
    f = FakeGitHub({"org/a": prs})
    assert _run(store, f, now=T0 + timedelta(hours=4)) == 0
    assert (
        f.searches[0][1] == "2026-02-28T12:00:00Z"
    )  # from the last clean poll, not from a failure's window
    f2 = FakeGitHub({"org/a": prs})
    _run(store, f2, now=T0 + timedelta(hours=5))
    assert f2.searches[0][1] == "2026-02-28T16:00:00Z"


def test_a_truncated_second_advances_the_poll_and_later_polls_skip_it(
    store, monkeypatch
):
    monkeypatch.setattr(gh_prs, "SEARCH_CAP", 2)
    burst = [_pr(n, "2026-03-01T10:00:00Z") for n in range(1, 5)]
    prs = burst + [_pr(5, "2026-03-01T11:00:00Z")]
    codes, starts = [], []
    for i in range(4):
        f = FakeGitHub({"org/a": prs})
        codes.append(_run(store, f, now=T0 + timedelta(hours=i), max_catchup_days=60))
        starts.append(f.searches[0][1])
    assert codes == [2, 0, 0, 0]  # recorded once, then cut out of the overlap
    assert store.rows("SELECT DISTINCT number FROM gh_pull_requests") == [{"number": 5}]
    assert store.rows("SELECT toString(sec) AS s, pr_count FROM v_gh_pr_open_truncations") == [
        {"s": "2026-03-01 10:00:00", "pr_count": 4}
    ]  # fmt: skip
    # a reconcile cuts the known second like a poll: it ends ok and the second stays open
    assert _run(store, FakeGitHub({"org/a": prs}), mode="reconcile", now=T0 + timedelta(hours=5), days=2) == 0  # fmt: skip
    assert len(store.rows("SELECT 1 FROM v_gh_pr_open_truncations")) == 1
    # a second not yet known still ends the reconcile truncated
    prs += [_pr(n, "2026-03-01T10:30:00Z") for n in range(6, 10)]
    assert _run(store, FakeGitHub({"org/a": prs}), mode="reconcile", now=T0 + timedelta(hours=6), days=2) == 2  # fmt: skip
    assert {r["s"] for r in store.rows("SELECT toString(sec) AS s FROM v_gh_pr_open_truncations")} == {"2026-03-01 10:00:00", "2026-03-01 10:30:00"}  # fmt: skip


def test_a_covering_backfill_that_finishes_ok_closes_the_truncation(store, monkeypatch):
    monkeypatch.setattr(gh_prs, "SEARCH_CAP", 2)
    burst = [_pr(n, "2026-03-01T10:00:00Z") for n in range(1, 5)]
    assert _run(store, FakeGitHub({"org/a": burst}), max_catchup_days=60) == 2
    assert len(store.rows("SELECT 1 FROM v_gh_pr_open_truncations")) == 1
    burst[:] = [
        _pr(n, "2026-03-01T10:00:00Z") for n in range(1, 3)
    ]  # the second now fits
    assert _run(store, FakeGitHub({"org/a": burst}), mode="backfill", now=T0 + timedelta(hours=1), since=datetime(2026, 2, 28, tzinfo=UTC)) == 0  # fmt: skip
    assert store.rows("SELECT 1 FROM v_gh_pr_open_truncations") == []


def test_a_pr_updated_while_its_window_is_paged_is_not_lost(store):
    prs = [_pr(n, f"2026-02-2{n}T00:00:00Z") for n in range(1, 8)]

    class Moves(FakeGitHub):
        def query(self, text, variables):
            res = super().query(text, variables)
            if (
                text == gh_prs.SEARCH_QUERY
                and variables["after"] == "2"
                and not getattr(self, "done", 0)
            ):
                self.done = 1
                prs[0]["updatedAt"] = (
                    "2026-03-02T00:00:00Z"  # leaves the window after being delivered
                )
            return res

    f = Moves({"org/a": prs}, page=2)
    assert _run(store, f, max_catchup_days=60) == 0
    assert {
        r["number"] for r in store.rows("SELECT number FROM gh_pull_requests")
    } >= set(range(2, 8))


class Injected(Exception):
    pass


class FlakyStore(ChdbStore):
    """Counts inserts per run, fails the chosen one, and keeps any constraint violation the collector swallowed."""

    def __init__(self, session):
        super().__init__(session)
        self.calls, self.fail_at, self.violations = 0, None, []

    def insert(self, table, rows, column_names=None, database=None, **kw):
        self.calls += 1
        if self.calls == self.fail_at:
            raise Injected("write")
        try:
            return super().insert(table, rows, column_names, database, **kw)
        except Exception as err:
            if "onstraint" in str(err):
                self.violations.append(str(err)[:200])
            raise


class Source(FakeGitHub):
    """Fails or stops at the n-th search request, or updates a PR while it is being paged."""

    def __init__(self, prs, **kw):
        super().__init__(prs, page=2, **kw)
        self.fail_at = self.stop_at = self.move_at = None
        self.mover = None
        self.n = 0

    def query(self, text, variables):
        if text == gh_prs.SEARCH_QUERY:
            self.n += 1
            if self.n == self.fail_at:
                raise GraphQLError("network")
            if self.n == self.stop_at:
                raise RateStop("limit")
            if self.n == self.move_at and self.mover:
                self.mover()
        return super().query(text, variables)


def _recorded_seconds(rows):
    out = set()
    for r in rows:
        for item in (r["t"] or "").split(","):
            if item:
                out.add(item.rpartition(":")[0])
    return out


def _one_seed(seed, monkeypatch):
    rng = random.Random(seed)
    monkeypatch.setattr(gh_prs, "SEARCH_CAP", CAP)
    session = pytest.importorskip("chdb.session").Session()
    try:
        for stmt in SchemaApplier.statements(
            (SCHEMA_DIR / "92-gh-pull-requests.sql").read_text()
        ):
            session.query(stmt)
        _sequence(seed, rng, FlakyStore(session))
    finally:
        session.close()


def _sequence(seed, rng, st):
    nodes, listing = {}, []
    src = Source({"org/a": listing})
    clock, nxt = T0 - timedelta(days=3), 1

    def put(number, when):
        nodes[number] = _pr(number, _iso(when))
        listing[:] = list(nodes.values())

    recorded_runs = []
    for step in range(rng.randint(8, 16)):
        clock += rng.choice(
            [
                timedelta(minutes=5),
                timedelta(hours=1),
                timedelta(hours=7),
                timedelta(days=1),
                timedelta(days=3),
            ]
        )
        for _ in range(rng.randint(0, 3)):
            if nodes and rng.random() < 0.4:
                put(rng.choice(list(nodes)), clock)
            else:
                put(nxt, clock)
                nxt += 1
        if rng.random() < 0.2:  # one second with more PRs than search lists
            for _ in range(CAP + rng.randint(1, 3)):
                put(nxt, clock)
                nxt += 1
        now = clock + rng.choice(
            [timedelta(0), timedelta(0), timedelta(minutes=-50), timedelta(minutes=50)]
        )
        mode = rng.choices(["poll", "reconcile", "backfill"], [7, 2, 1])[0]
        src.n, src.fail_at, src.stop_at, src.move_at, st.calls, st.fail_at = (
            0,
            None,
            None,
            None,
            0,
            None,
        )
        src.lie = 0
        fault = rng.choice([None, None, "search", "stop", "lie", "write", "move"])
        k = rng.randint(1, 5)
        if fault == "search":
            src.fail_at = k
        elif fault == "stop":
            src.stop_at = k
        elif fault == "lie":
            src.lie = 1
        elif fault == "write":
            st.fail_at = k
        elif fault == "move" and nodes:
            victim = rng.choice(list(nodes))
            src.move_at, src.mover = (
                k,
                (lambda v=victim, c=clock: put(v, c + timedelta(seconds=30))),
            )
        kw = {"days": rng.randint(1, 40)} if mode == "reconcile" else {}
        if mode == "backfill":
            kw["since"] = datetime(2026, 2, 1, tzinfo=UTC) + timedelta(
                days=rng.randint(
                    0, max(0, (now - datetime(2026, 2, 1, tzinfo=UTC)).days - 1)
                )
            )
        code = _run(st, src, mode=mode, now=now, max_catchup_days=60, **kw)
        assert code in (0, 2, 4), (seed, step, code)
        recorded_runs.append((mode, code))
    # clean polls well after everything
    codes = []
    for i in range(3):
        clock += timedelta(hours=1)
        src.fail_at = src.stop_at = src.move_at = None
        src.lie, st.fail_at, st.calls = 0, None, 0
        codes.append(_run(st, src, now=clock + timedelta(hours=1), max_catchup_days=60))
    assert codes[1:] == [0, 0], (seed, codes)
    assert not st.violations, (seed, st.violations[:2])
    recorded = _recorded_seconds(
        st.rows(
            "SELECT props['truncated_seconds'] AS t FROM gh_fetch_status WHERE state = 'truncated'"
        )
    )
    stored = {
        r["number"]: r["u"]
        for r in st.rows(
            "SELECT number, toString(argMax(updated_at, (updated_at, fetched_at))) AS u FROM gh_pull_requests GROUP BY number"
        )
    }
    for number, node in nodes.items():
        latest = node["updatedAt"]
        if latest in recorded:
            continue
        want = latest.replace("T", " ").replace("Z", ".000")
        assert stored.get(number) == want, (seed, number, latest, stored.get(number))
    # the open truncations are the recorded seconds no later ok reconcile/backfill has covered
    runs = st.rows(
        "SELECT mode, state, toString(window_from) AS wf, toString(window_to) AS wt, props['truncated_seconds'] AS t, "
        "props['cut_seconds'] AS cut, "
        "toUnixTimestamp64Milli(audit_timestamp) AS seq FROM gh_fetch_status ORDER BY audit_timestamp, fetched_at"
    )
    open_model = set()
    for i, r in enumerate(runs):
        for item in (r["t"] or "").split(",") if r["state"] == "truncated" else []:
            if item:
                open_model.add(
                    (item.rpartition(":")[0].replace("T", " ").rstrip("Z"), i)
                )
    live = set()
    for sec, i in open_model:
        covered = any(
            later["mode"] != "poll"
            and later["state"] == "ok"
            and later["wf"][:19] <= sec <= later["wt"][:19]
            and sec
            not in [
                c.replace("T", " ").rstrip("Z") for c in (later["cut"] or "").split(",")
            ]
            for later in runs[i + 1 :]
        )
        if not covered:
            live.add(sec)
    got = {
        r["s"][:19]
        for r in st.rows("SELECT toString(sec) AS s FROM v_gh_pr_open_truncations")
    }
    assert got == live, (seed, got, live)


@pytest.mark.parametrize("block", range(SEEDS // 25))
def test_random_run_sequences_lose_nothing(block, monkeypatch):
    for seed in range(block * 25, block * 25 + 25):
        _one_seed(seed, monkeypatch)

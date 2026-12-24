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
clock steps, PRs are updated while the list is being walked and one second can hold many PRs. After clean
polls every PR must be stored at its latest updatedAt, and the open-truncation view (rows of earlier versions)
must agree with a model of what was covered since."""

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
BURST = 4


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


class _Down(FakeGitHub):
    """Every page request fails."""

    def connection(self, repo, after):
        raise GraphQLError("network")


def _truncated_row(sec="2026-03-01T10:00:00Z", count=4, at=T0):
    return {
        "host": "h1", "repo_id": "R_org/a", "repo": "org/a", "entity": "pr", "fetched_at": at,
        "mode": "poll", "state": "truncated", "readable": 1, "http_status": 0, "issue_count": 5,
        "rows_written": 1, "window_from": at - timedelta(days=1), "window_to": at,
        "error_class": "truncated", "needs_reconcile": 1,
        "props": {"truncated_seconds": f"{sec}:{count}"},
    }  # fmt: skip


def test_an_older_failed_window_is_not_forgotten_by_a_later_failing_run(store):
    prs = [_pr(1, "2026-02-20T00:00:00Z"), _pr(2, "2026-02-25T00:00:00Z")]
    _run(store, FakeGitHub({"org/a": prs}), max_catchup_days=60)
    _run(store, _Down({"org/a": prs}), now=T0 + timedelta(hours=1))
    _run(store, _Down({"org/a": prs}), mode="reconcile", now=T0 + timedelta(hours=2), days=3)  # fmt: skip
    _run(store, _Down({"org/a": prs}), mode="backfill", now=T0 + timedelta(hours=3), since=datetime(2026, 2, 28, tzinfo=UTC))  # fmt: skip

    def start(hours):
        assert (
            _run(store, FakeGitHub({"org/a": prs}), now=T0 + timedelta(hours=hours))
            == 0
        )
        return store.rows("SELECT toString(window_from) AS f FROM gh_fetch_status ORDER BY audit_timestamp DESC LIMIT 1")[0]["f"]  # fmt: skip

    # from the last clean poll, not from a failure's window
    assert start(4) == "2026-02-28 12:00:00.000"
    assert start(5) == "2026-02-28 16:00:00.000"


def test_a_burst_over_the_old_search_cap_in_one_second_is_stored_whole(store):
    burst = [_pr(n, "2026-03-01T10:00:00Z") for n in range(1, 1501)]
    assert _run(store, FakeGitHub({"org/a": burst}, page=100), max_catchup_days=60) == 0
    assert store.rows("SELECT uniqExact(number) AS n FROM gh_pull_requests") == [
        {"n": 1500}
    ]
    assert store.rows("SELECT state, issue_count FROM gh_fetch_status") == [{"state": "ok", "issue_count": 1500}]  # fmt: skip
    assert store.rows("SELECT 1 FROM v_gh_pr_open_truncations") == []


def test_a_truncation_of_an_earlier_version_is_closed_by_an_ok_reconcile_not_a_poll(
    store,
):
    prs = [_pr(n, "2026-03-01T10:00:00Z") for n in range(1, 5)]
    gh_prs.GhFetchStatus.insert(store, [_truncated_row()], db=None)
    view = "SELECT toString(sec) AS s, pr_count FROM v_gh_pr_open_truncations"
    assert store.rows(view) == [{"s": "2026-03-01 10:00:00", "pr_count": 4}]
    # a poll does not close it, and a reconcile that fails does not either
    assert _run(store, FakeGitHub({"org/a": prs}), now=T0 + timedelta(hours=1), max_catchup_days=60) == 0  # fmt: skip
    assert _run(store, _Down({"org/a": prs}), mode="reconcile", now=T0 + timedelta(hours=2), days=2) == 2  # fmt: skip
    assert len(store.rows(view)) == 1
    # the next ok reconcile covering the second reads its PRs and closes it
    assert _run(store, FakeGitHub({"org/a": prs}), mode="reconcile", now=T0 + timedelta(hours=3), days=2) == 0  # fmt: skip
    assert store.rows(view) == []
    assert store.rows("SELECT uniqExact(number) AS n FROM gh_pull_requests") == [
        {"n": 4}
    ]


def test_a_reconcile_that_does_not_reach_the_second_leaves_it_open(store):
    gh_prs.GhFetchStatus.insert(
        store, [_truncated_row("2026-02-01T10:00:00Z")], db=None
    )
    prs = [_pr(1, "2026-03-01T10:00:00Z")]
    assert _run(store, FakeGitHub({"org/a": prs}), mode="reconcile", now=T0 + timedelta(hours=1), days=2) == 0  # fmt: skip
    assert len(store.rows("SELECT 1 FROM v_gh_pr_open_truncations")) == 1


def test_a_pr_updated_while_the_walk_runs_is_read_by_the_next_poll(store):
    prs = [_pr(n, f"2026-02-2{n}T00:00:00Z") for n in range(1, 8)]

    class Moves(FakeGitHub):
        def connection(self, repo, after):
            if after == "2" and not getattr(self, "done", 0):
                self.done = 1
                prs[0]["updatedAt"] = "2026-03-01T11:59:00Z"
            return super().connection(repo, after)

    f = Moves({"org/a": prs}, page=2)
    assert _run(store, f, max_catchup_days=60) == 0
    got = {r["number"] for r in store.rows("SELECT number FROM gh_pull_requests")}
    assert got >= set(range(2, 8))
    assert _run(store, f, now=T0 + timedelta(hours=1)) == 0
    assert store.rows(
        "SELECT toString(argMax(updated_at, (updated_at, fetched_at))) AS u FROM gh_pull_requests WHERE number = 1 GROUP BY number"
    ) == [{"u": "2026-03-01 11:59:00.000"}]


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
    """Fails or stops at the n-th page request, or updates a PR while it is being walked."""

    def __init__(self, prs, **kw):
        super().__init__(prs, page=2, **kw)
        self.fail_at = self.stop_at = self.move_at = None
        self.mover = None
        self.n = 0

    def query(self, text, variables):
        if text == gh_prs.PULLS_QUERY:
            self.n += 1
            if self.n == self.fail_at:
                raise GraphQLError("network")
            if self.n == self.stop_at:
                raise RateStop("limit")
            if self.n == self.move_at and self.mover:
                self.mover()
        return super().query(text, variables)


def _one_seed(seed, monkeypatch):
    rng = random.Random(seed)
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
        if rng.random() < 0.2:  # many PRs in one second
            for _ in range(BURST + rng.randint(1, 3)):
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
        fault = rng.choice([None, None, "page", "stop", "write", "move"])
        k = rng.randint(1, 5)
        if fault == "page":
            src.fail_at = k
        elif fault == "stop":
            src.stop_at = k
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
        st.fail_at, st.calls = None, 0
        codes.append(_run(st, src, now=clock + timedelta(hours=1), max_catchup_days=60))
    assert codes[1:] == [0, 0], (seed, codes)
    assert not st.violations, (seed, st.violations[:2])
    stored = {
        r["number"]: r["u"]
        for r in st.rows(
            "SELECT number, toString(argMax(updated_at, (updated_at, fetched_at))) AS u FROM gh_pull_requests GROUP BY number"
        )
    }
    for number, node in nodes.items():
        latest = node["updatedAt"]
        want = latest.replace("T", " ").replace("Z", ".000")
        assert stored.get(number) == want, (seed, number, latest, stored.get(number))
    assert (
        st.rows("SELECT 1 FROM gh_fetch_status WHERE state IN ('truncated', 'error')")
        == []
    )
    assert st.rows("SELECT 1 FROM v_gh_pr_open_truncations") == []


@pytest.mark.parametrize("block", range(SEEDS // 25))
def test_random_run_sequences_lose_nothing(block, monkeypatch):
    for seed in range(block * 25, block * 25 + 25):
        _one_seed(seed, monkeypatch)

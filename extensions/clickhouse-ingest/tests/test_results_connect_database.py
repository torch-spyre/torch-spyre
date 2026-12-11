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

"""Which database `results` connects on, through the real connect() with only the driver
patched. A v2-only run connects on the v2 database; v1, both and routing stay as they were."""

import clickhouse_connect
import pytest
from spyre_clickhouse_ingest import results
from tests.test_dry_run import RUN, WHEEL, XML, LiveClient

VARS = (
    "CLICKHOUSE_HOST", "CLICKHOUSE_PORT", "CLICKHOUSE_USER", "CLICKHOUSE_PASS",
    "CLICKHOUSE_DB", "CLICKHOUSE_DB_V2", "CLICKHOUSE_V2_HOST", "CLICKHOUSE_V2_USER",
    "CLICKHOUSE_V2_PASSWORD", "CLICKHOUSE_V2_PORT", "CH_V2_DATABASES", "CH_REQUIRE_V2_HOST",
)  # fmt: skip


@pytest.fixture
def env(monkeypatch):
    for name in VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CLICKHOUSE_HOST", "v1.example")
    monkeypatch.setenv("CLICKHOUSE_PASS", "secret")
    return monkeypatch


@pytest.fixture
def connections(env):
    """Every driver connection opened, in order, as (host, database)."""
    seen = []

    def fake_get_client(**kw):
        seen.append((kw["host"], kw["database"]))
        return LiveClient()

    env.setattr(clickhouse_connect, "get_client", fake_get_client)
    return seen


def two_hosts(env):
    env.setenv("CLICKHOUSE_V2_HOST", "v2.example")
    env.setenv("CLICKHOUSE_V2_USER", "writer2")
    env.setenv("CLICKHOUSE_V2_PASSWORD", "secret2")


def ingest(tmp_path, schema, strict=True):
    xml = tmp_path / "junit.xml"
    xml.write_text(XML)
    results.main(
        ["--xml-file", str(xml), "--schema", schema, "--run-id", RUN,
         "--trigger-type", "regression", "--arch", "ppc64le", "--artifact", WHEEL,
         "--repository", "torch-spyre/torch-spyre", "--sha", "ab12", "--dry-run"]
        + (["--strict"] if strict else [])
    )  # fmt: skip


# The fix: these fail on main, which connects a v2-only run on the v1 default.


def test_a_v2_run_connects_on_the_v2_database(env, connections, tmp_path):
    env.setenv("CLICKHOUSE_DB_V2", "spyre_v2")
    ingest(tmp_path, "v2")
    assert connections == [("v1.example", "spyre_v2")]


def test_a_v2_run_on_two_hosts_opens_only_the_v2_host(env, connections, tmp_path):
    two_hosts(env)
    env.setenv("CLICKHOUSE_DB_V2", "spyre_v2")
    ingest(tmp_path, "v2")
    assert connections == [("v2.example", "spyre_v2")]


def test_strict_v2_without_a_v2_database_fails_before_connecting(
    env, connections, tmp_path, capsys
):
    with pytest.raises(SystemExit) as stop:
        ingest(tmp_path, "v2")
    assert stop.value.code == 1
    assert connections == []
    assert "no v2 database is configured" in capsys.readouterr().err


# Unchanged: these pass on main and on this change.


def test_v1_routing_on_two_hosts_is_unchanged(env, connections, tmp_path):
    two_hosts(env)
    env.setenv("CLICKHOUSE_DB", "spyre_dev")
    ingest(tmp_path, "v1")
    assert connections[0] == ("v1.example", "spyre_dev")


def test_a_both_run_keeps_the_v1_connection(env, connections, tmp_path):
    two_hosts(env)
    env.setenv("CLICKHOUSE_DB", "spyre")
    env.setenv("CLICKHOUSE_DB_V2", "spyre_v2")
    ingest(tmp_path, "both")
    assert connections[0] == ("v1.example", "spyre")


def test_a_v2_run_with_only_clickhouse_db_connects_as_before(
    env, connections, tmp_path
):
    env.setenv("CLICKHOUSE_DB", "spyre_dev")
    ingest(tmp_path, "v2", strict=False)
    assert connections == [("v1.example", "spyre_dev")]


def test_require_v2_host_does_not_refuse_a_v1_caller(env, connections, tmp_path):
    env.setenv("CLICKHOUSE_DB", "spyre_dev")
    env.setenv("CH_REQUIRE_V2_HOST", "1")
    ingest(tmp_path, "v1")
    assert connections[0] == ("v1.example", "spyre_dev")

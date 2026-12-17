"""Needs TEST_DATABASE_URL pointing at a Postgres superuser login; each test gets a fresh database."""
import os
import uuid

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from prompt_registry import PostgresStore, get_prompt
from prompt_registry.store import SCHEMA

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")

VERSION = dict(agent="triage", contract_major=1, contract_minor=0, prompt="Classify: {text}",
               input_schema={"type": "object"}, output_schema={"type": "object"},
               model="m", params={"temperature": 0}, author="dev")


@pytest.fixture
def stores():
    db = "t_" + uuid.uuid4().hex[:8]
    with psycopg.connect(URL, autocommit=True) as admin:
        for role, login in [("approver", None), ("eval_job", None), ("alice", "approver"), ("ci", "eval_job")]:
            if not admin.execute("select 1 from pg_roles where rolname = %s", [role]).fetchone():
                admin.execute(f"create role {role} {'login in role ' + login if login else ''}")
        admin.execute(f"create database {db}")
    url = make_conninfo(URL, dbname=db)
    with psycopg.connect(url, autocommit=True) as c:
        c.execute(SCHEMA)
        c.execute("grant select, insert on prompt_version to approver, eval_job;"
                  "grant usage on sequence prompt_version_id_seq to approver, eval_job")
    alice, ci = PostgresStore(make_conninfo(url, user="alice")), PostgresStore(make_conninfo(url, user="ci"))
    yield alice, ci
    alice.conn.close(); ci.conn.close()
    with psycopg.connect(URL, autocommit=True) as admin:
        admin.execute(f"drop database {db}")


def test_add_get_and_deploy(stores):
    alice, ci = stores
    vid = alice.add_version(VERSION)
    assert alice.get_version(vid)["params"] == {"temperature": 0}
    assert alice.find_live("triage", 1, "dev") is None

    ci.set_deployment(vid, "dev", True, "eval passed")
    live = alice.find_live("triage", 1, "dev")
    assert live["id"] == vid
    assert live["deployments"]["dev"]["history"][0]["by"] == "ci"


def test_permissions(stores):
    alice, ci = stores
    vid = alice.add_version(VERSION)
    with pytest.raises(psycopg.errors.RaiseException, match="not allowed"):
        ci.set_deployment(vid, "prod", True, "sneaky")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        ci.conn.execute("update prompt_version set deployments = '{}'")
    with pytest.raises(psycopg.errors.RaiseException, match="unknown env"):
        alice.set_deployment(vid, "staging", True, "x")
    with pytest.raises(ValueError):
        alice.add_version(VERSION | {"bogus": 1})


def test_one_live_per_env_and_switch(stores):
    alice, _ = stores
    old, new = alice.add_version(VERSION), alice.add_version(VERSION)
    alice.set_deployment(old, "prod", True, "first")
    with pytest.raises(psycopg.errors.UniqueViolation):
        alice.set_deployment(new, "prod", True, "two live")
    with alice.transaction():
        alice.set_deployment(old, "prod", False, "replaced")
        alice.set_deployment(new, "prod", True, "better")
    assert alice.find_live("triage", 1, "prod")["id"] == new


def test_get_prompt_caches_last_good(stores):
    alice, _ = stores
    vid = alice.add_version(VERSION)
    with pytest.raises(LookupError):
        get_prompt(alice, "triage", 1)
    alice.set_deployment(vid, "prod", True, "go")
    assert get_prompt(alice, "triage", 1)["id"] == vid
    alice.conn.close()  # store now fails
    assert get_prompt(alice, "triage", 1)["id"] == vid
    with pytest.raises(psycopg.OperationalError):
        get_prompt(alice, "triage", 1, "uat")  # nothing cached for uat

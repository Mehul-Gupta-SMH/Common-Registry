"""Needs TEST_DATABASE_URL pointing at a Postgres superuser login; each test gets a fresh database."""
import json
import os
import uuid

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from prompt_registry import PostgresStore
from prompt_registry.store import ROLES, SCHEMA

URL = os.environ.get("TEST_DATABASE_URL")
LOGINS = {"alice": "approver", "dan": "developer", "cora": "curator", "ci": "eval_job"}

VERSION = dict(agent="triage", contract_major=1, contract_minor=0, prompt="v1",
               input_schema={"type": "object"},
               output_schema={"type": "object", "required": ["label"],
                              "properties": {"label": {"enum": ["bug", "billing", "other"]}, "note": {"type": "string"}}},
               model="m", params={"temperature": 0}, author="dan")


def pytest_collection_modifyitems(items):
    if not URL:
        for item in items:
            item.add_marker(pytest.mark.skip(reason="TEST_DATABASE_URL not set"))


@pytest.fixture
def db_url():
    db = "t_" + uuid.uuid4().hex[:8]
    with psycopg.connect(URL, autocommit=True) as admin:
        admin.execute(ROLES)
        for login, role in LOGINS.items():
            if not admin.execute("select 1 from pg_roles where rolname = %s", [login]).fetchone():
                admin.execute(f"create role {login} login in role {role}")
        admin.execute(f"create database {db}")
    url = make_conninfo(URL, dbname=db)
    with psycopg.connect(url, autocommit=True) as c:
        c.execute(SCHEMA)
    yield url
    with psycopg.connect(URL, autocommit=True) as admin:
        admin.execute(f"drop database {db} with (force)")


@pytest.fixture
def as_(db_url):
    """as_('alice') -> PostgresStore logged in as alice."""
    opened = []

    def login(user):
        opened.append(PostgresStore(make_conninfo(db_url, user=user)))
        return opened[-1]
    yield login
    for s in opened:
        s.close()


class FakeModel:
    """Versions' prompt names a behaviour: answers[prompt](input) -> output dict. 'JUDGE' grades text fields."""

    def __init__(self, answers, tokens=100, cost=None):
        self.answers, self.tokens, self.cost = answers, tokens, cost

    def complete(self, version, user):
        data = json.loads(user)
        if version["prompt"] == "JUDGE":
            ok = all(str(data["answer"].get(k, "")).lower() == str(v).lower() for k, v in data["ground_truth"].items())
            v = {"matched": list(data["ground_truth"]) if ok else [], "missing": [] if ok else list(data["ground_truth"]),
                 "extra": [], "contradicted": [], "severity": "none" if ok else "major", "reason": "" if ok else "off"}
            return {"text": json.dumps(v), "tokens": 10, "latency_ms": 1}
        out = self.answers[version["prompt"]](data)
        tokens = self.tokens[version["prompt"]] if isinstance(self.tokens, dict) else self.tokens
        cost = self.cost[version["prompt"]] if isinstance(self.cost, dict) else self.cost
        return {"text": out if isinstance(out, str) else json.dumps(out), "tokens": tokens, "latency_ms": 5,
                "cost_usd": cost}

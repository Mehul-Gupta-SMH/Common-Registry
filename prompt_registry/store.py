from importlib.resources import files
from typing import Protocol

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

SCHEMA = files(__package__).joinpath("schema.sql").read_text()
_JSON = ("input_schema", "output_schema", "params", "tools", "retrieval")
_COLUMNS = ("agent", "contract_major", "contract_minor", "prompt", "model", "author") + _JSON


class Store(Protocol):
    # Step 1 subset of the Store protocol in DESIGN.md; cases, runs and annotations come in step 2-3.
    def add_version(self, version: dict) -> int: ...
    def get_version(self, version_id: int) -> dict: ...
    def find_live(self, agent: str, contract_major: int, env: str) -> dict | None: ...
    def set_deployment(self, version_id: int, env: str, on: bool, why: str, meta: dict) -> None: ...


class PostgresStore:
    """Autocommit connection: each call is its own transaction unless wrapped in `with store.transaction():`."""

    def __init__(self, conninfo: str):
        self.conn = psycopg.connect(conninfo, autocommit=True, row_factory=dict_row)
        self.transaction = self.conn.transaction

    def add_version(self, version: dict) -> int:
        cols = [c for c in _COLUMNS if c in version]  # missing required fields fail on NOT NULL
        if extra := set(version) - set(_COLUMNS):
            raise ValueError(f"unknown fields: {sorted(extra)}")
        values = [Jsonb(version[c]) if c in _JSON else version[c] for c in cols]
        sql = f"insert into prompt_version ({', '.join(cols)}) values ({', '.join(['%s'] * len(cols))}) returning id"
        return self.conn.execute(sql, values).fetchone()["id"]

    def get_version(self, version_id: int) -> dict:
        row = self.conn.execute("select * from prompt_version where id = %s", [version_id]).fetchone()
        if row is None:
            raise KeyError(version_id)
        return row

    def find_live(self, agent: str, contract_major: int, env: str) -> dict | None:
        return self.conn.execute(
            "select * from prompt_version where agent = %s and contract_major = %s and deployments @> %s",
            [agent, contract_major, Jsonb({env: {"enabled": True}})],
        ).fetchone()

    def set_deployment(self, version_id: int, env: str, on: bool, why: str, meta: dict | None = None) -> None:
        self.conn.execute("select set_deployment(%s, %s, %s, %s, %s)", [version_id, env, on, why, Jsonb(meta or {})])

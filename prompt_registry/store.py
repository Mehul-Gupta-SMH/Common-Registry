from importlib.resources import files
from typing import Protocol

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from . import contract

SCHEMA = files(__package__).joinpath("schema.sql").read_text()
ROLES = files(__package__).joinpath("roles.sql").read_text()
ENVS = ("dev", "uat", "prod")
_RUN = "id, version_id, baseline_id, judge_id, case_ids, status, results"  # developers cannot read outputs

# writable columns per table; the dict values are which of them hold JSON
_TABLES = {
    "prompt_version": ("agent contract_major contract_minor prompt model author".split(),
                       "input_schema output_schema params tools retrieval".split()),
    "test_case": ("agent stratum critical hidden".split(), ["input", "ground_truth"]),
    "eval_run": ("version_id baseline_id judge_id case_ids status".split(), ["results", "outputs"]),
    "annotation": ("case_id output_hash severity".split(), ["output", "claims"]),
}


class Store(Protocol):
    def add_version(self, version: dict) -> int: ...
    def push(self, version: dict) -> tuple[int, int]: ...
    def get_version(self, version_id: int) -> dict: ...
    def list_versions(self, agent: str | None = None) -> list[dict]: ...
    def find_live(self, agent: str, contract_major: int, env: str) -> dict | None: ...
    def set_deployment(self, version_id: int, env: str, on: bool, why: str, meta: dict | None = None) -> None: ...
    def promote(self, version_id: int, env: str, why: str, meta: dict | None = None) -> None: ...
    def add_case(self, case: dict) -> int: ...
    def load_cases(self, agent: str) -> list[dict]: ...
    def save_run(self, run: dict) -> int: ...
    def get_run(self, run_id: int) -> dict: ...
    def get_outputs(self, run_id: int) -> dict: ...
    def list_runs(self, version_id: int | None = None, status: str | None = None) -> list[dict]: ...
    def save_annotation(self, annotation: dict) -> int: ...
    def load_annotations(self, agent: str) -> list[dict]: ...


class PostgresStore:
    """Autocommit connection: each call is its own transaction unless wrapped in `with store.transaction():`."""

    def __init__(self, conninfo: str):
        self.conn = psycopg.connect(conninfo, autocommit=True, row_factory=dict_row)
        self.transaction = self.conn.transaction

    def close(self):
        self.conn.close()

    def _q(self, sql, params=()):
        return self.conn.execute(sql, params)

    def _insert(self, table: str, row: dict) -> int:
        plain, js = _TABLES[table]
        if extra := set(row) - set(plain) - set(js):
            raise ValueError(f"unknown fields for {table}: {sorted(extra)}")
        cols = list(row)  # missing required fields fail on NOT NULL
        values = [Jsonb(row[c]) if c in js else row[c] for c in cols]
        sql = f"insert into {table} ({', '.join(cols)}) values ({', '.join(['%s'] * len(cols))}) returning id"
        return self._q(sql, values).fetchone()["id"]

    def _one(self, table: str, id_: int) -> dict:
        row = self._q(f"select * from {table} where id = %s", [id_]).fetchone()
        if row is None:
            raise KeyError(f"{table} {id_}")
        return row

    # versions and deployments
    def add_version(self, version: dict) -> int:
        """Stores contracts as JSON Schema (Pydantic classes are converted) and refuses a change that would break
        apps on an earlier minor of the same major."""
        version = version | {k: contract.to_schema(version[k]) for k in ("input_schema", "output_schema")}
        contract.check(self._q("select * from prompt_version where agent = %s and contract_major = %s "
                               "order by contract_minor desc, id desc limit 1",
                               [version["agent"], version["contract_major"]]).fetchone(), version)
        return self._insert("prompt_version", version)

    def push(self, version: dict) -> tuple[int, int | None]:
        """Save a version and its pending eval run together. Baseline: what is live now, most senior env first.
        Judge: the prod version of agent '<agent>.judge', else of 'judge'. Judges get no run: see validate_judge."""
        agent, major = version["agent"], version["contract_major"]
        with self.transaction():
            vid = self.add_version(version)
            if agent == "judge" or agent.endswith(".judge"):
                return vid, None
            live = next((v for e in ("prod", "uat", "dev") if (v := self.find_live(agent, major, e))), None)
            judge = self.find_live(f"{agent}.judge", 1, "prod") or self.find_live("judge", 1, "prod")
            rid = self._insert("eval_run", {"version_id": vid, "baseline_id": live and live["id"],
                                            "judge_id": judge and judge["id"]})
        return vid, rid

    def get_version(self, version_id: int) -> dict:
        return self._one("prompt_version", version_id)

    def list_versions(self, agent: str | None = None) -> list[dict]:
        return self._q("select * from prompt_version where %s::text is null or agent = %s order by id desc",
                       [agent, agent]).fetchall()

    def find_live(self, agent: str, contract_major: int, env: str) -> dict | None:
        return self._q(
            "select * from prompt_version where agent = %s and contract_major = %s and deployments @> %s",
            [agent, contract_major, Jsonb({env: {"enabled": True}})],
        ).fetchone()

    def set_deployment(self, version_id: int, env: str, on: bool, why: str, meta: dict | None = None) -> None:
        self._q("select set_deployment(%s, %s, %s, %s, %s)", [version_id, env, on, why, Jsonb(meta or {})])

    def promote(self, version_id: int, env: str, why: str, meta: dict | None = None) -> None:
        """Make version_id the live one in env, disabling the current one in the same transaction."""
        v = self.get_version(version_id)
        with self.transaction():
            old = self.find_live(v["agent"], v["contract_major"], env)
            if old and old["id"] != version_id:
                self.set_deployment(old["id"], env, False, f"replaced by {version_id}: {why}", meta)
            self.set_deployment(version_id, env, True, why, meta)

    # test cases
    def add_case(self, case: dict) -> int:
        return self._insert("test_case", case)

    def load_cases(self, agent: str) -> list[dict]:
        return self._q("select * from test_case where agent = %s order by id", [agent]).fetchall()

    # eval runs
    def save_run(self, run: dict) -> int:
        run = dict(run)
        if (rid := run.pop("id", None)) is None:
            return self._insert("eval_run", run)
        plain, js = _TABLES["eval_run"]
        if extra := set(run) - set(plain) - set(js):
            raise ValueError(f"unknown fields for eval_run: {sorted(extra)}")
        sets = ", ".join(f"{c} = %s" for c in run)
        self._q(f"update eval_run set {sets} where id = %s",
                [Jsonb(v) if c in js else v for c, v in run.items()] + [rid])
        return rid

    def get_run(self, run_id: int) -> dict:
        row = self._q(f"select {_RUN} from eval_run where id = %s", [run_id]).fetchone()
        if row is None:
            raise KeyError(f"eval_run {run_id}")
        return row

    def get_outputs(self, run_id: int) -> dict:
        """Raw outputs per case id, hidden cases included: curators and the eval job only."""
        return self._q("select outputs from eval_run where id = %s", [run_id]).fetchone()["outputs"] or {}

    def list_runs(self, version_id: int | None = None, status: str | None = None) -> list[dict]:
        return self._q(
            f"select {_RUN} from eval_run where (%s::bigint is null or version_id = %s)"
            " and (%s::text is null or status = %s) order by id desc",
            [version_id, version_id, status, status],
        ).fetchall()

    # labels
    def save_annotation(self, annotation: dict) -> int:
        return self._insert("annotation", annotation)

    def load_annotations(self, agent: str) -> list[dict]:
        return self._q("select a.* from annotation a join test_case c on c.id = a.case_id"
                       " where c.agent = %s order by a.id", [agent]).fetchall()

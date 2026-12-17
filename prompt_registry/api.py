"""HTTP API and UI. Every request logs into Postgres as the caller (HTTP Basic), so the database's
roles decide what each person may do and deployment history records who did it.

Env: REGISTRY_DATABASE_URL (no user/password), EVAL_DATABASE_URL (the eval_job login),
optional MODEL_GATEWAY_URL / MODEL_GATEWAY_KEY (else LiteLLM uses provider
keys such as ANTHROPIC_API_KEY / OPENAI_API_KEY). Serve behind TLS: Basic auth sends passwords in every request.
"""
import logging
import os
from importlib.resources import files
from typing import Literal

import jsonschema
import psycopg
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from psycopg.conninfo import make_conninfo
from pydantic import BaseModel, Field

from . import get_prompt
from .evaluate import evaluate, output_hash, validate_judge
from .model import LiteLLM
from .store import PostgresStore

log = logging.getLogger(__name__)
app = FastAPI(title="Common Registry")
basic = HTTPBasic()
Env = Literal["dev", "uat", "prod"]


def store(cred: HTTPBasicCredentials = Depends(basic)):
    try:
        s = PostgresStore(make_conninfo(os.environ["REGISTRY_DATABASE_URL"],
                                        user=cred.username, password=cred.password))
    except psycopg.OperationalError as e:
        # shortcut: Postgres reports bad logins and outages with the same exception; tell them apart by message
        if "authentication failed" in str(e) or "does not exist" in str(e) or "password" in str(e):
            raise HTTPException(401, "bad credentials", {"WWW-Authenticate": "Basic"})
        raise HTTPException(503, "database unavailable")
    try:
        yield s
    finally:
        s.close()


def _err(status):
    return lambda request, exc: JSONResponse({"detail": str(exc).split("\nCONTEXT")[0]}, status)


app.add_exception_handler(KeyError, _err(404))
app.add_exception_handler(LookupError, _err(404))
app.add_exception_handler(ValueError, _err(400))
app.add_exception_handler(psycopg.errors.InsufficientPrivilege, _err(403))
app.add_exception_handler(psycopg.errors.UniqueViolation, _err(409))
app.add_exception_handler(psycopg.errors.IntegrityError, _err(400))
app.add_exception_handler(psycopg.errors.DataError, _err(400))


@app.exception_handler(psycopg.errors.RaiseException)
def _raised(request: Request, exc):  # messages from set_deployment
    msg = str(exc).split("\n")[0]
    return JSONResponse({"detail": msg}, 403 if msg == "not allowed" else 400)


class VersionIn(BaseModel):
    agent: str = Field(min_length=1)
    contract_major: int = Field(ge=0)
    contract_minor: int = Field(ge=0)
    prompt: str = Field(min_length=1)
    input_schema: dict
    output_schema: dict
    model: str = Field(min_length=1)
    params: dict = {}
    tools: list = []
    retrieval: dict = {}


class CaseIn(BaseModel):
    agent: str = Field(min_length=1)
    stratum: str = Field(min_length=1)
    input: dict | list | str | int | float | bool
    ground_truth: dict | list | str | int | float | bool | None
    critical: bool = False
    hidden: bool = False


class DeploymentIn(BaseModel):
    env: Env
    enabled: bool
    why: str = Field(min_length=1)


class PromoteIn(BaseModel):
    env: Env
    why: str = Field(min_length=1)


class AnnotationIn(BaseModel):
    case_id: int
    output: str
    severity: Literal["critical", "major", "minor", "none"]
    claims: dict | None = None


class EvaluateIn(BaseModel):
    repeats: int = Field(3, ge=1, le=10)


class ValidateIn(BaseModel):
    agent: str
    version_id: int
    repeats: int = Field(3, ge=1, le=10)


def _eval_store():
    return PostgresStore(os.environ["EVAL_DATABASE_URL"])


def _in_background(fn, *args, **kw):
    s = _eval_store()
    try:
        fn(s, LiteLLM(), *args, **kw)
    except Exception:
        log.exception("%s failed", fn.__name__)  # evaluate() has already recorded the error on the run
    finally:
        s.close()


@app.get("/", response_class=HTMLResponse, dependencies=[Depends(store)])  # login prompt before the page
def ui():
    return files(__package__).joinpath("ui/index.html").read_text()


@app.get("/api/me")
def me(s: PostgresStore = Depends(store)):
    return s.conn.execute(
        "select session_user as user, array(select r from unnest(array['developer','approver','curator','eval_job']) r"
        " where pg_has_role(session_user, r, 'member')) as roles").fetchone()


@app.get("/api/prompts/{agent}")
def prompt_for_app(agent: str, contract_major: int, env: Env = "prod", s: PostgresStore = Depends(store)):
    """What agent apps call: the live version for this agent, contract and environment."""
    return get_prompt(s, agent, contract_major, env)


@app.get("/api/versions")
def list_versions(agent: str | None = None, s: PostgresStore = Depends(store)):
    return s.list_versions(agent)


@app.get("/api/versions/{version_id}")
def get_version(version_id: int, s: PostgresStore = Depends(store)):
    return s.get_version(version_id)


@app.post("/api/versions", status_code=201)
def push(v: VersionIn, s: PostgresStore = Depends(store)):
    for name in ("input_schema", "output_schema"):
        try:
            jsonschema.Draft202012Validator.check_schema(getattr(v, name))
        except jsonschema.SchemaError as e:
            raise HTTPException(400, f"{name} is not a valid JSON Schema: {e.message}")
    author = s.conn.execute("select session_user").fetchone()["session_user"]
    vid, rid = s.push(v.model_dump() | {"author": author})
    return {"version_id": vid, "run_id": rid}


@app.post("/api/versions/{version_id}/deployments", status_code=204)
def set_deployment(version_id: int, d: DeploymentIn, s: PostgresStore = Depends(store)):
    s.set_deployment(version_id, d.env, d.enabled, d.why)


@app.post("/api/versions/{version_id}/promote", status_code=204)
def promote(version_id: int, p: PromoteIn, s: PostgresStore = Depends(store)):
    s.promote(version_id, p.env, p.why)


@app.get("/api/cases")
def list_cases(agent: str, s: PostgresStore = Depends(store)):
    return s.load_cases(agent)


@app.post("/api/cases", status_code=201)
def add_case(c: CaseIn, s: PostgresStore = Depends(store)):
    return {"id": s.add_case(c.model_dump())}


@app.get("/api/runs")
def list_runs(version_id: int | None = None, status: str | None = None, s: PostgresStore = Depends(store)):
    return s.list_runs(version_id, status)


@app.get("/api/runs/{run_id}")
def get_run(run_id: int, s: PostgresStore = Depends(store)):
    return s.get_run(run_id)


@app.get("/api/runs/{run_id}/outputs")
def get_outputs(run_id: int, s: PostgresStore = Depends(store)):
    return s.get_outputs(run_id)


@app.post("/api/runs/{run_id}/evaluate", status_code=202)
def run_eval(run_id: int, e: EvaluateIn, tasks: BackgroundTasks, s: PostgresStore = Depends(store)):
    """Any logged-in user may start a pending run; it executes as the eval job, which alone records results."""
    if s.get_run(run_id)["status"] != "pending":
        raise HTTPException(409, "run is not pending")
    tasks.add_task(_in_background, evaluate, run_id, repeats=e.repeats)
    return {"run_id": run_id, "status": "started"}


@app.get("/api/annotations")
def list_annotations(agent: str, s: PostgresStore = Depends(store)):
    return s.load_annotations(agent)


@app.post("/api/annotations", status_code=201)
def annotate(a: AnnotationIn, s: PostgresStore = Depends(store)):
    return {"id": s.save_annotation(a.model_dump() | {"output_hash": output_hash(a.output)})}


@app.post("/api/judges/{judge_id}/validate", status_code=202)
def run_validation(judge_id: int, v: ValidateIn, tasks: BackgroundTasks, s: PostgresStore = Depends(store)):
    if not s.conn.execute("select pg_has_role(session_user, 'curator', 'member') or"
                          " pg_has_role(session_user, 'approver', 'member') as ok").fetchone()["ok"]:
        raise HTTPException(403, "curators or approvers only")
    tasks.add_task(_in_background, validate_judge, judge_id, v.agent, v.version_id, v.repeats)
    return {"judge_id": judge_id, "status": "started"}

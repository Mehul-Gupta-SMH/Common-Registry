"""Command line over the registry library. Every command except serve opens the store from REGISTRY_URL
(a Postgres conninfo with your own login), so the database roles decide what you may do."""
import argparse
import json
import os
import sys

import psycopg

from . import get_prompt
from .evaluate import evaluate, output_hash, validate_judge
from .model import OpenAICompatible
from .store import ENVS, ROLES, SCHEMA, PostgresStore

COLS = ["cases", "passing", "critical", "major", "precision", "recall", "tokens", "latency_ms"]


def _json(obj):
    print(json.dumps(obj, indent=2, default=str))


def _jsonl_lines(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _model():
    if "MODEL_GATEWAY_URL" not in os.environ:
        sys.exit("error: MODEL_GATEWAY_URL is not set (the model gateway the evaluator calls)")
    return OpenAICompatible()


def cmd_init_db(store, a):
    if a.roles:
        store.conn.execute(ROLES)
    store.conn.execute(SCHEMA)
    print("schema applied" + (" with roles" if a.roles else ""))


def cmd_push(store, a):
    with open(a.file) as f:
        version = json.load(f)
    version["author"] = store.conn.execute("select session_user").fetchone()["session_user"]
    vid, rid = store.push(version)
    _json({"version_id": vid, "run_id": rid})


def cmd_get(store, a):
    _json(get_prompt(store, a.agent, a.major, a.env))


def cmd_evaluate(store, a):
    if a.pending:
        ids = [r["id"] for r in store.list_runs(status="pending")]
    elif a.run_id is not None:
        ids = [a.run_id]
    else:
        sys.exit("error: give RUN_ID or --pending")
    model = _model()
    all_passed = True
    for rid in ids:
        try:
            status = evaluate(store, model, rid, repeats=a.repeats, enable_dev=not a.no_enable_dev)["status"]
        except Exception as e:  # the run is recorded as error by evaluate(); keep going with the others
            status = f"error: {e}"
        print(f"{rid} {status}")
        all_passed &= status == "passed"
    return 0 if all_passed else 1


def cmd_promote(store, a):
    store.promote(a.version_id, a.env, a.why)
    print(f"version {a.version_id} is live in {a.env}")


def cmd_deploy(store, a):
    store.set_deployment(a.version_id, a.env, a.on, a.why)
    print(f"version {a.version_id} in {a.env}: {'on' if a.on else 'off'}")


def cmd_report(store, a):
    run = store.get_run(a.run_id)
    res = run["results"] or {}
    print(f"run {run['id']}: {run['status']}")
    if "error" in res:
        print(f"error: {res['error']}")
        return 0
    for c in res.get("checks", []):
        print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['check']}  {c['detail']}")
    cand, base = res.get("candidate", {}), res.get("baseline") or {}
    print()
    print(f"{'stratum':<16}{'side':<11}" + "".join(f"{c:>12}" for c in COLS))
    for stratum in cand:
        for side, data in (("candidate", cand), ("baseline", base)):
            row = data.get(stratum) or {}
            vals = ["-" if row.get(c) is None else str(row[c]) for c in COLS]
            print(f"{stratum:<16}{side:<11}" + "".join(f"{v:>12}" for v in vals))
    print()
    print(f"fixed: {res.get('fixed', [])}")
    print(f"broke: {res.get('broke', [])}")
    return 0


def cmd_add_cases(store, a):
    cases = _jsonl_lines(a.file)
    for case in cases:
        store.add_case(case)
    print(f"added {len(cases)} cases")


def cmd_export(store, a):
    for case_id, texts in store.get_outputs(a.run_id).items():
        seen = set()
        for text in texts:
            if text in seen:
                continue
            seen.add(text)
            print(json.dumps({"case_id": int(case_id), "output": text, "severity": None}))


def cmd_import(store, a):
    count = 0
    for line in _jsonl_lines(a.file):
        if line.get("severity") is None:
            continue
        store.save_annotation({"case_id": line["case_id"], "output": line["output"],
                               "output_hash": output_hash(line["output"]), "severity": line["severity"],
                               "claims": line.get("claims")})
        count += 1
    print(f"imported {count} annotations")


def cmd_validate_judge(store, a):
    res = validate_judge(store, _model(), a.judge_id, a.agent, a.version_id, repeats=a.repeats)
    print(f"passed: {res['passed']}")
    for c in res["checks"]:
        print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['check']}  {c['detail']}")
    return 0 if res["passed"] else 1


def cmd_serve(a):
    import uvicorn  # not stdlib; needed only for serving the HTTP API

    uvicorn.run("prompt_registry.api:app", host=a.host, port=a.port)


def main(argv=None):
    p = argparse.ArgumentParser(prog="prompt_registry.cli", description="Common Registry command line")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init-db", help="create the schema (and roles, as an admin)")
    s.add_argument("--roles", action="store_true", help="also create the roles (run once as an admin)")
    s.set_defaults(func=cmd_init_db)

    s = sub.add_parser("push", help="save a prompt version and queue its eval run")
    s.add_argument("file", help="JSON file describing the version")
    s.set_defaults(func=cmd_push)

    s = sub.add_parser("get", help="print the live version of an agent")
    s.add_argument("agent")
    s.add_argument("--major", type=int, required=True)
    s.add_argument("--env", default="prod", choices=ENVS)
    s.set_defaults(func=cmd_get)

    s = sub.add_parser("evaluate", help="run pending evals; exit 1 unless every run passed")
    s.add_argument("run_id", nargs="?", type=int)
    s.add_argument("--pending", action="store_true", help="evaluate every pending run")
    s.add_argument("--repeats", type=int, default=3)
    s.add_argument("--no-enable-dev", action="store_true", help="do not enable a passing version in dev")
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("promote", help="make a version live in an environment")
    s.add_argument("version_id", type=int)
    s.add_argument("env", choices=ENVS)
    s.add_argument("--why", required=True)
    s.set_defaults(func=cmd_promote)

    s = sub.add_parser("deploy", help="switch a version on or off in an environment")
    s.add_argument("version_id", type=int)
    s.add_argument("env", choices=ENVS)
    s.add_argument("--why", required=True)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--on", action="store_true")
    g.add_argument("--off", action="store_true")
    s.set_defaults(func=cmd_deploy)

    s = sub.add_parser("report", help="print the report of an eval run")
    s.add_argument("run_id", type=int)
    s.set_defaults(func=cmd_report)

    s = sub.add_parser("add-cases", help="add test cases from a JSONL file")
    s.add_argument("file")
    s.set_defaults(func=cmd_add_cases)

    s = sub.add_parser("export", help="write outputs of a run as JSONL for blind labelling")
    s.add_argument("run_id", type=int)
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("import", help="import labelled outputs from a JSONL file")
    s.add_argument("file")
    s.set_defaults(func=cmd_import)

    s = sub.add_parser("validate-judge", help="check a judge against human labels; exit 1 if it fails")
    s.add_argument("judge_id", type=int)
    s.add_argument("--agent", required=True)
    s.add_argument("--version-id", type=int, required=True)
    s.add_argument("--repeats", type=int, default=3)
    s.set_defaults(func=cmd_validate_judge)

    s = sub.add_parser("serve", help="run the HTTP API with uvicorn")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)

    a = p.parse_args(argv)
    if a.cmd == "serve":  # the API reads its own database settings, not REGISTRY_URL
        cmd_serve(a)
        sys.exit(0)

    url = os.environ.get("REGISTRY_URL")
    if not url:
        sys.exit("error: REGISTRY_URL is not set (export your own Postgres conninfo, e.g. "
                 "'host=... dbname=... user=... password=...')")
    store, code = None, 0
    try:
        store = PostgresStore(url)
        code = a.func(store, a) or 0
    except (KeyError, LookupError, ValueError, psycopg.Error) as e:
        print(f"error: {e}", file=sys.stderr)
        code = 1
    finally:
        if store is not None:
            store.close()
    sys.exit(code)


if __name__ == "__main__":
    main()

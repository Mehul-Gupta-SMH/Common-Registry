"""Eval runner, code checks, judge, release gate and judge validation (DESIGN.md: Evaluation)."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

import jsonschema

from .model import Model
from .store import Store

SEVERITY = ["none", "minor", "major", "critical"]
TOKEN = re.compile(r"^[\w\-:./+]+$")  # single-token strings (IDs, dates, codes, labels) are checked by code
FENCE = re.compile(r"^\s*```(?:json)?|```\s*$")
JUDGE_KEYS = {"matched": list, "missing": list, "extra": list, "contradicted": list, "severity": str, "reason": str}


def worst(*sevs: str) -> str:
    return max(sevs, key=SEVERITY.index, default="none")


def passing(sev: str) -> bool:
    return sev in ("none", "minor")


def output_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _code_field(v) -> bool:
    return isinstance(v, (int, float, bool)) or v is None or (isinstance(v, str) and bool(TOKEN.match(v)))


def judge_call(model: Model, judge: dict, case_input, truth, answer) -> dict:
    """The judge sees input, ground truth and answer only: never which version wrote it."""
    out = model.complete(judge, json.dumps({"input": case_input, "ground_truth": truth, "answer": answer}))
    v = json.loads(FENCE.sub("", out["text"]).strip())  # models often wrap JSON in ```json fences
    if not isinstance(v, dict) or any(not isinstance(v.get(k), t) for k, t in JUDGE_KEYS.items()) \
            or v["severity"] not in SEVERITY:
        raise ValueError(f"judge returned an invalid verdict: {out['text'][:200]}")
    return {k: v[k] for k in JUDGE_KEYS}


def grade(text: str, case: dict, output_schema: dict, model: Model | None, judge: dict | None) -> dict:
    """Code checks on schema and single-token fields; the judge (if any) grades the rest."""
    try:
        out = json.loads(text)
        jsonschema.validate(out, output_schema)
    except (ValueError, jsonschema.ValidationError) as e:
        return {"schema_ok": False, "severity": "critical", "reason": f"schema: {str(e)[:200]}",
                "matched": [], "missing": [], "extra": [], "contradicted": []}
    truth = case["ground_truth"]
    if not isinstance(truth, dict) or not isinstance(out, dict):
        truth, out = {"value": truth}, {"value": out}
    v = {"schema_ok": True, "matched": [], "missing": [], "extra": [], "contradicted": [], "reason": ""}
    rest = {}
    for k, want in truth.items():
        if not _code_field(want) and judge:
            rest[k] = want
        elif k not in out:
            v["missing"].append(k)
        elif out[k] == want:
            v["matched"].append(k)
        else:
            v["contradicted"].append(k)
    sev = ("critical" if case["critical"] else "major") if v["missing"] or v["contradicted"] else "none"
    if v["missing"] or v["contradicted"]:
        v["reason"] = f"code check: missing {v['missing']}, wrong {v['contradicted']}"
    if rest:
        j = judge_call(model, judge, case["input"], rest, {k: x for k, x in out.items() if k not in truth or k in rest})
        for k in ("matched", "missing", "extra", "contradicted"):
            v[k] += j[k]
        sev = worst(sev, j["severity"])
        v["reason"] = "; ".join(r for r in (v["reason"], j["reason"]) if r)
    v["severity"] = sev
    return v


def _run_one(model, version, case, judge):
    res = model.complete(version, json.dumps(case["input"]))
    v = grade(res["text"], case, version["output_schema"], model, judge)
    return {**v, "text": res["text"], "hash": output_hash(res["text"]),
            "tokens": res["tokens"], "latency_ms": res["latency_ms"], "cost_usd": res.get("cost_usd")}


def run_versions(model: Model, versions: list[dict], cases: list[dict], judge: dict | None,
                 repeats: int = 3, workers: int = 8) -> dict[int, dict[int, dict]]:
    """Each version on each case, `repeats` times. Returns {version_id: {case_id: case_result}}."""
    jobs = [(v, c) for v in versions for c in cases for _ in range(repeats)]
    with ThreadPoolExecutor(workers) as pool:
        runs = list(pool.map(lambda j: _run_one(model, j[0], j[1], judge), jobs))
    grouped = defaultdict(lambda: defaultdict(list))
    for (v, c), r in zip(jobs, runs):
        grouped[v["id"]][c["id"]].append(r)
    return {vid: {cid: {
        "severity": worst(*(r["severity"] for r in rs)),  # worst of the repeats: a flaky pass is a fail
        "schema_ok": all(r["schema_ok"] for r in rs),
        **{k: sum(len(r[k]) for r in rs) for k in ("matched", "missing", "extra", "contradicted")},
        "tokens": mean(r["tokens"] for r in rs),
        "cost_usd": _mean_known([r["cost_usd"] for r in rs]),  # the version's own calls; judge calls aren't counted
        "latency_ms": mean(r["latency_ms"] for r in rs),
        "runs": [{k: r[k] for k in ("text", "hash", "severity", "reason")} for r in rs],
    } for cid, rs in by_case.items()} for vid, by_case in grouped.items()}


def _mean_known(xs, digits=None):
    """Mean, or None if any value is unknown: a partial cost would compare unfairly."""
    if not xs or any(x is None for x in xs):
        return None
    return round(mean(xs), digits) if digits else mean(xs)


def _ratio(a, b):
    return round(a / b, 4) if b else None


def summarize(results: dict[int, dict], cases: list[dict], output_schema: dict) -> dict:
    """Per-stratum and blended figures for one version."""
    groups = defaultdict(list)
    for c in cases:
        groups[c["stratum"]].append(c)
    groups["all"] = cases
    out = {}
    for name, cs in groups.items():
        rs = [results[c["id"]] for c in cs]
        m, mi, ex, co = (sum(r[k] for r in rs) for k in ("matched", "missing", "extra", "contradicted"))
        out[name] = {
            "cases": len(rs), "passing": sum(passing(r["severity"]) for r in rs),
            "critical": sum(r["severity"] == "critical" for r in rs),
            "major": sum(r["severity"] == "major" for r in rs),
            "schema_invalid": sum(not r["schema_ok"] for r in rs),
            "precision": _ratio(m, m + ex + co), "recall": _ratio(m, m + mi),
            "tokens": round(mean(r["tokens"] for r in rs), 1) if rs else None,
            "cost_usd": _mean_known([r["cost_usd"] for r in rs], 6),
            "latency_ms": round(mean(r["latency_ms"] for r in rs), 1) if rs else None,
        }
    out["all"]["classes"] = class_metrics(results, cases, output_schema)
    return out


def class_metrics(results, cases, output_schema) -> dict:
    """Accuracy and macro P/R/F1 for every enum property of the output schema (labelled-class tasks)."""
    props = {k: p for k, p in output_schema.get("properties", {}).items() if "enum" in p}
    report = {}
    for k in props:
        pairs = []
        for c in cases:
            if isinstance(c["ground_truth"], dict) and k in c["ground_truth"]:
                for run in results[c["id"]]["runs"]:
                    try:
                        got = json.loads(run["text"]).get(k)
                    except (ValueError, AttributeError):
                        got = None
                    pairs.append((c["ground_truth"][k], got))
        if not pairs:
            continue
        f1s, ps, rs = [], [], []
        for label in {t for t, _ in pairs}:
            tp = sum(t == label and g == label for t, g in pairs)
            p, r = _ratio(tp, sum(g == label for _, g in pairs)) or 0, _ratio(tp, sum(t == label for t, _ in pairs)) or 0
            ps.append(p); rs.append(r); f1s.append(2 * p * r / (p + r) if p + r else 0)
        report[k] = {"accuracy": _ratio(sum(t == g for t, g in pairs), len(pairs)),
                     "macro_precision": round(mean(ps), 4), "macro_recall": round(mean(rs), 4),
                     "macro_f1": round(mean(f1s), 4)}
    return report


def gate(cand: dict, base: dict | None, cases: list[dict]) -> list[dict]:
    """Release gate checks (DESIGN.md: Release gate) on one subset of cases."""
    def check(name, ok, detail=""):
        return {"check": name, "passed": bool(ok), "detail": detail}

    sev = lambda res, c: res[c["id"]]["severity"]
    checks = [check("output schema", all(cand[c["id"]]["schema_ok"] for c in cases),
                    f"{sum(not cand[c['id']]['schema_ok'] for c in cases)} cases with invalid runs")]
    if base is None:  # first version of this agent: nothing to compare against
        crit = [c["id"] for c in cases if sev(cand, c) == "critical"]
        return checks + [check("no critical failures", not crit, f"cases {crit}")]
    new_crit = [c["id"] for c in cases if sev(cand, c) == "critical" and sev(base, c) != "critical"]
    checks.append(check("new critical failures", not new_crit, f"cases {new_crit}"))
    majors = defaultdict(lambda: [0, 0])
    for c in cases:
        majors[c["stratum"]][0] += sev(base, c) == "major"
        majors[c["stratum"]][1] += sev(cand, c) == "major"
    worse = {s: f"{b}->{n}" for s, (b, n) in majors.items() if n > b}
    checks.append(check("major failures do not increase in any group", not worse, str(worse)))
    was_ok = [c for c in cases if passing(sev(base, c))]
    crit_broke = [c["id"] for c in was_ok if c["critical"] and not passing(sev(cand, c))]
    checks.append(check("previously passing critical cases still pass", not crit_broke, f"cases {crit_broke}"))
    other = [c for c in was_ok if not c["critical"]]
    broke = [c["id"] for c in other if not passing(sev(cand, c))]
    checks.append(check("at most 2% of other passing cases break", len(broke) <= 0.02 * len(other),
                        f"{len(broke)} of {len(other)}: {broke}"))
    fixed = [c["id"] for c in cases if not passing(sev(base, c)) and passing(sev(cand, c))]
    checks.append(check("lift: at least one failing case now passes", fixed, f"fixed {fixed}"))
    return checks


def cost_latency(cand_sum: dict, base_sum: dict | None) -> list[dict]:
    if base_sum is None:
        return []
    c, b = cand_sum["all"], base_sum["all"]
    if c["cost_usd"] is not None and b["cost_usd"] is not None:  # dollars: tokens can't compare different models
        cost = ("cost", b["cost_usd"], c["cost_usd"], f"${b['cost_usd']:.6f} -> ${c['cost_usd']:.6f} per case")
    else:
        cost = ("cost", b["tokens"], c["tokens"], f"{b['tokens']} -> {c['tokens']} tokens per case "
                                                  "(no price for one of the models, so tokens are compared)")
    return [{"check": f"{name} at most 20% above live", "passed": not was or now <= 1.2 * was, "detail": detail}
            for name, was, now, detail in (cost, ("latency", b["latency_ms"], c["latency_ms"],
                                                  f"{b['latency_ms']} -> {c['latency_ms']} ms"))]


def judge_trusted(store: Store, judge_id: int, agent: str) -> bool:
    for run in store.list_runs(version_id=judge_id, status="validation"):
        if run["results"].get("agent") == agent:
            return run["results"]["passed"]
    return False


def evaluate(store: Store, model: Model, run_id: int, repeats: int = 3, enable_dev: bool = True) -> dict:
    """Execute a pending eval run: score candidate and live baseline, apply the gate, enable in dev on a pass."""
    run = store.get_run(run_id)
    cand = store.get_version(run["version_id"])
    base = store.get_version(run["baseline_id"]) if run["baseline_id"] else None
    judge = store.get_version(run["judge_id"]) if run["judge_id"] else None
    cases = store.load_cases(cand["agent"])
    if not cases:
        raise ValueError(f"no test cases for agent {cand['agent']}")
    try:
        res = run_versions(model, [v for v in (cand, base) if v], cases, judge, repeats)
    except Exception as e:  # gateway or judge failure: record it, never pass silently
        store.save_run({"id": run_id, "status": "error", "results": {"error": str(e)[:1000]}})
        raise
    c_res, b_res = res[cand["id"]], base and res[base["id"]]
    c_sum = summarize(c_res, cases, cand["output_schema"])
    b_sum = base and summarize(b_res, cases, base["output_schema"])
    visible, hidden = [c for c in cases if not c["hidden"]], [c for c in cases if c["hidden"]]
    # hidden cases get the regression rules; lift is judged on visible cases, or a fix could never ship
    hidden_checks = [dict(c, check="hidden: " + c["check"]) for c in gate(c_res, b_res, hidden)
                     if hidden and not c["check"].startswith("lift")]
    checks = gate(c_res, b_res, visible) + hidden_checks + cost_latency(c_sum, b_sum)
    passed = all(c["passed"] for c in checks)
    status = "failed" if not passed else ("advisory" if judge and not judge_trusted(store, judge["id"], cand["agent"])
                                          else "passed")
    results = {
        "checks": checks, "candidate": c_sum, "baseline": b_sum, "repeats": repeats,
        "fixed": [c["id"] for c in cases if b_res and not passing(b_res[c["id"]]["severity"])
                  and passing(c_res[c["id"]]["severity"])],
        "broke": [c["id"] for c in cases if b_res and passing(b_res[c["id"]]["severity"])
                  and not passing(c_res[c["id"]]["severity"])],
        # broken visible cases go back to the author in full; hidden ones only as counts above
        "failures": [{"case_id": c["id"], "stratum": c["stratum"], "input": c["input"],
                      "ground_truth": c["ground_truth"], **c_res[c["id"]]}
                     for c in visible if not passing(c_res[c["id"]]["severity"])],
    }
    store.save_run({"id": run_id, "status": status, "case_ids": [c["id"] for c in cases], "results": results,
                    "outputs": {c["id"]: [r["text"] for r in c_res[c["id"]]["runs"]] for c in cases}})
    if status == "passed" and enable_dev:
        store.promote(cand["id"], "dev", f"eval run {run_id} passed", {"run_id": run_id})
    return {"status": status, **results}


def weighted_kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Quadratic-weighted Cohen's kappa on the 4 severity levels."""
    if not pairs:
        return None
    n, k = len(pairs), len(SEVERITY)
    idx = [(SEVERITY.index(a), SEVERITY.index(b)) for a, b in pairs]
    ra, rb = Counter(a for a, _ in idx), Counter(b for _, b in idx)
    w = lambda i, j: (i - j) ** 2 / (k - 1) ** 2
    observed = sum(w(i, j) for i, j in idx) / n
    expected = sum(w(i, j) * ra[i] * rb[j] for i in range(k) for j in range(k)) / n / n
    return round(1 - observed / expected, 4) if expected else 1.0


def validate_judge(store: Store, model: Model, judge_id: int, agent: str, version_id: int, repeats: int = 3) -> dict:
    """Grade every human-labelled output 3 times and compare with the humans (DESIGN.md: Judge validation).

    version_id supplies the output schema used for grading. The verdict is saved as a 'validation' run."""
    judge, version = store.get_version(judge_id), store.get_version(version_id)
    cases = {c["id"]: c for c in store.load_cases(agent)}
    labels = defaultdict(list)
    for a in store.load_annotations(agent):
        labels[(a["case_id"], a["output_hash"])].append(a)
    items = list(labels.items())

    def judge_item(item):
        (cid, _), anns = item
        return [grade(anns[0]["output"], cases[cid], version["output_schema"], model, judge)["severity"]
                for _ in range(repeats)]

    with ThreadPoolExecutor(8) as pool:
        verdicts = list(pool.map(judge_item, items))
    rows = []
    for ((cid, h), anns), sevs in zip(items, verdicts):
        rows.append({"case_id": cid, "hash": h, "hidden": cases[cid]["hidden"], "human": anns[0]["severity"],
                     "second": anns[1]["severity"] if len(anns) > 1 else None,
                     "judge": Counter(sevs).most_common(1)[0][0], "consistent": len(set(sevs)) == 1})
    serious = ("critical", "major")
    missed = [r["case_id"] for r in rows if r["human"] == "critical" and r["judge"] in ("minor", "none")]
    missed_hidden = [r["case_id"] for r in rows if r["hidden"] and r["case_id"] in missed]
    recall = _ratio(sum(r["judge"] in serious for r in rows if r["human"] in serious),
                    sum(r["human"] in serious for r in rows))
    precision = _ratio(sum(r["human"] in serious for r in rows if r["judge"] in serious),
                       sum(r["judge"] in serious for r in rows))
    kappa = weighted_kappa([(r["human"], r["judge"]) for r in rows])
    human_kappa = weighted_kappa([(r["human"], r["second"]) for r in rows if r["second"]])
    consistency = _ratio(sum(r["consistent"] for r in rows), len(rows))
    checks = [
        {"check": "at least 100 labelled outputs", "passed": len(rows) >= 100, "detail": str(len(rows))},
        {"check": "critical cases marked minor or none: zero on the hidden set", "passed": not missed_hidden,
         "detail": f"hidden {missed_hidden}, all {missed}"},
        {"check": "recall on critical and major >= 95%", "passed": (recall or 0) >= 0.95, "detail": str(recall)},
        {"check": "precision on critical and major >= 80%", "passed": (precision or 0) >= 0.80, "detail": str(precision)},
        {"check": "weighted kappa >= 0.7 or within 0.05 of human-to-human",
         "passed": (kappa or 0) >= 0.7 or (human_kappa is not None and (kappa or 0) >= human_kappa - 0.05),
         "detail": f"judge {kappa}, humans {human_kappa}"},
        {"check": f"same verdict across {repeats} runs >= 95%", "passed": (consistency or 0) >= 0.95,
         "detail": str(consistency)},
    ]
    # a missed critical anywhere makes the judge advisory only, whatever the other numbers say
    passed = all(c["passed"] for c in checks) and not missed
    results = {"agent": agent, "passed": passed, "checks": checks, "rows": rows}
    store.save_run({"version_id": judge_id, "status": "validation", "results": results})
    return results

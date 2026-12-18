import json

import pytest

from conftest import VERSION, FakeModel
from prompt_registry.evaluate import evaluate, gate, output_hash, validate_judge, weighted_kappa

CASES = [("bug", "s1", True), ("billing", "s1", False), ("other", "s2", False), ("bug", "s2", False)]
good = lambda d: {"label": d["want"], "note": d.get("note", "")}


@pytest.fixture
def setup(as_):
    dan, cora, ci, alice = as_("dan"), as_("cora"), as_("ci"), as_("alice")
    ids = [cora.add_case(dict(agent="triage", stratum=s, critical=c, input={"want": w}, ground_truth={"label": w}))
           for w, s, c in CASES]
    hid = cora.add_case(dict(agent="triage", stratum="s1", hidden=True, input={"want": "other"},
                             ground_truth={"label": "other"}))
    return dan, cora, ci, alice, ids, hid


def test_first_version_passes_and_goes_to_dev(setup):
    dan, _, ci, _, _, _ = setup
    vid, rid = dan.push(VERSION | {"prompt": "good"})
    r = evaluate(ci, FakeModel({"good": good}), rid, repeats=2)
    assert r["status"] == "passed", r["checks"]
    assert ci.find_live("triage", 1, "dev")["id"] == vid
    assert r["candidate"]["all"]["classes"]["label"]["accuracy"] == 1.0
    assert set(ci.get_outputs(rid)) == {str(i) for i in ci.get_run(rid)["case_ids"]}


def test_breaking_a_critical_case_fails_and_reports_visible_failures(setup):
    dan, _, ci, alice, ids, hid = setup
    base, rid = dan.push(VERSION | {"prompt": "good"})
    evaluate(ci, FakeModel({"good": good}), rid)
    _, rid2 = dan.push(VERSION | {"prompt": "bad"})
    assert ci.get_run(rid2)["baseline_id"] == base
    bad = lambda d: {"label": "other"}  # breaks bug/billing, keeps 'other'
    r = evaluate(ci, FakeModel({"good": good, "bad": bad}), rid2)
    assert r["status"] == "failed"
    failed = {c["check"] for c in r["checks"] if not c["passed"]}
    assert {"new critical failures", "previously passing critical cases still pass",
            "lift: at least one failing case now passes"} <= failed
    assert {f["case_id"] for f in r["failures"]} == {ids[0], ids[1], ids[3]}  # hidden case never listed
    assert ci.find_live("triage", 1, "dev")["id"] == base


def test_lift_passes_but_untrusted_judge_is_advisory(setup):
    dan, _, ci, alice, ids, _ = setup
    judge, _ = dan.push(dict(VERSION, agent="triage.judge", prompt="JUDGE"))
    alice.set_deployment(judge, "prod", True, "judge")
    flaky = lambda d: {"label": "other"} if d["want"] == "billing" else good(d)
    base, rid = dan.push(VERSION | {"prompt": "flaky"})
    assert ci.get_run(rid)["judge_id"] == judge
    evaluate(ci, FakeModel({"flaky": flaky}), rid)  # first version: billing fails (major) -> failed
    alice.promote(base, "prod", "accept for now")
    _, rid2 = dan.push(VERSION | {"prompt": "good"})
    r = evaluate(ci, FakeModel({"flaky": flaky, "good": good}), rid2)
    assert all(c["passed"] for c in r["checks"]), [c for c in r["checks"] if not c["passed"]]
    assert r["fixed"] == [ids[1]]
    assert r["status"] == "advisory"  # judge never validated: no automatic dev enablement
    assert ci.find_live("triage", 1, "dev") is None


def test_schema_and_cost_gates(setup):
    dan, _, ci, _, _, _ = setup
    _, rid = dan.push(VERSION | {"prompt": "good"})
    evaluate(ci, FakeModel({"good": good}), rid)
    _, rid2 = dan.push(VERSION | {"prompt": "prose"})
    r = evaluate(ci, FakeModel({"good": good, "prose": lambda d: "Sure! It's a bug."}), rid2, repeats=1)
    assert not next(c for c in r["checks"] if c["check"] == "output schema")["passed"]
    _, rid3 = dan.push(VERSION | {"prompt": "wordy"})
    r = evaluate(ci, FakeModel({"good": good, "wordy": good}, tokens={"good": 100, "wordy": 500}), rid3)
    cost = next(c for c in r["checks"] if c["check"].startswith("cost"))
    assert not cost["passed"] and "tokens are compared" in cost["detail"]  # no prices known: tokens decide


def test_cost_gate_compares_dollars_when_prices_are_known(setup):
    dan, _, ci, alice, _, _ = setup
    base, rid = dan.push(VERSION | {"prompt": "good"})
    evaluate(ci, FakeModel({"good": good}), rid)
    alice.promote(base, "prod", "live")
    prices = {"good": 0.002, "cheap": 0.0005, "pricey": 0.004}
    for prompt, ok in (("cheap", True), ("pricey", False)):  # a cheaper model may well use more tokens
        _, r_id = dan.push(VERSION | {"prompt": prompt})
        r = evaluate(ci, FakeModel({"good": good, prompt: good}, tokens={"good": 100, prompt: 900},
                                   cost=prices), r_id, repeats=1)
        cost = next(c for c in r["checks"] if c["check"].startswith("cost"))
        assert cost["passed"] is ok and "$" in cost["detail"], cost
        assert r["candidate"]["all"]["cost_usd"] == prices[prompt]


def test_gateway_failure_marks_run_error(setup):
    dan, _, ci, _, _, _ = setup
    _, rid = dan.push(VERSION | {"prompt": "boom"})
    with pytest.raises(KeyError):
        evaluate(ci, FakeModel({}), rid)
    assert ci.get_run(rid)["status"] == "error"


def test_judge_validation(setup):
    dan, cora, ci, alice, ids, hid = setup
    judge, _ = dan.push(dict(VERSION, agent="triage.judge", prompt="JUDGE"))
    vid = dan.add_version(VERSION)
    # humans call a wrong label critical on the critical case; the grader agrees (code check, critical case)
    for cid, out, sev in [(ids[0], {"label": "other"}, "critical"), (ids[1], {"label": "billing"}, "none")]:
        text = json.dumps(out)
        cora.save_annotation({"case_id": cid, "output": text, "output_hash": output_hash(text), "severity": sev})
    r = validate_judge(ci, FakeModel({}), judge, "triage", vid)
    checks = {c["check"]: c["passed"] for c in r["checks"]}
    assert not checks["at least 100 labelled outputs"] and not r["passed"]
    assert checks["critical cases marked minor or none: zero on the hidden set"]
    assert ci.list_runs(version_id=judge, status="validation")[0]["results"]["passed"] is False


def test_weighted_kappa_and_gate_units():
    assert weighted_kappa([("none", "none"), ("critical", "critical"), ("major", "major")]) == 1.0
    assert weighted_kappa([("none", "critical"), ("critical", "none")]) < 0
    cases = [{"id": i, "stratum": "s", "critical": False} for i in range(100)]
    ok = {i: {"severity": "none", "schema_ok": True} for i in range(100)}
    cand = {**ok, 0: {"severity": "major", "schema_ok": True}, 1: {"severity": "major", "schema_ok": True}}
    base = {**ok, 2: {"severity": "minor", "schema_ok": True}}
    checks = {c["check"]: c["passed"] for c in gate(cand, base, cases)}
    assert not checks["major failures do not increase in any group"]
    assert checks["at most 2% of other passing cases break"]  # 2 of 100
    assert not checks["lift: at least one failing case now passes"]

import psycopg
import pytest

from conftest import VERSION
from prompt_registry import get_prompt


def test_add_get_and_deploy(as_):
    dan, ci = as_("dan"), as_("ci")
    vid = dan.add_version(VERSION)
    assert dan.get_version(vid)["params"] == {"temperature": 0}
    assert dan.find_live("triage", 1, "dev") is None
    ci.set_deployment(vid, "dev", True, "eval passed")
    live = dan.find_live("triage", 1, "dev")
    assert live["id"] == vid
    assert live["deployments"]["dev"]["history"][0]["by"] == "ci"


def test_permissions(as_):
    dan, ci, alice = as_("dan"), as_("ci"), as_("alice")
    vid = dan.add_version(VERSION)
    for who, env in [(ci, "prod"), (dan, "dev"), (dan, "prod")]:
        with pytest.raises(psycopg.errors.RaiseException, match="not allowed"):
            who.set_deployment(vid, env, True, "sneaky")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        dan.conn.execute("update prompt_version set deployments = '{}'")
    with pytest.raises(psycopg.errors.RaiseException, match="unknown env"):
        alice.set_deployment(vid, "staging", True, "x")
    with pytest.raises(psycopg.errors.RaiseException, match="no version"):
        alice.set_deployment(999, "dev", True, "x")
    with pytest.raises(ValueError):
        dan.add_version(VERSION | {"bogus": 1})


def test_one_live_per_env_and_promote(as_):
    dan, alice = as_("dan"), as_("alice")
    old, new = dan.add_version(VERSION), dan.add_version(VERSION)
    alice.set_deployment(old, "prod", True, "first")
    with pytest.raises(psycopg.errors.UniqueViolation):
        alice.set_deployment(new, "prod", True, "two live")
    alice.promote(new, "prod", "better")
    assert alice.find_live("triage", 1, "prod")["id"] == new
    assert alice.get_version(old)["deployments"]["prod"]["enabled"] is False


def test_get_prompt_caches_last_good(as_):
    dan, alice = as_("dan"), as_("alice")
    vid = dan.add_version(VERSION)
    with pytest.raises(LookupError):
        get_prompt(dan, "triage", 1)
    alice.set_deployment(vid, "prod", True, "go")
    assert get_prompt(dan, "triage", 1)["id"] == vid
    dan.conn.close()  # store now fails
    assert get_prompt(dan, "triage", 1)["id"] == vid
    with pytest.raises(psycopg.OperationalError):
        get_prompt(dan, "triage", 1, "uat")  # nothing cached for uat


def test_hidden_cases_and_outputs_are_curator_only(as_):
    dan, cora, ci = as_("dan"), as_("cora"), as_("ci")
    case = dict(agent="triage", stratum="s", input={}, ground_truth={"label": "bug"})
    dan.add_case(case)
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        dan.add_case(case | {"hidden": True})
    cora.add_case(case | {"hidden": True})
    assert len(dan.load_cases("triage")) == 1 and len(ci.load_cases("triage")) == 2
    vid, rid = dan.push(VERSION)
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        dan.get_outputs(rid)
    with pytest.raises(psycopg.errors.InsufficientPrivilege):  # developers cannot forge a result
        dan.save_run({"version_id": vid, "status": "passed"})
    with pytest.raises(psycopg.errors.InsufficientPrivilege):  # nor label outputs
        dan.save_annotation({"case_id": 1, "output_hash": "h", "output": "x", "severity": "none"})
    assert cora.get_outputs(rid) == {}

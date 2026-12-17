import base64

import pytest
from fastapi.testclient import TestClient

from conftest import VERSION, FakeModel
from prompt_registry import api


def auth(user):
    return {"Authorization": "Basic " + base64.b64encode(f"{user}:x".encode()).decode()}


@pytest.fixture
def client(db_url, monkeypatch):
    monkeypatch.setenv("REGISTRY_DATABASE_URL", db_url)
    monkeypatch.setenv("EVAL_DATABASE_URL", db_url + " user=ci")
    monkeypatch.setattr(api, "OpenAICompatible", lambda: FakeModel({"good": lambda d: {"label": d["want"]}}))
    return TestClient(api.app)


def test_flow_through_the_api(client):
    c = client
    assert c.get("/api/me").status_code == 401
    assert c.get("/api/me", headers=auth("nobody")).status_code == 401
    assert c.get("/api/me", headers=auth("alice")).json()["roles"] == ["developer", "approver"]
    assert "<html" in c.get("/", headers=auth("dan")).text

    body = {k: v for k, v in VERSION.items() if k != "author"} | {"prompt": "good"}
    assert c.post("/api/versions", json=body | {"output_schema": {"type": 5}}, headers=auth("dan")).status_code == 400
    assert c.post("/api/cases", json={"agent": "triage", "stratum": "s", "input": {"want": "bug"},
                                      "ground_truth": {"label": "bug"}, "critical": True},
                  headers=auth("dan")).status_code == 201
    r = c.post("/api/versions", json=body, headers=auth("dan")).json()
    vid, rid = r["version_id"], r["run_id"]
    assert c.get(f"/api/versions/{vid}", headers=auth("dan")).json()["author"] == "dan"  # from the login, not the body

    assert c.post(f"/api/runs/{rid}/evaluate", json={"repeats": 1}, headers=auth("dan")).status_code == 202
    run = c.get(f"/api/runs/{rid}", headers=auth("dan")).json()  # TestClient runs background tasks before returning
    assert run["status"] == "passed", run["results"]
    assert c.post(f"/api/runs/{rid}/evaluate", json={}, headers=auth("dan")).status_code == 409
    assert c.get(f"/api/runs/{rid}/outputs", headers=auth("dan")).status_code == 403
    assert c.get(f"/api/runs/{rid}/outputs", headers=auth("cora")).status_code == 200

    assert c.get("/api/prompts/triage?contract_major=1&env=dev", headers=auth("dan")).json()["id"] == vid
    assert c.get("/api/prompts/triage?contract_major=1", headers=auth("dan")).status_code == 404
    promote = {"env": "prod", "why": "ship"}
    assert c.post(f"/api/versions/{vid}/promote", json=promote, headers=auth("dan")).status_code == 403
    assert c.post(f"/api/versions/{vid}/promote", json=promote, headers=auth("alice")).status_code == 204
    assert c.get("/api/prompts/triage?contract_major=1", headers=auth("dan")).json()["id"] == vid
    assert c.post(f"/api/versions/{vid}/promote", json={"env": "qa", "why": "x"}, headers=auth("alice")).status_code == 422
    assert c.get("/api/versions/999", headers=auth("dan")).status_code == 404

    assert c.post("/api/annotations", json={"case_id": 1, "output": "{}", "severity": "none"},
                  headers=auth("dan")).status_code == 403
    assert c.post("/api/annotations", json={"case_id": 1, "output": "{}", "severity": "none"},
                  headers=auth("cora")).status_code == 201
    assert c.get("/api/annotations?agent=triage", headers=auth("cora")).json()[0]["labeller"] == "cora"

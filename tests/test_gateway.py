"""The real HTTP connector against an emulated gateway: wire format, retries, and error reporting."""
from unittest import mock

import litellm
import pytest

from conftest import VERSION
from gateway_emulator import Gateway
from prompt_registry.evaluate import evaluate
from prompt_registry.model import LiteLLM
from test_evaluate import good, setup  # noqa: F401  (setup is a fixture)


def test_eval_over_http_sends_the_version_as_written(setup):
    dan, _, ci, _, _, _ = setup
    vid, rid = dan.push(VERSION | {"prompt": "good", "model": "openai/m"})
    with Gateway({"good": good}) as gw:
        r = evaluate(ci, LiteLLM(gw.url, "test-key"), rid, repeats=1)
    assert r["status"] == "passed", r["checks"]
    sent = gw.requests[0]
    assert sent["auth"] == "Bearer test-key" and sent["path"] == "/v1/chat/completions"
    assert sent["body"]["model"] == "m" and sent["body"]["temperature"] == 0
    assert [m["role"] for m in sent["body"]["messages"]] == ["system", "user"]
    assert r["candidate"]["all"]["tokens"] > 0  # read from the gateway's usage block


def test_rate_limits_and_outages_are_retried(setup):
    dan, _, ci, _, _, _ = setup
    _, rid = dan.push(VERSION | {"prompt": "good", "model": "openai/m"})
    with Gateway({"good": good}, faults=[429, 503, 429]) as gw:
        r = evaluate(ci, LiteLLM(gw.url, "test-key"), rid, repeats=1)
    assert r["status"] == "passed"
    assert len(gw.requests) == 5 + 3  # 5 cases, 3 retried


def test_judge_answer_in_code_fences_is_read(setup):
    dan, cora, ci, alice, _, _ = setup
    cora.add_case(dict(agent="triage", stratum="s3", input={"want": "bug", "note": "cannot log in"},
                       ground_truth={"label": "bug", "note": "cannot log in"}))
    judge, _ = dan.push(dict(VERSION, agent="triage.judge", prompt="JUDGE", model="openai/m"))
    alice.set_deployment(judge, "prod", True, "judge")
    _, rid = dan.push(VERSION | {"prompt": "good", "model": "openai/m"})
    with Gateway({"good": good}, fence_judge=True) as gw:
        r = evaluate(ci, LiteLLM(gw.url, "test-key"), rid, repeats=1)
    assert r["status"] == "advisory", r  # judged fine; advisory only because the judge isn't validated
    assert any(q["body"]["messages"][0]["content"] == "JUDGE" for q in gw.requests)


@pytest.mark.parametrize("key, model, says", [("wrong", "m", "AuthenticationError: OpenAIException - invalid api key"),
                                              ("test-key", "nope", "NotFoundError: OpenAIException - model nope not found")])
def test_client_errors_fail_fast_with_the_gateways_reason(setup, key, model, says):
    dan, _, ci, _, _, _ = setup
    _, rid = dan.push(VERSION | {"prompt": "good", "model": "openai/" + model})
    with Gateway({"good": good}) as gw, pytest.raises(Exception):
        evaluate(ci, LiteLLM(gw.url, key), rid, repeats=1)
    assert says in ci.get_run(rid)["results"]["error"]
    assert len(gw.requests) <= 8  # no retries on 4xx: at most one request per worker


def test_cost_ignores_prompt_caching():
    """A cached reply is billed less; both versions must still be priced alike."""
    usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100,
             "prompt_tokens_details": {"cached_tokens": 900}}
    reply = litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": "{}"}}], usage=usage)
    with mock.patch.object(litellm, "completion", return_value=reply):
        r = LiteLLM().complete({"model": "gpt-4o", "params": {}, "prompt": "p"}, "{}")
    assert r["cost_usd"] == pytest.approx(1000 * 2.5e-6 + 100 * 1e-5)

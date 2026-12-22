"""The claude-code connector against a fake `claude` CLI (CI has no Claude login)."""
import json
import os
import stat

import pytest

from prompt_registry.model import LiteLLM, list_price

FAKE = r'''#!/usr/bin/env python3
import json, os, sys
args, user = sys.argv[1:], sys.stdin.read()
log = os.environ["FAKE_LOG"]
with open(log, "a") as f:
    f.write(json.dumps({"args": args, "user": user, "cwd": os.getcwd(),
                        "system": open(args[args.index("--system-prompt-file") + 1]).read()}) + "\n")
calls = sum(1 for _ in open(log))
mode = os.environ["FAKE_MODE"]
if mode == "not-logged-in":
    sys.exit(print("Invalid API key · Please run /login", file=sys.stderr) or 1)
if mode == "404" or (mode == "429-once" and calls == 1):
    status = 404 if mode == "404" else 429
    print(json.dumps({"type": "result", "is_error": True, "api_error_status": status, "result": f"error {status}"}))
    sys.exit(1)
print(json.dumps({"type": "result", "is_error": False, "result": '{"label": "bug"}', "total_cost_usd": 0.0003,
                  "modelUsage": {"claude-haiku-5-5": {"canonicalModel": "claude-haiku-5-5", "outputTokens": 20}},
                  "usage": {"input_tokens": 5, "cache_creation_input_tokens": 1000, "output_tokens": 20}}))
'''
VERSION = {"model": "claude-code/haiku", "params": {"effort": "low"}, "prompt": "Classify the ticket."}


@pytest.fixture
def fake(tmp_path, monkeypatch):
    exe = tmp_path / "bin" / "claude"
    exe.parent.mkdir()
    exe.write_text(FAKE)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{exe.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "calls.jsonl"))
    monkeypatch.setattr("time.sleep", lambda s: None)

    def run(mode, version=VERSION):
        monkeypatch.setenv("FAKE_MODE", mode)
        try:
            return LiteLLM().complete(version, '{"text": "it crashes"}')
        finally:
            run.calls = [json.loads(x) for x in open(tmp_path / "calls.jsonl")] if (tmp_path / "calls.jsonl").exists() else []
            (tmp_path / "calls.jsonl").unlink(missing_ok=True)
    return run


def test_a_plain_model_call_on_the_logged_in_account(fake):
    r = fake("ok")
    assert r["text"] == '{"label": "bug"}' and r["tokens"] == 1025
    # list price of 1005 input + 20 output tokens, not the CLI's cache-dependent total_cost_usd
    assert r["cost_usd"] == pytest.approx(list_price("claude-haiku-5-5", 1005, 20)) and r["cost_usd"] != 0.0003
    call = fake.calls[0]
    assert call["system"] == "Classify the ticket." and call["user"] == '{"text": "it crashes"}'
    a = call["args"]
    assert a[a.index("--model") + 1] == "haiku" and a[a.index("--effort") + 1] == "low"
    assert a[a.index("--tools") + 1] == "" and a[a.index("--setting-sources") + 1] == ""  # no tools, no settings
    assert not os.path.exists(call["cwd"])  # ran in a throwaway folder: no CLAUDE.md picked up


def test_rate_limits_are_retried_other_errors_fail_fast(fake):
    assert fake("429-once")["text"] and len(fake.calls) == 2
    with pytest.raises(RuntimeError, match="claude-code 404: error 404"):
        fake("404")
    assert len(fake.calls) == 1
    with pytest.raises(RuntimeError, match="/login"):
        fake("not-logged-in")
    assert len(fake.calls) == 1


def test_params_it_cannot_honour_are_refused(fake):
    with pytest.raises(RuntimeError, match="temperature"):
        fake("ok", VERSION | {"params": {"temperature": 0}})
    assert fake.calls == []

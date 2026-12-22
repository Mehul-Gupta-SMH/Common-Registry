import json
import os
import re
import subprocess
import tempfile
import time
from typing import Protocol



def _litellm():
    """Imported on first model call: it takes seconds, and most CLI commands never call a model."""
    import litellm
    litellm.suppress_debug_info, litellm.telemetry, litellm.turn_off_message_logging = True, False, True
    return litellm


class Model(Protocol):
    def complete(self, version: dict, user: str) -> dict:
        """Run a prompt version on one input. Returns {"text", "tokens", "latency_ms", "cost_usd"}.
        cost_usd is None when the price of the model is unknown."""


def list_price(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Dollars at LiteLLM's list price with no cache discount, or None if the model has no listed price.
    Billed cost depends on what happens to be cached, which would make the live version (just evaluated) look
    cheaper than a new one; the release gate needs both priced the same way."""
    try:
        return sum(_litellm().cost_per_token(model=model, prompt_tokens=input_tokens,
                                             completion_tokens=output_tokens)) or None
    except Exception:  # self-hosted or unlisted model
        return None


class LiteLLM:
    """Any model LiteLLM supports ("anthropic/claude-opus-5-5", "gpt-4o", "gemini/gemini-2.5-pro", "openai/<name>"),
    or "claude-code/<model>" to run through the local Claude Code CLI on a Claude subscription (see claude_code).

    Provider keys come from the usual env vars (ANTHROPIC_API_KEY, OPENAI_API_KEY, ...). To route everything
    through one gateway or LiteLLM proxy, set api_base/api_key or MODEL_GATEWAY_URL / MODEL_GATEWAY_KEY.
    Retries 429/5xx/timeouts with backoff (Retry-After honoured); auth, not-found and bad-request errors fail fast.
    """

    def __init__(self, api_base: str | None = None, api_key: str | None = None, timeout: float = 120,
                 retries: int = 4):
        self.api_base = api_base or os.environ.get("MODEL_GATEWAY_URL")
        self.api_key = api_key or os.environ.get("MODEL_GATEWAY_KEY")
        self.timeout, self.retries = timeout, retries

    def complete(self, version: dict, user: str) -> dict:
        if version["model"].startswith("claude-code/"):
            return claude_code(version, user, self.timeout, self.retries)
        kw = dict(version["params"])
        if version.get("tools"):
            kw["tools"] = version["tools"]
        if self.api_base:
            kw["api_base"] = self.api_base
        if self.api_key:
            kw["api_key"] = self.api_key
        litellm = _litellm()
        for attempt in range(self.retries + 1):
            start = time.monotonic()
            try:  # num_retries=0: LiteLLM's own retry also retries 401/404, so retry here, transient errors only
                r = litellm.completion(model=version["model"], timeout=self.timeout, num_retries=0,
                                       messages=[{"role": "system", "content": version["prompt"]},
                                                 {"role": "user", "content": user}], **kw)
                break
            except Exception as e:  # stored on the eval run: keep it to one line with the provider's reason
                code = getattr(e, "status_code", None)
                transient = code in (408, 429) or (code or 0) >= 500 or \
                    isinstance(e, (litellm.APIConnectionError, litellm.Timeout))
                if attempt < self.retries and transient:
                    wait = getattr(getattr(e, "response", None), "headers", {}).get("retry-after", "")
                    time.sleep(min(float(wait) if wait.isdigit() else 2 ** attempt, 60))
                    continue
                msg = re.sub(r"^litellm\.\w+: (\w+: )?", "", " ".join(str(e).split()))
                raise RuntimeError(f"{type(e).__name__}: {msg[:300]}") from None
        cost = list_price(version["model"], r.usage.prompt_tokens, r.usage.completion_tokens) if r.usage else None
        return {"text": r.choices[0].message.content or "",
                "tokens": (r.usage.total_tokens if r.usage else 0) or 0,
                "latency_ms": (time.monotonic() - start) * 1000, "cost_usd": cost}


def claude_code(version: dict, user: str, timeout: float = 120, retries: int = 4) -> dict:
    """Run a version through the Claude Code CLI (`claude -p`), on the logged-in Claude account: no API key.

    "claude-code/sonnet", "claude-code/claude-opus-5-5", ...: whatever `claude --model` accepts. A plain model call:
    the version's prompt replaces Claude Code's system prompt, with no tools, settings, MCP servers or CLAUDE.md.
    params may hold only "effort". cost_usd is the list price without cache discounts, not what a subscription bills.
    """
    if version.get("tools") or set(version["params"]) - {"effort"}:
        raise RuntimeError("claude-code models take no tools and only the 'effort' param, "
                           f"not {sorted(set(version['params']) - {'effort'}) or 'tools'}")
    for attempt in range(retries + 1):
        start = time.monotonic()
        with tempfile.TemporaryDirectory() as cwd:  # an empty folder: no CLAUDE.md or project settings get loaded
            with open(f"{cwd}/system.txt", "w") as f:
                f.write(version["prompt"])
            cmd = ["claude", "-p", "--model", version["model"].removeprefix("claude-code/"),
                   "--system-prompt-file", f"{cwd}/system.txt", "--tools", "", "--setting-sources", "",
                   "--strict-mcp-config", "--no-session-persistence", "--disable-slash-commands",
                   "--output-format", "json"]
            if "effort" in version["params"]:
                cmd += ["--effort", str(version["params"]["effort"])]
            try:
                p = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=timeout, cwd=cwd)
            except FileNotFoundError:
                raise RuntimeError("claude-code: the `claude` CLI is not installed on this machine") from None
            except subprocess.TimeoutExpired:
                p = None
        try:
            out = json.loads(p.stdout) if p else None
        except ValueError:  # no JSON at all: not logged in, bad flag, ...: not worth retrying
            raise RuntimeError(f"claude-code: {' '.join((p.stderr or p.stdout).split())[:300]}") from None
        if out and not out.get("is_error"):
            u, used = out.get("usage", {}), out.get("modelUsage") or {}
            sent = sum(u.get(k, 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
            got = u.get("output_tokens", 0)  # "haiku" -> the model that actually answered, to price it
            name = max(used, key=lambda m: used[m].get("outputTokens", 0), default="")
            return {"text": out.get("result") or "", "latency_ms": (time.monotonic() - start) * 1000,
                    "tokens": sent + got,
                    "cost_usd": list_price(used.get(name, {}).get("canonicalModel") or name, sent, got)}
        code = out.get("api_error_status") if out else 408
        if attempt == retries or not (code in (408, 429) or (code or 0) >= 500):
            raise RuntimeError(f"claude-code {code}: {' '.join(str(out.get('result')).split())[:300]}")
        time.sleep(min(2 ** attempt, 60))

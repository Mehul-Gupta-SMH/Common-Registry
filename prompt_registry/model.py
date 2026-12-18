import os
import re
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


class LiteLLM:
    """Any model LiteLLM supports ("anthropic/claude-opus-5-5", "gpt-4o", "gemini/gemini-2.5-pro", "openai/<name>").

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
        try:  # LiteLLM's price list; a self-hosted or unlisted model has no price
            cost = litellm.completion_cost(completion_response=r)
        except Exception:
            cost = None
        return {"text": r.choices[0].message.content or "",
                "tokens": (r.usage.total_tokens if r.usage else 0) or 0,
                "latency_ms": (time.monotonic() - start) * 1000, "cost_usd": cost or None}

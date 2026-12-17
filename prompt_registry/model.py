import json
import os
import time
import urllib.error
import urllib.request
from typing import Protocol


class Model(Protocol):
    def complete(self, version: dict, user: str) -> dict:
        """Run a prompt version on one input. Returns {"text", "tokens", "latency_ms"}."""


class OpenAICompatible:
    """Any gateway speaking POST {base}/chat/completions (OpenAI, LiteLLM, vLLM, most proxies)."""

    def __init__(self, base_url: str | None = None, api_key: str | None = None, timeout: float = 120,
                 retries: int = 4):
        self.base_url = (base_url or os.environ["MODEL_GATEWAY_URL"]).rstrip("/")
        self.api_key = api_key or os.environ.get("MODEL_GATEWAY_KEY", "")
        self.timeout, self.retries = timeout, retries

    def complete(self, version: dict, user: str) -> dict:
        body = {"model": version["model"], **version["params"],
                "messages": [{"role": "system", "content": version["prompt"]}, {"role": "user", "content": user}]}
        if version.get("tools"):
            body["tools"] = version["tools"]
        req = urllib.request.Request(f"{self.base_url}/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        for attempt in range(self.retries + 1):
            start = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.load(r)
                break
            except urllib.error.HTTPError as e:  # keep the gateway's own reason, not just the status line
                detail = e.read().decode(errors="replace")[:300]
                try:
                    detail = json.loads(detail)["error"]["message"]
                except (ValueError, KeyError, TypeError):
                    pass
                if e.code != 429 and e.code < 500 or attempt == self.retries:
                    raise RuntimeError(f"gateway {e.code}: {detail}") from None
                wait = e.headers.get("Retry-After")
            except (urllib.error.URLError, TimeoutError) as e:  # connection refused, reset, timed out
                if attempt == self.retries:
                    raise RuntimeError(f"gateway unreachable: {e}") from None
                wait = None
            time.sleep(min(float(wait) if wait and wait.isdigit() else 2 ** attempt, 60))
        return {"text": data["choices"][0]["message"]["content"] or "",
                "tokens": data.get("usage", {}).get("total_tokens", 0),
                "latency_ms": (time.monotonic() - start) * 1000}

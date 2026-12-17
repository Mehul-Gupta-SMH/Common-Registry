"""A local stand-in for an OpenAI-compatible model gateway (LiteLLM, vLLM, a provider's compat endpoint).

It speaks the real wire format and misbehaves the way real gateways do: it rejects a wrong key with 401
and an unknown model with 404, rate-limits with 429 + Retry-After, fails with 503, and can wrap answers
in ```json fences. A version's prompt names its behaviour, as with FakeModel in conftest.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Gateway:
    def __init__(self, answers, key="test-key", models=("m",), faults=(), fence_judge=False):
        self.answers, self.key, self.models = answers, key, set(models)
        self.faults = list(faults)  # status codes returned, in order, before serving normally: e.g. [429, 503]
        self.fence_judge = fence_judge
        self.requests, self.lock = [], threading.Lock()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()

    def reply(self, body):
        system, user = body["messages"][0]["content"], json.loads(body["messages"][1]["content"])
        if system == "JUDGE":
            ok = all(str(user["answer"].get(k, "")).lower() == str(v).lower() for k, v in user["ground_truth"].items())
            text = json.dumps({"matched": list(user["ground_truth"]) if ok else [],
                               "missing": [] if ok else list(user["ground_truth"]), "extra": [], "contradicted": [],
                               "severity": "none" if ok else "major", "reason": "" if ok else "off"})
            return f"```json\n{text}\n```" if self.fence_judge else text
        out = self.answers[system](user)
        return out if isinstance(out, str) else json.dumps(out)

    def _handler(gw):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, code, obj, headers=()):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in headers:
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with gw.lock:
                    gw.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
                    fault = gw.faults.pop(0) if gw.faults else None
                if self.path != "/v1/chat/completions":
                    return self.send(404, {"error": {"message": f"no route {self.path}"}})
                if self.headers.get("Authorization") != f"Bearer {gw.key}":
                    return self.send(401, {"error": {"message": "invalid api key", "type": "authentication_error"}})
                if body["model"] not in gw.models:
                    return self.send(404, {"error": {"message": f"model {body['model']} not found"}})
                if fault == 429:
                    return self.send(429, {"error": {"message": "rate limited"}}, [("Retry-After", "0")])
                if fault:
                    return self.send(fault, {"error": {"message": "upstream unavailable"}})
                text = gw.reply(body)
                prompt, completion = len(json.dumps(body["messages"])) // 4, len(text) // 4
                self.send(200, {"id": "cmpl-1", "object": "chat.completion", "model": body["model"],
                                "choices": [{"index": 0, "finish_reason": "stop",
                                             "message": {"role": "assistant", "content": text}}],
                                "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                                          "total_tokens": prompt + completion}})
        return H

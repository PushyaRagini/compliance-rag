import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from compliance_rag.generator import ModelGenerator
from compliance_rag.pipeline import CompliancePipeline


def test_model_name_is_required():
    with pytest.raises(ValueError, match="LLM_MODEL"):
        ModelGenerator("key", "")


def test_calls_an_openai_compatible_server(settings, users, monkeypatch):
    """Runs the real client against a small local server."""
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen.update(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            message = {"role": "assistant", "content": "You have 60 days after discovery. [1]"}
            body = json.dumps({
                "id": "x", "object": "chat.completion", "created": 0, "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            }).encode()  # fmt: skip
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        settings.api_key, settings.model = "test", "some-model"
        settings.base_url = f"http://127.0.0.1:{server.server_port}/v1"
        result = CompliancePipeline(settings).ask(
            "How long to notify patients after a breach?", users["guest"]
        )
    finally:
        server.shutdown()
        server.server_close()
    assert (result.decision, result.reason, result.generator) == ("answered", "ok", "some-model")
    assert result.answer == "You have 60 days after discovery. [1]"
    assert seen["path"] == "/v1/chat/completions" and seen["messages"][0]["role"] == "system"

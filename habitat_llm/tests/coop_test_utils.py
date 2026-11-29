#!/usr/bin/env python3
"""Shared helpers for the coop backend tests (plan W1-W3).

- ``coop`` is imported from ``$COOP_REPO/src`` (default ``~/work/collab-overcooked``); tests
  that need it are skipped when it is not there.
- Outside the PARTNR environment (no torch), ``habitat_llm.llm`` is registered as a bare
  package so its light submodules (``check_backend``, ``coop_backend``, ``base_llm``) import
  without the package ``__init__``. In the PARTNR environment the real package is used.
- ``FakeServer``: a local OpenAI-compatible HTTP server (tests make no network calls).
"""

import json
import os
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Callable, Dict, List

import pytest

HABITAT_LLM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COOP_SRC = os.path.join(
    os.path.expanduser(os.environ.get("COOP_REPO", "~/work/collab-overcooked")), "src"
)


def require_coop():
    if os.path.isfile(os.path.join(COOP_SRC, "coop", "llm.py")) and COOP_SRC not in sys.path:
        sys.path.insert(0, COOP_SRC)
    return pytest.importorskip("coop.llm", reason=f"needs Collab-Overcooked at {COOP_SRC} (COOP_REPO)")


def light_llm_package():
    try:
        import habitat_llm.llm  # noqa: F401  (PARTNR environment)
    except ImportError:
        for name in [m for m in sys.modules if m == "habitat_llm.llm" or m.startswith("habitat_llm.llm.")]:
            del sys.modules[name]
        pkg = types.ModuleType("habitat_llm.llm")
        pkg.__path__ = [os.path.join(HABITAT_LLM_DIR, "llm")]
        sys.modules["habitat_llm.llm"] = pkg


Reply = Callable[[Dict[str, Any]], Dict[str, Any]]


def chat_reply(content: str, finish_reason: str = "stop", reasoning: str = "", **usage) -> Dict[str, Any]:
    message = {"content": content}
    if reasoning:
        message["reasoning_content"] = reasoning
    return {
        "choices": [{"message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": usage.get("prompt_tokens", 11), "completion_tokens": usage.get("completion_tokens", 7)},
    }


class FakeServer:
    """``with FakeServer(reply) as s:`` serves ``s.url`` (``.../v1``); ``s.requests`` holds
    ``(path, headers, body)`` of every POST. ``reply(body)`` returns the JSON reply, or a
    ``(status, json)`` pair for an HTTP error."""

    def __init__(self, reply: Reply, models: List[str] = ("qwen3.8-27b",)):
        self.reply, self.models, self.requests = reply, list(models), []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, obj):
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path.endswith("/models"):
                    self._send(200, {"data": [{"id": m} for m in server.models]})
                else:
                    self._send(404, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.requests.append((self.path, dict(self.headers), body))
                out = server.reply(body)
                status, obj = out if isinstance(out, tuple) else (200, out)
                self._send(status, obj)

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"

    def __enter__(self):
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join()
        return False

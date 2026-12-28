from __future__ import annotations

import asyncio
import gc
import hashlib
import http.client
import io
import json
import queue
import socket
import struct
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest
import uvicorn

from codex_as_api import __version__
from codex_as_api.auth import (
    ChatGPTOAuthCatalogUnavailableError,
    ChatGPTOAuthError,
    ChatGPTOAuthInvalidRequestError,
    ChatGPTOAuthMissingError,
    ChatGPTOAuthUpstreamError,
    redact_text,
)
from codex_as_api.codex_config import CodexConfig
from codex_as_api.messages import AssistantResponse, Message, MessageRole, Usage
from codex_as_api.model_capabilities import (
    DEFAULT_MODEL_CATALOG_TIMEOUT_SECONDS,
    DEFAULT_MODEL_CATALOG_TTL_SECONDS,
    LITE_HEADER_NAME,
    LITE_HEADER_VALUE,
    RESPONSES_LITE_ENV,
    parse_model_catalog,
)
from codex_as_api.provider import REMOTE_COMPACTION_MARKER, ChatGPTOAuthProvider

_UPSTREAM_CONTRACT = json.loads(
    (Path(__file__).resolve().parents[1] / "config" / "codex-upstream-contract.json").read_text(encoding="utf-8")
)


def _has_nested_key(value: object, key: str) -> bool:
    if isinstance(value, dict):
        return key in value or any(_has_nested_key(child, key) for child in value.values())
    if isinstance(value, list):
        return any(_has_nested_key(child, key) for child in value)
    return False


class RecordingBackend(NamedTuple):
    base_url: str
    requests: queue.Queue[dict[str, Any]]
    catalog_requests: queue.Queue[dict[str, Any]]
    compact_output: list[dict[str, Any]]
    catalog_etag: list[str]
    response_etag: list[str]
    response_output: list[dict[str, Any]]


@pytest.fixture()
def recording_backend(model_catalog_document) -> Iterator[RecordingBackend]:
    requests: queue.Queue[dict[str, Any]] = queue.Queue()
    catalog_requests: queue.Queue[dict[str, Any]] = queue.Queue()
    compact_output = [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "compact-checkpoint"}],
        }
    ]
    raw_compact_output = [
        {"type": "additional_tools", "role": "developer", "tools": []},
        {
            "type": "message",
            "role": "developer",
            "content": [{"type": "input_text", "text": "compact-only instructions"}],
        },
        *compact_output,
    ]
    catalog_etag = ['"test-etag"']
    response_etag = ['"test-etag"']
    response_ids = count(1)
    response_output = [
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "backend-ok"}]}
    ]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
            catalog_requests.put(
                {
                    "method": self.command,
                    "path": self.path,
                    "headers": {key.lower(): value for key, value in self.headers.items()},
                }
            )
            encoded = json.dumps(model_catalog_document).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header(_UPSTREAM_CONTRACT["models_request"]["etag_header"], catalog_etag[0])
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
            content_length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(content_length))
            requests.put(
                {
                    "method": self.command,
                    "path": self.path,
                    "headers": {key.lower(): value for key, value in self.headers.items()},
                    "body": body,
                }
            )
            if self.path == "/responses/compact":
                encoded = json.dumps({"output": raw_compact_output}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header(
                    _UPSTREAM_CONTRACT["models_request"]["responses_etag_header"],
                    response_etag[0],
                )
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
                return

            tools = body.get("tools") if isinstance(body, dict) else None
            has_image_generation = isinstance(tools, list) and any(
                isinstance(tool, dict) and tool.get("type") == "image_generation" for tool in tools
            )
            output = (
                [
                    {
                        "type": "image_generation_call",
                        "id": "img-1",
                        "status": "completed",
                        "result": "data:image/png;base64,AAAA",
                    }
                ]
                if has_image_generation
                else response_output
            )
            events = [
                *({"type": "response.output_item.done", "item": item} for item in output),
                {
                    "type": "response.completed",
                    "response": {
                        "id": f"resp-local-{next(response_ids)}",
                        "end_turn": True,
                        "usage": {
                            "input_tokens": 3,
                            "output_tokens": 2,
                            "total_tokens": 5,
                            "input_tokens_details": {"cached_tokens": 0},
                        },
                    },
                },
            ]
            encoded = "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header(
                _UPSTREAM_CONTRACT["models_request"]["responses_etag_header"],
                response_etag[0],
            )
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, _format: str, *args: object) -> None:
            del args

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    # Keep per-test shutdown responsive without changing request timeouts.
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    host, port = httpd.server_address
    try:
        yield RecordingBackend(
            base_url=f"http://{host}:{port}",
            requests=requests,
            catalog_requests=catalog_requests,
            compact_output=compact_output,
            catalog_etag=catalog_etag,
            response_etag=response_etag,
            response_output=response_output,
        )
    finally:
        httpd.shutdown()
        thread.join(timeout=2)
        httpd.server_close()


@pytest.fixture()
def client(monkeypatch, auth_json_factory, recording_backend: RecordingBackend):
    from fastapi.testclient import TestClient

    import codex_as_api.server as server_mod

    monkeypatch.setattr(
        server_mod,
        "CODEX_CONFIG",
        CodexConfig(codex_home="/tmp/codex", config_path="/tmp/codex/config.toml"),
    )
    monkeypatch.setattr(
        server_mod,
        "_provider",
        ChatGPTOAuthProvider(
            model="gpt-5.6-sol",
            base_url=recording_backend.base_url,
            auth_json_path=str(auth_json_factory()),
            timeout=2,
        ),
    )
    return TestClient(
        server_mod.app,
        raise_server_exceptions=False,
        headers={"x-claude-code-session-id": "test-claude-code-session"},
    )


@pytest.fixture(autouse=True)
def _isolate_responses_lite_mode(monkeypatch):
    monkeypatch.setenv(RESPONSES_LITE_ENV, "auto")


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


def test_health_returns_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["auth_available"] is True
    assert body["catalog_status"] == "fresh"
    assert body["model"] == "gpt-5.6-sol"
    assert body["reasoning_effort"] == "low"
    assert body["catalog_fetched_at"].endswith("Z")
    assert body["catalog_expires_at"].endswith("Z")
    assert set(body) == {
        "status",
        "auth_available",
        "catalog_status",
        "catalog_fetched_at",
        "catalog_expires_at",
        "model",
        "reasoning_effort",
        "context_window",
        "auto_compact_token_limit",
    }


def test_health_never_exposes_the_upstream_catalog_etag(
    client,
    recording_backend: RecordingBackend,
):
    secret = "access-token-sentinel"
    recording_backend.catalog_etag[0] = secret

    response = client.get("/health")

    assert response.status_code == 200
    assert "catalog_etag" not in response.json()
    assert secret not in response.text


def test_models_returns_live_safe_metadata(client):
    response = client.get("/v1/models")

    assert response.status_code == 200
    models = response.json()["data"]
    assert [model["id"] for model in models] == [
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
        "gpt-5.5",
        "gpt-5.4",
        "gpt-5.4-mini",
        "gpt-5.2",
        "gpt-5.3-codex",
        "gpt-5.3-codex-spark",
        "gpt-6-chat-thinking",
        "gpt-reserve",
        "codex-auto-review",
    ]
    assert next(m for m in models if m["id"] == "gpt-5.3-codex-spark")["supported_in_api"] is False
    model = models[0]
    assert model["id"] == "gpt-5.6-sol"
    assert model["object"] == "model"
    assert model["owned_by"] == "openai"
    assert model["supported_reasoning_levels"][0] == {
        "effort": "low",
        "description": "low",
    }
    assert model["multi_agent_reasoning_effort"] == "max"
    assert model["supports_reasoning_summary_parameter"] is True
    assert model["default_reasoning_summary"] == "auto"
    assert model["comp_hash"] is None
    assert isinstance(model["created"], int)
    assert model["supports_reasoning"] is True
    assert model["reasoning"] == {
        "supported_efforts": ["low", "medium", "high", "xhigh", "max"],
        "default_effort": "low",
    }
    assert "base_instructions" not in model


def test_models_preserves_official_optional_catalog_semantics(
    monkeypatch,
    model_catalog_document,
):
    from fastapi.testclient import TestClient

    import codex_as_api.server as server_mod

    row = model_catalog_document["models"][0]
    row["comp_hash"] = " compatibility family "
    row["supported_reasoning_levels"] = []
    for field in (
        "description",
        "default_reasoning_level",
        "default_verbosity",
        "context_window",
        "max_context_window",
        "auto_compact_token_limit",
        "default_service_tier",
        "multi_agent_reasoning_effort",
        "service_tiers",
        "use_responses_lite",
        "supports_image_detail_original",
        "effective_context_window_percent",
        "input_modalities",
        "supports_reasoning_summary_parameter",
        "default_reasoning_summary",
    ):
        row.pop(field, None)
    now = time.time()
    snapshot = parse_model_catalog(
        {"models": [row]},
        key=("account", "https://example.test/codex", "0.153.3"),
        etag='"optional"',
        fetched_at=now,
        expires_at=now + 300,
    )

    class OptionalCatalogProvider:
        def get_model_catalog(self):
            return snapshot

    monkeypatch.setattr(server_mod, "_provider", OptionalCatalogProvider())
    response = TestClient(server_mod.app, raise_server_exceptions=False).get("/v1/models")

    assert response.status_code == 200
    model = response.json()["data"][0]
    assert model["description"] is None
    assert model["supported_reasoning_levels"] == []
    assert model["default_reasoning_level"] is None
    assert model["supports_reasoning"] is False
    assert model["reasoning"] == {"supported_efforts": [], "default_effort": None}
    assert isinstance(model["created"], int)
    assert model["default_verbosity"] is None
    assert model["context_window"] is None
    assert model["max_context_window"] is None
    assert model["auto_compact_token_limit"] is None
    assert model["default_service_tier"] is None
    assert model["multi_agent_reasoning_effort"] is None
    assert model["service_tiers"] == []
    assert model["use_responses_lite"] is False
    assert model["supports_image_detail_original"] is False
    assert model["effective_context_window_percent"] == 95
    assert model["input_modalities"] == ["text", "image"]
    assert model["supports_reasoning_summary_parameter"] is True
    assert model["default_reasoning_summary"] == "auto"
    assert model["comp_hash"] == " compatibility family "


def test_models_exposes_an_empty_live_catalog_without_default_fallback(monkeypatch):
    from fastapi.testclient import TestClient

    import codex_as_api.server as server_mod

    now = time.time()
    snapshot = parse_model_catalog(
        {"models": []},
        key=("account", "https://example.test/codex", "0.153.3"),
        etag=None,
        fetched_at=now,
        expires_at=now + 300,
    )

    class EmptyCatalogProvider:
        def get_model_catalog(self):
            return snapshot

        def resolve_model(self, requested=None, *, snapshot=None):  # noqa: ANN001
            del requested, snapshot
            raise ChatGPTOAuthCatalogUnavailableError("catalog has no default model")

    monkeypatch.setattr(server_mod, "_provider", EmptyCatalogProvider())
    test_client = TestClient(server_mod.app, raise_server_exceptions=False)

    models = test_client.get("/v1/models")
    health = test_client.get("/health")

    assert models.status_code == 200
    assert [m["id"] for m in models.json()["data"]] == [
        "gpt-6-chat-thinking",
        "gpt-reserve",
        "codex-auto-review",
    ]
    assert health.status_code == 503
    assert health.json()["error"]["type"] == "catalog_unavailable"


def test_health_auth_failure_is_flat_and_does_not_expose_auth_path(monkeypatch):
    from fastapi.testclient import TestClient

    import codex_as_api.server as server_mod

    class MissingAuthProvider:
        def get_model_catalog(self):
            raise ChatGPTOAuthMissingError("ChatGPT OAuth auth file not found: /secret/auth.json")

    monkeypatch.setattr(server_mod, "_provider", MissingAuthProvider())
    response = TestClient(server_mod.app, raise_server_exceptions=False).get("/health")

    assert response.status_code == 503
    body = response.json()
    assert body == {
        "status": "error",
        "auth_available": False,
        "catalog_status": "unavailable",
        "catalog_fetched_at": None,
        "catalog_expires_at": None,
        "model": None,
        "reasoning_effort": None,
        "context_window": None,
        "auto_compact_token_limit": None,
        "error": {
            "message": "ChatGPT OAuth credentials are unavailable",
            "type": "authentication_error",
        },
    }
    assert "/secret/auth.json" not in response.text


def test_health_catalog_upstream_401_preserves_upstream_taxonomy(monkeypatch):
    from fastapi.testclient import TestClient

    import codex_as_api.server as server_mod

    class RejectedCatalogProvider:
        def get_model_catalog(self):
            raise ChatGPTOAuthUpstreamError(
                401,
                "catalog authentication rejected",
            )

    monkeypatch.setattr(server_mod, "_provider", RejectedCatalogProvider())
    test_client = TestClient(server_mod.app, raise_server_exceptions=False)
    response = test_client.get("/health")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "error"
    assert body["auth_available"] is True
    assert body["catalog_status"] == "unavailable"
    assert body["error"] == {
        "message": "catalog authentication rejected",
        "type": "upstream_error",
        "upstream_status": 401,
    }
    models_response = test_client.get("/v1/models")
    assert models_response.status_code == 401
    assert models_response.json()["error"] == {
        "message": "catalog authentication rejected",
        "type": "upstream_error",
        "code": "upstream_error",
    }


def test_health_omits_upstream_status_when_token_refresh_times_out(client, auth_json_factory, monkeypatch):
    auth_json_factory(access_payload={"exp": 1})

    def timeout(request, *, timeout):
        assert json.loads(request.data)["grant_type"] == "refresh_token"
        raise TimeoutError("refresh timed out")

    monkeypatch.setattr("codex_as_api.auth._urlopen_no_redirect", timeout)
    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["error"] == {
        "message": "ChatGPT OAuth token refresh failed",
        "type": "upstream_error",
    }
    assert "retry-after" not in response.headers


def test_diagnostics_survive_redaction_and_secrets_are_removed_before_truncation():
    diagnostics = (
        "request_id=550e8400-e29b-41d4-a716-446655440000 req_abcdef0123456789abcdef0123456789 "
        "context_length_exceeded max_output_tokens=4096 very_long_snake_case_error_code_for_diagnostics "
        "model-with-a-very-long-diagnostic-slug token=invalid password=required api_key=missing "
        "session-token.0=invalid client_secret=missing chatgpt-account-id=unknown "
        "basic plan does not support gpt-6.3-astra; Basic authentication required"
    )
    error = ChatGPTOAuthUpstreamError(400, f"Cookie: sid=one; other=two {diagnostics}")
    assert str(error) == f"[redacted] {diagnostics}"
    credentials = ("activeAccess", "activeRefresh", "activeIdentity", "activeAccount")
    prefix = "x" * 483 + " "
    message = redact_text(prefix + " ".join(credentials) + " suffix", *credentials)
    assert str(ChatGPTOAuthUpstreamError(400, message)) == prefix + "*** *** *** *** "
    for secret in (
        "Authorization: Basic dXNlcjpwYXNz",
        "Bearer longBearerToken",
        "Cookie: sid=one; other=two",
        "Set-Cookie: sid=one",
        "eyJabc.payload.signature",
        "sk-" + "a" * 50,
    ):
        detail = str(ChatGPTOAuthUpstreamError(400, prefix + secret + " suffix"))
        assert detail == prefix + "[redacted] suffi"


@pytest.mark.parametrize(
    ("status", "hint", "expected"),
    [
        (429, "7", "7"),
        (503, "Wed, 21 Oct 2015 07:28:00 GMT", "Wed, 21 Oct 2015 07:28:00 GMT"),
        (429, "1\r\nx: bad", None),
        (400, "7", None),
        (502, "7", None),
    ],
)
def test_upstream_detail_and_retry_headers(client, monkeypatch, status, hint, expected):
    import codex_as_api.server as server_mod

    def rejected_catalog():
        raise ChatGPTOAuthUpstreamError(
            status,
            "usage_limit_reached Bearer sentinel eyJabc.xyz.sig Authorization: Basic sentinel sk-sentinel0123456789 "
            "Authorization: sentinel\nCookie: session=sentinel; x=sentinel\nSet-Cookie: id=sentinel\n"
            '{"Cookie":"sid=sentinel","code":"keep_this_code"} ' + "busy " * 150,
            hint,
        )

    monkeypatch.setattr(server_mod._provider, "get_model_catalog", rejected_catalog)
    for response in (
        client.get("/v1/models"),
        client.get("/health"),
        client.post("/v1/messages", json={
            "model": "claude-sonnet-4-5", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]
        }),
    ):
        assert response.headers.get("retry-after") == expected
        error = response.json()["error"]
        assert error.get("retry_after") == expected
        assert ("retry_after" in error) == (expected is not None)
        if response.request.url.path == "/health":
            assert error["upstream_status"] == status
        else:
            assert "upstream_status" not in error
        message = error["message"]
        assert len(message) == 500
        assert message.startswith("usage_limit_reached [redacted]")
        assert "keep_this_code" in message
        assert not any(secret in message for secret in ("sentinel", "eyJabc", "xyz.sig"))


def test_health_unexpected_failure_keeps_flat_safe_schema(monkeypatch):
    from fastapi.testclient import TestClient

    import codex_as_api.server as server_mod

    class BrokenProvider:
        def get_model_catalog(self):
            raise RuntimeError("private implementation detail")

    monkeypatch.setattr(server_mod, "_provider", BrokenProvider())
    response = TestClient(server_mod.app, raise_server_exceptions=False).get("/health")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "error"
    assert body["catalog_status"] == "unavailable"
    assert body["error"] == {
        "message": "health preflight failed",
        "type": "server_error",
    }
    assert "private implementation detail" not in response.text


def test_health_accepts_selected_model_without_optional_default_reasoning(
    monkeypatch,
    model_catalog_document,
):
    from fastapi.testclient import TestClient

    import codex_as_api.server as server_mod

    row = model_catalog_document["models"][0]
    row.pop("default_reasoning_level")
    row["context_window"] = None
    row["max_context_window"] = None
    row["auto_compact_token_limit"] = None
    now = time.time()
    snapshot = parse_model_catalog(
        {"models": [row]},
        key=("account", "https://example.test/codex", "0.153.3"),
        etag='"optional"',
        fetched_at=now,
        expires_at=now + 300,
    )

    class OptionalCatalogProvider:
        def get_model_catalog(self):
            return snapshot

        def resolve_model(self, *_args, **_kwargs):
            return snapshot, snapshot.models[0]

    monkeypatch.setattr(
        server_mod,
        "CODEX_CONFIG",
        CodexConfig(codex_home="/tmp/codex", config_path="/tmp/codex/config.toml"),
    )
    monkeypatch.setattr(server_mod, "_provider", OptionalCatalogProvider())
    test_client = TestClient(server_mod.app, raise_server_exceptions=False)
    response = test_client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["catalog_status"] == "fresh"
    assert body["model"] == "gpt-5.6-sol"
    assert body["reasoning_effort"] is None
    assert body["context_window"] is None
    assert body["auto_compact_token_limit"] is None
    assert "error" not in body

    count_response = test_client.post(
        "/v1/messages/count_tokens",
        json={
            "model": "gpt-5.6-sol",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert count_response.status_code == 200
    assert count_response.json()["context_window"] is None
    assert count_response.json()["auto_compact_token_limit"] is None


def test_invalid_live_default_reasoning_is_catalog_unavailable(
    client,
    model_catalog_document,
    recording_backend: RecordingBackend,
):
    model_catalog_document["models"][0]["default_reasoning_level"] = "not-listed"

    health = client.get("/health")
    chat = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert health.status_code == 503
    assert health.json()["error"]["type"] == "catalog_unavailable"
    assert chat.status_code == 503
    assert chat.json()["error"]["type"] == "catalog_unavailable"
    assert recording_backend.requests.empty()


def test_live_default_ultra_without_wire_mapping_is_catalog_unavailable(
    client,
    model_catalog_document,
    recording_backend: RecordingBackend,
):
    model = model_catalog_document["models"][0]
    model["supported_reasoning_levels"] = [{"effort": "ultra", "description": "ultra"}]
    model["default_reasoning_level"] = "ultra"
    model["multi_agent_reasoning_effort"] = "ultra"

    health = client.get("/health")
    chat = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert health.status_code == 503
    assert health.json()["error"]["type"] == "catalog_unavailable"
    assert chat.status_code == 503
    assert chat.json()["error"]["type"] == "catalog_unavailable"
    assert recording_backend.requests.empty()


def test_zero_effective_context_window_is_catalog_unavailable(
    client,
    model_catalog_document,
    recording_backend: RecordingBackend,
):
    model = model_catalog_document["models"][0]
    model["context_window"] = 1
    model["max_context_window"] = 1
    model["auto_compact_token_limit"] = None

    health = client.get("/health")
    count = client.post(
        "/v1/messages/count_tokens",
        json={
            "model": "gpt-5.6-sol",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert health.status_code == 503
    assert health.json()["error"]["type"] == "catalog_unavailable"
    assert count.status_code == 503
    assert count.json()["error"]["type"] == "api_error"
    assert recording_backend.requests.empty()


def test_direct_zero_auto_compact_limit_is_exposed(
    client,
    model_catalog_document,
    recording_backend: RecordingBackend,
):
    model_catalog_document["models"][0]["auto_compact_token_limit"] = 0

    health = client.get("/health")
    count = client.post(
        "/v1/messages/count_tokens",
        json={
            "model": "gpt-5.6-sol",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert health.status_code == 200
    assert health.json()["auto_compact_token_limit"] == 0
    assert count.status_code == 200
    assert count.json()["auto_compact_token_limit"] == 0
    assert recording_backend.requests.empty()


def test_nonstandard_live_catalog_json_is_catalog_unavailable(
    client,
    model_catalog_document,
    recording_backend: RecordingBackend,
):
    model_catalog_document["models"][0]["priority"] = float("nan")

    response = client.get("/v1/models")

    assert response.status_code == 503
    assert response.json()["error"]["type"] == "catalog_unavailable"
    assert recording_backend.requests.empty()


def test_catalog_fetch_uses_pinned_query_and_oauth_headers(
    recording_backend: RecordingBackend,
    auth_json_factory,
):
    provider = ChatGPTOAuthProvider(
        base_url=recording_backend.base_url,
        auth_json_path=str(auth_json_factory()),
    )

    snapshot = provider.get_model_catalog()
    request = recording_backend.catalog_requests.get(timeout=1)
    contract = _UPSTREAM_CONTRACT["models_request"]
    version = _UPSTREAM_CONTRACT["upstream"]["version"]
    scope_values = {
        "account_id": snapshot.account_id,
        "base_url": snapshot.base_url,
        "client_version": snapshot.client_version,
    }

    assert snapshot.etag == '"test-etag"'
    assert request["method"] == contract["method"]
    assert request["path"] == f"{contract['path']}?{contract['client_version_query']}={version}"
    assert snapshot.key == tuple(scope_values[field] for field in contract["cache_scope"])
    assert provider.catalog_ttl == DEFAULT_MODEL_CATALOG_TTL_SECONDS == contract["cache_ttl_seconds"]
    assert provider.catalog_timeout == DEFAULT_MODEL_CATALOG_TIMEOUT_SECONDS == 15.0
    assert provider.catalog_timeout >= contract["request_timeout_seconds"]
    assert contract["allow_stale_on_refresh_error"] is False
    assert request["headers"]["accept"] == "application/json"
    assert request["headers"]["authorization"].startswith("Bearer ")
    assert request["headers"]["chatgpt-account-id"] == "acc-123"
    assert request["headers"]["originator"] == "codex_cli_rs"
    assert request["headers"]["user-agent"].startswith("codex_cli_rs/0.164.0 (")


def test_model_dependent_routes_reuse_one_fresh_catalog_snapshot(
    client,
    recording_backend: RecordingBackend,
):
    requests = [
        client.get("/v1/models"),
        client.get("/health"),
        client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-5.5",
                "messages": [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "hello"},
                ],
            },
        ),
        client.post(
            "/v1/images/generations",
            json={"model": "gpt-5.5", "prompt": "draw"},
        ),
        client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "gpt-5.5",
                "system": "system",
                "messages": [{"role": "user", "content": "hello"}],
            },
        ),
        client.post(
            "/v1/messages",
            json={
                "model": "gpt-5.5",
                "max_tokens": 32,
                "system": "system",
                "messages": [{"role": "user", "content": "hello"}],
            },
        ),
        client.post(
            "/v1/inspect",
            json={
                "model": "gpt-5.5",
                "prompt": "inspect",
                "images": [{"image_url": "data:image/png;base64,AAAA"}],
            },
        ),
        client.post(
            "/v1/compact",
            json={
                "model": "gpt-5.5",
                "messages": [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "hello"},
                ],
            },
        ),
    ]

    assert [response.status_code for response in requests] == [200] * len(requests)
    assert recording_backend.catalog_requests.qsize() == 1


def test_chat_config_reasoning_uses_one_catalog_snapshot_across_preflight(
    client,
    model_catalog_document,
    recording_backend: RecordingBackend,
    monkeypatch,
):
    import codex_as_api.server as server_mod

    now = time.time()
    snapshot_a = parse_model_catalog(
        model_catalog_document,
        key=("acc-123", recording_backend.base_url, "0.153.3"),
        etag='"catalog-a"',
        fetched_at=now,
        expires_at=now,
    )
    model = model_catalog_document["models"][0]
    model["supported_reasoning_levels"] = [{"effort": "low", "description": "low"}]
    model["default_reasoning_level"] = "low"
    model["multi_agent_reasoning_effort"] = "low"
    snapshot_b = parse_model_catalog(
        model_catalog_document,
        key=("acc-123", recording_backend.base_url, "0.153.3"),
        etag='"catalog-b"',
        fetched_at=now,
        expires_at=now + 300,
    )
    catalog_calls = 0

    def rotating_catalog():
        nonlocal catalog_calls
        catalog_calls += 1
        return snapshot_a if catalog_calls == 1 else snapshot_b

    monkeypatch.setattr(server_mod._provider, "get_model_catalog", rotating_catalog)
    monkeypatch.setattr(
        server_mod,
        "CODEX_CONFIG",
        CodexConfig(
            codex_home="/tmp/codex",
            config_path="/tmp/codex/config.toml",
            model_reasoning_effort="high",
        ),
    )

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 200
    assert catalog_calls == 1
    assert recording_backend.requests.get(timeout=1)["body"]["reasoning"]["effort"] == "high"


def test_response_models_etag_mismatch_invalidates_catalog_before_next_request(
    recording_backend: RecordingBackend,
    auth_json_factory,
):
    provider = ChatGPTOAuthProvider(
        model="gpt-5.5",
        base_url=recording_backend.base_url,
        auth_json_path=str(auth_json_factory()),
    )
    provider.get_model_catalog()
    recording_backend.catalog_requests.get(timeout=1)
    recording_backend.response_etag[0] = '"changed-etag"'

    provider.chat(
        [
            Message(role=MessageRole.SYSTEM, content="system"),
            Message(role=MessageRole.USER, content="hello"),
        ],
        model="gpt-5.5",
    )
    provider.get_model_catalog()

    refreshed = recording_backend.catalog_requests.get(timeout=1)
    contract = _UPSTREAM_CONTRACT["models_request"]
    version = _UPSTREAM_CONTRACT["upstream"]["version"]
    assert refreshed["path"] == f"{contract['path']}?{contract['client_version_query']}={version}"


@pytest.mark.parametrize("second_request_succeeds", [True, False])
def test_catalog_401_refreshes_credentials_exactly_once(
    monkeypatch,
    auth_json_factory,
    model_catalog_document,
    second_request_succeeds,
):
    import codex_as_api.provider as provider_mod

    requests: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
            requests.append(
                {
                    "path": self.path,
                    "authorization": self.headers.get("Authorization"),
                }
            )
            if len(requests) == 1 or not second_request_succeeds:
                body = b'{"error":"unauthorized"}'
                self.send_response(401)
            else:
                body = json.dumps(model_catalog_document).encode("utf-8")
                self.send_response(200)
                self.send_header("ETag", '"retry-etag"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *args: object) -> None:
            del args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    refreshes = 0

    def refresh(token):
        nonlocal refreshes
        refreshes += 1
        return token

    monkeypatch.setattr(provider_mod, "refresh_after_unauthorized", refresh)
    host, port = server.server_address
    provider = ChatGPTOAuthProvider(
        base_url=f"http://{host}:{port}",
        auth_json_path=str(auth_json_factory()),
    )
    try:
        if second_request_succeeds:
            assert provider.get_model_catalog().etag == '"retry-etag"'
        else:
            with pytest.raises(ChatGPTOAuthUpstreamError) as exc_info:
                provider.get_model_catalog()
            assert exc_info.value.status == 401
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()

    assert len(requests) == 2
    assert refreshes == 1
    assert all(request["authorization"] for request in requests)


@pytest.mark.parametrize("status", [429, 529])
def test_catalog_preserves_non_auth_upstream_http_status(
    auth_json_factory,
    status,
):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
            body = b'{"error":"catalog unavailable"}'
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *args: object) -> None:
            del args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    provider = ChatGPTOAuthProvider(
        base_url=f"http://{host}:{port}",
        auth_json_path=str(auth_json_factory()),
    )
    try:
        with pytest.raises(ChatGPTOAuthUpstreamError) as exc_info:
            provider.get_model_catalog()
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()

    assert exc_info.value.status == status


def test_pinned_contract_matches_recorded_lite_responses_request(recording_backend, auth_json_factory):
    provider = ChatGPTOAuthProvider(
        model="gpt-5.6-sol",
        base_url=recording_backend.base_url,
        auth_json_path=str(auth_json_factory()),
        timeout=2,
    )

    provider.chat(
        [
            Message(role=MessageRole.SYSTEM, content="You are helpful."),
            Message(role=MessageRole.USER, content="Hello"),
        ],
        model="gpt-5.6-sol",
        reasoning_effort="low",
        responses_lite=True,
        parallel_tool_calls=False,
    )

    recorded = recording_backend.requests.get(timeout=1)
    request_contract = _UPSTREAM_CONTRACT["responses_request"]
    lite_contract = _UPSTREAM_CONTRACT["responses_lite"]
    originator_contract = _UPSTREAM_CONTRACT["headers"]["originator"]

    assert recorded["method"] == request_contract["method"]
    assert recorded["path"] == request_contract["path"]
    assert recorded["headers"]["accept"] == request_contract["streaming_accept"]
    assert recorded["headers"][originator_contract["name"]] == originator_contract["value"]
    assert recorded["headers"][lite_contract["header"]["name"]] == lite_contract["header"]["value"]
    assert recorded["body"]["reasoning"]["context"] == lite_contract["reasoning_context"]
    assert recorded["body"]["parallel_tool_calls"] is lite_contract["parallel_tool_calls"]
    assert request_contract["reasoning_encrypted_content_include"] in recorded["body"]["include"]


@pytest.mark.parametrize("status", [401, 429, 529])
def test_openai_and_anthropic_routes_preserve_structured_upstream_status(monkeypatch, model_catalog_snapshot, status):
    from fastapi.testclient import TestClient

    import codex_as_api.server as server_mod

    class FailingProvider:
        model = "gpt-5.5"

        def resolve_model(self, *_args, **_kwargs):
            capability = model_catalog_snapshot.model("gpt-5.5")
            return model_catalog_snapshot, capability

        def preflight_chat(self, *_args, **_kwargs):
            return SimpleNamespace(
                snapshot=model_catalog_snapshot,
                capability=model_catalog_snapshot.model("gpt-5.5"),
                payload={},
                replay_input=(),
            )

        def chat(self, *_args, **_kwargs):
            raise ChatGPTOAuthUpstreamError(status, "upstream status without parseable digits")

    monkeypatch.setattr(server_mod, "_provider", FailingProvider())
    client = TestClient(
        server_mod.app,
        raise_server_exceptions=False,
        headers={"x-claude-code-session-id": "test-claude-code-session"},
    )
    openai = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    anthropic = client.post(
        "/v1/messages",
        json={
            "model": "claude-sonnet-4-6",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 32,
        },
    )

    assert openai.status_code == status
    assert anthropic.status_code == status
    expected_type = {401: "authentication_error", 429: "rate_limit_error", 529: "overloaded_error"}[status]
    assert anthropic.json()["error"]["type"] == expected_type


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        (
            "/v1/chat/completions",
            {
                "model": "gpt-5.5",
                "messages": [{"role": "system", "content": "system"}],
                "stream": True,
            },
        ),
        (
            "/v1/messages",
            {
                "model": "claude-sonnet-4-6",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 32,
                "stream": True,
            },
        ),
    ],
)
def test_streaming_catalog_failure_is_json_503_before_sse_headers(
    monkeypatch,
    path,
    payload,
):
    from fastapi.testclient import TestClient

    import codex_as_api.server as server_mod

    class CatalogFailureProvider:
        def resolve_model(self, *_args, **_kwargs):
            raise ChatGPTOAuthCatalogUnavailableError("catalog unavailable")

        def preflight_chat(self, *_args, **_kwargs):
            raise ChatGPTOAuthCatalogUnavailableError("catalog unavailable")

    monkeypatch.setattr(server_mod, "_provider", CatalogFailureProvider())
    strict_client = TestClient(
        server_mod.app,
        raise_server_exceptions=False,
        headers={"x-claude-code-session-id": "test-claude-code-session"},
    )

    response = strict_client.post(path, json=payload)

    assert response.status_code == 503
    assert response.headers["content-type"].startswith("application/json")


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        (
            "/v1/chat/completions",
            {
                "model": "gpt-5.5",
                "messages": [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "hello"},
                ],
            },
        ),
        (
            "/v1/messages",
            {
                "model": "claude-sonnet-4-6",
                "system": "system",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 32,
            },
        ),
    ],
)
def test_malformed_successful_upstream_payload_returns_502(
    client,
    monkeypatch,
    path,
    payload,
):
    import codex_as_api.server as server_mod

    def malformed(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {
            "type": "response.output_item.done",
            "item": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text"}],
            },
        }

    monkeypatch.setattr(server_mod._provider, "_post_sse", malformed)

    response = client.post(path, json=payload)

    assert response.status_code == 502
    if path == "/v1/chat/completions":
        assert response.json()["error"]["type"] == "upstream_protocol_error"
    else:
        assert response.json()["error"]["type"] == "api_error"


def test_nonstream_openai_response_requires_provider_response_id(client, monkeypatch):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(
        server_mod._provider,
        "chat",
        lambda *_args, **_kwargs: AssistantResponse(
            content="ok",
            tool_calls=(),
            finish_reason=None,
            usage=None,
            response_id=None,
        ),
    )

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "upstream_protocol_error"


def test_nonstream_openai_response_requires_final_finish_reason(client, monkeypatch):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(
        server_mod._provider,
        "chat",
        lambda *_args, **_kwargs: AssistantResponse(
            content="ok",
            tool_calls=(),
            finish_reason=None,
            usage=None,
            response_id="response-without-finish",
        ),
    )

    response = client.post(
        "/v1/chat/completions",
        json={"model": "gpt-5.5", "messages": [{"role": "user", "content": "hello"}]},
    )

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "upstream_protocol_error"


@pytest.mark.parametrize("missing", ["finish_reason", "usage"])
def test_nonstream_anthropic_response_requires_final_contract(client, monkeypatch, missing):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(
        server_mod._provider,
        "chat",
        lambda *_args, **_kwargs: AssistantResponse(
            content="ok",
            tool_calls=(),
            finish_reason=None if missing == "finish_reason" else "stop",
            usage=None
            if missing == "usage"
            else Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            response_id="response-anthropic-contract",
        ),
    )

    response = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "api_error"


@pytest.mark.parametrize(
    "finish_event",
    [
        {"type": "finish", "finish_reason": None, "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}},
        {"type": "finish", "finish_reason": "stop"},
        {"type": "web_search_call", "id": "search-1", "input": {"query": "q"}, "content": []},
    ],
)
def test_streaming_anthropic_final_contract_failures_are_in_band_without_success(
    client,
    monkeypatch,
    finish_event,
):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(
        server_mod._provider,
        "chat_stream",
        lambda *_args, **_kwargs: iter([finish_event]),
    )

    response = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "stream": True,
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 200
    assert "event: message_start" in response.text
    assert "event: error" in response.text
    assert "event: message_stop" not in response.text


def test_nonstream_openai_rejects_normalized_web_search_call(client, monkeypatch):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(
        server_mod._provider,
        "chat",
        lambda *_args, **_kwargs: AssistantResponse(
            content="search complete",
            tool_calls=(),
            finish_reason="stop",
            usage=None,
            response_id="response-search",
            raw={
                "events": [
                    {
                        "type": "web_search_call",
                        "id": "search-1",
                        "input": {"query": "q"},
                        "content": [],
                    }
                ]
            },
        ),
    )

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "upstream_protocol_error"


def test_streaming_openai_rejects_normalized_web_search_call_in_band(client, monkeypatch):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(
        server_mod._provider,
        "chat_stream",
        lambda *_args, **_kwargs: iter(
            [
                {
                    "type": "web_search_call",
                    "id": "search-1",
                    "input": {"query": "q"},
                    "content": [],
                }
            ]
        ),
    )

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "stream": True,
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 200
    error_events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: {") and "error" in line
    ]
    assert error_events[0]["error"]["type"] == "upstream_protocol_error"
    assert "data: [DONE]" not in response.text


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        (
            "/v1/chat/completions",
            {
                "model": "gpt-5.5",
                "messages": [{"role": "system", "content": "system"}],
            },
        ),
        (
            "/v1/messages",
            {
                "model": "gpt-5.5",
                "max_tokens": 32,
                "system": "system",
                "messages": [{"role": "user", "content": "hello"}],
            },
        ),
    ],
)
def test_upstream_usage_aliases_return_502(client, monkeypatch, path, payload):
    import codex_as_api.server as server_mod

    item = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "ok"}],
    }

    def aliased_usage(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {"type": "response.output_item.done", "item": item}
        yield {
            "type": "response.completed",
            "response": {
                "id": "response-1",
                "usage": {
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "total_tokens": 2,
                    "prompt_tokens": 1,
                },
            },
        }

    monkeypatch.setattr(server_mod._provider, "_post_sse", aliased_usage)

    response = client.post(path, json=payload)

    assert response.status_code == 502
    expected_type = "upstream_protocol_error" if path == "/v1/chat/completions" else "api_error"
    assert response.json()["error"]["type"] == expected_type


@pytest.mark.parametrize(
    ("path", "payload", "expected_type"),
    [
        (
            "/v1/chat/completions",
            {
                "model": "gpt-5.5",
                "messages": [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "hello"},
                ],
            },
            "server_error",
        ),
        (
            "/v1/messages",
            {
                "model": "gpt-5.5",
                "system": "system",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 32,
            },
            "api_error",
        ),
    ],
)
def test_unexpected_provider_failure_returns_structured_500(
    client,
    monkeypatch,
    path,
    payload,
    expected_type,
):
    import codex_as_api.server as server_mod

    def fail(*_args, **_kwargs):
        raise RuntimeError("private failure detail")

    monkeypatch.setattr(server_mod._provider, "chat", fail)
    response = client.post(path, json=payload)

    assert response.status_code == 500
    assert response.json()["error"]["type"] == expected_type
    assert "private failure detail" not in response.text


def test_model_environment_value_rejects_surrounding_or_only_whitespace(monkeypatch):
    import codex_as_api.server as server_mod

    monkeypatch.setenv("CODEX_AS_API_MODEL", "  gpt-5.6-sol  ")
    with pytest.raises(ValueError) as caught:
        server_mod._env_str("CODEX_AS_API_MODEL", "gpt-5.5")
    assert "surrounding whitespace" in str(caught.value)

    monkeypatch.setenv("CODEX_AS_API_MODEL", "   ")
    with pytest.raises(ValueError) as caught:
        server_mod._env_str("CODEX_AS_API_MODEL", "gpt-5.5")
    assert "non-empty" in str(caught.value)


@pytest.mark.parametrize("value", ["0", "65536", "-1", "+80", " 80", "1_000", "１２"])
def test_port_environment_value_must_be_a_valid_tcp_port(monkeypatch, value):
    import codex_as_api.server as server_mod

    monkeypatch.setenv("CODEX_AS_API_PORT", value)
    with pytest.raises(ValueError) as caught:
        server_mod._env_int("CODEX_AS_API_PORT", 18080)
    assert "ASCII decimal digits" in str(caught.value) or "between 1 and 65535" in str(caught.value)


def test_health_uses_sol_catalog_context_compaction_and_effort(client, monkeypatch):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(server_mod, "MODEL", "gpt-5.6-sol")
    monkeypatch.setattr(
        server_mod,
        "CODEX_CONFIG",
        CodexConfig(codex_home="/tmp/codex", config_path="/tmp/codex/config.toml"),
    )

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["context_window"] == 258_400
    assert body["auto_compact_token_limit"] == 244_800


def test_effective_context_overflow_is_catalog_unavailable_for_health_and_count(
    client,
    model_catalog_document,
):
    model = model_catalog_document["models"][0]
    model["context_window"] = 2**53 - 1
    model["max_context_window"] = 2**53 - 1
    model["effective_context_window_percent"] = 2**53 - 1

    health = client.get("/health")
    assert health.status_code == 503
    assert health.json()["error"]["type"] == "catalog_unavailable"

    count = client.post(
        "/v1/messages/count_tokens",
        json={
            "model": model["slug"],
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert count.status_code == 503
    assert count.json()["error"]["type"] == "api_error"


def test_context_resolution_uses_live_max_when_context_is_absent(
    monkeypatch,
    model_catalog_snapshot,
):
    import codex_as_api.server as server_mod

    capability = replace(
        model_catalog_snapshot.model("gpt-5.6-sol"),
        context_window=None,
        max_context_window=300_000,
        auto_compact_token_limit=None,
    )
    monkeypatch.setattr(
        server_mod,
        "CODEX_CONFIG",
        CodexConfig(codex_home="/tmp/codex", config_path="/tmp/codex/config.toml"),
    )

    assert server_mod._context_window(capability) == 285_000
    assert server_mod._auto_compact_token_limit(capability) == 270_000


def test_context_config_applies_without_a_live_max_or_context(
    monkeypatch,
    model_catalog_snapshot,
):
    import codex_as_api.server as server_mod

    capability = replace(
        model_catalog_snapshot.model("gpt-5.6-sol"),
        context_window=100_000,
        max_context_window=None,
        auto_compact_token_limit=None,
    )
    monkeypatch.setattr(
        server_mod,
        "CODEX_CONFIG",
        CodexConfig(
            codex_home="/tmp/codex",
            config_path="/tmp/codex/config.toml",
            model_context_window=200_000,
        ),
    )
    assert server_mod._context_window(capability) == 190_000
    assert server_mod._auto_compact_token_limit(capability) == 180_000

    missing = replace(capability, context_window=None)
    assert server_mod._context_window(missing) == 190_000
    assert server_mod._auto_compact_token_limit(missing) == 180_000

    monkeypatch.setattr(
        server_mod,
        "CODEX_CONFIG",
        CodexConfig(codex_home="/tmp/codex", config_path="/tmp/codex/config.toml"),
    )
    assert server_mod._context_window(missing) is None
    assert server_mod._auto_compact_token_limit(missing) is None


def test_nonpositive_live_catalog_limits_fail_when_consumed(
    monkeypatch,
    model_catalog_snapshot,
):
    import codex_as_api.server as server_mod

    capability = model_catalog_snapshot.model("gpt-5.6-sol")
    base_config = CodexConfig(codex_home="/tmp/codex", config_path="/tmp/codex/config.toml")
    monkeypatch.setattr(server_mod, "CODEX_CONFIG", base_config)
    for invalid in [
        replace(capability, context_window=0, max_context_window=100_000),
        replace(capability, context_window=None, max_context_window=-1),
    ]:
        with pytest.raises(ChatGPTOAuthCatalogUnavailableError):
            server_mod._context_window(invalid)

    assert server_mod._auto_compact_token_limit(replace(capability, auto_compact_token_limit=0)) == 0
    assert server_mod._auto_compact_token_limit(replace(capability, auto_compact_token_limit=-1)) == -1
    assert (
        server_mod._auto_compact_token_limit(
            replace(capability, context_window=1, max_context_window=1, auto_compact_token_limit=None)
        )
        == 0
    )

    monkeypatch.setattr(
        server_mod,
        "CODEX_CONFIG",
        replace(base_config, model_context_window=50_000),
    )
    assert (
        server_mod._context_window(  # noqa: SLF001
            replace(capability, context_window=0, max_context_window=100_000)
        )
        == 47_500
    )
    with pytest.raises(ChatGPTOAuthCatalogUnavailableError):
        server_mod._context_window(replace(capability, max_context_window=0))


def test_health_clamps_config_overrides_and_reports_wire_reasoning_effort(client, monkeypatch):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(server_mod, "MODEL", "gpt-5.6-sol")
    monkeypatch.setattr(
        server_mod,
        "CODEX_CONFIG",
        CodexConfig(
            codex_home="/tmp/codex",
            config_path="/tmp/codex/config.toml",
            model_reasoning_effort="ultra",
            model_context_window=400_000,
            model_auto_compact_token_limit=390_000,
        ),
    )

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["context_window"] == 258_400
    assert body["auto_compact_token_limit"] == 244_800
    assert body["reasoning_effort"] == "max"


def test_health_unknown_configured_model_fails_explicitly(client, monkeypatch):
    import codex_as_api.server as server_mod

    server_mod._provider.model = "unknown-model"
    monkeypatch.setattr(
        server_mod,
        "CODEX_CONFIG",
        CodexConfig(codex_home="/tmp/codex", config_path="/tmp/codex/config.toml"),
    )

    response = client.get("/health")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "error"
    assert body["catalog_status"] == "fresh"
    assert body["error"]["type"] == "catalog_unavailable"


def test_health_unknown_model_does_not_use_compact_override_as_fallback(client, monkeypatch):
    import codex_as_api.server as server_mod

    server_mod._provider.model = "unknown-model"
    monkeypatch.setattr(
        server_mod,
        "CODEX_CONFIG",
        CodexConfig(
            codex_home="/tmp/codex",
            config_path="/tmp/codex/config.toml",
            model_auto_compact_token_limit=190_000,
        ),
    )

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["error"]["type"] == "catalog_unavailable"


def test_health_rejects_invalid_config_effort_without_exposing_config_path(client, monkeypatch):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(
        server_mod,
        "CODEX_CONFIG",
        CodexConfig(
            codex_home="/tmp/codex",
            config_path="/tmp/codex/config.toml",
            model_reasoning_effort="",
        ),
    )

    response = client.get("/health")

    assert response.status_code == 503
    assert "codex_config_path" not in response.json()
    assert response.json()["reasoning_effort"] is None


def test_empty_config_effort_fails_before_opening_stream(client, monkeypatch):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(
        server_mod,
        "CODEX_CONFIG",
        CodexConfig(
            codex_home="/tmp/codex",
            config_path="/tmp/codex/config.toml",
            model_reasoning_effort="",
        ),
    )

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [{"role": "system", "content": "system"}],
            "stream": True,
        },
    )

    assert response.status_code == 500
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"]["type"] == "server_error"


def test_unsupported_config_effort_is_server_error_not_caller_error(client, monkeypatch):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(
        server_mod,
        "CODEX_CONFIG",
        CodexConfig(
            codex_home="/tmp/codex",
            config_path="/tmp/codex/config.toml",
            model_reasoning_effort="not-supported",
        ),
    )

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 500
    assert response.json()["error"] == {
        "message": "internal server error",
        "type": "server_error",
        "code": "server_error",
    }


@pytest.mark.parametrize(
    ("path", "body", "config_error_type"),
    [
        (
            "/v1/images/generations",
            {"model": "gpt-5.6-sol", "prompt": "draw"},
            "server_error",
        ),
        (
            "/v1/messages",
            {
                "model": "gpt-5.6-sol",
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "hello"}],
            },
            "api_error",
        ),
        (
            "/v1/inspect",
            {
                "model": "gpt-5.6-sol",
                "prompt": "inspect",
                "images": [{"image_url": "data:image/png;base64,AAAA"}],
            },
            "server_error",
        ),
    ],
)
def test_generation_routes_distinguish_config_and_request_reasoning_errors(
    client,
    model_catalog_document,
    recording_backend: RecordingBackend,
    monkeypatch,
    path,
    body,
    config_error_type,
):
    import codex_as_api.server as server_mod

    model_catalog_document["models"][0]["supported_reasoning_levels"] = [
        {"effort": "low", "description": "low"},
        {"effort": "medium", "description": "medium"},
    ]
    monkeypatch.setattr(
        server_mod,
        "CODEX_CONFIG",
        CodexConfig(
            codex_home="/tmp/codex",
            config_path="/tmp/codex/config.toml",
            model_reasoning_effort="high",
        ),
    )

    configured = client.post(path, json=body)
    explicit = client.post(path, json={**body, "reasoning_effort": "high"})

    assert configured.status_code == 500
    assert configured.json()["error"]["type"] == config_error_type
    assert explicit.status_code == 400
    assert explicit.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


def test_empty_request_effort_returns_invalid_request(client):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [{"role": "system", "content": "system"}],
            "reasoning_effort": "",
        },
    )

    assert response.status_code == 400
    assert response.json()["error"] == {
        "message": "reasoning_effort must be a non-empty string when provided",
        "type": "invalid_request_error",
        "code": "invalid_request_error",
    }


@pytest.mark.parametrize(
    ("path", "document", "error_type"),
    [
        (
            "/v1/chat/completions",
            '{"model":"gpt-5.6-sol","messages":[{"role":"user","content":"hello"}],"reasoning_effort":NaN}',
            "invalid_request_error",
        ),
        (
            "/v1/messages",
            '{"model":"gpt-5.6-sol","max_tokens":1e400,"messages":[{"role":"user","content":"hello"}]}',
            "invalid_request_error",
        ),
    ],
)
def test_http_routes_reject_nonstandard_json_before_dispatch(
    client,
    recording_backend: RecordingBackend,
    path,
    document,
    error_type,
):
    response = client.post(
        path,
        content=document.encode("utf-8"),
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == error_type
    assert response.json()["error"]["message"] == "request body must contain valid JSON"
    assert recording_backend.catalog_requests.empty()
    assert recording_backend.requests.empty()


@pytest.mark.parametrize("content_type", [None, "text/plain", "application-json"])
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_post_json_routes_reject_unsupported_content_types(path, content_type):
    from fastapi.testclient import TestClient

    import codex_as_api.server as server_mod

    client = TestClient(server_mod.app, raise_server_exceptions=False)
    headers = {} if content_type is None else {"content-type": content_type}
    response = client.post(path, content=b"{}", headers=headers)

    assert response.status_code == 415
    if path.startswith("/v1/messages"):
        assert response.json()["type"] == "error"
        assert "code" not in response.json().get("error", {})
    else:
        assert response.json()["error"]["type"] == "invalid_request_error"


@pytest.mark.parametrize(
    "content_type",
    ["application/vnd.codex+json", "Application/JSON; Charset=UTF-8"],
)
def test_post_json_routes_accept_supported_json_media_types(content_type):
    from fastapi.testclient import TestClient

    import codex_as_api.server as server_mod

    client = TestClient(server_mod.app, raise_server_exceptions=False)
    response = client.post(
        "/v1/chat/completions",
        content=b"{}",
        headers={"content-type": content_type},
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


@pytest.mark.parametrize(
    ("declared_size", "expected_status"),
    [
        (50 * 1024 * 1024 - 1, 400),
        (50 * 1024 * 1024, 400),
        (50 * 1024 * 1024 + 1, 413),
    ],
)
def test_post_json_body_limit_has_exact_50_mib_boundary(declared_size, expected_status):
    from fastapi.testclient import TestClient

    import codex_as_api.server as server_mod

    client = TestClient(server_mod.app, raise_server_exceptions=False)
    response = client.post(
        "/v1/chat/completions",
        content=b"{}",
        headers={
            "content-type": "application/json",
            "content-length": str(declared_size),
        },
    )

    assert response.status_code == expected_status


def test_chat_tool_arguments_preserve_nonstandard_inner_json_as_raw_text(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{"value":NaN}'},
                        }
                    ],
                }
            ],
        },
    )

    assert response.status_code == 200, response.text
    outbound = recording_backend.requests.get(timeout=1)["body"]
    function_call = next(item for item in outbound["input"] if item.get("type") == "function_call")
    assert function_call == {
        "type": "function_call",
        "call_id": "call-1",
        "name": "lookup",
        "arguments": '{"value":NaN}',
    }


@pytest.mark.parametrize("stop", ["END", ["END"]])
def test_non_empty_stop_returns_400_before_upstream(
    client,
    recording_backend: RecordingBackend,
    stop,
):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "hello"},
            ],
            "stop": stop,
            "stream": True,
        },
    )

    assert response.status_code == 400
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"] == {
        "message": "stop is not supported by the private Codex OAuth HTTP transport",
        "type": "invalid_request_error",
        "code": "invalid_request_error",
    }
    assert recording_backend.requests.empty()


def test_invalid_responses_lite_mode_returns_structured_error_before_stream(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [{"role": "system", "content": "system"}],
            "responses_lite": "bogus",
            "stream": True,
        },
    )

    assert response.status_code == 400
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"] == {
        "message": "responses_lite must be one of: off, on, auto",
        "type": "invalid_request_error",
        "code": "invalid_request_error",
    }
    assert recording_backend.requests.empty()


def test_chat_handler_reaches_real_provider_with_sol_ultra_lite_contract(
    client,
    auth_json_factory,
    recording_backend: RecordingBackend,
    monkeypatch,
):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(
        server_mod,
        "_provider",
        ChatGPTOAuthProvider(
            base_url=recording_backend.base_url,
            auth_json_path=str(auth_json_factory()),
            timeout=2,
        ),
    )

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "hello"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "description": "Lookup",
                        "parameters": {"type": "object"},
                    },
                }
            ],
            "reasoning_effort": "ultra",
            "parallel_tool_calls": False,
        },
    )

    assert response.status_code == 200
    response_body = response.json()
    assert response_body["choices"][0]["message"]["content"] == "backend-ok"
    assert response_body["choices"][0]["message"]["refusal"] is None
    assert response_body["choices"][0]["logprobs"] is None
    assert response_body["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "total_tokens": 5,
        "prompt_tokens_details": {
            "cached_tokens": 0,
        },
    }
    recorded = recording_backend.requests.get(timeout=1)
    assert recorded["path"] == "/responses"
    assert recorded["headers"][LITE_HEADER_NAME] == LITE_HEADER_VALUE
    request_body = recorded["body"]
    assert request_body["model"] == "gpt-5.6-sol"
    assert request_body["reasoning"] == {"effort": "max", "summary": "auto", "context": "all_turns"}
    assert request_body["parallel_tool_calls"] is False
    assert request_body["include"] == ["reasoning.encrypted_content"]
    assert request_body["tool_choice"] == "auto"
    assert "instructions" not in request_body
    assert "tools" not in request_body
    assert request_body["input"][0] == {
        "type": "additional_tools",
        "role": "developer",
        "tools": [
            {
                "type": "function",
                "name": "lookup",
                "description": "Lookup",
                "parameters": {"type": "object"},
                "strict": False,
            }
        ],
    }
    assert request_body["input"][1] == {
        "type": "message",
        "role": "developer",
        "content": [{"type": "input_text", "text": "system"}],
    }


def test_chat_handler_rejects_standard_reasoning_mode_before_upstream(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [
                {"role": "system", "content": "system"},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "stable prefix",
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64,AAAA",
                                "detail": "original",
                            },
                        },
                    ],
                },
            ],
            "reasoning": {
                "effort": "max",
                "mode": "standard",
                "context": "current_turn",
            },
            "verbosity": "high",
            "responses_lite": False,
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


def test_chat_handler_codex_metadata_requires_client_session_before_upstream(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "hello"},
            ],
            "codex_metadata": True,
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


def test_chat_handler_rejects_pro_mode_before_upstream(
    client,
    recording_backend: RecordingBackend,
    monkeypatch,
):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(
        server_mod,
        "CODEX_CONFIG",
        CodexConfig(codex_home="/tmp/codex", config_path="/tmp/codex/config.toml"),
    )
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "hello"},
            ],
            "reasoning": {"mode": "pro"},
            "responses_lite": False,
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


def test_response_id_replays_full_history_without_private_previous_response_id(
    client,
    recording_backend: RecordingBackend,
):
    first = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "first"},
            ],
            "responses_lite": False,
        },
    )
    response_id = first.json()["response_id"]
    first_request = recording_backend.requests.get(timeout=1)["body"]

    second = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "second"},
            ],
            "reasoning": {"context": "all_turns"},
            "previous_response_id": response_id,
            "responses_lite": False,
        },
    )

    assert second.status_code == 200
    second_request = recording_backend.requests.get(timeout=1)["body"]
    assert "previous_response_id" not in second_request
    assert second_request["input"] == [
        *first_request["input"],
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "backend-ok"}],
        },
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "second"}],
        },
    ]


def test_streaming_previous_response_is_resolved_once_before_headers(
    client,
    recording_backend: RecordingBackend,
    monkeypatch,
):
    import codex_as_api.server as server_mod

    first = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "first"},
            ],
            "responses_lite": False,
        },
    )
    response_id = first.json()["response_id"]
    recording_backend.requests.get(timeout=1)

    provider = server_mod._provider
    original_resolve = provider._response_chains.resolve  # noqa: SLF001
    resolved_ids: list[str] = []

    def resolve_once(value: str, **kwargs):
        resolved_ids.append(value)
        return original_resolve(value, **kwargs)

    monkeypatch.setattr(provider._response_chains, "resolve", resolve_once)  # noqa: SLF001
    streamed = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "second"},
            ],
            "stream": True,
            "previous_response_id": response_id,
            "responses_lite": False,
        },
    )

    assert streamed.status_code == 200
    assert resolved_ids == [response_id]
    recorded = recording_backend.requests.get(timeout=1)["body"]
    assert "previous_response_id" not in recorded


def test_chat_handler_rejects_cache_breakpoint_before_upstream(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [
                {"role": "system", "content": "system"},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64,AAAA",
                                "detail": "original",
                            },
                            "prompt_cache_breakpoint": {"mode": "explicit"},
                        }
                    ],
                },
            ],
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


@pytest.mark.parametrize(
    "extra",
    [
        {"reasoning_effort": "low", "reasoning": {"effort": "high"}},
        {"reasoning": {"mode": "turbo"}},
        {"reasoning": {"mode": "pro"}},
        {"reasoning": {"context": "forever"}},
        {"reasoning": {"context": "current_turn"}},
        {"prompt_cache_options": {"mode": "implicit", "ttl": "30m"}},
        {"prompt_cache_options": {"mode": "explicit", "ttl": "30m"}},
        {"prompt_cache_options": {"ttl": "24h"}},
        {"prompt_cache_key": ""},
        {"verbosity": "low", "text": {"verbosity": "high"}},
        {"text": {"verbosity": "verbose"}},
        {"safety_identifier": "   "},
        {"safety_identifier": "x" * 65},
        {"safety_identifier": "stable-user"},
        {"service_tier": "flex"},
        {"multi_agent": {"enabled": True}},
        {"multi_agent": None},
        {"programmatic_tool_calling": {"enabled": True}},
        {"programmatic_tool_calling": None},
        {"tools": [{"type": "programmatic_tool_calling"}]},
        {
            "messages": [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": "system",
                            "prompt_cache_breakpoint": {"mode": "explicit"},
                        }
                    ],
                },
                {"role": "user", "content": "hello"},
            ],
        },
        {
            "messages": [
                {"role": "system", "content": "system"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": "prior answer",
                            "prompt_cache_breakpoint": {"mode": "explicit"},
                        }
                    ],
                },
                {"role": "user", "content": "hello"},
            ],
        },
        {
            "model": "gpt-5.5",
            "messages": [
                {"role": "system", "content": "system"},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "hello",
                            "prompt_cache_breakpoint": {"mode": "explicit"},
                        }
                    ],
                },
            ],
        },
    ],
)
def test_chat_handler_rejects_incomplete_or_invalid_gpt56_wires_before_upstream(
    client,
    recording_backend: RecordingBackend,
    extra,
):
    payload = {
        "model": "gpt-5.6-sol",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "hello"},
        ],
        **extra,
    }

    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


@pytest.mark.parametrize(
    "extra",
    [
        {"multi_agent": {"enabled": True}},
        {"multi_agent": None},
        {"programmatic_tool_calling": {"enabled": True}},
        {"programmatic_tool_calling": None},
        {"tools": [{"type": "programmatic_tool_calling"}]},
    ],
)
def test_anthropic_handler_rejects_native_responses_lifecycles_before_upstream(
    client,
    recording_backend: RecordingBackend,
    extra,
):
    response = client.post(
        "/v1/messages",
        json={
            "model": "claude-sonnet-4-6",
            "max_tokens": 100,
            "system": "system",
            "messages": [{"role": "user", "content": "hello"}],
            **extra,
        },
    )

    assert response.status_code == 400
    assert response.json()["type"] == "error"
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


def test_chat_reasoning_request_overrides_config_and_config_overrides_catalog(
    client,
    auth_json_factory,
    recording_backend: RecordingBackend,
    monkeypatch,
):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(
        server_mod,
        "CODEX_CONFIG",
        CodexConfig(
            codex_home="/tmp/codex",
            config_path="/tmp/codex/config.toml",
            model_reasoning_effort="ultra",
        ),
    )
    monkeypatch.setattr(
        server_mod,
        "_provider",
        ChatGPTOAuthProvider(
            base_url=recording_backend.base_url,
            auth_json_path=str(auth_json_factory()),
            timeout=2,
        ),
    )
    base_request = {
        "model": "gpt-5.6-sol",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "hello"},
        ],
    }

    config_response = client.post("/v1/chat/completions", json=base_request)
    request_response = client.post(
        "/v1/chat/completions",
        json={**base_request, "reasoning_effort": "high"},
    )

    assert config_response.status_code == 200
    assert request_response.status_code == 200
    config_request = recording_backend.requests.get(timeout=1)
    explicit_request = recording_backend.requests.get(timeout=1)
    assert config_request["body"]["reasoning"] == {
        "effort": "max",
        "summary": "auto",
        "context": "all_turns",
    }
    assert explicit_request["body"]["reasoning"] == {
        "effort": "high",
        "summary": "auto",
        "context": "all_turns",
    }


def test_compact_handler_reaches_real_provider_with_lite_json_transport(
    client,
    auth_json_factory,
    recording_backend: RecordingBackend,
    monkeypatch,
):
    import codex_as_api.server as server_mod
    from codex_as_api.messages import Message, MessageRole

    monkeypatch.setattr(server_mod, "MODEL", "gpt-5.6-sol")
    provider = ChatGPTOAuthProvider(
        base_url=recording_backend.base_url,
        auth_json_path=str(auth_json_factory()),
        timeout=2,
    )
    monkeypatch.setattr(
        server_mod,
        "_provider",
        provider,
    )

    response = client.post(
        "/v1/compact",
        json={
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "hello"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "description": "Lookup",
                        "parameters": {"type": "object"},
                    },
                }
            ],
            "reasoning_effort": "ultra",
        },
    )

    assert response.status_code == 200
    marker, encoded_output = response.json()["checkpoint"].split("\n", 1)
    assert marker == REMOTE_COMPACTION_MARKER
    assert json.loads(encoded_output) == recording_backend.compact_output
    recorded = recording_backend.requests.get(timeout=1)
    assert recorded["path"] == "/responses/compact"
    assert recorded["headers"][LITE_HEADER_NAME] == LITE_HEADER_VALUE
    request_body = recorded["body"]
    assert request_body["model"] == "gpt-5.6-sol"
    assert request_body["reasoning"] == {"effort": "max", "summary": "auto", "context": "all_turns"}
    assert request_body["parallel_tool_calls"] is False
    assert "include" not in request_body
    assert "instructions" not in request_body
    assert "tools" not in request_body
    assert "tool_choice" not in request_body
    assert request_body["input"][0] == {
        "type": "additional_tools",
        "role": "developer",
        "tools": [
            {
                "type": "function",
                "name": "lookup",
                "description": "Lookup",
                "parameters": {"type": "object"},
                "strict": False,
            }
        ],
    }
    assert request_body["input"][1] == {
        "type": "message",
        "role": "developer",
        "content": [{"type": "input_text", "text": "system"}],
    }
    user_texts = [
        part.get("text")
        for item in request_body["input"]
        if item.get("type") == "message" and item.get("role") == "user"
        for part in item.get("content", [])
        if isinstance(part, dict)
    ]
    assert user_texts == ["hello"]

    checkpoint = response.json()["checkpoint"]
    continuation = provider._responses_payload(  # noqa: SLF001 - compact-to-continuation contract
        [
            Message(role=MessageRole.SYSTEM, content="fresh system"),
            Message(role=MessageRole.SYSTEM, content=checkpoint),
            Message(role=MessageRole.USER, content="next turn"),
        ],
        model="gpt-5.6-sol",
    )
    continuation_user_texts = [
        part.get("text")
        for item in continuation["input"]
        if item.get("type") == "message" and item.get("role") == "user"
        for part in item.get("content", [])
        if isinstance(part, dict)
    ]
    assert continuation_user_texts == ["next turn"]
    assert continuation["input"][1] == {
        "type": "message",
        "role": "developer",
        "content": [{"type": "input_text", "text": "fresh system"}],
    }


def test_inspect_images_uses_lite_defaults_and_real_transport(
    auth_json_factory,
    recording_backend: RecordingBackend,
    monkeypatch,
):
    provider = ChatGPTOAuthProvider(
        base_url=recording_backend.base_url,
        auth_json_path=str(auth_json_factory()),
        timeout=2,
    )

    result = provider.inspect_images(
        "inspect",
        model="gpt-5.6-sol",
        images=[{"image_url": "data:image/png;base64,AAAA"}],
    )

    assert result == "backend-ok"
    recorded = recording_backend.requests.get(timeout=1)
    assert recorded["headers"][LITE_HEADER_NAME] == LITE_HEADER_VALUE
    request_body = recorded["body"]
    assert request_body["reasoning"] == {"effort": "low", "summary": "auto", "context": "all_turns"}
    assert request_body["tool_choice"] == "auto"
    assert request_body["input"][0]["tools"] == []
    assert request_body["input"][2]["content"] == [
        {"type": "input_text", "text": "inspect"},
        {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
    ]


def test_responses_lite_off_allows_classic_hosted_image_generation(
    auth_json_factory,
    recording_backend: RecordingBackend,
    monkeypatch,
):
    monkeypatch.setenv(RESPONSES_LITE_ENV, "off")
    provider = ChatGPTOAuthProvider(
        base_url=recording_backend.base_url,
        auth_json_path=str(auth_json_factory()),
        timeout=2,
    )

    images = provider.generate_image("draw", model="gpt-5.6-sol")

    assert images == [
        {
            "id": "img-1",
            "status": "completed",
            "result": "data:image/png;base64,AAAA",
        }
    ]
    recorded = recording_backend.requests.get(timeout=1)
    assert LITE_HEADER_NAME not in recorded["headers"]
    request_body = recorded["body"]
    assert request_body["tools"] == [{"type": "image_generation", "output_format": "png"}]
    assert request_body["reasoning"] == {"effort": "low", "summary": "auto"}


def test_image_generation_response_omits_absent_optional_upstream_fields(client):
    response = client.post(
        "/v1/images/generations",
        json={"model": "gpt-5.5", "prompt": "draw", "responses_lite": False},
    )

    assert response.status_code == 200
    assert response.json()["data"] == [{"url": "data:image/png;base64,AAAA"}]


def test_image_generation_reference_images_reach_input_image_wire(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/images/generations",
        json={
            "model": "gpt-5.5",
            "prompt": "draw",
            "responses_lite": False,
            "reference_images": [
                {
                    "image_url": "data:image/png;base64,BBBB",
                    "detail": "high",
                    "prompt_cache_breakpoint": None,
                }
            ],
        },
    )

    assert response.status_code == 200, response.text
    outbound = recording_backend.requests.get(timeout=1)["body"]
    assert outbound["input"][0]["content"][1] == {
        "type": "input_image",
        "image_url": "data:image/png;base64,BBBB",
        "detail": "high",
    }


@pytest.mark.parametrize(
    "reference_images",
    [
        "not-an-array",
        [{"image_url": "data:image/png;base64,BBBB", "unknown": True}],
        [{"image_url": "https://example.test/image.png"}],
        [{"image_url": "data:image/png;base64,BBBB", "detail": "full"}],
        [{"image_url": "data:image/png;base64,BBBB", "prompt_cache_breakpoint": True}],
    ],
)
def test_image_generation_rejects_malformed_reference_images_before_upstream(
    client,
    recording_backend: RecordingBackend,
    reference_images,
):
    response = client.post(
        "/v1/images/generations",
        json={
            "model": "gpt-5.5",
            "prompt": "draw",
            "reference_images": reference_images,
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.catalog_requests.empty()
    assert recording_backend.requests.empty()


def test_route_responses_lite_false_reaches_anthropic_inspect_compact_and_image(
    client,
    recording_backend: RecordingBackend,
    monkeypatch,
):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(server_mod, "MODEL", "gpt-5.6-sol")
    requests = [
        (
            "/v1/messages",
            {
                "model": "claude-sonnet-4-5",
                "max_tokens": 1024,
                "system": "system",
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [{"name": "lookup", "input_schema": {"type": "object"}}],
                "responses_lite": False,
            },
            "/responses",
        ),
        (
            "/v1/inspect",
            {
                "prompt": "inspect",
                "images": [{"image_url": "data:image/png;base64,AAAA"}],
                "responses_lite": False,
            },
            "/responses",
        ),
        (
            "/v1/compact",
            {
                "messages": [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "hello"},
                ],
                "responses_lite": False,
            },
            "/responses/compact",
        ),
        (
            "/v1/images/generations",
            {"model": "gpt-5.6-sol", "prompt": "draw", "responses_lite": False},
            "/responses",
        ),
    ]

    for path, body, upstream_path in requests:
        response = client.post(path, json=body)
        assert response.status_code == 200
        recorded = recording_backend.requests.get(timeout=1)
        assert recorded["path"] == upstream_path
        assert LITE_HEADER_NAME not in recorded["headers"]


@pytest.mark.parametrize(
    ("path", "body"),
    [
        (
            "/v1/messages",
            {
                "model": "claude-sonnet-4-5",
                "max_tokens": 1024,
                "system": "system",
                "messages": [{"role": "user", "content": "hello"}],
                "responses_lite": "bogus",
            },
        ),
        (
            "/v1/inspect",
            {
                "prompt": "inspect",
                "images": [{"image_url": "data:image/png;base64,AAAA"}],
                "responses_lite": "bogus",
            },
        ),
        (
            "/v1/compact",
            {
                "messages": [{"role": "system", "content": "system"}],
                "responses_lite": "bogus",
            },
        ),
        (
            "/v1/images/generations",
            {"model": "gpt-5.6-sol", "prompt": "draw", "responses_lite": "bogus"},
        ),
    ],
)
def test_invalid_responses_lite_mode_is_structured_400_on_all_routes(
    client,
    recording_backend: RecordingBackend,
    monkeypatch,
    path,
    body,
):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(server_mod, "MODEL", "gpt-5.6-sol")

    response = client.post(path, json=body)

    assert response.status_code == 400
    assert response.headers["content-type"].startswith("application/json")
    assert "responses_lite must be one of: off, on, auto" in json.dumps(response.json())
    assert recording_backend.requests.empty()


@pytest.mark.parametrize(
    ("path", "body"),
    [
        (
            "/v1/chat/completions",
            {
                "model": "gpt-5.6-sol",
                "messages": [{"role": "user", "content": "hello"}],
                "responses_lite": None,
            },
        ),
        (
            "/v1/images/generations",
            {"model": "gpt-5.6-sol", "prompt": "draw", "responses_lite": None},
        ),
        (
            "/v1/inspect",
            {
                "prompt": "inspect",
                "images": [{"image_url": "data:image/png;base64,AAAA"}],
                "responses_lite": None,
            },
        ),
    ],
)
def test_openai_routes_reject_explicit_null_responses_lite_before_upstream(
    client,
    recording_backend: RecordingBackend,
    path,
    body,
):
    response = client.post(path, json=body)

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


@pytest.mark.parametrize(
    ("path", "base_body"),
    [
        (
            "/v1/images/generations",
            {"model": "gpt-5.6-sol", "prompt": "draw"},
        ),
        (
            "/v1/inspect",
            {"prompt": "inspect", "images": [{"image_url": "data:image/png;base64,AAAA"}]},
        ),
        (
            "/v1/compact",
            {
                "messages": [{"role": "system", "content": "system"}],
            },
        ),
    ],
)
@pytest.mark.parametrize(
    "unsupported",
    [
        {"multi_agent": {"enabled": True}},
        {"programmatic_tool_calling": {"enabled": True}},
        {"tools": [{"type": "programmatic_tool_calling"}]},
        {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "allowed_callers": ["programmatic"],
                    },
                }
            ]
        },
        {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "output_schema": {"type": "object"},
                    },
                }
            ]
        },
    ],
)
def test_non_chat_routes_reject_native_responses_lifecycles_before_upstream(
    client,
    recording_backend: RecordingBackend,
    path,
    base_body,
    unsupported,
):
    response = client.post(path, json={**base_body, **unsupported})

    assert response.status_code == 400
    assert response.headers["content-type"].startswith("application/json")
    assert recording_backend.requests.empty()


@pytest.mark.parametrize(
    ("path", "body"),
    [
        (
            "/v1/images/generations",
            {"model": "gpt-5.5", "prompt": "draw"},
        ),
        (
            "/v1/inspect",
            {
                "model": "gpt-5.5",
                "prompt": "inspect",
                "images": [{"image_url": "data:image/png;base64,AAAA"}],
            },
        ),
    ],
)
def test_image_routes_reject_unmapped_tools_before_upstream(
    client,
    recording_backend: RecordingBackend,
    path,
    body,
):
    response = client.post(
        path,
        json={
            **body,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {"type": "object"},
                    },
                }
            ],
        },
    )

    assert response.status_code == 400
    assert recording_backend.requests.empty()


def test_inspect_rejects_empty_images_before_catalog_or_upstream(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/inspect",
        json={"model": "gpt-5.5", "prompt": "inspect", "images": []},
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.catalog_requests.empty()
    assert recording_backend.requests.empty()


def test_chat_completions_translates_standard_function_tool_choice(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "hello"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {"type": "object"},
                    },
                }
            ],
            "tool_choice": {
                "type": "function",
                "function": {"name": "lookup"},
            },
        },
    )

    assert response.status_code == 200, response.text
    assert recording_backend.requests.get(timeout=1)["body"]["tool_choice"] == {
        "type": "function",
        "name": "lookup",
    }


def test_chat_completions_forwards_function_strict(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "hello"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {"type": "object"},
                        "strict": True,
                    },
                }
            ],
        },
    )

    assert response.status_code == 200, response.text
    assert recording_backend.requests.get(timeout=1)["body"]["tools"] == [
        {
            "type": "function",
            "name": "lookup",
            "parameters": {"type": "object"},
            "strict": True,
        }
    ]


@pytest.mark.parametrize("field", ["defer_loading", "eager_input_streaming"])
@pytest.mark.parametrize("value", [None, False, True])
def test_chat_completions_rejects_enabled_private_tool_controls_before_upstream(
    client,
    recording_backend: RecordingBackend,
    field,
    value,
):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "messages": [{"role": "system", "content": "system"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {"type": "object"},
                        field: value,
                    },
                }
            ],
        },
    )

    assert response.status_code == 400
    assert recording_backend.requests.empty()


@pytest.mark.parametrize(
    "unsupported",
    [
        {"safety_identifier": "stable-user"},
        {"include": ["reasoning.encrypted_content"]},
        {"prompt_cache_retention": "24h"},
        {"prompt_cache_options": {"mode": "implicit", "ttl": "30m"}},
    ],
)
def test_compact_rejects_unsupported_response_compact_params_before_upstream(
    client,
    recording_backend: RecordingBackend,
    unsupported,
):
    response = client.post(
        "/v1/compact",
        json={
            "messages": [{"role": "system", "content": "system"}],
            **unsupported,
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


def test_compact_treats_nullable_unsupported_params_as_omitted(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/compact",
        json={
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "hello"},
            ],
            "prompt_cache_options": None,
            "include": None,
            "prompt_cache_retention": None,
        },
    )

    assert response.status_code == 200
    outbound = recording_backend.requests.get(timeout=1)["body"]
    assert "prompt_cache_options" not in outbound
    assert "include" not in outbound
    assert "prompt_cache_retention" not in outbound


@pytest.mark.parametrize(
    ("route", "body"),
    [
        (
            "/v1/images/generations",
            {"prompt": "draw", "safety_identifier": None},
        ),
        (
            "/v1/inspect",
            {
                "prompt": "inspect",
                "images": [{"image_url": "data:image/png;base64,AAAA"}],
                "safety_identifier": None,
            },
        ),
        (
            "/v1/compact",
            {
                "messages": [{"role": "user", "content": "hello"}],
                "safety_identifier": None,
            },
        ),
        (
            "/v1/messages",
            {
                "model": "claude-sonnet-4-5",
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "hello"}],
                "safety_identifier": None,
            },
        ),
    ],
)
def test_safety_identifier_null_is_rejected_before_upstream(
    client,
    recording_backend: RecordingBackend,
    route,
    body,
):
    response = client.post(route, json=body)

    assert response.status_code == 400
    assert recording_backend.requests.empty()


def test_chat_treats_null_cache_options_and_breakpoint_as_omitted(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [
                {"role": "system", "content": "system"},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "hello",
                            "prompt_cache_breakpoint": None,
                        }
                    ],
                },
            ],
            "prompt_cache_options": None,
            "responses_lite": False,
        },
    )

    assert response.status_code == 200
    outbound = recording_backend.requests.get(timeout=1)["body"]
    assert "prompt_cache_options" not in outbound
    assert "prompt_cache_breakpoint" not in outbound["input"][0]["content"][0]


@pytest.mark.parametrize("previous_response_id", ["", "resp-unknown"])
def test_compact_rejects_invalid_previous_response_id_before_upstream(
    client,
    recording_backend: RecordingBackend,
    previous_response_id,
):
    response = client.post(
        "/v1/compact",
        json={
            "messages": [{"role": "system", "content": "system"}],
            "previous_response_id": previous_response_id,
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


@pytest.mark.parametrize(
    ("route", "body"),
    [
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/responses", {"input": "hi"}),
        ("/v1/messages", {"model": "claude-sonnet-4-5", "max_tokens": 64,
                          "messages": [{"role": "user", "content": "hi"}]}),
    ],
)
def test_stream_retry_hint(client, monkeypatch, route, body):
    import codex_as_api.server as server_mod

    def failing_sse(*args, **kwargs):
        yield {"type": "response.output_text.delta", "delta": "partial"}
        raise ChatGPTOAuthUpstreamError(429, "quota", "23")

    monkeypatch.setattr(server_mod._provider, "_post_sse", failing_sse)
    response = client.post(route, json={"stream": True, **body})
    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
    assert events[-1]["error"]["retry_after"] == "23"


@pytest.mark.parametrize("failure", ["response_failed", "truncated_eof"])
def test_openai_runtime_stream_failure_is_reported_in_band(client, monkeypatch, failure):
    import codex_as_api.server as server_mod

    def failing_sse(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {"type": "response.output_text.delta", "delta": "partial"}
        if failure == "response_failed":
            yield {
                "type": "response.failed",
                "response": {"error": {"code": "context_length_exceeded", "message": "Bearer sentinel"}},
            }

    monkeypatch.setattr(server_mod._provider, "_post_sse", failing_sse)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "stream": True,
            "messages": [{"role": "system", "content": "system"}],
        },
    )

    assert response.status_code == 200
    assert "partial" in response.text
    assert '"error"' in response.text
    expected = (
        "context_length_exceeded; [redacted]" if failure == "response_failed" else "upstream protocol validation failed"
    )
    assert expected in response.text
    assert "sentinel" not in response.text
    assert "data: [DONE]" not in response.text


def test_openai_stream_preserves_empty_normalized_text_deltas(client, monkeypatch):
    import codex_as_api.server as server_mod

    def empty_deltas(*_args, **_kwargs):
        yield {"type": "reasoning_delta", "text": ""}
        yield {"type": "reasoning_raw_delta", "text": ""}
        yield {"type": "content", "text": ""}
        yield {
            "type": "finish",
            "finish_reason": "stop",
            "response_id": "resp-empty-deltas",
            "usage": None,
        }

    monkeypatch.setattr(server_mod._provider, "chat_stream", empty_deltas)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "stream": True,
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 200
    chunks = [
        json.loads(line.removeprefix("data: ")) for line in response.text.splitlines() if line.startswith("data: {")
    ]
    deltas = [chunk["choices"][0]["delta"] for chunk in chunks if chunk.get("choices")]
    assert {"content": ""} in deltas
    assert {"reasoning_content": ""} in deltas
    assert {"reasoning": ""} in deltas


def test_openai_stream_rejects_missing_final_finish_reason_in_band(client, monkeypatch):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(
        server_mod._provider,
        "chat_stream",
        lambda *_args, **_kwargs: iter(
            [{"type": "finish", "finish_reason": None, "response_id": "response-null-finish"}]
        ),
    )
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "stream": True,
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 200
    assert '"type": "upstream_protocol_error"' in response.text
    assert "data: [DONE]" not in response.text


@pytest.mark.parametrize("failure", ["response_failed", "truncated_eof"])
def test_anthropic_runtime_stream_failure_is_reported_in_band(client, monkeypatch, failure):
    import codex_as_api.server as server_mod

    def failing_sse(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {"type": "response.output_text.delta", "delta": "partial"}
        if failure == "response_failed":
            yield {
                "type": "response.failed",
                "response": {"error": {"code": "context_length_exceeded", "message": "Bearer sentinel"}},
            }

    monkeypatch.setattr(server_mod._provider, "_post_sse", failing_sse)
    response = client.post(
        "/v1/messages",
        json={
            "model": "claude-sonnet-4-5",
            "max_tokens": 1024,
            "stream": True,
            "system": "system",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 200
    assert "event: message_start" in response.text
    assert "partial" in response.text
    assert "event: error" in response.text
    expected = (
        "context_length_exceeded; [redacted]" if failure == "response_failed" else "upstream protocol validation failed"
    )
    assert expected in response.text
    assert "sentinel" not in response.text


def test_request_validation_error_does_not_reflect_invalid_input(client):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": {"access_token": "sentinel"},
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert "sentinel" not in response.text


def test_openai_stream_tool_delta_has_index_and_responses_usage_keys(client, monkeypatch):
    import codex_as_api.server as server_mod

    tool_call = {
        "type": "function_call",
        "call_id": "call-1",
        "name": "lookup",
        "arguments": '{"query":"one"}',
    }

    def tool_sse(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {
            "type": "response.output_item.done",
            "item": tool_call,
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "response-1",
                "output": [],
                "usage": {
                    "input_tokens": 11,
                    "output_tokens": 4,
                    "total_tokens": 15,
                    "input_tokens_details": {"cached_tokens": 0},
                },
            },
        }

    monkeypatch.setattr(server_mod._provider, "_post_sse", tool_sse)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "stream": True,
            "messages": [{"role": "system", "content": "system"}],
        },
    )

    chunks = [
        json.loads(line.removeprefix("data: ")) for line in response.text.splitlines() if line.startswith("data: {")
    ]
    tool_chunk = next(chunk for chunk in chunks if chunk["choices"] and "tool_calls" in chunk["choices"][0]["delta"])
    assert tool_chunk["choices"][0]["delta"]["tool_calls"][0]["index"] == 0
    usage_chunk = next(chunk for chunk in chunks if chunk.get("usage"))
    assert usage_chunk["usage"] == {
        "prompt_tokens": 11,
        "completion_tokens": 4,
        "total_tokens": 15,
        "prompt_tokens_details": {
            "cached_tokens": 0,
        },
    }


# ---------------------------------------------------------------------------
# POST /v1/chat/completions — schema validation
# ---------------------------------------------------------------------------


def test_chat_completions_invalid_body_returns_structured_400(client):
    resp = client.post("/v1/chat/completions", json={})
    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "invalid_request_error"


@pytest.mark.parametrize(
    "payload",
    [
        {
            "messages": [{"role": "user", "content": "hello"}],
            "unknown_field": True,
        },
        {
            "messages": [{"role": "user", "content": "hello", "unknown_field": True}],
        },
        {
            "messages": [{"role": "USER", "content": "hello"}],
        },
        {
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "output_text", "text": "hello"}],
                }
            ],
        },
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "input_text", "text": "hello"}],
                }
            ],
        },
        {
            "messages": [{"role": "user", "content": "hello"}],
            "stream": "false",
        },
    ],
)
def test_chat_completions_rejects_unknown_coerced_or_noncanonical_input(
    client,
    payload,
):
    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


@pytest.mark.parametrize(
    "request_fields",
    [
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{}"},
                        }
                    ],
                }
            ]
        },
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "lookup",
                                "arguments": {"query": "docs"},
                            },
                        }
                    ],
                }
            ]
        },
        {
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {},
                        "strict": "true",
                    },
                }
            ],
        },
        {
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "hello", "future": True}],
                }
            ]
        },
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64,AAAA",
                                "future": True,
                            },
                        }
                    ],
                }
            ]
        },
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64,AAAA",
                                "detail": "low",
                            },
                            "detail": "high",
                        }
                    ],
                }
            ]
        },
        {
            "messages": [{"role": "user", "content": "hello"}],
            "tool_choice": {
                "type": "function",
                "function": {"name": "lookup", "future": True},
            },
        },
        {
            "messages": [{"role": "user", "content": "hello"}],
            "tool_choice": {"type": "auto"},
        },
        {
            "messages": [{"role": "user", "content": "hello"}],
            "tool_choice": "",
        },
    ],
)
def test_chat_completions_rejects_malformed_content_and_tools_before_upstream(
    client,
    recording_backend: RecordingBackend,
    request_fields,
):
    response = client.post(
        "/v1/chat/completions",
        json={"model": "gpt-5.5", **request_fields},
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


def test_chat_completions_preserves_empty_content_arrays_and_assistant_null_semantics(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "messages": [
                {"role": "developer", "content": []},
                {"role": "user", "content": []},
                {"role": "assistant", "content": None},
                {"role": "assistant", "tool_calls": []},
            ],
        },
    )

    assert response.status_code == 200, response.text
    assert recording_backend.requests.get(timeout=1)["body"]["input"] == [
        {"type": "message", "role": "developer", "content": []},
        {"type": "message", "role": "user", "content": []},
        {"type": "message", "role": "assistant", "content": []},
        {"type": "message", "role": "assistant", "content": []},
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {"prompt": "draw", "unknown_field": True},
        {"prompt": 123},
    ],
)
def test_image_generation_strict_schema_rejects_invalid_input(client, payload):
    response = client.post("/v1/images/generations", json=payload)

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


@pytest.mark.parametrize(
    "field",
    [
        "audio",
        "frequency_penalty",
        "logit_bias",
        "logprobs",
        "max_completion_tokens",
        "max_tokens",
        "metadata",
        "modalities",
        "n",
        "prediction",
        "presence_penalty",
        "prompt_cache_retention",
        "reasoning_effort",
        "seed",
        "service_tier",
        "stop",
        "store",
        "stream",
        "stream_options",
        "temperature",
        "top_logprobs",
        "top_p",
        "verbosity",
    ],
)
def test_chat_official_nullable_controls_accept_explicit_null(client, field):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "messages": [{"role": "user", "content": "hello"}],
            field: None,
        },
    )
    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    "field",
    [
        "model",
        "function_call",
        "functions",
        "parallel_tool_calls",
        "prompt_cache_key",
        "response_format",
        "safety_identifier",
        "tool_choice",
        "tools",
        "user",
        "web_search_options",
    ],
)
def test_chat_official_non_nullable_controls_reject_explicit_null_before_upstream(
    client,
    recording_backend: RecordingBackend,
    field,
):
    response = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hello"}],
            field: None,
        },
    )
    assert response.status_code == 400
    assert recording_backend.requests.empty()


@pytest.mark.parametrize(
    "field",
    [
        "background",
        "model",
        "moderation",
        "n",
        "output_compression",
        "output_format",
        "partial_images",
        "quality",
        "response_format",
        "size",
        "stream",
        "style",
    ],
)
def test_image_generation_official_nullable_controls_accept_explicit_null(client, field):
    response = client.post(
        "/v1/images/generations",
        json={"prompt": "draw", field: None, "responses_lite": False},
    )
    assert response.status_code == 200, response.text


def test_image_generation_rejects_explicit_null_user_before_upstream(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/images/generations",
        json={"prompt": "draw", "user": None},
    )
    assert response.status_code == 400
    assert recording_backend.requests.empty()


@pytest.mark.parametrize("field", ["audio", "function_call", "refusal"])
def test_assistant_message_nullable_omission_fields_accept_null(client, field):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "messages": [{"role": "assistant", "content": "hello", field: None}],
        },
    )
    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    "message",
    [
        {"role": "assistant", "content": "hello", "name": None},
        {"role": "assistant", "content": "hello", "tool_calls": None},
        {"role": "user", "content": "hello", "tool_calls": None},
        {"role": "user", "content": "hello", "tool_call_id": None},
        {"role": "tool", "content": "result", "tool_call_id": "call-1", "name": None},
    ],
)
def test_chat_messages_reject_non_nullable_and_role_inapplicable_nulls_before_upstream(
    client,
    recording_backend: RecordingBackend,
    message,
):
    response = client.post(
        "/v1/chat/completions",
        json={"model": "gpt-5.5", "messages": [message]},
    )
    assert response.status_code == 400
    assert recording_backend.requests.empty()


def test_openai_function_definition_defaults_missing_parameters_and_nullable_strict(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "lookup", "strict": None},
                }
            ],
        },
    )
    assert response.status_code == 200, response.text
    assert recording_backend.requests.get(timeout=1)["body"]["tools"] == [
        {
            "type": "function",
            "name": "lookup",
            "parameters": {},
            "strict": False,
        }
    ]


@pytest.mark.parametrize("function", [{"name": "lookup", "description": None}, {"name": "lookup", "parameters": None}])
def test_openai_function_definition_rejects_non_nullable_nulls_before_upstream(
    client,
    recording_backend: RecordingBackend,
    function,
):
    response = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"type": "function", "function": function}],
        },
    )
    assert response.status_code == 400
    assert recording_backend.requests.empty()


def test_chat_completions_valid_schema_reaches_provider(client):
    payload = {
        "model": "gpt-5.5",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ],
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200


def test_chat_completions_auth_error_not_422(client):
    payload = {
        "model": "gpt-5.5",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ],
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200


def test_chat_completions_subagent_field_accepted(client):
    payload = {
        "model": "gpt-5.5",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
        ],
        "subagent": "my-subagent",
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    assert "x-codex-backend-model" not in resp.headers


@pytest.mark.parametrize("subagent", ["has space", "line\nbreak", "tab\tvalue", "한글"])
def test_chat_completions_rejects_header_unsafe_body_subagent(client, subagent):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "messages": [{"role": "user", "content": "Hi"}],
            "subagent": subagent,
        },
    )
    assert response.status_code == 400


def test_streaming_chat_rejects_header_unsafe_subagent_before_sse_headers(client):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "messages": [{"role": "user", "content": "hello"}],
            "subagent": "has space",
            "stream": True,
        },
    )

    assert response.status_code == 400
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_chat_completions_memgen_request_field_accepted(client):
    payload = {
        "model": "gpt-5.5",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
        ],
        "memgen_request": True,
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200


@pytest.mark.parametrize(
    ("headers", "body"),
    [
        ({"x-openai-memgen-request": "yes"}, {}),
        ({"x-openai-subagent": "   "}, {}),
        (
            {"x-openai-memgen-request": "false"},
            {"memgen_request": True},
        ),
        (
            {"x-openai-subagent": "header-agent"},
            {"subagent": "body-agent"},
        ),
    ],
)
def test_chat_completions_rejects_invalid_or_conflicting_transport_headers(
    client,
    headers,
    body,
):
    payload = {
        "model": "gpt-5.5",
        "messages": [{"role": "user", "content": "Hi"}],
        **body,
    }

    response = client.post("/v1/chat/completions", json=payload, headers=headers)

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_chat_completions_unknown_previous_response_id_is_rejected_before_upstream(
    client,
    recording_backend: RecordingBackend,
):
    payload = {
        "model": "gpt-5.5",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
        ],
        "previous_response_id": "resp-abc123",
        "stream": True,
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


def test_chat_completions_supported_extended_fields_are_accepted(client):
    payload = {
        "model": "gpt-5.5",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ],
        "subagent": "agent-1",
        "memgen_request": False,
        "reasoning_effort": "high",
        "stream": False,
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200


def test_chat_completions_missing_auth_returns_auth_error(
    client,
    recording_backend: RecordingBackend,
    tmp_path,
    monkeypatch,
):
    import codex_as_api.server as server_mod

    missing_auth_path = str(tmp_path / "nonexistent.json")
    monkeypatch.setattr(server_mod, "AUTH_PATH", missing_auth_path)
    monkeypatch.setattr(
        server_mod,
        "_provider",
        ChatGPTOAuthProvider(
            base_url=recording_backend.base_url,
            auth_json_path=missing_auth_path,
            timeout=2,
        ),
    )
    payload = {
        "model": "gpt-5.5",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ],
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 401
    body = resp.json()
    assert "error" in body
    assert body["error"]["type"] == "authentication_error"
    assert body["error"]["message"] == (
        "ChatGPT OAuth credentials are unavailable; sign in using the codex-as-api login API"
    )
    assert missing_auth_path not in resp.text

    models = client.get("/v1/models")
    assert models.status_code == 401
    assert models.json()["error"]["message"] == (
        "ChatGPT OAuth credentials are unavailable; sign in using the codex-as-api login API"
    )
    assert missing_auth_path not in models.text


def test_messages_count_tokens_counts_normalized_tools_with_live_catalog(client):
    tools = [
        {
            "name": "lookup",
            "description": "Search docs",
            "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}},
        }
    ]
    resp = client.post(
        "/v1/messages/count_tokens",
        json={
            "model": "claude-sonnet-4-5",
            "max_tokens": 1024,
            "system": "You are helpful.",
            "tools": tools,
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {
        "input_tokens",
        "context_window",
        "auto_compact_token_limit",
    }
    assert body["input_tokens"] == 51
    assert body["context_window"] >= body["auto_compact_token_limit"]


def test_messages_count_tokens_accepts_disabled_thinking_with_live_catalog(client):
    response = client.post(
        "/v1/messages/count_tokens",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "look up docs"}],
            "tools": [{"name": "lookup", "input_schema": {"type": "object"}}],
            "thinking": {"type": "disabled"},
            "output_config": {"effort": "high"},
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["input_tokens"] > 0


@pytest.mark.parametrize(
    "route",
    ["/v1/messages", "/v1/messages/count_tokens", "/v1/messages/compact"],
)
def test_anthropic_routes_reject_unsupported_web_search_blocked_domains_before_catalog_or_provider(
    client,
    recording_backend: RecordingBackend,
    route,
):
    response = client.post(
        route,
        json={
            "model": "claude-sonnet-4-6",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "search the web"}],
            "tools": [
                {
                    "type": "web_search_20260209",
                    "name": "web_search",
                    "blocked_domains": ["example.com"],
                }
            ],
        },
    )

    assert response.status_code == 400
    assert "blocked_domains" in response.json()["error"]["message"]
    assert recording_backend.catalog_requests.empty()
    assert recording_backend.requests.empty()


def test_messages_count_tokens_large_ascii_payload_is_not_double_counted(client):
    resp = client.post(
        "/v1/messages/count_tokens",
        json={
            "model": "claude-sonnet-4-5",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "x" * 4000}],
        },
    )

    assert resp.status_code == 200
    assert resp.json()["input_tokens"] == 512


def test_messages_count_tokens_rejects_unknown_control_fields(client):
    base_payload = {
        "model": "claude-sonnet-4-5",
        "messages": [{"role": "user", "content": "same"}],
    }
    control_payload = {
        **base_payload,
        "max_tokens": 8192,
        "stream": True,
        "temperature": 0.2,
        "top_p": 0.8,
        "metadata": {"opaque": "not model visible" * 100},
        "stop_sequences": ["done"],
    }

    base = client.post("/v1/messages/count_tokens", json=base_payload)
    with_controls = client.post("/v1/messages/count_tokens", json=control_payload)

    assert base.status_code == 200
    assert with_controls.status_code == 400
    assert base.json()["input_tokens"] == 13
    assert with_controls.json()["error"]["type"] == "invalid_request_error"


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        (
            "/v1/messages",
            {
                "model": "claude-sonnet-4-6",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 32,
                "unknown_field": True,
            },
        ),
        (
            "/v1/messages",
            {
                "model": "claude-sonnet-4-6",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 32,
                "text": {"format": {"type": "text"}},
            },
        ),
        (
            "/v1/messages/count_tokens",
            {
                "model": "claude-sonnet-4-6",
                "messages": [{"role": "user", "content": "hello"}],
                "unknown_field": True,
            },
        ),
        (
            "/v1/inspect",
            {
                "prompt": "inspect",
                "images": [{"image_url": "data:image/png;base64,AAAA"}],
                "unknown_field": True,
            },
        ),
        (
            "/v1/compact",
            {
                "messages": [{"role": "user", "content": "hello"}],
                "unknown_field": True,
            },
        ),
        (
            "/v1/messages/compact",
            {
                "model": "claude-sonnet-4-6",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 32,
                "unknown_field": True,
            },
        ),
    ],
)
def test_raw_body_endpoints_reject_unknown_top_level_fields_before_upstream(
    client,
    recording_backend: RecordingBackend,
    path,
    payload,
):
    response = client.post(path, json=payload)

    assert response.status_code == 400
    assert recording_backend.requests.empty()


@pytest.mark.parametrize(
    ("path", "field"),
    [
        ("/v1/messages", field)
        for field in ("system", "tools", "tool_choice", "stop_sequences", "thinking", "output_config", "stream")
    ]
    + [
        (path, field)
        for path in ("/v1/messages/count_tokens", "/v1/messages/compact")
        for field in ("system", "tools", "tool_choice", "stop_sequences", "thinking", "output_config")
    ],
)
def test_anthropic_routes_reject_non_nullable_top_level_nulls_before_transport(
    client,
    recording_backend: RecordingBackend,
    path,
    field,
):
    payload = {
        "model": "gpt-5.6-sol",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 32,
        field: None,
    }
    response = client.post(
        path,
        json=payload,
        headers={"x-claude-code-session-id": "null-validation"},
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.catalog_requests.empty()
    assert recording_backend.requests.empty()


def test_anthropic_cache_control_null_is_omitted_without_claude_session(
    client,
):
    messages_body = {
        "model": "gpt-5.6-sol",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hello"}],
    }
    baseline = client.post("/v1/messages", json=messages_body)
    with_null = client.post("/v1/messages", json={**messages_body, "cache_control": None})
    assert with_null.status_code == baseline.status_code == 200
    assert with_null.json()["content"] == baseline.json()["content"]

    count = client.post(
        "/v1/messages/count_tokens",
        json={**messages_body, "cache_control": None},
    )
    compact_baseline = client.post("/v1/messages/compact", json=messages_body)
    compact_with_null = client.post(
        "/v1/messages/compact",
        json={**messages_body, "cache_control": None},
    )
    assert count.status_code == 200
    assert compact_with_null.status_code == compact_baseline.status_code == 200
    assert compact_with_null.json() == compact_baseline.json()


@pytest.mark.parametrize("tools", [{}, "", False, 0])
def test_anthropic_messages_rejects_non_array_tools_before_upstream(
    client,
    recording_backend: RecordingBackend,
    tools,
):
    response = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hello"}],
            "tools": tools,
        },
    )

    assert response.status_code == 400
    assert recording_backend.requests.empty()


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/compact"])
@pytest.mark.parametrize("max_tokens", [None, 0, True, 1.5, "32"])
def test_anthropic_generation_endpoints_require_positive_integer_max_tokens(
    client,
    recording_backend: RecordingBackend,
    path,
    max_tokens,
):
    if path == "/v1/messages/compact" and max_tokens is None:
        return
    payload = {
        "model": "claude-sonnet-4-6",
        "messages": [{"role": "user", "content": "hello"}],
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    response = client.post(path, json=payload)

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


@pytest.mark.parametrize(
    "message",
    [
        {"role": "user", "content": "hello", "name": "user-name"},
        {
            "role": "tool",
            "content": "result",
            "tool_call_id": "call-1",
            "name": "lookup",
        },
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": " "}],
        },
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": " "}}],
        },
    ],
)
def test_chat_messages_reject_unrepresentable_names_and_blank_image_urls_before_upstream(
    client,
    recording_backend: RecordingBackend,
    message,
):
    response = client.post(
        "/v1/chat/completions",
        json={"model": "gpt-5.5", "messages": [message]},
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.catalog_requests.empty()
    assert recording_backend.requests.empty()


def test_chat_input_audio_maps_to_private_audio_url(
    client,
    recording_backend: RecordingBackend,
    model_catalog_document,
):
    model = next(model for model in model_catalog_document["models"] if model["slug"] == "gpt-5.5")
    model["input_modalities"] = ["audio"]

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": "AAAA", "format": "wav"},
                        }
                    ],
                }
            ],
        },
    )

    assert response.status_code == 200
    outbound = recording_backend.requests.get(timeout=1)["body"]
    assert outbound["input"][0]["content"] == [
        {"type": "input_audio", "audio_url": "data:audio/wav;base64,AAAA"}
    ]


@pytest.mark.parametrize(
    "input_audio",
    [
        {"data": "AAAA"},
        {"data": "AAAA", "format": "flac"},
        {"data": 1, "format": "wav"},
        {"data": "AAAA", "format": "wav", "extra": True},
    ],
)
def test_chat_input_audio_rejects_invalid_shapes_before_catalog(
    client,
    recording_backend: RecordingBackend,
    input_audio,
):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "input_audio", "input_audio": input_audio}],
                }
            ],
        },
    )

    assert response.status_code == 400
    assert recording_backend.catalog_requests.empty()
    assert recording_backend.requests.empty()


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        (
            "/v1/chat/completions",
            {
                "model": "gpt-5.5",
                "messages": [{"role": "user", "content": "hello"}],
                "prompt_cache_key": " ",
            },
        ),
        (
            "/v1/compact",
            {
                "model": "gpt-5.5",
                "messages": [{"role": "user", "content": "hello"}],
                "prompt_cache_key": " ",
            },
        ),
    ],
)
def test_chat_and_compact_reject_blank_prompt_cache_key_before_upstream(
    client,
    recording_backend: RecordingBackend,
    path,
    payload,
):
    response = client.post(path, json=payload)

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


@pytest.mark.parametrize(
    "messages",
    [
        [1],
        [{"role": "user", "content": [1]}],
    ],
)
def test_anthropic_cache_control_walk_does_not_hide_malformed_messages(
    client,
    recording_backend: RecordingBackend,
    messages,
):
    response = client.post(
        "/v1/messages",
        json={
            "model": "claude-sonnet-4-6",
            "messages": messages,
            "max_tokens": 32,
        },
    )

    assert response.status_code == 400
    assert recording_backend.requests.empty()


@pytest.mark.parametrize(
    "nested_payload",
    [
        {"messages": [{"role": "user", "content": "hello", "future": True}]},
        {
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "hello", "future": True}],
                }
            ]
        },
        {
            "tools": [
                {
                    "name": "lookup",
                    "input_schema": {"type": "object"},
                    "future": True,
                }
            ]
        },
        {"tool_choice": {"type": "auto", "future": True}},
    ],
)
def test_anthropic_messages_rejects_unknown_nested_fields_before_upstream(
    client,
    recording_backend: RecordingBackend,
    nested_payload,
):
    response = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.6-sol",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 32,
            **nested_payload,
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/inspect"])
def test_raw_body_endpoints_reject_invalid_json(client, path):
    response = client.post(
        path,
        content="{",
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 400


@pytest.mark.parametrize(
    "unsupported",
    [
        {"multi_agent": {"enabled": True}},
        {"multi_agent": None},
        {"programmatic_tool_calling": {"enabled": True}},
        {"programmatic_tool_calling": None},
    ],
)
def test_messages_count_tokens_rejects_native_responses_lifecycles_without_provider_call(
    client,
    recording_backend: RecordingBackend,
    monkeypatch,
    unsupported,
):
    import codex_as_api.server as server_mod

    class DummyProvider:
        def count_tokens(self, *args, **kwargs):
            raise AssertionError("count_tokens must not call the Codex backend")

    monkeypatch.setattr(server_mod, "_provider", DummyProvider())
    response = client.post(
        "/v1/messages/count_tokens",
        json={
            "model": "claude-sonnet-4-5",
            "max_tokens": 1024,
            "system": "system",
            "messages": [{"role": "user", "content": "hello"}],
            **unsupported,
        },
    )

    assert response.status_code == 400
    assert response.json()["type"] == "error"
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


def test_messages_count_tokens_uses_o200k_for_multilingual_text(client):
    payload = {
        "model": "claude-sonnet-4-5",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": "안녕 👋"}],
    }
    resp = client.post("/v1/messages/count_tokens", json=payload)
    assert resp.status_code == 200
    assert resp.json()["input_tokens"] == 16


@pytest.mark.parametrize(
    ("max_tokens_literal", "budget_literal"),
    [("2048.0", "1024.0"), ("2048e0", "1024e0")],
)
def test_anthropic_max_tokens_and_thinking_budget_accept_integral_json_number_forms(
    client,
    max_tokens_literal,
    budget_literal,
):
    response = client.post(
        "/v1/messages/count_tokens",
        content=(
            '{"model":"gpt-5.5","messages":[{"role":"user","content":"hello"}],'
            f'"max_tokens":{max_tokens_literal},'
            f'"thinking":{{"type":"enabled","budget_tokens":{budget_literal}}}}}'
        ),
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 200, response.text


def test_messages_count_tokens_counts_each_image_once(client):
    payload = {
        "model": "claude-sonnet-4-5",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {
                        "type": "image",
                        "source": {"type": "url", "url": "https://example.com/image.png"},
                    },
                ],
            }
        ],
    }

    resp = client.post("/v1/messages/count_tokens", json=payload)

    assert resp.status_code == 200
    assert resp.json()["input_tokens"] == 8513


def test_messages_count_tokens_strips_valid_assistant_thinking_and_rejects_malformed(client):
    base_messages = [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "checking"},
                {
                    "type": "tool_use",
                    "id": "call_123",
                    "name": "lookup",
                    "input": {"query": "docs"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_123",
                    "content": "result",
                }
            ],
        },
    ]
    with_thinking_messages = [
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "plan", "signature": "sig-1"},
                {"type": "thinking", "thinking": "unsigned plan"},
                {"type": "redacted_thinking", "data": "encrypted"},
                *base_messages[0]["content"],
            ],
        },
        base_messages[1],
    ]

    base_resp = client.post(
        "/v1/messages/count_tokens",
        json={"model": "claude-sonnet-4-5", "messages": base_messages},
    )
    thinking_resp = client.post(
        "/v1/messages/count_tokens",
        json={"model": "claude-sonnet-4-5", "messages": with_thinking_messages},
    )
    malformed_resp = client.post(
        "/v1/messages/count_tokens",
        json={
            "model": "claude-sonnet-4-5",
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "thinking", "thinking": 123}],
                }
            ],
        },
    )

    assert base_resp.status_code == 200
    assert thinking_resp.status_code == 200
    assert thinking_resp.json()["input_tokens"] == base_resp.json()["input_tokens"]
    assert malformed_resp.status_code == 400
    assert malformed_resp.json()["error"]["type"] == "invalid_request_error"


def test_messages_count_tokens_reports_effective_request_model_context(client, monkeypatch):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(server_mod, "MODEL", "gpt-5.5")
    monkeypatch.setattr(
        server_mod,
        "CODEX_CONFIG",
        CodexConfig(codex_home="/tmp/codex", config_path="/tmp/codex/config.toml"),
    )

    known = client.post(
        "/v1/messages/count_tokens",
        json={
            "model": "gpt-5.6-sol",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    fallback = client.post(
        "/v1/messages/count_tokens",
        json={
            "model": "claude-sonnet-4-6",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert known.status_code == 200
    assert known.json()["context_window"] == 258_400
    assert known.json()["auto_compact_token_limit"] == 244_800
    assert fallback.status_code == 200
    assert fallback.json()["context_window"] == 258_400
    assert fallback.json()["auto_compact_token_limit"] == 244_800


def test_messages_compact_accepts_anthropic_body(
    client,
    monkeypatch,
    model_catalog_snapshot,
):
    import codex_as_api.server as server_mod

    class DummyProvider:
        model = "gpt-5.6-sol"

        def resolve_model(self, *_args, **_kwargs):
            return model_catalog_snapshot, model_catalog_snapshot.model(self.model)

        def compact_messages(
            self,
            messages,
            *,
            model=None,
            tools=None,
            reasoning_effort=None,
            responses_lite=None,
            **_kwargs,
        ):
            assert model == self.model
            assert reasoning_effort == "high"
            assert responses_lite is False
            assert [m.content for m in messages] == ["sys", "hello"]
            assert [tool.name for tool in tools] == ["lookup"]
            return "checkpoint"

    monkeypatch.setattr(server_mod, "_provider", DummyProvider())
    resp = client.post(
        "/v1/messages/compact",
        json={
            "model": "claude-sonnet-4-5",
            "max_tokens": 2048,
            "system": "sys",
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "responses_lite": False,
            "tools": [
                {
                    "name": "lookup",
                    "description": "Lookup",
                    "input_schema": {"type": "object"},
                }
            ],
            "tool_choice": {
                "type": "auto",
                "disable_parallel_tool_use": True,
            },
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert resp.status_code == 200
    assert resp.json() == {"checkpoint": "checkpoint"}


def test_messages_compact_accepts_enabled_parallel_tool_use(
    client,
    recording_backend: RecordingBackend,
    monkeypatch,
):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(server_mod, "MODEL", "gpt-5.5")
    response = client.post(
        "/v1/messages/compact",
        json={
            "model": "claude-sonnet-4-6",
            "system": "system",
            "messages": [{"role": "user", "content": "hello"}],
            "tool_choice": {
                "type": "auto",
                "disable_parallel_tool_use": False,
            },
        },
    )

    assert response.status_code == 200
    assert isinstance(response.json()["checkpoint"], str)
    assert "compact-checkpoint" in response.json()["checkpoint"]


def test_messages_count_tokens_accepts_stop_sequences_and_sampling_controls(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/messages/count_tokens",
        json={
            "model": "claude-sonnet-4-6",
            "messages": [{"role": "user", "content": "hello"}],
            "stop_sequences": ["stop"],
            "temperature": 0.2,
            "top_p": 0.9,
            "top_k": 10,
        },
    )

    assert response.status_code == 200
    assert response.json()["input_tokens"] > 0
    assert recording_backend.requests.empty()


@pytest.mark.parametrize(
    "unsupported",
    [
        {"subagent": "ignored-agent"},
        {"memgen_request": False},
    ],
)
def test_messages_compact_rejects_nonforwarded_controls_before_upstream(
    client,
    recording_backend: RecordingBackend,
    unsupported,
):
    response = client.post(
        "/v1/messages/compact",
        json={
            "model": "gpt-5.5",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "hello"}],
            **unsupported,
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


def test_messages_compact_routes_known_gpt_model_to_backend(
    client,
    recording_backend: RecordingBackend,
    monkeypatch,
):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(server_mod, "MODEL", "gpt-5.5")
    response = client.post(
        "/v1/messages/compact",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "system": "system",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 200, response.text
    recorded = recording_backend.requests.get(timeout=1)
    assert recorded["path"] == "/responses/compact"
    assert recorded["body"]["model"] == "gpt-5.6-sol"


def test_messages_compact_derives_claude_session_cache_key_and_respects_explicit_key(
    client,
    recording_backend: RecordingBackend,
):
    derived_response = client.post(
        "/v1/messages/compact",
        headers={"x-claude-code-session-id": "session-compact-1"},
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "system": "system",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert derived_response.status_code == 200, derived_response.text
    derived_recorded = recording_backend.requests.get(timeout=1)
    expected_key = hashlib.sha256(
        b"codex-as-api:claude-code-session:session-compact-1"
    ).hexdigest()
    assert derived_recorded["path"] == "/responses/compact"
    assert derived_recorded["body"]["prompt_cache_key"] == expected_key
    assert derived_recorded["headers"]["session-id"] == expected_key
    assert derived_recorded["headers"]["thread-id"] == expected_key
    assert derived_recorded["headers"]["x-client-request-id"] == expected_key

    explicit_response = client.post(
        "/v1/messages/compact",
        headers={"x-claude-code-session-id": "session-compact-1"},
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "system": "system",
            "prompt_cache_key": "explicit-compact-key",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert explicit_response.status_code == 200, explicit_response.text
    explicit_recorded = recording_backend.requests.get(timeout=1)
    assert explicit_recorded["body"]["prompt_cache_key"] == "explicit-compact-key"
    assert explicit_recorded["headers"]["session-id"] == "explicit-compact-key"
    assert explicit_recorded["headers"]["thread-id"] == "explicit-compact-key"
    assert explicit_recorded["headers"]["x-client-request-id"] == "explicit-compact-key"

    blank_session = client.post(
        "/v1/messages/compact",
        headers={"x-claude-code-session-id": "   "},
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert blank_session.status_code == 400
    assert recording_backend.requests.empty()


def test_messages_compact_maps_fast_mode_and_rejects_invalid_speed(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/messages/compact",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "hello"}],
            "speed": "fast",
        },
    )

    assert response.status_code == 200, response.text
    recorded = recording_backend.requests.get(timeout=1)
    assert recorded["body"]["service_tier"] == "priority"

    invalid = client.post(
        "/v1/messages/compact",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "hello"}],
            "speed": "warp",
        },
    )
    assert invalid.status_code == 400
    assert invalid.json()["type"] == "error"
    assert invalid.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


def test_messages_compact_wires_output_config_format_to_codex_text(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/messages/compact",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "history"}],
            "output_config": {"format": {"type": "json_object"}},
        },
    )

    assert response.status_code == 200, response.text
    recorded = recording_backend.requests.get(timeout=1)
    assert recorded["path"] == "/responses/compact"
    assert recorded["body"]["text"]["format"] == {"type": "json_object"}

    conflict = client.post(
        "/v1/messages/compact",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "history"}],
            "output_config": {"format": {"type": "json_object"}},
            "text": {"format": {"type": "json_schema", "schema": {"type": "object"}}},
        },
    )
    assert conflict.status_code == 400
    assert recording_backend.requests.empty()


@pytest.mark.parametrize(
    "unsupported",
    [
        {"output_config": {"task_budget": {"type": "tokens", "total": 20_000}}},
        {"tools": [{"name": "lookup", "input_schema": {}, "strict": "true"}]},
        {
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "image", "source": {"type": "url", "url": ""}}],
                }
            ]
        },
    ],
)
def test_messages_compact_rejects_unrepresentable_adapter_fields_before_upstream(
    client,
    recording_backend: RecordingBackend,
    unsupported,
):
    response = client.post(
        "/v1/messages/compact",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "hello"}],
            **unsupported,
        },
    )

    assert response.status_code == 400
    assert response.json()["type"] == "error"
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


def test_compact_resolves_known_previous_response_to_full_input(
    client,
    recording_backend: RecordingBackend,
    monkeypatch,
):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(server_mod, "MODEL", "gpt-5.6-sol")
    first = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "first"},
            ],
            "responses_lite": False,
        },
    )
    assert first.status_code == 200
    first_request = recording_backend.requests.get(timeout=1)["body"]
    response = client.post(
        "/v1/compact",
        json={
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "hello"},
            ],
            "reasoning_effort": "max",
            "previous_response_id": first.json()["response_id"],
            "prompt_cache_key": "session-1",
            "service_tier": "fast",
            "verbosity": "high",
            "responses_lite": False,
        },
    )

    assert response.status_code == 200
    recorded = recording_backend.requests.get(timeout=1)
    assert recorded["path"] == "/responses/compact"
    assert "previous_response_id" not in recorded["body"]
    assert recorded["body"]["prompt_cache_key"] == "session-1"
    assert "prompt_cache_options" not in recorded["body"]
    assert recorded["body"]["service_tier"] == "priority"
    assert recorded["body"]["text"]["verbosity"] == "high"
    assert recorded["body"]["reasoning"] == {"effort": "max", "summary": "auto"}
    assert "include" not in recorded["body"]
    assert recorded["body"]["input"] == [
        *first_request["input"],
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "backend-ok"}],
        },
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "hello"}],
        },
    ]


def test_inspect_preserves_original_detail_in_classic_and_rejects_lite_loss(
    client,
    recording_backend: RecordingBackend,
    monkeypatch,
):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(server_mod, "MODEL", "gpt-5.6-sol")
    base = {
        "prompt": "inspect",
        "images": [
            {
                "image_url": "data:image/png;base64,AAAA",
                "detail": "original",
            }
        ],
    }
    classic = client.post("/v1/inspect", json={**base, "responses_lite": False})
    lite = client.post("/v1/inspect", json={**base, "responses_lite": True})

    assert classic.status_code == 200
    assert lite.status_code == 400
    assert lite.json()["error"]["type"] == "invalid_request_error"
    classic_request = recording_backend.requests.get(timeout=1)
    assert classic_request["body"]["input"][0]["content"][1]["detail"] == "original"
    assert recording_backend.requests.empty()


def test_messages_compact_uses_anthropic_content_block_conversion_without_system(
    client,
    monkeypatch,
    model_catalog_snapshot,
):
    import codex_as_api.server as server_mod

    class DummyProvider:
        model = "gpt-5.6-sol"

        def resolve_model(self, *_args, **_kwargs):
            return model_catalog_snapshot, model_catalog_snapshot.model(self.model)

        def compact_messages(self, messages, **kwargs):
            assert kwargs["model"] == self.model
            assert len(messages) == 1
            assert messages[0].content == "hello"
            assert messages[0].images == ("data:image/png;base64,AAAA",)
            return "checkpoint"

    monkeypatch.setattr(server_mod, "_provider", DummyProvider())
    response = client.post(
        "/v1/messages/compact",
        json={
            "model": "claude-sonnet-4-5",
            "max_tokens": 1024,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hello"},
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
                        },
                    ],
                }
            ],
        },
    )

    assert response.status_code == 200
    assert response.json() == {"checkpoint": "checkpoint"}


def test_anthropic_messages_uses_backend_model_and_client_model_in_response(
    client,
    recording_backend: RecordingBackend,
):
    resp = client.post(
        "/v1/messages",
        json={
            "model": "claude-sonnet-4-5",
            "max_tokens": 1024,
            "system": "system",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert resp.status_code == 200
    assert resp.json()["model"] == "claude-sonnet-4-5"
    assert recording_backend.requests.get(timeout=1)["body"]["model"] == "gpt-5.6-sol"


def test_anthropic_messages_forwards_openai_transport_controls(
    client,
    recording_backend: RecordingBackend,
):
    base = {
        "model": "gpt-5.5",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": "hello"}],
    }
    body_response = client.post(
        "/v1/messages",
        json={**base, "subagent": "agent-1", "memgen_request": False},
    )
    header_response = client.post(
        "/v1/messages",
        json=base,
        headers={
            "x-openai-subagent": "agent-2",
            "x-openai-memgen-request": "true",
        },
    )

    assert body_response.status_code == 200
    assert header_response.status_code == 200
    body_request = recording_backend.requests.get(timeout=1)
    header_request = recording_backend.requests.get(timeout=1)
    assert body_request["headers"]["x-openai-subagent"] == "agent-1"
    assert body_request["headers"]["x-openai-memgen-request"] == "false"
    assert header_request["headers"]["x-openai-subagent"] == "agent-2"
    assert header_request["headers"]["x-openai-memgen-request"] == "true"


@pytest.mark.parametrize(
    ("body", "headers"),
    [
        ({"subagent": "bad value"}, {}),
        ({"subagent": "body-agent"}, {"x-openai-subagent": "header-agent"}),
        ({"memgen_request": "true"}, {}),
        ({"memgen_request": True}, {"x-openai-memgen-request": "false"}),
        ({}, {"x-openai-memgen-request": "TRUE"}),
    ],
)
def test_anthropic_messages_rejects_invalid_transport_controls(client, body, headers):
    response = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.5",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "hello"}],
            **body,
        },
        headers=headers,
    )
    assert response.status_code == 400


def test_anthropic_messages_forwards_function_strict_and_empty_description(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.5",
            "max_tokens": 1024,
            "system": "system",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [
                {
                    "name": "lookup",
                    "description": "",
                    "input_schema": {"type": "object"},
                    "strict": True,
                    "eager_input_streaming": None,
                }
            ],
        },
    )

    assert response.status_code == 200, response.text
    assert recording_backend.requests.get(timeout=1)["body"]["tools"] == [
        {
            "type": "function",
            "name": "lookup",
            "description": "",
            "parameters": {"type": "object"},
            "strict": True,
        }
    ]


@pytest.mark.parametrize(
    ("disable_parallel_tool_use", "expected_parallel_tool_calls"),
    [(True, False), (False, True)],
)
def test_anthropic_tool_choice_maps_parallel_control_to_provider(
    client,
    recording_backend: RecordingBackend,
    disable_parallel_tool_use,
    expected_parallel_tool_calls,
):
    response = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.5",
            "max_tokens": 1024,
            "system": "system",
            "messages": [{"role": "user", "content": "hello"}],
            "tool_choice": {
                "type": "auto",
                "disable_parallel_tool_use": disable_parallel_tool_use,
            },
        },
    )

    assert response.status_code == 200, response.text
    request_body = recording_backend.requests.get(timeout=1)["body"]
    assert request_body["parallel_tool_calls"] is expected_parallel_tool_calls


def test_anthropic_parallel_tool_choice_rejects_lite_before_upstream(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "system": "system",
            "messages": [{"role": "user", "content": "hello"}],
            "tool_choice": {
                "type": "auto",
                "disable_parallel_tool_use": False,
            },
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


def test_anthropic_messages_uses_session_cache_affinity_without_codex_metadata(
    client,
    recording_backend: RecordingBackend,
    monkeypatch,
):
    monkeypatch.setenv("CODEX_AS_API_CODEX_METADATA", "on")
    payload = {
        "model": "gpt-5.6-sol",
        "max_tokens": 1024,
        "system": "system",
        "messages": [{"role": "user", "content": "hello"}],
    }
    session_id = "claude-session-123"
    other_session_id = "claude-session-456"
    expected = hashlib.sha256(f"codex-as-api:claude-code-session:{session_id}".encode()).hexdigest()
    other_expected = hashlib.sha256(f"codex-as-api:claude-code-session:{other_session_id}".encode()).hexdigest()

    first = client.post(
        "/v1/messages",
        headers={"x-claude-code-session-id": session_id},
        json=payload,
    )
    second = client.post(
        "/v1/messages",
        headers={"x-claude-code-session-id": session_id},
        json=payload,
    )
    third = client.post(
        "/v1/messages",
        headers={"x-claude-code-session-id": other_session_id},
        json=payload,
    )
    explicit = client.post(
        "/v1/messages",
        headers={"x-claude-code-session-id": session_id},
        json={**payload, "prompt_cache_key": "explicit-cache-key"},
    )

    assert first.status_code == second.status_code == third.status_code == explicit.status_code == 200
    first_outbound = recording_backend.requests.get(timeout=1)["body"]
    second_outbound = recording_backend.requests.get(timeout=1)["body"]
    third_outbound = recording_backend.requests.get(timeout=1)["body"]
    explicit_outbound = recording_backend.requests.get(timeout=1)["body"]
    assert first_outbound["prompt_cache_key"] == expected
    assert second_outbound["prompt_cache_key"] == expected
    assert third_outbound["prompt_cache_key"] == other_expected
    assert explicit_outbound["prompt_cache_key"] == "explicit-cache-key"
    assert "client_metadata" not in first_outbound
    assert "client_metadata" not in second_outbound
    assert "client_metadata" not in third_outbound
    assert "client_metadata" not in explicit_outbound
    assert "response_id" not in first.json()
    assert "response_id" not in second.json()
    assert "response_id" not in third.json()
    assert "response_id" not in explicit.json()


def test_anthropic_messages_without_session_accepts_max_tokens_and_omits_implicit_cache_key(
    client,
    recording_backend: RecordingBackend,
):
    from fastapi.testclient import TestClient

    with TestClient(client.app, raise_server_exceptions=False) as no_session_client:
        response = no_session_client.post(
            "/v1/messages",
            json={
                "model": "gpt-5.6-sol",
                "max_tokens": 1024,
                "system": "system",
                "messages": [{"role": "user", "content": "hello"}],
                "previous_response_id": None,
            },
        )

    assert response.status_code == 200, response.text
    outbound = recording_backend.requests.get(timeout=1)["body"]
    assert "prompt_cache_key" not in outbound


@pytest.mark.parametrize(
    ("route", "payload"),
    [
        (
            "/v1/messages",
            {
                "model": "gpt-5.6-sol",
                "max_tokens": 1024,
                "cache_control": {"type": "ephemeral"},
                "messages": [{"role": "user", "content": "hello"}],
            },
        ),
        (
            "/v1/messages/count_tokens",
            {
                "model": "gpt-5.6-sol",
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": "hello"}],
            },
        ),
        (
            "/v1/messages/count_tokens",
            {
                "model": "gpt-5.6-sol",
                "cache_control": {"type": "ephemeral"},
                "messages": [{"role": "user", "content": "hello"}],
            },
        ),
        (
            "/v1/messages/compact",
            {
                "model": "gpt-5.6-sol",
                "max_tokens": 1024,
                "cache_control": {"type": "ephemeral"},
                "messages": [{"role": "user", "content": "hello"}],
            },
        ),
    ],
)
def test_anthropic_noop_compatibility_fields_work_without_claude_code_session(
    client,
    recording_backend: RecordingBackend,
    route,
    payload,
):
    from fastapi.testclient import TestClient

    with TestClient(client.app, raise_server_exceptions=False) as no_session_client:
        response = no_session_client.post(route, json=payload)

    assert response.status_code == 200, response.text
    if route != "/v1/messages/count_tokens":
        outbound = recording_backend.requests.get(timeout=1)["body"]
        assert not _has_nested_key(outbound, "cache_control")
        assert "prompt_cache_key" not in outbound


@pytest.mark.parametrize("route", ["/v1/messages", "/v1/messages/count_tokens", "/v1/messages/compact"])
def test_anthropic_routes_strictly_resolve_claude_code_session_header(
    client,
    recording_backend: RecordingBackend,
    route,
):
    from fastapi.testclient import TestClient

    payload = {
        "model": "gpt-5.6-sol",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": "hello"}],
    }
    with TestClient(client.app, raise_server_exceptions=False) as no_session_client:
        blank = no_session_client.post(
            route,
            headers={"x-claude-code-session-id": " "},
            json=payload,
        )
        duplicate = no_session_client.post(
            route,
            headers=[
                ("x-claude-code-session-id", "session-a"),
                ("x-claude-code-session-id", "session-b"),
            ],
            json=payload,
        )

    assert blank.status_code == 400
    assert duplicate.status_code == 400
    assert recording_backend.catalog_requests.empty()
    assert recording_backend.requests.empty()


def test_anthropic_messages_accepts_and_strips_ephemeral_cache_control_hints(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "responses_lite": False,
            "cache_control": {"type": "ephemeral"},
            "system": [
                {
                    "type": "text",
                    "text": "system",
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            ],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "hello",
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                }
            ],
            "tools": [
                {
                    "name": "lookup",
                    "description": "Lookup",
                    "input_schema": {"type": "object"},
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            ],
        },
    )

    assert response.status_code == 200, response.text
    outbound = recording_backend.requests.get(timeout=1)["body"]
    assert not _has_nested_key(outbound, "cache_control")
    assert outbound["instructions"] == "system"
    assert outbound["input"][0]["content"][0]["text"] == "hello"
    assert outbound["tools"][0]["name"] == "lookup"


def test_anthropic_messages_rejects_message_level_cache_control(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "messages": [
                {
                    "role": "user",
                    "content": "hello",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    )

    assert response.status_code == 400
    assert recording_backend.requests.empty()


@pytest.mark.parametrize(
    "cache_control_payload",
    [
        {"cache_control": "ephemeral"},
        {"cache_control": {"type": "persistent"}},
        {"cache_control": {"type": "ephemeral", "ttl": None}},
        {
            "system": [
                {
                    "type": "text",
                    "text": "system",
                    "cache_control": {"type": "ephemeral", "ttl": "24h"},
                }
            ]
        },
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "hello",
                            "cache_control": {"type": "ephemeral", "extra": True},
                        }
                    ],
                }
            ]
        },
        {
            "tools": [
                {
                    "name": "lookup",
                    "input_schema": {"type": "object"},
                    "cache_control": {"type": "ephemeral", "ttl": []},
                }
            ]
        },
    ],
)
def test_anthropic_messages_rejects_malformed_cache_control_before_upstream(
    client,
    recording_backend: RecordingBackend,
    cache_control_payload,
):
    payload = {
        "model": "gpt-5.6-sol",
        "max_tokens": 1024,
        "system": "system",
        "messages": [{"role": "user", "content": "hello"}],
        **cache_control_payload,
    }
    response = client.post("/v1/messages", json=payload)

    assert response.status_code == 400
    assert response.json()["type"] == "error"
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


def test_anthropic_messages_rejects_non_null_previous_response_id_before_upstream(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "system": "system",
            "messages": [{"role": "user", "content": "hello"}],
            "previous_response_id": "resp-prior",
        },
    )

    assert response.status_code == 400
    assert response.json()["type"] == "error"
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


def test_anthropic_latest_claude_code_shape_routes_known_gpt_effort_and_fast_mode(
    client,
    recording_backend: RecordingBackend,
    monkeypatch,
):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(server_mod, "MODEL", "gpt-5.5")
    response = client.post(
        "/v1/messages?beta=true",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 64_000,
            "stream": False,
            "system": [{"type": "text", "text": "system"}],
            "messages": [{"role": "user", "content": "hello"}],
            "thinking": {"type": "adaptive", "display": "omitted"},
            "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
            "output_config": {"effort": "max"},
            "speed": "fast",
        },
    )

    assert response.status_code == 200
    assert response.json()["model"] == "gpt-5.6-sol"
    outbound = recording_backend.requests.get(timeout=1)["body"]
    assert outbound["model"] == "gpt-5.6-sol"
    assert outbound["reasoning"]["effort"] == "max"
    assert outbound["reasoning"]["summary"] == "none"
    assert outbound["service_tier"] == "priority"
    assert "output_config" not in outbound
    assert "context_management" not in outbound
    assert "speed" not in outbound


def test_anthropic_disabled_thinking_falls_back_to_lowest_catalog_effort_while_explicit_effort_stays_strict(
    client,
    recording_backend: RecordingBackend,
    monkeypatch,
):
    monkeypatch.setenv(RESPONSES_LITE_ENV, "off")
    response = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "stream": False,
            "system": "system",
            "messages": [{"role": "user", "content": "look up docs"}],
            "tools": [{"name": "lookup", "input_schema": {"type": "object"}}],
            "thinking": {"type": "disabled"},
            "output_config": {"effort": "high"},
        },
    )

    assert response.status_code == 200, response.text
    outbound = recording_backend.requests.get(timeout=1)["body"]
    assert outbound["reasoning"] == {"effort": "low", "summary": "none"}

    compact_resp = client.post(
        "/v1/messages/compact",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "look up docs"}],
            "thinking": {"type": "disabled"},
        },
    )
    assert compact_resp.status_code == 200, compact_resp.text
    compact_outbound = recording_backend.requests.get(timeout=1)["body"]
    assert compact_outbound["reasoning"]["effort"] == "low"
    assert compact_outbound["reasoning"]["summary"] == "none"

    for explicit_payload in (
        {"reasoning_effort": "none"},
        {"reasoning": {"effort": "none"}},
        {"thinking": {"type": "disabled"}, "reasoning_effort": "none"},
        {"thinking": {"type": "disabled"}, "reasoning": {"effort": "none"}},
    ):
        explicit_resp = client.post(
            "/v1/messages",
            json={
                "model": "gpt-5.6-sol",
                "max_tokens": 1024,
                "system": "system",
                "messages": [{"role": "user", "content": "look up docs"}],
                **explicit_payload,
            },
        )
        assert explicit_resp.status_code == 400
        assert explicit_resp.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


def test_anthropic_output_config_format_reaches_codex_text_format(
    client,
    recording_backend: RecordingBackend,
):
    response = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "system": "Return structured output.",
            "messages": [{"role": "user", "content": "return json"}],
            "output_config": {"format": {"type": "json_object"}},
        },
    )

    assert response.status_code == 200, response.text
    outbound = recording_backend.requests.get(timeout=1)["body"]
    assert outbound["text"]["format"] == {"type": "json_object"}


def test_anthropic_stream_does_not_block_concurrent_claude_code_requests(
    monkeypatch,
    model_catalog_snapshot,
):
    from fastapi.testclient import TestClient

    import codex_as_api.server as server_mod

    provider_waiting = threading.Event()
    release_provider = threading.Event()

    class GatedProvider:
        model = "gpt-5.6-sol"
        catalog_ttl = 300

        def get_model_catalog(self):
            return model_catalog_snapshot

        def resolve_model(self, *_args, **_kwargs):
            return model_catalog_snapshot, model_catalog_snapshot.model(self.model)

        def preflight_chat(self, messages, **kwargs):
            del messages, kwargs
            return SimpleNamespace(
                snapshot=model_catalog_snapshot,
                capability=model_catalog_snapshot.model(self.model),
                payload={},
                replay_input=(),
            )

        def chat_stream(self, messages, **kwargs):
            del messages, kwargs
            yield {"type": "content", "text": "early"}
            provider_waiting.set()
            if not release_provider.wait(timeout=5):
                raise AssertionError("test did not release the provider stream")
            yield {
                "type": "finish",
                "finish_reason": "stop",
                "usage": {
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "total_tokens": 2,
                },
            }

    monkeypatch.setattr(server_mod, "_provider", GatedProvider())
    stream_result: dict[str, Any] = {}
    health_result: dict[str, Any] = {}

    with TestClient(
        server_mod.app,
        raise_server_exceptions=False,
        headers={"x-claude-code-session-id": "test-claude-code-session"},
    ) as concurrent_client:

        def request_stream() -> None:
            stream_result["response"] = concurrent_client.post(
                "/v1/messages",
                json={
                    "model": "claude-fable-5",
                    "max_tokens": 1024,
                    "stream": True,
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )

        def request_health() -> None:
            health_result["response"] = concurrent_client.get("/health")

        stream_thread = threading.Thread(target=request_stream)
        stream_thread.start()
        assert provider_waiting.wait(timeout=2)

        health_thread = threading.Thread(target=request_health)
        health_thread.start()
        try:
            health_thread.join(timeout=2)
            assert "response" in health_result, "the provider stream did not permit a concurrent health response"
            assert health_result["response"].status_code == 200
        finally:
            release_provider.set()

        stream_thread.join(timeout=5)
        health_thread.join(timeout=5)
        assert "response" in stream_result

    response = stream_result["response"]
    assert response.status_code == 200
    events = []
    for block in response.text.split("\n\n"):
        data_lines = [line.removeprefix("data: ") for line in block.splitlines() if line.startswith("data: ")]
        if data_lines:
            events.append(json.loads(data_lines[0]))
    assert [event["type"] for event in events] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert events[2]["delta"] == {"type": "text_delta", "text": "early"}


def test_anthropic_builtin_claude_model_uses_explicit_configured_backend_or_catalog_default(
    client,
    recording_backend: RecordingBackend,
):
    import codex_as_api.server as server_mod

    server_mod._provider.model = "gpt-5.5"
    response = client.post(
        "/v1/messages",
        json={
            "model": "claude-fable-5",
            "max_tokens": 1024,
            "system": "system",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["model"] == "claude-fable-5"
    assert recording_backend.requests.get(timeout=1)["body"]["model"] == "gpt-5.5"

    server_mod._provider.model = None
    unconfigured_messages = client.post(
        "/v1/messages",
        json={
            "model": "claude-fable-5",
            "max_tokens": 1024,
            "system": "system",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert unconfigured_messages.status_code == 200, unconfigured_messages.text
    assert unconfigured_messages.json()["model"] == "claude-fable-5"
    assert recording_backend.requests.get(timeout=1)["body"]["model"] == "gpt-5.6-sol"

    unconfigured_count = client.post(
        "/v1/messages/count_tokens",
        json={
            "model": "claude-fable-5",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert unconfigured_count.status_code == 200, unconfigured_count.text
    assert unconfigured_count.json()["context_window"] == 258_400

    unconfigured_compact = client.post(
        "/v1/messages/compact",
        json={
            "model": "claude-fable-5",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert unconfigured_compact.status_code == 200, unconfigured_compact.text
    assert recording_backend.requests.get(timeout=1)["body"]["model"] == "gpt-5.6-sol"


@pytest.mark.parametrize("route", ["/v1/messages", "/v1/messages/count_tokens", "/v1/messages/compact"])
def test_anthropic_routes_accept_metadata_and_beta_tool_flags_and_reject_invalid_values(
    client,
    recording_backend: RecordingBackend,
    route,
):
    valid = client.post(
        route,
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "metadata": {"user_id": "claude-code-user"},
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "prior thought", "signature": "sig-1"},
                        {"type": "redacted_thinking", "data": "redacted"},
                        {"type": "text", "text": "prior answer"},
                    ],
                },
                {"role": "user", "content": "hello"},
            ],
            "tools": [
                {
                    "name": "lookup",
                    "input_schema": {"type": "object"},
                    "eager_input_streaming": True,
                    "defer_loading": False,
                }
            ],
        },
    )
    assert valid.status_code == 200, valid.text
    if route != "/v1/messages/count_tokens":
        outbound = recording_backend.requests.get(timeout=1)["body"]
        assert "metadata" not in outbound
        assert not _has_nested_key(outbound, "eager_input_streaming")
        assert not _has_nested_key(outbound, "defer_loading")

    for invalid_patch in (
        {"metadata": {"user_id": 123}},
        {"metadata": {"extra": 123}},
        {"tools": [{"name": "lookup", "input_schema": {"type": "object"}, "defer_loading": True}]},
        {"tools": [{"name": "lookup", "input_schema": {"type": "object"}, "eager_input_streaming": "true"}]},
    ):
        invalid = client.post(
            route,
            json={
                "model": "gpt-5.6-sol",
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": "hello"}],
                **invalid_patch,
            },
        )
        assert invalid.status_code == 400
    assert recording_backend.requests.empty()


def test_anthropic_messages_thinking_display_summarized_vs_omitted_and_replay(
    client,
    monkeypatch,
):
    import codex_as_api.server as server_mod

    captured_summaries: list[str | None] = []

    def fake_sse(_path, payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        captured_summaries.append(payload.get("reasoning", {}).get("summary"))
        yield {"type": "response.reasoning_summary_text.delta", "delta": "step 1", "summary_index": 0}
        yield {
            "type": "response.output_item.done",
            "item": {
                "type": "reasoning",
                "id": "reasoning-thinking",
                "summary": [{"type": "summary_text", "text": "step 1"}],
            },
        }
        yield {
            "type": "response.output_item.done",
            "item": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "final answer"}],
            },
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp-thinking",
                "output": [],
                "usage": {
                    "input_tokens": 4,
                    "output_tokens": 3,
                    "total_tokens": 7,
                    "input_tokens_details": {"cached_tokens": 0},
                },
            },
        }

    monkeypatch.setattr(server_mod._provider, "_post_sse", fake_sse)

    summarized = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 2048,
            "thinking": {"type": "enabled", "budget_tokens": 1024, "display": "summarized"},
            "messages": [{"role": "user", "content": "solve"}],
        },
    )
    assert summarized.status_code == 200, summarized.text
    summarized_body = summarized.json()
    assert summarized_body["content"] == [
        {"type": "thinking", "thinking": "step 1"},
        {"type": "text", "text": "final answer", "citations": None},
    ]
    assert summarized_body["codex_reasoning"] == "step 1"

    replayed = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 2048,
            "thinking": {"type": "adaptive", "display": "omitted"},
            "messages": [
                {"role": "user", "content": "solve"},
                {"role": "assistant", "content": summarized_body["content"]},
                {"role": "user", "content": "follow up"},
            ],
        },
    )
    assert replayed.status_code == 200, replayed.text
    replayed_body = replayed.json()
    assert replayed_body["content"] == [{"type": "text", "text": "final answer", "citations": None}]
    assert "codex_reasoning" not in replayed_body

    stream_summarized = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 2048,
            "stream": True,
            "thinking": {"type": "adaptive", "display": "summarized"},
            "messages": [{"role": "user", "content": "solve"}],
        },
    )
    assert stream_summarized.status_code == 200
    assert '"type": "thinking_delta"' in stream_summarized.text
    assert '"type": "codex_reasoning_delta"' in stream_summarized.text

    stream_omitted = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 2048,
            "stream": True,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "solve"}],
        },
    )
    assert stream_omitted.status_code == 200
    assert '"type": "thinking_delta"' not in stream_omitted.text
    assert '"type": "codex_reasoning_delta"' not in stream_omitted.text
    assert captured_summaries == ["auto", "none", "auto", "none"]


@pytest.mark.parametrize(
    "unsupported",
    [
        {
            "context_management": {
                "edits": [
                    {
                        "type": "clear_tool_uses_20250919",
                        "trigger": {"type": "input_tokens", "value": 30_000},
                    }
                ]
            }
        },
        {"output_config": {"task_budget": {"type": "tokens", "total": 20_000}}},
    ],
)
def test_anthropic_unrepresentable_latest_controls_fail_before_upstream(
    client,
    recording_backend: RecordingBackend,
    unsupported,
):
    response = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "hello"}],
            **unsupported,
        },
    )

    assert response.status_code == 400
    assert response.json()["type"] == "error"
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


@pytest.mark.parametrize("reasoning_effort", ["", 0, False])
def test_anthropic_messages_rejects_falsey_invalid_reasoning_effort_before_upstream(
    client,
    recording_backend: RecordingBackend,
    reasoning_effort,
):
    response = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning_effort": reasoning_effort,
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


@pytest.mark.parametrize("route", ["/v1/messages", "/v1/messages/count_tokens", "/v1/messages/compact"])
@pytest.mark.parametrize(
    "unsupported",
    [
        {"thinking": {"type": "disabled"}, "output_config": {"effort": []}},
        {"output_config": {"format": "json"}},
        {"output_config": {"format": {"type": "json_object", "extra": True}}},
        {
            "output_format": {"type": "json_object"},
            "output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}},
        },
        {
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "image", "source": {"type": "file", "file_id": "file-1"}}],
                }
            ]
        },
    ],
)
def test_anthropic_routes_reject_invalid_controls_and_unknown_image_sources(
    client,
    recording_backend: RecordingBackend,
    route,
    unsupported,
):
    response = client.post(
        route,
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "hello"}],
            **unsupported,
        },
    )

    assert response.status_code == 400
    assert recording_backend.requests.empty()


def test_anthropic_stream_preflight_returns_json_error_before_upstream_request(
    client,
    recording_backend: RecordingBackend,
    monkeypatch,
):
    import codex_as_api.server as server_mod

    monkeypatch.setattr(server_mod, "MODEL", "gpt-5.6-sol")
    response = client.post(
        "/v1/messages",
        json={
            "model": "claude-sonnet-4-5",
            "max_tokens": 1024,
            "stream": True,
            "system": "system",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"type": "web_search_20250305", "name": "web_search"}],
        },
    )

    assert response.status_code == 400
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": (
                "Responses Lite cannot execute hosted tools without a standalone runtime: "
                "web_search; set CODEX_AS_API_RESPONSES_LITE=off to use classic Responses"
            ),
        },
    }
    assert recording_backend.requests.empty()


def test_messages_images_retain_only_reasoning_provenance(client, recording_backend):
    import codex_as_api.server as server_mod

    provider = server_mod._provider
    store = provider._response_chains
    account = provider.get_model_catalog().account_id
    item = {"type": "reasoning", "id": "rs_1", "encrypted_content": "encrypted",
            "summary": [{"type": "summary_text", "text": "Inspect"}]}
    recording_backend.response_output.insert(0, item)
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "A" * (1024 * 1024)}}
    messages = [{"role": "user", "content": [image]}]
    body = {"model": "claude-sonnet-4-5", "max_tokens": 256, "messages": messages}
    first = client.post("/v1/messages", json=body)
    assert first.status_code == 200
    content = first.json()["content"]
    assert content[0]["signature"].startswith("codex-reasoning-v1:")
    recording_backend.requests.get_nowait()
    recording_backend.response_output.remove(item)
    messages.extend([{"role": "assistant", "content": content}, {"role": "user", "content": [image]}])
    second = client.post("/v1/messages", json={**body, "stream": True})
    assert "message_stop" in second.text
    assert item in recording_backend.requests.get_nowait()["body"]["input"]
    assert store._reasoning[account, "encrypted"].live_chains == 2
    for response_id in ("resp-local-1", "resp-local-2"):
        with pytest.raises(ChatGPTOAuthInvalidRequestError, match="unknown"):
            store.resolve(response_id, account_id=account)
    assert all(chain.history is None for chain in store._chains.values())
    assert store._history_bytes == 0


def test_anthropic_messages_two_turn_signed_reasoning_roundtrip_and_cross_model_filter(
    client,
    recording_backend: RecordingBackend,
    monkeypatch,
):
    import codex_as_api.server as server_mod
    from codex_as_api.reasoning_signature import (
        decode_reasoning_signature,
        encode_reasoning_signature,
    )

    monkeypatch.setattr(server_mod, "MODEL", "gpt-5.6-sol")

    orig_post_sse = server_mod._provider._post_sse

    def turn1_sse(path: str, payload: dict[str, Any], extra_headers: Any = None):
        recording_backend.requests.put({"path": path, "body": payload})
        del extra_headers
        yield {
            "type": "response.output_item.added",
            "item": {"type": "reasoning", "id": "rs_turn1", "summary": []},
        }
        yield {
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_turn1",
            "summary_index": 0,
            "delta": "Inspecting city weather.",
        }
        yield {
            "type": "response.output_item.done",
            "item": {
                "type": "reasoning",
                "id": "rs_turn1",
                "status": "completed",
                "encrypted_content": "enc_turn1_blob",
                "summary": [{"type": "summary_text", "text": "Inspecting city weather."}],
            },
        }
        yield {
            "type": "response.output_item.done",
            "item": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Calling weather tool."}],
            },
        }
        yield {
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "call_id": "call_weather_1",
                "name": "get_weather",
                "arguments": '{"city":"Seoul"}',
            },
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp-turn-1",
                "output": [],
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 6,
                    "total_tokens": 16,
                    "input_tokens_details": {"cached_tokens": 0},
                },
            },
        }

    monkeypatch.setattr(server_mod._provider, "_post_sse", turn1_sse)

    turn1 = client.post(
        "/v1/messages",
        json={
            "model": "claude-sonnet-4-5",
            "max_tokens": 4096,
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "tools": [
                {
                    "name": "get_weather",
                    "description": "Weather lookup",
                    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
                }
            ],
            "messages": [{"role": "user", "content": "Weather in Seoul?"}],
        },
    )
    assert turn1.status_code == 200
    turn1_body = turn1.json()
    assert turn1_body["model"] == "claude-sonnet-4-5"
    assert [block["type"] for block in turn1_body["content"]] == ["thinking", "text", "tool_use"]
    thinking_block = turn1_body["content"][0]
    assert thinking_block["thinking"] == "Inspecting city weather."
    assert thinking_block["signature"].startswith("codex-reasoning-v1:")
    assert decode_reasoning_signature(thinking_block["signature"]) == {
        "v": 1,
        "model": "gpt-5.6-sol",
        "item": {
            "type": "reasoning",
            "id": "rs_turn1",
            "encrypted_content": "enc_turn1_blob",
            "summary": [{"type": "summary_text", "text": "Inspecting city weather."}],
        },
    }
    _ = recording_backend.requests.get_nowait()

    monkeypatch.setattr(server_mod._provider, "_post_sse", orig_post_sse)

    other_model_sig = encode_reasoning_signature(
        model="gpt-5.5",
        item={
            "type": "reasoning",
            "id": "rs_other",
            "encrypted_content": "enc_other_blob",
            "summary": [{"type": "summary_text", "text": "Other model reasoning"}],
        },
    )

    turn2 = client.post(
        "/v1/messages",
        json={
            "model": "claude-sonnet-4-5",
            "max_tokens": 1024,
            "tools": [
                {
                    "name": "get_weather",
                    "description": "Weather lookup",
                    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
                }
            ],
            "messages": [
                {"role": "user", "content": "Weather in Seoul?"},
                {
                    "role": "assistant",
                    "content": [
                        thinking_block,
                        {"type": "thinking", "thinking": "Other", "signature": other_model_sig},
                        {"type": "thinking", "thinking": "Foreign", "signature": "sig-foreign"},
                        turn1_body["content"][1],
                        turn1_body["content"][2],
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_weather_1",
                            "content": '{"temp_c":20}',
                        }
                    ],
                },
            ],
        },
    )
    assert turn2.status_code == 200
    recorded_turn2 = recording_backend.requests.get_nowait()
    turn2_payload = recorded_turn2["body"]
    assert turn2_payload["store"] is False
    assert "previous_response_id" not in turn2_payload
    non_dev_items = [
        item
        for item in turn2_payload["input"]
        if not (item.get("role") == "developer" or item.get("type") == "additional_tools")
    ]
    assert [item["type"] for item in non_dev_items] == [
        "message",
        "reasoning",
        "message",
        "function_call",
        "function_call_output",
    ]
    assert non_dev_items[1] == {
        "type": "reasoning",
        "id": "rs_turn1",
        "encrypted_content": "enc_turn1_blob",
        "summary": [{"type": "summary_text", "text": "Inspecting city weather."}],
    }


@pytest.mark.parametrize("route", ["/v1/messages", "/v1/messages/count_tokens", "/v1/messages/compact"])
def test_anthropic_routes_reject_corrupted_recognized_reasoning_signature_with_400(
    client,
    recording_backend: RecordingBackend,
    route: str,
):
    response = client.post(
        route,
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "messages": [
                {"role": "user", "content": "hello"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "tampered",
                            "signature": "codex-reasoning-v1:not-valid-base64!",
                        },
                        {"type": "text", "text": "hi"},
                    ],
                },
                {"role": "user", "content": "follow up"},
            ],
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert recording_backend.requests.empty()


def test_openai_chat_completions_handles_reasoning_item_events_without_leaking_signatures(
    client,
    monkeypatch,
):
    import codex_as_api.server as server_mod

    def sse_with_reasoning(_path: str, _payload: dict[str, Any], extra_headers: Any = None):
        del extra_headers
        yield {
            "type": "response.output_item.done",
            "item": {
                "type": "reasoning",
                "id": "rs_oai",
                "encrypted_content": "enc_oai_blob",
                "summary": [{"type": "summary_text", "text": "Reasoning summary"}],
            },
        }
        yield {
            "type": "response.output_item.done",
            "item": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "OpenAI reply"}],
            },
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp-oai-1",
                "output": [],
                "usage": {
                    "input_tokens": 4,
                    "output_tokens": 3,
                    "total_tokens": 7,
                    "input_tokens_details": {"cached_tokens": 0},
                },
            },
        }

    monkeypatch.setattr(server_mod._provider, "_post_sse", sse_with_reasoning)

    non_stream = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert non_stream.status_code == 200
    non_stream_msg = non_stream.json()["choices"][0]["message"]
    assert non_stream_msg["content"] == "OpenAI reply"
    assert non_stream_msg["reasoning_content"] == "Reasoning summary"
    assert "codex-reasoning-v1:" not in json.dumps(non_stream.json())

    stream_resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.6-sol",
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert stream_resp.status_code == 200
    assert "OpenAI reply" in stream_resp.text
    assert "codex-reasoning-v1:" not in stream_resp.text


def test_anthropic_messages_with_thinking_disabled_replays_historical_signed_thinking_including_empty_thinking(
    client,
    recording_backend: RecordingBackend,
):
    from codex_as_api.reasoning_signature import encode_reasoning_signature

    sig_non_empty = encode_reasoning_signature(
        model="gpt-5.6-sol",
        item={
            "type": "reasoning",
            "id": "rs_hist_1",
            "encrypted_content": "enc_hist_1",
            "summary": [{"type": "summary_text", "text": "Earlier thinking summary."}],
        },
    )
    sig_empty = encode_reasoning_signature(
        model="gpt-5.6-sol",
        item={
            "type": "reasoning",
            "id": "rs_hist_2",
            "encrypted_content": "enc_hist_2",
            "summary": [],
        },
    )

    response = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 256,
            "thinking": {"type": "disabled"},
            "messages": [
                {"role": "user", "content": "Turn 1"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "Earlier thinking summary.",
                            "signature": sig_non_empty,
                        },
                        {
                            "type": "thinking",
                            "thinking": "",
                            "signature": sig_empty,
                        },
                        {"type": "text", "text": "Turn 1 response"},
                    ],
                },
                {"role": "user", "content": "Turn 2 with thinking disabled"},
            ],
        },
    )
    assert response.status_code == 200
    recorded = recording_backend.requests.get(timeout=1)
    assert recorded["path"] == "/responses"
    non_dev_items = [item for item in recorded["body"]["input"] if item.get("role") != "developer"]
    assert [item["type"] for item in non_dev_items] == [
        "message",
        "reasoning",
        "reasoning",
        "message",
        "message",
    ]
    assert non_dev_items[1] == {
        "type": "reasoning",
        "id": "rs_hist_1",
        "encrypted_content": "enc_hist_1",
        "summary": [{"type": "summary_text", "text": "Earlier thinking summary."}],
    }
    assert non_dev_items[2] == {
        "type": "reasoning",
        "id": "rs_hist_2",
        "encrypted_content": "enc_hist_2",
        "summary": [],
    }


def test_anthropic_messages_compact_replays_historical_signed_thinking_blocks(
    client,
    recording_backend: RecordingBackend,
):
    from codex_as_api.reasoning_signature import encode_reasoning_signature

    sig_1 = encode_reasoning_signature(
        model="gpt-5.6-sol",
        item={
            "type": "reasoning",
            "id": "rs_compact_1",
            "encrypted_content": "enc_compact_1",
            "summary": [{"type": "summary_text", "text": "Compact summary"}],
        },
    )
    sig_2 = encode_reasoning_signature(
        model="gpt-5.6-sol",
        item={
            "type": "reasoning",
            "id": "rs_compact_2",
            "encrypted_content": "enc_compact_2",
            "summary": [],
        },
    )

    response = client.post(
        "/v1/messages/compact",
        json={
            "model": "gpt-5.6-sol",
            "max_tokens": 256,
            "thinking": {"type": "disabled"},
            "messages": [
                {"role": "user", "content": "First user message"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Compact summary", "signature": sig_1},
                        {"type": "thinking", "thinking": "", "signature": sig_2},
                        {"type": "text", "text": "First assistant reply"},
                    ],
                },
                {"role": "user", "content": "Please compact"},
            ],
        },
    )
    assert response.status_code == 200
    recorded = recording_backend.requests.get(timeout=1)
    assert recorded["path"] == "/responses/compact"
    non_dev_items = [item for item in recorded["body"]["input"] if item.get("role") != "developer"]
    assert [item["type"] for item in non_dev_items] == [
        "message",
        "reasoning",
        "reasoning",
        "message",
        "message",
    ]
    assert non_dev_items[1] == {
        "type": "reasoning",
        "id": "rs_compact_1",
        "encrypted_content": "enc_compact_1",
        "summary": [{"type": "summary_text", "text": "Compact summary"}],
    }
    assert non_dev_items[2] == {
        "type": "reasoning",
        "id": "rs_compact_2",
        "encrypted_content": "enc_compact_2",
        "summary": [],
    }


def test_dynamic_npm_version_resolver_updates_models_query_user_agent_and_cold_failure_503(
    monkeypatch,
    auth_json_factory,
    recording_backend: RecordingBackend,
):
    from fastapi.testclient import TestClient

    import codex_as_api.server as server_mod
    from codex_as_api.codex_version import CodexVersionResolver

    active_version = "0.175.2"
    resolver = CodexVersionResolver(
        fetch=lambda _url, _timeout: json.dumps({"name": "@openai/codex", "version": active_version}).encode("utf-8"),
        ttl_seconds=3600.0,
    )
    provider = ChatGPTOAuthProvider(
        model="gpt-5.6-sol",
        base_url=recording_backend.base_url,
        auth_json_path=str(auth_json_factory()),
        timeout=2,
        version_resolver=resolver,
    )
    monkeypatch.setattr(server_mod, "_provider", provider)
    test_client = TestClient(
        server_mod.app,
        raise_server_exceptions=False,
        headers={"x-claude-code-session-id": "test-claude-code-session"},
    )

    chat_resp = test_client.post(
        "/v1/chat/completions",
        json={"model": "gpt-5.6-sol", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert chat_resp.status_code == 200
    catalog_req_1 = recording_backend.catalog_requests.get(timeout=1)
    responses_req_1 = recording_backend.requests.get(timeout=1)
    assert catalog_req_1["path"] == "/models?client_version=0.175.2"
    assert catalog_req_1["headers"]["user-agent"].startswith("codex_cli_rs/0.175.2 (")
    assert catalog_req_1["headers"]["user-agent"].endswith(f") codex-as-api/{__version__}")
    assert responses_req_1["headers"]["user-agent"].startswith("codex_cli_rs/0.175.2 (")

    active_version = "0.176.0"
    resolver.configure(
        fetch=lambda _url, _timeout: json.dumps({"name": "@openai/codex", "version": active_version}).encode("utf-8")
    )
    compact_resp = test_client.post(
        "/v1/compact",
        json={"model": "gpt-5.6-sol", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert compact_resp.status_code == 200
    catalog_req_2 = recording_backend.catalog_requests.get(timeout=1)
    compact_req_2 = recording_backend.requests.get(timeout=1)
    assert catalog_req_2["path"] == "/models?client_version=0.176.0"
    assert catalog_req_2["headers"]["user-agent"].startswith("codex_cli_rs/0.176.0 (")
    assert compact_req_2["headers"]["user-agent"].startswith("codex_cli_rs/0.176.0 (")

    cold_failing_resolver = CodexVersionResolver(
        fetch=lambda _url, _timeout: (_ for _ in ()).throw(OSError("npm down")),
        retry_backoff_seconds=0.1,
    )
    failing_provider = ChatGPTOAuthProvider(
        model="gpt-5.6-sol",
        base_url=recording_backend.base_url,
        auth_json_path=str(auth_json_factory()),
        timeout=2,
        version_resolver=cold_failing_resolver,
    )
    monkeypatch.setattr(server_mod, "_provider", failing_provider)

    for path, body in (
        (
            "/v1/chat/completions",
            {"model": "gpt-5.6-sol", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        ),
        (
            "/v1/messages",
            {"model": "gpt-5.6-sol", "max_tokens": 64, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        ),
    ):
        err_resp = test_client.post(path, json=body)
        assert err_resp.status_code == 503
        assert err_resp.headers["content-type"].startswith("application/json")


def test_native_responses_media_golden(client, recording_backend: RecordingBackend, model_catalog_document):
    golden = json.loads((Path(__file__).parent / "fixtures/native-responses-media.json").read_text())
    media = model_catalog_document["models"][0]
    media.update(input_modalities=["text", "image", "audio"], use_responses_lite=True, comp_hash="revision-A")
    catalog = client.get("/v1/models").json()["data"]
    model = next(entry for entry in catalog if entry["id"] == media["slug"])
    for key in ("input_modalities", "use_responses_lite", "comp_hash"):
        assert model[key] == media[key]

    base = {**golden["request"], "model": media["slug"]}
    result = golden["result"]
    message = {"type": "message", "role": "user", "content": [result["output"][2]]}
    unsupported = [{"model": "gpt-5.5", "input": [item]} for item in (result, message)]
    for patch in [*golden["rejected"], *unsupported]:
        response = client.post("/v1/responses", json={**base, **patch})
        assert response.status_code == 400, (patch, response.text)
        if "truncation" in patch:
            assert response.json()["error"]["message"] == (
                "truncation is not supported by the private Codex OAuth transport"
            )
    assert recording_backend.requests.empty()

    recording_backend.response_output[:] = golden["output"]
    full = golden["normalized"]
    for index, (hints, expected) in enumerate([
        (golden["hints"], golden["ignored"]),
        (golden["hints"], golden["ignored"]),
        (golden["accepted"], None),
        ({"max_output_tokens": 9007199254740991}, "max_output_tokens"),
        ({"prompt_cache_retention": "24h"}, "prompt_cache_retention"),
    ]):
        request = {**base, "stream": index == 1, **hints}
        if index == 0:
            del request["include"]
        elif index == 1:
            request["include"] = ["reasoning.encrypted_content"]
        response = client.post("/v1/responses", json=request)
        assert response.status_code == 200, response.text
        assert response.headers.get("x-codex-as-api-ignored-fields") == expected
        wire = recording_backend.requests.get(timeout=1)
        for key in ("session-id", "thread-id", "x-client-request-id"):
            assert wire["headers"][key] == golden["session_header"]
        assert LITE_HEADER_NAME not in wire["headers"]
        payload = wire["body"]
        assert payload["prompt_cache_key"] == base["prompt_cache_key"]
        assert payload["stream"] is True and payload["store"] is False
        assert payload["tools"][0]["strict"] is False and payload["tools"][1] == {"type": "web_search"}
        assert payload["include"] == golden["include"]
        assert {"max_output_tokens", "prompt_cache_retention", "client_metadata", "previous_response_id"}.isdisjoint(
            payload
        )
        assert payload["input"] == full
        if index == 0:
            output = response.json()["output"]
            assert output == golden["output"]
            full = [*full, *output, result, message]
            base["input"] = full
        elif index == 1:
            assert "event: response.completed" in response.text
        elif index == 2:
            assert response.json()["output"] == golden["output"]
            assert payload["tool_choice"] == {"type": "web_search"}
            assert "instructions" not in payload
    metadata = {"session_id": base["prompt_cache_key"], "thread_id": golden["thread_id"]}
    response = client.post("/v1/responses", json={**base, "client_metadata": metadata})
    assert response.status_code == 200, response.text
    wire = recording_backend.requests.get(timeout=1)
    assert wire["body"]["client_metadata"] == metadata
    assert wire["headers"]["session-id"] == golden["session_header"]
    assert wire["headers"]["thread-id"] == wire["headers"]["x-client-request-id"] == golden["thread_header"]
    response = client.post("/v1/responses", json={**base, **golden["unicode_session"]})
    assert response.status_code == 200, response.text
    wire = recording_backend.requests.get(timeout=1)
    assert wire["body"]["prompt_cache_key"] == golden["unicode_session"]["prompt_cache_key"]
    for key, value in golden["unicode_headers"].items():
        assert wire["headers"][key] == value
    assert set(golden["unicode_session"]["include"]) <= set(wire["body"]["include"])
    for choice in golden["function_choices"]:
        response = client.post("/v1/responses", json={**base, "tool_choice": choice})
        assert response.status_code == 200, response.text
        assert recording_backend.requests.get(timeout=1)["body"]["tool_choice"] == golden["function_choices"][0]
    assert recording_backend.requests.empty()


def test_native_response_chain_model_switch_matches_full_replay(client, recording_backend, model_catalog_document):
    case = json.loads((Path(__file__).parent / "fixtures/native-responses-media.json").read_text())["cross_model"]
    for model in model_catalog_document["models"]:
        model["comp_hash"] = "revision-A"
    recording_backend.response_output[:] = case["output"]
    first = client.post("/v1/responses", json={"model": case["source"], "input": "first"}).json()
    prefix = recording_backend.requests.get(timeout=1)["body"]["input"]
    assert first["output"] == case["output"]
    recording_backend.response_output.clear()
    for branch in ({"previous_response_id": first["id"], "input": []}, {"input": [*prefix, *first["output"]]}):
        response = client.post("/v1/responses", json={"model": case["target"], **branch})
        assert response.status_code == 200, response.text
        assert recording_backend.requests.get(timeout=1)["body"]["input"] == [*prefix, *case["expected"]]


def test_openai_responses_and_responses_compact_endpoints(
    client,
    recording_backend: RecordingBackend,
):
    non_stream = client.post(
        "/v1/responses",
        json={
            "model": "gpt-5.5",
            "instructions": "Be concise.",
            "input": "Hello native responses",
            "store": False,
            "user": "sdk-user-1",
            "tools": [
                {
                    "type": "function",
                    "name": "lookup_doc",
                    "description": "Look up documentation",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        },
    )
    assert non_stream.status_code == 200
    payload = non_stream.json()
    assert payload["object"] == "response"
    assert payload["output_text"] == "backend-ok"

    stream_resp = client.post(
        "/v1/responses",
        json={
            "model": "gpt-5.5",
            "input": [{"role": "user", "content": "Stream native responses"}],
            "stream": True,
        },
    )
    assert stream_resp.status_code == 200
    assert "event: response.completed" in stream_resp.text

    compact_resp = client.post(
        "/v1/responses/compact",
        json={
            "model": "gpt-5.5",
            "instructions": "Compact context",
            "input": [{"role": "user", "content": "Hello compact"}],
        },
    )
    assert compact_resp.status_code == 200
    assert compact_resp.json()["object"] == "response.compaction"
    assert isinstance(compact_resp.json()["output"], list)


def test_openai_responses_parity_headers_nulls_summary_and_stream_error(
    client,
    recording_backend: RecordingBackend,
    monkeypatch,
):
    while not recording_backend.requests.empty():
        recording_backend.requests.get_nowait()

    first = client.post(
        "/v1/responses",
        json={
            "model": "gpt-5.5",
            "input": "Turn 1",
            "instructions": None,
            "store": None,
            "truncation": None,
            "reasoning": {"summary": "concise"},
            "subagent": "planner",
            "memgen_request": True,
        },
    )
    assert first.status_code == 200, first.text
    first_id = first.json()["id"]
    req1 = recording_backend.requests.get(timeout=1)
    assert req1["headers"]["x-openai-subagent"] == "planner"
    assert req1["headers"]["x-openai-memgen-request"] == "true"
    assert req1["body"]["reasoning"]["summary"] == "concise"

    second = client.post(
        "/v1/responses",
        headers={"x-openai-subagent": "worker", "x-openai-memgen-request": "false"},
        json={
            "model": "gpt-5.5",
            "input": [],
            "previous_response_id": first_id,
            "stream": True,
            "truncation": "disabled",
            "tools": [{"type": "web_search_preview_2025_03_11"}],
        },
    )
    assert second.status_code == 200, second.text
    req2 = recording_backend.requests.get(timeout=1)
    assert req2["headers"]["x-openai-subagent"] == "worker"
    assert req2["headers"]["x-openai-memgen-request"] == "false"
    assert req2["body"]["tools"] == [{"type": "web_search"}]
    assert "truncation" not in req1["body"] and "truncation" not in req2["body"]

    compact = client.post(
        "/v1/responses/compact",
        json={
            "model": "gpt-5.5",
            "instructions": None,
            "input": [],
            "previous_response_id": first_id,
            "reasoning": {"summary": "detailed"},
        },
    )
    assert compact.status_code == 200, compact.text
    compact_req = recording_backend.requests.get(timeout=1)
    assert compact_req["body"]["reasoning"]["summary"] == "detailed"
    assert len(compact.json()["output"]) == 3

    meta_msg = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.5",
            "max_tokens": 64,
            "metadata": {"user_id": "u1", "trace_tag": "ok", "nullable_tag": None},
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert meta_msg.status_code == 200, meta_msg.text

    def failing_sse(_path: str, _payload: dict[str, object], extra_headers=None, catalog_key=None):
        del extra_headers, catalog_key
        yield {"type": "response.created", "response": {"id": "resp_fail", "status": "in_progress"}}
        raise RuntimeError("mid-stream boom")

    import codex_as_api.server as server_mod

    monkeypatch.setattr(server_mod._provider, "_post_sse", failing_sse)
    failed_stream = client.post(
        "/v1/responses",
        json={"model": "gpt-5.5", "input": "trigger error", "stream": True},
    )
    assert failed_stream.status_code == 200
    assert "event: error\n" in failed_stream.text
    assert '"type": "error"' in failed_stream.text
    assert "data: [DONE]" not in failed_stream.text


@pytest.mark.parametrize("body", [
    b'data: {"type":[]}\n\ndata: {"type":"response.completed","response":{"id":"ok"}}\n\n',
    b'data: {"type":{}}',
    'data:\u00a0{"type":"response.completed","response":{"id":"ok"}}'.encode(),
    'data:\ufeff{"type":"response.completed","response":{"id":"ok"}}'.encode(),
])
def test_responses_invalid_sse_returns_protocol_error(client, monkeypatch, body):
    assert client.get("/v1/models").status_code == 200
    upstream = io.BytesIO(body)
    upstream.headers = {}
    monkeypatch.setattr("codex_as_api.provider._urlopen_no_redirect", lambda *_args, **_kwargs: upstream)
    response = client.post("/v1/responses", json={"model": "gpt-5.5", "input": "test"})
    assert response.status_code == 502
    assert response.json()["error"]["type"] == "upstream_protocol_error"


async def _responses_asgi(body, disconnect=None, on_send=None, path="/v1/responses"):
    import codex_as_api.server as server_mod

    scope = {"type": "http", "method": "POST", "path": path, "query_string": b"",
             "headers": [(b"content-type", b"application/json")]}
    data = json.dumps(body).encode()

    async def receive():
        nonlocal data
        if data:
            chunk, data = data, b""
            return {"type": "http.request", "body": chunk}
        if disconnect is None:
            await asyncio.Future()
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if on_send:
            await on_send(message)

    await server_mod.app(scope, receive, send)


@pytest.mark.parametrize("event", ["cancel", "disconnect", "drain", "eof"])
def test_responses_final_send_commits_only_on_normal_eof(client, event):
    import codex_as_api.server as server_mod

    disconnect = asyncio.Event()

    async def send(message):
        if message["type"] == "http.response.start":
            assert message["status"] == 200
        elif event == "drain":
            if message.get("more_body") and not message["body"]:
                asyncio.get_running_loop().call_soon(disconnect.set)
        elif message["type"] == "http.response.body" and not message.get("more_body"):
            if event == "cancel":
                asyncio.current_task().cancel()
            else:
                disconnect.set()
                if event == "disconnect":
                    await asyncio.sleep(0)  # Disconnect during send, not after normal EOF.

    request = _responses_asgi({"model": "gpt-5.5", "input": "hello"}, disconnect, on_send=send)
    if event == "cancel":
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(request)
    else:
        asyncio.run(request)
    assert bool(server_mod._provider._response_chains._chains) == (event == "eof")


@pytest.mark.parametrize("path", ["/v1/responses", "/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("failure", ["pipe", "cancel", "disconnect"])
def test_terminal_send_failure_discards_chain(client, monkeypatch, path, stream, failure):
    import codex_as_api.server as server_mod

    provider = server_mod._provider
    account = provider.resolve_model("gpt-5.5")[0].account_id
    store = provider._response_chains
    output = [{"type": "reasoning", "encrypted_content": "unseen", "summary": []}]
    completed = {"id": "late", "output": output, "end_turn": True,
                 "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}
    events = [{"type": "response.output_item.done", "item": output[0]},
              {"type": "response.completed", "response": completed}]
    upstream = io.BytesIO(b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in events))
    upstream.headers = {}
    monkeypatch.setattr("codex_as_api.provider._urlopen_no_redirect", lambda *a, **kw: upstream)
    body = {"model": "gpt-5.5", "stream": stream}
    if path != "/v1/messages":
        parent = [{"type": "reasoning", "encrypted_content": "parent", "summary": []}]
        store.commit("A", [], parent, account_id=account, request_model="gpt-5.5")
        body["previous_response_id"] = "A"
    if path == "/v1/responses":
        body["input"] = "hello"
    else:
        body.update(messages=[{"role": "user", "content": "hello"}], max_tokens=100)
    marker = {"/v1/responses": b"response.completed", "/v1/chat/completions": b"[DONE]",
              "/v1/messages": b"message_stop"}[path]

    reached = False
    disconnect = asyncio.Event()
    cancelled = asyncio.Event()
    cancel = provider._cancel_sse_request

    def on_disconnect(state):
        cancel(state)
        cancelled.set()

    monkeypatch.setattr(provider, "_cancel_sse_request", on_disconnect)

    async def fail(message):
        nonlocal reached
        if message["type"] == "http.response.start":
            assert message["status"] == 200
        elif (not stream and message["body"]) or marker in message["body"]:
            reached = True
            if path != "/v1/messages":
                assert store._reasoning[account, "parent"].in_flight == 1
            if failure == "disconnect":
                disconnect.set()
                await asyncio.wait_for(cancelled.wait(), 1)
            elif failure == "cancel":
                provider.cancel_current_requests()
            else:
                raise BrokenPipeError("terminal send")

    request = _responses_asgi(body, disconnect, on_send=fail, path=path)
    if failure == "pipe":
        with pytest.raises(BrokenPipeError, match="terminal send"):
            asyncio.run(request)
    else:
        asyncio.run(request)
    assert reached
    if path != "/v1/messages":
        assert store._reasoning[account, "parent"].in_flight == 0
    assert (account, "late") not in store._chains
    assert (account, "unseen") not in store._reasoning


@pytest.mark.parametrize("path", ["/v1/responses", "/v1/chat/completions"])
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("item_done", [False, True])
def test_sse_reader_close_failure_discards_completion(client, monkeypatch, path, stream, item_done):
    import codex_as_api.server as server_mod

    provider = server_mod._provider
    snapshot = provider.get_model_catalog()
    monkeypatch.setattr(provider, "get_model_catalog", lambda: snapshot)
    store = provider._response_chains
    body = {"input": "hello"} if path == "/v1/responses" else {"messages": [{"role": "user", "content": "hello"}]}
    item = {"type": "reasoning", "encrypted_content": "unseen", "summary": []}
    completed = {"id": "late", "output": [item], "end_turn": True,
                 "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}
    events = [{"type": "response.completed", "response": completed}]
    if item_done:  # Chat builds its replay output from done items.
        events.insert(0, {"type": "response.output_item.done", "item": item})
    close = http.client.HTTPResponse.close
    unraisable = []

    def fail_open_reader(response):
        opened = not response.isclosed()
        close(response)
        if opened:
            raise OSError("reader close failed")

    monkeypatch.setattr(sys, "unraisablehook", lambda error: unraisable.append(error.exc_value))
    monkeypatch.setattr(http.client.HTTPResponse, "close", fail_open_reader)
    with socket.create_server(("127.0.0.1", 0)) as listener, ThreadPoolExecutor(max_workers=1) as pool:
        listener.settimeout(3)
        monkeypatch.setattr(provider, "base_url", f"http://127.0.0.1:{listener.getsockname()[1]}")
        request = pool.submit(client.post, path, json={**body, "model": "gpt-5.5", "stream": stream})
        peer, _ = listener.accept()
        with peer, peer.makefile("rb") as reader:
            peer.settimeout(2)
            assert reader.readline().startswith(b"POST /responses ")
            reader.read(int(http.client.parse_headers(reader)["Content-Length"]))
            peer.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
            peer.sendall(b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in events))
            response = request.result(timeout=3)  # No upstream EOF.
    gc.collect()
    assert not unraisable, (response.status_code, list(store._chains), list(store._reasoning))
    assert not store._chains and not store._reasoning
    assert response.status_code == (200 if stream and (item_done or path == "/v1/chat/completions") else 502)
    assert "upstream_error" in response.text and "reader close failed" in response.text
    assert "response.completed" not in response.text and "[DONE]" not in response.text


@pytest.mark.parametrize("path", ["/v1/responses", "/v1/chat/completions"])
@pytest.mark.parametrize("stream", [True, False])
def test_cancel_during_delivery_commit_releases_parent_pin(client, recording_backend, monkeypatch, path, stream):
    import codex_as_api.server as server_mod

    provider = server_mod._provider
    account = provider.resolve_model("gpt-5.5")[0].account_id
    store = provider._response_chains
    parent = {"type": "reasoning", "encrypted_content": "parent", "summary": []}
    store.commit("A", [], [parent], account_id=account, request_model="gpt-5.5")
    recording_backend.response_output[:] = [{**parent, "encrypted_content": "unseen"}]
    entry = store._reasoning[account, "parent"]
    body = {"input": "hello"} if path == "/v1/responses" else {"messages": [{"role": "user", "content": "hello"}]}
    body.update(model="gpt-5.5", stream=stream, previous_response_id="A")
    locked = threading.Event()
    committing = threading.Event()
    commit = store.commit

    def entering_commit(*args, **kwargs):
        committing.set()
        commit(*args, **kwargs)

    def cancel():
        with store._lock:
            locked.set()
            assert committing.wait(2)
            provider.cancel_current_requests()

    monkeypatch.setattr(store, "commit", entering_commit)

    async def run():
        cancellation = None

        async def send(message):
            nonlocal cancellation
            if message["type"] == "http.response.body" and not message.get("more_body"):
                assert entry.in_flight == 1
                cancellation = asyncio.get_running_loop().run_in_executor(None, cancel)
                assert locked.wait(2)

        task = asyncio.create_task(_responses_asgi(body, on_send=send, path=path))
        await asyncio.wait({task})
        await cancellation
        error = task.exception()
        assert isinstance(error, ChatGPTOAuthError) and "cancelled" in str(error)
        gc.collect()  # Keep the completed task and its traceback alive.
        assert entry.in_flight == 0
        assert list(store._chains) == [(account, "A")]
        assert list(store._reasoning) == [(account, "parent")]

    asyncio.run(run())


@pytest.mark.parametrize(("kind", "event"), [
    ("json", "rst"), ("json", "keep-alive"), ("json", "close"), ("json", "fin"), ("json", "close-fin"),
    ("sse", "rst"), ("sse", "deferred-rst"), ("sse", "eof-rst"), ("sse", "close-eof-rst"),
    ("sse", "keep-alive"), ("sse", "close"),
])
def test_responses_h11_delivery(client, recording_backend, kind, event):
    import h11

    stream = kind == "sse"
    item = {"type": "reasoning", "encrypted_content": "seen", "summary": []}
    recording_backend.response_output.append(item)
    body = json.dumps({"model": "gpt-5.5", "input": "hello", "stream": stream}).encode()
    reset = event.endswith("rst")
    fin = event.endswith("fin")
    reached = False

    def reset_peer():
        nonlocal reached
        peer.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        if event == "deferred-rst":
            asyncio.get_running_loop().call_soon(peer.close)
        else:
            peer.close()
        reached = True

    async def app(scope, receive, send):
        async def forward(message):
            nonlocal reached
            if message["type"] == "http.response.body":
                more = message.get("more_body", False)
                if event.endswith("eof-rst") and not more:
                    # Read the last SSE chunk, but not the HTTP chunk terminator.
                    data = b""
                    while b"event: response.completed\n" not in data or not data.endswith(b"\n\n\r\n"):
                        chunk = peer.recv(4096)
                        assert chunk
                        data += chunk
                    reset_peer()
                elif event in ("rst", "deferred-rst") and more and not message["body"] and stream:
                    reset_peer()  # Empty SSE drain.
                elif event == "rst" and not stream and message["body"]:
                    reset_peer()  # JSON body write.
            await send(message)
            if fin and message.get("body"):
                response = h11.Connection(h11.CLIENT)
                while not isinstance(part := response.next_event(), h11.EndOfMessage):
                    if part is h11.NEED_DATA:
                        chunk = peer.recv(4096)
                        assert chunk
                        response.receive_data(chunk)
                    elif isinstance(part, h11.Response):
                        assert part.status_code == 200
                        assert b"content-length" in dict(part.headers)
                peer.close()
                reached = True

        await client.app(scope, receive, forward)
        server.should_exit = True

    server = uvicorn.Server(uvicorn.Config(app, http="h11", loop="asyncio", lifespan="off", log_level="error"))
    with socket.create_server(("127.0.0.1", 0)) as listener, socket.create_connection(listener.getsockname()) as peer:
        peer.settimeout(2)
        connection = "close" if event.startswith("close") else "keep-alive"
        peer.sendall(b"POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                     + f"Connection: {connection}\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
        asyncio.run(asyncio.wait_for(server.serve(sockets=[listener]), 5))
        if not reset and not fin:
            with peer.makefile("rb") as reader:
                response = reader.read()
            assert response.startswith(b"HTTP/1.1 200 OK")
            if stream:
                assert response.endswith(b"0\r\n\r\n")
    assert reached is (reset or fin)
    recording_backend.requests.get_nowait()
    recording_backend.response_output.remove(item)
    # Only a delivered response can override an incompatible reasoning source hint.
    replay = [{**item, "model": "other"}, {"role": "user", "content": "next"}]
    assert client.post("/v1/responses", json={"model": "gpt-5.5", "input": replay}).status_code == 200
    seen = item in recording_backend.requests.get_nowait()["body"]["input"]
    follow = {"model": "gpt-5.5", "input": "next", "previous_response_id": "resp-local-1"}
    status = client.post("/v1/responses", json=follow).status_code
    assert (seen, status) == ((False, 400) if reset else (True, 200))


@pytest.mark.parametrize(("stream", "single_frame"), [(True, False), (False, False), (False, True)])
def test_responses_partial_tcp_read_discards_completion(client, monkeypatch, stream, single_frame):
    from starlette.routing import request_response

    import codex_as_api.server as server_mod

    provider = server_mod._provider
    account = provider.resolve_model("gpt-5.5")[0].account_id
    store = provider._response_chains
    parent = [{"type": "reasoning", "encrypted_content": "parent", "summary": []}]
    store.commit("A", [], parent, account_id=account, request_model="gpt-5.5")
    output = [{"type": "reasoning", "encrypted_content": "unseen",
               "summary": [{"type": "summary_text", "text": "x" * (8 * 1024 * 1024)}]}]
    completed = {"type": "response.completed", "response": {"id": "late", "output": output}}
    upstream = io.BytesIO(f"data: {json.dumps(completed)}\n\n".encode())
    upstream.headers = {}
    monkeypatch.setattr("codex_as_api.provider._urlopen_no_redirect", lambda *a, **kw: upstream)
    body = {"model": "gpt-5.5", "input": "hello", "previous_response_id": "A", "stream": stream}
    # BaseHTTPMiddleware can split JSONResponse into a data frame and an empty end frame.
    app = server_mod._CommitAfterSend(request_response(server_mod.openai_responses)) if single_frame else server_mod.app
    with socket.create_server(("127.0.0.1", 0)) as listener:
        server = uvicorn.Server(uvicorn.Config(app, http="h11", lifespan="off", log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        connection = http.client.HTTPConnection(*listener.getsockname(), timeout=5)
        try:
            connection.request("POST", "/v1/responses", json.dumps(body), {"Content-Type": "application/json"})
            with connection.getresponse() as response:
                assert response.status == 200
                assert b"x" * 1024 in response.read(2048)
        finally:
            connection.close()
            server.should_exit = True
            thread.join(timeout=3)
    assert not thread.is_alive()
    assert store._reasoning[account, "parent"].in_flight == 0
    assert (account, "late") not in store._chains
    assert (account, "unseen") not in store._reasoning


@pytest.mark.parametrize(("stream", "before_first"), [(True, False), (True, True), (False, True)])
def test_responses_task_cancel_closes_transport_and_releases_pin(client, monkeypatch, stream, before_first):
    import codex_as_api.server as server_mod

    provider = server_mod._provider
    account = provider.resolve_model("gpt-5.5")[0].account_id
    store = provider._response_chains
    output = [{"type": "reasoning", "encrypted_content": "shared", "summary": []}]
    store.commit("A", [], output, account_id=account, request_model="gpt-5.5")
    upstream, peer = socket.socketpair()
    with upstream, peer:
        peer.settimeout(1)
        upstream.settimeout(4)
        peer.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
        response = http.client.HTTPResponse(upstream)
        response.begin()
        reading = threading.Event()
        read = response.read1

        def read_blocked(size):
            nonlocal before_first
            if not before_first:
                before_first = True
                return b'data: {"type":"response.created","response":{"id":"start"}}\n\n'
            reading.set()
            return read(size) or b'data: {"type":"response.completed","response":{"id":"late"}}\n\n'

        monkeypatch.setattr(response, "read1", read_blocked)
        monkeypatch.setattr("codex_as_api.provider._urlopen_no_redirect", lambda *a, **kw: response)

        async def cancel():
            task = asyncio.create_task(_responses_asgi({
                "model": "gpt-5.5", "input": "hello", "previous_response_id": "A", "stream": stream,
            }))
            assert await asyncio.to_thread(reading.wait, 2)
            entry = store._reasoning[account, "shared"]
            assert entry.in_flight == 1
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert peer.recv(1) == b""
            assert not entry.in_flight

        asyncio.run(cancel())
    assert (account, "late") not in store._chains


@pytest.mark.parametrize("stream", [True, False])
def test_responses_cold_catalog_disconnect_closes_get(client, monkeypatch, stream):
    import codex_as_api.server as server_mod

    async def run(listener):
        disconnect = asyncio.Event()
        request = asyncio.create_task(_responses_asgi({"input": "hello", "stream": stream}, disconnect))
        peer, _ = await asyncio.to_thread(listener.accept)
        with peer, peer.makefile("rb") as reader:
            peer.settimeout(1)
            assert reader.readline().startswith(b"GET /models?")
            http.client.parse_headers(reader)
            if stream:
                peer.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{")
            disconnect.set()
            assert await asyncio.to_thread(reader.read, 1) == b""
        await asyncio.wait_for(request, 1)

    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(2)
        monkeypatch.setattr(server_mod._provider, "base_url", f"http://127.0.0.1:{listener.getsockname()[1]}")
        asyncio.run(run(listener))
        asyncio.run(run(listener))


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("disconnect", [True, False])
def test_responses_cancel_during_catalog_prevents_post(client, monkeypatch, stream, disconnect):
    import codex_as_api.server as server_mod

    provider = server_mod._provider
    resolve = provider.resolve_model
    cancel = provider._cancel_sse_request
    started = threading.Event()
    disconnected = threading.Event()

    def on_disconnect(state):
        cancel(state)
        disconnected.set()

    def resolving(model):
        started.set()
        if disconnect:
            assert disconnected.wait(2), "no disconnect watcher during catalog lookup"
        else:
            provider.cancel_current_requests()
        return resolve(model)

    def post(*args, **kwargs):
        pytest.fail("sent upstream POST after cancellation during catalog lookup")

    async def run():
        gone = asyncio.Event()
        request = asyncio.create_task(_responses_asgi({"input": "test", "model": "gpt-5.5", "stream": stream}, gone))
        if disconnect:
            assert await asyncio.to_thread(started.wait, 2)
            gone.set()
        await request

    monkeypatch.setattr(provider, "resolve_model", resolving)
    monkeypatch.setattr(provider, "_cancel_sse_request", on_disconnect)
    monkeypatch.setattr(provider, "_post_sse", post)
    asyncio.run(run())
    assert started.is_set()


@pytest.mark.parametrize(("stream", "before_first"), [(True, False), (True, True), (False, True)])
def test_responses_disconnect_only_cancels_its_upstream(client, monkeypatch, stream, before_first):
    import codex_as_api.server as server_mod

    provider = server_mod._provider
    account = provider.resolve_model("gpt-5.5")[0].account_id
    store = provider._response_chains
    output = [{"type": "reasoning", "encrypted_content": "shared", "summary": []}]
    store.commit("A", [], output, account_id=account, request_model="gpt-5.5")
    opts = {"model": "gpt-5.5", "input": "hello", "previous_response_id": "A"}
    cancelled = threading.Event()
    cancel = provider._cancel_sse_request

    def on_cancel(state):
        cancel(state)
        cancelled.set()

    monkeypatch.setattr(provider, "_cancel_sse_request", on_cancel)
    created = b'data: {"type":"response.created","response":{"id":"start"}}\n\n'
    survivor = io.BytesIO(created + b'data: {"type":"response.completed","response":{"id":"other"}}\n\n')
    survivor.headers = {}
    monkeypatch.setattr("codex_as_api.provider._urlopen_no_redirect", lambda *a, **kw: survivor)
    active = provider.create_responses_stream(**opts)
    assert next(active)["type"] == "response.created"
    upstream, peer = socket.socketpair()
    with upstream, peer, socket.create_server(("127.0.0.1", 0)) as listener:
        peer.settimeout(1)
        upstream.settimeout(4)
        peer.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
        if not before_first:
            peer.sendall(created)
        response = http.client.HTTPResponse(upstream)
        response.begin()
        reading = threading.Event()
        read1 = response.read1

        def read(size):
            reading.set()
            # Model an already-buffered completion delivered as shutdown wakes the read.
            return read1(size) or (
                b'data: {"type":"response.completed","response":{"id":"late","output":['
                b'{"type":"reasoning","encrypted_content":"late","summary":[]}]}}\n\n'
            )

        monkeypatch.setattr(response, "read1", read)
        monkeypatch.setattr("codex_as_api.provider._urlopen_no_redirect", lambda *a, **kw: response)
        server = uvicorn.Server(uvicorn.Config(server_mod.app, lifespan="off", log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        connection = http.client.HTTPConnection(*listener.getsockname(), timeout=3)
        try:
            connection.request("POST", "/v1/responses", json.dumps({**opts, "stream": stream}),
                               {"Content-Type": "application/json"})
            if not before_first:
                downstream = connection.getresponse()
                assert downstream.readline() == b"event: response.created\n"
            assert reading.wait(2)
            entry = store._reasoning[account, "shared"]
            assert entry.in_flight == 2
            connection.close()
            assert peer.recv(1) == b""
            assert cancelled.wait(1)  # Socket shutdown now precedes pin release.
            assert entry.in_flight == 1
            assert next(active)["response"]["id"] == "other"
            assert entry.in_flight == 0
        finally:
            connection.close()
            active.close()
            peer.close()
            server.should_exit = True
            thread.join(timeout=3)
        with pytest.raises(ChatGPTOAuthInvalidRequestError, match="unknown"):
            store.resolve("late", account_id=account)
        assert store.reasoning_source(account, "late") is None


@pytest.mark.parametrize("status", [400, 401, 429, 502, 503])
def test_responses_stream_preserves_http_errors_before_first_event(client, monkeypatch, status):
    import codex_as_api.server as server_mod

    def rejected(*_args, **_kwargs):
        raise ChatGPTOAuthUpstreamError(status, "upstream rejected request", "23")

    monkeypatch.setattr(server_mod._provider, "_post_sse", rejected)
    response = client.post("/v1/responses", json={"model": "gpt-5.5", "input": "test", "stream": True})
    assert response.status_code == status
    assert response.headers["content-type"] == "application/json"
    hint = "23" if status in {429, 503} else None
    assert response.headers.get("retry-after") == hint
    assert response.json()["error"]["type"] == "upstream_error"
    assert response.json()["error"].get("retry_after") == hint


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(("event", "status", "hint"), [
    ({"type": "error", "error": {"status": 429, "headers": {"Retry-After": 7}}}, 429, "7"),
    ({"type": "response.failed", "response": {
        "error": {"status_code": 503, "headers": {"Retry-After": "bad"}}, "headers": {"retry-after": "11"},
    }}, 503, "11"),
    ({"type": "response.failed", "response": {"status_code": 429}}, 429, "13"),
    ({"type": "response.failed", "status_code": 400, "error": {"status": 429}}, 400, None),
    ({"type": "response.failed", "status": 399, "error": {"status": 429}}, 502, None),
])
def test_responses_nested_failure_status(client, monkeypatch, stream, event, status, hint):
    failure = {**event, "headers": {"Retry-After": "13"}}
    monkeypatch.setattr("codex_as_api.server._provider._post_sse", lambda *_args, **_kwargs: (yield failure))
    response = client.post("/v1/responses", json={"model": "gpt-5.5", "input": "test", "stream": stream})
    assert response.status_code == status
    assert response.headers.get("retry-after") == hint
    assert response.json()["error"].get("retry_after") == hint


@pytest.mark.parametrize(("fields", "status", "hint"), [
    ('"status":429.0', 429, "17"),
    ('"status":null,"status_code":5.03e2', 503, "17"),
    ('"status":429.5', 502, None),
    ('"status":true', 502, None),
])
def test_responses_sse_error_numeric_status(client, monkeypatch, fields, status, hint):
    assert client.get("/v1/models").status_code == 200
    wire = f'data: {{"type":"error",{fields},"headers":{{"Retry-After":17.0}}}}\n\n'
    upstream = io.BytesIO(wire.encode())
    upstream.headers = {}
    monkeypatch.setattr("codex_as_api.provider._urlopen_no_redirect", lambda *_args, **_kwargs: upstream)
    response = client.post("/v1/responses", json={"model": "gpt-5.5", "input": "test", "stream": True})
    assert response.status_code == status
    assert response.headers.get("retry-after") == hint
    assert response.json()["error"].get("retry_after") == hint


@pytest.mark.parametrize(("fields", "nested", "status", "hint"), [
    ({"status": 429}, 17, 429, "17"),
    ({"status": None, "status_code": 503}, "7\r\n", 503, "23"),
    ({"status": 429}, "7\x00", 429, "23"),
    ({"status": 429}, "oops", 429, "23"),
    ({"status": 429}, 0.5, 429, "23"),
    ({"status": 429}, "\tWed, 21 Oct 2015 07:28:00 GMT ", 429, "Wed, 21 Oct 2015 07:28:00 GMT"),
    ({"status": 429}, "Thu, 21 Oct 2015 07:28:00 GMT", 429, "23"),
])
def test_responses_stream_preserves_sse_error_status_and_retry_after(client, monkeypatch, fields, nested, status, hint):
    assert client.get("/v1/models").status_code == 200
    event = {
        "type": "error", **fields, "headers": {"RETRY-AFTER": " \t23 "},
        "error": {"message": "limited refresh-tok", "headers": {"ReTrY-AfTeR": nested}},
    }
    wire = f"data: {json.dumps(event)}\n\n".encode()

    def upstream(*_args, **_kwargs):
        response = io.BytesIO(wire)
        response.headers = {}
        return response

    monkeypatch.setattr("codex_as_api.provider._urlopen_no_redirect", upstream)
    body = {"model": "gpt-5.5", "input": "test", "stream": True}
    early = client.post("/v1/responses", json=body)
    assert early.status_code == status
    assert early.headers["content-type"] == "application/json"
    assert early.headers["retry-after"] == hint
    assert early.json()["error"]["type"] == "upstream_error"
    assert early.json()["error"]["retry_after"] == hint
    assert "refresh-tok" not in early.text

    wire = b'data: {"type":"response.created","response":{}}\n\n' + wire
    late = client.post("/v1/responses", json=body)
    assert late.status_code == 200
    assert late.text.startswith("event: response.created\n")
    assert json.loads(late.text.split("event: error\ndata: ")[1])["error"]["retry_after"] == hint
    assert "refresh-tok" not in late.text


def test_responses_stream_protocol_error_before_and_after_first_event(client, monkeypatch):
    import codex_as_api.server as server_mod

    events = [{"type": "response.created", "response": 7}]
    monkeypatch.setattr(server_mod._provider, "_post_sse", lambda *_args, **_kwargs: (yield from events))
    body = {"model": "gpt-5.5", "input": "test", "stream": True}
    early = client.post("/v1/responses", json=body)
    assert early.status_code == 502
    assert early.headers["content-type"] == "application/json"
    assert early.json()["error"]["type"] == "upstream_protocol_error"

    events.insert(0, {"type": "response.queued"})
    late = client.post("/v1/responses", json=body)
    assert late.status_code == 200
    assert late.headers["content-type"].startswith("text/event-stream")
    assert late.text.startswith('event: response.queued\ndata: {"type": "response.queued"}\n\nevent: error\n')


def test_web_search_open_page_and_find_in_page_across_endpoints(client, monkeypatch):
    import codex_as_api.server as server_mod

    search_item = {
        "type": "web_search_call",
        "id": "ws_search",
        "status": "completed",
        "action": {
            "type": "search",
            "query": "codex web search",
            "sources": [{"url": "https://example.test/doc", "title": "Doc"}],
        },
    }
    open_page_item = {
        "type": "web_search_call",
        "id": "ws_open",
        "status": "completed",
        "action": {"type": "open_page", "url": "https://example.test/doc"},
    }
    find_item = {
        "type": "web_search_call",
        "id": "ws_find",
        "status": "completed",
        "action": {"type": "find_in_page", "pattern": "needle", "url": None},
    }
    message_item = {
        "type": "message",
        "id": "msg_done",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Found it."}],
    }

    def fake_sse(_path: str, _payload: dict[str, object], extra_headers=None, catalog_key=None):
        del extra_headers, catalog_key
        yield {"type": "response.created", "response": {"id": "resp_ws_pages", "status": "in_progress"}}
        for item in (search_item, open_page_item, find_item):
            yield {"type": "response.output_item.added", "item": {"type": "web_search_call", "status": "in_progress"}}
            yield {"type": "response.output_item.done", "item": item}
        yield {"type": "response.output_text.delta", "delta": "Found it."}
        yield {"type": "response.output_item.done", "item": message_item}
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_ws_pages",
                "output": [search_item, open_page_item, find_item, message_item],
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            },
        }

    monkeypatch.setattr(server_mod._provider, "_post_sse", fake_sse)

    responses_res = client.post(
        "/v1/responses",
        json={
            "model": "gpt-5.5",
            "input": "Inspect docs",
            "tools": [{"type": "web_search"}],
        },
    )
    assert responses_res.status_code == 200, responses_res.text
    responses_body = responses_res.json()
    assert [item["id"] for item in responses_body["output"]] == ["ws_search", "ws_open", "ws_find", "msg_done"]
    assert responses_body["output"][1]["action"] == {"type": "open_page", "url": "https://example.test/doc"}
    assert responses_body["output"][2]["action"] == {"type": "find_in_page", "pattern": "needle", "url": None}

    responses_stream = client.post(
        "/v1/responses",
        json={
            "model": "gpt-5.5",
            "input": "Inspect docs",
            "tools": [{"type": "web_search"}],
            "stream": True,
        },
    )
    assert responses_stream.status_code == 200, responses_stream.text
    assert '"type": "open_page"' in responses_stream.text or '"type":"open_page"' in responses_stream.text
    assert '"type": "find_in_page"' in responses_stream.text or '"type":"find_in_page"' in responses_stream.text

    msg_res = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.5",
            "max_tokens": 64,
            "tools": [{"type": "web_search_20250305", "name": "web_search"}],
            "messages": [{"role": "user", "content": "Inspect docs"}],
        },
    )
    assert msg_res.status_code == 200, msg_res.text
    msg_body = msg_res.json()
    server_uses = [block for block in msg_body["content"] if block["type"] == "server_tool_use"]
    assert [block["input"]["query"] for block in server_uses] == [
        "codex web search",
        "open_page: https://example.test/doc",
        "find_in_page: needle",
    ]
    assert msg_body["usage"]["server_tool_use"]["web_search_requests"] == 3

    replay_res = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.5",
            "max_tokens": 64,
            "tools": [{"type": "web_search_20250305", "name": "web_search"}],
            "messages": [
                {"role": "user", "content": "Inspect docs"},
                {"role": "assistant", "content": msg_body["content"]},
                {"role": "user", "content": "Summarize it."},
            ],
        },
    )
    assert replay_res.status_code == 200, replay_res.text

    msg_stream = client.post(
        "/v1/messages",
        json={
            "model": "gpt-5.5",
            "max_tokens": 64,
            "stream": True,
            "tools": [{"type": "web_search_20250305", "name": "web_search"}],
            "messages": [{"role": "user", "content": "Inspect docs"}],
        },
    )
    assert msg_stream.status_code == 200, msg_stream.text
    assert "open_page: https://example.test/doc" in msg_stream.text
    assert "find_in_page: needle" in msg_stream.text

    chat_res = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-5.5",
            "messages": [{"role": "user", "content": "Inspect docs"}],
        },
    )
    assert chat_res.status_code == 502
    assert chat_res.json()["error"]["type"] == "upstream_protocol_error"


def test_auth_status_endpoint_validates_decryption_without_migrating_disk(monkeypatch, tmp_path, auth_json_factory):
    from fastapi.testclient import TestClient

    import codex_as_api.server as server_mod

    key_hex = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"
    auth_path = auth_json_factory(account_id="acc-status-ro", refresh_token="rt-status-ro")
    original_bytes = auth_path.read_bytes()
    monkeypatch.setenv("CODEX_AS_API_ADMIN_KEY", "admin-secret")
    monkeypatch.setenv("CODEX_AS_API_ENCRYPTION_KEY", key_hex)
    monkeypatch.setattr(server_mod, "AUTH_PATH", str(auth_path))

    test_client = TestClient(server_mod.app, raise_server_exceptions=False)
    headers = {"Authorization": "Bearer admin-secret"}
    resp = test_client.get("/auth/status", headers=headers)
    assert resp.status_code == 200
    assert resp.json() == {"status": "authenticated"}
    # /auth/status MUST NOT migrate plaintext auth.json on disk!
    assert auth_path.read_bytes() == original_bytes

    # Malformed encryption key must report reauthentication_required even on plaintext auth file
    monkeypatch.setenv("CODEX_AS_API_ENCRYPTION_KEY", "bad-key")
    bad_resp = test_client.get("/auth/status", headers=headers)
    assert bad_resp.status_code == 200
    assert bad_resp.json() == {"status": "reauthentication_required"}
    assert "bad-key" not in bad_resp.text
    assert auth_path.read_bytes() == original_bytes


def test_model_by_id_endpoint_percent_encoded_slash_and_catalog_errors(
    client,
    monkeypatch,
    model_catalog_document,
    recording_backend: RecordingBackend,
):
    from fastapi.testclient import TestClient

    import codex_as_api.server as server_mod

    # Verify no fake audio models appear in GET /v1/models
    list_resp = client.get("/v1/models")
    assert list_resp.status_code == 200
    listed_ids = {m["id"] for m in list_resp.json()["data"]}
    assert listed_ids.isdisjoint({"whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe"})

    # Exact slug match
    one_resp = client.get("/v1/models/gpt-5.6-sol")
    assert one_resp.status_code == 200
    one_body = one_resp.json()
    assert one_body["id"] == "gpt-5.6-sol"
    assert one_body["object"] == "model"
    assert isinstance(one_body["created"], int)
    assert one_body["supports_reasoning"] is True
    assert one_body["reasoning"]["default_effort"] == "low"

    # Unknown slug -> 404 exact OpenAI model_not_found schema
    missing_resp = client.get("/v1/models/does-not-exist")
    assert missing_resp.status_code == 404
    assert missing_resp.json() == {
        "error": {
            "message": "The model `does-not-exist` does not exist",
            "type": "invalid_request_error",
            "param": None,
            "code": "model_not_found",
        }
    }

    # Single-segment percent-encoded slug matches decoded slug, while /v1/models/a/b and /v1/models/ do not!
    colon_row = dict(model_catalog_document["models"][0], slug="custom:model", display_name="custom:model")
    now = time.time()
    colon_snapshot = parse_model_catalog(
        {"models": [colon_row]},
        key=("account", "https://example.test/codex", "0.164.0"),
        etag='"colon"',
        fetched_at=now,
        expires_at=now + 300,
    )
    catalog_calls = 0

    class CustomCatalogProvider:
        def get_model_catalog(self):
            nonlocal catalog_calls
            catalog_calls += 1
            return colon_snapshot

    monkeypatch.setattr(server_mod, "_provider", CustomCatalogProvider())
    tc = TestClient(server_mod.app, raise_server_exceptions=False)
    enc_hit = tc.get("/v1/models/custom%3Amodel")
    assert enc_hit.status_code == 200
    assert enc_hit.json()["id"] == "custom:model"
    assert catalog_calls == 1

    enc_miss = tc.get("/v1/models/custom%3Aother")
    assert enc_miss.status_code == 404
    assert enc_miss.json()["error"]["message"] == "The model `custom:other` does not exist"
    assert catalog_calls == 2

    for unrouted in ("/v1/models/a/b", "/v1/models/"):
        unrouted_resp = tc.get(unrouted)
        assert unrouted_resp.status_code == 404
        assert "error" not in unrouted_resp.json()
    assert catalog_calls == 2

    # Catalog fetch runs FIRST so 401 and 503 are preserved even for unknown model IDs
    class FailingAuthProvider:
        def get_model_catalog(self):
            raise ChatGPTOAuthMissingError("missing")

    monkeypatch.setattr(server_mod, "_provider", FailingAuthProvider())
    assert tc.get("/v1/models/unknown").status_code == 401

    class FailingCatalogProvider:
        def get_model_catalog(self):
            raise ChatGPTOAuthCatalogUnavailableError("catalog down")

    monkeypatch.setattr(server_mod, "_provider", FailingCatalogProvider())
    assert tc.get("/v1/models/unknown").status_code == 503


def test_chat_completions_accepts_positive_max_tokens_hints_without_forwarding_and_rejects_invalid(
    client,
    recording_backend: RecordingBackend,
):
    for extra in (
        {"max_tokens": 128},
        {"max_completion_tokens": 256},
        {"max_tokens": 128, "max_completion_tokens": 256},
        {"max_tokens": None, "max_completion_tokens": None},
    ):
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-5.6-sol",
                "messages": [{"role": "user", "content": "hi"}],
                **extra,
            },
        )
        assert resp.status_code == 200, resp.text
        sent = recording_backend.requests.get_nowait()["body"]
        assert "max_tokens" not in sent
        assert "max_completion_tokens" not in sent
        assert "max_output_tokens" not in sent

    for bad_extra, expected_substr in (
        ({"max_tokens": 0}, "max_tokens must be a positive integer when provided"),
        ({"max_tokens": -3}, "max_tokens must be a positive integer when provided"),
        ({"max_completion_tokens": 0}, "max_completion_tokens must be a positive integer when provided"),
        ({"max_completion_tokens": -1}, "max_completion_tokens must be a positive integer when provided"),
        ({"max_tokens": 100, "max_completion_tokens": 0}, "max_completion_tokens must be a positive integer"),
        ({"max_tokens": 0, "max_completion_tokens": 100}, "max_tokens must be a positive integer"),
        ({"max_tokens": True}, "max_tokens"),
        ({"max_completion_tokens": False}, "max_completion_tokens"),
        ({"max_tokens": 1.5}, "max_tokens"),
        ({"max_completion_tokens": "64"}, "max_completion_tokens"),
    ):
        bad_resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-5.6-sol",
                "messages": [{"role": "user", "content": "hi"}],
                **bad_extra,
            },
        )
        assert bad_resp.status_code == 400, bad_resp.text
        assert bad_resp.json()["error"]["type"] == "invalid_request_error"
        assert expected_substr in bad_resp.json()["error"]["message"]
    assert recording_backend.requests.empty()


def test_chat_completions_emits_reasoning_tokens_in_streaming_and_non_streaming(monkeypatch, model_catalog_snapshot):
    from fastapi.testclient import TestClient

    import codex_as_api.server as server_mod
    from codex_as_api.provider import PreparedChatRequest

    capability = model_catalog_snapshot.models[0]
    prepared = PreparedChatRequest(
        payload={"model": capability.slug},
        replay_input=(),
        snapshot=model_catalog_snapshot,
        capability=capability,
    )

    class ReasoningUsageProvider:
        def resolve_model(self, model=None, *, snapshot=None):
            del model, snapshot
            return model_catalog_snapshot, capability

        def preflight_chat(self, *_args, **kwargs):
            assert kwargs.get("max_tokens") is None
            return prepared

        def chat(self, *_args, **kwargs):
            assert kwargs.get("max_tokens") is None
            return AssistantResponse(
                content="done",
                finish_reason="stop",
                response_id="resp_1",
                usage=Usage(
                    prompt_tokens=10,
                    completion_tokens=25,
                    total_tokens=35,
                    cached_tokens=4,
                    reasoning_tokens=15,
                ),
            )

        def chat_stream(self, *_args, **kwargs):
            assert kwargs.get("max_tokens") is None
            yield {"type": "content", "text": "done"}
            yield {
                "type": "finish",
                "finish_reason": "stop",
                "response_id": "resp_stream_1",
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 25,
                    "total_tokens": 35,
                    "input_tokens_details": {"cached_tokens": 4},
                    "output_tokens_details": {"reasoning_tokens": 15},
                },
            }

    monkeypatch.setattr(server_mod, "_provider", ReasoningUsageProvider())
    tc = TestClient(server_mod.app, raise_server_exceptions=False)

    non_stream = tc.post(
        "/v1/chat/completions",
        json={"model": capability.slug, "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert non_stream.status_code == 200
    assert non_stream.json()["usage"] == {
        "prompt_tokens": 10,
        "completion_tokens": 25,
        "total_tokens": 35,
        "prompt_tokens_details": {"cached_tokens": 4},
        "completion_tokens_details": {"reasoning_tokens": 15},
    }

    stream_resp = tc.post(
        "/v1/chat/completions",
        json={
            "model": capability.slug,
            "max_completion_tokens": 64,
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert stream_resp.status_code == 200
    chunks = [
        json.loads(line[len("data: ") :])
        for line in stream_resp.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    usage_chunks = [c for c in chunks if "usage" in c]
    assert len(usage_chunks) == 1
    assert usage_chunks[0]["usage"] == {
        "prompt_tokens": 10,
        "completion_tokens": 25,
        "total_tokens": 35,
        "prompt_tokens_details": {"cached_tokens": 4},
        "completion_tokens_details": {"reasoning_tokens": 15},
    }


def test_browser_extension_cors_and_strict_auth_route_isolation(client, monkeypatch):
    monkeypatch.setenv("CODEX_AS_API_ADMIN_KEY", "admin-cors-key")

    for ext_origin in (
        "chrome-extension://abcdefghijklmnop",
        "moz-extension://12345678-1234-1234-1234-123456789abc",
        "safari-web-extension://com.example.extension_1-2",
    ):
        # OPTIONS preflight with validated custom Access-Control-Request-Headers
        pre = client.options(
            "/v1/chat/completions",
            headers={
                "Origin": ext_origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization, Content-Type, X-OpenAI-Subagent",
            },
        )
        assert pre.status_code == 204
        assert pre.content == b""
        assert pre.headers["vary"] == "Origin"
        assert pre.headers["access-control-allow-origin"] == ext_origin
        assert pre.headers["access-control-allow-methods"] == "GET, POST, OPTIONS"
        assert pre.headers["access-control-allow-headers"] == "Authorization, Content-Type, X-OpenAI-Subagent"
        assert pre.headers["access-control-max-age"] == "600"

        # OPTIONS preflight without or with malformed Access-Control-Request-Headers falls back cleanly
        for fallback_headers in ({}, {"Access-Control-Request-Headers": "bad header; injection"}):
            pre_default = client.options(
                "/v1/models",
                headers={"Origin": ext_origin, **fallback_headers},
            )
            assert pre_default.status_code == 204
            assert pre_default.headers["access-control-allow-headers"] == "authorization, content-type"

        # Non-OPTIONS API request attaches Vary, Allow-Origin, Expose-Headers
        get_resp = client.get("/v1/models", headers={"Origin": ext_origin})
        assert get_resp.status_code == 200
        assert get_resp.headers["vary"] == "Origin"
        assert get_resp.headers["access-control-allow-origin"] == ext_origin
        assert get_resp.headers["access-control-expose-headers"] == "Retry-After, retry-after-ms"

    # Absent or non-extension Origin leaves response completely untouched (ZERO Access-Control-* headers)
    for rejected_origin in (
        None,
        "https://evil.example",
        "http://localhost:3000",
        "null",
        "chrome-extension://",
        "chrome-extension://abcdef/path",
        "chrome-extension://abcdef:8080",
        "CHROME-EXTENSION://abcdef",
    ):
        hdrs = {} if rejected_origin is None else {"Origin": rejected_origin}
        res = client.get("/v1/models", headers=hdrs)
        assert not any(k.lower().startswith("access-control-") for k in res.headers)
        opt = client.options("/v1/models", headers=hdrs)
        assert opt.status_code != 204
        assert not any(k.lower().startswith("access-control-") for k in opt.headers)

    # /auth and /auth/* MUST NEVER emit Access-Control-* headers even for valid extension Origin!
    for auth_method, auth_path in (
        ("OPTIONS", "/auth/status"),
        ("GET", "/auth/status"),
        ("OPTIONS", "/auth"),
        ("POST", "/auth/login"),
    ):
        for auth_hdrs in (
            {"Origin": "chrome-extension://abcdefghijklmnop"},
            {"Origin": "chrome-extension://abcdefghijklmnop", "Authorization": "Bearer admin-cors-key"},
        ):
            auth_res = client.request(auth_method, auth_path, headers=auth_hdrs)
            assert auth_res.status_code in {401, 403}
            assert not any(k.lower().startswith("access-control-") for k in auth_res.headers)

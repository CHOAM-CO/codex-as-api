from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import pathlib
import platform
import re
import socket
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import closing, contextmanager, nullcontext, suppress
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, NoReturn, cast

from . import __version__
from .auth import (
    _RETRY_AFTER_STATUSES,
    ChatGPTOAuthCatalogUnavailableError,
    ChatGPTOAuthError,
    ChatGPTOAuthInvalidRequestError,
    ChatGPTOAuthProtocolError,
    ChatGPTOAuthRefreshError,
    ChatGPTOAuthUpstreamError,
    _parse_retry_after,
    redact_text,
    refresh_after_unauthorized,
    token_for_request,
    validate_auth_environment,
)
from .codex_version import (
    CODEX_CLI_ORIGINATOR as CODEX_CLI_ORIGINATOR,
)
from .codex_version import (
    CODEX_NPM_PACKAGE_NAME,
    ChatGPTOAuthCodexVersionInvalidError,
    CodexVersionProvider,
    CodexVersionResolver,
    default_codex_version_resolver,
    validate_codex_version,
)
from .codex_version import (
    codex_cli_headers_for_version as _codex_version_headers_for_version,
)
from .messages import AssistantResponse, Message, MessageRole, ToolCall, ToolSchema, Usage
from .model_capabilities import (
    DEFAULT_MODEL_CATALOG_TIMEOUT_SECONDS,
    DEFAULT_MODEL_CATALOG_TTL_SECONDS,
    LITE_HEADER_NAME,
    LITE_HEADER_VALUE,
    RESPONSES_LITE_ENV,
    SESSION_ID_KEY,
    THREAD_ID_KEY,
    CatalogKey,
    CatalogLoadResult,
    ModelCapability,
    ModelCatalogCache,
    ModelCatalogSnapshot,
    _RegisterCancel,
    apply_model_capability_fields,
    build_codex_client_metadata,
    resolve_codex_metadata_enabled,
    resolve_model,
    use_responses_lite,
    validate_model_capability_environment,
)
from .protocol import (
    reasoning_from_response_items,
    reasoning_parts_from_response_items,
    response_failure_message,
)
from .reasoning_signature import (
    extract_reasoning_item_for_model,
    is_reasoning_model_compatible,
)
from .strict_json import as_js_safe_integer, strict_json_loads

CHATGPT_OAUTH_DEFAULT_BASE_URL = "https://chatgpt.com/backend-api/codex"
CHATGPT_OAUTH_DEFAULT_TIMEOUT = 300.0
REMOTE_COMPACTION_MARKER = "[Remote Responses compacted history]"
CODEX_CLI_VERSION_ENV = "CODEX_AS_API_CODEX_CLI_VERSION"
KNOWN_REASONING_MODES = frozenset({"standard", "pro"})
KNOWN_REASONING_CONTEXTS = frozenset({"auto", "current_turn", "all_turns"})
KNOWN_IMAGE_DETAILS = frozenset({"auto", "low", "high", "original"})
KNOWN_VERBOSITY_VALUES = frozenset({"low", "medium", "high"})
_RESPONSE_EVENT_TYPES = frozenset(
    {
        "response.created",
        "response.metadata",
        "codex.response.metadata",
        "responsesapi.websocket_timing",
        "response.in_progress",
        "response.queued",
        "response.output_item.added",
        "response.output_item.done",
        "response.content_part.added",
        "response.content_part.done",
        "response.output_text.delta",
        "response.output_text.done",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.reasoning_summary_part.added",
        "response.reasoning_summary_part.done",
        "response.reasoning_summary_text.delta",
        "response.reasoning_summary_text.done",
        "response.reasoning_text.delta",
        "response.reasoning_text.done",
        "response.web_search_call.in_progress",
        "response.web_search_call.searching",
        "response.web_search_call.completed",
        "response.image_generation_call.in_progress",
        "response.image_generation_call.generating",
        "response.image_generation_call.partial_image",
        "response.image_generation_call.completed",
        "response.failed",
        "response.incomplete",
        "response.completed",
    }
)
_UNSUPPORTED_RESPONSE_EVENT_TYPES = frozenset(
    {
        "response.file_search_call.in_progress",
        "response.file_search_call.searching",
        "response.file_search_call.completed",
        "response.code_interpreter_call.in_progress",
        "response.code_interpreter_call.interpreting",
        "response.code_interpreter_call_code.delta",
        "response.code_interpreter_call_code.done",
        "response.code_interpreter_call.completed",
        "response.mcp_call.in_progress",
        "response.mcp_call_arguments.delta",
        "response.mcp_call_arguments.done",
        "response.mcp_call.completed",
        "response.mcp_call.failed",
        "response.mcp_list_tools.in_progress",
        "response.mcp_list_tools.completed",
        "response.mcp_list_tools.failed",
        "response.shell_call_command.added",
        "response.shell_call_command.delta",
        "response.shell_call_command.done",
        "response.shell_call_output_content.delta",
        "response.shell_call_output_content.done",
        "response.audio.delta",
        "response.audio.done",
        "response.audio.transcript.delta",
        "response.audio.transcript.done",
        "response.refusal.delta",
        "response.refusal.done",
        "response.custom_tool_call_input.delta",
        "response.custom_tool_call_input.done",
    }
)
RESPONSE_CHAIN_CAPACITY = 256
RESPONSE_CHAIN_MAX_BYTES = 64 * 1024 * 1024
_ASCII_WHITESPACE = " \t\n\r\v\f"
_CODEX_CLI_VERSION_RE = re.compile(r"^[0-9]+(?:\.[0-9]+){1,3}(?:[-+][0-9A-Za-z.-]+)?$")
_PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
_UPSTREAM_CONTRACT_PATH = _PROJECT_ROOT / "config" / "codex-upstream-contract.json"
_PACKAGE_UPSTREAM_CONTRACT_PATH = pathlib.Path(__file__).resolve().with_name("codex-upstream-contract.json")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        return None


class _TrackedRequest(urllib.request.Request):
    track_socket: Callable[[socket.socket], None]


class _TransportHandler(urllib.request.HTTPHandler, urllib.request.HTTPSHandler):
    # Keep urllib's proxy and TLS setup, but track the socket before sendall.
    def do_open(self, http_class: Any, req: urllib.request.Request, **kwargs: Any) -> http.client.HTTPResponse:
        if not isinstance(req, _TrackedRequest):
            return super().do_open(http_class, req, **kwargs)

        track_socket = req.track_socket

        class Connection(http_class):
            def connect(self) -> None:
                super().connect()
                track_socket(self.sock)

        return super().do_open(Connection, req, **kwargs)


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler(), _TransportHandler())


def _urlopen_no_redirect(request: urllib.request.Request, *, timeout: float) -> Any:
    return _NO_REDIRECT_OPENER.open(request, timeout=timeout)


def _load_codex_compatibility_version() -> str:
    path = _PACKAGE_UPSTREAM_CONTRACT_PATH if _PACKAGE_UPSTREAM_CONTRACT_PATH.exists() else _UPSTREAM_CONTRACT_PATH
    try:
        document = strict_json_loads(path.read_text(encoding="utf-8"))
        version = document["upstream"]["version"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"invalid bundled Codex upstream contract: {exc}") from exc
    if not isinstance(version, str) or _CODEX_CLI_VERSION_RE.fullmatch(version) is None:
        raise RuntimeError("bundled Codex upstream contract has an invalid version")
    return version


CODEX_COMPATIBILITY_VERSION = _load_codex_compatibility_version()


class _VerifiedSources(dict[str, str]):
    """One request's snapshot. Abandoned preparations release their pins on collection."""

    _finish: weakref.finalize | None = None

    def release(self) -> None:
        if self._finish is not None:
            self._finish()


def _history_size(value: Any) -> int:
    """Count UTF-8 bytes of JSON keys and strings without encoding a copy."""
    if isinstance(value, str):
        if value.isascii():
            return len(value)
        return sum(1 + (n >= 0x80) + (n >= 0x800) + (n >= 0x10000) for n in map(ord, value))
    if isinstance(value, list):
        return sum(_history_size(item) for item in value)
    if isinstance(value, dict):
        return sum(_history_size(key) + _history_size(item) for key, item in value.items())
    return 0


@dataclass(frozen=True, slots=True)
class _ResponseChain:
    history: list[dict[str, Any]] | None
    history_bytes: int
    provenance: set[tuple[str, str]]
    comp_hash: str | None


@dataclass(slots=True)
class _ReasoningEntry:
    source: str
    live_chains: int = 0
    in_flight: int = 0


def _reasoning_keys(items: Sequence[dict[str, Any]]) -> set[str]:
    return {
        item["encrypted_content"] for item in items if item.get("type") == "reasoning" and item.get("encrypted_content")
    }


class _ResponseChainStore:
    """Thread-safe, process-local replay history for public response IDs."""

    def __init__(self, active_response_lock: threading.RLock | None = None) -> None:
        self._lock = threading.RLock()
        self._active_response_lock = active_response_lock or nullcontext()
        self._chains: OrderedDict[tuple[str, str], _ResponseChain] = OrderedDict()
        self._history_bytes = 0
        self._reasoning: dict[tuple[str, str], _ReasoningEntry] = {}

    def reasoning_source(
        self, account_id: str, encrypted: str, pins: set[tuple[str, str]] | None = None,
    ) -> str | None:
        with self._lock:
            key = (account_id, encrypted)
            entry = self._reasoning.get(key)
            if not entry or not entry.live_chains:
                return None
            if pins is not None:
                entry.in_flight += 1
                pins.add(key)
            return entry.source

    def _prune(self, key: tuple[str, str], entry: _ReasoningEntry) -> None:
        if not entry.live_chains and not entry.in_flight:
            del self._reasoning[key]

    def _finish(self, keys: set[tuple[str, str]]) -> None:
        with self._lock:
            for key in keys:
                entry = self._reasoning[key]
                entry.in_flight -= 1
                self._prune(key, entry)

    def _release(self, chain: _ResponseChain) -> None:
        self._history_bytes -= chain.history_bytes
        for key in chain.provenance:
            entry = self._reasoning[key]
            entry.live_chains -= 1
            self._prune(key, entry)

    def resolve(
        self,
        response_id: str | None,
        *,
        account_id: str,
        current_comp_hash: str | None = None,
        request_input: Sequence[dict[str, Any]] = (),
    ) -> tuple[list[dict[str, Any]], _VerifiedSources]:
        with self._lock:
            key = None
            items = list(request_input)
            if response_id is not None:
                key = (account_id, _validate_previous_response_id(response_id))
                chain = self._chains.get(key)
                if chain is None or chain.history is None:
                    raise ChatGPTOAuthInvalidRequestError("previous_response_id is unknown or has been evicted")
                if (
                    chain.comp_hash is not None
                    and current_comp_hash is not None
                    and chain.comp_hash != current_comp_hash
                ):
                    raise ChatGPTOAuthInvalidRequestError(
                        "previous_response_id requires compaction because the model compatibility hash changed"
                    )
                items = deepcopy(chain.history) + items
            pins: set[tuple[str, str]] = set()
            verified_sources = _VerifiedSources()
            for encrypted in _reasoning_keys(items):
                source = self.reasoning_source(account_id, encrypted, pins)
                if source is not None:
                    verified_sources[encrypted] = source
            if pins:
                verified_sources._finish = weakref.finalize(verified_sources, self._finish, pins)
            if key is not None:
                self._chains.move_to_end(key)
            return items, verified_sources

    def commit(
        self,
        response_id: str,
        request_input: Sequence[dict[str, Any]],
        response_output: Sequence[dict[str, Any]],
        *,
        account_id: str,
        request_model: str,
        comp_hash: str | None = None,
        verified_sources: _VerifiedSources | None = None,
        check_active: Callable[[], None] | None = None,
        provenance_only: bool = False,
    ) -> None:
        history = None if provenance_only else deepcopy([*request_input, *response_output])
        history_bytes = _history_size(history)
        input_keys = _reasoning_keys(request_input)
        # Only completed output can replace a model. Other requests' pins are not evidence.
        output_sources = {
            (account_id, item["encrypted_content"]): item.get("model", request_model)
            for item in response_output if item.get("type") == "reasoning" and item.get("encrypted_content")
        }
        provenance = set(output_sources)
        with self._lock:
            for encrypted in input_keys:
                key = (account_id, encrypted)
                entry = self._reasoning.get(key)
                if (verified_sources and encrypted in verified_sources) or (entry and entry.live_chains):
                    provenance.add(key)
            chain = _ResponseChain(history, history_bytes, provenance, comp_hash)
            # Cancellation and publication share this boundary; lock the store first.
            with self._active_response_lock:
                if check_active is not None:
                    check_active()
                for key in provenance:
                    entry = self._reasoning.get(key)
                    if entry is None:
                        self._reasoning[key] = _ReasoningEntry(output_sources[key], live_chains=1)
                    else:
                        entry.source = output_sources.get(key, entry.source)
                        entry.live_chains += 1
                key = (account_id, response_id)
                previous = self._chains.pop(key, None)
                self._chains[key] = chain
                self._history_bytes += history_bytes
            if verified_sources is not None:
                verified_sources.release()
            if previous is not None:
                self._release(previous)
            if len(self._chains) > RESPONSE_CHAIN_CAPACITY:
                _, evicted = self._chains.popitem(last=False)
                self._release(evicted)
            while history is not None and self._history_bytes > RESPONSE_CHAIN_MAX_BYTES:
                oldest = next(k for k, entry in self._chains.items() if entry.history is not None)
                if oldest == key:  # Keep the newest replay even if it alone exceeds the budget.
                    break
                self._release(self._chains.pop(oldest))


@dataclass(frozen=True, slots=True)
class PreparedChatRequest:
    payload: dict[str, Any]
    replay_input: tuple[dict[str, Any], ...]
    snapshot: ModelCatalogSnapshot
    capability: ModelCapability
    extra_headers: dict[str, str] = field(default_factory=dict)
    verified_sources: _VerifiedSources = field(default_factory=_VerifiedSources)


@dataclass(slots=True)
class _ResponseDelivery:
    provider: ChatGPTOAuthProvider
    state: _SseRequest | None = None
    provenance_only: bool = False

    def settle(self, delivered: bool) -> None:
        state, self.state = self.state, None
        if state is None:
            return
        if not delivered:
            self.provider._cancel_sse_request(state)
            return
        with self.provider._active_response_lock:
            self.provider._active_responses.discard(state)
            pending, state.pending = state.pending, None
            active = not state.cancelled and state.epoch == self.provider._cancel_epoch
        if active and pending is not None:
            self.provider._commit_response(state, *pending, provenance_only=self.provenance_only)
        else:
            state.release_sources()


@dataclass(eq=False)
class _SseRequest:
    epoch: int
    cancelled: bool = False
    defer_commit: bool = False
    pending: tuple[PreparedChatRequest, dict[str, Any], list[dict[str, Any]]] | None = None
    sources: _VerifiedSources | None = None
    transport: Any = None
    cancel_catalog: Callable[[], None] | None = None

    def close_transport(self) -> None:
        if cancel := self.cancel_catalog:
            cancel()
        if self.transport is not None:
            _close_transport(self.transport)

    def release_sources(self) -> None:
        if self.sources is not None:
            self.sources.release()


def _close_transport(transport: Any) -> None:
    # Before headers the transport is the socket itself. Once reading the
    # response body, shutdown must precede close() to wake a blocked read1().
    sock = transport if isinstance(transport, socket.socket) else _response_socket(transport)
    if sock is not None:
        with suppress(OSError):  # The reader may already have closed the socket.
            sock.shutdown(socket.SHUT_RDWR)
    transport.close()


class _TransportHeaders(dict[str, str]):
    def __init__(
        self, headers: dict[str, str], catalog_key: CatalogKey | None, sse_request: _SseRequest | None,
    ) -> None:
        super().__init__(headers)
        self.catalog_key = catalog_key
        self.sse_request = sse_request


def validate_codex_cli_version_environment() -> None:
    raw = os.getenv(CODEX_CLI_VERSION_ENV)
    if raw is not None:
        raise ValueError(
            f"{CODEX_CLI_VERSION_ENV} is not supported; Codex CLI wire version is resolved dynamically "
            f"from npm {CODEX_NPM_PACKAGE_NAME}"
        )


def resolve_codex_cli_version(
    resolver: CodexVersionResolver | CodexVersionProvider | None = None,
) -> str:
    validate_codex_cli_version_environment()
    target = default_codex_version_resolver if resolver is None else resolver
    if isinstance(target, CodexVersionResolver):
        return target.resolve()
    if callable(target):
        return validate_codex_version(target(), source="Codex version resolver")
    raise ChatGPTOAuthCodexVersionInvalidError(
        "version_resolver must be a CodexVersionResolver or callable returning a version string"
    )


def codex_cli_headers_for_version(
    version: str | None,
    *,
    codex_as_api_version: str | None = None,
) -> dict[str, str]:
    effective_package_version = __version__ if codex_as_api_version is None else codex_as_api_version
    return _codex_version_headers_for_version(
        cast(str, version),
        codex_as_api_version=effective_package_version,
    )


def _codex_cli_headers(client_version: str | None = None) -> dict[str, str]:
    resolved = resolve_codex_cli_version() if client_version is None else client_version
    return codex_cli_headers_for_version(resolved)


def _codex_os_info() -> str:
    return f"{_codex_os_name()} {platform.release() or 'unknown'}; {platform.machine() or 'unknown'}"


def _codex_os_name() -> str:
    system = platform.system()
    if system == "Darwin":
        return "Mac OS"
    return system or "unknown"


def _sanitize_header_value(value: str) -> str:
    return "".join(ch if " " <= ch <= "~" else "_" for ch in value)


PINNED_CODEX_CLI_VERSION = CODEX_COMPATIBILITY_VERSION


def _normalize_base_url(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("base_url must be a non-empty HTTP(S) URL")
    if value != value.strip():
        raise ValueError("base_url must not contain surrounding whitespace")
    if any(character.isspace() or unicodedata.category(character) == "Cc" for character in value):
        raise ValueError("base_url must not contain whitespace or control characters")
    if re.search(r"%(?![0-9A-Fa-f]{2})", value):
        raise ValueError("base_url contains an invalid percent escape")
    try:
        parsed = urllib.parse.urlsplit(value)
        _ = parsed.port
    except (TypeError, ValueError) as exc:
        raise ValueError("base_url must be a valid HTTP(S) URL") from exc
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname is None
        or parsed.username is not None
        or parsed.password is not None
        or bool(parsed.query)
        or bool(parsed.fragment)
    ):
        raise ValueError("base_url must be an HTTP(S) URL without credentials, query, or fragment")
    return value.rstrip("/")

MAX_TRANSCRIBE_RESPONSE_BYTES = 64 * 1024


def _derive_transcribe_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/codex"):
        base = base[: -len("/codex")]
    elif (
        base in {"https://chatgpt.com", "https://chat.openai.com"}
        or base.startswith(
            (
                "https://chatgpt.com/",
                "https://chatgpt.com:",
                "https://chat.openai.com/",
                "https://chat.openai.com:",
            )
        )
    ) and "/backend-api" not in base:
        base = f"{base}/backend-api"
    return f"{base}/transcribe"


def _validate_header_token(value: str, field: str) -> str:
    if not isinstance(value, str) or not value or not all("!" <= char <= "~" for char in value):
        raise ChatGPTOAuthInvalidRequestError(f"{field} must contain only visible ASCII characters without spaces")
    return value


def _response_socket(response: Any) -> Any | None:
    stream = response
    for _ in range(2):
        buffered = getattr(stream, "fp", None)
        raw = getattr(buffered, "raw", None)
        sock = getattr(raw, "_sock", None)
        if sock is not None:
            return sock
        if buffered is None:
            break
        stream = buffered
    return None


def _read_response_before_deadline(response: Any, deadline: float, *, max_bytes: int | None = None) -> bytes:
    sock = _response_socket(response)
    read1 = getattr(response, "read1", None)
    if sock is None or not callable(read1):
        if max_bytes is None:
            body = cast(bytes, response.read())
        else:
            try:
                body = cast(bytes, response.read(max_bytes + 1))
            except TypeError:
                body = cast(bytes, response.read())
        if time.monotonic() >= deadline:
            raise TimeoutError("upstream response body exceeded its total deadline")
        if max_bytes is not None and len(body) > max_bytes:
            raise ChatGPTOAuthProtocolError("ChatGPT OAuth transcription response exceeded 64 KiB")
        return body

    chunks: list[bytes] = []
    total_read = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("upstream response body exceeded its total deadline")
        sock.settimeout(remaining)
        read_size = 64 * 1024 if max_bytes is None else min(64 * 1024, max_bytes + 1 - total_read)
        chunk = cast(bytes, read1(read_size))
        if not chunk:
            return b"".join(chunks)
        total_read += len(chunk)
        if max_bytes is not None and total_read > max_bytes:
            raise ChatGPTOAuthProtocolError("ChatGPT OAuth transcription response exceeded 64 KiB")
        chunks.append(chunk)
        if callable(getattr(response, "isclosed", None)) and response.isclosed():
            return b"".join(chunks)

def _http_error_body(
    exc: urllib.error.HTTPError,
    token_values: tuple[str | None, ...],
    *,
    deadline: float | None = None,
) -> str:
    try:
        raw = exc.read() if deadline is None else _read_response_before_deadline(exc, deadline)
        body = raw.decode("utf-8", "replace")
    except (OSError, ValueError, TimeoutError, http.client.HTTPException):
        return "could not read upstream error body"
    finally:
        exc.close()
    return redact_text(body, *token_values)


def _redact_failure_event(
    value: Any,
    token_values: tuple[str | None, ...],
) -> Any:
    if isinstance(value, str):
        return redact_text(value, *token_values)
    if isinstance(value, list):
        return [_redact_failure_event(item, token_values) for item in value]
    if isinstance(value, dict):
        return {key: _redact_failure_event(item, token_values) for key, item in value.items()}
    return value


def codex_session_headers(payload: dict[str, Any]) -> dict[str, str]:
    """Session headers the official Codex CLI sends on every Responses request.

    The ChatGPT Codex backend does not reuse its prompt cache from
    ``prompt_cache_key`` alone: measured 2026-10-27, an identical 7k-token prefix
    read 0 cached tokens on every request without these headers and 7,296 with them.
    """
    metadata = payload.get("client_metadata")
    if not isinstance(metadata, dict):
        metadata = {}

    def header_value(value: Any) -> str | None:
        if not isinstance(value, str) or not (trimmed := value.strip(" ")):
            return None
        if value.isascii() and value == trimmed:
            return value
        return hashlib.sha256(f"codex-as-api:session-header:{value}".encode()).hexdigest()

    session_id = header_value(metadata.get("session_id")) or header_value(payload.get("prompt_cache_key"))
    if session_id is None:
        return {}
    thread_id = header_value(metadata.get("thread_id")) or session_id
    return {"session-id": session_id, "thread-id": thread_id, "x-client-request-id": thread_id}


class ChatGPTOAuthProvider:
    name: str = "chatgpt_oauth"
    provider_namespace: str = "agent.provider.chatgpt_oauth"
    supports_prompt_cache_key: bool = True

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str = CHATGPT_OAUTH_DEFAULT_BASE_URL,
        auth_json_path: str | None = None,
        timeout: float | None = None,
        catalog_timeout: float | None = None,
        catalog_ttl: float | None = None,
        version_resolver: CodexVersionResolver | CodexVersionProvider | None = None,
    ) -> None:
        validate_codex_cli_version_environment()
        validate_auth_environment()
        validate_model_capability_environment()
        if version_resolver is not None and not (
            isinstance(version_resolver, CodexVersionResolver) or callable(version_resolver)
        ):
            raise ChatGPTOAuthCodexVersionInvalidError(
                "version_resolver must be a CodexVersionResolver or callable returning a version string"
            )
        if model is not None and (not isinstance(model, str) or not model.strip() or model != model.strip()):
            raise ValueError("model must be a non-empty string when provided")
        if auth_json_path is not None and not auth_json_path.strip():
            raise ValueError("auth_json_path must be a non-empty string")
        self.model = model
        self.base_url = _normalize_base_url(base_url)
        self.auth_json_path = auth_json_path
        self.timeout = (
            CHATGPT_OAUTH_DEFAULT_TIMEOUT if timeout is None else _validate_positive_finite(timeout, "timeout")
        )
        if catalog_timeout is None and "CODEX_AS_API_CATALOG_TIMEOUT_SECONDS" in os.environ:
            catalog_timeout = float(os.environ["CODEX_AS_API_CATALOG_TIMEOUT_SECONDS"])
        self.catalog_timeout = (
            DEFAULT_MODEL_CATALOG_TIMEOUT_SECONDS
            if catalog_timeout is None
            else _validate_positive_finite(catalog_timeout, "catalog_timeout")
        )
        self.catalog_ttl = (
            DEFAULT_MODEL_CATALOG_TTL_SECONDS
            if catalog_ttl is None
            else _validate_positive_finite(catalog_ttl, "catalog_ttl")
        )
        self.api_key = None
        self._version_resolver: CodexVersionResolver | CodexVersionProvider = (
            default_codex_version_resolver if version_resolver is None else version_resolver
        )
        self._active_response_lock = threading.RLock()
        self._cancel_epoch = 0
        self._active_responses: set[_SseRequest] = set()
        self._model_catalog_cache = ModelCatalogCache()
        self._catalog_request: ContextVar[_RegisterCancel | None] = ContextVar("catalog_request", default=None)
        self._response_chains = _ResponseChainStore(self._active_response_lock)

    def _resolve_client_version(self) -> str:
        return resolve_codex_cli_version(self._version_resolver)

    def cancel_current_requests(self) -> None:
        with self._active_response_lock:
            self._cancel_epoch += 1
            responses, self._active_responses = self._active_responses, set()
        failures: list[Exception] = []
        for response in responses:
            try:
                response.close_transport()
            except Exception as exc:  # noqa: BLE001 - close every active response before reporting
                failures.append(exc)
        # Releasing a pin can wait for the chain store. Wake every socket first.
        for response in responses:
            response.release_sources()
        if failures:
            raise RuntimeError(
                f"failed to close {len(failures)} active response(s); first failure: {failures[0]}"
            ) from failures[0]

    def _sse_request(self, delivery: _ResponseDelivery | None = None) -> _SseRequest:
        with self._active_response_lock:
            state = _SseRequest(self._cancel_epoch, defer_commit=delivery is not None)
            if delivery is not None:
                delivery.state = state
            return state

    def _cancel_sse_request(self, state: _SseRequest) -> None:
        with self._active_response_lock:
            state.cancelled = True
            self._active_responses.discard(state)
        try:
            state.close_transport()
        finally:
            state.release_sources()

    def _check_sse_active(self, state: _SseRequest) -> None:
        with self._active_response_lock:
            if state.cancelled or state.epoch != self._cancel_epoch:
                raise ChatGPTOAuthError("ChatGPT OAuth SSE stream cancelled")

    @contextmanager
    def _active_sse(
        self, state: _SseRequest, sources: _VerifiedSources | None = None,
    ) -> Iterator[_SseRequest]:
        try:
            with self._active_response_lock:
                self._check_sse_active(state)
                state.sources = sources
                self._active_responses.add(state)
            yield state
        finally:
            if state.pending is None:
                with self._active_response_lock:
                    self._active_responses.discard(state)
                if sources is not None:
                    sources.release()

    def _track_sse_transport(self, state: _SseRequest, transport: Any) -> None:
        with self._active_response_lock:
            self._check_sse_active(state)
            state.transport = transport

    def _complete_response(
        self, state: _SseRequest, prepared: PreparedChatRequest, response: dict[str, Any], output: list[dict[str, Any]],
    ) -> None:
        if state.defer_commit:
            state.pending = prepared, response, output
        else:
            self._commit_response(state, prepared, response, output)

    def _commit_response(
        self, state: _SseRequest, prepared: PreparedChatRequest, response: dict[str, Any], output: list[dict[str, Any]],
        *, provenance_only: bool = False,
    ) -> None:
        try:
            self._response_chains.commit(
                response["id"], prepared.replay_input, output,
                account_id=prepared.snapshot.account_id,
                comp_hash=prepared.capability.comp_hash,
                request_model=response.get("model") or prepared.capability.slug,
                verified_sources=prepared.verified_sources,
                check_active=lambda: self._check_sse_active(state),
                provenance_only=provenance_only,
            )
        finally:
            prepared.verified_sources.release()

    def _resolve_responses_model(
        self, requested: str | None, state: _SseRequest,
    ) -> tuple[ModelCatalogSnapshot, ModelCapability]:
        def subscribe(cancel: Callable[[], None]) -> None:
            with self._active_response_lock:
                self._check_sse_active(state)
                state.cancel_catalog = cancel

        with self._active_sse(state):
            token = self._catalog_request.set(subscribe)
            try:
                return self.resolve_model(requested)
            finally:
                self._catalog_request.reset(token)
                state.cancel_catalog = None

    def get_model_catalog(self) -> ModelCatalogSnapshot:
        token = token_for_request(self.auth_json_path)
        version = self._resolve_client_version()
        key = (token.account_id, self.base_url, version)
        return self._model_catalog_cache._get(
            key, lambda track: self._fetch_model_catalog(token, version, track), self.catalog_ttl,
            self._catalog_request.get(),
        )

    def resolve_model(
        self,
        requested: str | None = None,
        *,
        anthropic_facade: bool = False,
        snapshot: ModelCatalogSnapshot | None = None,
    ) -> tuple[ModelCatalogSnapshot, ModelCapability]:
        if requested is not None and (
            not isinstance(requested, str) or not requested or requested != requested.strip()
        ):
            raise ChatGPTOAuthInvalidRequestError("model must be a non-empty string without surrounding whitespace")
        catalog = snapshot or self.get_model_catalog()
        capability = resolve_model(
            catalog,
            requested,
            self.model,
            anthropic_facade=anthropic_facade,
        )
        return catalog, capability

    def _fetch_model_catalog(
        self, initial_token: Any, version: str, track: _RegisterCancel | None = None,
    ) -> CatalogLoadResult:
        def track_socket(sock: socket.socket) -> None:
            if track is not None:
                track(lambda: _close_transport(sock))

        token = initial_token
        initial_account_id = initial_token.account_id
        token_values: tuple[str | None, ...] = (None,)
        query = urllib.parse.urlencode({"client_version": version})
        url = f"{self.base_url}/models?{query}"
        for attempt in range(2):
            headers = self._headers(token, client_version=version)
            headers["Accept"] = "application/json"
            token_values = (token.access_token, token.refresh_token, token.id_token, token.account_id)
            request = _TrackedRequest(url, headers=headers, method="GET")
            request.track_socket = track_socket
            deadline = time.monotonic() + self.catalog_timeout
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("model catalog request exceeded its total deadline")
                with _urlopen_no_redirect(request, timeout=remaining) as response:
                    try:
                        document = strict_json_loads(_read_response_before_deadline(response, deadline))
                    except (UnicodeDecodeError, ValueError) as exc:
                        raise ChatGPTOAuthCatalogUnavailableError(
                            f"model catalog returned invalid JSON: {exc}"
                        ) from exc
                    return CatalogLoadResult(
                        document=document,
                        etag=response.headers.get("ETag"),
                    )
            except urllib.error.HTTPError as exc:
                if exc.code == 401 and attempt == 0:
                    exc.close()
                    token = refresh_after_unauthorized(token)
                    if token.account_id != initial_account_id:
                        raise ChatGPTOAuthRefreshError(
                            "authenticated account changed during model catalog refresh"
                        ) from exc
                    continue
                redacted = _http_error_body(exc, token_values, deadline=deadline)
                if exc.code == 401:
                    raise ChatGPTOAuthUpstreamError(
                        exc.code,
                        f"ChatGPT OAuth model catalog authentication failed after credential refresh: {redacted}",
                    ) from exc
                raise ChatGPTOAuthUpstreamError(
                    exc.code,
                    f"ChatGPT OAuth model catalog request failed: HTTP {exc.code}: {redacted}",
                    exc.headers.get("Retry-After") if exc.headers else None,
                ) from exc
            except ChatGPTOAuthError:
                raise
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                raise ChatGPTOAuthCatalogUnavailableError(
                    f"ChatGPT OAuth model catalog request failed: {redact_text(str(exc), *token_values)}"
                ) from exc
        raise AssertionError("unreachable model catalog retry state")

    def preflight_chat(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        tools: Sequence[ToolSchema] | None = None,
        tool_choice: str | dict | None = None,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        reasoning_summary: str | None = None,
        allow_disabled_fallback: bool = False,
        max_tokens: int | None = None,
        stop: Sequence[str] | None = None,
        prompt_cache_key: str | None = None,
        previous_response_id: str | None = None,
        service_tier: str | None = None,
        text: dict | None = None,
        client_metadata: dict[str, str] | None = None,
        codex_metadata: bool | None = None,
        responses_lite: bool | str | None = None,
        parallel_tool_calls: bool | None = None,
        safety_identifier: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        verbosity: str | None = None,
        _resolved_model: tuple[ModelCatalogSnapshot, ModelCapability] | None = None,
        _delivery: _ResponseDelivery | None = None,
    ) -> PreparedChatRequest:
        """Prepare and validate one request without opening an upstream stream."""
        prepared = self._prepare_responses_request(
            messages,
            model=model,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            reasoning_mode=reasoning_mode,
            reasoning_context=reasoning_context,
            reasoning_summary=reasoning_summary,
            allow_disabled_fallback=allow_disabled_fallback,
            max_tokens=max_tokens,
            stop=stop,
            prompt_cache_key=prompt_cache_key,
            previous_response_id=previous_response_id,
            service_tier=service_tier,
            text=text,
            client_metadata=client_metadata,
            codex_metadata=codex_metadata,
            responses_lite=responses_lite,
            parallel_tool_calls=parallel_tool_calls,
            safety_identifier=safety_identifier,
            prompt_cache_options=prompt_cache_options,
            verbosity=verbosity,
            _resolved_model=_resolved_model,
        )
        if _delivery is not None:
            self._sse_request(_delivery).sources = prepared.verified_sources
        return prepared

    def chat(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        tools: Sequence[ToolSchema] | None = None,
        tool_choice: str | dict | None = None,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        reasoning_summary: str | None = None,
        allow_disabled_fallback: bool = False,
        max_tokens: int | None = None,
        stop: Sequence[str] | None = None,
        prompt_cache_key: str | None = None,
        subagent: str | None = None,
        memgen_request: bool | None = None,
        previous_response_id: str | None = None,
        service_tier: str | None = None,
        text: dict | None = None,
        client_metadata: dict[str, str] | None = None,
        codex_metadata: bool | None = None,
        responses_lite: bool | str | None = None,
        parallel_tool_calls: bool | None = None,
        safety_identifier: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        verbosity: str | None = None,
        _prepared_request: PreparedChatRequest | None = None,
        _sse_request: _SseRequest | None = None,
    ) -> AssistantResponse:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        reasoning_items: list[dict[str, Any]] = []
        tool_calls: list[ToolCall] = []
        finish_reason: str | None = None
        saw_finish = False
        raw_events: list[dict[str, Any]] = []
        usage: Usage | None = None
        response_id: str | None = None
        tool_call_ids: set[str] = set()
        for event in self.chat_stream(
            messages,
            model=model,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            reasoning_mode=reasoning_mode,
            reasoning_context=reasoning_context,
            reasoning_summary=reasoning_summary,
            allow_disabled_fallback=allow_disabled_fallback,
            max_tokens=max_tokens,
            stop=stop,
            prompt_cache_key=prompt_cache_key,
            subagent=subagent,
            memgen_request=memgen_request,
            previous_response_id=previous_response_id,
            service_tier=service_tier,
            text=text,
            client_metadata=client_metadata,
            codex_metadata=codex_metadata,
            responses_lite=responses_lite,
            parallel_tool_calls=parallel_tool_calls,
            safety_identifier=safety_identifier,
            prompt_cache_options=prompt_cache_options,
            verbosity=verbosity,
            _prepared_request=_prepared_request,
            _sse_request=_sse_request,
        ):
            raw_events.append(dict(event))
            if event.get("type") == "content":
                content_parts.append(_required_event_text(event, "content"))
            elif event.get("type") in {"reasoning_delta", "reasoning_raw_delta"}:
                reasoning_parts.append(_required_event_text(event, str(event["type"])))
            elif event.get("type") == "reasoning_item":
                raw_item = event.get("item")
                if not isinstance(raw_item, dict) or raw_item.get("type") != "reasoning":
                    raise ChatGPTOAuthProtocolError("reasoning_item event requires a reasoning item object")
                _validate_response_output_item(raw_item)
                item_entry = deepcopy(raw_item)
                event_model = event.get("model")
                if event_model is not None:
                    if not isinstance(event_model, str) or not event_model:
                        raise ChatGPTOAuthProtocolError("reasoning_item event model must be a non-empty string")
                    reasoning_items.append({"model": event_model, "item": item_entry})
                else:
                    reasoning_items.append({"item": item_entry})
            elif event.get("type") == "tool_call":
                event_id = event.get("id")
                event_name = event.get("name")
                event_arguments = event.get("arguments")
                if not isinstance(event_id, str):
                    raise ChatGPTOAuthProtocolError("tool_call event requires a string id")
                if not isinstance(event_name, str):
                    raise ChatGPTOAuthProtocolError("tool_call event requires a string name")
                if not isinstance(event_arguments, str):
                    raise ChatGPTOAuthProtocolError("tool_call event arguments must be a string")
                if event_id in tool_call_ids:
                    raise ChatGPTOAuthProtocolError(f"provider response contains duplicate call_id {event_id!r}")
                tool_call_ids.add(event_id)
                tool_calls.append(ToolCall(id=event_id, name=event_name, arguments=event_arguments))
            elif event.get("type") == "finish":
                saw_finish = True
                event_finish_reason = event.get("finish_reason")
                if event_finish_reason is not None and (
                    not isinstance(event_finish_reason, str) or not event_finish_reason
                ):
                    raise ChatGPTOAuthProtocolError("finish event finish_reason must be non-empty or null")
                finish_reason = event_finish_reason
                if isinstance(event.get("reasoning_content"), str):
                    reasoning_parts = [str(event["reasoning_content"])]
                usage = _usage_from_response(event.get("usage"))
                event_response_id = event.get("response_id")
                if not isinstance(event_response_id, str) or not event_response_id:
                    raise ChatGPTOAuthProtocolError("finish event requires a non-empty response_id")
                response_id = event_response_id
        if not saw_finish or response_id is None:
            raise ChatGPTOAuthProtocolError("provider stream ended without a complete finish event")
        return AssistantResponse(
            content="".join(content_parts),
            tool_calls=tuple(tool_calls),
            finish_reason=finish_reason,
            usage=usage,
            reasoning_content="".join(reasoning_parts) or None,
            response_id=response_id,
            raw={"events": _compact_raw_events(raw_events)},
            reasoning_items=tuple(reasoning_items),
        )

    def chat_stream(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        tools: Sequence[ToolSchema] | None = None,
        tool_choice: str | dict | None = None,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        reasoning_summary: str | None = None,
        allow_disabled_fallback: bool = False,
        max_tokens: int | None = None,
        stop: Sequence[str] | None = None,
        prompt_cache_key: str | None = None,
        subagent: str | None = None,
        memgen_request: bool | None = None,
        previous_response_id: str | None = None,
        service_tier: str | None = None,
        text: dict | None = None,
        client_metadata: dict[str, str] | None = None,
        codex_metadata: bool | None = None,
        responses_lite: bool | str | None = None,
        parallel_tool_calls: bool | None = None,
        safety_identifier: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        verbosity: str | None = None,
        _prepared_request: PreparedChatRequest | None = None,
        _sse_request: _SseRequest | None = None,
    ) -> Iterator[dict[str, Any]]:
        state = _sse_request or self._sse_request()
        if _prepared_request is None:
            prepared = self._prepare_responses_request(
                messages,
                model=model,
                tools=tools,
                tool_choice=tool_choice,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                reasoning_mode=reasoning_mode,
                reasoning_context=reasoning_context,
                reasoning_summary=reasoning_summary,
                allow_disabled_fallback=allow_disabled_fallback,
                stop=stop,
                prompt_cache_key=prompt_cache_key,
                max_tokens=max_tokens,
                previous_response_id=previous_response_id,
                service_tier=service_tier,
                text=text,
                client_metadata=client_metadata,
                codex_metadata=codex_metadata,
                responses_lite=responses_lite,
                parallel_tool_calls=parallel_tool_calls,
                safety_identifier=safety_identifier,
                prompt_cache_options=prompt_cache_options,
                verbosity=verbosity,
            )
        else:
            prepared = _prepared_request
        yield from self._stream_chat_payload(prepared, subagent, memgen_request, state)

    def _stream_chat_payload(
        self, prepared: PreparedChatRequest, subagent: str | None, memgen_request: bool | None,
        state: _SseRequest | None = None,
    ) -> Iterator[dict[str, Any]]:
        with self._active_sse(state or self._sse_request(), prepared.verified_sources) as state:
            payload = deepcopy(prepared.payload)
            extra_headers = _responses_transport_headers(payload, catalog_key=prepared.snapshot.key, sse_request=state)
            if subagent is not None:
                extra_headers["x-openai-subagent"] = _validate_header_token(subagent, "subagent")
            if memgen_request is not None:
                extra_headers["x-openai-memgen-request"] = "true" if memgen_request else "false"
            with closing(self._post_sse("/responses", payload, extra_headers=extra_headers)) as events:
                for event in self._chat_events(prepared, state, events):
                    self._check_sse_active(state)
                    yield event
                    self._check_sse_active(state)

    def _chat_events(
        self, prepared: PreparedChatRequest, state: _SseRequest, events: Generator[dict[str, Any], None, None],
    ) -> Iterator[dict[str, Any]]:
        final_output: list[dict[str, Any]] = []
        reasoning_summary_parts: list[str] = []
        reasoning_raw_parts: list[str] = []
        current_item_summary_parts: list[str] = []
        current_item_raw_parts: list[str] = []
        active_reasoning_item_id: str | None = None
        saw_current_item_summary_delta = False
        saw_current_item_raw_delta = False
        streamed_text_parts: list[str] = []
        yielded_web_search_ids: set[str] = set()
        yielded_tool_call_ids: set[str] = set()
        saw_text_delta = False
        saw_reasoning_summary_delta = False
        saw_reasoning_raw_delta = False
        saw_function_tool_call = False
        for event in events:
            _validate_response_event(event)
            self._check_sse_active(state)
            typ = event.get("type")
            if typ == "response.output_item.added":
                item = event.get("item")
                if isinstance(item, dict) and item.get("type") == "reasoning":
                    if (
                        saw_current_item_summary_delta
                        or saw_current_item_raw_delta
                        or active_reasoning_item_id is not None
                    ):
                        raise ChatGPTOAuthProtocolError(
                            "response.output_item.added reasoning item started before prior reasoning item completed"
                        )
                    added_id = item.get("id")
                    if added_id == "":
                        raise ChatGPTOAuthProtocolError("reasoning id must be a non-empty string or null")
                    if isinstance(added_id, str) and added_id:
                        active_reasoning_item_id = added_id
            elif typ == "response.output_text.delta":
                delta = event.get("delta")
                if not isinstance(delta, str):
                    raise ChatGPTOAuthProtocolError("response.output_text.delta requires a string delta")
                if delta:
                    saw_text_delta = True
                    streamed_text_parts.append(delta)
                    yield {"type": "content", "text": delta}
            elif typ == "response.output_item.done":
                item = event.get("item")
                if not isinstance(item, dict):
                    raise ChatGPTOAuthProtocolError("response.output_item.done must contain an object item")
                if item.get("type") == "image_generation_call":
                    raise ChatGPTOAuthProtocolError("image_generation_call cannot be represented by normal chat")
                final_output.append(item)
                if item.get("type") == "reasoning":
                    raw_item_id = item.get("id")
                    if raw_item_id == "":
                        raise ChatGPTOAuthProtocolError("reasoning id must be a non-empty string or null")
                    item_id = raw_item_id if isinstance(raw_item_id, str) and raw_item_id else None
                    if active_reasoning_item_id is not None and item_id != active_reasoning_item_id:
                        raise ChatGPTOAuthProtocolError(
                            "response.output_item.done reasoning id does not match streamed reasoning deltas"
                        )
                    item_summary, item_raw = reasoning_parts_from_response_items([item])
                    if saw_current_item_summary_delta:
                        if "".join(current_item_summary_parts) != item_summary:
                            raise ChatGPTOAuthProtocolError(
                                "response.completed reasoning summary does not match streamed reasoning summary"
                            )
                    elif item_summary:
                        saw_reasoning_summary_delta = True
                        reasoning_summary_parts.append(item_summary)
                        fallback_summary_event: dict[str, Any] = {
                            "type": "reasoning_delta",
                            "text": item_summary,
                        }
                        if item_id is not None:
                            fallback_summary_event["item_id"] = item_id
                        yield fallback_summary_event
                    if saw_current_item_raw_delta:
                        if "".join(current_item_raw_parts) != item_raw:
                            raise ChatGPTOAuthProtocolError(
                                "response.completed reasoning content does not match streamed reasoning content"
                            )
                    elif item_raw:
                        saw_reasoning_raw_delta = True
                        reasoning_raw_parts.append(item_raw)
                        fallback_raw_event: dict[str, Any] = {
                            "type": "reasoning_raw_delta",
                            "text": item_raw,
                        }
                        if item_id is not None:
                            fallback_raw_event["item_id"] = item_id
                        yield fallback_raw_event
                    yield {
                        "type": "reasoning_item",
                        "item": _normalize_completed_reasoning_item(item),
                        "model": prepared.capability.slug,
                    }
                    active_reasoning_item_id = None
                    current_item_summary_parts = []
                    current_item_raw_parts = []
                    saw_current_item_summary_delta = False
                    saw_current_item_raw_delta = False
                tool = _tool_call_from_response_item(item)
                if tool is not None:
                    if tool.id in yielded_tool_call_ids:
                        raise ChatGPTOAuthProtocolError(
                            f"provider response contains duplicate call_id {tool.id!r}"
                        )
                    saw_function_tool_call = True
                    yielded_tool_call_ids.add(tool.id)
                    yield {"type": "tool_call", "id": tool.id, "name": tool.name, "arguments": tool.arguments}
                web_search = _web_search_event_from_response_item(item)
                if web_search is not None:
                    yielded_web_search_ids.add(str(web_search["id"]))
                    yield web_search
            elif typ == "response.reasoning_summary_part.added":
                event_item_id = event.get("item_id")
                if isinstance(event_item_id, str) and event_item_id:
                    if active_reasoning_item_id is not None and event_item_id != active_reasoning_item_id:
                        raise ChatGPTOAuthProtocolError(
                            "reasoning summary part item_id does not match active reasoning item"
                        )
                    active_reasoning_item_id = event_item_id
                section_event: dict[str, Any] = {
                    "type": "reasoning_section_break",
                    "summary_index": event.get("summary_index"),
                }
                if active_reasoning_item_id is not None:
                    section_event["item_id"] = active_reasoning_item_id
                yield section_event
            elif typ == "response.reasoning_summary_text.delta":
                delta = event.get("delta")
                if not isinstance(delta, str):
                    raise ChatGPTOAuthProtocolError("response.reasoning_summary_text.delta requires a string delta")
                event_item_id = event.get("item_id")
                if isinstance(event_item_id, str) and event_item_id:
                    if active_reasoning_item_id is not None and event_item_id != active_reasoning_item_id:
                        raise ChatGPTOAuthProtocolError(
                            "reasoning summary delta item_id does not match active reasoning item"
                        )
                    active_reasoning_item_id = event_item_id
                saw_reasoning_summary_delta = True
                saw_current_item_summary_delta = True
                reasoning_summary_parts.append(delta)
                current_item_summary_parts.append(delta)
                if delta:
                    delta_event: dict[str, Any] = {
                        "type": "reasoning_delta",
                        "text": delta,
                        "summary_index": event.get("summary_index"),
                    }
                    if active_reasoning_item_id is not None:
                        delta_event["item_id"] = active_reasoning_item_id
                    yield delta_event
            elif typ == "response.reasoning_summary_text.done":
                event_item_id = event.get("item_id")
                if isinstance(event_item_id, str) and event_item_id:
                    if active_reasoning_item_id is not None and event_item_id != active_reasoning_item_id:
                        raise ChatGPTOAuthProtocolError(
                            "reasoning summary done item_id does not match active reasoning item"
                        )
                    active_reasoning_item_id = event_item_id
            elif typ == "response.reasoning_text.delta":
                delta = event.get("delta")
                if not isinstance(delta, str):
                    raise ChatGPTOAuthProtocolError("response.reasoning_text.delta requires a string delta")
                event_item_id = event.get("item_id")
                if isinstance(event_item_id, str) and event_item_id:
                    if active_reasoning_item_id is not None and event_item_id != active_reasoning_item_id:
                        raise ChatGPTOAuthProtocolError(
                            "reasoning text delta item_id does not match active reasoning item"
                        )
                    active_reasoning_item_id = event_item_id
                saw_reasoning_raw_delta = True
                saw_current_item_raw_delta = True
                reasoning_raw_parts.append(delta)
                current_item_raw_parts.append(delta)
                if delta:
                    raw_delta_event: dict[str, Any] = {
                        "type": "reasoning_raw_delta",
                        "text": delta,
                        "content_index": event.get("content_index"),
                    }
                    if active_reasoning_item_id is not None:
                        raw_delta_event["item_id"] = active_reasoning_item_id
                    yield raw_delta_event
            elif typ == "response.incomplete":
                raise ChatGPTOAuthUpstreamError(
                    None,
                    response_failure_message(event, "incomplete"),
                )
            elif typ == "response.completed":
                response = event["response"]
                usage = response.get("usage")
                display_output = deepcopy(final_output)
                for item in display_output:
                    tool = _tool_call_from_response_item(item)
                    if tool is not None and tool.id not in yielded_tool_call_ids:
                        yielded_tool_call_ids.add(tool.id)
                        saw_function_tool_call = True
                        yield {
                            "type": "tool_call",
                            "id": tool.id,
                            "name": tool.name,
                            "arguments": tool.arguments,
                        }
                    web_search = _web_search_event_from_response_item(item)
                    if web_search is not None and str(web_search["id"]) not in yielded_web_search_ids:
                        yielded_web_search_ids.add(str(web_search["id"]))
                        yield web_search
                final_text = _text_from_response_items(display_output)
                if saw_text_delta and "".join(streamed_text_parts) != final_text:
                    raise ChatGPTOAuthProtocolError(
                        "response.completed output text does not match streamed output text"
                    )
                if not saw_text_delta and final_text:
                    saw_text_delta = True
                    yield {"type": "content", "text": final_text}
                if saw_current_item_raw_delta and not saw_current_item_summary_delta:
                    raise ChatGPTOAuthProtocolError(
                        "response.completed reasoning content does not match streamed reasoning content"
                    )
                if saw_current_item_summary_delta or active_reasoning_item_id is not None:
                    raise ChatGPTOAuthProtocolError(
                        "response.completed reasoning summary does not match streamed reasoning summary"
                    )
                completed_summary, completed_raw = reasoning_parts_from_response_items(display_output)
                if saw_reasoning_summary_delta and "".join(reasoning_summary_parts) != completed_summary:
                    raise ChatGPTOAuthProtocolError(
                        "response.completed reasoning summary does not match streamed reasoning summary"
                    )
                if saw_reasoning_raw_delta and "".join(reasoning_raw_parts) != completed_raw:
                    raise ChatGPTOAuthProtocolError(
                        "response.completed reasoning content does not match streamed reasoning content"
                    )
                end_turn = response.get("end_turn")
                finish_event: dict[str, Any] = {
                    "type": "finish",
                    "finish_reason": (
                        "tool_calls"
                        if saw_function_tool_call
                        else None
                        if end_turn is False
                        else "stop"
                    ),
                    "reasoning_content": (
                        "".join(reasoning_summary_parts) + "".join(reasoning_raw_parts)
                    ) or None,
                    "response_id": response["id"],
                }
                if usage is not None:
                    finish_event["usage"] = usage
                events.close()
                self._complete_response(state, prepared, response, final_output)
                yield finish_event
                return
        raise ChatGPTOAuthProtocolError("ChatGPT OAuth response stream ended before response.completed")

    def generate_image(
        self,
        prompt: str,
        *,
        model: str | None = None,
        reference_images: Sequence[dict[str, Any]] = (),
        size: str | None = None,
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        responses_lite: bool | str | None = None,
        safety_identifier: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        verbosity: str | None = None,
        _resolved_model: tuple[ModelCatalogSnapshot, ModelCapability] | None = None,
    ) -> list[dict[str, Any]]:
        if not isinstance(prompt, str) or prompt.strip() == "":
            raise ChatGPTOAuthInvalidRequestError("image generation prompt is required")
        content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
        content.extend(_validate_image_content_items(reference_images))
        if size is not None and size != "auto":
            raise ChatGPTOAuthInvalidRequestError("image size is not supported by the ChatGPT Codex OAuth transport")
        snapshot, capability = _resolved_model or self.resolve_model(model)
        if "image" not in capability.input_modalities:
            raise ChatGPTOAuthInvalidRequestError(
                "image generation is not supported by the requested model"
            )
        request_model = capability.slug
        payload = {
            "model": request_model,
            "instructions": (
                "Use the image_generation tool to create the requested image. "
                "Return the generated image through an image_generation_call result."
            ),
            "input": [{"type": "message", "role": "user", "content": content}],
            "tools": [{"type": "image_generation", "output_format": "png"}],
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "stream": True,
            "store": False,
            "include": [],
        }
        _finalize_responses_payload(
            payload,
            capability=capability,
            reasoning_effort=reasoning_effort,
            reasoning_mode=reasoning_mode,
            reasoning_context=reasoning_context,
            responses_lite=responses_lite,
            safety_identifier=safety_identifier,
            prompt_cache_options=prompt_cache_options,
            verbosity=verbosity,
        )
        output_items = self._collect_response_output_items(payload, catalog_key=snapshot.key)
        generated = _image_generations_from_response_items(output_items)
        if not generated:
            raise ChatGPTOAuthProtocolError("image generation response returned no image_generation_call")
        return generated

    def inspect_images(
        self,
        prompt: str,
        *,
        model: str | None = None,
        images: Sequence[dict[str, Any]],
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        responses_lite: bool | str | None = None,
        safety_identifier: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        verbosity: str | None = None,
        _resolved_model: tuple[ModelCatalogSnapshot, ModelCapability] | None = None,
    ) -> str:
        if not isinstance(prompt, str) or prompt.strip() == "":
            raise ChatGPTOAuthInvalidRequestError("image inspection prompt is required")
        content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
        content.extend(_validate_image_content_items(images))
        snapshot, capability = _resolved_model or self.resolve_model(model)
        request_model = capability.slug
        payload = {
            "model": request_model,
            "instructions": "Inspect the attached image(s) and answer the user's review prompt directly.",
            "input": [{"type": "message", "role": "user", "content": content}],
            "tools": [],
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "stream": True,
            "store": False,
            "include": [],
        }
        _finalize_responses_payload(
            payload,
            capability=capability,
            reasoning_effort=reasoning_effort,
            reasoning_mode=reasoning_mode,
            reasoning_context=reasoning_context,
            responses_lite=responses_lite,
            safety_identifier=safety_identifier,
            prompt_cache_options=prompt_cache_options,
            verbosity=verbosity,
        )
        output_items = self._collect_response_output_items(payload, catalog_key=snapshot.key)
        text = _inspection_text_from_response_items(output_items)
        if text == "":
            raise ChatGPTOAuthProtocolError("image inspection response returned empty content")
        return text

    def _collect_response_output_items(
        self,
        payload: dict[str, Any],
        *,
        catalog_key: CatalogKey | None = None,
    ) -> list[dict[str, Any]]:
        output_items: list[dict[str, Any]] = []

        for event in self._post_sse(
            "/responses",
            payload,
            extra_headers=_responses_transport_headers(
                payload,
                catalog_key=catalog_key,
            ),
        ):
            _validate_response_event(event)
            typ = event.get("type")
            if typ == "response.output_item.done":
                output_items.append(event["item"])
            elif typ == "response.incomplete":
                raise ChatGPTOAuthUpstreamError(
                    None,
                    response_failure_message(event, "incomplete"),
                )
            elif typ == "response.completed":
                return output_items
        raise ChatGPTOAuthProtocolError("ChatGPT OAuth response stream ended before response.completed")

    def compact_messages(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        tools: Sequence[ToolSchema] | None = None,
        reasoning_effort: str | None = None,
        reasoning_summary: str | None = None,
        allow_disabled_fallback: bool = False,
        responses_lite: bool | str | None = None,
        previous_response_id: str | None = None,
        prompt_cache_key: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        service_tier: str | None = None,
        text: dict[str, Any] | None = None,
        verbosity: str | None = None,
        _resolved_model: tuple[ModelCatalogSnapshot, ModelCapability] | None = None,
    ) -> str:
        snapshot, capability = _resolved_model or self.resolve_model(model)
        request_model = capability.slug
        base_instructions, input_items = _split_instructions_and_input(
            messages,
            backend_model=request_model,
        )
        input_items, verified_sources = self._response_chains.resolve(
            previous_response_id, account_id=snapshot.account_id, current_comp_hash=capability.comp_hash,
            request_input=input_items,
        )
        verified_sources.release()
        tools_payload = [] if tools is None else [_tool_schema_to_response_dict(tool) for tool in tools]
        payload = {
            "model": request_model,
            "input": _wire_input(input_items, request_model, verified_sources),
            "tools": tools_payload,
            "parallel_tool_calls": False,
        }
        if base_instructions:
            payload["instructions"] = base_instructions
        if prompt_cache_key is not None:
            payload["prompt_cache_key"] = _session_identifier(prompt_cache_key, "prompt_cache_key")
        _finalize_responses_payload(
            payload,
            capability=capability,
            reasoning_effort=reasoning_effort,
            reasoning_summary=reasoning_summary,
            allow_disabled_fallback=allow_disabled_fallback,
            service_tier=service_tier,
            text=text,
            verbosity=verbosity,
            responses_lite=responses_lite,
            include_encrypted_content=False,
            prompt_cache_options=prompt_cache_options,
        )
        data = self._post_json(
            "/responses/compact",
            payload,
            extra_headers=_responses_transport_headers(
                payload,
                catalog_key=snapshot.key,
            ),
        )
        output = data.get("output")
        if not isinstance(output, list):
            raise ChatGPTOAuthProtocolError("remote compact response missing output array")
        compacted_history = _filter_compacted_history_items(output)
        # Preserve the installed replacement-history items for the ChatGPT OAuth provider. The marker
        # is deliberately not a fallback summary; it is expanded back into Response items later.
        return (
            REMOTE_COMPACTION_MARKER
            + "\n"
            + json.dumps(
                compacted_history,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )

    def create_responses_stream(
        self,
        *,
        model: str | None = None,
        input: object = None,
        instructions: str | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        reasoning_summary: str | None = None,
        allow_disabled_fallback: bool = False,
        prompt_cache_key: str | None = None,
        subagent: str | None = None,
        memgen_request: bool | None = None,
        previous_response_id: str | None = None,
        service_tier: str | None = None,
        text: dict[str, Any] | None = None,
        client_metadata: dict[str, str] | None = None,
        codex_metadata: bool | None = None,
        responses_lite: bool | str | None = None,
        safety_identifier: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        verbosity: str | None = None,
        include: Sequence[str] | None = None,
        _resolved_model: tuple[ModelCatalogSnapshot, ModelCapability] | None = None,
    ) -> Iterator[dict[str, Any]]:
        state = self._sse_request()
        prepared = self._native_responses_payload(
            _sse_request=state,
            model=model,
            input=input,
            instructions=instructions,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            reasoning_effort=reasoning_effort,
            reasoning_mode=reasoning_mode,
            reasoning_context=reasoning_context,
            reasoning_summary=reasoning_summary,
            allow_disabled_fallback=allow_disabled_fallback,
            prompt_cache_key=prompt_cache_key,
            subagent=subagent,
            memgen_request=memgen_request,
            previous_response_id=previous_response_id,
            service_tier=service_tier,
            text=text,
            client_metadata=client_metadata,
            codex_metadata=codex_metadata,
            responses_lite=responses_lite,
            safety_identifier=safety_identifier,
            prompt_cache_options=prompt_cache_options,
            verbosity=verbosity,
            include=include,
            _resolved_model=_resolved_model,
        )
        yield from self._stream_responses_payload(prepared, state)

    def create_response(
        self,
        **kwargs: Any,
    ) -> dict[str, Any]:
        state = kwargs.pop("_sse_request", None) or self._sse_request()
        prepared = self._native_responses_payload(_sse_request=state, **kwargs)
        for event in self._stream_responses_payload(prepared, state):
            if event["type"] == "response.completed":
                completed_response = dict(event["response"])
                if not isinstance(completed_response.get("output_text"), str):
                    completed_response["output_text"] = _text_from_response_items(completed_response["output"])
                return completed_response
        raise ChatGPTOAuthProtocolError("ChatGPT OAuth response stream ended before response.completed")

    def compact_responses(
        self,
        *,
        model: str | None = None,
        input: object = None,
        instructions: str | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        parallel_tool_calls: bool | None = None,
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        reasoning_summary: str | None = None,
        allow_disabled_fallback: bool = False,
        responses_lite: bool | str | None = None,
        previous_response_id: str | None = None,
        prompt_cache_key: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        service_tier: str | None = None,
        text: dict[str, Any] | None = None,
        verbosity: str | None = None,
        _resolved_model: tuple[ModelCatalogSnapshot, ModelCapability] | None = None,
    ) -> dict[str, Any]:
        snapshot, capability = _resolved_model or self.resolve_model(model)
        request_model = capability.slug
        input_items, verified_sources = self._native_replay_input(input, previous_response_id, snapshot, capability)
        verified_sources.release()
        tools_payload = normalize_native_responses_tools(tools)
        if parallel_tool_calls is not None and not isinstance(parallel_tool_calls, bool):
            raise ChatGPTOAuthInvalidRequestError("parallel_tool_calls must be a boolean")
        payload: dict[str, Any] = {
            "model": request_model,
            "input": _wire_input(input_items, request_model, verified_sources),
            "tools": tools_payload,
            "parallel_tool_calls": parallel_tool_calls is True,
        }
        if instructions is not None:
            if not isinstance(instructions, str):
                raise ChatGPTOAuthInvalidRequestError("instructions must be a string when provided")
            if instructions:
                payload["instructions"] = instructions
        if prompt_cache_key is not None:
            payload["prompt_cache_key"] = _session_identifier(prompt_cache_key, "prompt_cache_key")
        _finalize_responses_payload(
            payload,
            capability=capability,
            reasoning_effort=reasoning_effort,
            reasoning_mode=reasoning_mode,
            reasoning_context=reasoning_context,
            reasoning_summary=reasoning_summary,
            allow_disabled_fallback=allow_disabled_fallback,
            service_tier=service_tier,
            text=text,
            verbosity=verbosity,
            responses_lite=responses_lite,
            include_encrypted_content=False,
            prompt_cache_options=prompt_cache_options,
        )
        data = self._post_json(
            "/responses/compact",
            payload,
            extra_headers=_responses_transport_headers(
                payload,
                catalog_key=snapshot.key,
            ),
            catalog_key=snapshot.key,
        )
        output = data.get("output")
        if not isinstance(output, list):
            raise ChatGPTOAuthProtocolError("remote compact response missing output array")
        compacted_output: list[dict[str, Any]] = []
        for index, item in enumerate(output):
            if not isinstance(item, dict):
                raise ChatGPTOAuthProtocolError(f"remote compact output item {index} must be an object")
            _validate_compacted_history_item(item, index=index, source="output")
            compacted_output.append(item)
        return {
            "object": "response.compaction",
            **data,
            "output": compacted_output,
        }

    def _stream_responses_payload(
        self,
        prepared: PreparedChatRequest,
        state: _SseRequest | None = None,
    ) -> Iterator[dict[str, Any]]:
        with self._active_sse(state or self._sse_request(), prepared.verified_sources) as state:
            payload = prepared.payload
            headers = _responses_transport_headers(
                payload, catalog_key=prepared.snapshot.key, extra_headers=prepared.extra_headers, sse_request=state,
            )
            stream = self._post_sse("/responses", payload, extra_headers=headers, catalog_key=prepared.snapshot.key)
            with closing(stream) as events:
                yield from self._response_events(prepared, state, events)

    def _response_events(
        self, prepared: PreparedChatRequest, state: _SseRequest, events: Generator[dict[str, Any], None, None],
    ) -> Iterator[dict[str, Any]]:
        done: dict[int, dict[str, Any]] = {}
        for event in events:
            _validate_response_event(event)
            self._check_sse_active(state)
            typ = event.get("type")
            if typ not in _RESPONSE_EVENT_TYPES:
                continue
            if typ == "response.output_item.done":
                index = int(event.get("output_index", len(done)))
                if index in done:
                    raise ChatGPTOAuthProtocolError("response.output_item.done has duplicate output_index")
                done[index] = deepcopy(event["item"])
            elif typ == "response.incomplete":
                raise ChatGPTOAuthUpstreamError(
                    None,
                    response_failure_message(event, "incomplete"),
                )
            elif typ == "response.completed":
                response = event["response"]
                raw_output = response.get("output")
                if raw_output is not None and not isinstance(raw_output, list):
                    raise ChatGPTOAuthProtocolError("response.completed response.output must be an array")
                completed_output: list[dict[str, Any]] | None = None
                if raw_output:
                    for item in raw_output:
                        if not isinstance(item, dict):
                            raise ChatGPTOAuthProtocolError("response.output items must be objects")
                        _validate_response_output_item(item)
                    completed_output = raw_output
                    committed_output = completed_output.copy()
                    for index, item in done.items():
                        completed = completed_output[index] if index < len(completed_output) else None
                        sealed_at_completion = (
                            item["type"] == "reasoning"
                            and "encrypted_content" in item
                            and item["encrypted_content"] is None
                            and completed is not None
                            and isinstance(completed.get("encrypted_content"), str)
                        )
                        if completed is None or any(
                            not _json_equal(completed[key], value)
                            if key in completed else not (item["type"] == "reasoning" and key == "model")
                            for key, value in item.items()
                            if not (sealed_at_completion and key == "encrypted_content")
                        ):
                            raise ChatGPTOAuthProtocolError(
                                f"response.output disagrees with output_item.done at index {index}"
                            )
                        if item["type"] == "reasoning" and "model" in item and "model" not in completed:
                            committed_output[index] = {**completed, "model": item["model"]}
                            if sealed_at_completion:
                                completed_output[index] = committed_output[index]
                else:
                    if done and max(done) >= len(done):
                        raise ChatGPTOAuthProtocolError("response.output_item.done has a gap in output_index")
                    committed_output = [done[index] for index in range(len(done))]
                model = response.get("model") or prepared.capability.slug
                completed_response = dict(response)
                if completed_response.get("object") is None:
                    completed_response["object"] = "response"
                completed_response.setdefault("status", "completed")
                completed_response["model"] = model
                completed_response["output"] = (
                    completed_output if completed_output is not None else committed_output
                )
                events.close()
                self._complete_response(state, prepared, response, committed_output)
                yield {**event, "response": completed_response}
                return
            self._check_sse_active(state)
            yield event
            self._check_sse_active(state)
        raise ChatGPTOAuthProtocolError("ChatGPT OAuth response stream ended before response.completed")

    def _set_session_fields(
        self,
        payload: dict[str, Any],
        prompt_cache_key: str | None,
        client_metadata: dict[str, str] | None,
        codex_metadata: bool | None,
    ) -> None:
        if client_metadata is not None:
            if not isinstance(client_metadata, dict) or any(
                not isinstance(k, str) or not isinstance(v, str) for k, v in client_metadata.items()
            ):
                raise ChatGPTOAuthInvalidRequestError(
                    "client_metadata must be an object mapping strings to strings"
                )
            for key in (SESSION_ID_KEY, THREAD_ID_KEY):
                if key in client_metadata:
                    _session_identifier(client_metadata[key], f"client_metadata.{key}")
        metadata = dict(client_metadata) if client_metadata is not None else None
        if resolve_codex_metadata_enabled(codex_metadata):
            try:
                metadata = build_codex_client_metadata(
                    auth_json_path=self.auth_json_path,
                    existing=metadata,
                )
            except ValueError as exc:
                raise ChatGPTOAuthInvalidRequestError(str(exc)) from exc
        if prompt_cache_key is not None:
            payload["prompt_cache_key"] = _session_identifier(prompt_cache_key, "prompt_cache_key")
        elif metadata is not None and SESSION_ID_KEY in metadata:
            payload["prompt_cache_key"] = metadata[SESSION_ID_KEY]
        if metadata is not None:
            payload["client_metadata"] = metadata

    def _native_replay_input(
        self,
        input_value: object,
        previous_response_id: str | None,
        snapshot: ModelCatalogSnapshot,
        capability: ModelCapability,
    ) -> tuple[list[dict[str, Any]], _VerifiedSources]:
        items = _native_replay_items(input_value, allow_empty=previous_response_id is not None)
        return self._response_chains.resolve(
            previous_response_id, account_id=snapshot.account_id, current_comp_hash=capability.comp_hash,
            request_input=items,
        )

    def _native_responses_payload(
        self,
        *,
        model: str | None = None,
        input: object = None,
        instructions: str | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        reasoning_summary: str | None = None,
        allow_disabled_fallback: bool = False,
        prompt_cache_key: str | None = None,
        subagent: str | None = None,
        memgen_request: bool | None = None,
        previous_response_id: str | None = None,
        service_tier: str | None = None,
        text: dict[str, Any] | None = None,
        client_metadata: dict[str, str] | None = None,
        codex_metadata: bool | None = None,
        responses_lite: bool | str | None = None,
        safety_identifier: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        verbosity: str | None = None,
        include: Sequence[str] | None = None,
        _resolved_model: tuple[ModelCatalogSnapshot, ModelCapability] | None = None,
        _sse_request: _SseRequest | None = None,
    ) -> PreparedChatRequest:
        snapshot, capability = _resolved_model or self._resolve_responses_model(
            model, _sse_request or self._sse_request(),
        )
        request_model = capability.slug
        input_items, verified_sources = self._native_replay_input(input, previous_response_id, snapshot, capability)
        try:
            tools_payload = normalize_native_responses_tools(tools)
            if parallel_tool_calls is not None and not isinstance(parallel_tool_calls, bool):
                raise ChatGPTOAuthInvalidRequestError("parallel_tool_calls must be a boolean")
            include_list = list(dict.fromkeys(include or ()))
            if (
                any(tool.get("type") == "web_search" for tool in tools_payload)
                and "web_search_call.action.sources" not in include_list
            ):
                include_list.append("web_search_call.action.sources")
            payload: dict[str, Any] = {
                "model": request_model,
                "input": _wire_input(input_items, request_model, verified_sources),
                "tools": tools_payload,
                "tool_choice": "auto" if tool_choice is None else tool_choice,
                "parallel_tool_calls": parallel_tool_calls is True,
                "stream": True,
                "store": False,
                "include": include_list,
            }
            if instructions is not None:
                if not isinstance(instructions, str):
                    raise ChatGPTOAuthInvalidRequestError("instructions must be a string when provided")
                if instructions:
                    payload["instructions"] = instructions
            self._set_session_fields(payload, prompt_cache_key, client_metadata, codex_metadata)
            _finalize_responses_payload(
                payload,
                capability=capability,
                reasoning_effort=reasoning_effort,
                reasoning_mode=reasoning_mode,
                reasoning_context=reasoning_context,
                reasoning_summary=reasoning_summary,
                allow_disabled_fallback=allow_disabled_fallback,
                text=text,
                verbosity=verbosity,
                service_tier=service_tier,
                responses_lite=responses_lite,
                safety_identifier=safety_identifier,
                prompt_cache_options=prompt_cache_options,
            )
            extra_headers: dict[str, str] = {}
            if subagent is not None:
                if (
                    not isinstance(subagent, str)
                    or not subagent
                    or not all("!" <= character <= "~" for character in subagent)
                ):
                    raise ChatGPTOAuthInvalidRequestError(
                        "subagent must contain only visible ASCII characters without spaces"
                    )
                extra_headers["x-openai-subagent"] = subagent
            if memgen_request is not None:
                if not isinstance(memgen_request, bool):
                    raise ChatGPTOAuthInvalidRequestError("memgen_request must be a boolean when provided")
                extra_headers["x-openai-memgen-request"] = "true" if memgen_request else "false"
            return PreparedChatRequest(
                payload=payload,
                replay_input=tuple(deepcopy(input_items)),
                verified_sources=verified_sources,
                snapshot=snapshot,
                capability=capability,
                extra_headers=extra_headers,
            )
        except BaseException:
            verified_sources.release()
            raise

    def _responses_payload(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        tools: Sequence[ToolSchema] | None = None,
        tool_choice: str | dict | None = None,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        reasoning_summary: str | None = None,
        allow_disabled_fallback: bool = False,
        stop: Sequence[str] | None = None,
        prompt_cache_key: str | None = None,
        max_tokens: int | None = None,
        previous_response_id: str | None = None,
        service_tier: str | None = None,
        text: dict | None = None,
        client_metadata: dict[str, str] | None = None,
        codex_metadata: bool | None = None,
        responses_lite: bool | str | None = None,
        parallel_tool_calls: bool | None = None,
        safety_identifier: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        verbosity: str | None = None,
    ) -> dict[str, Any]:
        return self._prepare_responses_request(
            messages,
            model=model,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            reasoning_mode=reasoning_mode,
            reasoning_context=reasoning_context,
            reasoning_summary=reasoning_summary,
            allow_disabled_fallback=allow_disabled_fallback,
            stop=stop,
            prompt_cache_key=prompt_cache_key,
            max_tokens=max_tokens,
            previous_response_id=previous_response_id,
            service_tier=service_tier,
            text=text,
            client_metadata=client_metadata,
            codex_metadata=codex_metadata,
            responses_lite=responses_lite,
            parallel_tool_calls=parallel_tool_calls,
            safety_identifier=safety_identifier,
            prompt_cache_options=prompt_cache_options,
            verbosity=verbosity,
        ).payload

    def _prepare_responses_request(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        tools: Sequence[ToolSchema] | None = None,
        tool_choice: str | dict | None = None,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        reasoning_summary: str | None = None,
        allow_disabled_fallback: bool = False,
        stop: Sequence[str] | None = None,
        prompt_cache_key: str | None = None,
        max_tokens: int | None = None,
        previous_response_id: str | None = None,
        service_tier: str | None = None,
        text: dict | None = None,
        client_metadata: dict[str, str] | None = None,
        codex_metadata: bool | None = None,
        responses_lite: bool | str | None = None,
        parallel_tool_calls: bool | None = None,
        safety_identifier: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        verbosity: str | None = None,
        _resolved_model: tuple[ModelCatalogSnapshot, ModelCapability] | None = None,
    ) -> PreparedChatRequest:
        if temperature is not None:
            raise ChatGPTOAuthInvalidRequestError("temperature is not supported by the ChatGPT Codex OAuth transport")
        if max_tokens is not None:
            raise ChatGPTOAuthInvalidRequestError("max_tokens is not supported by the ChatGPT Codex OAuth transport")
        _reject_unsupported_stop(stop)
        instructions, input_items = _split_instructions_and_input(messages, preserve_system_positions=True)
        snapshot, capability = _resolved_model or self.resolve_model(model)
        request_model = capability.slug
        if any(msg.reasoning_items for msg in messages):
            instructions, input_items = _split_instructions_and_input(
                messages,
                backend_model=request_model,
                preserve_system_positions=True,
            )
        input_items, verified_sources = self._response_chains.resolve(
            previous_response_id, account_id=snapshot.account_id, current_comp_hash=capability.comp_hash,
            request_input=input_items,
        )
        try:
            tools_payload = [] if tools is None else [_tool_schema_to_response_dict(tool) for tool in tools]
            payload: dict[str, Any] = {
                "model": request_model,
                "input": _wire_input(input_items, request_model, verified_sources),
                "tools": tools_payload,
                "tool_choice": "auto" if tool_choice is None else tool_choice,
                "parallel_tool_calls": parallel_tool_calls is True,
                "stream": True,
                "store": False,
                "include": [],
            }
            if instructions:
                payload["instructions"] = instructions
            if any(tool.get("type") == "web_search" for tool in payload["tools"]):
                payload["include"] = ["web_search_call.action.sources"]
            self._set_session_fields(payload, prompt_cache_key, client_metadata, codex_metadata)
            _finalize_responses_payload(
                payload,
                capability=capability,
                reasoning_effort=reasoning_effort,
                reasoning_mode=reasoning_mode,
                reasoning_context=reasoning_context,
                reasoning_summary=reasoning_summary,
                allow_disabled_fallback=allow_disabled_fallback,
                text=text,
                verbosity=verbosity,
                service_tier=service_tier,
                responses_lite=responses_lite,
                safety_identifier=safety_identifier,
                prompt_cache_options=prompt_cache_options,
            )
            return PreparedChatRequest(
                payload=payload,
                replay_input=tuple(deepcopy(input_items)),
                verified_sources=verified_sources,
                snapshot=snapshot,
                capability=capability,
            )
        except BaseException:
            verified_sources.release()
            raise

    def _headers(
        self,
        token: Any | None = None,
        *,
        client_version: str | None = None,
    ) -> dict[str, str]:
        token = token or token_for_request(self.auth_json_path)
        resolved_version = self._resolve_client_version() if client_version is None else client_version
        headers = {
            **codex_cli_headers_for_version(resolved_version),
            "Authorization": f"Bearer {token.access_token}",
            "ChatGPT-Account-Id": token.account_id,
            "Content-Type": "application/json",
        }
        if token.fedramp:
            headers["X-OpenAI-Fedramp"] = "true"
        return headers

    def _post_json(
        self,
        path: str,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
        catalog_key: CatalogKey | None = None,
    ) -> dict[str, Any]:
        if catalog_key is None:
            catalog_key = getattr(extra_headers, "catalog_key", None)
        raw = self._request_json(
            path,
            payload,
            extra_headers=extra_headers,
            catalog_key=catalog_key,
        )
        try:
            data = strict_json_loads(raw)
        except (UnicodeDecodeError, ValueError) as exc:
            raise ChatGPTOAuthProtocolError(f"ChatGPT OAuth response returned invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ChatGPTOAuthProtocolError("ChatGPT OAuth response must be a JSON object")
        return data

    def _post_sse(
        self,
        path: str,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
        catalog_key: CatalogKey | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        if catalog_key is None:
            catalog_key = getattr(extra_headers, "catalog_key", None)
        state = getattr(extra_headers, "sse_request", None)
        with nullcontext(state) if state is not None else self._active_sse(self._sse_request()) as active:
            yield from self._request_sse(path, payload, extra_headers, catalog_key, active)

    def _request_sse(
        self,
        path: str,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None,
        catalog_key: CatalogKey | None,
        state: _SseRequest,
    ) -> Iterator[dict[str, Any]]:
        token_values: tuple[str | None, ...] = (None,)
        resolved_client_version = (
            catalog_key[2] if catalog_key is not None else self._resolve_client_version()
        )
        for attempt in range(2):
            token = token_for_request(self.auth_json_path)
            _require_catalog_account(token.account_id, catalog_key)
            headers = self._headers(token, client_version=resolved_client_version)
            headers["Accept"] = "text/event-stream"
            headers.update(codex_session_headers(payload))
            if extra_headers:
                headers.update(extra_headers)
            token_values = (token.access_token, token.refresh_token, token.id_token, token.account_id)
            req = _TrackedRequest(
                self.base_url + path,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            req.track_socket = lambda sock: self._track_sse_transport(state, sock)
            error_deadline = time.monotonic() + self.timeout
            self._check_sse_active(state)
            try:
                with _urlopen_no_redirect(req, timeout=self.timeout) as response:
                    self._track_sse_transport(state, response)
                    if catalog_key is not None:
                        self._model_catalog_cache.invalidate_on_etag_mismatch(
                            catalog_key, response.headers.get("X-Models-Etag"),
                        )
                    block: list[str] = []
                    encoding = "utf-8-sig"
                    for raw_line in _sse_lines(response):
                        self._check_sse_active(state)
                        try:
                            line = raw_line.decode(encoding)
                        except UnicodeDecodeError as exc:
                            raise ChatGPTOAuthProtocolError(
                                "ChatGPT OAuth SSE response was not valid UTF-8"
                            ) from exc
                        encoding = "utf-8"
                        if line:
                            block.append(line)
                            continue
                        event = _decode_sse_block(block)
                        block.clear()
                        if event is not None:
                            event_type = event.get("type")
                            if isinstance(event_type, str) and event_type in {
                                "error",
                                "response.failed",
                                "response.incomplete",
                            }:
                                event = _redact_failure_event(event, token_values)
                            self._check_sse_active(state)
                            yield event
                            self._check_sse_active(state)
            except (AttributeError, ValueError):
                # Concurrent close can clear HTTPResponse.fp inside read1().
                self._check_sse_active(state)
                raise
            except urllib.error.HTTPError as exc:
                if exc.code == 401 and attempt == 0:
                    exc.close()
                    self._check_sse_active(state)
                    refresh_after_unauthorized(token)
                    continue
                with closing(exc):
                    self._track_sse_transport(state, exc)
                    redacted = _http_error_body(exc, token_values, deadline=error_deadline)
                    self._check_sse_active(state)
                raise ChatGPTOAuthUpstreamError(
                    exc.code,
                    f"ChatGPT OAuth request failed: HTTP {exc.code}: {redacted}",
                    exc.headers.get("Retry-After") if exc.headers else None,
                ) from exc
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                self._check_sse_active(state)
                raise ChatGPTOAuthUpstreamError(
                    None,
                    f"ChatGPT OAuth transport failed: {redact_text(str(exc), *token_values)}",
                ) from exc
            return

    def _request_json(
        self,
        path: str,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
        catalog_key: CatalogKey | None = None,
    ) -> bytes:
        token_values: tuple[str | None, ...] = (None,)
        resolved_client_version = (
            catalog_key[2] if catalog_key is not None else self._resolve_client_version()
        )
        for attempt in range(2):
            token = token_for_request(self.auth_json_path)
            _require_catalog_account(token.account_id, catalog_key)
            headers = self._headers(token, client_version=resolved_client_version)
            headers.update(codex_session_headers(payload))
            if extra_headers:
                headers.update(extra_headers)
            token_values = (token.access_token, token.refresh_token, token.id_token, token.account_id)
            req = urllib.request.Request(
                self.base_url + path,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            deadline = time.monotonic() + self.timeout
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("ChatGPT OAuth request exceeded its total deadline")
                with _urlopen_no_redirect(req, timeout=remaining) as response:
                    if catalog_key is not None:
                        self._model_catalog_cache.invalidate_on_etag_mismatch(
                            catalog_key,
                            response.headers.get("X-Models-Etag"),
                        )
                    return _read_response_before_deadline(response, deadline)
            except urllib.error.HTTPError as exc:
                if exc.code == 401 and attempt == 0:
                    exc.close()
                    refresh_after_unauthorized(token)
                    continue
                redacted = _http_error_body(exc, token_values, deadline=deadline)
                raise ChatGPTOAuthUpstreamError(
                    exc.code,
                    f"ChatGPT OAuth request failed: HTTP {exc.code}: {redacted}",
                    exc.headers.get("Retry-After") if exc.headers else None,
                ) from exc
            except ChatGPTOAuthError:
                raise
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                raise ChatGPTOAuthUpstreamError(
                    None,
                    f"ChatGPT OAuth transport failed: {redact_text(str(exc), *token_values)}",
                ) from exc
        raise AssertionError("unreachable ChatGPT OAuth request retry state")

    def transcribe_audio(self, audio_bytes: bytes, canonical_mime: str, extension: str) -> str:
        url = _derive_transcribe_url(self.base_url)
        boundary = str(uuid.uuid4())
        preamble = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="audio.{extension}"\r\n'
            f"Content-Type: {canonical_mime}\r\n"
            f"\r\n"
        ).encode("ascii")
        epilogue = f"\r\n--{boundary}--\r\n".encode("ascii")
        multipart_body = preamble + audio_bytes + epilogue
        content_type = f"multipart/form-data; boundary={boundary}"

        token_values: tuple[str | None, ...] = (None,)
        resolved_client_version = self._resolve_client_version()
        token = token_for_request(self.auth_json_path)
        initial_account_id = token.account_id
        for attempt in range(2):
            headers = self._headers(token, client_version=resolved_client_version)
            headers["Content-Type"] = content_type
            headers["Accept"] = "application/json"
            token_values = (token.access_token, token.refresh_token, token.id_token, token.account_id)
            req = urllib.request.Request(
                url,
                data=multipart_body,
                headers=headers,
                method="POST",
            )
            deadline = time.monotonic() + self.timeout
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("ChatGPT OAuth transcribe request exceeded its total deadline")
                with _urlopen_no_redirect(req, timeout=remaining) as response:
                    resp_headers = getattr(response, "headers", None)
                    if resp_headers is not None:
                        raw_cl = resp_headers.get("Content-Length")
                        if raw_cl is not None:
                            try:
                                if int(raw_cl) > MAX_TRANSCRIBE_RESPONSE_BYTES:
                                    raise ChatGPTOAuthProtocolError(
                                        "ChatGPT OAuth transcription response exceeded 64 KiB"
                                    )
                            except ValueError:
                                pass
                    raw = _read_response_before_deadline(
                        response,
                        deadline,
                        max_bytes=MAX_TRANSCRIBE_RESPONSE_BYTES,
                    )
            except urllib.error.HTTPError as exc:
                if exc.code == 401 and attempt == 0:
                    exc.close()
                    token = refresh_after_unauthorized(token)
                    if token.account_id != initial_account_id:
                        raise ChatGPTOAuthRefreshError(
                            "authenticated account changed during transcription token refresh"
                        ) from exc
                    continue
                if 300 <= exc.code < 400:
                    exc.close()
                    raise ChatGPTOAuthUpstreamError(
                        None,
                        "Codex transcription failed: upstream redirect is not allowed",
                    ) from exc
                redacted = _http_error_body(exc, token_values, deadline=deadline)
                raise ChatGPTOAuthUpstreamError(
                    exc.code,
                    f"ChatGPT OAuth request failed: HTTP {exc.code}: {redacted}",
                    exc.headers.get("Retry-After") if exc.headers else None,
                ) from exc
            except ChatGPTOAuthError:
                raise
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                raise ChatGPTOAuthUpstreamError(
                    None,
                    f"ChatGPT OAuth transport failed: {redact_text(str(exc), *token_values)}",
                ) from exc

            try:
                parsed = strict_json_loads(raw)
            except (UnicodeDecodeError, ValueError) as exc:
                raise ChatGPTOAuthProtocolError(
                    "ChatGPT OAuth transcription response must be valid JSON"
                ) from exc
            if not isinstance(parsed, dict):
                raise ChatGPTOAuthProtocolError(
                    "ChatGPT OAuth transcription response must be a JSON object"
                )
            text = parsed.get("text")
            if not isinstance(text, str):
                raise ChatGPTOAuthProtocolError(
                    "ChatGPT OAuth transcription response is missing string text"
                )
            return text
        raise AssertionError("unreachable ChatGPT OAuth transcribe retry state")


def _session_identifier(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip(" "):
        raise ChatGPTOAuthInvalidRequestError(f"{field} must be a non-empty string")
    if re.search(r"[\x00-\x1f\x7f]", value):
        raise ChatGPTOAuthInvalidRequestError(f"{field} must not contain control characters")
    return value


def _required_event_text(event: dict[str, Any], event_type: str) -> str:
    value = event.get("text")
    if not isinstance(value, str):
        raise ChatGPTOAuthProtocolError(f"{event_type} event requires string text")
    return value


def _require_catalog_account(
    account_id: str,
    catalog_key: CatalogKey | None,
) -> None:
    if catalog_key is not None and account_id != catalog_key[0]:
        raise ChatGPTOAuthRefreshError("ChatGPT OAuth account changed after model catalog preflight")


def _validate_previous_response_id(value: object) -> str:
    if not isinstance(value, str) or not value or value.strip(_ASCII_WHITESPACE) != value:
        raise ChatGPTOAuthInvalidRequestError("previous_response_id must be a non-empty trimmed string")
    return value


def _reject_safety_identifier(_value: object) -> None:
    raise ChatGPTOAuthInvalidRequestError("safety_identifier is not supported by the ChatGPT Codex OAuth transport")


def _reject_prompt_cache_options(_value: object) -> None:
    raise ChatGPTOAuthInvalidRequestError("prompt_cache_options is not supported by the ChatGPT Codex OAuth transport")


def _merge_text_and_verbosity(
    text: dict[str, Any] | None,
    verbosity: str | None,
) -> dict[str, Any] | None:
    if text is not None and not isinstance(text, dict):
        raise ChatGPTOAuthInvalidRequestError("text must be an object")
    merged = dict(text) if text is not None else None
    if merged is not None:
        unknown = sorted(set(merged) - {"format", "verbosity"})
        if unknown:
            raise ChatGPTOAuthInvalidRequestError("text contains unsupported fields: " + ", ".join(unknown))
        if "format" in merged:
            _validate_text_format(merged["format"])
    nested_verbosity = None
    if merged is not None and "verbosity" in merged:
        nested_verbosity = merged["verbosity"]
        if nested_verbosity is None:
            merged.pop("verbosity")
        elif not isinstance(nested_verbosity, str) or nested_verbosity not in KNOWN_VERBOSITY_VALUES:
            raise ChatGPTOAuthInvalidRequestError("text.verbosity must be one of: low, medium, high")
    if verbosity is None:
        return merged
    if not isinstance(verbosity, str) or verbosity not in KNOWN_VERBOSITY_VALUES:
        raise ChatGPTOAuthInvalidRequestError("verbosity must be one of: low, medium, high")
    if nested_verbosity is not None and nested_verbosity != verbosity:
        raise ChatGPTOAuthInvalidRequestError("verbosity conflicts with text.verbosity")
    if merged is None:
        merged = {}
    merged["verbosity"] = verbosity
    return merged


def _validate_text_format(value: object) -> None:
    if not isinstance(value, dict):
        raise ChatGPTOAuthInvalidRequestError("text.format must be an object")
    typ = value.get("type")
    if typ in {"text", "json_object"}:
        unknown = sorted(set(value) - {"type"})
    elif typ == "json_schema":
        unknown = sorted(set(value) - {"type", "name", "description", "schema", "strict"})
        if not isinstance(value.get("schema"), dict):
            raise ChatGPTOAuthInvalidRequestError("text.format.schema must be an object")
        name = value.get("name")
        if name is not None and (not isinstance(name, str) or not name):
            raise ChatGPTOAuthInvalidRequestError("text.format.name must be a non-empty string when provided")
        description = value.get("description")
        if description is not None and not isinstance(description, str):
            raise ChatGPTOAuthInvalidRequestError("text.format.description must be a string when provided")
        strict = value.get("strict")
        if strict is not None and not isinstance(strict, bool):
            raise ChatGPTOAuthInvalidRequestError("text.format.strict must be a boolean when provided")
    else:
        raise ChatGPTOAuthInvalidRequestError("text.format.type must be one of: text, json_object, json_schema")
    if unknown:
        raise ChatGPTOAuthInvalidRequestError("text.format contains unsupported fields: " + ", ".join(unknown))


def _reject_prompt_cache_breakpoint(_value: object) -> None:
    raise ChatGPTOAuthInvalidRequestError(
        "prompt_cache_breakpoint is not supported by the ChatGPT Codex OAuth transport"
    )


def _validate_image_content_items(images: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for index, image in enumerate(images):
        if not isinstance(image, dict):
            raise ChatGPTOAuthInvalidRequestError(f"image reference {index} must be an object")
        image_url = image.get("image_url")
        if not isinstance(image_url, str) or image_url.strip() == "":
            raise ChatGPTOAuthInvalidRequestError(f"image reference {index} requires image_url")
        if not image_url.startswith("data:image/"):
            raise ChatGPTOAuthInvalidRequestError(f"image reference {index} must be a data:image URL")
        unknown = sorted(set(image) - {"image_url", "detail", "prompt_cache_breakpoint"})
        if unknown:
            raise ChatGPTOAuthInvalidRequestError(
                f"image reference {index} contains unsupported fields: " + ", ".join(unknown)
            )
        item: dict[str, Any] = {"type": "input_image", "image_url": image_url}
        if image.get("detail") is not None:
            detail = image["detail"]
            if not isinstance(detail, str) or detail not in KNOWN_IMAGE_DETAILS:
                raise ChatGPTOAuthInvalidRequestError("image detail must be one of: auto, low, high, original")
            item["detail"] = detail
        if image.get("prompt_cache_breakpoint") is not None:
            _reject_prompt_cache_breakpoint(image["prompt_cache_breakpoint"])
        items.append(item)
    return items


def _image_generation_from_item(item: dict[str, Any]) -> dict[str, Any] | None:
    if item.get("type") != "image_generation_call":
        return None
    result = item.get("result")
    if not isinstance(result, str):
        raise ChatGPTOAuthProtocolError("image_generation_call requires a string result")
    item_id = item.get("id")
    if item_id is not None and not isinstance(item_id, str):
        raise ChatGPTOAuthProtocolError("image_generation_call id must be a string or null")
    status = item.get("status")
    if not isinstance(status, str):
        raise ChatGPTOAuthProtocolError("image_generation_call requires a string status")
    revised_prompt = item.get("revised_prompt")
    if revised_prompt is not None and not isinstance(revised_prompt, str):
        raise ChatGPTOAuthProtocolError("image_generation_call revised_prompt must be a string or null")
    image = {
        "status": status,
        "result": result,
    }
    if item_id is not None:
        image["id"] = item_id
    if revised_prompt is not None:
        image["revised_prompt"] = revised_prompt
    return image


def _image_generations_from_response_items(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    generated: list[dict[str, Any]] = []
    for item in items:
        item_type = item.get("type")
        if item_type == "reasoning":
            _validate_response_output_item(item)
            continue
        if item_type == "message" and item.get("role") == "assistant":
            parts = item.get("content")
            if isinstance(parts, list) and all(
                isinstance(part, dict) and part.get("type") == "output_text" and part.get("text") == ""
                for part in parts
            ):
                # Empty assistant placeholders are harmless; other messages may contain refusals.
                continue
        if item_type != "image_generation_call":
            raise ChatGPTOAuthProtocolError("image generation response contains an unsupported output item")
        image = _image_generation_from_item(item)
        if image is not None:  # pragma: no branch - item type checked above
            generated.append(image)
    return generated


def _inspection_text_from_response_items(items: Sequence[dict[str, Any]]) -> str:
    for item in items:
        if item.get("type") not in {"reasoning", "message"}:
            raise ChatGPTOAuthProtocolError("image inspection response contains an unsupported output item")
        _validate_response_output_item(item)
    return _text_from_response_items(items).strip()


def _sse_lines(response: http.client.HTTPResponse) -> Iterator[bytes]:
    pending = bytearray()
    skip_lf = False
    while chunk := response.read1(8192):
        if skip_lf:
            chunk = chunk.removeprefix(b"\n")
        skip_lf = chunk.endswith(b"\r")
        start = 0
        for end in re.finditer(rb"\r\n?|\n", chunk):
            pending.extend(chunk[start:end.start()])
            yield bytes(pending)
            pending.clear()
            start = end.end()
        pending.extend(chunk[start:])
    if pending:
        yield bytes(pending)
    yield b""  # EOF also dispatches an unterminated event block.


def _decode_sse_block(lines: list[str]) -> dict[str, Any] | None:
    data_lines = [line[5:].strip(_ASCII_WHITESPACE) for line in lines if line.startswith("data:")]
    if not data_lines:
        return None
    joined = "\n".join(data_lines)
    if joined == "[DONE]":
        return None
    try:
        event = strict_json_loads(joined)
    except ValueError as exc:
        raise ChatGPTOAuthProtocolError("ChatGPT OAuth SSE event must contain valid JSON") from exc
    if not isinstance(event, dict):
        raise ChatGPTOAuthProtocolError("SSE event JSON must be an object")
    return event


def _non_negative_safe_integer(value: object) -> int | None:
    number = as_js_safe_integer(value)
    return number if number is not None and number >= 0 else None


def _event_retry_after(*scopes: dict[str, Any]) -> str | None:
    for scope in scopes:
        headers = scope.get("headers")
        if not isinstance(headers, dict):
            continue
        for key, value in headers.items():
            if key.lower() != "retry-after":
                continue
            if isinstance(value, str):
                if (hint := _parse_retry_after(value)) is not None:
                    return hint
            elif (seconds := _non_negative_safe_integer(value)) is not None:
                return str(seconds)
    return None


def _response_failure(event: dict[str, Any], reason: str) -> ChatGPTOAuthUpstreamError:
    response = event.get("response")
    if not isinstance(response, dict):
        response = {}
    event_error = event.get("error")
    if not isinstance(event_error, dict):
        event_error = {}
    response_error = response.get("error")
    if not isinstance(response_error, dict):
        response_error = {}
    response_status = response.get("status")
    statuses = (
        event.get("status"), event.get("status_code"),
        event_error.get("status"), event_error.get("status_code"),
        response_error.get("status"), response_error.get("status_code"),
        response_status if type(response_status) in (int, float) else response.get("status_code"),
    )
    status = _non_negative_safe_integer(next((s for s in statuses if s is not None), None))
    message = response_failure_message(event, reason)
    if status is None or not 400 <= status <= 599:
        return ChatGPTOAuthUpstreamError(None, message)
    error = ChatGPTOAuthUpstreamError(status, message)
    if status in _RETRY_AFTER_STATUSES:
        error.retry_after = _event_retry_after(event_error, response_error, response, event)
    return error


def _validate_response_event(event: object) -> dict[str, Any]:
    if not isinstance(event, dict):
        raise ChatGPTOAuthProtocolError("ChatGPT OAuth SSE event must be a JSON object")
    event_type = event.get("type")
    if not isinstance(event_type, str):
        raise ChatGPTOAuthProtocolError("ChatGPT OAuth SSE event requires a string type")
    if event_type == "error":
        raise _response_failure(event, "error")
    if event_type in _UNSUPPORTED_RESPONSE_EVENT_TYPES:
        raise ChatGPTOAuthProtocolError("ChatGPT OAuth SSE event has an unsupported semantic type")
    if event_type not in _RESPONSE_EVENT_TYPES:
        return event
    for key in ("sequence_number", "output_index", "content_index", "summary_index", "partial_image_index"):
        if key in event and _non_negative_safe_integer(event[key]) is None:
            raise ChatGPTOAuthProtocolError(f"{event_type} has invalid {key}")
    item_id = event.get("item_id")
    if event_type == "response.reasoning_summary_text.done":
        if (
            not isinstance(item_id, str)
            or not item_id.strip(_ASCII_WHITESPACE)
            or not isinstance(event.get("text"), str)
            or "summary_index" not in event
        ):
            raise ChatGPTOAuthProtocolError(
                "response.reasoning_summary_text.done requires non-blank item_id, string text and integer summary_index"
            )
        return event
    if item_id is not None and (not isinstance(item_id, str) or not item_id):
        raise ChatGPTOAuthProtocolError(f"{event_type} item_id must be a non-empty string when provided")
    if (
        event_type in {"response.output_text.delta", "response.output_text.done"}
        and event.get("logprobs") is not None
        and not isinstance(event["logprobs"], list)
    ):
        raise ChatGPTOAuthProtocolError(f"{event_type} logprobs must be an array when provided")
    if event_type == "response.failed":
        raise _response_failure(event, "failed")
    if event_type == "response.created":
        if not isinstance(event.get("response"), dict):
            raise ChatGPTOAuthProtocolError("response.created must contain an object response")
    elif event_type in {"response.in_progress", "response.queued"}:
        if event.get("response") is not None and not isinstance(event["response"], dict):
            raise ChatGPTOAuthProtocolError(f"{event_type} response must be an object when provided")
    elif event_type == "response.output_item.added":
        item = event.get("item")
        if not isinstance(item, dict):
            raise ChatGPTOAuthProtocolError("response.output_item.added must contain an object item")
        _validate_added_response_output_item(item)
    elif event_type == "response.output_item.done":
        item = event.get("item")
        if not isinstance(item, dict):
            raise ChatGPTOAuthProtocolError(f"{event_type} must contain an object item")
        _validate_response_output_item(item)
    elif event_type in {"response.content_part.added", "response.content_part.done"}:
        part = event.get("part")
        if not isinstance(part, dict):
            raise ChatGPTOAuthProtocolError(f"{event_type} must contain an object part")
        part_type = part.get("type")
        if part_type != "output_text":
            raise ChatGPTOAuthProtocolError(f"{event_type} has an unsupported semantic part type")
        _validate_output_text(part, f"{event_type} output_text")
    elif event_type in {"response.output_text.delta", "response.function_call_arguments.delta"}:
        if not isinstance(event.get("delta"), str):
            raise ChatGPTOAuthProtocolError(f"{event_type} requires a string delta")
    elif event_type in {"response.output_text.done", "response.reasoning_text.done"}:
        if not isinstance(event.get("text"), str):
            raise ChatGPTOAuthProtocolError(f"{event_type} requires a string text")
    elif event_type == "response.function_call_arguments.done":
        if event.get("arguments") is not None and not isinstance(event["arguments"], str):
            raise ChatGPTOAuthProtocolError(f"{event_type} arguments must be a string when provided")
        name = event.get("name")
        if name is not None and (not isinstance(name, str) or not name):
            raise ChatGPTOAuthProtocolError(f"{event_type} name must be a non-empty string when provided")
    elif event_type == "response.image_generation_call.partial_image":
        if event.get("partial_image_b64") is not None and not isinstance(event["partial_image_b64"], str):
            raise ChatGPTOAuthProtocolError(f"{event_type} partial_image_b64 must be a string when provided")
    elif event_type == "response.reasoning_summary_text.delta":
        if not isinstance(event.get("delta"), str) or "summary_index" not in event:
            raise ChatGPTOAuthProtocolError(
                "response.reasoning_summary_text.delta requires a string delta and integer summary_index"
            )
    elif event_type == "response.reasoning_text.delta":
        if not isinstance(event.get("delta"), str) or "content_index" not in event:
            raise ChatGPTOAuthProtocolError(
                "response.reasoning_text.delta requires a string delta and integer content_index"
            )
    elif event_type in {"response.reasoning_summary_part.added", "response.reasoning_summary_part.done"}:
        if event_type == "response.reasoning_summary_part.added" and "summary_index" not in event:
            raise ChatGPTOAuthProtocolError("response.reasoning_summary_part.added requires integer summary_index")
        if "part" in event:
            _validate_response_output_item({"type": "reasoning", "summary": [event["part"]]})
    elif event_type == "response.completed":
        _validated_completed_response(event)
    return event


def _validate_added_response_output_item(item: dict[str, Any]) -> None:
    item_type = item.get("type")
    if not isinstance(item_type, str) or not item_type:
        raise ChatGPTOAuthProtocolError("response.output_item.added item requires a non-empty string type")
    if item_type == "custom_tool_call":
        raise ChatGPTOAuthProtocolError("custom_tool_call is not supported by the public tool contract")
    _validate_response_item_optional_fields(item, item_type)
    if item_type == "function_call":
        for field_name in ("name", "arguments", "call_id"):
            if not isinstance(item.get(field_name), str):
                raise ChatGPTOAuthProtocolError(
                    f"response.output_item.added {item_type} requires string {field_name}"
                )
        return
    if item_type == "message":
        if not isinstance(item.get("role"), str) or not isinstance(item.get("content"), list):
            raise ChatGPTOAuthProtocolError("response.output_item.added message requires string role and content array")
        for index, part in enumerate(item["content"]):
            if not isinstance(part, dict):
                raise ChatGPTOAuthProtocolError(
                    f"response.output_item.added message content[{index}] must be an object"
                )
            part_type = part.get("type")
            if not isinstance(part_type, str):
                raise ChatGPTOAuthProtocolError(f"response.output_item.added message content[{index}] is invalid")
            if part_type == "output_text":
                _validate_output_text(part, f"response.output_item.added message content[{index}]")
                continue
            value_field = {
                "input_text": "text",
                "input_image": "image_url",
                "input_audio": "audio_url",
            }.get(part_type)
            if value_field is None or not isinstance(part.get(value_field), str):
                raise ChatGPTOAuthProtocolError(f"response.output_item.added message content[{index}] is invalid")
        return
    if item_type == "reasoning":
        reasoning_from_response_items([item])
        encrypted = item.get("encrypted_content")
        if encrypted is not None and not isinstance(encrypted, str):
            raise ChatGPTOAuthProtocolError(
                "response.output_item.added reasoning encrypted_content must be a string or null"
            )
        return
    if item_type == "web_search_call":
        status = item.get("status")
        action = item.get("action")
        if status is not None and not isinstance(status, str):
            raise ChatGPTOAuthProtocolError(
                "response.output_item.added web_search_call status must be a string or null"
            )
        if action is not None and not isinstance(action, dict):
            raise ChatGPTOAuthProtocolError(
                "response.output_item.added web_search_call action must be an object or null"
            )
        return
    if item_type == "image_generation_call":
        if item.get("status") == "completed":
            _image_generation_from_item(item)
        else:
            if not isinstance(item.get("status"), str):
                raise ChatGPTOAuthProtocolError("image_generation_call requires a string status")
            if item.get("result") is not None and not isinstance(item["result"], str):
                raise ChatGPTOAuthProtocolError("image_generation_call result must be a string or null when added")
            if item.get("revised_prompt") is not None and not isinstance(item["revised_prompt"], str):
                raise ChatGPTOAuthProtocolError("image_generation_call revised_prompt must be a string when provided")
        return
    raise ChatGPTOAuthProtocolError("response.output_item.added item has an unsupported type")


def _validate_response_output_item(item: dict[str, Any]) -> None:
    item_type = item.get("type")
    if not isinstance(item_type, str) or not item_type:
        raise ChatGPTOAuthProtocolError("response output item requires a non-empty string type")
    if item_type == "custom_tool_call":
        raise ChatGPTOAuthProtocolError("custom_tool_call is not supported by the public tool contract")
    _validate_response_item_optional_fields(item, item_type)
    if item_type == "function_call":
        _tool_call_from_response_item(item)
        return
    if item_type == "image_generation_call":
        _image_generation_from_item(item)
        return
    if item_type == "web_search_call":
        _web_search_event_from_response_item(item)
        return
    if item_type == "reasoning":
        reasoning_from_response_items([item])
        encrypted = item.get("encrypted_content")
        if encrypted is not None and not isinstance(encrypted, str):
            raise ChatGPTOAuthProtocolError(
                "response.output_item.done reasoning encrypted_content must be a string or null"
            )
        return
    if item_type != "message":
        raise ChatGPTOAuthProtocolError("response output item has an unsupported type")
    if item.get("role") != "assistant":
        raise ChatGPTOAuthProtocolError("response message item role must be 'assistant'")
    content = item.get("content")
    if not isinstance(content, list):
        raise ChatGPTOAuthProtocolError("response message item requires a content array")
    for index, part in enumerate(content):
        if not isinstance(part, dict):
            raise ChatGPTOAuthProtocolError(f"response message content[{index}] must be an object")
        part_type = part.get("type")
        if part_type != "output_text":
            raise ChatGPTOAuthProtocolError("response message content has an unsupported type")
        _validate_output_text(part, f"response message content[{index}]")


def _validate_output_text(part: dict[str, Any], path: str) -> None:
    if not isinstance(part.get("text"), str):
        raise ChatGPTOAuthProtocolError(f"{path} requires string text")
    if "prompt_cache_breakpoint" in part:
        raise ChatGPTOAuthProtocolError(f"{path} cannot contain prompt_cache_breakpoint")
    for key in ("annotations", "logprobs"):
        if part.get(key) is not None and not isinstance(part[key], list):
            raise ChatGPTOAuthProtocolError(f"{path}.{key} must be an array or null")


def _validate_response_item_optional_fields(item: dict[str, Any], item_type: str) -> None:
    if item.get("prompt_cache_breakpoint") is not None or any(
        isinstance(part, dict) and part.get("prompt_cache_breakpoint") is not None
        for parts in (item.get("content"), item.get("summary"), item.get("output")) if isinstance(parts, list)
        for part in parts
    ):
        raise ChatGPTOAuthProtocolError(f"{item_type} cannot contain prompt_cache_breakpoint")
    item_id = item.get("id")
    if item_id is not None and not isinstance(item_id, str):
        raise ChatGPTOAuthProtocolError(f"{item_type} id must be a string or null")

    metadata = item.get("internal_chat_message_metadata_passthrough")
    if metadata is not None:
        if not isinstance(metadata, dict):
            raise ChatGPTOAuthProtocolError(
                f"{item_type} internal_chat_message_metadata_passthrough must be an object or null"
            )
        turn_id = metadata.get("turn_id")
        if turn_id is not None and not isinstance(turn_id, str):
            raise ChatGPTOAuthProtocolError(
                f"{item_type} internal_chat_message_metadata_passthrough.turn_id must be a string or null"
            )
        create_time = metadata.get("create_time")
        if create_time is not None and (
            not isinstance(create_time, (int, float))
            or isinstance(create_time, bool)
            or not math.isfinite(create_time)
        ):
            raise ChatGPTOAuthProtocolError(
                f"{item_type} internal_chat_message_metadata_passthrough.create_time must be a JSON number or null"
            )

    def nullable_string(field: str) -> None:
        value = item.get(field)
        if value is not None and not isinstance(value, str):
            raise ChatGPTOAuthProtocolError(f"{item_type} {field} must be a string or null")

    if item_type in {"message", "function_call_output"} and item.get("status") not in (
        None, "in_progress", "completed", "incomplete",
    ):
        raise ChatGPTOAuthProtocolError(f"{item_type} status must be in_progress, completed, incomplete, or null")
    if item_type == "message":
        phase = item.get("phase")
        if phase is not None and phase not in ("commentary", "final_answer"):
            raise ChatGPTOAuthProtocolError(
                "message phase must be commentary, final_answer, or null"
            )
    elif item_type == "reasoning":
        if item_id == "":
            raise ChatGPTOAuthProtocolError("reasoning id must be a non-empty string when provided")
        if "model" in item and not _is_trimmed_string(item["model"]):
            raise ChatGPTOAuthProtocolError("reasoning model must be a non-empty trimmed string")
        nullable_string("status")
        nullable_string("encrypted_content")
    elif item_type == "function_call":
        nullable_string("status")
        nullable_string("namespace")
        encrypted_args = item.get("encrypted_function_args")
        if encrypted_args is not None and (
            not isinstance(encrypted_args, list)
            or any(not isinstance(value, str) for value in encrypted_args)
        ):
            raise ChatGPTOAuthProtocolError(
                "function_call encrypted_function_args must be a string array or null"
            )
    elif item_type == "web_search_call":
        nullable_string("status")
    elif item_type == "image_generation_call":
        nullable_string("revised_prompt")


def _json_equal(left: object, right: object) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(value, right[key]) for key, value in left.items())
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right, strict=True))
    # JSON numbers compare by value, but Python also equates booleans with 0 and 1.
    return isinstance(left, bool) == isinstance(right, bool) and left == right


def _is_trimmed_string(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value.strip(_ASCII_WHITESPACE) == value


def _validated_completed_response(event: dict[str, Any]) -> dict[str, Any]:
    response = event.get("response")
    if not isinstance(response, dict):
        raise ChatGPTOAuthProtocolError("response.completed must contain a response with a non-empty id")
    if not _is_trimmed_string(response.get("id")):
        raise ChatGPTOAuthProtocolError(
            "response.completed must contain a response with a non-empty id without surrounding whitespace"
        )
    if response.get("object") not in (None, "response"):
        raise ChatGPTOAuthProtocolError("response.completed response.object must be 'response' when provided")
    if response.get("model") is not None and not _is_trimmed_string(response["model"]):
        raise ChatGPTOAuthProtocolError("response.completed response.model must be a non-empty trimmed string")
    if response.get("status", "completed") != "completed":
        raise ChatGPTOAuthProtocolError("response.completed response.status must be 'completed' when provided")
    for key in ("error", "incomplete_details"):
        if response.get(key) is not None:
            raise ChatGPTOAuthProtocolError(f"response.completed response.{key} must be null when provided")
    if response.get("output_text") is not None and not isinstance(response["output_text"], str):
        raise ChatGPTOAuthProtocolError("response.completed response.output_text must be a string or null")
    if response.get("end_turn") is not None and not isinstance(response["end_turn"], bool):
        raise ChatGPTOAuthProtocolError("response.completed response.end_turn must be a boolean or null")
    _usage_from_response(response.get("usage"))
    return response


def _normalize_completed_reasoning_item(item: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {"type": "reasoning"}
    item_id = item.get("id")
    if isinstance(item_id, str) and item_id:
        normalized["id"] = item_id
    encrypted_content = item.get("encrypted_content")
    if isinstance(encrypted_content, str) and encrypted_content:
        normalized["encrypted_content"] = encrypted_content
    raw_summary = item.get("summary")
    summary_parts: list[dict[str, str]] = []
    if isinstance(raw_summary, list):
        for part in raw_summary:
            if isinstance(part, dict) and part.get("type") == "summary_text" and isinstance(part.get("text"), str):
                summary_parts.append({"type": "summary_text", "text": part["text"]})
    normalized["summary"] = summary_parts
    raw_content = item.get("content")
    if isinstance(raw_content, list) and raw_content:
        content_parts: list[dict[str, str]] = []
        for part in raw_content:
            if (
                isinstance(part, dict)
                and part.get("type") in {"text", "reasoning_text"}
                and isinstance(part.get("text"), str)
            ):
                content_parts.append({"type": str(part["type"]), "text": part["text"]})
        if content_parts:
            normalized["content"] = content_parts
    return normalized


def _reasoning_items_for_message(
    message: Message,
    *,
    backend_model: str | None = None,
) -> list[dict[str, Any]]:
    if not message.reasoning_items:
        return []
    out: list[dict[str, Any]] = []
    for entry in message.reasoning_items:
        try:
            extracted = extract_reasoning_item_for_model(entry, backend_model=backend_model)
        except ValueError as exc:
            raise ChatGPTOAuthInvalidRequestError(str(exc)) from exc
        if extracted is not None:
            out.append(extracted)
    return out


def _split_instructions_and_input(
    messages: Sequence[Message],
    *,
    backend_model: str | None = None,
    preserve_system_positions: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    instructions: list[str] = []
    input_messages: list[Message] = []
    for msg in messages:
        if msg.role is MessageRole.SYSTEM and not msg.content.startswith(REMOTE_COMPACTION_MARKER):
            if msg.content_parts is not None and any(
                part.get("prompt_cache_breakpoint") is not None for part in msg.content_parts
            ):
                _reject_prompt_cache_breakpoint(None)
            if preserve_system_positions and input_messages:
                # Hoisting late system notes changes the entire cached history prefix.
                input_messages.append(replace(msg, role=MessageRole.DEVELOPER))
            else:
                instructions.append(msg.content)
        else:
            input_messages.append(msg)
    return "\n\n".join(instructions), _messages_to_response_items(
        input_messages,
        backend_model=backend_model,
    )


def _messages_to_response_items(
    messages: Sequence[Message],
    *,
    backend_model: str | None = None,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for message in messages:
        if message.role is MessageRole.SYSTEM and message.content.startswith(REMOTE_COMPACTION_MARKER):
            raw = message.content[len(REMOTE_COMPACTION_MARKER) :].strip()
            try:
                parsed = strict_json_loads(raw)
            except ValueError as exc:
                raise ChatGPTOAuthInvalidRequestError("remote compaction marker contains invalid JSON") from exc
            if not isinstance(parsed, list):
                raise ChatGPTOAuthInvalidRequestError("remote compaction marker must contain a response item array")
            items.extend(_filter_compacted_history_items(parsed, source="marker"))
            continue
        if message.role is MessageRole.TOOL:
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.tool_call_id,
                    "output": message.content,
                }
            )
            continue
        if message.role is MessageRole.ASSISTANT:
            matched_reasoning_items = _reasoning_items_for_message(
                message,
                backend_model=backend_model,
            )
            items.extend(matched_reasoning_items)
            if message.tool_calls:
                if message.content or message.content_parts is not None:
                    items.append(
                        _message_item(
                            "assistant",
                            message.content,
                            content_parts=message.content_parts,
                        )
                    )
                for tool_call in message.tool_calls:
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": tool_call.id,
                            "name": tool_call.name,
                            "arguments": tool_call.arguments,
                        }
                    )
                continue
            if message.content or message.content_parts is not None or message.images or not matched_reasoning_items:
                items.append(
                    _message_item(
                        "assistant",
                        message.content,
                        message.images,
                        message.content_parts,
                    )
                )
            continue
        if message.role is MessageRole.DEVELOPER:
            role = "developer"
        elif message.role is MessageRole.USER:
            role = "user"
        else:
            raise ChatGPTOAuthInvalidRequestError(f"unsupported internal message role {message.role.value!r}")
        items.append(
            _message_item(
                role,
                message.content,
                message.images,
                message.content_parts,
            )
        )
    return items


def _message_item(
    role: str,
    content: str,
    images: tuple[str, ...] = (),
    content_parts: tuple[dict[str, object], ...] | None = None,
) -> dict[str, Any]:
    if content_parts is not None:
        if any(part.get("prompt_cache_breakpoint") is not None for part in content_parts):
            _reject_prompt_cache_breakpoint(None)
        normalized_parts: list[dict[str, object]] = []
        for part in content_parts:
            normalized = dict(part)
            if normalized.get("prompt_cache_breakpoint") is None:
                normalized.pop("prompt_cache_breakpoint", None)
            if normalized.get("type") == "input_image" and normalized.get("detail") is None:
                normalized.pop("detail", None)
            normalized_parts.append(normalized)
        return {
            "type": "message",
            "role": role,
            "content": normalized_parts,
        }
    typ = "output_text" if role == "assistant" else "input_text"
    content_items: list[dict[str, Any]] = [{"type": typ, "text": content}]
    for image_url in images:
        content_items.append({"type": "input_image", "image_url": image_url})
    return {"type": "message", "role": role, "content": content_items}


def _tool_schema_to_response_dict(tool: ToolSchema) -> dict[str, Any]:
    if tool.parameters.get("__codex_as_api_tool_type") == "web_search":
        openai_tool = tool.parameters.get("openai_tool")
        if not isinstance(openai_tool, dict):
            raise ChatGPTOAuthInvalidRequestError("web_search tool requires an openai_tool object")
        return dict(openai_tool)
    result: dict[str, Any] = {
        "type": "function",
        "name": tool.name,
        "parameters": tool.parameters,
        "strict": tool.strict,
    }
    if tool.description is not None:
        result["description"] = tool.description
    return result


def _finalize_responses_payload(
    payload: dict[str, Any],
    *,
    capability: ModelCapability,
    reasoning_effort: str | None,
    reasoning_mode: str | None = None,
    reasoning_context: str | None = None,
    reasoning_summary: str | None = None,
    allow_disabled_fallback: bool = False,
    text: dict[str, Any] | None = None,
    verbosity: str | None = None,
    service_tier: str | None = None,
    responses_lite: bool | str | None = None,
    include_encrypted_content: bool = True,
    safety_identifier: str | None = None,
    prompt_cache_options: dict[str, Any] | None = None,
) -> None:
    _require_input_modalities(capability, payload)
    if not capability.supports_image_detail_original and _has_original_image_detail(payload):
        raise ChatGPTOAuthInvalidRequestError("image detail 'original' is not supported for the requested model")
    if safety_identifier is not None:
        _reject_safety_identifier(safety_identifier)
    if prompt_cache_options is not None:
        _reject_prompt_cache_options(prompt_cache_options)
    merged_text = _merge_text_and_verbosity(text, verbosity)
    try:
        apply_model_capability_fields(
            payload,
            capability=capability,
            text=merged_text,
            service_tier=service_tier,
        )
    except ValueError as exc:
        raise ChatGPTOAuthInvalidRequestError(str(exc)) from exc
    effective_effort = resolve_model_reasoning_effort(
        capability,
        reasoning_effort if reasoning_effort is not None else capability.default_reasoning_level,
        allow_disabled_fallback=allow_disabled_fallback and reasoning_effort is not None,
    )
    _set_reasoning_payload(
        payload,
        effective_effort,
        reasoning_mode=reasoning_mode,
        reasoning_context=reasoning_context,
        include_encrypted_content=False,
    )
    reasoning = payload.get("reasoning")
    if reasoning_summary in {"summarized", "auto"}:
        effective_summary: str | None = (
            capability.default_reasoning_summary
            if capability.default_reasoning_summary not in {None, "none"}
            else "auto"
        )
    elif reasoning_summary in {"concise", "detailed"}:
        effective_summary = reasoning_summary
    elif reasoning_summary in {"omitted", "none"}:
        effective_summary = "none"
    elif reasoning_summary is None:
        effective_summary = capability.default_reasoning_summary
    else:
        raise ChatGPTOAuthInvalidRequestError(
            "reasoning_summary must be 'auto', 'concise', 'detailed', 'none', 'summarized', or 'omitted'"
        )
    if capability.supports_reasoning_summary_parameter and (
        effective_summary not in {None, "none"} or reasoning_summary in {"omitted", "none"}
    ):
        if reasoning is None:
            reasoning = {}
            payload["reasoning"] = reasoning
        if not isinstance(reasoning, dict):
            raise ChatGPTOAuthInvalidRequestError("reasoning must be an object")
        reasoning["summary"] = effective_summary
    elif isinstance(reasoning, dict):
        reasoning.pop("summary", None)
    if include_encrypted_content:
        _ensure_reasoning_encrypted_content(payload)
    try:
        lite = use_responses_lite(capability, responses_lite)
    except ValueError as exc:
        raise ChatGPTOAuthInvalidRequestError(str(exc)) from exc
    if not lite:
        return
    if payload.get("parallel_tool_calls") is True:
        raise ChatGPTOAuthInvalidRequestError("Responses Lite cannot preserve parallel_tool_calls=true")
    if _has_any_image_detail(payload):
        raise ChatGPTOAuthInvalidRequestError("Responses Lite cannot preserve image detail")

    if reasoning_context is not None and reasoning_context != "all_turns":
        raise ChatGPTOAuthInvalidRequestError(
            "Responses Lite requires reasoning.context to be all_turns when explicitly provided"
        )

    raw_tools = payload.get("tools")
    if not isinstance(raw_tools, list) or any(not isinstance(tool, dict) for tool in raw_tools):
        raise ChatGPTOAuthInvalidRequestError("Responses Lite tools must be an object array")
    tools_payload = [dict(tool) for tool in raw_tools]
    _apply_responses_lite_payload(payload, tools_payload)


def _has_original_image_detail(value: object) -> bool:
    return any(part.get("detail") == "original" for part in _input_image_parts(value))


def _has_any_image_detail(value: object) -> bool:
    return any(part.get("detail") is not None for part in _input_image_parts(value))


def _has_input_images(value: object) -> bool:
    return next(iter(_input_image_parts(value)), None) is not None


def _input_image_parts(value: object) -> Iterator[dict[str, Any]]:
    input_items = value.get("input") if isinstance(value, dict) else value
    if not isinstance(input_items, list):
        return
    for item in input_items:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            content = item.get("content")
        elif item.get("type") == "function_call_output":
            content = item.get("output")
        else:
            continue
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "input_image":
                yield part


def _require_input_modalities(capability: ModelCapability, payload: dict[str, Any]) -> None:
    required: set[str] = set()

    def collect_parts(parts: object) -> None:
        if not isinstance(parts, list):
            return
        for part in parts:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if part_type in {"input_text", "output_text"}:
                required.add("text")
            elif part_type == "input_image":
                required.add("image")
            elif part_type == "input_audio":
                required.add("audio")

    instructions = payload.get("instructions")
    if isinstance(instructions, str) and instructions:
        required.add("text")
    input_items = payload.get("input")
    if isinstance(input_items, list):
        for item in input_items:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "message":
                collect_parts(item.get("content"))
            elif item_type in {"function_call_output", "custom_tool_call_output"}:
                output = item.get("output")
                if isinstance(output, str):
                    required.add("text")
                else:
                    collect_parts(output)
    unsupported = required.difference(capability.input_modalities)
    if unsupported:
        modality = sorted(unsupported)[0]
        raise ChatGPTOAuthInvalidRequestError(
            f"the requested model does not accept {modality} input"
        )


def resolve_model_reasoning_effort(
    capability: ModelCapability,
    requested: str | None,
    *,
    allow_disabled_fallback: bool = False,
) -> str | None:
    if requested is None:
        return None
    if not isinstance(requested, str) or not requested or requested != requested.strip():
        raise ChatGPTOAuthInvalidRequestError("reasoning_effort must be a non-empty string when provided")
    supported = capability.reasoning_effort_ids
    if requested == "ultra":
        preferred = capability.multi_agent_reasoning_effort
        if preferred is not None and preferred != "ultra" and preferred in supported:
            return preferred
        if "max" in supported:
            return "max"
        non_ultra = [effort for effort in supported if effort != "ultra"]
        if non_ultra:
            return non_ultra[-1]
        raise ChatGPTOAuthInvalidRequestError("the requested model has no wire reasoning effort for ultra")
    if requested not in supported:
        if requested == "none" and allow_disabled_fallback:
            for candidate in ("none", "minimal", "persistent", "disabled", "low"):
                if candidate in supported:
                    return "disabled" if candidate == "persistent" else candidate
            for candidate in supported:
                if candidate != "ultra":
                    return "disabled" if candidate == "persistent" else candidate
            if (
                capability.default_reasoning_level is not None
                and capability.default_reasoning_level != "ultra"
            ):
                return (
                    "disabled"
                    if capability.default_reasoning_level == "persistent"
                    else capability.default_reasoning_level
                )
            return None
        raise ChatGPTOAuthInvalidRequestError("reasoning_effort is not supported for the requested model")
    return "disabled" if requested == "persistent" else requested


def _reject_unsupported_stop(stop: Sequence[str] | None) -> None:
    if stop is None:
        return
    raise ChatGPTOAuthInvalidRequestError("stop is not supported by the private Codex OAuth HTTP transport")


def _apply_responses_lite_payload(payload: dict[str, Any], tools_payload: Sequence[dict[str, Any]]) -> None:
    raw_tools = payload.get("tools")
    if not isinstance(raw_tools, list) or any(not isinstance(tool, dict) for tool in raw_tools):
        raise ChatGPTOAuthInvalidRequestError("Responses Lite tools must be an object array")
    hosted_tool_types = sorted(
        {str(tool["type"]) for tool in tools_payload if tool.get("type") in {"web_search", "image_generation"}}
    )
    if hosted_tool_types:
        raise ChatGPTOAuthInvalidRequestError(
            "Responses Lite cannot execute hosted tools without a standalone runtime: "
            + ", ".join(hosted_tool_types)
            + f"; set {RESPONSES_LITE_ENV}=off to use classic Responses"
        )

    if "instructions" in payload:
        instructions = payload.pop("instructions")
        if not isinstance(instructions, str):
            raise ChatGPTOAuthInvalidRequestError("Responses Lite instructions must be a string")
    else:
        instructions = ""
    payload.pop("tools")
    if "tool_choice" in payload and payload["tool_choice"] != "auto":
        raise ChatGPTOAuthInvalidRequestError("Responses Lite tool_choice must be the exact string 'auto'")
    payload["parallel_tool_calls"] = False
    input_items = payload.get("input")
    if not isinstance(input_items, list):
        raise ChatGPTOAuthInvalidRequestError("Responses Lite input must be an array")
    if any(item.get("type") == "image_generation_call" for item in input_items):
        raise ChatGPTOAuthInvalidRequestError("Responses Lite cannot replay image_generation_call")
    developer_items: list[dict[str, Any]] = [
        {
            "type": "additional_tools",
            "role": "developer",
            "tools": list(tools_payload),
        }
    ]
    if instructions:
        developer_items.append(
            {
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": instructions}],
            }
        )
    payload["input"] = [*developer_items, *input_items]
    if "reasoning" not in payload:
        reasoning: dict[str, Any] = {}
        payload["reasoning"] = reasoning
    else:
        reasoning = payload["reasoning"]
    if not isinstance(reasoning, dict):
        raise ChatGPTOAuthInvalidRequestError("Responses Lite reasoning must be an object")
    reasoning["context"] = "all_turns"
    payload["_codex_as_api_responses_lite"] = True


def _ensure_reasoning_encrypted_content(payload: dict[str, Any]) -> None:
    if "include" not in payload:
        include: list[Any] = []
        payload["include"] = include
    else:
        include = payload["include"]
    if not isinstance(include, list):
        raise ChatGPTOAuthInvalidRequestError("include must be an array")
    if "reasoning.encrypted_content" not in include:
        include.append("reasoning.encrypted_content")
    include.sort()


def _responses_transport_headers(
    payload: dict[str, Any],
    *,
    catalog_key: CatalogKey | None = None,
    extra_headers: dict[str, str] | None = None,
    sse_request: _SseRequest | None = None,
) -> _TransportHeaders:
    headers = dict(extra_headers) if extra_headers else {}
    if payload.pop("_codex_as_api_responses_lite", False) is True:
        headers[LITE_HEADER_NAME] = LITE_HEADER_VALUE
    return _TransportHeaders(headers, catalog_key, sse_request)


def _compact_raw_events(events: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    keep = [event for event in events if event.get("type") == "web_search_call"]
    for event in events[-20:]:
        if event not in keep:
            keep.append(event)
    return keep


_CONTEXTUAL_USER_MARKER_PAIRS = (
    ("# agents.md instructions", "</instructions>"),
    ("<environment_context>", "</environment_context>"),
    ("<skill>", "</skill>"),
    ("<user_shell_command>", "</user_shell_command>"),
    ("<turn_aborted>", "</turn_aborted>"),
    ("<subagent_notification>", "</subagent_notification>"),
    ("<recommended_plugins>", "</recommended_plugins>"),
)
_HOOK_PROMPT_RE = re.compile(
    r'^<hook_prompt\s+[^>]*hook_run_id="([^"]+)"[^>]*>[\s\S]*</hook_prompt>$',
    re.IGNORECASE,
)
_EXTERNAL_CONTEXT_RE = re.compile(r"^<external_([^>]+)>[\s\S]*</external_([^>]+)>$")
_INTERNAL_CONTEXT_RE = re.compile(
    r'^<codex_internal_context source="[a-z][a-z0-9_]*">[\s\S]*</codex_internal_context>$'
)


def _is_hook_prompt_text(text: str) -> bool:
    match = _HOOK_PROMPT_RE.fullmatch(text.strip())
    return match is not None and match.group(1).strip() != ""


def _is_contextual_user_text(text: str) -> bool:
    trimmed = text.strip()
    lowered = trimmed.lower()
    if any(lowered.startswith(start) and lowered.endswith(end) for start, end in _CONTEXTUAL_USER_MARKER_PAIRS):
        return True
    external = _EXTERNAL_CONTEXT_RE.fullmatch(trimmed)
    if external is not None and external.group(1) == external.group(2):
        return True
    if _INTERNAL_CONTEXT_RE.fullmatch(trimmed) is not None:
        return True
    if lowered.startswith("<goal_context>") and lowered.endswith("</goal_context>"):
        return True
    return (
        trimmed.startswith("Warning: The maximum number of unified exec processes you can keep open is")
        or (
            trimmed.startswith("Warning: apply_patch was requested via ")
            and trimmed.endswith("Use the apply_patch tool instead of exec_command.")
        )
        or trimmed.startswith("Warning: Your account was flagged for potentially high-risk cyber activity")
    )


def _is_real_user_or_hook_message(content: list[dict[str, Any]]) -> bool:
    texts = [part["text"] for part in content if part.get("type") == "input_text" and isinstance(part.get("text"), str)]
    has_visible_hook = any(_is_hook_prompt_text(text) for text in texts)
    if (
        has_visible_hook
        and len(texts) == len(content)
        and all(_is_hook_prompt_text(text) or _is_contextual_user_text(text) for text in texts)
    ):
        return True
    return not any(_is_hook_prompt_text(text) or _is_contextual_user_text(text) for text in texts)


def _validate_compacted_history_item(
    item: dict[str, Any],
    *,
    index: int,
    source: str,
) -> None:
    item_type = item.get("type")
    if not isinstance(item_type, str):
        _raise_compaction_error(
            source,
            f"remote compact {source} item {index} requires a string type",
        )
    try:
        _validate_response_item_optional_fields(item, item_type)
    except ChatGPTOAuthProtocolError as exc:
        _raise_compaction_error(
            source,
            f"remote compact {source} {item_type} item {index} is invalid: {exc}",
        )
    if item_type == "agent_message":
        author = item.get("author")
        recipient = item.get("recipient")
        content = item.get("content")
        if not isinstance(author, str) or not isinstance(recipient, str) or not isinstance(content, list):
            _raise_compaction_error(
                source,
                f"remote compact {source} agent_message item {index} requires "
                "string author/recipient and content array",
            )
        for part_index, part in enumerate(content):
            if not isinstance(part, dict):
                _raise_compaction_error(
                    source,
                    f"remote compact {source} agent_message item {index} content part {part_index} must be an object",
                )
            part_type = part.get("type")
            valid_text = part_type == "input_text" and isinstance(part.get("text"), str)
            valid_encrypted = part_type == "encrypted_content" and isinstance(part.get("encrypted_content"), str)
            if not valid_text and not valid_encrypted:
                _raise_compaction_error(
                    source, f"remote compact {source} agent_message item {index} content part {part_index} is invalid"
                )
        return
    if item_type in {"compaction", "compaction_summary"}:
        if not isinstance(item.get("encrypted_content"), str):
            _raise_compaction_error(
                source, f"remote compact {source} {item_type} item {index} requires string encrypted_content"
            )
        return
    if item_type == "context_compaction":
        encrypted_content = item.get("encrypted_content")
        if encrypted_content is not None and not isinstance(encrypted_content, str):
            _raise_compaction_error(
                source, f"remote compact {source} context_compaction item {index} encrypted_content must be a string"
            )
        return
    if item_type == "additional_tools":
        tools = item.get("tools")
        if (
            item.get("role") != "developer"
            or not isinstance(tools, list)
            or any(not isinstance(tool, dict) for tool in tools)
        ):
            _raise_compaction_error(
                source,
                f"remote compact {source} additional_tools item {index} requires developer role and object tools",
            )
        return
    if item_type in {"reasoning", "function_call"}:
        try:
            _validate_response_output_item(item)
        except ChatGPTOAuthProtocolError as exc:
            _raise_compaction_error(
                source,
                f"remote compact {source} {item_type} item {index} is invalid: {exc}",
            )
        return
    if item_type != "message":
        _raise_compaction_error(
            source,
            f"remote compact {source} item {index} has an unsupported type",
        )
    role = item.get("role")
    if role not in {"user", "assistant", "developer"}:
        _raise_compaction_error(
            source,
            f"remote compact {source} message item {index} has an unsupported role",
        )
    content = item.get("content")
    if not isinstance(content, list):
        _raise_compaction_error(source, f"remote compact {source} message item {index} must have a content array")
    for part_index, part in enumerate(content):
        if not isinstance(part, dict):
            _raise_compaction_error(
                source, f"remote compact {source} message item {index} content part {part_index} must be an object"
            )
        part_type = part.get("type")
        valid_text = part_type in {"input_text", "output_text"} and isinstance(part.get("text"), str)
        valid_image = part_type == "input_image" and isinstance(part.get("image_url"), str)
        valid_audio = part_type == "input_audio" and isinstance(part.get("audio_url"), str)
        if valid_image:
            detail = part.get("detail")
            valid_image = detail is None or (isinstance(detail, str) and detail in {"auto", "low", "high", "original"})
        if not valid_text and not valid_image and not valid_audio:
            _raise_compaction_error(
                source, f"remote compact {source} message item {index} content part {part_index} is invalid"
            )


def _raise_compaction_error(source: str, message: str) -> NoReturn:
    if source == "output":
        raise ChatGPTOAuthProtocolError(message)
    raise ChatGPTOAuthInvalidRequestError(message)


def _filter_compacted_history_items(
    items: Sequence[Any],
    *,
    source: str = "output",
) -> list[dict[str, Any]]:
    compacted: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            _raise_compaction_error(
                source,
                f"remote compact {source} item {index} must be an object",
            )
        _validate_compacted_history_item(item, index=index, source=source)
        item_type = item.get("type")
        role = item.get("role")
        keep = (
            (item_type == "message" and role == "assistant")
            or (item_type == "message" and role == "user" and _is_real_user_or_hook_message(item["content"]))
            or item_type in {"agent_message", "compaction", "compaction_summary", "context_compaction"}
        )
        if keep:
            compacted.append(item)
    return compacted


def _web_search_event_from_response_item(
    item: dict[str, Any],
) -> dict[str, Any] | None:
    if item.get("type") != "web_search_call":
        return None
    tool_id = item.get("id")
    if not isinstance(tool_id, str):
        raise ChatGPTOAuthProtocolError("web_search_call requires a string id")
    raw_action = item.get("action")
    if not isinstance(raw_action, dict):
        raise ChatGPTOAuthProtocolError("web_search_call requires an action object")
    action = cast(dict[str, Any], raw_action)
    query = _web_search_query_from_action(action)
    sources = _web_search_sources_from_action(action)
    return {
        "type": "web_search_call",
        "id": tool_id,
        "input": {"query": query},
        "content": sources,
    }


def _native_content_parts(
    parts: list[Any], location: str, *, default_text_type: str | None = None,
) -> list[dict[str, Any]]:
    normalized = []
    for index, raw in enumerate(parts):
        path = f"{location}[{index}]"
        if not isinstance(raw, dict):
            raise ChatGPTOAuthInvalidRequestError(f"{path} must be an object")
        part = deepcopy(raw)
        kind = part.get("type")
        if kind == "text" and default_text_type:
            part["type"] = kind = default_text_type
        if kind == "output_text":
            try:
                _validate_output_text(part, path)
            except ChatGPTOAuthProtocolError as exc:
                raise ChatGPTOAuthInvalidRequestError(str(exc)) from exc
            normalized.append(part)
            continue
        if kind == "input_text":
            if not isinstance(part.get("text"), str):
                raise ChatGPTOAuthInvalidRequestError(f"{path}.text must be a string")
        elif kind == "input_image":
            if not isinstance(part.get("image_url"), str) or not part["image_url"].strip(_ASCII_WHITESPACE):
                raise ChatGPTOAuthInvalidRequestError(f"{path}.image_url must be a non-empty string")
            detail = part.get("detail")
            if detail is not None and (not isinstance(detail, str) or detail not in KNOWN_IMAGE_DETAILS):
                raise ChatGPTOAuthInvalidRequestError("image detail must be one of: auto, low, high, original")
        elif kind == "input_audio":
            if not isinstance(part.get("audio_url"), str) or not part["audio_url"].strip(_ASCII_WHITESPACE):
                raise ChatGPTOAuthInvalidRequestError(f"{path}.audio_url must be a non-empty string")
        else:
            raise ChatGPTOAuthInvalidRequestError(f"{path}.type {kind!r} is not supported")
        normalized.append(part)
    return normalized


def _replay_reasoning(
    item: dict[str, Any],
    target_model: str | None,
    verified_sources: dict[str, str] | None = None,
) -> bool:
    encrypted = item.get("encrypted_content")
    if not encrypted or not target_model:
        return True
    verified = verified_sources.get(encrypted) if verified_sources is not None else None
    source = verified if verified is not None else item.get("model")
    return source is None or is_reasoning_model_compatible(source, target_model)


def _wire_input(
    items: list[dict[str, Any]],
    target_model: str | None,
    verified_sources: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    # Keep the model hint on its replay item, never on the wire.
    return [
        {k: v for k, v in item.items() if k != "model"} if item.get("type") == "reasoning" else item
        for item in items
        if item.get("type") != "reasoning" or _replay_reasoning(item, target_model, verified_sources)
    ]


def normalize_native_responses_input(
    input_value: object,
    *,
    target_model: str | None = None,
    allow_empty: bool = False,
) -> list[dict[str, Any]]:
    return _wire_input(_native_replay_items(input_value, allow_empty=allow_empty), target_model)


def _native_replay_items(
    input_value: object,
    *,
    allow_empty: bool,
) -> list[dict[str, Any]]:
    if isinstance(input_value, str):
        return [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": input_value}],
            }
        ]
    if not isinstance(input_value, list):
        raise ChatGPTOAuthInvalidRequestError("input must be a string or an array of items")
    if not input_value and not allow_empty:
        raise ChatGPTOAuthInvalidRequestError("input must be a non-empty string or array of items")
    items: list[dict[str, Any]] = []
    for index, raw_item in enumerate(input_value):
        if not isinstance(raw_item, dict):
            raise ChatGPTOAuthInvalidRequestError(f"input[{index}] must be an object")
        if "type" in raw_item:
            raw_type = raw_item["type"]
            if not isinstance(raw_type, str) or not raw_type:
                raise ChatGPTOAuthInvalidRequestError(f"input[{index}].type must be a non-empty string")
            item_type = raw_type
        elif isinstance(raw_item.get("role"), str):
            item_type = "message"
        else:
            raise ChatGPTOAuthInvalidRequestError(f"input[{index}] requires a string type or role")
        # Validate replay against the completed output, without projecting to chat events.
        try:
            if item_type in {"web_search_call", "function_call", "image_generation_call", "reasoning"}:
                _validate_response_output_item(raw_item)
                items.append(deepcopy(raw_item))
                continue
            elif item_type in {"message", "function_call_output"}:
                _validate_response_item_optional_fields(raw_item, item_type)
        except ChatGPTOAuthProtocolError as exc:
            raise ChatGPTOAuthInvalidRequestError(f"input[{index}] is invalid: {exc}") from exc
        if item_type == "message":
            role = raw_item.get("role")
            if not isinstance(role, str) or role not in {"user", "assistant", "system", "developer"}:
                raise ChatGPTOAuthInvalidRequestError(
                    f"input[{index}].role must be one of: user, assistant, system, developer"
                )
            default_text_type = "output_text" if role == "assistant" else "input_text"
            raw_content = raw_item.get("content")
            if isinstance(raw_content, str):
                content_parts: list[dict[str, Any]] = [{"type": default_text_type, "text": raw_content}]
            elif isinstance(raw_content, list):
                content_parts = _native_content_parts(
                    raw_content, f"input[{index}].content", default_text_type=default_text_type
                )
            else:
                raise ChatGPTOAuthInvalidRequestError(f"input[{index}].content must be a string or array")
            items.append({
                **raw_item, "type": "message", "role": "developer" if role == "system" else role,
                "content": content_parts,
            })
            continue
        if item_type == "function_call_output":
            if not isinstance(raw_item.get("call_id"), str) or not raw_item["call_id"]:
                raise ChatGPTOAuthInvalidRequestError(
                    f"input[{index}] function_call_output requires string call_id"
                )
            if not isinstance(raw_item.get("output"), (str, list)):
                raise ChatGPTOAuthInvalidRequestError(
                    f"input[{index}] function_call_output requires string or array output"
                )
            output = raw_item["output"]
            if isinstance(output, list):
                output = _native_content_parts(output, f"input[{index}].output")
            items.append({**raw_item, "output": output})
            continue
        if item_type in {"compaction", "compaction_summary", "context_compaction", "agent_message"}:
            _validate_compacted_history_item(raw_item, index=index, source="input")
            items.append(deepcopy(raw_item))
            continue
        raise ChatGPTOAuthInvalidRequestError(
            f"input[{index}].type {item_type!r} is not supported by the Codex OAuth Responses endpoint"
        )
    return items


def normalize_native_responses_tools(
    tools: Sequence[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    if tools is None:
        return []
    out: list[dict[str, Any]] = []
    for index, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise ChatGPTOAuthInvalidRequestError(f"tools[{index}] must be an object")
        typ = tool.get("type")
        if not isinstance(typ, str) or not typ:
            raise ChatGPTOAuthInvalidRequestError(f"tools[{index}].type must be a non-empty string")
        if typ == "function":
            raw_nested = tool.get("function")
            if raw_nested is not None and not isinstance(raw_nested, dict):
                raise ChatGPTOAuthInvalidRequestError(f"tools[{index}].function must be an object")
            fn_source = raw_nested if isinstance(raw_nested, dict) else tool
            name = fn_source.get("name")
            if not isinstance(name, str) or not name.strip(_ASCII_WHITESPACE):
                raise ChatGPTOAuthInvalidRequestError(
                    f"tools[{index}] function tool requires a non-empty name"
                )
            raw_parameters = fn_source.get("parameters")
            if raw_parameters is None:
                parameters: dict[str, Any] = {"type": "object", "properties": {}}
            elif isinstance(raw_parameters, dict):
                parameters = deepcopy(raw_parameters)
            else:
                raise ChatGPTOAuthInvalidRequestError(f"tools[{index}] function parameters must be an object")
            raw_strict = fn_source.get("strict")
            if raw_strict is None:
                strict = False
            elif isinstance(raw_strict, bool):
                strict = raw_strict
            else:
                raise ChatGPTOAuthInvalidRequestError(f"tools[{index}] function strict must be a boolean")
            raw_description = fn_source.get("description")
            if raw_description is not None and not isinstance(raw_description, str):
                raise ChatGPTOAuthInvalidRequestError(f"tools[{index}] function description must be a string")
            normalized: dict[str, Any] = {
                "type": "function",
                "name": name,
                "parameters": parameters,
                "strict": strict,
            }
            if isinstance(raw_description, str):
                normalized["description"] = raw_description
            out.append(normalized)
            continue
        if typ in {"web_search", "web_search_preview", "web_search_preview_2025_03_11"}:
            web_tool: dict[str, Any] = {"type": "web_search"}
            search_context_size = tool.get("search_context_size")
            if search_context_size is not None:
                if not isinstance(search_context_size, str) or search_context_size not in {"low", "medium", "high"}:
                    raise ChatGPTOAuthInvalidRequestError(
                        f"tools[{index}].search_context_size must be low, medium, or high"
                    )
                web_tool["search_context_size"] = search_context_size
            filters = tool.get("filters")
            if filters is not None:
                if not isinstance(filters, dict):
                    raise ChatGPTOAuthInvalidRequestError(f"tools[{index}].filters must be an object")
                web_tool["filters"] = deepcopy(filters)
            user_location = tool.get("user_location")
            if user_location is not None:
                if not isinstance(user_location, dict):
                    raise ChatGPTOAuthInvalidRequestError(f"tools[{index}].user_location must be an object")
                web_tool["user_location"] = deepcopy(user_location)
            out.append(web_tool)
            continue
        if typ == "image_generation":
            out.append(deepcopy(tool))
            continue
        raise ChatGPTOAuthInvalidRequestError(
            f"tools[{index}].type {typ!r} is not supported by the Codex OAuth transport"
        )
    return out


def _optional_web_search_action_string(
    action: dict[str, Any],
    field: str,
) -> str | None:
    """Return a non-blank optional string field from a web_search_call action."""
    value = action.get(field)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ChatGPTOAuthProtocolError(f"web_search_call action {field} must be a string")
    return value if value.strip() else None


def _web_search_query_from_action(action: dict[str, Any]) -> str:
    action_type = action.get("type")
    if not isinstance(action_type, str):
        raise ChatGPTOAuthProtocolError("web_search_call action type must be a string")
    if action_type == "open_page":
        url = _optional_web_search_action_string(action, "url")
        return f"open_page: {url}" if url is not None else "open_page"
    if action_type == "find_in_page":
        pattern = _optional_web_search_action_string(action, "pattern")
        url = _optional_web_search_action_string(action, "url")
        if pattern is not None and url is not None:
            return f"find_in_page: {pattern} ({url})"
        detail = pattern if pattern is not None else url
        return f"find_in_page: {detail}" if detail is not None else "find_in_page"
    if action_type != "search":
        raise ChatGPTOAuthProtocolError(
            f"web_search_call action type {action_type!r} cannot be represented by this facade"
        )

    queries = action.get("queries")
    if queries is not None:
        if not isinstance(queries, list):
            raise ChatGPTOAuthProtocolError("web_search_call action queries must be an array")
        if any(not isinstance(value, str) for value in queries):
            raise ChatGPTOAuthProtocolError("web_search_call action queries must contain only strings")
    query = action.get("query")
    if query is not None and not isinstance(query, str):
        raise ChatGPTOAuthProtocolError("web_search_call action query must be a string")
    if isinstance(queries, list) and queries:
        query_strings = cast(list[str], queries)
        if isinstance(query, str) and query not in query_strings:
            raise ChatGPTOAuthProtocolError("web_search_call action query conflicts with queries")
        if len(query_strings) == 1:
            return query if isinstance(query, str) else query_strings[0]
        return " | ".join(query_strings)
    if isinstance(query, str):
        return query
    raise ChatGPTOAuthProtocolError("web_search_call action requires a query")


def _web_search_sources_from_action(action: dict[str, Any]) -> list[dict[str, Any]]:
    sources = action.get("sources")
    if sources is None and action.get("type") in {"open_page", "find_in_page"}:
        return []
    if not isinstance(sources, list):
        raise ChatGPTOAuthProtocolError("web_search_call action requires a sources array")
    return _normalize_web_search_sources(sources)


def _normalize_web_search_sources(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ChatGPTOAuthProtocolError("web search sources must be an array")
    out: list[dict[str, Any]] = []
    for index, source in enumerate(value):
        if not isinstance(source, dict):
            raise ChatGPTOAuthProtocolError(f"web search source {index} must be an object")
        url = source.get("url")
        # Upstream can emit sources without a url (e.g. built-in data providers
        # backing a hosted web_search). Skip those rather than failing the whole
        # response; Anthropic web_search_result blocks require a url.
        if url is None or url == "":
            continue
        if not isinstance(url, str):
            raise ChatGPTOAuthProtocolError(f"web search source {index} url must be a string or null")
        title = source.get("title")
        if title is not None and not isinstance(title, str):
            raise ChatGPTOAuthProtocolError(f"web search source {index} title must be a string or null")
        result: dict[str, Any] = {
            "type": "web_search_result",
            "url": url,
        }
        if title is not None:
            result["title"] = title
        page_age = source.get("page_age")
        if page_age is not None and not isinstance(page_age, str):
            raise ChatGPTOAuthProtocolError(f"web search source {index} page_age must be a string or null")
        if page_age is not None:
            result["page_age"] = page_age
        out.append(result)
    return out


def _set_reasoning_payload(
    payload: dict[str, Any],
    reasoning_effort: str | None,
    *,
    reasoning_mode: str | None = None,
    reasoning_context: str | None = None,
    include_encrypted_content: bool = True,
) -> None:
    if reasoning_effort is None and reasoning_mode is None and reasoning_context is None:
        return
    existing = payload.get("reasoning")
    if "reasoning" in payload and not isinstance(existing, dict):
        raise ChatGPTOAuthInvalidRequestError("reasoning must be an object")
    reasoning = dict(existing) if isinstance(existing, dict) else {}
    existing_mode = reasoning.get("mode")
    if existing_mode is not None:
        if not isinstance(existing_mode, str) or existing_mode not in KNOWN_REASONING_MODES:
            raise ChatGPTOAuthInvalidRequestError("reasoning.mode must be one of: standard, pro")
        raise ChatGPTOAuthInvalidRequestError("reasoning.mode is not supported by the ChatGPT Codex OAuth transport")
    reasoning.pop("mode", None)
    if reasoning_effort is not None:
        if not isinstance(reasoning_effort, str) or reasoning_effort == "":
            raise ChatGPTOAuthInvalidRequestError("reasoning_effort must be a non-empty string when provided")
        reasoning["effort"] = reasoning_effort
    if reasoning_mode is not None:
        if not isinstance(reasoning_mode, str) or reasoning_mode not in KNOWN_REASONING_MODES:
            raise ChatGPTOAuthInvalidRequestError("reasoning.mode must be one of: standard, pro")
        raise ChatGPTOAuthInvalidRequestError("reasoning.mode is not supported by the ChatGPT Codex OAuth transport")
    if reasoning_context is not None:
        if not isinstance(reasoning_context, str) or reasoning_context not in KNOWN_REASONING_CONTEXTS:
            raise ChatGPTOAuthInvalidRequestError("reasoning.context must be one of: auto, current_turn, all_turns")
        reasoning["context"] = reasoning_context
    if reasoning:
        payload["reasoning"] = reasoning
    if reasoning and include_encrypted_content:
        _ensure_reasoning_encrypted_content(payload)


def _validate_positive_finite(value: float, field: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a positive finite number")
    return float(value)


def _tool_call_from_response_item(item: dict[str, Any]) -> ToolCall | None:
    item_type = item.get("type")
    if item_type == "custom_tool_call":
        raise ChatGPTOAuthProtocolError("custom_tool_call is not supported by the public tool contract")
    if item_type != "function_call":
        return None
    name = item.get("name")
    if not isinstance(name, str) or not name:
        raise ChatGPTOAuthProtocolError("function_call requires a non-empty string name")
    field = "arguments"
    raw_args = item.get(field)
    if not isinstance(raw_args, str):
        raise ChatGPTOAuthProtocolError(f"{item_type} requires a string {field}")
    call_id = item.get("call_id")
    if not isinstance(call_id, str) or not call_id:
        raise ChatGPTOAuthProtocolError("function_call requires a non-empty string call_id")
    return ToolCall(id=call_id, name=name, arguments=raw_args)


def _text_from_response_items(items: Sequence[dict[str, Any]]) -> str:
    parts: list[str] = []
    for item in items:
        item_type = item.get("type")
        if item_type != "message":
            if item_type not in {
                "function_call",
                "image_generation_call",
                "reasoning",
                "web_search_call",
            }:
                raise ChatGPTOAuthProtocolError("response output item has an unsupported type")
            continue
        if item.get("role") != "assistant":
            raise ChatGPTOAuthProtocolError("response message item role must be 'assistant'")
        content = item.get("content")
        if not isinstance(content, list):
            raise ChatGPTOAuthProtocolError("response message item requires a content array")
        for index, part in enumerate(content):
            if not isinstance(part, dict):
                raise ChatGPTOAuthProtocolError(f"response message content[{index}] must be an object")
            part_type = part.get("type")
            if part_type != "output_text":
                raise ChatGPTOAuthProtocolError("response message content has an unsupported type")
            text = part.get("text")
            if not isinstance(text, str):
                raise ChatGPTOAuthProtocolError(f"response message content[{index}] requires string text")
            if text:
                parts.append(text)
    return "".join(parts)


def _usage_from_response(value: Any) -> Usage | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ChatGPTOAuthProtocolError("response usage must be an object")
    unsupported_aliases = sorted(
        set(value)
        & {
            "prompt_tokens",
            "completion_tokens",
            "prompt_tokens_details",
            "cached_input_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        }
    )
    if unsupported_aliases:
        raise ChatGPTOAuthProtocolError(
            "response usage contains unsupported token aliases: " + ", ".join(unsupported_aliases)
        )
    prompt = _usage_integer(value.get("input_tokens"), "input_tokens")
    completion = _usage_integer(value.get("output_tokens"), "output_tokens")
    total = _usage_integer(value.get("total_tokens"), "total_tokens")
    if total != prompt + completion:
        raise ChatGPTOAuthProtocolError("response usage total_tokens must equal input_tokens plus output_tokens")
    token_details = value.get("input_tokens_details")
    if token_details is not None and not isinstance(token_details, dict):
        raise ChatGPTOAuthProtocolError("response usage input_tokens_details must be an object or null")
    cached_tokens = None
    cache_write_tokens = None
    if isinstance(token_details, dict):
        cached_tokens = _usage_integer(
            token_details.get("cached_tokens"),
            "cached_tokens",
        )
        if token_details.get("cache_write_tokens") is not None:
            cache_write_tokens = _usage_integer(
                token_details["cache_write_tokens"],
                "cache_write_tokens",
            )
    output_details = value.get("output_tokens_details")
    if output_details is not None and not isinstance(output_details, dict):
        raise ChatGPTOAuthProtocolError("response usage output_tokens_details must be an object or null")
    reasoning_tokens = None
    if isinstance(output_details, dict) and output_details.get("reasoning_tokens") is not None:
        reasoning_tokens = _usage_integer(
            output_details["reasoning_tokens"],
            "reasoning_tokens",
        )
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        cached_tokens=cached_tokens,
        cache_write_tokens=cache_write_tokens,
        reasoning_tokens=reasoning_tokens,
    )


def _usage_integer(value: object, field: str) -> int:
    count = _non_negative_safe_integer(value)
    if count is None:
        raise ChatGPTOAuthProtocolError(f"response usage requires non-negative integer {field}")
    return count

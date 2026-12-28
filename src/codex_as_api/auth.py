"""Project credential storage and refresh, modified for standalone login.

Login token handling follows OpenAI Codex rust-v0.164.0, including
codex-rs/login/src/oauth/client.rs (Apache-2.0); see third-party notices.
The private store and its generation/commit protections are project-specific.
"""
from __future__ import annotations

import base64
import binascii
import calendar
import dataclasses
import datetime as _dt
import http.client
import json
import math
import os
import pathlib
import re
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping
from typing import Any, cast

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .strict_json import JS_SAFE_INTEGER, strict_json_loads

CHATGPT_OAUTH_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
DEFAULT_AUTH_PATH = "~/.codex-as-api/auth.json"
DEFAULT_REFRESH_URL = "https://auth.openai.com/oauth/token"
REFRESH_URL_OVERRIDE_ENV = "CODEX_REFRESH_TOKEN_URL_OVERRIDE"
ENCRYPTION_KEY_ENV = "CODEX_AS_API_ENCRYPTION_KEY"
AUTH_ENCRYPTION_FORMAT = "codex-as-api-auth-encrypted-v1"
AUTH_ENCRYPTION_ALG = "AES-256-GCM"
AUTH_ENCRYPTION_AAD = b"codex-as-api-auth-v1"
_ENCRYPTION_ENVELOPE_KEYS = frozenset({"format", "alg", "nonce", "ciphertext"})
REFRESH_WINDOW = _dt.timedelta(minutes=5)
REFRESH_TIMEOUT_SECONDS = 30.0

_SECRET_KEYS = (
    "access_token",
    "refresh_token",
    "id_token",
    "Authorization",
    "authorization",
    "ChatGPT-Account-Id",
    "chatgpt-account-id",
)

_REFRESH_LOCKS: dict[pathlib.Path, threading.Lock] = {}
_REFRESH_LOCKS_GUARD = threading.Lock()
_WRITE_LOCKS: dict[pathlib.Path, threading.Lock] = {}
_WRITE_LOCKS_GUARD = threading.Lock()


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _urlopen_no_redirect(request: urllib.request.Request, *, timeout: float) -> Any:
    return _NO_REDIRECT_OPENER.open(request, timeout=timeout)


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


def _read_response_before_deadline(response: Any, deadline: float) -> bytes:
    sock = _response_socket(response)
    read1 = getattr(response, "read1", None)
    if sock is None or not callable(read1):
        body = response.read()
        if time.monotonic() >= deadline:
            raise TimeoutError("OAuth refresh response body exceeded its total deadline")
        return cast(bytes, body)

    chunks: list[bytes] = []
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("OAuth refresh response body exceeded its total deadline")
        sock.settimeout(remaining)
        chunk = read1(64 * 1024)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)
        if callable(getattr(response, "isclosed", None)) and response.isclosed():
            return b"".join(chunks)


def _is_ascii_visible_token(value: str) -> bool:
    return bool(value) and all("!" <= character <= "~" for character in value)


class ChatGPTOAuthError(RuntimeError):
    pass


class ChatGPTOAuthInvalidRequestError(ChatGPTOAuthError):
    pass


class ChatGPTOAuthModelNotFoundError(ChatGPTOAuthError):
    pass


def sanitized_error_detail(message: str) -> str:
    # Redact before truncation so the boundary cannot expose a token prefix.
    message = re.sub(
        r'''(?i)\b(?:set-)?cookie["']?[ \t]*[:=][ \t]*(?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s,;]+(?:;[ \t]*[^\s,;]+)*)''',
        "[redacted]",
        message,
    )
    message = re.sub(
        r'''(?i)\bauthorization["']?[ \t]*[:=][ \t]*'''
        r'''(?:"[^"\r\n]*"|'[^'\r\n]*'|(?:(?:bearer|basic)[ \t]+)?[^\s,;"']+)''',
        "[redacted]",
        message,
    )
    message = re.sub(r'''(?i)\bbearer[ \t]+[^\s,;"']+''', "[redacted]", message)
    message = re.sub(r"\beyJ[A-Za-z0-9_-]*\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*", "[redacted]", message)
    return re.sub(r"\bsk-[A-Za-z0-9_-]{16,}", "[redacted]", message)[:500]


_RETRY_AFTER_STATUSES = frozenset({429, 503})


_HTTP_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_HTTP_WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _parse_retry_after(value: str) -> str | None:
    value = value.strip(" \t")
    if value.isascii() and value.isdigit():
        return value
    match = re.fullmatch(
        r"([A-Z][a-z]{2}), ([0-9]{2}) ([A-Z][a-z]{2}) ([0-9]{4}) "
        r"(?:(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]|23:59:60) GMT",
        value,
    )
    if not match:
        return None
    weekday, day, month, year = match.groups()
    try:
        actual = calendar.weekday(int(year), _HTTP_MONTHS.index(month) + 1, int(day))
    except ValueError:
        return None
    return value if _HTTP_WEEKDAYS[actual] == weekday else None


class ChatGPTOAuthCatalogUnavailableError(ChatGPTOAuthError):
    def __init__(self, message: str) -> None:
        super().__init__(sanitized_error_detail(message) or "authenticated model catalog is unavailable")


class ChatGPTOAuthProtocolError(ChatGPTOAuthError):
    pass


class ChatGPTOAuthMissingError(ChatGPTOAuthError):
    pass


class ChatGPTOAuthRefreshError(ChatGPTOAuthError):
    pass


class _AuthWriteCleanupError(RuntimeError):
    def __init__(self, primary: BaseException, cleanup: BaseException) -> None:
        self.errors = (primary, cleanup)
        super().__init__(
            f"failed to write ChatGPT OAuth auth file: {primary}; temporary cleanup also failed: {cleanup}"
        )


class ChatGPTOAuthUpstreamError(ChatGPTOAuthError):
    def __init__(self, status: int | None, message: str, retry_after: str | None = None) -> None:
        super().__init__(sanitized_error_detail(message) or "upstream request failed")
        self.retry_after = (
            _parse_retry_after(retry_after) if retry_after and status in _RETRY_AFTER_STATUSES else None
        )
        self.upstream_status = status
        self.status = 502 if status is None else status


@dataclasses.dataclass(frozen=True, slots=True)
class ChatGPTTokenData:
    auth_path: pathlib.Path
    access_token: str
    refresh_token: str
    id_token: str
    account_id: str
    plan_type: str | None
    user_id: str | None
    fedramp: bool
    access_expires_at: _dt.datetime | None
    login_generation: str | None = None

    @property
    def expired(self) -> bool:
        return self.access_expires_at is not None and self.access_expires_at <= _dt.datetime.now(_dt.timezone.utc)

    def expires_within(self, window: _dt.timedelta = REFRESH_WINDOW) -> bool:
        return (
            self.access_expires_at is not None and self.access_expires_at <= _dt.datetime.now(_dt.timezone.utc) + window
        )


def resolve_auth_path(raw: str | None = None) -> pathlib.Path:
    path = raw if raw is not None else os.getenv("CODEX_AS_API_AUTH_PATH")
    if path is not None:
        if not path.strip():
            raise ValueError("auth path must be a non-empty string")
        return pathlib.Path(path).expanduser()
    home = os.getenv("CODEX_AS_API_HOME")
    if home is not None:
        if not home.strip():
            raise ValueError("CODEX_AS_API_HOME must be a non-empty string")
        return pathlib.Path(home).expanduser() / "auth.json"
    return pathlib.Path(DEFAULT_AUTH_PATH).expanduser()


def _jwt_claims(jwt: str) -> dict[str, Any]:
    parts = jwt.split(".")
    if len(parts) != 3 or any(not part for part in parts):
        raise ChatGPTOAuthMissingError("invalid ChatGPT OAuth JWT structure")
    payload_segment = parts[1]
    if re.fullmatch(r"[A-Za-z0-9_-]+", payload_segment, flags=re.ASCII) is None or len(payload_segment) % 4 == 1:
        raise ChatGPTOAuthMissingError("invalid ChatGPT OAuth JWT payload")
    payload = payload_segment + "=" * ((4 - len(payload_segment) % 4) % 4)
    try:
        decoded = base64.urlsafe_b64decode(payload.encode())
        canonical = base64.urlsafe_b64encode(decoded).rstrip(b"=").decode("ascii")
        if canonical != payload_segment:
            raise ChatGPTOAuthMissingError("invalid ChatGPT OAuth JWT payload")
        value = strict_json_loads(decoded)
    except (
        binascii.Error,
        UnicodeDecodeError,
        UnicodeEncodeError,
        ValueError,
    ) as exc:
        raise ChatGPTOAuthMissingError("invalid ChatGPT OAuth JWT payload") from exc
    if not isinstance(value, dict):
        raise ChatGPTOAuthMissingError("invalid ChatGPT OAuth JWT claims")
    return value


def _expiration(jwt: str) -> _dt.datetime | None:
    claims = _jwt_claims(jwt)
    exp = claims.get("exp")
    if exp is None:
        return None
    if isinstance(exp, bool):
        raise ChatGPTOAuthMissingError("invalid ChatGPT OAuth JWT exp claim")
    if isinstance(exp, int):
        timestamp = exp
    elif isinstance(exp, float) and math.isfinite(exp) and exp.is_integer() and abs(exp) <= JS_SAFE_INTEGER:
        timestamp = int(exp)
    else:
        raise ChatGPTOAuthMissingError("invalid ChatGPT OAuth JWT exp claim")
    if abs(timestamp) > JS_SAFE_INTEGER:
        raise ChatGPTOAuthMissingError("invalid ChatGPT OAuth JWT exp claim")
    try:
        return _dt.datetime.fromtimestamp(timestamp, _dt.timezone.utc)
    except (OverflowError, OSError, ValueError) as exc:
        raise ChatGPTOAuthMissingError("invalid ChatGPT OAuth JWT exp claim") from exc


def _auth_claims(jwt: str) -> dict[str, Any]:
    claims = _jwt_claims(jwt)
    key = "https://api.openai.com/auth"
    if key not in claims:
        return {}
    value = claims[key]
    if not isinstance(value, dict):
        raise ChatGPTOAuthMissingError("invalid ChatGPT OAuth auth claim")
    return value


def redact_text(text: str, *values: str | None) -> str:
    redacted = str(text)
    secrets = sorted([v for v in values if v], key=len, reverse=True)
    marker = "" if any(value in "***" for value in secrets) else "***"
    for value in secrets:
        redacted = redacted.replace(value, marker)
    while any(value in redacted for value in secrets):
        for value in secrets:
            redacted = redacted.replace(value, "")
    return redacted


def _encryption_key_from_env() -> bytes | None:
    raw = os.getenv(ENCRYPTION_KEY_ENV)
    if raw is None:
        return None
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in raw):
        raise ChatGPTOAuthMissingError(f"{ENCRYPTION_KEY_ENV} must contain valid Unicode")
    return _parse_encryption_key(raw)


def _parse_encryption_key(raw: str) -> bytes:
    if not raw or raw != raw.strip():
        raise ChatGPTOAuthMissingError(
            f"{ENCRYPTION_KEY_ENV} must not be empty or contain surrounding whitespace"
        )
    if len(raw) == 64 and re.fullmatch(r"[0-9A-Fa-f]{64}\Z", raw, flags=re.ASCII) is not None:
        return bytes.fromhex(raw)
    if re.fullmatch(r"[A-Za-z0-9+/]{43}=?\Z", raw, flags=re.ASCII) is not None:
        padded = raw if len(raw) == 44 else f"{raw}="
        decoded = base64.b64decode(padded.encode("ascii"))
        if len(decoded) == 32 and base64.b64encode(decoded).decode("ascii") == padded:
            return decoded
    elif re.fullmatch(r"[A-Za-z0-9_-]{43}=?\Z", raw, flags=re.ASCII) is not None:
        padded = raw if len(raw) == 44 else f"{raw}="
        decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
        if len(decoded) == 32 and base64.urlsafe_b64encode(decoded).decode("ascii") == padded:
            return decoded
    raise ChatGPTOAuthMissingError(
        f"{ENCRYPTION_KEY_ENV} must be a base64 or 64-character hex value that decodes to 32 bytes"
    )


def _decode_standard_base64(value: str) -> bytes:
    if not value:
        return b""
    if "=" in value:
        if len(value) % 4 != 0 or re.fullmatch(r"[A-Za-z0-9+/]+={1,2}\Z", value, flags=re.ASCII) is None:
            raise ValueError("invalid padded base64")
        unpadded = value.rstrip("=")
        padded = value
    else:
        if len(value) % 4 == 1 or re.fullmatch(r"[A-Za-z0-9+/]+\Z", value, flags=re.ASCII) is None:
            raise ValueError("invalid unpadded base64")
        unpadded = value
        padded = value + "=" * ((4 - len(value) % 4) % 4)
    decoded = base64.b64decode(padded.encode("ascii"))
    if base64.b64encode(decoded).rstrip(b"=").decode("ascii") != unpadded:
        raise ValueError("non-canonical base64")
    return decoded


def _encrypt_auth_document(key: bytes, data: dict[str, Any]) -> dict[str, str]:
    nonce = os.urandom(12)
    plaintext = json.dumps(data, ensure_ascii=False).encode("utf-8")
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, AUTH_ENCRYPTION_AAD)
    return {
        "format": AUTH_ENCRYPTION_FORMAT,
        "alg": AUTH_ENCRYPTION_ALG,
        "nonce": base64.b64encode(nonce).rstrip(b"=").decode("ascii"),
        "ciphertext": base64.b64encode(ciphertext).rstrip(b"=").decode("ascii"),
    }


def _decrypt_auth_document(key: bytes, envelope: Mapping[str, Any]) -> object:
    try:
        nonce_bytes = _decode_standard_base64(envelope["nonce"])
    except ValueError as exc:
        raise ChatGPTOAuthMissingError("encrypted auth file nonce is invalid") from exc
    if len(nonce_bytes) != 12:
        raise ChatGPTOAuthMissingError("encrypted auth file nonce is invalid")
    try:
        ciphertext_bytes = _decode_standard_base64(envelope["ciphertext"])
    except ValueError as exc:
        raise ChatGPTOAuthMissingError("encrypted auth file ciphertext is invalid") from exc
    if len(ciphertext_bytes) < 16:
        raise ChatGPTOAuthMissingError("encrypted auth file ciphertext is invalid")
    try:
        plaintext = AESGCM(key).decrypt(nonce_bytes, ciphertext_bytes, AUTH_ENCRYPTION_AAD)
    except InvalidTag:
        raise ChatGPTOAuthMissingError(f"failed to decrypt auth file; check {ENCRYPTION_KEY_ENV}") from None
    try:
        return strict_json_loads(plaintext)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ChatGPTOAuthMissingError("decrypted auth file is invalid JSON") from exc


def _parse_auth_document(raw: str, key: bytes | None) -> tuple[object, bool]:
    try:
        parsed = strict_json_loads(raw)
    except ValueError as exc:
        raise ChatGPTOAuthMissingError("ChatGPT OAuth auth file is invalid JSON") from exc
    if isinstance(parsed, dict) and "format" in parsed:
        if (
            parsed.get("format") != AUTH_ENCRYPTION_FORMAT
            or parsed.get("alg") != AUTH_ENCRYPTION_ALG
            or any(field not in _ENCRYPTION_ENVELOPE_KEYS for field in parsed)
        ):
            raise ChatGPTOAuthMissingError("encrypted auth file has an unsupported format")
        if not isinstance(parsed.get("nonce"), str):
            raise ChatGPTOAuthMissingError("encrypted auth file is missing nonce")
        if not isinstance(parsed.get("ciphertext"), str):
            raise ChatGPTOAuthMissingError("encrypted auth file is missing ciphertext")
        if key is None:
            raise ChatGPTOAuthMissingError(f"encrypted auth file requires {ENCRYPTION_KEY_ENV}")
        return _decrypt_auth_document(key, parsed), True
    return parsed, False


def _read_auth_document(path: pathlib.Path, key: bytes | None) -> tuple[object, bool]:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ChatGPTOAuthMissingError("ChatGPT OAuth auth file not found") from exc
    except (OSError, UnicodeError) as exc:
        raise ChatGPTOAuthMissingError("ChatGPT OAuth auth file is unavailable") from exc
    return _parse_auth_document(raw, key)


def _load_token_data(path: pathlib.Path, key: bytes | None) -> ChatGPTTokenData:
    data, encrypted = _read_auth_document(path, key)
    token = _token_data_from_document(data, path)
    if not encrypted and key is not None:
        with _write_lock(path):
            latest_data, latest_encrypted = _read_auth_document(path, key)
            token = _token_data_from_document(latest_data, path)
            if not latest_encrypted:
                _write_auth_json(path, cast(dict[str, Any], latest_data), key=key)
    return token


def load_token_data(auth_json_path: str | pathlib.Path | None = None) -> ChatGPTTokenData:
    path = resolve_auth_path(str(auth_json_path) if auth_json_path is not None else None)
    return _load_token_data(path, _encryption_key_from_env())


def _token_data_from_document(data: object, path: pathlib.Path) -> ChatGPTTokenData:
    if not isinstance(data, dict):
        raise ChatGPTOAuthMissingError("ChatGPT OAuth auth file root must be an object")
    generation = data.get("_login_generation")
    if generation is not None and (not isinstance(generation, str) or not generation):
        raise ChatGPTOAuthMissingError("ChatGPT OAuth login generation is invalid")
    mode = data.get("auth_mode")
    if mode is not None and (not isinstance(mode, str) or mode != "chatgpt"):
        raise ChatGPTOAuthMissingError("ChatGPT OAuth auth_mode is unsupported")
    tokens = data.get("tokens")
    if not isinstance(tokens, dict):
        if "tokens" in data:
            raise ChatGPTOAuthMissingError("ChatGPT OAuth auth file tokens must be an object")
        raise ChatGPTOAuthMissingError(_unsupported_auth_schema_message(data))
    if any(key in data for key in ("access_token", "refresh_token", "id_token", "chatgptAuthTokens")):
        raise ChatGPTOAuthMissingError(
            "ChatGPT OAuth auth file mixes canonical tokens with unsupported root credentials"
        )
    access_token = tokens.get("access_token")
    if not isinstance(access_token, str) or not access_token.strip():
        raise ChatGPTOAuthMissingError("ChatGPT OAuth access_token is missing")
    if not _is_ascii_visible_token(access_token):
        raise ChatGPTOAuthMissingError("ChatGPT OAuth access_token is invalid")
    refresh_token = tokens.get("refresh_token")
    if not isinstance(refresh_token, str) or not refresh_token.strip():
        raise ChatGPTOAuthMissingError("ChatGPT OAuth refresh_token is missing")
    id_token = tokens.get("id_token")
    if not isinstance(id_token, str) or not id_token.strip():
        raise ChatGPTOAuthMissingError("ChatGPT OAuth id_token is missing")
    id_auth = _auth_claims(id_token)
    access_auth = _auth_claims(access_token)
    account_sources = {
        "account_id": tokens.get("account_id"),
        "id_token": id_auth.get("chatgpt_account_id"),
        "access_token": access_auth.get("chatgpt_account_id"),
    }
    for source, value in account_sources.items():
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ChatGPTOAuthMissingError(f"ChatGPT OAuth {source} account id is invalid")
    account_ids = {value for value in account_sources.values() if isinstance(value, str) and value}
    if not account_ids:
        raise ChatGPTOAuthMissingError(
            "ChatGPT OAuth account id not available; sign in using the codex-as-api login API"
        )
    if len(account_ids) != 1:
        raise ChatGPTOAuthMissingError("ChatGPT OAuth token account ids do not match")
    account_id = account_ids.pop()
    if not _is_ascii_visible_token(account_id):
        raise ChatGPTOAuthMissingError("ChatGPT OAuth account id is invalid")
    plan = _consistent_optional_string_claim(
        (
            (id_auth, "chatgpt_plan_type"),
            (access_auth, "chatgpt_plan_type"),
        ),
        "plan type",
    )
    user = _consistent_optional_string_claim(
        (
            (id_auth, "chatgpt_user_id"),
            (id_auth, "user_id"),
            (access_auth, "chatgpt_user_id"),
            (access_auth, "user_id"),
        ),
        "user id",
    )
    fedramp_claims = [
        claims["chatgpt_account_is_fedramp"]
        for claims in (id_auth, access_auth)
        if "chatgpt_account_is_fedramp" in claims
    ]
    if any(not isinstance(value, bool) for value in fedramp_claims):
        raise ChatGPTOAuthMissingError("ChatGPT OAuth fedramp claim must be a boolean")
    if len(set(fedramp_claims)) > 1:
        raise ChatGPTOAuthMissingError("ChatGPT OAuth fedramp claims do not match")
    fedramp = fedramp_claims[0] if fedramp_claims else False
    return ChatGPTTokenData(
        auth_path=path,
        access_token=access_token,
        refresh_token=refresh_token,
        id_token=id_token,
        account_id=account_id,
        plan_type=plan,
        user_id=user,
        fedramp=fedramp,
        access_expires_at=_expiration(access_token),
        login_generation=generation,
    )


def _consistent_optional_string_claim(
    sources: tuple[tuple[dict[str, Any], str], ...],
    field: str,
) -> str | None:
    values: list[str] = []
    for claims, key in sources:
        if key not in claims:
            continue
        value = claims[key]
        if not isinstance(value, str) or not value.strip():
            raise ChatGPTOAuthMissingError(f"ChatGPT OAuth {field} claim must be a non-empty string")
        values.append(value)
    if len(set(values)) > 1:
        raise ChatGPTOAuthMissingError(f"ChatGPT OAuth {field} claims do not match")
    return values[0] if values else None


def _unsupported_auth_schema_message(data: dict[str, Any]) -> str:
    if "personal_access_token" in data and "tokens" not in data:
        return (
            "ChatGPT OAuth personal_access_token-only auth is not supported; "
            "sign in using the codex-as-api login API to create file-backed tokens"
        )
    if "agent_identity" in data and "tokens" not in data:
        return (
            "ChatGPT OAuth agent_identity-only auth is not supported; "
            "sign in using the codex-as-api login API to create file-backed tokens"
        )
    if "bedrock_api_key" in data and "tokens" not in data:
        return "ChatGPT OAuth bedrock_api_key-only auth is not supported by the ChatGPT OAuth backend"
    return "ChatGPT OAuth file-backed ChatGPT OAuth tokens are required; sign in using the codex-as-api login API"


def is_auth_locally_available(auth_json_path: str | pathlib.Path | None = None) -> bool:
    try:
        data = load_token_data(auth_json_path)
    except ChatGPTOAuthError:
        return False
    return bool(data.access_token and data.account_id)


def local_auth_status(auth_json_path: str | pathlib.Path | None = None) -> str:
    try:
        path = resolve_auth_path(str(auth_json_path) if auth_json_path is not None else None)
    except ValueError:
        return "reauthentication_required"
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return "unauthenticated"
    except (OSError, UnicodeError):
        return "reauthentication_required"
    try:
        data, _encrypted = _parse_auth_document(raw, _encryption_key_from_env())
        _token_data_from_document(data, path)
        return "authenticated"
    except (ChatGPTOAuthError, OSError, ValueError):
        return "reauthentication_required"

def _refresh_lock(path: pathlib.Path) -> threading.Lock:
    resolved = path.expanduser()
    with _REFRESH_LOCKS_GUARD:
        lock = _REFRESH_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _REFRESH_LOCKS[resolved] = lock
        return lock


def _write_lock(path: pathlib.Path) -> threading.Lock:
    resolved = path.expanduser().resolve()
    with _WRITE_LOCKS_GUARD:
        return _WRITE_LOCKS.setdefault(resolved, threading.Lock())


def commit_login(
    path: pathlib.Path, payload: dict[str, Any], guard: Callable[[], bool] | None = None
) -> bool:
    """Validate and atomically store fresh credentials, fenced from old refreshes."""
    document = {
        "auth_mode": "chatgpt",
        "tokens": {key: payload.get(key) for key in ("access_token", "refresh_token", "id_token")},
        "_login_generation": uuid.uuid4().hex,
    }
    _token_data_from_document(document, path)
    key = _encryption_key_from_env()
    with _write_lock(path):
        try:
            _write_auth_json(path, document, key=key, before_replace=guard)
        except _LoginCommitCancelledError:
            return False
    return True


class _LoginCommitCancelledError(Exception):
    pass


class AuthDurabilityUnknownError(OSError):
    """Replacement occurred, but its directory durability could not be confirmed."""


def _write_auth_json(
    path: pathlib.Path,
    data: dict[str, Any],
    *,
    key: bytes | None = None,
    before_replace: Callable[[], bool] | None = None,
) -> None:
    document: Mapping[str, Any] = _encrypt_auth_document(key, data) if key is not None else data
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    payload = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp-", dir=path.parent)
    tmp = pathlib.Path(tmp_name)
    failure: BaseException | None = None
    replaced = False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        if before_replace is not None and not before_replace():
            raise _LoginCommitCancelledError()
        tmp.replace(path)
        replaced = True
        if os.name != "nt":
            dir_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    except BaseException as exc:
        failure = (
            AuthDurabilityUnknownError("Credential replacement durability is unknown")
            if replaced and isinstance(exc, Exception) else exc
        )
    try:
        tmp.unlink(missing_ok=True)
    except FileNotFoundError:
        pass
    except OSError as cleanup:
        failure = cleanup if failure is None else _AuthWriteCleanupError(failure, cleanup)
    if failure is not None:
        raise failure


def token_for_request(auth_json_path: str | pathlib.Path | None = None) -> ChatGPTTokenData:
    current = load_token_data(auth_json_path)
    if not current.expires_within():
        return current
    return _refresh_token(current, refresh_if_expiring=True)


def refresh_after_unauthorized(current: ChatGPTTokenData) -> ChatGPTTokenData:
    return _refresh_token(current, refresh_if_expiring=False)


def refresh_token(auth_json_path: str | pathlib.Path | None = None) -> ChatGPTTokenData:
    return _refresh_token(load_token_data(auth_json_path), refresh_if_expiring=False)


def _fail_if_account_changed(current: ChatGPTTokenData, latest: ChatGPTTokenData) -> None:
    if current.account_id != latest.account_id:
        raise ChatGPTOAuthRefreshError("ChatGPT OAuth account changed while refreshing credentials")
    if current.login_generation != latest.login_generation:
        raise ChatGPTOAuthRefreshError("ChatGPT OAuth login changed while refreshing credentials")


def _access_token_changed(current: ChatGPTTokenData, latest: ChatGPTTokenData) -> bool:
    return current.access_token != latest.access_token


def _other_credentials_changed(current: ChatGPTTokenData, latest: ChatGPTTokenData) -> bool:
    return current.refresh_token != latest.refresh_token or current.id_token != latest.id_token


def _validate_refreshed_token_accounts(payload: dict[str, Any], account_id: str) -> None:
    for name in ("access_token", "id_token"):
        value = payload.get(name)
        if not isinstance(value, str) or not value:
            continue
        claim_account = _auth_claims(value).get("chatgpt_account_id")
        if claim_account is not None and (not isinstance(claim_account, str) or claim_account != account_id):
            raise ChatGPTOAuthRefreshError(f"ChatGPT OAuth refreshed {name} account id does not match current account")


def _refresh_url_from_environment() -> str:
    value = os.getenv(REFRESH_URL_OVERRIDE_ENV)
    if value is None:
        return DEFAULT_REFRESH_URL
    if not value.strip() or value != value.strip():
        raise ChatGPTOAuthRefreshError(f"{REFRESH_URL_OVERRIDE_ENV} must be non-empty without surrounding whitespace")
    if any(character.isspace() or unicodedata.category(character) == "Cc" for character in value):
        raise ChatGPTOAuthRefreshError(f"{REFRESH_URL_OVERRIDE_ENV} must not contain whitespace or control characters")
    if re.search(r"%(?![0-9A-Fa-f]{2})", value):
        raise ChatGPTOAuthRefreshError(f"{REFRESH_URL_OVERRIDE_ENV} contains an invalid percent escape")
    try:
        parsed = urllib.parse.urlsplit(value)
        _ = parsed.port
    except (TypeError, ValueError) as exc:
        raise ChatGPTOAuthRefreshError(f"{REFRESH_URL_OVERRIDE_ENV} must be a valid HTTP(S) URL") from exc
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ChatGPTOAuthRefreshError(
            f"{REFRESH_URL_OVERRIDE_ENV} must be an absolute HTTP(S) URL without credentials, query, or fragment"
        )
    return value


def validate_auth_environment() -> None:
    _refresh_url_from_environment()
    _encryption_key_from_env()


def _refresh_token(current: ChatGPTTokenData, *, refresh_if_expiring: bool) -> ChatGPTTokenData:
    lock = _refresh_lock(current.auth_path)
    with lock:
        key = _encryption_key_from_env()
        latest = _load_token_data(current.auth_path, key)
        _fail_if_account_changed(current, latest)
        if _access_token_changed(current, latest):
            return latest
        if refresh_if_expiring and not latest.expires_within():
            return latest
        current = latest
        endpoint = _refresh_url_from_environment()
        body = json.dumps(
            {
                "client_id": CHATGPT_OAUTH_CLIENT_ID,
                "grant_type": "refresh_token",
                "refresh_token": current.refresh_token,
            }
        ).encode()
        request = urllib.request.Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        deadline = time.monotonic() + REFRESH_TIMEOUT_SECONDS
        try:
            with _urlopen_no_redirect(request, timeout=REFRESH_TIMEOUT_SECONDS) as response:
                payload = strict_json_loads(_read_response_before_deadline(response, deadline))
        except urllib.error.HTTPError as exc:
            status = exc.code
            exc.close()
            if status in {400, 401}:
                raise ChatGPTOAuthRefreshError(
                    "ChatGPT OAuth refresh token is invalid; sign in using the codex-as-api login API"
                ) from None
            raise ChatGPTOAuthUpstreamError(
                status,
                f"ChatGPT OAuth token refresh failed: HTTP {status}",
                exc.headers.get("Retry-After") if exc.headers else None,
            ) from None
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            http.client.HTTPException,
        ):
            raise ChatGPTOAuthUpstreamError(None, "ChatGPT OAuth token refresh failed") from None
        except (UnicodeError, ValueError):
            raise ChatGPTOAuthProtocolError("ChatGPT OAuth token refresh returned invalid JSON") from None
        if not isinstance(payload, dict):
            raise ChatGPTOAuthProtocolError("ChatGPT OAuth token refresh returned invalid JSON")
        access_token = payload.get("access_token")
        if not isinstance(access_token, str) or not access_token.strip():
            raise ChatGPTOAuthProtocolError("ChatGPT OAuth token refresh response is missing access_token")
        if not _is_ascii_visible_token(access_token):
            raise ChatGPTOAuthProtocolError("ChatGPT OAuth token refresh response has invalid access_token")
        for name in ("id_token", "refresh_token"):
            if name not in payload:
                continue
            value = payload[name]
            if not isinstance(value, str) or not value.strip():
                raise ChatGPTOAuthProtocolError(f"ChatGPT OAuth token refresh response has invalid {name}")
        _validate_refreshed_token_accounts(payload, current.account_id)

        with _write_lock(current.auth_path):
            try:
                raw_data = _read_auth_document(current.auth_path, key)[0]
            except (ChatGPTOAuthError, OSError, ValueError) as exc:
                raise RuntimeError("failed to re-read ChatGPT OAuth auth file") from exc
            try:
                exact = _token_data_from_document(raw_data, current.auth_path)
            except ChatGPTOAuthError as exc:
                raise RuntimeError("ChatGPT OAuth auth file changed to an invalid schema") from exc
            data = cast(dict[str, Any], raw_data)
            _fail_if_account_changed(current, exact)
            if _access_token_changed(current, exact):
                return exact
            if _other_credentials_changed(current, exact):
                raise ChatGPTOAuthRefreshError("ChatGPT OAuth credentials changed while token refresh was in flight")
            tokens = data.get("tokens")
            if not isinstance(tokens, dict):
                raise RuntimeError("ChatGPT OAuth auth file changed to an invalid schema")
            if payload.get("id_token"):
                tokens["id_token"] = payload["id_token"]
            tokens["access_token"] = access_token
            if payload.get("refresh_token"):
                tokens["refresh_token"] = payload["refresh_token"]
            data["last_refresh"] = _dt.datetime.now(_dt.timezone.utc).isoformat().replace("+00:00", "Z")
            try:
                validated = _token_data_from_document(data, current.auth_path)
            except ChatGPTOAuthError as exc:
                raise ChatGPTOAuthProtocolError("ChatGPT OAuth token refresh returned invalid credentials") from exc
            _write_auth_json(current.auth_path, data, key=key)
            return validated

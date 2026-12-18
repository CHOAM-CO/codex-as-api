"""Strict RFC 7578 multipart/form-data parser for Codex audio transcription."""

from __future__ import annotations

import dataclasses
import re

from .auth import ChatGPTOAuthError, ChatGPTOAuthInvalidRequestError

MAX_AUDIO_FILE_BYTES = 50 * 1024 * 1024
TRANSCRIPTION_MULTIPART_LIMIT_BYTES = MAX_AUDIO_FILE_BYTES + 64 * 1024

ALLOWED_TRANSCRIPTION_MODELS = frozenset(
    {
        "gpt-4o-transcribe",
        "gpt-4o-mini-transcribe",
        "whisper-1",
    }
)
ALLOWED_RESPONSE_FORMATS = frozenset({"json", "text"})
ALLOWED_FORM_FIELDS = frozenset({"file", "model", "response_format"})

UNSUPPORTED_AUDIO_FORMAT_MESSAGE = (
    "unsupported audio format; supported formats are wav, mp3, m4a, webm, and ogg"
)

CANONICAL_MIME_BY_EXTENSION: dict[str, str] = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "m4a": "audio/mp4",
    "webm": "audio/webm",
    "ogg": "audio/ogg",
}

EXTENSION_BY_MIME: dict[str, str] = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/vnd.wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/mp4": "m4a",
    "audio/m4a": "m4a",
    "audio/x-m4a": "m4a",
    "audio/webm": "webm",
    "video/webm": "webm",
    "audio/ogg": "ogg",
    "application/ogg": "ogg",
}

_HTTP_TOKEN_RE = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+\Z", flags=re.ASCII)


class TranscriptionPayloadTooLargeError(ChatGPTOAuthError):
    """Raised when the uploaded audio file exceeds the 50 MiB limit."""


@dataclasses.dataclass(frozen=True, slots=True)
class ParsedTranscriptionRequest:
    audio_bytes: bytes
    extension: str
    canonical_mime: str
    model: str | None
    response_format: str


def _has_forbidden_ctl(value: str) -> bool:
    return any((ord(ch) < 0x20 and ch != "\t") or ord(ch) == 0x7F for ch in value)


def _parse_header_parameters(params_str: str) -> list[tuple[str, str]]:
    idx = 0
    length = len(params_str)
    params: list[tuple[str, str]] = []
    while idx < length:
        while idx < length and params_str[idx] in " \t":
            idx += 1
        if idx >= length:
            raise ChatGPTOAuthInvalidRequestError("malformed multipart header parameter")
        eq = params_str.find("=", idx)
        if eq == -1:
            raise ChatGPTOAuthInvalidRequestError("malformed multipart header parameter")
        raw_name = params_str[idx:eq]
        if _HTTP_TOKEN_RE.fullmatch(raw_name) is None:
            raise ChatGPTOAuthInvalidRequestError("malformed multipart header parameter")
        param_name = raw_name.lower()
        idx = eq + 1
        if idx >= length:
            raise ChatGPTOAuthInvalidRequestError("malformed multipart header parameter")
        if params_str[idx] == '"':
            idx += 1
            chars: list[str] = []
            closed = False
            while idx < length:
                ch = params_str[idx]
                if ch == '"':
                    idx += 1
                    closed = True
                    break
                if ch == "\\":
                    idx += 1
                    if idx >= length:
                        raise ChatGPTOAuthInvalidRequestError("unterminated quoted multipart parameter")
                    escaped = params_str[idx]
                    if (ord(escaped) < 0x20 and escaped != "\t") or ord(escaped) == 0x7F:
                        raise ChatGPTOAuthInvalidRequestError("invalid control character in multipart parameter")
                    chars.append(escaped)
                    idx += 1
                else:
                    if (ord(ch) < 0x20 and ch != "\t") or ord(ch) == 0x7F:
                        raise ChatGPTOAuthInvalidRequestError("invalid control character in multipart parameter")
                    chars.append(ch)
                    idx += 1
            if not closed:
                raise ChatGPTOAuthInvalidRequestError("unterminated quoted multipart parameter")
            param_value = "".join(chars)
            while idx < length and params_str[idx] in " \t":
                idx += 1
            if idx < length:
                if params_str[idx] != ";":
                    raise ChatGPTOAuthInvalidRequestError("malformed multipart header parameter")
                idx += 1
                if params_str[idx:].strip(" \t") == "":
                    raise ChatGPTOAuthInvalidRequestError("malformed multipart header parameter")
        else:
            semi = params_str.find(";", idx)
            if semi == -1:
                raw_val = params_str[idx:].rstrip(" \t")
                idx = length
            else:
                raw_val = params_str[idx:semi].rstrip(" \t")
                idx = semi + 1
                if params_str[idx:].strip(" \t") == "":
                    raise ChatGPTOAuthInvalidRequestError("malformed multipart header parameter")
            if not raw_val or any(ord(ch) <= 0x20 or ord(ch) == 0x7F or ch in {'"', ";"} for ch in raw_val):
                raise ChatGPTOAuthInvalidRequestError("malformed multipart header parameter")
            param_value = raw_val
        params.append((param_name, param_value))
    return params


def _extract_multipart_boundary(content_type: str) -> bytes:
    if _has_forbidden_ctl(content_type):
        raise ChatGPTOAuthInvalidRequestError("invalid multipart Content-Type header")
    media_type, has_semi, params_raw = content_type.partition(";")
    if media_type.strip(" \t").lower() != "multipart/form-data":
        raise ChatGPTOAuthInvalidRequestError("request Content-Type must be multipart/form-data")
    if not has_semi or params_raw.strip(" \t") == "":
        raise ChatGPTOAuthInvalidRequestError("multipart/form-data requires a boundary parameter")
    params = _parse_header_parameters(params_raw)
    boundaries = [val for name, val in params if name == "boundary"]
    if len(boundaries) != 1:
        raise ChatGPTOAuthInvalidRequestError("multipart/form-data requires a single boundary parameter")
    boundary = boundaries[0]
    if not (1 <= len(boundary) <= 70) or not all("!" <= ch <= "~" for ch in boundary):
        raise ChatGPTOAuthInvalidRequestError("multipart/form-data boundary is invalid")
    return boundary.encode("ascii")


def _parse_part_headers(header_bytes: bytes) -> tuple[str, str | None, str | None]:
    if not header_bytes:
        raise ChatGPTOAuthInvalidRequestError("multipart part is missing headers")
    try:
        header_text = header_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ChatGPTOAuthInvalidRequestError("multipart part headers must be valid UTF-8") from exc

    content_disposition: str | None = None
    content_type: str | None = None
    for line in header_text.split("\r\n"):
        if not line or line[0] in " \t" or ":" not in line:
            raise ChatGPTOAuthInvalidRequestError("malformed multipart part header")
        raw_name, raw_val = line.split(":", 1)
        if _HTTP_TOKEN_RE.fullmatch(raw_name) is None or _has_forbidden_ctl(raw_val):
            raise ChatGPTOAuthInvalidRequestError("malformed multipart part header")
        name = raw_name.lower()
        val = raw_val.strip(" \t")
        if name == "content-disposition":
            if content_disposition is not None:
                raise ChatGPTOAuthInvalidRequestError("duplicate Content-Disposition header in multipart part")
            content_disposition = val
        elif name == "content-type":
            if content_type is not None:
                raise ChatGPTOAuthInvalidRequestError("duplicate Content-Type header in multipart part")
            content_type = val
        elif name == "content-transfer-encoding" and val.lower() not in {"binary", "8bit", "7bit"}:
            raise ChatGPTOAuthInvalidRequestError("Content-Transfer-Encoding is not supported in multipart/form-data")

    if content_disposition is None:
        raise ChatGPTOAuthInvalidRequestError("multipart part is missing Content-Disposition")
    disp_type, has_semi, disp_params_raw = content_disposition.partition(";")
    if disp_type.strip(" \t").lower() != "form-data" or not has_semi or disp_params_raw.strip(" \t") == "":
        raise ChatGPTOAuthInvalidRequestError("multipart Content-Disposition must be form-data")
    disp_params = _parse_header_parameters(disp_params_raw)
    names = [val for key, val in disp_params if key == "name"]
    if len(names) != 1 or not names[0]:
        raise ChatGPTOAuthInvalidRequestError("multipart Content-Disposition requires a non-empty name")
    filenames = [val for key, val in disp_params if key == "filename"]
    if len(filenames) > 1:
        raise ChatGPTOAuthInvalidRequestError("multipart Content-Disposition contains duplicate filename parameters")
    filename = filenames[0] if filenames else None
    return names[0], filename, content_type


def _extract_extension(filename: str | None) -> tuple[str, str | None]:
    if filename is None or filename == "":
        return "none", None
    base = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if "." not in base:
        return "none", None
    stem, ext = base.rsplit(".", 1)
    if not stem:
        return "none", None
    lowered = ext.lower()
    if lowered in CANONICAL_MIME_BY_EXTENSION:
        return "supported", lowered
    return "unsupported", None


def _extract_mime(content_type: str | None) -> tuple[str, str | None]:
    if content_type is None:
        return "fallback", None
    media_type, has_semi, params_raw = content_type.partition(";")
    base_mime = media_type.strip(" \t").lower()
    if not base_mime or "/" not in base_mime:
        raise ChatGPTOAuthInvalidRequestError(UNSUPPORTED_AUDIO_FORMAT_MESSAGE)
    type_part, subtype_part = base_mime.split("/", 1)
    if _HTTP_TOKEN_RE.fullmatch(type_part) is None or _HTTP_TOKEN_RE.fullmatch(subtype_part) is None:
        raise ChatGPTOAuthInvalidRequestError(UNSUPPORTED_AUDIO_FORMAT_MESSAGE)
    if has_semi:
        if params_raw.strip(" \t") == "":
            raise ChatGPTOAuthInvalidRequestError(UNSUPPORTED_AUDIO_FORMAT_MESSAGE)
        _parse_header_parameters(params_raw)
    if base_mime == "application/octet-stream":
        return "fallback", None
    mapped = EXTENSION_BY_MIME.get(base_mime)
    if mapped is not None:
        return "supported", mapped
    return "unsupported", None


def _resolve_audio_format(filename: str | None, content_type: str | None) -> tuple[str, str]:
    ext_kind, ext_fmt = _extract_extension(filename)
    mime_kind, mime_fmt = _extract_mime(content_type)
    if ext_kind == "unsupported" or mime_kind == "unsupported":
        raise ChatGPTOAuthInvalidRequestError(UNSUPPORTED_AUDIO_FORMAT_MESSAGE)
    if ext_kind == "supported" and mime_kind == "supported":
        if ext_fmt != mime_fmt:
            raise ChatGPTOAuthInvalidRequestError(UNSUPPORTED_AUDIO_FORMAT_MESSAGE)
        assert ext_fmt is not None
        return ext_fmt, CANONICAL_MIME_BY_EXTENSION[ext_fmt]
    resolved = ext_fmt if ext_kind == "supported" else mime_fmt
    if resolved is None:
        raise ChatGPTOAuthInvalidRequestError(UNSUPPORTED_AUDIO_FORMAT_MESSAGE)
    return resolved, CANONICAL_MIME_BY_EXTENSION[resolved]


def _decode_text_field(field_name: str, filename: str | None, content_type: str | None, raw: bytes) -> str:
    if filename is not None:
        raise ChatGPTOAuthInvalidRequestError(f"{field_name} must not be a file upload")
    if content_type is not None:
        media_type, has_semi, params_raw = content_type.partition(";")
        if media_type.strip(" \t").lower() != "text/plain":
            raise ChatGPTOAuthInvalidRequestError(f"{field_name} must be a plain text form field")
        if has_semi:
            if params_raw.strip(" \t") == "":
                raise ChatGPTOAuthInvalidRequestError(f"{field_name} has invalid Content-Type")
            _parse_header_parameters(params_raw)
    if len(raw) > 1024:
        raise ChatGPTOAuthInvalidRequestError(f"{field_name} value is invalid")
    try:
        return raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ChatGPTOAuthInvalidRequestError(f"{field_name} must be valid UTF-8") from exc


def parse_transcription_multipart(content_type: str, body: bytes) -> ParsedTranscriptionRequest:
    boundary = _extract_multipart_boundary(content_type)
    opening = b"--" + boundary + b"\r\n"
    if not body.startswith(opening):
        raise ChatGPTOAuthInvalidRequestError("malformed multipart/form-data body")

    delimiter = b"\r\n--" + boundary
    pos = len(opening)
    seen_fields: set[str] = set()

    file_bytes: bytes | None = None
    file_extension: str | None = None
    file_canonical_mime: str | None = None
    model: str | None = None
    response_format = "json"

    while True:
        if body[pos : pos + 2] == b"\r\n":
            raise ChatGPTOAuthInvalidRequestError("multipart part is missing headers")
        header_end = body.find(b"\r\n\r\n", pos)
        if header_end == -1:
            raise ChatGPTOAuthInvalidRequestError("malformed multipart/form-data part headers")
        if body.find(delimiter, pos, header_end + 4) != -1:
            raise ChatGPTOAuthInvalidRequestError("malformed multipart/form-data part framing")

        header_bytes = body[pos:header_end]
        part_body_start = header_end + 4
        search_from = part_body_start
        while True:
            next_delim = body.find(delimiter, search_from)
            if next_delim == -1:
                raise ChatGPTOAuthInvalidRequestError("multipart/form-data body is missing closing boundary")
            after_delim = next_delim + len(delimiter)
            suffix = body[after_delim : after_delim + 2]
            if suffix in {b"\r\n", b"--"}:
                break
            search_from = next_delim + 1

        field_name, filename, part_content_type = _parse_part_headers(header_bytes)
        if field_name in seen_fields:
            raise ChatGPTOAuthInvalidRequestError("duplicate multipart/form-data field name")
        seen_fields.add(field_name)

        if field_name not in ALLOWED_FORM_FIELDS:
            if len(field_name) <= 64 and all("!" <= ch <= "~" for ch in field_name):
                raise ChatGPTOAuthInvalidRequestError(f"unsupported transcription field: {field_name}")
            raise ChatGPTOAuthInvalidRequestError("unsupported transcription field")

        part_body = body[part_body_start:next_delim]
        if field_name == "file":
            if len(part_body) == 0:
                raise ChatGPTOAuthInvalidRequestError("audio file must not be empty")
            if len(part_body) > MAX_AUDIO_FILE_BYTES:
                raise TranscriptionPayloadTooLargeError("audio file exceeds 50 MiB")
            file_extension, file_canonical_mime = _resolve_audio_format(filename, part_content_type)
            file_bytes = part_body
        elif field_name == "model":
            raw_model = _decode_text_field("model", filename, part_content_type, part_body)
            if not raw_model or raw_model != raw_model.strip() or raw_model not in ALLOWED_TRANSCRIPTION_MODELS:
                raise ChatGPTOAuthInvalidRequestError(
                    "unsupported transcription model; supported models are "
                    "gpt-4o-transcribe, gpt-4o-mini-transcribe, and whisper-1"
                )
            model = raw_model
        elif field_name == "response_format":
            raw_fmt = _decode_text_field("response_format", filename, part_content_type, part_body)
            if not raw_fmt or raw_fmt != raw_fmt.strip() or raw_fmt not in ALLOWED_RESPONSE_FORMATS:
                raise ChatGPTOAuthInvalidRequestError(
                    "unsupported response_format; supported values are json and text"
                )
            response_format = raw_fmt

        if suffix == b"\r\n":
            pos = after_delim + 2
            continue
        tail = body[after_delim + 2 :]
        if tail not in {b"", b"\r\n"}:
            raise ChatGPTOAuthInvalidRequestError("malformed multipart/form-data closing boundary")
        break

    if file_bytes is None or file_extension is None or file_canonical_mime is None:
        raise ChatGPTOAuthInvalidRequestError("missing required form field: file")

    return ParsedTranscriptionRequest(
        audio_bytes=file_bytes,
        extension=file_extension,
        canonical_mime=file_canonical_mime,
        model=model,
        response_format=response_format,
    )

from __future__ import annotations

import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from fastapi.testclient import TestClient

import codex_as_api.server as server_mod
from codex_as_api.auth import ChatGPTOAuthInvalidRequestError
from codex_as_api.provider import ChatGPTOAuthProvider
from codex_as_api.transcribe import (
    MAX_AUDIO_FILE_BYTES,
    TRANSCRIPTION_MULTIPART_LIMIT_BYTES,
    UNSUPPORTED_AUDIO_FORMAT_MESSAGE,
    TranscriptionPayloadTooLargeError,
    parse_transcription_multipart,
)


def _build_multipart(
    parts: list[tuple[str, bytes, str | None, str | None]],
    *,
    boundary: str = "test-boundary-1234",
) -> tuple[str, bytes]:
    chunks: list[bytes] = []
    for name, data, filename, content_type in parts:
        disp = f'Content-Disposition: form-data; name="{name}"'
        if filename is not None:
            disp += f'; filename="{filename}"'
        header_lines = [f"--{boundary}", disp]
        if content_type is not None:
            header_lines.append(f"Content-Type: {content_type}")
        chunks.append(("\r\n".join(header_lines) + "\r\n\r\n").encode("utf-8"))
        chunks.append(data)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    return f"multipart/form-data; boundary={boundary}", b"".join(chunks)


@pytest.mark.parametrize(
    ("filename", "mime", "expected_ext", "expected_canonical_mime"),
    [
        ("clip.wav", "audio/wav", "wav", "audio/wav"),
        ("CLIP.WAV", "audio/x-wav", "wav", "audio/wav"),
        ("clip.wav", "audio/wave", "wav", "audio/wav"),
        ("clip.wav", "audio/vnd.wave", "wav", "audio/wav"),
        ("clip.mp3", "audio/mpeg", "mp3", "audio/mpeg"),
        ("clip.mp3", "audio/mp3", "mp3", "audio/mpeg"),
        ("clip.m4a", "audio/mp4", "m4a", "audio/mp4"),
        ("clip.m4a", "audio/m4a", "m4a", "audio/mp4"),
        ("clip.m4a", "audio/x-m4a", "m4a", "audio/mp4"),
        ("clip.webm", "audio/webm", "webm", "audio/webm"),
        ("clip.webm", "video/webm", "webm", "audio/webm"),
        ("blob", "audio/webm; codecs=opus", "webm", "audio/webm"),
        ("clip.ogg", "audio/ogg", "ogg", "audio/ogg"),
        ("clip.ogg", "application/ogg", "ogg", "audio/ogg"),
        ("clip.m4a", "application/octet-stream", "m4a", "audio/mp4"),
        ("clip.ogg", None, "ogg", "audio/ogg"),
        (None, "audio/mpeg", "mp3", "audio/mpeg"),
        ("blob", "audio/webm; codecs=vp8, opus", "webm", "audio/webm"),
        ("blob", "audio/ogg; codecs=opus;", "ogg", "audio/ogg"),
        (".wav", None, "wav", "audio/wav"),
        ("dir/.WAV", "application/octet-stream", "wav", "audio/wav"),
        ("clip.", "audio/wav", "wav", "audio/wav"),
    ],
)
def test_parse_transcription_multipart_accepts_all_codex_formats_and_mime_aliases(
    filename: str | None,
    mime: str | None,
    expected_ext: str,
    expected_canonical_mime: str,
) -> None:
    ct, body = _build_multipart([("file", b"FAKEAUDIO", filename, mime)])
    parsed = parse_transcription_multipart(ct, body)
    assert parsed.audio_bytes == b"FAKEAUDIO"
    assert parsed.extension == expected_ext
    assert parsed.canonical_mime == expected_canonical_mime
    assert parsed.model is None
    assert parsed.response_format == "json"


@pytest.mark.parametrize(
    ("filename", "mime"),
    [
        ("clip.wav", "audio/mpeg"),
        ("clip.mp3", "audio/ogg"),
        ("clip.flac", "audio/flac"),
        ("clip.flac", "application/octet-stream"),
        ("clip.mp4", "audio/mp4"),
        ("clip.txt", None),
        ("blob", "application/octet-stream"),
        (None, None),
        ("clip.wav", "text/plain"),
        (".txt", None),
        (".txt", "audio/wav"),
        (".wav", "audio/mpeg"),
    ],
)
def test_parse_transcription_multipart_rejects_mismatched_or_unsupported_formats(
    filename: str | None,
    mime: str | None,
) -> None:
    ct, body = _build_multipart([("file", b"FAKEAUDIO", filename, mime)])
    with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
        parse_transcription_multipart(ct, body)
    assert str(caught.value) == UNSUPPORTED_AUDIO_FORMAT_MESSAGE


def test_parse_transcription_multipart_validates_models_response_formats_and_unknown_fields() -> None:
    for valid_model in ("gpt-4o-transcribe", "gpt-4o-mini-transcribe", "whisper-1"):
        for valid_fmt in ("json", "text"):
            ct, body = _build_multipart(
                [
                    ("file", b"AUDIO", "clip.wav", "audio/wav"),
                    ("model", valid_model.encode("utf-8"), None, None),
                    ("response_format", valid_fmt.encode("utf-8"), None, None),
                ],
                boundary='quoted.boundary:123',
            )
            parsed = parse_transcription_multipart('multipart/form-data; boundary="quoted.boundary:123"', body)
            assert parsed.model == valid_model
            assert parsed.response_format == valid_fmt

    ct_params, body_params = _build_multipart(
        [
            ("file", b"AUDIO", "clip.webm", "audio/webm; codecs=vp8, opus"),
            ("model", b"whisper-1", None, "text/plain; charset=utf-8;"),
            ("response_format", b"text", None, "text/plain; charset=utf-8;"),
        ]
    )
    parsed_params = parse_transcription_multipart(ct_params, body_params)
    assert parsed_params.extension == "webm"
    assert parsed_params.canonical_mime == "audio/webm"
    assert parsed_params.model == "whisper-1"
    assert parsed_params.response_format == "text"
    for bad_model in (
        b"gpt-4o-transcribe-diarize",
        b"gpt-5",
        b" whisper-1",
        b"whisper-1 ",
        b"",
        b"\xff",
    ):
        ct, body = _build_multipart(
            [
                ("file", b"AUDIO", "clip.wav", "audio/wav"),
                ("model", bad_model, None, None),
            ]
        )
        with pytest.raises(ChatGPTOAuthInvalidRequestError):
            parse_transcription_multipart(ct, body)

    for bad_fmt in (b"verbose_json", b"srt", b"vtt", b"diarized_json", b" json", b"", b"\xff"):
        ct, body = _build_multipart(
            [
                ("file", b"AUDIO", "clip.wav", "audio/wav"),
                ("response_format", bad_fmt, None, None),
            ]
        )
        with pytest.raises(ChatGPTOAuthInvalidRequestError):
            parse_transcription_multipart(ct, body)

    # Non-file fields uploaded as file parts must be rejected
    for field_name, val in (("model", b"whisper-1"), ("response_format", b"json")):
        ct, body = _build_multipart(
            [
                ("file", b"AUDIO", "clip.wav", "audio/wav"),
                (field_name, val, "sneaky.txt", "text/plain"),
            ]
        )
        with pytest.raises(ChatGPTOAuthInvalidRequestError):
            parse_transcription_multipart(ct, body)

    for unsupported_field in (
        "language",
        "prompt",
        "temperature",
        "stream",
        "timestamp_granularities",
        "timestamp_granularities[]",
        "include[]",
    ):
        ct, body = _build_multipart(
            [
                ("file", b"AUDIO", "clip.wav", "audio/wav"),
                (unsupported_field, b"en", None, None),
            ]
        )
        with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
            parse_transcription_multipart(ct, body)
        assert "unsupported transcription field" in str(caught.value)


def test_parse_transcription_multipart_boundary_framing_duplicates_and_size_limits() -> None:
    # Empty file -> 400
    ct_empty, body_empty = _build_multipart([("file", b"", "clip.wav", "audio/wav")])
    with pytest.raises(ChatGPTOAuthInvalidRequestError) as empty_err:
        parse_transcription_multipart(ct_empty, body_empty)
    assert str(empty_err.value) == "audio file must not be empty"

    # Missing file -> 400
    ct_no_file, body_no_file = _build_multipart([("model", b"whisper-1", None, None)])
    with pytest.raises(ChatGPTOAuthInvalidRequestError):
        parse_transcription_multipart(ct_no_file, body_no_file)

    # Duplicate field -> 400
    ct_dup, body_dup = _build_multipart(
        [
            ("file", b"A", "clip.wav", "audio/wav"),
            ("model", b"whisper-1", None, None),
            ("model", b"whisper-1", None, None),
        ]
    )
    with pytest.raises(ChatGPTOAuthInvalidRequestError):
        parse_transcription_multipart(ct_dup, body_dup)

    # Boundary prefix appearing inside binary audio payload without \r\n or -- must NOT split early
    embedded = b"RIFF\r\n--bndryNOT_A_DELIM_WAVE"
    ct_emb, body_emb = _build_multipart([("file", embedded, "clip.wav", "audio/wav")], boundary="bndry")
    parsed_emb = parse_transcription_multipart(ct_emb, body_emb)
    assert parsed_emb.audio_bytes == embedded

    # Invalid boundaries & malformed framing
    valid_body = body_emb
    for bad_ct in (
        "multipart/form-data",
        "multipart/form-data; boundary=",
        'multipart/form-data; boundary=""',
        "multipart/form-data; boundary=a; boundary=b",
        f"multipart/form-data; boundary={'a' * 71}",
        'multipart/form-data; boundary="has space"',
    ):
        with pytest.raises(ChatGPTOAuthInvalidRequestError):
            parse_transcription_multipart(bad_ct, valid_body)

    for bad_body in (
        b"preamble\r\n" + body_emb,
        body_emb[:-4],  # missing closing --
        body_emb + b"trailing-garbage",
        b"--bndry\r\n\r\nAUDIO\r\n--bndry--\r\n",  # missing headers
        b'--bndry\r\nContent-Disposition: attachment; name="file"\r\n\r\nAUDIO\r\n--bndry--\r\n',
        b'--bndry\r\nContent-Disposition: form-data\r\n\r\nAUDIO\r\n--bndry--\r\n',
        (
            b'--bndry\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
            b"Content-Transfer-Encoding: base64\r\n\r\nQVVESU8=\r\n--bndry--\r\n"
        ),
    ):
        with pytest.raises(ChatGPTOAuthInvalidRequestError):
            parse_transcription_multipart("multipart/form-data; boundary=bndry", bad_body)

    # > 50 MiB file -> TranscriptionPayloadTooLargeError (413)
    ct_over, body_over = _build_multipart([("file", b"x" * (MAX_AUDIO_FILE_BYTES + 1), "clip.wav", "audio/wav")])
    with pytest.raises(TranscriptionPayloadTooLargeError) as large_err:
        parse_transcription_multipart(ct_over, body_over)
    assert str(large_err.value) == "audio file exceeds 50 MiB"


def test_parse_transcription_multipart_48_mib_fast_path() -> None:
    payload_48m = b"\x01\x02\x03\x04" * (12 * 1024 * 1024)  # 48 MiB
    ct, body = _build_multipart(
        [
            ("model", b"gpt-4o-transcribe", None, None),
            ("file", payload_48m, "large.webm", "audio/webm"),
        ]
    )
    t0 = time.perf_counter()
    parsed = parse_transcription_multipart(ct, body)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(parsed.audio_bytes) == 48 * 1024 * 1024
    assert parsed.extension == "webm"
    assert parsed.canonical_mime == "audio/webm"
    assert elapsed_ms < 200.0


def test_audio_transcriptions_route_e2e_formats_refresh_caps_and_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    make_jwt: Any,
) -> None:
    received: list[dict[str, Any]] = []
    mode: dict[str, Any] = {"status": 200, "body": b'{"text":"Transcribed hello!"}', "headers": {}}

    refreshed_access = make_jwt(
        {"exp": 9999999999, "https://api.openai.com/auth": {"chatgpt_account_id": "acc-transcribe"}}
    )
    initial_access = make_jwt(
        {"exp": 9999999999, "https://api.openai.com/auth": {"chatgpt_account_id": "acc-transcribe"}}
    )
    id_tok = make_jwt(
        {"exp": 9999999999, "https://api.openai.com/auth": {"chatgpt_account_id": "acc-transcribe"}}
    )
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {
                    "access_token": initial_access,
                    "refresh_token": "rt-transcribe-secret",
                    "id_token": id_tok,
                },
            }
        ),
        encoding="utf-8",
    )

    class UpstreamHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            if self.path == "/oauth/token":
                resp = json.dumps(
                    {"access_token": refreshed_access, "refresh_token": "rt-transcribe-2", "id_token": id_tok}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return

            received.append(
                {
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "raw": raw,
                }
            )
            if mode.get("unauthorized_once"):
                mode["unauthorized_once"] = False
                self.send_response(401)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            status = mode["status"]
            body: bytes = mode["body"]
            self.send_response(status)
            for hk, hv in mode.get("headers", {}).items():
                self.send_header(hk, hv)
            if not mode.get("omit_content_length"):
                self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *args: object) -> None:
            del args

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        base_codex_url = f"http://127.0.0.1:{httpd.server_port}/backend-api/codex"
        monkeypatch.setenv("CODEX_REFRESH_TOKEN_URL_OVERRIDE", f"http://127.0.0.1:{httpd.server_port}/oauth/token")
        provider = ChatGPTOAuthProvider(base_url=base_codex_url, auth_json_path=str(auth_file), timeout=5.0)
        monkeypatch.setattr(server_mod, "_provider", provider)
        client = TestClient(server_mod.app, raise_server_exceptions=False)

        # 1. Non-multipart Content-Type -> 415
        bad_ct = client.post("/v1/audio/transcriptions", content=b"{}", headers={"Content-Type": "application/json"})
        assert bad_ct.status_code == 415
        assert bad_ct.json()["error"]["message"] == "request Content-Type must be multipart/form-data"

        # 2. All 5 formats round-trip + verify upstream multipart body, UUID boundary, canonical MIME, headers
        for ext, part_mime, expected_canonical in (
            ("wav", "audio/x-wav", "audio/wav"),
            ("mp3", "audio/mp3", "audio/mpeg"),
            ("m4a", "audio/x-m4a", "audio/mp4"),
            ("webm", "video/webm", "audio/webm"),
            ("ogg", "application/ogg", "audio/ogg"),
        ):
            received.clear()
            raw_audio = f"RAW-{ext}-BYTES".encode("ascii")
            resp = client.post(
                "/v1/audio/transcriptions",
                files={"file": (f"sample.{ext}", raw_audio, part_mime)},
                data={"model": "gpt-4o-transcribe", "response_format": "json"},
                headers={"Origin": "chrome-extension://abcdefghijklmnop"},
            )
            assert resp.status_code == 200, resp.text
            assert resp.json() == {"text": "Transcribed hello!"}
            assert resp.headers["access-control-allow-origin"] == "chrome-extension://abcdefghijklmnop"
            assert len(received) == 1
            up = received[0]
            assert up["path"] == "/backend-api/transcribe"
            assert up["headers"]["authorization"] == f"Bearer {initial_access}"
            assert up["headers"]["chatgpt-account-id"] == "acc-transcribe"
            assert up["headers"]["originator"] == "codex_cli_rs"
            assert "session_id" not in up["headers"]
            up_ct = up["headers"]["content-type"]
            assert up_ct.startswith("multipart/form-data; boundary=")
            up_boundary = up_ct.split("boundary=", 1)[1]
            uuid.UUID(up_boundary)  # must be a valid fresh UUID
            up_parsed = parse_transcription_multipart(up_ct, up["raw"])
            assert up_parsed.audio_bytes == raw_audio
            assert up_parsed.canonical_mime == expected_canonical
            assert f'filename="audio.{ext}"'.encode("ascii") in up["raw"]

        # 3. response_format="text" returns text/plain; charset=utf-8
        text_resp = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("clip.ogg", b"OggS", "audio/ogg")},
            data={"model": "whisper-1", "response_format": "text"},
        )
        assert text_resp.status_code == 200
        assert text_resp.headers["content-type"] == "text/plain; charset=utf-8"
        assert text_resp.text == "Transcribed hello!"

        # 4. 401 triggers 1 refresh_after_unauthorized and succeeds on retry
        received.clear()
        mode["unauthorized_once"] = True
        retry_resp = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("clip.wav", b"RIFF", "audio/wav")},
        )
        assert retry_resp.status_code == 200
        assert len(received) == 2
        assert received[0]["headers"]["authorization"] == f"Bearer {initial_access}"
        assert received[1]["headers"]["authorization"] == f"Bearer {refreshed_access}"

        # 5. 429 preserves Retry-After and redacts tokens
        mode["status"] = 429
        mode["headers"] = {"Retry-After": "12"}
        mode["body"] = f"rate limited token={refreshed_access}".encode()
        rl_resp = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("clip.wav", b"RIFF", "audio/wav")},
        )
        assert rl_resp.status_code == 429
        assert rl_resp.headers.get("retry-after") == "12"
        assert refreshed_access not in rl_resp.text

        # 5b. 302 redirect is refused and mapped to HTTP 502 upstream_error without forwarding Location
        received.clear()
        mode["status"] = 302
        mode["headers"] = {"Location": f"http://127.0.0.1:{httpd.server_port}/redirected"}
        mode["body"] = b""
        redir_resp = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("clip.wav", b"RIFF", "audio/wav")},
        )
        assert redir_resp.status_code == 502
        assert redir_resp.json()["error"]["type"] == "upstream_error"
        assert redir_resp.json()["error"]["message"] == "Codex transcription failed: upstream redirect is not allowed"
        assert "location" not in redir_resp.headers
        assert len(received) == 1

        # 6. 2xx > 64 KiB cap (both with Content-Length and without Content-Length) -> 502
        mode["status"] = 200
        mode["headers"] = {"Content-Type": "application/json"}
        oversized_json = json.dumps({"text": "a" * (64 * 1024)}).encode("utf-8")
        mode["body"] = oversized_json
        for omit_cl in (False, True):
            mode["omit_content_length"] = omit_cl
            big_resp = client.post(
                "/v1/audio/transcriptions",
                files={"file": ("clip.wav", b"RIFF", "audio/wav")},
            )
            assert big_resp.status_code == 502
            assert big_resp.json()["error"]["type"] == "upstream_protocol_error"
            assert "aaaa" not in big_resp.text
        mode["omit_content_length"] = False

        # 7. Malformed 2xx JSON / missing string text -> 502 without leaking transcript content
        for bad_upstream in (
            b"not-json-secret-transcript",
            b'["secret-transcript"]',
            b'{"wrong":"secret-transcript"}',
            b'{"text":12345}',
            b'{"text":null}',
        ):
            mode["body"] = bad_upstream
            bad_up_resp = client.post(
                "/v1/audio/transcriptions",
                files={"file": ("clip.wav", b"RIFF", "audio/wav")},
            )
            assert bad_up_resp.status_code == 502
            assert bad_up_resp.json()["error"]["type"] == "upstream_protocol_error"
            assert "secret-transcript" not in bad_up_resp.text

        # 8. File > 50 MiB within 50 MiB + 64 KiB envelope -> 413 "audio file exceeds 50 MiB"
        ct_file_413, body_file_413 = _build_multipart(
            [("file", b"z" * (MAX_AUDIO_FILE_BYTES + 1), "clip.wav", "audio/wav")]
        )
        assert len(body_file_413) < TRANSCRIPTION_MULTIPART_LIMIT_BYTES
        file_413_resp = client.post(
            "/v1/audio/transcriptions",
            content=body_file_413,
            headers={"Content-Type": ct_file_413},
        )
        assert file_413_resp.status_code == 413
        assert file_413_resp.json()["error"]["message"] == "audio file exceeds 50 MiB"

        # 9. Total request body > 50 MiB + 64 KiB -> 413 "request body exceeds 50 MiB"
        env_413_resp = client.post(
            "/v1/audio/transcriptions",
            content=b"z" * (TRANSCRIPTION_MULTIPART_LIMIT_BYTES + 1),
            headers={"Content-Type": "multipart/form-data; boundary=abc"},
        )
        assert env_413_resp.status_code == 413
        assert env_413_resp.json()["error"]["message"] == "request body exceeds 50 MiB"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)

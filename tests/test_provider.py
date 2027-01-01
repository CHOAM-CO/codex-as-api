from __future__ import annotations

import http.client
import io
import json
import socket
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

import codex_as_api.provider as provider_module
from codex_as_api import __version__
from codex_as_api.auth import (
    ChatGPTOAuthCatalogUnavailableError,
    ChatGPTOAuthError,
    ChatGPTOAuthInvalidRequestError,
    ChatGPTOAuthMissingError,
    ChatGPTOAuthModelNotFoundError,
    ChatGPTOAuthProtocolError,
    ChatGPTOAuthRefreshError,
    ChatGPTOAuthUpstreamError,
)
from codex_as_api.messages import Message, MessageRole, ToolCall, ToolSchema
from codex_as_api.model_capabilities import (
    RESPONSES_LITE_ENV,
    CatalogLoadResult,
    ModelReasoningLevel,
)
from codex_as_api.provider import (
    REMOTE_COMPACTION_MARKER,
    RESPONSE_CHAIN_CAPACITY,
    ChatGPTOAuthProvider,
    _apply_responses_lite_payload,
    _decode_sse_block,
    _filter_compacted_history_items,
    _has_any_image_detail,
    _has_input_images,
    _has_original_image_detail,
    _image_generation_from_item,
    _message_item,
    _messages_to_response_items,
    _ResponseChainStore,
    _set_reasoning_payload,
    _split_instructions_and_input,
    _text_from_response_items,
    _tool_call_from_response_item,
    _tool_schema_to_response_dict,
    _usage_from_response,
    _validate_image_content_items,
    _validate_response_event,
    _web_search_event_from_response_item,
    codex_cli_headers_for_version,
    codex_session_headers,
    normalize_native_responses_input,
    normalize_native_responses_tools,
    resolve_codex_cli_version,
    resolve_model_reasoning_effort,
)

_ORIGINAL_GET_MODEL_CATALOG = ChatGPTOAuthProvider.get_model_catalog


@pytest.fixture(autouse=True)
def _isolate_responses_lite_mode(monkeypatch, model_catalog_snapshot):
    monkeypatch.setenv(RESPONSES_LITE_ENV, "auto")
    monkeypatch.setattr(
        ChatGPTOAuthProvider,
        "get_model_catalog",
        lambda _self: model_catalog_snapshot,
    )


def _provider_messages() -> list[Message]:
    return [
        Message(role=MessageRole.SYSTEM, content="You are helpful."),
        Message(role=MessageRole.USER, content="Hello"),
    ]


def _provider_usage(input_tokens: int = 1, output_tokens: int = 1) -> dict:
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "input_tokens_details": {"cached_tokens": 0},
    }


def _provider_messages_with_image_detail(detail: str) -> list[Message]:
    return [
        Message(role=MessageRole.SYSTEM, content="You are helpful."),
        Message(
            role=MessageRole.USER,
            content="Inspect this image.",
            content_parts=(
                {"type": "input_text", "text": "Inspect this image."},
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,AAAA",
                    "detail": detail,
                },
            ),
        ),
    ]


def test_image_capability_scans_only_responses_message_content():
    opaque_image_shape = {"type": "input_image", "detail": "original"}
    payload = {
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]}],
        "tools": [{"type": "function", "parameters": {"example": opaque_image_shape}}],
        "client_metadata": {"example": opaque_image_shape},
    }
    assert not _has_input_images(payload)
    assert not _has_any_image_detail(payload)
    assert not _has_original_image_detail(payload)

    payload["input"][0]["content"].append(
        {"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "original"}
    )
    assert _has_input_images(payload)
    assert _has_any_image_detail(payload)
    assert _has_original_image_detail(payload)


# ---------------------------------------------------------------------------
# ChatGPTOAuthProvider payload
# ---------------------------------------------------------------------------


def test_responses_payload_rejects_unmapped_max_tokens():
    provider = ChatGPTOAuthProvider()

    with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
        provider._responses_payload(  # noqa: SLF001 - regression test for backend payload
            _provider_messages(),
            model="gpt-5.5",
            max_tokens=1024,
        )
    assert "max_tokens" in str(caught.value)


@pytest.mark.parametrize("stop", ["", [], [""], ["", ""]])
def test_chat_stream_rejects_explicit_empty_stop_without_forwarding(stop, monkeypatch):
    provider = ChatGPTOAuthProvider()

    def forbidden_sse(*_args, **_kwargs):
        raise AssertionError("explicit stop must fail before upstream")

    monkeypatch.setattr(provider, "_post_sse", forbidden_sse)

    with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
        list(provider.chat_stream(_provider_messages(), model="gpt-5.5", stop=stop))
    assert "stop is not supported" in str(caught.value)


def test_chat_stream_rejects_non_empty_stop_before_transport(monkeypatch):
    provider = ChatGPTOAuthProvider()
    transport_calls = 0

    def forbidden_sse(*_args, **_kwargs):
        nonlocal transport_calls
        transport_calls += 1
        raise AssertionError("unsupported stop must fail before upstream")

    monkeypatch.setattr(provider, "_post_sse", forbidden_sse)

    with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
        list(provider.chat_stream(_provider_messages(), model="gpt-5.5", stop=["END"]))
    assert "stop is not supported" in str(caught.value)

    assert transport_calls == 0


@pytest.mark.parametrize(
    "model",
    ["gpt-5.2", "gpt-5.3-codex", "gpt-5.3-codex-spark"],
)
def test_responses_payload_rejects_original_image_detail_for_unsupported_model(model: str):
    provider = ChatGPTOAuthProvider()

    with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
        provider._responses_payload(  # noqa: SLF001
            _provider_messages_with_image_detail("original"),
            model=model,
            responses_lite=False,
        )
    assert "image detail" in str(caught.value)


def test_responses_payload_rejects_unknown_model_before_capability_checks():
    provider = ChatGPTOAuthProvider()

    with pytest.raises(ChatGPTOAuthModelNotFoundError):
        provider._responses_payload(  # noqa: SLF001
            _provider_messages_with_image_detail("original"),
            model="future-model",
            responses_lite=False,
        )


@pytest.mark.parametrize("detail", ["auto", "low", "high"])
def test_responses_payload_preserves_non_original_image_detail_for_gpt_5_2(detail: str):
    provider = ChatGPTOAuthProvider()

    payload = provider._responses_payload(  # noqa: SLF001
        _provider_messages_with_image_detail(detail),
        model="gpt-5.2",
        responses_lite=False,
    )

    assert payload["input"][0]["content"][1]["detail"] == detail


@pytest.mark.parametrize("operation", ["generate", "inspect"])
def test_image_reference_paths_reject_original_detail_for_gpt_5_2(operation: str):
    provider = ChatGPTOAuthProvider()
    provider._collect_response_output_items = lambda _payload: pytest.fail(  # type: ignore[method-assign]  # noqa: SLF001
        "private transport must not start"
    )
    images = [{"image_url": "data:image/png;base64,AAAA", "detail": "original"}]

    with pytest.raises(ChatGPTOAuthInvalidRequestError):
        if operation == "generate":
            provider.generate_image("Draw this", model="gpt-5.2", reference_images=images)
        else:
            provider.inspect_images("Inspect this", model="gpt-5.2", images=images)


def test_responses_payload_includes_web_search_sources():
    provider = ChatGPTOAuthProvider()
    web_search_tool = ToolSchema(
        name="web_search",
        description="Web search",
        parameters={
            "__codex_as_api_tool_type": "web_search",
            "openai_tool": {"type": "web_search", "external_web_access": True},
        },
    )

    payload = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model="gpt-5.5",
        tools=[web_search_tool],
        tool_choice={"type": "web_search"},
        temperature=None,
        reasoning_effort="low",
        stop=None,
        prompt_cache_key=None,
    )

    assert payload["tools"] == [{"type": "web_search", "external_web_access": True}]
    assert payload["tool_choice"] == {"type": "web_search"}
    assert payload["include"] == ["reasoning.encrypted_content", "web_search_call.action.sources"]


def test_responses_payload_reasoning_includes_encrypted_content():
    provider = ChatGPTOAuthProvider()

    payload = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model="gpt-5.5",
        reasoning_effort="high",
    )

    assert payload["reasoning"] == {"effort": "high", "summary": "auto"}
    assert payload["include"] == ["reasoning.encrypted_content"]


def test_responses_payload_forces_responses_lite_shape():
    provider = ChatGPTOAuthProvider()
    tool = ToolSchema(name="lookup", description="Lookup", parameters={"type": "object"})

    payload = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model="gpt-5.6-sol",
        tools=[tool],
        reasoning_effort="low",
        responses_lite=True,
    )

    assert "tools" not in payload
    assert payload["tool_choice"] == "auto"
    assert payload["parallel_tool_calls"] is False
    assert payload["reasoning"]["context"] == "all_turns"
    assert payload["include"] == ["reasoning.encrypted_content"]
    assert payload["input"][0] == {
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
    assert payload["input"][1] == {
        "type": "message",
        "role": "developer",
        "content": [{"type": "input_text", "text": "You are helpful."}],
    }


def test_explicit_responses_lite_on_does_not_require_live_auto_flag():
    provider = ChatGPTOAuthProvider()

    payload = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model="gpt-5.5",
        responses_lite=True,
    )

    assert "tools" not in payload
    assert payload["input"][0] == {
        "type": "additional_tools",
        "role": "developer",
        "tools": [],
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"instructions": 1, "input": [], "tools": []},
        {"instructions": "system", "input": None, "tools": []},
        {"instructions": "system", "input": [], "tools": None},
        {"instructions": "system", "input": [], "tools": [], "reasoning": None},
    ],
)
def test_responses_lite_rejects_malformed_internal_shape(payload):
    with pytest.raises(ChatGPTOAuthInvalidRequestError):
        _apply_responses_lite_payload(payload, [])


def test_responses_lite_absent_reasoning_gets_official_context():
    payload = {"instructions": "system", "input": [], "tools": []}

    _apply_responses_lite_payload(payload, [])

    assert payload["reasoning"] == {"context": "all_turns"}


def test_responses_payload_lite_always_starts_with_additional_tools_array():
    provider = ChatGPTOAuthProvider()

    payload = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model="gpt-5.6-sol",
    )

    assert payload["input"][0] == {
        "type": "additional_tools",
        "role": "developer",
        "tools": [],
    }
    assert payload["input"][1] == {
        "type": "message",
        "role": "developer",
        "content": [{"type": "input_text", "text": "You are helpful."}],
    }
    assert payload["reasoning"] == {
        "effort": "low",
        "summary": "auto",
        "context": "all_turns",
    }


def test_forced_lite_unknown_model_is_rejected():
    provider = ChatGPTOAuthProvider()

    with pytest.raises(ChatGPTOAuthModelNotFoundError):
        provider._responses_payload(  # noqa: SLF001
            _provider_messages(),
            model="unknown-model",
            responses_lite=True,
        )


@pytest.mark.parametrize(
    ("model", "default_effort"),
    [
        ("gpt-5.6-sol", "low"),
        ("gpt-5.6-terra", "medium"),
        ("gpt-5.6-luna", "medium"),
    ],
)
def test_gpt_5_6_payloads_apply_catalog_reasoning_defaults(
    model: str,
    default_effort: str,
):
    provider = ChatGPTOAuthProvider()

    payload = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model=model,
    )

    assert payload["reasoning"] == {
        "effort": default_effort,
        "summary": "auto",
        "context": "all_turns",
    }


def test_standard_reasoning_mode_is_rejected_instead_of_silently_omitted():
    provider = ChatGPTOAuthProvider()

    with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
        provider._responses_payload(  # noqa: SLF001
            _provider_messages(),
            model="gpt-5.6-sol",
            reasoning_mode="standard",
            responses_lite=False,
        )
    assert "not supported" in str(caught.value)


def test_responses_payload_responses_lite_auto_uses_capability_table():
    provider = ChatGPTOAuthProvider()

    payload = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model="gpt-5.5",
        service_tier="priority",
        responses_lite="auto",
    )
    fast_payload = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model="gpt-5.5",
        service_tier="fast",
    )

    assert "tools" in payload
    assert payload["text"] == {"verbosity": "medium"}
    assert payload["service_tier"] == "priority"
    assert fast_payload["service_tier"] == "priority"
    with pytest.raises(ChatGPTOAuthModelNotFoundError):
        provider._responses_payload(  # noqa: SLF001
            _provider_messages(),
            model="unknown-model",
            service_tier="priority",
        )


def test_default_service_tier_is_omitted():
    provider = ChatGPTOAuthProvider()

    payload = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model="gpt-5.6-sol",
        service_tier="default",
    )

    assert "service_tier" not in payload


def test_safety_identifier_is_rejected_before_transport():
    provider = ChatGPTOAuthProvider()

    with pytest.raises(ChatGPTOAuthInvalidRequestError):
        provider._responses_payload(  # noqa: SLF001
            _provider_messages(),
            model="gpt-5.5",
            safety_identifier="stable-user-id",
        )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"mode": "implicit"},
        {"mode": "implicit", "ttl": "30m"},
        {"mode": "explicit", "ttl": "30m"},
    ],
)
def test_prompt_cache_options_are_rejected_before_transport(options):
    provider = ChatGPTOAuthProvider()

    with pytest.raises(ChatGPTOAuthInvalidRequestError):
        provider._responses_payload(  # noqa: SLF001
            _provider_messages(),
            model="gpt-5.6-sol",
            prompt_cache_options=options,
        )


def test_image_prompt_cache_breakpoint_is_rejected():
    with pytest.raises(ChatGPTOAuthInvalidRequestError):
        _validate_image_content_items(
            [
                {
                    "image_url": "data:image/png;base64,AAAA",
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                }
            ]
        )


def test_null_prompt_cache_breakpoint_is_omitted_from_structured_content():
    item = _message_item(
        "user",
        "hello",
        content_parts=(
            {
                "type": "input_text",
                "text": "hello",
                "prompt_cache_breakpoint": None,
            },
        ),
    )

    assert item["content"] == [{"type": "input_text", "text": "hello"}]


def test_tool_schema_property_named_prompt_cache_breakpoint_is_preserved():
    provider = ChatGPTOAuthProvider()
    tool = ToolSchema(
        name="lookup",
        description="Lookup",
        parameters={
            "type": "object",
            "properties": {"prompt_cache_breakpoint": {"type": "string"}},
        },
    )

    payload = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model="gpt-5.6-sol",
        tools=[tool],
        responses_lite=False,
    )

    assert payload["tools"][0]["parameters"] == tool.parameters


def test_nested_text_verbosity_is_validated_without_top_level_verbosity():
    provider = ChatGPTOAuthProvider()

    payload = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model="gpt-5.5",
        text={"verbosity": "high"},
    )

    assert payload["text"] == {"verbosity": "high"}
    with pytest.raises(ChatGPTOAuthError) as caught:
        provider._responses_payload(  # noqa: SLF001
            _provider_messages(),
            model="gpt-5.5",
            text={"verbosity": "verbose"},
        )
    assert "text.verbosity must be one of" in str(caught.value)


@pytest.mark.parametrize(
    "text",
    [
        {"future": True},
        {"format": "json"},
        {"format": {"type": "json_object", "future": True}},
        {"format": {"type": "json_schema", "schema": []}},
    ],
)
def test_text_options_reject_malformed_or_unknown_fields(text):
    provider = ChatGPTOAuthProvider()

    with pytest.raises(ChatGPTOAuthInvalidRequestError):
        provider._responses_payload(  # noqa: SLF001
            _provider_messages(),
            model="gpt-5.5",
            text=text,
        )


def test_null_text_verbosity_is_omitted_then_live_default_is_applied():
    provider = ChatGPTOAuthProvider()

    payload = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model="gpt-5.5",
        text={"verbosity": None},
    )

    assert payload["text"] == {"verbosity": "medium"}


def test_text_format_is_forwarded_when_model_does_not_support_verbosity(
    monkeypatch,
    model_catalog_snapshot,
):
    provider = ChatGPTOAuthProvider()
    capability = replace(
        model_catalog_snapshot.model("gpt-5.5"),
        support_verbosity=False,
        default_verbosity=None,
    )
    monkeypatch.setattr(
        provider,
        "resolve_model",
        lambda _requested=None: (model_catalog_snapshot, capability),
    )

    payload = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model="gpt-5.5",
        text={"format": {"type": "json_object"}, "verbosity": None},
    )

    assert payload["text"] == {"format": {"type": "json_object"}}


def test_verbosity_requires_live_model_support(
    monkeypatch,
    model_catalog_snapshot,
):
    provider = ChatGPTOAuthProvider()
    capability = replace(
        model_catalog_snapshot.model("gpt-5.5"),
        support_verbosity=False,
        default_verbosity=None,
    )
    monkeypatch.setattr(
        provider,
        "resolve_model",
        lambda _requested=None: (model_catalog_snapshot, capability),
    )

    with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
        provider._responses_payload(  # noqa: SLF001
            _provider_messages(),
            model="gpt-5.5",
            verbosity="high",
        )
    assert "verbosity" in str(caught.value)


def test_responses_payload_parallel_tool_calls_uses_transport_mode(model_catalog_snapshot):
    provider = ChatGPTOAuthProvider()

    payload = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model="gpt-5.5",
        parallel_tool_calls=True,
    )
    lite_payload = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model="gpt-5.6-sol",
        parallel_tool_calls=False,
        responses_lite=True,
    )

    assert payload["parallel_tool_calls"] is True
    assert lite_payload["parallel_tool_calls"] is False
    with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
        provider._responses_payload(  # noqa: SLF001
            _provider_messages(),
            model="gpt-5.6-sol",
            parallel_tool_calls=True,
            responses_lite=True,
        )
    assert "Responses Lite" in str(caught.value)


def test_live_input_modalities_gate_only_present_content(
    monkeypatch,
    model_catalog_snapshot,
):
    provider = ChatGPTOAuthProvider()
    base = model_catalog_snapshot.model("gpt-5.5")
    image_only = replace(base, input_modalities=("image",))
    monkeypatch.setattr(
        provider,
        "resolve_model",
        lambda _requested=None: (model_catalog_snapshot, image_only),
    )
    image_messages = [
        Message(
            role=MessageRole.USER,
            content="",
            content_parts=(
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
            ),
        )
    ]

    payload = provider._responses_payload(image_messages, model="image-only")  # noqa: SLF001
    assert payload["input"][0]["content"][0]["type"] == "input_image"
    with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
        provider._responses_payload(  # noqa: SLF001
            [Message(role=MessageRole.USER, content="text")],
            model="image-only",
        )
    assert "text input" in str(caught.value)

    audio_only = replace(base, input_modalities=("audio",))
    monkeypatch.setattr(
        provider,
        "resolve_model",
        lambda _requested=None: (model_catalog_snapshot, audio_only),
    )
    audio_messages = [
        Message(
            role=MessageRole.USER,
            content="",
            content_parts=(
                {"type": "input_audio", "audio_url": "data:audio/wav;base64,AAAA"},
            ),
        )
    ]
    payload = provider._responses_payload(audio_messages, model="audio-only")  # noqa: SLF001
    assert payload["input"][0]["content"][0]["type"] == "input_audio"


def test_image_generation_requires_live_image_capability(
    monkeypatch,
    model_catalog_snapshot,
):
    provider = ChatGPTOAuthProvider()
    text_only = replace(
        model_catalog_snapshot.model("gpt-5.5"),
        input_modalities=("text",),
    )
    monkeypatch.setattr(
        provider,
        "resolve_model",
        lambda _requested=None: (model_catalog_snapshot, text_only),
    )

    with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
        provider.generate_image("Draw", model="text-only")
    assert "image generation" in str(caught.value)


def test_responses_payload_client_metadata_mode_overlays_reserved_keys(auth_json_factory):
    path = auth_json_factory()
    provider = ChatGPTOAuthProvider(auth_json_path=str(path))

    payload = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model="gpt-5.5",
        client_metadata={"app": "kept", "session_id": "session-root", "turn_id": "user-value"},
        codex_metadata=True,
    )

    metadata = payload["client_metadata"]
    assert metadata["app"] == "kept"
    assert metadata["session_id"] == "session-root"
    assert metadata["thread_id"] == "session-root"
    assert metadata["turn_id"] != "user-value"
    assert metadata["x-codex-installation-id"]
    turn_metadata = json.loads(metadata["x-codex-turn-metadata"])
    assert turn_metadata["source"] == "codex-as-api"
    assert turn_metadata["session_id"] == "session-root"
    assert turn_metadata["thread_id"] == "session-root"
    assert payload["prompt_cache_key"] == "session-root"


def test_responses_payload_codex_metadata_preserves_thread_and_refreshes_only_turn_identity(auth_json_factory):
    provider = ChatGPTOAuthProvider(auth_json_path=str(auth_json_factory()))
    options = {
        "model": "gpt-5.5",
        "client_metadata": {"session_id": "session-root", "thread_id": "thread-child"},
        "codex_metadata": True,
    }

    first = provider._responses_payload(_provider_messages(), **options)  # noqa: SLF001
    second = provider._responses_payload(_provider_messages(), **options)  # noqa: SLF001
    first_metadata = first["client_metadata"]
    second_metadata = second["client_metadata"]

    assert first_metadata["session_id"] == second_metadata["session_id"] == "session-root"
    assert first_metadata["thread_id"] == second_metadata["thread_id"] == "thread-child"
    assert first_metadata["x-codex-installation-id"] == second_metadata["x-codex-installation-id"]
    assert first_metadata["x-codex-window-id"] == second_metadata["x-codex-window-id"]
    assert first_metadata["turn_id"] != second_metadata["turn_id"]


def test_codex_metadata_installation_id_uses_project_auth_path(monkeypatch, tmp_path):
    codex_home = tmp_path / "custom-codex-home"
    project_home = tmp_path / "project-home"
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("CODEX_AS_API_HOME", str(project_home))
    monkeypatch.delenv("CODEX_AS_API_AUTH_PATH", raising=False)
    options = {
        "model": "gpt-5.5",
        "client_metadata": {"session_id": "session-root"},
        "codex_metadata": True,
    }

    implicit = ChatGPTOAuthProvider()._responses_payload(_provider_messages(), **options)  # noqa: SLF001
    explicit = ChatGPTOAuthProvider(auth_json_path=str(project_home / "auth.json"))._responses_payload(  # noqa: SLF001
        _provider_messages(),
        **options,
    )

    assert (
        implicit["client_metadata"]["x-codex-installation-id"]
        == explicit["client_metadata"]["x-codex-installation-id"]
    )


def test_responses_payload_codex_metadata_requires_explicit_session_identity():
    provider = ChatGPTOAuthProvider()

    with pytest.raises(ChatGPTOAuthInvalidRequestError):
        provider._responses_payload(  # noqa: SLF001
            _provider_messages(),
            model="gpt-5.5",
            codex_metadata=True,
        )


def test_responses_payload_prompt_cache_key_precedence_and_session_fallback():
    provider = ChatGPTOAuthProvider()

    fallback = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model="gpt-5.5",
        client_metadata={"session_id": "session-cache"},
    )
    explicit = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model="gpt-5.5",
        prompt_cache_key="explicit-cache",
        client_metadata={"session_id": "session-cache"},
    )
    absent = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model="gpt-5.5",
    )
    assert fallback["prompt_cache_key"] == "session-cache"
    assert explicit["prompt_cache_key"] == "explicit-cache"
    assert "prompt_cache_key" not in absent
    for reserved_key in ("session_id", "thread_id"):
        with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
            provider._responses_payload(  # noqa: SLF001
                _provider_messages(),
                model="gpt-5.5",
                prompt_cache_key="explicit-cache",
                client_metadata={reserved_key: "   ", "opaque": ""},
            )
        assert reserved_key in str(caught.value)

    opaque_empty = provider._responses_payload(  # noqa: SLF001
        _provider_messages(),
        model="gpt-5.5",
        client_metadata={"opaque": ""},
    )
    assert opaque_empty["client_metadata"]["opaque"] == ""


def test_chat_stream_adds_responses_lite_header(monkeypatch):
    provider = ChatGPTOAuthProvider()
    captured: dict[str, object] = {}
    output = [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "ok"}],
        }
    ]

    def fake_post_sse(path, payload, extra_headers=None):  # noqa: ANN001
        captured["path"] = path
        captured["payload"] = payload
        captured["headers"] = extra_headers
        yield {"type": "response.output_item.done", "item": output[0]}
        yield {
            "type": "response.completed",
            "response": {"id": "response-1", "output": [], "usage": _provider_usage()},
        }

    monkeypatch.setattr(provider, "_post_sse", fake_post_sse)
    list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol", responses_lite=True))

    assert captured["headers"]["x-openai-internal-codex-responses-lite"] == "true"


def test_chat_stream_marks_output_item_tool_calls_as_terminal_tool_calls(monkeypatch):
    provider = ChatGPTOAuthProvider()
    tool_call = {
        "type": "function_call",
        "id": "item-1",
        "call_id": "call-1",
        "name": "lookup",
        "arguments": '{"query":"one"}',
    }

    def fake_post_sse(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {"type": "response.output_item.done", "item": tool_call}
        yield {
            "type": "response.completed",
            "response": {
                "id": "response-1",
                "output": [tool_call],
                "usage": _provider_usage(),
            },
        }

    monkeypatch.setattr(provider, "_post_sse", fake_post_sse)

    events = list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))
    tool_calls = [event for event in events if event.get("type") == "tool_call"]
    finish = [event for event in events if event.get("type") == "finish"]

    assert [(event["id"], event["arguments"]) for event in tool_calls] == [
        ("call-1", '{"query":"one"}')
    ]
    assert [event["finish_reason"] for event in finish] == ["tool_calls"]


def _duplicate_tool_call_sse():
    yield {
        "type": "response.output_item.done",
        "item": {
            "type": "function_call",
            "call_id": "duplicate-call",
            "name": "first",
            "arguments": "{}",
        },
    }
    yield {
        "type": "response.output_item.done",
        "item": {
            "type": "function_call",
            "call_id": "duplicate-call",
            "name": "second",
            "arguments": "{}",
        },
    }


def test_chat_stream_rejects_duplicate_tool_call_ids(monkeypatch):
    provider = ChatGPTOAuthProvider()

    def duplicate_post_sse(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        return _duplicate_tool_call_sse()

    monkeypatch.setattr(provider, "_post_sse", duplicate_post_sse)

    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))
    assert "duplicate call_id" in str(caught.value)


def test_chat_rejects_duplicate_tool_call_ids(monkeypatch):
    provider = ChatGPTOAuthProvider()

    def duplicate_post_sse(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        return _duplicate_tool_call_sse()

    monkeypatch.setattr(provider, "_post_sse", duplicate_post_sse)

    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        provider.chat(_provider_messages(), model="gpt-5.6-sol")
    assert "duplicate call_id" in str(caught.value)


def _custom_tool_call_sse():
    yield {
        "type": "response.output_item.done",
        "item": {
            "type": "custom_tool_call",
            "call_id": "custom-call",
            "name": "shell",
            "input": '{"command":"pwd"}',
        },
    }


def test_chat_stream_rejects_custom_tool_call_output(monkeypatch):
    provider = ChatGPTOAuthProvider()
    monkeypatch.setattr(provider, "_post_sse", lambda *_args, **_kwargs: _custom_tool_call_sse())

    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))
    assert "custom_tool_call" in str(caught.value)


def test_chat_rejects_custom_tool_call_output(monkeypatch):
    provider = ChatGPTOAuthProvider()
    monkeypatch.setattr(provider, "_post_sse", lambda *_args, **_kwargs: _custom_tool_call_sse())

    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        provider.chat(_provider_messages(), model="gpt-5.6-sol")
    assert "custom_tool_call" in str(caught.value)


def test_chat_stream_rejects_eof_before_response_completed(monkeypatch):
    provider = ChatGPTOAuthProvider()

    def truncated_post_sse(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {"type": "response.output_text.delta", "delta": "partial"}

    monkeypatch.setattr(provider, "_post_sse", truncated_post_sse)

    with pytest.raises(ChatGPTOAuthError) as caught:
        list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))
    assert "ended before response.completed" in str(caught.value)


def test_chat_stream_stops_reading_after_response_completed(monkeypatch):
    provider = ChatGPTOAuthProvider()
    output = [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "ok"}],
        }
    ]

    def post_sse_with_trailing_failure(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {"type": "response.output_item.done", "item": output[0]}
        yield {
            "type": "response.completed",
            "response": {
                "id": "response-1",
                "output": [],
                "usage": _provider_usage(),
            },
        }
        raise AssertionError("events after response.completed must not be consumed")

    monkeypatch.setattr(provider, "_post_sse", post_sse_with_trailing_failure)

    events = list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))

    assert events[-1]["type"] == "finish"


def test_previous_response_id_replays_exact_output_item_done_without_private_wire(monkeypatch):
    provider = ChatGPTOAuthProvider()
    requests: list[dict] = []
    response_ids = iter(["resp-root", "resp-branch-a", "resp-branch-b"])
    root_output = [
        {
            "type": "reasoning",
            "id": "reasoning-1",
            "encrypted_content": "encrypted-root",
            "summary": [{"type": "summary_text", "text": "root summary"}],
        },
        {
            "type": "function_call",
            "id": "item-call-1",
            "call_id": "call-1",
            "name": "lookup",
            "arguments": '{"query":"root"}',
        },
        {
            "type": "message",
            "id": "message-1",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "root answer"}],
        },
    ]

    def completed_sse(_path, payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        requests.append(deepcopy(payload))
        response_id = next(response_ids)
        output = (
            root_output
            if response_id == "resp-root"
            else [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "branch answer"}],
                }
            ]
        )
        for item in output:
            yield {"type": "response.output_item.done", "item": item}
        yield {
            "type": "response.completed",
            "response": {
                "id": response_id,
                "output": output,
                "usage": _provider_usage(),
            },
        }

    monkeypatch.setattr(provider, "_post_sse", completed_sse)
    root = provider.chat(_provider_messages(), model="gpt-5.5")
    root_output[0]["encrypted_content"] = "mutated-after-completion"

    branch_a_messages = [
        Message(role=MessageRole.SYSTEM, content="You are helpful."),
        Message(role=MessageRole.USER, content="branch a"),
    ]
    branch_b_messages = [
        Message(role=MessageRole.SYSTEM, content="You are helpful."),
        Message(role=MessageRole.USER, content="branch b"),
    ]
    list(
        provider.chat_stream(
            branch_a_messages,
            model="gpt-5.5",
            previous_response_id=root.response_id,
        )
    )
    list(
        provider.chat_stream(
            branch_b_messages,
            model="gpt-5.5",
            previous_response_id=root.response_id,
        )
    )

    root_input = requests[0]["input"]
    stored_root_output = deepcopy(root_output)
    stored_root_output[0]["encrypted_content"] = "encrypted-root"
    branch_a_current = requests[1]["input"][-1]
    branch_b_current = requests[2]["input"][-1]
    assert root.response_id == "resp-root"
    assert "previous_response_id" not in requests[1]
    assert "previous_response_id" not in requests[2]
    assert requests[1]["input"] == [*root_input, *stored_root_output, branch_a_current]
    assert requests[2]["input"] == [*root_input, *stored_root_output, branch_b_current]
    assert branch_a_current["content"][0]["text"] == "branch a"
    assert branch_b_current["content"][0]["text"] == "branch b"


def test_unknown_previous_response_id_fails_before_upstream(monkeypatch):
    provider = ChatGPTOAuthProvider()

    def forbidden_sse(*_args, **_kwargs):
        raise AssertionError("unknown previous_response_id must fail before upstream")

    monkeypatch.setattr(provider, "_post_sse", forbidden_sse)

    secret = "access-token-sentinel"
    with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
        list(
            provider.chat_stream(
                _provider_messages(),
                model="gpt-5.5",
                previous_response_id=secret,
            )
        )
    assert secret not in str(caught.value)


def test_lite_replay_injects_one_current_developer_prefix(monkeypatch):
    provider = ChatGPTOAuthProvider()
    requests: list[dict] = []
    response_ids = iter(["resp-lite-root", "resp-lite-next"])

    def completed_sse(_path, payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        requests.append(deepcopy(payload))
        response_id = next(response_ids)
        item = {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": response_id}],
        }
        yield {"type": "response.output_item.done", "item": item}
        yield {
            "type": "response.completed",
            "response": {
                "id": response_id,
                "output": [],
                "usage": _provider_usage(),
            },
        }

    monkeypatch.setattr(provider, "_post_sse", completed_sse)
    first = provider.chat(_provider_messages(), model="gpt-5.6-sol")
    provider.chat(
        [
            Message(role=MessageRole.SYSTEM, content="You are helpful."),
            Message(role=MessageRole.USER, content="next"),
        ],
        model="gpt-5.6-sol",
        previous_response_id=first.response_id,
    )

    next_input = requests[1]["input"]
    assert sum(item.get("type") == "additional_tools" for item in next_input) == 1
    assert sum(item.get("role") == "developer" for item in next_input) == 2
    assert [
        part["text"]
        for item in next_input
        if item.get("type") == "message" and item.get("role") == "user"
        for part in item["content"]
    ] == ["Hello", "next"]


def test_incomplete_response_is_not_committed_to_previous_response_store(monkeypatch):
    provider = ChatGPTOAuthProvider()

    def failed_sse(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {
            "type": "response.output_item.done",
            "item": {"type": "message", "role": "assistant", "content": []},
        }
        yield {"type": "response.failed", "response": {"id": "resp-failed"}}

    monkeypatch.setattr(provider, "_post_sse", failed_sse)

    with pytest.raises(ChatGPTOAuthError):
        list(provider.chat_stream(_provider_messages(), model="gpt-5.5"))
    with pytest.raises(ChatGPTOAuthInvalidRequestError):
        provider._responses_payload(  # noqa: SLF001
            _provider_messages(),
            model="gpt-5.5",
            previous_response_id="resp-failed",
        )


def test_responses_image_history_byte_limit_evicts_lru_and_keeps_latest(monkeypatch):
    provider = ChatGPTOAuthProvider()
    store = provider._response_chains
    account = provider.resolve_model("gpt-5.5")[0].account_id
    image = {"type": "input_image", "image_url": "data:image/png;base64," + "A" * (22 * 1024 * 1024)}
    ids = iter(["a", "b", "c", "large"])

    def completed(*args, **kwargs):
        response_id = next(ids)
        output = [{"type": "reasoning", "encrypted_content": response_id, "summary": []}]
        yield {"type": "response.completed", "response": {"id": response_id, "output": output}}

    monkeypatch.setattr(provider, "_post_sse", completed)
    for response_id in ("a", "b", "c", "large"):
        if response_id == "c":
            store.resolve("a", account_id=account)[1].release()
        content = [image] * (3 if response_id == "large" else 1)
        provider.create_response(model="gpt-5.5", input=[{"role": "user", "content": content}])
        if response_id == "c":
            with pytest.raises(ChatGPTOAuthInvalidRequestError, match="unknown"):
                store.resolve("b", account_id=account)
            assert store.reasoning_source(account, "b") is None
            assert list(store._chains) == [(account, "a"), (account, "c")]
            assert 44 * 1024 * 1024 <= store._history_bytes <= 64 * 1024 * 1024
    assert list(store._chains) == [(account, "large")]
    latest = provider._native_responses_payload(model="gpt-5.5", previous_response_id="large", input=[])
    assert len(latest.payload["input"][0]["content"]) == 3


def test_response_chain_store_is_deep_copied_and_lru_bounded():
    store = _ResponseChainStore()
    request_item = {"type": "message", "role": "user", "content": []}
    output_item = {"type": "reasoning", "encrypted_content": "original"}
    for index in range(RESPONSE_CHAIN_CAPACITY):
        store.commit(
            f"resp-{index}",
            [request_item],
            [output_item],
            request_model="gpt-5.5",
            account_id="account-a",
        )

    resolved, _ = store.resolve("resp-0", account_id="account-a")
    resolved[1]["encrypted_content"] = "mutated"
    store.commit(
        "resp-overflow",
        [request_item],
        [output_item],
        request_model="gpt-5.5",
        account_id="account-a",
    )

    assert store.resolve("resp-0", account_id="account-a")[0][1]["encrypted_content"] == "original"
    with pytest.raises(ChatGPTOAuthInvalidRequestError):
        store.resolve("resp-1", account_id="account-a")


def test_reasoning_provenance_is_account_scoped_and_bounded_to_committed_output(monkeypatch):
    monkeypatch.setattr("codex_as_api.provider.RESPONSE_CHAIN_CAPACITY", 1)
    store = _ResponseChainStore()
    item = {"type": "reasoning", "encrypted_content": "output", "summary": []}
    output = [item, {**item, "encrypted_content": "second"}]
    store.commit("a", [{**item, "encrypted_content": "input"}], output, account_id="a", request_model="model-a")
    assert store.reasoning_source("a", "input") is None
    assert store.reasoning_source("b", "output") is None
    assert store.reasoning_source("a", "output") == "model-a"
    assert store.reasoning_source("a", "second") == "model-a"
    items, verified = store.resolve(None, account_id="a", request_input=[{**item, "model": "model-b"}])
    assert provider_module._wire_input(items, "model-b", verified) == []
    store.commit("b", [], [], account_id="a", request_model="model-b")
    assert store.reasoning_source("a", "output") is None
    assert store.reasoning_source("a", "second") is None


def test_unverified_reasoning_hint_stays_local_across_response_ids(monkeypatch):
    golden = json.loads((Path(__file__).parent / "fixtures/native-responses-media.json").read_text())
    cross, case = golden["cross_model"], golden["unverified_hint"]
    source, target = cross["source"], cross["target"]
    history = [case["user"], cross["output"][0]]
    wire = [case["user"], case["wire_reasoning"]]
    provider = ChatGPTOAuthProvider()
    store = provider._response_chains
    account = provider.resolve_model(source)[0].account_id
    inputs = []

    def stream(_path, payload, **kwargs):
        inputs.append(payload["input"])
        yield {"type": "response.completed", "response": {"id": f"r{len(inputs)}", "output": []}}

    monkeypatch.setattr(provider, "_post_sse", stream)
    previous = None
    for _ in range(3):
        turn = provider.create_response(
            model=source, input=history if previous is None else [],
            previous_response_id=previous, responses_lite=False,
        )
        previous = turn["id"]
        assert turn["output"] == []
        assert inputs[-1] == wire
        assert store.reasoning_source(account, case["wire_reasoning"]["encrypted_content"]) is None
        full = provider._native_responses_payload(model=target, input=history, responses_lite=False)
        chained = provider._native_responses_payload(
            model=target, input=[], previous_response_id=previous, responses_lite=False,
        )
        assert chained.payload["input"] == full.payload["input"] == [case["user"]]
        unhinted = provider._native_responses_payload(model=target, input=wire, responses_lite=False)
        assert unhinted.payload["input"] == wire

    store.commit("verified", [], [case["wire_reasoning"]], account_id=account, request_model=target)
    for model, expected in ((target, wire), (source, [case["user"]])):
        provider.create_response(model=model, input=[], previous_response_id=previous, responses_lite=False)
        assert inputs[-1] == expected


@pytest.mark.parametrize("hinted", [False, True])
@pytest.mark.parametrize("late_verification", [False, True])
def test_model_switch_preserves_filtered_history_for_later_replay(monkeypatch, hinted, late_verification):
    golden = json.loads((Path(__file__).parent / "fixtures/native-responses-media.json").read_text())
    case = golden["multi_hop"]
    source, target = golden["cross_model"]["source"], golden["cross_model"]["target"]
    provider = ChatGPTOAuthProvider()
    inputs = []
    outputs = [[] if hinted else case["input"][1:], case["output"]]

    def stream(_path, payload, **kwargs):
        inputs.append(payload["input"])
        output = outputs.pop(0) if outputs else []
        yield {"type": "response.completed", "response": {"id": f"r{len(inputs)}", "output": output}}

    monkeypatch.setattr(provider, "_post_sse", stream)
    first = provider.create_response(model=source, input=case["input"] if hinted else case["input"][:1])
    second = provider.create_response(model=target, previous_response_id=first["id"], input=case["next"])
    assert inputs[-1] == case["filtered"]
    history = case["input"] + case["next"] + second["output"]
    if late_verification:
        outputs.append(case["restored"][1:3])
        provider.create_response(model=target, input="verify")
    model = target if late_verification else source
    provider.create_response(model=model, previous_response_id=second["id"], input=[])
    provider.create_response(model=model, input=history)
    assert inputs[-2] == inputs[-1] == case["restored"]


def test_live_reasoning_source_overrides_client_model_and_applies_to_earlier_input(monkeypatch):
    golden = json.loads((Path(__file__).parent / "fixtures/native-responses-media.json").read_text())
    source, target = golden["cross_model"]["source"], golden["cross_model"]["target"]
    case = golden["late_verification"]
    provider = ChatGPTOAuthProvider()
    inputs = []

    def stream(_path, payload, **kwargs):
        inputs.append(payload["input"])
        output = case["output"] if len(inputs) == 2 else []
        yield {"type": "response.completed", "response": {"id": f"r{len(inputs)}", "output": output}}

    monkeypatch.setattr(provider, "_post_sse", stream)
    first = provider.create_response(model=source, input=case["input"], responses_lite=False)
    both = provider.create_response(model=source, input=case["input"], responses_lite=False)
    assert inputs == [case["input"], case["input"]]
    for branch in (
        {"previous_response_id": first["id"], "input": []},
        {"previous_response_id": both["id"], "input": []},
        {"input": case["input"]},
        {"input": case["input"] + case["output"]},
        {"input": [*case["expected"], case["conflicting"]]},
    ):
        provider.create_response(model=target, responses_lite=False, **branch)
        assert inputs[-1] == case["expected"]


def test_latest_verification_survives_lru_reads_and_inherited_commits():
    provider = ChatGPTOAuthProvider()
    store = provider._response_chains
    source, target = "gpt-5.5", "gpt-5.4"
    account = provider.resolve_model(source)[0].account_id
    user = normalize_native_responses_input("first")
    output = [{"type": "reasoning", "encrypted_content": "shared", "summary": []}]

    def prepare(previous, model):
        return provider._native_responses_payload(
            input=[], previous_response_id=previous, model=model, responses_lite=False,
        )

    store.commit("A", user, output, account_id=account, request_model=source)
    pending = prepare("A", source)
    store.commit("B", user, output, account_id=account, request_model=target)
    latest = store.reasoning_source(account, "shared")
    first = prepare("A", target).payload["input"]
    second = prepare("A", target).payload["input"]
    assert first == user + output
    assert json.dumps(first) == json.dumps(second)
    assert prepare("A", source).payload["input"] == user

    # The child started before B completed and contributes no new verification.
    store.commit(
        "child", pending.replay_input, [], account_id=account, request_model=source,
        verified_sources=pending.verified_sources,
    )
    assert store.reasoning_source(account, "shared") == latest
    for i in range(RESPONSE_CHAIN_CAPACITY - 1):
        store.commit(str(i), [], [], account_id=account, request_model=source)
    assert store.reasoning_source(account, "shared") == latest
    assert prepare("child", target).payload["input"] == first
    assert prepare("child", source).payload["input"] == user


def test_wire_snapshot_survives_verification_between_repeated_items(monkeypatch):
    store = _ResponseChainStore()
    output = [{"type": "reasoning", "encrypted_content": "shared", "summary": []}]
    store.commit("A", [], output, account_id="a", request_model="gpt-5.5")
    items, saved = store.resolve("A", account_id="a", request_input=output)
    compatible = provider_module.is_reasoning_model_compatible

    def verify_between_items(source, target):
        monkeypatch.setattr(provider_module, "is_reasoning_model_compatible", compatible)
        store.commit("B", [], output, account_id="a", request_model="gpt-5.4")
        return compatible(source, target)

    monkeypatch.setattr(provider_module, "is_reasoning_model_compatible", verify_between_items)
    assert provider_module._wire_input(items, "gpt-5.5", saved) == output * 2
    assert saved["shared"] == "gpt-5.5"
    assert store.reasoning_source("a", "shared") == "gpt-5.4"


def test_unverified_input_cannot_revive_a_pinned_source(monkeypatch):
    monkeypatch.setattr(provider_module, "RESPONSE_CHAIN_CAPACITY", 1)
    store = _ResponseChainStore()
    output = [{"type": "reasoning", "encrypted_content": "shared", "summary": []}]
    store.commit("A", [], output, account_id="a", request_model="gpt-5.5")
    _, pending = store.resolve("A", account_id="a")
    store.commit("other", [], [], account_id="a", request_model="gpt-5.5")
    items, unrelated = store.resolve(None, account_id="a", request_input=output)
    assert not unrelated
    store.commit("B", items, [], account_id="a", request_model="gpt-5.4", verified_sources=unrelated)
    pending.release()
    assert store.reasoning_source("a", "shared") is None
    # A verification arriving after resolve but still live at commit does count.
    items, delayed = store.resolve("B", account_id="a")
    assert items == output
    store.commit("C", [], output, account_id="a", request_model="gpt-5.4")
    store.commit("child", items, [], account_id="a", request_model="gpt-5.5", verified_sources=delayed)
    assert store.reasoning_source("a", "shared") == "gpt-5.4"


@pytest.mark.parametrize("method", ["create_response", "compact_responses"])
def test_failed_preparation_releases_pins_even_with_live_traceback(method):
    provider = ChatGPTOAuthProvider()
    store = provider._response_chains
    account = provider.resolve_model("gpt-5.5")[0].account_id
    output = [{"type": "reasoning", "encrypted_content": "shared", "summary": []}]
    store.commit("A", [], output, account_id=account, request_model="gpt-5.5")
    with pytest.raises(ChatGPTOAuthInvalidRequestError, match="tools") as exc:
        getattr(provider, method)(model="gpt-5.5", previous_response_id="A", input=[], tools=[{}])
    assert exc.traceback
    assert store._reasoning[account, "shared"].in_flight == 0


def test_cancelled_stream_releases_one_pin_per_distinct_source(monkeypatch):
    monkeypatch.setattr(provider_module, "RESPONSE_CHAIN_CAPACITY", 1)
    provider = ChatGPTOAuthProvider()
    store = provider._response_chains
    account = provider.resolve_model("gpt-5.5")[0].account_id
    output = [{"type": "reasoning", "encrypted_content": "shared", "summary": []}]
    store.commit("A", [], output, account_id=account, request_model="gpt-5.5")
    prepared = provider._native_responses_payload(model="gpt-5.5", input=output, previous_response_id="A")
    assert prepared.verified_sources["shared"] == "gpt-5.5"
    assert store._reasoning[account, "shared"].in_flight == 1
    monkeypatch.setattr(provider, "_post_sse", lambda *a, **kw: (yield {"type": "response.created", "response": {}}))
    stream = provider._stream_responses_payload(prepared)
    assert next(stream)["type"] == "response.created"
    store.commit("other", [], [], account_id=account, request_model="gpt-5.5")
    assert store.reasoning_source(account, "shared") is None
    stream.close()
    assert not store._reasoning


def test_delayed_child_after_two_separate_evictions(monkeypatch):
    monkeypatch.setattr(provider_module, "RESPONSE_CHAIN_CAPACITY", 1)
    store = _ResponseChainStore()
    output = [{"type": "reasoning", "encrypted_content": "shared", "summary": []}]
    for parent, model in [("A", "gpt-5.5"), ("B", "gpt-5.4")]:
        store.commit(parent, [], output, account_id="a", request_model=model)
        if parent == "A":
            items, saved = store.resolve(parent, account_id="a")
        store.commit("other", [], [], account_id="a", request_model=model)
        assert store.reasoning_source("a", "shared") is None
    store.commit("child", items, [], account_id="a", request_model="gpt-5.5", verified_sources=saved)
    assert store.reasoning_source("a", "shared") == "gpt-5.4"
    store.commit("other", [], [], account_id="a", request_model="gpt-5.5")
    assert not store._reasoning


def test_delayed_child_keeps_latest_verification_after_both_parents_are_evicted():
    store = _ResponseChainStore()
    output = [{"type": "reasoning", "encrypted_content": "shared", "summary": []}]
    store.commit("A", [], output, account_id="a", request_model="gpt-5.5")
    pending, saved = store.resolve("A", account_id="a")
    assert saved["shared"] == "gpt-5.5"
    store.commit("B", [], output, account_id="a", request_model="gpt-5.4")
    for i in range(RESPONSE_CHAIN_CAPACITY):
        store.commit(str(i), [], [], account_id="a", request_model="gpt-5.5")
    for parent in ("A", "B"):
        with pytest.raises(ChatGPTOAuthInvalidRequestError, match="evicted"):
            store.resolve(parent, account_id="a")
    store.commit("child", pending, [], account_id="a", request_model="gpt-5.5", verified_sources=saved)
    items, sources = store.resolve("child", account_id="a")
    assert sources["shared"] == "gpt-5.4"
    assert provider_module._wire_input(items, "gpt-5.4", sources) == output
    assert provider_module._wire_input(items, "gpt-5.5", sources) == []


@pytest.mark.parametrize("input_only", [True, False])
def test_only_chains_with_provenance_keep_later_verification_after_eviction(input_only):
    store = _ResponseChainStore()
    output = [{"type": "reasoning", "encrypted_content": "shared", "summary": []}]
    if input_only:
        store.commit("A", output, [], account_id="a", request_model="gpt-5.5")
    else:
        store.commit("A", [], output, account_id="a", request_model="gpt-5.5")
    store.commit("B", [], output, account_id="a", request_model="gpt-5.4")
    store.resolve("A", account_id="a")
    for i in range(RESPONSE_CHAIN_CAPACITY - 1):
        store.commit(str(i), [], [], account_id="a", request_model="gpt-5.5")
    with pytest.raises(ChatGPTOAuthInvalidRequestError, match="evicted"):
        store.resolve("B", account_id="a")
    items, verified = store.resolve("A", account_id="a")
    assert verified == ({} if input_only else {"shared": "gpt-5.4"})
    assert provider_module._wire_input(items, "gpt-5.4", verified) == output
    assert provider_module._wire_input(items, "gpt-5.5", verified) == (output if input_only else [])


def test_repeated_reasoning_keeps_verified_source_during_preparation(monkeypatch):
    golden = json.loads((Path(__file__).parent / "fixtures/native-responses-media.json").read_text())
    case = golden["chain_eviction"]
    source, target = golden["cross_model"]["source"], golden["cross_model"]["target"]
    provider = ChatGPTOAuthProvider()
    store = provider._response_chains
    account = provider.resolve_model(source)[0].account_id
    monkeypatch.setattr(provider_module, "RESPONSE_CHAIN_CAPACITY", 1)
    store.commit("parent", [], case["output"], account_id=account, request_model=source)
    lookup = store.reasoning_source

    def evict_after_lookup(*args):
        model = lookup(*args)
        store.commit("race", [], [], account_id=account, request_model=source)
        return model

    monkeypatch.setattr(store, "reasoning_source", evict_after_lookup)
    prepared = provider._native_responses_payload(model=target, input=case["repeated_input"], responses_lite=False)
    encrypted = case["output"][0]["encrypted_content"]
    assert lookup(account, encrypted) is None
    assert prepared.payload["input"] == []
    assert prepared.verified_sources == {encrypted: source}


@pytest.mark.parametrize("by_id", [True, False])
def test_response_chain_inherits_only_live_verified_reasoning(by_id, monkeypatch):
    golden = json.loads((Path(__file__).parent / "fixtures/native-responses-media.json").read_text())
    case = golden["chain_eviction"]
    source, target = golden["cross_model"]["source"], golden["cross_model"]["target"]
    provider = ChatGPTOAuthProvider()
    store = provider._response_chains
    account = provider.resolve_model(source)[0].account_id
    history = case["input"] + case["output"]

    def replay(model):
        items, verified = store.resolve(None, account_id=account, request_input=history)
        return provider_module._wire_input(items, model, verified)

    def stream(_path, payload, **kwargs):
        assert payload["input"] == history
        if not by_id:
            store.commit("race", normalize_native_responses_input(case["intervening_input"]), [],
                         account_id=account, request_model=source)
            with pytest.raises(ChatGPTOAuthInvalidRequestError, match="evicted"):
                store.resolve("parent", account_id=account)
        yield {"type": "response.completed", "response": {"id": "child", "output": []}}

    monkeypatch.setattr(provider, "_post_sse", stream)
    store.commit("parent", case["input"], case["output"], account_id=account, request_model=source)
    if by_id:
        provider.create_response(model=source, input=[], previous_response_id="parent", responses_lite=False)
    for i in range(case["other_responses"]):
        store.commit(str(i), [], [], account_id=account, request_model=source)
    if not by_id:
        provider.create_response(model=source, input=history, responses_lite=False)
    with pytest.raises(ChatGPTOAuthInvalidRequestError, match="evicted"):
        store.resolve("parent", account_id=account)
    child = provider._native_responses_payload(
        model=target, input=[], previous_response_id="child", responses_lite=False,
    )
    assert child.payload["input"] == replay(target) == case["input"]
    store.commit("foreign", history, [], account_id="b", request_model=source)
    foreign, verified = store.resolve("foreign", account_id="b")
    assert provider_module._wire_input(foreign, target, verified) == history
    for i in range(case["other_responses"]):
        store.commit(f"new-{i}", [], [], account_id=account, request_model=source)
    with pytest.raises(ChatGPTOAuthInvalidRequestError, match="evicted"):
        store.resolve("child", account_id=account)
    assert replay(target) == history


def test_response_chain_store_is_namespaced_by_account():
    store = _ResponseChainStore()
    store.commit(
        "resp-shared",
        [{"type": "message", "role": "user", "content": []}],
        [],
        request_model="gpt-5.5",
        account_id="account-a",
    )

    with pytest.raises(ChatGPTOAuthInvalidRequestError):
        store.resolve("resp-shared", account_id="account-b")


def test_response_chain_store_requires_compaction_only_for_known_hash_mismatches():
    store = _ResponseChainStore()
    store.commit(
        "resp-hashed",
        [{"type": "message", "role": "user", "content": []}],
        [],
        request_model="gpt-5.5",
        account_id="account-a",
        comp_hash="family-a",
    )

    assert store.resolve(
        "resp-hashed",
        account_id="account-a",
        current_comp_hash="family-a",
    )[0]
    assert store.resolve(
        "resp-hashed",
        account_id="account-a",
        current_comp_hash=None,
    )[0]
    with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
        store.resolve(
            "resp-hashed",
            account_id="account-a",
            current_comp_hash="family-b",
        )
    assert "requires compaction" in str(caught.value)


def test_previous_response_comp_hash_is_wired_through_prepare_and_commit(
    monkeypatch,
    model_catalog_snapshot,
):
    provider = ChatGPTOAuthProvider()
    transport_calls = 0

    def completed_sse(_path, _payload, extra_headers=None):  # noqa: ANN001
        nonlocal transport_calls
        del extra_headers
        transport_calls += 1
        item = {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "ok"}],
        }
        yield {"type": "response.output_item.done", "item": item}
        yield {
            "type": "response.completed",
            "response": {"id": "resp-wired", "output": [], "end_turn": True},
        }

    monkeypatch.setattr(provider, "_post_sse", completed_sse)
    source = replace(model_catalog_snapshot.model("gpt-5.5"), comp_hash="family-a")
    prepared = provider.preflight_chat(
        _provider_messages(),
        responses_lite=False,
        _resolved_model=(model_catalog_snapshot, source),
    )
    provider.chat(_provider_messages(), _prepared_request=prepared)

    compatible = replace(model_catalog_snapshot.model("gpt-5.4"), comp_hash="family-a")
    compatible_request = provider.preflight_chat(
        _provider_messages(),
        previous_response_id="resp-wired",
        responses_lite=False,
        _resolved_model=(model_catalog_snapshot, compatible),
    )
    assert compatible_request.payload["model"] == "gpt-5.4"

    incompatible = replace(model_catalog_snapshot.model("gpt-5.4"), comp_hash="family-b")
    with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
        provider.preflight_chat(
            _provider_messages(),
            previous_response_id="resp-wired",
            responses_lite=False,
            _resolved_model=(model_catalog_snapshot, incompatible),
        )
    assert "requires compaction" in str(caught.value)
    assert transport_calls == 1


def test_output_item_collector_rejects_eof_before_response_completed(monkeypatch):
    provider = ChatGPTOAuthProvider()

    def truncated_post_sse(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {
            "type": "response.output_item.done",
            "item": {"type": "message", "role": "assistant", "content": []},
        }

    monkeypatch.setattr(provider, "_post_sse", truncated_post_sse)

    with pytest.raises(ChatGPTOAuthError) as caught:
        provider._collect_response_output_items({})  # noqa: SLF001
    assert "ended before response.completed" in str(caught.value)


def test_output_item_collector_uses_done_items_and_ignores_completed_output(monkeypatch):
    provider = ChatGPTOAuthProvider()
    item = {"type": "message", "role": "assistant", "content": []}

    def completed_post_sse(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {"type": "response.output_item.done", "item": item}
        yield {
            "type": "response.completed",
            "response": {
                "id": "response-1",
                "output": "not-authoritative",
                "usage": _provider_usage(),
            },
        }

    monkeypatch.setattr(provider, "_post_sse", completed_post_sse)

    assert provider._collect_response_output_items({}) == [  # noqa: SLF001
        item
    ]


@pytest.mark.parametrize("output", [None, []])
def test_output_item_collector_accepts_empty_completion_without_done_items(
    monkeypatch,
    output,
):
    provider = ChatGPTOAuthProvider()

    def completed_post_sse(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        response = {"id": "response-1"}
        if output is not None:
            response["output"] = output
        yield {"type": "response.completed", "response": response}

    monkeypatch.setattr(provider, "_post_sse", completed_post_sse)

    assert provider._collect_response_output_items({}) == []  # noqa: SLF001


def test_output_item_collector_stops_reading_after_response_completed(monkeypatch):
    provider = ChatGPTOAuthProvider()

    def post_sse_with_trailing_failure(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        item = {"type": "message", "role": "assistant", "content": []}
        yield {"type": "response.output_item.done", "item": item}
        yield {
            "type": "response.completed",
            "response": {
                "id": "response-1",
                "output": [],
                "usage": _provider_usage(output_tokens=0),
            },
        }
        raise AssertionError("events after response.completed must not be consumed")

    monkeypatch.setattr(provider, "_post_sse", post_sse_with_trailing_failure)

    assert provider._collect_response_output_items({}) == [  # noqa: SLF001
        {"type": "message", "role": "assistant", "content": []}
    ]


def test_output_item_collector_preserves_duplicate_done_items(monkeypatch):
    provider = ChatGPTOAuthProvider()
    item = {"type": "message", "role": "assistant", "content": []}

    def duplicate_sse(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {"type": "response.output_item.done", "item": item}
        yield {"type": "response.output_item.done", "item": item}
        yield {"type": "response.completed", "response": {"id": "response-1"}}

    monkeypatch.setattr(provider, "_post_sse", duplicate_sse)

    assert provider._collect_response_output_items({}) == [item, item]  # noqa: SLF001


@pytest.mark.parametrize("response", [None, [], {}, {"id": ""}, {"id": 42}])
def test_chat_stream_rejects_malformed_response_completed(response, monkeypatch):
    provider = ChatGPTOAuthProvider()

    def malformed_post_sse(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {"type": "response.completed", "response": response}

    monkeypatch.setattr(provider, "_post_sse", malformed_post_sse)

    with pytest.raises(ChatGPTOAuthError) as caught:
        list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))
    assert "response with a non-empty id" in str(caught.value)


@pytest.mark.parametrize("item", [None, [], "not-an-object"])
def test_chat_stream_rejects_malformed_output_item_done_without_committing(item, monkeypatch):
    provider = ChatGPTOAuthProvider()

    def malformed_post_sse(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {"type": "response.output_item.done", "item": item}
        yield {"type": "response.completed", "response": {"id": "response-1"}}

    monkeypatch.setattr(provider, "_post_sse", malformed_post_sse)

    with pytest.raises(ChatGPTOAuthError):
        list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))
    with pytest.raises(ChatGPTOAuthInvalidRequestError):
        provider._responses_payload(  # noqa: SLF001
            _provider_messages(),
            model="gpt-5.6-sol",
            previous_response_id="response-1",
        )


@pytest.mark.parametrize(
    "item",
    [
        {"type": "unknown"},
        {"type": "function_call", "call_id": "call-1", "name": "tool"},
        {"type": "image_generation_call", "id": "image-1", "status": "completed"},
        {"type": "web_search_call", "id": "search-1", "action": None},
        {"type": "message", "role": "user", "content": []},
    ],
)
def test_chat_stream_rejects_malformed_output_item_done_items(item, monkeypatch):
    provider = ChatGPTOAuthProvider()

    def malformed_post_sse(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {"type": "response.output_item.done", "item": item}
        yield {
            "type": "response.completed",
            "response": {
                "id": "response-1",
                "output": [],
                "usage": _provider_usage(),
            },
        }

    monkeypatch.setattr(provider, "_post_sse", malformed_post_sse)

    with pytest.raises(ChatGPTOAuthProtocolError):
        list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))


def test_chat_stream_rejects_valid_image_generation_items_in_normal_chat(monkeypatch):
    provider = ChatGPTOAuthProvider()

    def image_post_sse(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {
            "type": "response.output_item.done",
            "item": {
                "type": "image_generation_call",
                "id": "image-1",
                "status": "completed",
                "result": "data:image/png;base64,AAAA",
                "revised_prompt": None,
            },
        }

    monkeypatch.setattr(provider, "_post_sse", image_post_sse)

    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))
    assert "cannot be represented by normal chat" in str(caught.value)


@pytest.mark.parametrize(
    "event",
    [
        {"type": "response.output_text.delta", "delta": None},
        {"type": "response.reasoning_summary_text.delta", "delta": None},
        {"type": "response.reasoning_text.delta", "delta": 1},
    ],
)
def test_chat_stream_rejects_malformed_text_deltas(event, monkeypatch):
    provider = ChatGPTOAuthProvider()

    monkeypatch.setattr(
        provider,
        "_post_sse",
        lambda *_args, **_kwargs: (yield event),
    )

    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))
    assert "delta" in str(caught.value)


def test_empty_upstream_deltas_are_valid_strings():
    for event in [
        {"type": "response.output_text.delta", "delta": ""},
        {
            "type": "response.reasoning_summary_text.delta",
            "delta": "",
            "summary_index": 0,
        },
        {"type": "response.reasoning_text.delta", "delta": "", "content_index": 0},
        {
            "type": "response.reasoning_summary_text.done",
            "item_id": "rs_1",
            "text": "",
            "summary_index": 0,
        },
    ]:
        assert _validate_response_event(event) is event


@pytest.mark.parametrize("optional_fields", [{}, {"encrypted_content": None}, {"encrypted_content": ""}])
def test_done_reasoning_accepts_optional_string_encrypted_content(optional_fields):
    event = {
        "type": "response.output_item.done",
        "item": {
            "type": "reasoning",
            "summary": [],
            **optional_fields,
        },
    }

    assert _validate_response_event(event) is event


@pytest.mark.parametrize("encrypted_content", [{}, 42, []])
def test_done_reasoning_rejects_non_string_encrypted_content(encrypted_content):
    event = {
        "type": "response.output_item.done",
        "item": {
            "type": "reasoning",
            "summary": [],
            "encrypted_content": encrypted_content,
        },
    }

    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        _validate_response_event(event)
    assert "encrypted_content" in str(caught.value)


@pytest.mark.parametrize(
    "item",
    [
        {
            "type": "message",
            "id": "",
            "role": "assistant",
            "content": [],
            "phase": "final_answer",
            "internal_chat_message_metadata_passthrough": {
                "turn_id": None,
                "create_time": 1.5,
                "content_item_kinds": {"future": True},
            },
            "future": True,
        },
        {
            "type": "reasoning",
            "summary": [],
            "content": [{"type": "text", "text": "raw", "future": True}],
            "encrypted_content": None,
            "future": True,
        },
        {
            "type": "function_call",
            "name": "f",
            "call_id": "c",
            "arguments": "not-json",
            "namespace": None,
            "encrypted_function_args": ["a", ""],
            "future": True,
        },
        {
            "type": "web_search_call",
            "id": "",
            "status": None,
            "action": {"type": "search", "query": "q", "sources": []},
            "future": True,
        },
        {
            "type": "image_generation_call",
            "id": "",
            "status": "",
            "result": "",
            "revised_prompt": None,
            "future": True,
        },
    ],
)
def test_response_item_optional_fields_accept_pinned_nullable_values_and_additive_fields(item):
    event = {"type": "response.output_item.done", "item": item}
    assert _validate_response_event(event) is event


@pytest.mark.parametrize(
    ("item", "field"),
    [
        ({"type": "message", "id": 1, "role": "assistant", "content": []}, "id"),
        (
            {
                "type": "message",
                "role": "assistant",
                "content": [],
                "internal_chat_message_metadata_passthrough": [],
            },
            "metadata_passthrough",
        ),
        (
            {
                "type": "message",
                "role": "assistant",
                "content": [],
                "internal_chat_message_metadata_passthrough": {"turn_id": 1},
            },
            "turn_id",
        ),
        (
            {
                "type": "message",
                "role": "assistant",
                "content": [],
                "internal_chat_message_metadata_passthrough": {"create_time": "now"},
            },
            "create_time",
        ),
        ({"type": "message", "role": "assistant", "content": [], "phase": "future"}, "phase"),
        (
            {
                "type": "function_call",
                "name": "f",
                "call_id": "c",
                "arguments": "{}",
                "namespace": 1,
            },
            "namespace",
        ),
        (
            {
                "type": "function_call",
                "name": "f",
                "call_id": "c",
                "arguments": "{}",
                "encrypted_function_args": [1],
            },
            "encrypted_function_args",
        ),
        (
            {
                "type": "web_search_call",
                "id": "search",
                "status": 1,
                "action": {"type": "search", "query": "q", "sources": []},
            },
            "status",
        ),
        (
            {"type": "image_generation_call", "status": "", "result": "", "revised_prompt": 1},
            "revised_prompt",
        ),
    ],
)
def test_response_item_optional_fields_reject_malformed_known_values(item, field):
    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        _validate_response_event({"type": "response.output_item.done", "item": item})
    assert field in str(caught.value)


def test_added_response_item_applies_common_optional_field_validation():
    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        _validate_response_event(
            {
                "type": "response.output_item.added",
                "item": {
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "internal_chat_message_metadata_passthrough": "bad",
                },
            }
        )
    assert "metadata_passthrough" in str(caught.value)


@pytest.mark.parametrize(
    "event_type",
    [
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
    ],
)
def test_known_unsupported_semantic_event_types_fail_immediately(event_type):
    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        _validate_response_event({"type": event_type})
    assert "unsupported semantic type" in str(caught.value)


def test_output_text_annotation_added_is_ignored():
    # url_citation annotations are informational: the citations are already
    # carried by the final message, so the event must be ignored rather than
    # failing the whole response.
    event = {
        "type": "response.output_text.annotation.added",
        "annotation": {"type": "url_citation", "url": "https://example.com"},
    }
    assert _validate_response_event(event) == event


@pytest.mark.parametrize(
    "item_type",
    [
        "tool_search_call",
        "computer_call",
        "file_search_call",
        "code_interpreter_call",
        "mcp_call",
        "local_shell_call",
    ],
)
def test_unknown_added_semantic_items_fail_immediately(item_type):
    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        _validate_response_event(
            {
                "type": "response.output_item.added",
                "item": {"type": item_type},
            }
        )
    assert "unsupported type" in str(caught.value)


@pytest.mark.parametrize("event_type", ["response.content_part.added", "response.content_part.done"])
def test_content_part_events_accept_output_text_and_reject_unrepresentable_parts(event_type):
    assert _validate_response_event(
        {
            "type": event_type,
            "part": {"type": "output_text", "text": "", "annotations": [], "logprobs": []},
        }
    )["type"] == event_type

    for part in (
        None,
        {"type": "refusal", "refusal": "blocked"},
        {"type": "future_content", "value": "opaque"},
        {"type": "output_text"},
        {"type": "output_text", "text": "ok", "annotations": {}},
        {"type": "output_text", "text": "ok", "logprobs": {}},
    ):
        with pytest.raises(ChatGPTOAuthProtocolError):
            _validate_response_event({"type": event_type, "part": part})


def test_chat_stream_ignores_unknown_events_before_a_valid_completion(monkeypatch):
    provider = ChatGPTOAuthProvider()
    events = [
        {"type": "", "opaque": "ignored"},
        {"type": "response.future_telemetry", "opaque": True},
        {
            "type": "response.output_item.done",
            "item": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "done"}],
            },
        },
        {"type": "response.completed", "response": {"id": "response-1"}},
    ]
    monkeypatch.setattr(provider, "_post_sse", lambda *_args, **_kwargs: (yield from events))

    emitted = list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))
    assert [event["type"] for event in emitted] == ["content", "finish"]
    assert emitted[0]["text"] == "done"


def test_nonstream_chat_accepts_empty_normalized_text_and_reasoning_deltas(monkeypatch):
    provider = ChatGPTOAuthProvider()

    def normalized_events(*_args, **_kwargs):
        yield {"type": "content", "text": ""}
        yield {"type": "reasoning_delta", "text": ""}
        yield {"type": "reasoning_raw_delta", "text": ""}
        yield {
            "type": "finish",
            "finish_reason": "stop",
            "reasoning_content": None,
            "response_id": "response-1",
        }

    monkeypatch.setattr(provider, "chat_stream", normalized_events)
    response = provider.chat(_provider_messages(), model="gpt-5.6-sol")
    assert response.content == ""
    assert response.reasoning_content is None


def test_streamed_text_must_match_done_item_text(monkeypatch):
    provider = ChatGPTOAuthProvider()
    events = [
        {"type": "response.output_text.delta", "delta": "streamed"},
        {
            "type": "response.output_item.done",
            "item": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "final"}],
            },
        },
        {
            "type": "response.completed",
            "response": {"id": "response-1", "usage": _provider_usage()},
        },
    ]
    monkeypatch.setattr(provider, "_post_sse", lambda *_args, **_kwargs: (yield from events))

    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))
    assert "does not match" in str(caught.value)


@pytest.mark.parametrize(
    ("delta_event", "reasoning_item", "message"),
    [
        (
            {"type": "response.reasoning_summary_text.delta", "delta": "streamed", "summary_index": 0},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "done"}]},
            "reasoning summary",
        ),
        (
            {"type": "response.reasoning_text.delta", "delta": "streamed", "content_index": 0},
            {
                "type": "reasoning",
                "summary": [],
                "content": [{"type": "reasoning_text", "text": "done"}],
            },
            "reasoning content",
        ),
    ],
)
def test_streamed_reasoning_families_must_match_done_items(
    delta_event,
    reasoning_item,
    message,
    monkeypatch,
):
    provider = ChatGPTOAuthProvider()
    events = [
        delta_event,
        {"type": "response.output_item.done", "item": reasoning_item},
        {"type": "response.completed", "response": {"id": "response-reasoning-mismatch"}},
    ]
    monkeypatch.setattr(provider, "_post_sse", lambda *_args, **_kwargs: (yield from events))

    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))
    assert message in str(caught.value)
    with pytest.raises(ChatGPTOAuthInvalidRequestError):
        provider._response_chains.resolve("response-reasoning-mismatch", account_id="test-account")


@pytest.mark.parametrize(
    "event",
    [
        {"type": "response.created"},
        {"type": "response.output_item.added", "item": None},
        {"type": "response.custom_tool_call_input.delta", "delta": ""},
        {
            "type": "response.reasoning_summary_text.delta",
            "delta": "summary",
        },
        {
            "type": "response.reasoning_summary_text.done",
            "item_id": "reasoning-1",
            "text": "summary",
        },
        {
            "type": "response.reasoning_text.delta",
            "delta": "raw",
            "summary_index": 0,
        },
        {"type": "response.reasoning_summary_part.added", "part_index": 0},
    ],
)
def test_chat_stream_rejects_malformed_consumed_lifecycle_events(event, monkeypatch):
    provider = ChatGPTOAuthProvider()
    monkeypatch.setattr(
        provider,
        "_post_sse",
        lambda *_args, **_kwargs: (yield event),
    )

    with pytest.raises(ChatGPTOAuthProtocolError):
        list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))


def test_chat_stream_uses_official_reasoning_event_indexes(monkeypatch):
    provider = ChatGPTOAuthProvider()

    def reasoning_events(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {"type": "response.metadata", "metadata": {"trace": "ignored"}}
        yield {"type": "codex.response.metadata", "headers": {}}
        yield {"type": "responsesapi.websocket_timing", "elapsed_ms": 1}
        yield {
            "type": "response.output_item.added",
            "item": {
                "type": "function_call",
                "call_id": "call-1",
                "name": "apply_patch",
                "arguments": "",
            },
        }
        yield {
            "type": "response.output_item.added",
            "item": {
                "type": "web_search_call",
                "id": "search-1",
                "status": "searching",
            },
        }
        yield {
            "type": "response.reasoning_summary_part.added",
            "summary_index": 2,
        }
        yield {
            "type": "response.reasoning_text.delta",
            "delta": "raw",
            "content_index": 3,
        }
        yield {
            "type": "response.output_item.done",
            "item": {
                "type": "reasoning",
                "summary": [],
                "content": [{"type": "text", "text": "raw"}],
            },
        }
        yield {
            "type": "response.output_item.done",
            "item": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "answer"}],
            },
        }
        yield {
            "type": "response.completed",
            "response": {"id": "response-1", "usage": _provider_usage()},
        }

    monkeypatch.setattr(provider, "_post_sse", reasoning_events)

    events = list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))

    assert {
        "type": "reasoning_section_break",
        "summary_index": 2,
    } in events
    assert {
        "type": "reasoning_raw_delta",
        "text": "raw",
        "content_index": 3,
    } in events


def test_chat_stream_accepts_empty_assistant_response(
    monkeypatch,
):
    provider = ChatGPTOAuthProvider()

    def completed(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {
            "type": "response.output_item.done",
            "item": {"type": "message", "role": "assistant", "content": []},
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "response-1",
                "output": [],
                "usage": _provider_usage(output_tokens=0),
            },
        }

    monkeypatch.setattr(provider, "_post_sse", completed)

    events = list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))

    assert events == [
        {
            "type": "finish",
            "finish_reason": "stop",
            "reasoning_content": None,
            "response_id": "response-1",
            "usage": _provider_usage(output_tokens=0),
        }
    ]


@pytest.mark.parametrize(("end_turn", "expected"), [(None, "stop"), (False, None), (True, "stop")])
def test_completed_end_turn_controls_text_finish_reason(monkeypatch, end_turn, expected):
    provider = ChatGPTOAuthProvider()
    response = {"id": "response-1", "usage": _provider_usage()}
    if end_turn is not None:
        response["end_turn"] = end_turn
    events = [
        {
            "type": "response.output_item.done",
            "item": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "done"}],
            },
        },
        {"type": "response.completed", "response": response},
    ]
    monkeypatch.setattr(provider, "_post_sse", lambda *_args, **_kwargs: (yield from events))

    normalized = list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))
    assert normalized[-1]["finish_reason"] == expected


@pytest.mark.parametrize("end_turn", [0, "true", [], {}])
def test_completed_rejects_malformed_end_turn(monkeypatch, end_turn):
    provider = ChatGPTOAuthProvider()
    monkeypatch.setattr(
        provider,
        "_post_sse",
        lambda *_args, **_kwargs: (yield {
            "type": "response.completed", "response": {"id": "response-1", "end_turn": end_turn},
        }),
    )

    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))
    assert "end_turn" in str(caught.value)


def test_chat_stream_rejects_streamed_text_without_matching_done_item(
    monkeypatch,
):
    provider = ChatGPTOAuthProvider()

    def completed(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {"type": "response.output_text.delta", "delta": "partial"}
        yield {"type": "response.completed", "response": {"id": "response-1"}}

    monkeypatch.setattr(provider, "_post_sse", completed)

    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))
    assert "does not match" in str(caught.value)


@pytest.mark.parametrize("output", [None, []])
def test_chat_stream_accepts_completed_without_done_items_for_empty_output(
    monkeypatch,
    output,
):
    provider = ChatGPTOAuthProvider()

    def completed(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        response = {"id": "response-1", "usage": _provider_usage(output_tokens=0)}
        if output is not None:
            response["output"] = output
        yield {"type": "response.completed", "response": response}

    monkeypatch.setattr(provider, "_post_sse", completed)

    events = list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))
    assert events[-1]["type"] == "finish"


def test_chat_stream_ignores_additive_completed_output_without_done_items(
    monkeypatch,
):
    provider = ChatGPTOAuthProvider()

    def completed(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {
            "type": "response.completed",
            "response": {
                "id": "response-1",
                "output": [{"type": "message", "role": "assistant", "content": []}],
            },
        }

    monkeypatch.setattr(provider, "_post_sse", completed)

    events = list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))
    assert events[-1]["type"] == "finish"


def test_output_item_collector_rejects_malformed_response_completed(monkeypatch):
    provider = ChatGPTOAuthProvider()

    def malformed_post_sse(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {"type": "response.completed", "response": {"id": ""}}

    monkeypatch.setattr(provider, "_post_sse", malformed_post_sse)

    with pytest.raises(ChatGPTOAuthError) as caught:
        provider._collect_response_output_items({})  # noqa: SLF001
    assert "response with a non-empty id" in str(caught.value)


def test_codex_cli_headers_include_official_originator_and_versioned_user_agent():
    headers = codex_cli_headers_for_version("0.164.0")

    assert headers["originator"] == "codex_cli_rs"
    assert headers["User-Agent"].startswith("codex_cli_rs/0.164.0 (")
    assert headers["User-Agent"].endswith(f") codex-as-api/{__version__}")


def test_codex_cli_headers_reject_unpinned_version():
    with pytest.raises(ValueError) as caught:
        codex_cli_headers_for_version("not-a-version")
    assert "semantic version" in str(caught.value)


def test_codex_cli_version_defaults_to_pinned_upstream_contract(monkeypatch):
    monkeypatch.delenv("CODEX_AS_API_CODEX_CLI_VERSION", raising=False)

    assert resolve_codex_cli_version() == "0.164.0"


def test_packaged_upstream_contract_takes_precedence_over_source_checkout(
    monkeypatch,
    tmp_path,
):
    packaged = tmp_path / "package-contract.json"
    source = tmp_path / "source-contract.json"
    packaged.write_text(json.dumps({"upstream": {"version": "1.2.3"}}), encoding="utf-8")
    source.write_text(json.dumps({"upstream": {"version": "9.9.9"}}), encoding="utf-8")
    monkeypatch.setattr(provider_module, "_PACKAGE_UPSTREAM_CONTRACT_PATH", packaged)
    monkeypatch.setattr(provider_module, "_UPSTREAM_CONTRACT_PATH", source)

    assert provider_module._load_codex_compatibility_version() == "1.2.3"


def test_codex_cli_version_override_fails_loudly(monkeypatch):
    monkeypatch.setenv("CODEX_AS_API_CODEX_CLI_VERSION", "9.8.7")

    with pytest.raises(ValueError) as caught:
        resolve_codex_cli_version()
    assert "not supported" in str(caught.value)

    with pytest.raises(ValueError) as caught:
        ChatGPTOAuthProvider()
    assert "not supported" in str(caught.value)


@pytest.mark.parametrize("value", ["", "   "])
def test_provider_rejects_empty_explicit_auth_path(value):
    with pytest.raises(ValueError) as caught:
        ChatGPTOAuthProvider(auth_json_path=value)
    assert "auth_json_path" in str(caught.value)


@pytest.mark.parametrize("value", ["", "   "])
def test_provider_rejects_empty_explicit_model(value):
    with pytest.raises(ValueError) as caught:
        ChatGPTOAuthProvider(model=value)
    assert "model" in str(caught.value)


@pytest.mark.parametrize(
    "catalog_failure",
    [
        ChatGPTOAuthMissingError("missing auth"),
        ChatGPTOAuthCatalogUnavailableError("catalog unavailable"),
    ],
)
def test_resolve_model_rejects_invalid_models_before_catalog_fetch_and_fetches_catalog_for_claude_facade(
    monkeypatch,
    catalog_failure,
):
    provider = ChatGPTOAuthProvider()
    fetch_count = 0

    def fail_catalog():
        nonlocal fetch_count
        fetch_count += 1
        raise catalog_failure

    monkeypatch.setattr(provider, "get_model_catalog", fail_catalog)

    for requested in ["", " x ", 123]:
        with pytest.raises(ChatGPTOAuthInvalidRequestError):
            provider.resolve_model(requested)  # type: ignore[arg-type]
    assert fetch_count == 0
    with pytest.raises(type(catalog_failure)) as caught:
        provider.resolve_model("claude-sonnet", anthropic_facade=True)
    assert caught.value is catalog_failure
    assert fetch_count == 1


@pytest.mark.parametrize(
    "value",
    [
        "",
        "not-a-url",
        "ftp://example.com/codex",
        "https://user:secret@example.com/codex",
        "https://example.com/codex?mode=test",
        "https://example.com/codex#fragment",
        " https://example.com/codex",
        "https://example.com/codex ",
        "http://example.com\n.evil/codex",
        "https://example.com/\u0080codex",
        "https://example.com/\u009fcodex",
        "https://example.com/a path",
        "https://example.com/bad%escape",
    ],
)
def test_provider_rejects_unsafe_or_invalid_base_url(value):
    with pytest.raises(ValueError) as caught:
        ChatGPTOAuthProvider(base_url=value)
    assert "base_url" in str(caught.value)


def test_provider_allows_percent_encoded_base_url_path():
    provider = ChatGPTOAuthProvider(base_url="https://example.com/codex%20api")
    assert provider.base_url == "https://example.com/codex%20api"


def test_provider_rejects_unsafe_refresh_endpoint_at_initialization(monkeypatch):
    monkeypatch.setenv(
        "CODEX_REFRESH_TOKEN_URL_OVERRIDE",
        "https://user:secret@auth.openai.com/oauth/token",
    )
    with pytest.raises(ChatGPTOAuthRefreshError) as caught:
        ChatGPTOAuthProvider()
    assert "CODEX_REFRESH_TOKEN_URL_OVERRIDE" in str(caught.value)


@pytest.mark.parametrize("subagent", ["has space", "line\nbreak", "tab\tvalue", "한글"])
def test_provider_rejects_header_unsafe_subagent_before_transport(subagent):
    provider = ChatGPTOAuthProvider()

    with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
        list(
            provider.chat_stream(
                _provider_messages(),
                model="gpt-5.6-sol",
                subagent=subagent,
            )
        )
    assert "visible ASCII" in str(caught.value)
    assert subagent not in str(caught.value)


def test_cancel_current_requests_attempts_all_closes_and_reports_failures():
    provider = ChatGPTOAuthProvider()
    close_calls: list[str] = []

    class Response:
        def __init__(self, name: str, failure: Exception | None = None) -> None:
            self.name = name
            self.failure = failure

        def close(self) -> None:
            close_calls.append(self.name)
            if self.failure is not None:
                raise self.failure

    first = OSError("first close failure")
    second = RuntimeError("second close failure")
    provider._active_responses.update(  # noqa: SLF001 - deterministic cancellation boundary test
        provider_module._SseRequest(epoch=0, transport=response)
        for response in [Response("first", first), Response("ok"), Response("second", second)]
    )

    with pytest.raises(RuntimeError) as caught:
        provider.cancel_current_requests()
    assert set(close_calls) == {"first", "ok", "second"}
    assert "2 active response(s)" in str(caught.value)
    assert caught.value.__cause__ in {first, second}


def test_provider_uses_fixed_default_timeouts_and_catalog_ttl():
    provider = ChatGPTOAuthProvider()

    assert provider.timeout == 300
    assert provider.catalog_timeout == 15
    assert provider.catalog_ttl == 300


def test_catalog_timeout_overrides(monkeypatch):
    monkeypatch.setenv("CODEX_AS_API_CATALOG_TIMEOUT_SECONDS", "2.5")
    assert ChatGPTOAuthProvider().catalog_timeout == 2.5
    monkeypatch.setenv("CODEX_AS_API_CATALOG_TIMEOUT_SECONDS", "nan")
    with pytest.raises(ValueError):
        ChatGPTOAuthProvider()
    assert ChatGPTOAuthProvider(catalog_timeout=4).catalog_timeout == 4


def test_provider_catalog_cache_is_instance_scoped_across_different_ttls(model_catalog_document):
    long_lived = ChatGPTOAuthProvider(catalog_ttl=300)
    short_lived = ChatGPTOAuthProvider(catalog_ttl=1)
    key = ("account", long_lived.base_url, "0.153.3")
    loads = {"long": 0, "short": 0}

    def load_long():
        loads["long"] += 1
        return CatalogLoadResult(model_catalog_document, '"long"')

    def load_short():
        loads["short"] += 1
        return CatalogLoadResult(model_catalog_document, '"short"')

    long_snapshot = long_lived._model_catalog_cache.get(  # noqa: SLF001
        key,
        load_long,
        ttl_seconds=long_lived.catalog_ttl,
    )
    short_snapshot = short_lived._model_catalog_cache.get(  # noqa: SLF001
        key,
        load_short,
        ttl_seconds=short_lived.catalog_ttl,
    )

    assert long_lived._model_catalog_cache is not short_lived._model_catalog_cache  # noqa: SLF001
    assert loads == {"long": 1, "short": 1}
    assert long_snapshot.etag == '"long"'
    assert short_snapshot.etag == '"short"'


def _test_token():
    return SimpleNamespace(
        access_token="access",
        refresh_token="refresh",
        id_token="id",
        account_id="account",
        fedramp=False,
    )


def test_transport_boundaries_do_not_reclassify_programming_errors(monkeypatch):
    provider = ChatGPTOAuthProvider()
    token = _test_token()
    monkeypatch.setattr(provider_module, "token_for_request", lambda _path: token)
    monkeypatch.setattr(
        provider_module,
        "_urlopen_no_redirect",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("bug")),
    )

    with pytest.raises(RuntimeError) as caught:
        provider._fetch_model_catalog(token, "0.153.3")  # noqa: SLF001
    assert "bug" in str(caught.value)
    with pytest.raises(RuntimeError) as caught:
        provider._request_json("/responses", {})  # noqa: SLF001
    assert "bug" in str(caught.value)
    with pytest.raises(RuntimeError) as caught:
        list(provider._post_sse("/responses", {}))  # noqa: SLF001
    assert "bug" in str(caught.value)


def test_transport_boundaries_classify_url_errors(monkeypatch):
    provider = ChatGPTOAuthProvider()
    token = _test_token()
    monkeypatch.setattr(provider_module, "token_for_request", lambda _path: token)
    monkeypatch.setattr(
        provider_module,
        "_urlopen_no_redirect",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(urllib.error.URLError("offline")),
    )

    with pytest.raises(ChatGPTOAuthCatalogUnavailableError):
        provider._fetch_model_catalog(token, "0.153.3")  # noqa: SLF001
    with pytest.raises(ChatGPTOAuthError) as json_error:
        provider._request_json("/responses", {})  # noqa: SLF001
    assert json_error.value.status == 502
    with pytest.raises(ChatGPTOAuthError) as sse_error:
        list(provider._post_sse("/responses", {}))  # noqa: SLF001
    assert sse_error.value.status == 502


def test_catalog_timeout_is_a_total_deadline_for_drip_response(monkeypatch):
    body = b'{"models": []}'

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            for byte in body:
                try:
                    self.wfile.write(bytes([byte]))
                    self.wfile.flush()
                except OSError:
                    return
                time.sleep(0.04)

        def log_message(self, _format, *args):  # noqa: ANN001
            del args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        token = _test_token()
        provider = ChatGPTOAuthProvider(
            base_url=f"http://127.0.0.1:{server.server_port}",
            catalog_timeout=0.12,
        )
        monkeypatch.setattr(provider_module, "token_for_request", lambda _path: token)

        started = time.monotonic()
        with pytest.raises(ChatGPTOAuthCatalogUnavailableError):
            provider._fetch_model_catalog(token, "0.153.3")  # noqa: SLF001
        assert time.monotonic() - started < 0.4
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_json_response_timeout_is_a_total_deadline_for_drip_response(monkeypatch):
    body = b'{"output":[]}'

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            for byte in body:
                try:
                    self.wfile.write(bytes([byte]))
                    self.wfile.flush()
                except OSError:
                    return
                time.sleep(0.04)

        def log_message(self, _format, *args):  # noqa: ANN001
            del args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        token = _test_token()
        provider = ChatGPTOAuthProvider(
            base_url=f"http://127.0.0.1:{server.server_port}",
            timeout=0.12,
        )
        monkeypatch.setattr(provider_module, "token_for_request", lambda _path: token)

        started = time.monotonic()
        with pytest.raises(ChatGPTOAuthUpstreamError) as caught:
            provider._request_json("/responses/compact", {})  # noqa: SLF001
        assert caught.value.status == 502
        assert time.monotonic() - started < 0.4
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_sse_http_error_body_has_a_total_deadline(monkeypatch):
    body = b'{"error":"rate limited"}'

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            for byte in body:
                try:
                    self.wfile.write(bytes([byte]))
                    self.wfile.flush()
                except OSError:
                    return
                time.sleep(0.04)

        def log_message(self, _format, *args):  # noqa: ANN001
            del args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        token = _test_token()
        provider = ChatGPTOAuthProvider(
            base_url=f"http://127.0.0.1:{server.server_port}",
            timeout=0.12,
        )
        monkeypatch.setattr(provider_module, "token_for_request", lambda _path: token)

        started = time.monotonic()
        with pytest.raises(ChatGPTOAuthUpstreamError) as caught:
            list(provider._post_sse("/responses", {}))  # noqa: SLF001
        assert caught.value.status == 429
        assert time.monotonic() - started < 0.4
        assert isinstance(caught.value.__cause__, urllib.error.HTTPError)
        assert caught.value.__cause__.closed
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


class _UnreadUnauthorizedBody:
    def __init__(self) -> None:
        self.reads = 0
        self.closes = 0

    def read(self, *_args) -> bytes:
        self.reads += 1
        raise AssertionError("the first 401 body must not be read")

    def close(self) -> None:
        self.closes += 1


class _BufferedUpstreamResponse(io.BytesIO):
    def __init__(self, content: bytes, headers: dict[str, str] | None = None) -> None:
        super().__init__(content)
        self.headers = headers or {}


def _unread_unauthorized(body: _UnreadUnauthorizedBody) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "https://example.invalid",
        401,
        "unauthorized",
        {},
        body,
    )


def test_catalog_first_401_is_closed_and_refreshed_without_reading_its_body(monkeypatch):
    provider = ChatGPTOAuthProvider()
    token = _test_token()
    unauthorized_body = _UnreadUnauthorizedBody()
    calls = 0
    refreshes = 0

    def open_request(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _unread_unauthorized(unauthorized_body)
        return _BufferedUpstreamResponse(b'{"models":[]}', {"ETag": '"catalog"'})

    def refresh(observed):
        nonlocal refreshes
        refreshes += 1
        return observed

    monkeypatch.setattr(provider_module, "_urlopen_no_redirect", open_request)
    monkeypatch.setattr(provider_module, "refresh_after_unauthorized", refresh)

    result = provider._fetch_model_catalog(token, "0.153.3")  # noqa: SLF001

    assert result.document == {"models": []}
    assert calls == 2
    assert refreshes == 1
    assert unauthorized_body.reads == 0
    assert unauthorized_body.closes == 1


def test_json_first_401_is_closed_and_refreshed_without_reading_its_body(monkeypatch):
    provider = ChatGPTOAuthProvider()
    token = _test_token()
    unauthorized_body = _UnreadUnauthorizedBody()
    calls = 0
    refreshes = 0

    def open_request(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _unread_unauthorized(unauthorized_body)
        return _BufferedUpstreamResponse(b'{"output":[]}')

    def refresh(_observed):
        nonlocal refreshes
        refreshes += 1

    monkeypatch.setattr(provider_module, "token_for_request", lambda _path: token)
    monkeypatch.setattr(provider_module, "_urlopen_no_redirect", open_request)
    monkeypatch.setattr(provider_module, "refresh_after_unauthorized", refresh)

    result = provider._request_json("/responses/compact", {})  # noqa: SLF001

    assert result == b'{"output":[]}'
    assert calls == 2
    assert refreshes == 1
    assert unauthorized_body.reads == 0
    assert unauthorized_body.closes == 1


@pytest.mark.parametrize("separator", [b"\n\n", b"\r\n\r\n", b"\r\r", b"\n\r\r\n"])
@pytest.mark.parametrize("chunk_size", [1, 8192])
def test_sse_line_endings(monkeypatch, separator, chunk_size):
    class Upstream(_BufferedUpstreamResponse):
        def read1(self, size):
            return super().read1(min(size, chunk_size))

    body = (
        b'data: {"type":"response.queued"}' + separator
        + b'data: {"type":"response.completed",\r\ndata: "response":{"id":"ok"}}\r'
    )
    monkeypatch.setattr(provider_module, "token_for_request", lambda _path: _test_token())
    monkeypatch.setattr(provider_module, "_urlopen_no_redirect", lambda *_args, **_kwargs: Upstream(body))
    assert list(ChatGPTOAuthProvider()._post_sse("/responses", {})) == [
        {"type": "response.queued"}, {"type": "response.completed", "response": {"id": "ok"}},
    ]


@pytest.mark.parametrize("when", ["send", "headers", "buffered", "read", "decode", "validation", "chat_validation"])
def test_cancel_current_requests_stops_buffered_sse_before_commit(monkeypatch, when):
    provider = ChatGPTOAuthProvider()
    prepared = provider._native_responses_payload(model="gpt-5.5", input="hello")
    token = _test_token()
    token.account_id = prepared.snapshot.account_id
    completed = (
        b'data: {"type":"response.completed","response":{"id":"aborted","output":['
        b'{"type":"reasoning","encrypted_content":"cancelled","summary":[]}]}}\n\n'
    )
    created = b'data: {"type":"response.created","response":{"id":"aborted"}}\n\n'
    upstream = _BufferedUpstreamResponse(created + completed if when == "buffered" else completed)
    monkeypatch.setattr(provider_module, "token_for_request", lambda _path: token)
    monkeypatch.setattr(provider_module, "_urlopen_no_redirect", lambda *_args, **_kwargs: upstream)
    stream = (
        provider._stream_chat_payload(prepared, None, None) if when == "chat_validation"
        else provider._stream_responses_payload(prepared)
    )
    if when == "send":
        monkeypatch.setattr(provider_module, "_urlopen_no_redirect", lambda *a, **kw: pytest.fail("sent after cancel"))
    if when == "buffered":
        assert next(stream)["type"] == "response.created"
        provider.cancel_current_requests()
    else:
        target, name = {
            "send": (provider_module, "token_for_request"),
            "headers": (provider_module, "_urlopen_no_redirect"),
            "read": (upstream, "read1"),
            "decode": (provider_module, "_decode_sse_block"),
        }.get(when, (provider_module, "_validate_response_event"))
        operation = getattr(target, name)

        def cancel_before_return(*args, **kwargs):
            result = operation(*args, **kwargs)
            thread = threading.Thread(target=provider.cancel_current_requests)
            thread.start()
            thread.join()
            return result

        monkeypatch.setattr(target, name, cancel_before_return)

    with pytest.raises(ChatGPTOAuthError, match="cancelled"):
        next(stream)
    assert provider._response_chains.reasoning_source(token.account_id, "cancelled") is None
    with pytest.raises(ChatGPTOAuthInvalidRequestError, match="unknown"):
        provider._response_chains.resolve("aborted", account_id=token.account_id)


@pytest.mark.parametrize("all_requests", [True, False])
def test_cancel_while_commit_waits_for_store(monkeypatch, all_requests):
    provider = ChatGPTOAuthProvider()
    account = provider.resolve_model("gpt-5.5")[0].account_id
    store = provider._response_chains
    parent = [{"type": "reasoning", "encrypted_content": "parent", "summary": []}]
    store.commit("A", [], parent, account_id=account, request_model="gpt-5.5")
    prepared = provider._native_responses_payload(model="gpt-5.5", input="hello", previous_response_id="A")
    assert store._reasoning[account, "parent"].in_flight == 1
    state = provider._sse_request()
    waiting = threading.Event()
    commit = store.commit

    def entering_commit(*args, **kwargs):
        waiting.set()
        commit(*args, **kwargs)

    monkeypatch.setattr(store, "commit", entering_commit)
    output = [{"type": "reasoning", "encrypted_content": "late", "summary": []}]
    with ThreadPoolExecutor(max_workers=2) as pool:
        with store._lock:
            completion = pool.submit(provider._commit_response, state, prepared, {"id": "late"}, output)
            assert waiting.wait(2)
            cancel = (pool.submit(provider.cancel_current_requests) if all_requests
                      else pool.submit(provider._cancel_sse_request, state))
            cancel.result(timeout=1)
        with pytest.raises(ChatGPTOAuthError, match="cancelled"):
            completion.result(timeout=1)
    assert store._reasoning[account, "parent"].in_flight == 0
    assert list(store._chains) == [(account, "A")]
    assert list(store._reasoning) == [(account, "parent")]


@pytest.mark.parametrize("committed", [False, True])
def test_cancel_at_commit_boundary_matches_stored_completion(monkeypatch, committed):
    provider = ChatGPTOAuthProvider()
    prepared = provider._native_responses_payload(model="gpt-5.5", input="hello")
    store = provider._response_chains
    output = [{"type": "reasoning", "encrypted_content": "race", "summary": []}]
    event = {"type": "response.completed", "response": {"id": "race", "output": output}}
    monkeypatch.setattr(provider, "_post_sse", lambda *a, **kw: (yield event))
    target, name = (provider, "_commit_response") if committed else (provider_module, "_reasoning_keys")
    operation = getattr(target, name)

    def cancel_before_return(*args, **kwargs):
        result = operation(*args, **kwargs)
        provider.cancel_current_requests()
        return result

    monkeypatch.setattr(target, name, cancel_before_return)
    stream = provider._stream_responses_payload(prepared)
    if committed:
        assert [item["type"] for item in stream] == ["response.completed"]
    else:
        with pytest.raises(ChatGPTOAuthError, match="cancelled"):
            next(stream)
    assert bool(store._chains) == committed
    assert bool(store._reasoning) == committed


@pytest.mark.parametrize("all_requests", [False, True])
def test_cancel_closes_socket_before_waiting_for_pin_release(all_requests):
    provider = ChatGPTOAuthProvider()
    store = provider._response_chains
    output = [{"type": "reasoning", "encrypted_content": "shared", "summary": []}]
    store.commit("A", [], output, account_id="account", request_model="gpt-5.5")
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=1) as pool:
        peers = []
        for _ in range(2 if all_requests else 1):
            _, sources = store.resolve("A", account_id="account")
            state = stack.enter_context(provider._active_sse(provider._sse_request(), sources))
            upstream, peer = socket.socketpair()
            provider._track_sse_transport(state, stack.enter_context(upstream))
            peers.append(stack.enter_context(peer))
            peer.settimeout(1)
        with store._lock:
            cancel = (pool.submit(provider.cancel_current_requests) if all_requests
                      else pool.submit(provider._cancel_sse_request, state))
            for peer in peers:
                assert peer.recv(1) == b""
        cancel.result(timeout=1)
        assert store._reasoning["account", "shared"].in_flight == 0


@pytest.mark.parametrize("chat", [False, True])
def test_cancel_releases_paused_stream_pin_without_resuming(monkeypatch, chat):
    provider = ChatGPTOAuthProvider()
    account = provider.resolve_model("gpt-5.5")[0].account_id
    store = provider._response_chains
    output = [{"type": "reasoning", "encrypted_content": "shared", "summary": []}]
    store.commit("A", [], output, account_id=account, request_model="gpt-5.5")
    prepared = provider._native_responses_payload(model="gpt-5.5", previous_response_id="A", input="hello")
    event = {"type": "response.output_text.delta", "delta": "first"}
    monkeypatch.setattr(provider, "_post_sse", lambda *a, **kw: (yield event))
    stream = (
        provider._stream_chat_payload(prepared, None, None) if chat else provider._stream_responses_payload(prepared)
    )
    next(stream)
    entry = store._reasoning[account, "shared"]
    assert entry.in_flight == 1
    provider.cancel_current_requests()
    assert entry.in_flight == 0
    with pytest.raises(ChatGPTOAuthError, match="cancelled"):
        next(stream)


@pytest.mark.parametrize("uploading", [False, True])
def test_cancel_interrupts_upload_or_response_header_wait_and_releases_pin(monkeypatch, uploading):
    with socket.create_server(("127.0.0.1", 0)) as listener, ThreadPoolExecutor(max_workers=1) as pool:
        listener.settimeout(3)
        provider = ChatGPTOAuthProvider(base_url=f"http://127.0.0.1:{listener.getsockname()[1]}", timeout=4)
        token = _test_token()
        token.account_id = provider.resolve_model("gpt-5.5")[0].account_id
        monkeypatch.setattr(provider_module, "token_for_request", lambda _path: token)
        store = provider._response_chains
        output = [{"type": "reasoning", "encrypted_content": "shared", "summary": []}]
        store.commit("A", [], output, account_id=token.account_id, request_model="gpt-5.5")
        body = "x" * (8 * 1024 * 1024) if uploading else "hello"
        pending = pool.submit(provider.create_response, model="gpt-5.5", previous_response_id="A", input=body)
        peer, _ = listener.accept()
        with peer, peer.makefile("rb") as request:
            peer.settimeout(2)
            assert request.readline().startswith(b"POST /responses ")
            length = int(http.client.parse_headers(request)["Content-Length"])
            received = request.read(1 if uploading else length)
            entry = store._reasoning[token.account_id, "shared"]
            assert entry.in_flight == 1
            provider.cancel_current_requests()
            with pytest.raises(ChatGPTOAuthError, match="cancelled"):
                pending.result(timeout=1)
            assert entry.in_flight == 0
            if uploading:
                assert 0 < len(received) + len(request.read()) < length
            else:
                assert not request.read(1)


def test_cancel_current_requests_interrupts_blocked_socket_read(monkeypatch):
    provider = ChatGPTOAuthProvider()
    monkeypatch.setattr(provider_module, "token_for_request", lambda _path: _test_token())
    client, server = socket.socketpair()
    with client, server, ThreadPoolExecutor(max_workers=1) as pool:
        client.settimeout(3)
        server.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
        response = http.client.HTTPResponse(client)
        response.begin()
        monkeypatch.setattr(provider_module, "_urlopen_no_redirect", lambda *a, **kw: response)
        reading = threading.Event()
        readinto = response.fp.raw.readinto

        def blocked_read(buffer):
            reading.set()
            return readinto(buffer)

        monkeypatch.setattr(response.fp.raw, "readinto", blocked_read)
        pending = pool.submit(next, provider._post_sse("/responses", {}))
        assert reading.wait(2)
        start = time.monotonic()
        provider.cancel_current_requests()
        with pytest.raises(ChatGPTOAuthError, match="SSE stream cancelled"):
            pending.result(timeout=1)
        assert time.monotonic() - start < 1


def test_sse_dispatches_trailing_cr_without_another_read():
    class OpenStream:
        def read1(self, size):
            return next(chunks)

    chunks = iter([b'data: {"type":"response.queued"}\r\r'])
    lines = provider_module._sse_lines(OpenStream())
    assert next(lines) == b'data: {"type":"response.queued"}'
    assert next(lines) == b""


@pytest.mark.parametrize("status, expected", [(503, 503), ("failed", 429)])
def test_nested_failure_response_status(status, expected):
    event = {"type": "response.failed", "response": {"status": status, "status_code": 429}}
    with pytest.raises(ChatGPTOAuthUpstreamError) as exc:
        _validate_response_event(event)
    assert exc.value.status == expected


def test_nested_failure_with_both_error_objects():
    event = {
        "type": "error",
        "error": {"code": "previous_response_not_found", "headers": {"Retry-After": "bad"}},
        "response": {
            "error": {"status_code": 429, "headers": {"retry-after": 17}},
            "status_code": 400, "headers": {"Retry-After": 23},
        },
    }
    with pytest.raises(ChatGPTOAuthUpstreamError) as exc:
        _validate_response_event(event)
    assert (exc.value.status, exc.value.retry_after) == (429, "17")
    with pytest.raises(ChatGPTOAuthUpstreamError) as exc:
        _validate_response_event({**event, "status": 429.5})
    assert (exc.value.status, exc.value.retry_after) == (502, None)


def test_retry_after_imf_fixdate():
    cases = json.loads((Path(__file__).parent / "fixtures/retry-after.json").read_text())
    for value in cases["valid"]:
        assert ChatGPTOAuthUpstreamError(429, "busy", f"\t{value} ").retry_after == value
    for value in cases["invalid"]:
        assert ChatGPTOAuthUpstreamError(503, "busy", value).retry_after is None, value


def test_direct_http_retry_after_trims_only_ows(monkeypatch):
    def limited(*_args, **_kwargs):
        raise urllib.error.HTTPError("http://localhost", 429, "limited", {"Retry-After": "17 \t"}, io.BytesIO())

    monkeypatch.setattr(provider_module, "token_for_request", lambda _path: _test_token())
    monkeypatch.setattr(provider_module, "_urlopen_no_redirect", limited)
    with pytest.raises(ChatGPTOAuthUpstreamError) as exc:
        list(ChatGPTOAuthProvider()._post_sse("/responses", {}))
    assert exc.value.retry_after == "17"
    assert ChatGPTOAuthUpstreamError(503, "busy", "17\r\n").retry_after is None


def test_sse_strips_only_the_leading_utf8_bom(monkeypatch):
    provider = ChatGPTOAuthProvider()
    monkeypatch.setattr(provider_module, "token_for_request", lambda _path: _test_token())
    monkeypatch.setattr(
        provider_module, "_urlopen_no_redirect", lambda *_args, **_kwargs: _BufferedUpstreamResponse(body)
    )
    body = b'\xef\xbb\xbfdata: {"type":"response.queued"}\n\n\xef\xbb\xbfdata: invalid\n\n'
    assert list(provider._post_sse("/responses", {})) == [{"type": "response.queued"}]
    body = b'\xef\xbb\xbfdata: invalid\n\ndata: {"type":"response.completed","response":{"id":"ok"}}'
    with pytest.raises(ChatGPTOAuthProtocolError, match="valid JSON"):
        list(provider._post_sse("/responses", {}))


def test_sse_first_401_is_closed_and_refreshed_without_reading_its_body(monkeypatch):
    provider = ChatGPTOAuthProvider()
    token = _test_token()
    unauthorized_body = _UnreadUnauthorizedBody()
    calls = 0
    refreshes = 0

    def open_request(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _unread_unauthorized(unauthorized_body)
        return _BufferedUpstreamResponse(b'data: {"type":"response.completed","response":{}}\n\n')

    def refresh(_observed):
        nonlocal refreshes
        refreshes += 1

    monkeypatch.setattr(provider_module, "token_for_request", lambda _path: token)
    monkeypatch.setattr(provider_module, "_urlopen_no_redirect", open_request)
    monkeypatch.setattr(provider_module, "refresh_after_unauthorized", refresh)

    events = list(provider._post_sse("/responses", {}))  # noqa: SLF001

    assert events == [{"type": "response.completed", "response": {}}]
    assert calls == 2
    assert refreshes == 1
    assert unauthorized_body.reads == 0
    assert unauthorized_body.closes == 1


def test_json_response_rejects_nonstandard_json_numbers(monkeypatch):
    provider = ChatGPTOAuthProvider()
    monkeypatch.setattr(provider, "_request_json", lambda *_args, **_kwargs: b'{"value":NaN}')

    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        provider._post_json("/responses", {})  # noqa: SLF001
    assert "invalid JSON" in str(caught.value)


def test_catalog_refresh_rejects_an_authenticated_account_switch(monkeypatch):
    provider = ChatGPTOAuthProvider()
    initial = _test_token()
    refreshed = SimpleNamespace(
        access_token="new-access",
        refresh_token="new-refresh",
        id_token="new-id",
        account_id="other-account",
        fedramp=False,
    )
    requests = 0

    def unauthorized(*_args, **_kwargs):
        nonlocal requests
        requests += 1
        raise urllib.error.HTTPError(
            "https://example.invalid/models",
            401,
            "unauthorized",
            {},
            io.BytesIO(b"unauthorized"),
        )

    monkeypatch.setattr(provider_module, "_urlopen_no_redirect", unauthorized)
    monkeypatch.setattr(
        provider_module,
        "refresh_after_unauthorized",
        lambda _token: refreshed,
    )

    with pytest.raises(ChatGPTOAuthRefreshError) as caught:
        provider._fetch_model_catalog(initial, "0.153.3")  # noqa: SLF001
    assert "account changed" in str(caught.value)
    assert requests == 1


def test_response_request_rejects_account_switch_as_auth_refresh_failure(monkeypatch):
    provider = ChatGPTOAuthProvider()
    switched = SimpleNamespace(
        access_token="new-access",
        refresh_token="new-refresh",
        id_token="new-id",
        account_id="other-account",
        fedramp=False,
    )
    monkeypatch.setattr(provider_module, "token_for_request", lambda _path: switched)

    with pytest.raises(ChatGPTOAuthRefreshError) as caught:
        provider._request_json(  # noqa: SLF001
            "/responses",
            {},
            catalog_key=("account", provider.base_url, "0.153.3"),
        )
    assert "account changed after model catalog preflight" in str(caught.value)


def test_authenticated_catalog_and_response_requests_do_not_follow_redirects(
    monkeypatch,
):
    redirected_requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/models"):
                self.send_response(307)
                self.send_header("Location", "/redirect-target")
                self.end_headers()
                return
            redirected_requests.append(self.path)
            self.send_response(200)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/responses":
                self.send_response(307)
                self.send_header("Location", "/redirect-target")
                self.end_headers()
                return
            redirected_requests.append(self.path)
            self.send_response(200)
            self.end_headers()

        def log_message(self, _format, *args):  # noqa: ANN001
            del args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        token = _test_token()
        provider = ChatGPTOAuthProvider(base_url=f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setattr(provider_module, "token_for_request", lambda _path: token)

        with pytest.raises(ChatGPTOAuthUpstreamError) as catalog_error:
            provider._fetch_model_catalog(token, "0.153.3")  # noqa: SLF001
        assert catalog_error.value.status == 307
        with pytest.raises(ChatGPTOAuthUpstreamError) as json_error:
            provider._request_json("/responses", {})  # noqa: SLF001
        assert json_error.value.status == 307
        with pytest.raises(ChatGPTOAuthUpstreamError) as sse_error:
            list(provider._post_sse("/responses", {}))  # noqa: SLF001
        assert sse_error.value.status == 307
        assert redirected_requests == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_authenticated_sse_failure_events_redact_request_credentials_before_aggregation(
    monkeypatch,
):
    token = _test_token()
    secrets = (
        token.access_token,
        token.refresh_token,
        token.id_token,
        token.account_id,
    )

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            message = " ".join(secrets)
            body = (
                "data: "
                + json.dumps(
                    {
                        "type": "response.failed",
                        "response": {
                            "error": {
                                "message": message,
                                "metadata": {"credential_echo": message},
                            }
                        },
                    }
                )
                + "\n\n"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format, *args):  # noqa: ANN001
            del args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        provider = ChatGPTOAuthProvider(base_url=f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setattr(provider_module, "token_for_request", lambda _path: token)

        with pytest.raises(ChatGPTOAuthUpstreamError) as caught:
            provider._collect_response_output_items({})  # noqa: SLF001
        message = str(caught.value)
        assert "***" in message
        for secret in secrets:
            assert secret not in message
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_http_error_body_read_failures_preserve_upstream_status(monkeypatch):
    provider = ChatGPTOAuthProvider()
    token = _test_token()
    monkeypatch.setattr(provider_module, "token_for_request", lambda _path: token)

    class BrokenBody:
        def read(self):
            raise OSError("secret local detail")

        def close(self):
            pass

    def fail(*_args, **_kwargs):
        raise urllib.error.HTTPError(
            "https://example.invalid",
            429,
            "rate limited",
            {},
            BrokenBody(),
        )

    monkeypatch.setattr(provider_module, "_urlopen_no_redirect", fail)
    for invoke in [
        lambda: provider._fetch_model_catalog(token, "0.153.3"),  # noqa: SLF001
        lambda: provider._request_json("/responses", {}),  # noqa: SLF001
        lambda: list(provider._post_sse("/responses", {})),  # noqa: SLF001
    ]:
        with pytest.raises(ChatGPTOAuthError) as caught:
            invoke()
        assert caught.value.status == 429
        assert "could not read upstream error body" in str(caught.value)
        assert "secret local detail" not in str(caught.value)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("timeout", 0),
        ("timeout", True),
        ("timeout", float("inf")),
        ("catalog_timeout", float("nan")),
        ("catalog_ttl", "300"),
    ],
)
def test_provider_rejects_non_positive_or_non_finite_timeouts(field, value):
    with pytest.raises(ValueError) as caught:
        ChatGPTOAuthProvider(**{field: value})
    assert "positive finite" in str(caught.value)


def test_provider_headers_include_codex_cli_headers(auth_json_factory):
    provider = ChatGPTOAuthProvider(auth_json_path=str(auth_json_factory()))

    headers = provider._headers()  # noqa: SLF001 - regression test for backend request headers

    assert headers["originator"] == "codex_cli_rs"
    assert headers["User-Agent"].startswith("codex_cli_rs/0.164.0 (")
    assert headers["User-Agent"].endswith(f") codex-as-api/{__version__}")
    assert headers["Authorization"].startswith("Bearer ")


# ---------------------------------------------------------------------------
# _set_reasoning_payload
# ---------------------------------------------------------------------------


def test_set_reasoning_payload_valid_effort():
    payload: dict = {}
    _set_reasoning_payload(payload, "high")
    assert payload["reasoning"] == {"effort": "high"}
    assert payload["include"] == ["reasoning.encrypted_content"]


def test_set_reasoning_payload_none_is_noop():
    payload: dict = {}
    _set_reasoning_payload(payload, None)
    assert "reasoning" not in payload


@pytest.mark.parametrize("mode", ["standard", "pro"])
def test_set_reasoning_payload_modes_are_rejected(mode):
    with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
        _set_reasoning_payload({}, None, reasoning_mode=mode)
    assert "not supported" in str(caught.value)


def test_set_reasoning_payload_preserves_case_for_custom_values():
    payload: dict = {}
    _set_reasoning_payload(payload, "HIGH")
    assert payload["reasoning"]["effort"] == "HIGH"


def test_set_reasoning_payload_preserves_pre_resolved_ultra():
    payload: dict = {}
    _set_reasoning_payload(payload, "ultra")
    assert payload["reasoning"] == {"effort": "ultra"}


def test_persistent_reasoning_maps_to_disabled_for_explicit_and_catalog_default(model_catalog_snapshot):
    base = model_catalog_snapshot.models[0]
    capability = replace(
        base,
        supported_reasoning_levels=(ModelReasoningLevel("persistent", "persistent"),),
        default_reasoning_level="persistent",
        use_responses_lite=False,
    )

    assert resolve_model_reasoning_effort(capability, "persistent") == "disabled"

    payload: dict[str, object] = {}
    provider_module._finalize_responses_payload(
        payload,
        capability=capability,
        reasoning_effort=None,
    )
    assert payload["reasoning"] == {"effort": "disabled", "summary": "auto"}

    custom_case_payload: dict = {}
    _set_reasoning_payload(custom_case_payload, "ULTRA")
    assert custom_case_payload["reasoning"] == {"effort": "ULTRA"}


@pytest.mark.parametrize(
    ("supported", "default_summary", "expected_summary"),
    [
        (True, "detailed", "detailed"),
        (True, "none", None),
        (False, "concise", None),
    ],
)
def test_live_reasoning_summary_controls_determine_private_wire_payload(
    model_catalog_snapshot,
    supported,
    default_summary,
    expected_summary,
):
    capability = replace(
        model_catalog_snapshot.models[0],
        default_reasoning_level=None,
        supported_reasoning_levels=(),
        use_responses_lite=False,
        supports_reasoning_summary_parameter=supported,
        default_reasoning_summary=default_summary,
    )
    payload: dict[str, object] = {}

    provider_module._finalize_responses_payload(
        payload,
        capability=capability,
        reasoning_effort=None,
    )

    if expected_summary is None:
        assert payload.get("reasoning") in (None, {})
    else:
        assert payload["reasoning"] == {"summary": expected_summary}
    assert payload["include"] == ["reasoning.encrypted_content"]


def test_set_reasoning_payload_custom_effort_is_preserved():
    payload: dict = {}
    _set_reasoning_payload(payload, "future-Effort")
    assert payload["reasoning"] == {"effort": "future-Effort"}


def test_set_reasoning_payload_empty_string_raises():
    with pytest.raises(ChatGPTOAuthError):
        _set_reasoning_payload({}, "")


@pytest.mark.parametrize("reasoning", [None, "medium", [], 1])
def test_set_reasoning_payload_rejects_existing_non_object(reasoning):
    payload = {"reasoning": reasoning}
    with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
        _set_reasoning_payload(payload, "high")
    assert "reasoning must be an object" in str(caught.value)
    assert payload["reasoning"] == reasoning


def test_set_reasoning_payload_preserves_existing_fields():
    payload = {"reasoning": {"summary": "auto"}}
    _set_reasoning_payload(payload, "high")
    assert payload["reasoning"] == {"summary": "auto", "effort": "high"}


def test_set_reasoning_payload_rejects_existing_mode():
    payload = {"reasoning": {"mode": "standard"}}
    with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
        _set_reasoning_payload(payload, "high")
    assert "not supported" in str(caught.value)


def test_set_reasoning_payload_rejects_non_array_include():
    payload = {"include": "reasoning.encrypted_content"}
    with pytest.raises(ChatGPTOAuthInvalidRequestError) as caught:
        _set_reasoning_payload(payload, "high")
    assert "include must be an array" in str(caught.value)


def test_set_reasoning_payload_all_known_wire_efforts():
    for effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        payload: dict = {}
        _set_reasoning_payload(payload, effort)
        assert payload["reasoning"]["effort"] == effort


def test_responses_lite_hosted_web_search_fails_loudly():
    provider = ChatGPTOAuthProvider()
    web_search_tool = ToolSchema(
        name="web_search",
        description="Web search",
        parameters={
            "__codex_as_api_tool_type": "web_search",
            "openai_tool": {"type": "web_search", "external_web_access": True},
        },
    )

    with pytest.raises(ChatGPTOAuthError):
        provider._responses_payload(  # noqa: SLF001
            _provider_messages(),
            model="gpt-5.6-sol",
            tools=[web_search_tool],
        )


def test_responses_lite_hosted_image_generation_fails_loudly():
    provider = ChatGPTOAuthProvider()

    with pytest.raises(ChatGPTOAuthError):
        provider.generate_image("draw a cat", model="gpt-5.6-sol")


def test_image_routes_do_not_invent_prompt_cache_keys(monkeypatch):
    provider = ChatGPTOAuthProvider()
    captured: list[dict] = []

    def collect(payload, *, catalog_key):  # noqa: ANN001
        del catalog_key
        captured.append(payload)
        if payload["tools"]:
            return [
                {
                    "type": "image_generation_call",
                    "id": "image-1",
                    "status": "completed",
                    "result": "encoded-image",
                }
            ]
        return [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "visible"}],
            }
        ]

    monkeypatch.setattr(provider, "_collect_response_output_items", collect)
    provider.generate_image("draw", model="gpt-5.5", responses_lite=False)
    provider.inspect_images(
        "inspect",
        model="gpt-5.5",
        images=[{"image_url": "data:image/png;base64,AAAA"}],
        responses_lite=False,
    )

    assert len(captured) == 2
    assert all("prompt_cache_key" not in payload for payload in captured)


@pytest.mark.parametrize(
    "unexpected",
    [
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ignored"}]},
        {"type": "function_call", "name": "lookup", "call_id": "call-1", "arguments": "{}"},
        {"type": "web_search_call", "id": "search-1", "action": {"type": "search", "query": "q", "sources": []}},
    ],
)
def test_image_generation_rejects_endpoint_incompatible_output_items(monkeypatch, unexpected):
    provider = ChatGPTOAuthProvider()
    image = {
        "type": "image_generation_call",
        "status": "completed",
        "result": "encoded-image",
    }
    monkeypatch.setattr(provider, "_collect_response_output_items", lambda *_args, **_kwargs: [image, unexpected])

    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        provider.generate_image("draw", model="gpt-5.5", responses_lite=False)
    assert "unsupported output item" in str(caught.value)


@pytest.mark.parametrize(
    "unexpected",
    [
        {"type": "function_call", "name": "lookup", "call_id": "call-1", "arguments": "{}"},
        {"type": "image_generation_call", "status": "completed", "result": "encoded-image"},
        {"type": "web_search_call", "id": "search-1", "action": {"type": "search", "query": "q", "sources": []}},
    ],
)
def test_image_inspection_rejects_endpoint_incompatible_output_items(monkeypatch, unexpected):
    provider = ChatGPTOAuthProvider()
    message = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "visible"}]}
    monkeypatch.setattr(provider, "_collect_response_output_items", lambda *_args, **_kwargs: [message, unexpected])

    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        provider.inspect_images(
            "inspect",
            model="gpt-5.5",
            images=[{"image_url": "data:image/png;base64,AAAA"}],
            responses_lite=False,
        )
    assert "unsupported output item" in str(caught.value)


def test_classic_compact_omits_instructions_without_base_system_message(monkeypatch):
    provider = ChatGPTOAuthProvider()
    captured: dict[str, object] = {}

    def fake_post_json(path, payload, extra_headers=None):  # noqa: ANN001
        captured["path"] = path
        captured["payload"] = payload
        captured["headers"] = extra_headers
        return {
            "output": [{"type": "message", "role": "assistant", "content": []}],
        }

    monkeypatch.setattr(provider, "_post_json", fake_post_json)

    provider.compact_messages(
        [Message(role=MessageRole.USER, content="hello")],
        model="gpt-5.6-sol",
        responses_lite=False,
    )

    assert captured["path"] == "/responses/compact"
    assert "instructions" not in captured["payload"]


@pytest.mark.parametrize("tool_choice", ["required", {"type": "function", "name": "lookup"}, ""])
def test_responses_lite_rejects_non_auto_tool_choice(tool_choice):
    provider = ChatGPTOAuthProvider()

    with pytest.raises(ChatGPTOAuthError) as caught:
        provider._responses_payload(  # noqa: SLF001
            _provider_messages(),
            model="gpt-5.6-sol",
            tool_choice=tool_choice,
        )
    assert "exact string 'auto'" in str(caught.value)


# ---------------------------------------------------------------------------
# _tool_call_from_response_item
# ---------------------------------------------------------------------------


def test_tool_call_from_function_call():
    item = {
        "type": "function_call",
        "name": "search",
        "call_id": "cid-1",
        "arguments": '{"q": "hello"}',
    }
    tc = _tool_call_from_response_item(item)
    assert tc is not None
    assert tc.name == "search"
    assert tc.arguments == '{"q": "hello"}'
    assert tc.id == "cid-1"


def test_tool_call_rejects_custom_tool_call():
    item = {
        "type": "custom_tool_call",
        "name": "my_tool",
        "call_id": "cid-2",
        "input": "{}",
    }
    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        _tool_call_from_response_item(item)
    assert "custom_tool_call" in str(caught.value)


def test_tool_call_non_tool_type_returns_none():
    item = {"type": "message", "content": "hi"}
    assert _tool_call_from_response_item(item) is None


def test_tool_call_missing_name_is_protocol_error():
    item = {"type": "function_call", "call_id": "cid-3", "arguments": "{}"}
    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        _tool_call_from_response_item(item)
    assert "name" in str(caught.value)


@pytest.mark.parametrize(
    "item",
    [
        {
            "type": "function_call",
            "name": "fn",
            "call_id": "cid-4",
            "arguments": {"key": "value"},
        },
        {
            "type": "function_call",
            "name": "fn",
            "call_id": "cid-4",
            "input": "{}",
        },
        {
            "type": "custom_tool_call",
            "name": "fn",
            "call_id": "cid-4",
            "arguments": "{}",
        },
        {
            "type": "function_call",
            "name": "fn",
            "id": "item-id-is-not-call-id",
            "arguments": "{}",
        },
    ],
)
def test_tool_call_rejects_field_and_identifier_fallbacks(item):
    with pytest.raises(ChatGPTOAuthProtocolError):
        _tool_call_from_response_item(item)


@pytest.mark.parametrize("arguments", ["not json {{{", "[]", '  {"b":2, "a":1}  '])
def test_tool_call_preserves_raw_arguments(arguments):
    item = {
        "type": "function_call",
        "name": "fn",
        "call_id": "cid-5",
        "arguments": arguments,
    }
    assert _tool_call_from_response_item(item).arguments == arguments


# ---------------------------------------------------------------------------
# _text_from_response_items
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("item_type", ["output_text", "text"])
def test_text_from_items_rejects_stale_top_level_text_aliases(item_type):
    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        _text_from_response_items([{"type": item_type, "text": "hello"}])
    assert "unsupported" in str(caught.value)


def test_text_from_message_with_content_list():
    items = [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "msg text"}],
        }
    ]
    assert _text_from_response_items(items) == "msg text"


def test_text_from_message_rejects_string_content_parts():
    items = [
        {
            "type": "message",
            "role": "assistant",
            "content": ["part one", "part two"],
        }
    ]
    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        _text_from_response_items(items)
    assert "must be an object" in str(caught.value)


def test_text_from_items_ignores_non_text_types():
    items = [
        {"type": "function_call", "name": "fn"},
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "ok"}],
        },
    ]
    assert _text_from_response_items(items) == "ok"


def test_text_from_empty_items():
    assert _text_from_response_items([]) == ""


# ---------------------------------------------------------------------------
# _usage_from_response
# ---------------------------------------------------------------------------


def test_usage_from_response_input_output_tokens():
    value = {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        "input_tokens_details": {"cached_tokens": 0},
    }
    u = _usage_from_response(value)
    assert u is not None
    assert u.prompt_tokens == 10
    assert u.completion_tokens == 5
    assert u.total_tokens == 15


def test_usage_from_response_rejects_chat_completion_token_aliases():
    value = {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}

    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        _usage_from_response(value)
    assert "token aliases" in str(caught.value)


def test_usage_from_response_cached_tokens_from_details():
    value = {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
        "input_tokens_details": {"cached_tokens": 30},
    }
    u = _usage_from_response(value)
    assert u.cached_tokens == 30


def test_usage_from_response_cache_write_tokens_from_details():
    u = _usage_from_response(
        {
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
            "input_tokens_details": {
                "cached_tokens": 30,
                "cache_write_tokens": 40,
            },
        }
    )

    assert u is not None
    assert u.cached_tokens == 30
    assert u.cache_write_tokens == 40


def test_usage_from_response_rejects_cached_input_tokens_alias():
    value = {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
        "input_tokens_details": {"cached_tokens": 0},
        "cached_input_tokens": 25,
    }
    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        _usage_from_response(value)
    assert "token aliases" in str(caught.value)


def test_usage_from_response_rejects_cache_read_input_tokens_alias():
    value = {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
        "input_tokens_details": {"cached_tokens": 0},
        "cache_read_input_tokens": 15,
    }
    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        _usage_from_response(value)
    assert "token aliases" in str(caught.value)


@pytest.mark.parametrize(
    "alias",
    [
        "prompt_tokens",
        "completion_tokens",
        "prompt_tokens_details",
        "cache_creation_input_tokens",
    ],
)
def test_usage_from_response_rejects_public_token_aliases(alias):
    value = {
        "input_tokens": 1,
        "output_tokens": 2,
        "total_tokens": 3,
        alias: 0,
    }

    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        _usage_from_response(value)
    assert "token aliases" in str(caught.value)


def test_usage_from_response_accepts_absent_usage():
    assert _usage_from_response(None) is None


@pytest.mark.parametrize("value", ["text", 42])
def test_usage_from_response_non_dict_is_protocol_error(value):
    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        _usage_from_response(value)
    assert "must be an object" in str(caught.value)


def test_usage_from_response_missing_tokens_is_protocol_error():
    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        _usage_from_response({"total_tokens": 10})
    assert "requires" in str(caught.value)


@pytest.mark.parametrize(
    "value",
    [
        {"input_tokens": 1, "output_tokens": 2},
        {"input_tokens": 1, "output_tokens": 2, "total_tokens": 4},
        {
            "input_tokens": 1,
            "output_tokens": 2,
            "total_tokens": 3,
            "input_tokens_details": {},
        },
    ],
)
def test_usage_from_response_rejects_missing_or_inconsistent_actual_fields(value):
    with pytest.raises(ChatGPTOAuthProtocolError):
        _usage_from_response(value)


def test_usage_from_response_preserves_null_token_details():
    usage = _usage_from_response(
        {
            "input_tokens": 1,
            "output_tokens": 2,
            "total_tokens": 3,
            "input_tokens_details": None,
        }
    )

    assert usage is not None
    assert usage.cached_tokens is None
    assert usage.cache_write_tokens is None


# ---------------------------------------------------------------------------
# _split_instructions_and_input
# ---------------------------------------------------------------------------


def test_split_instructions_system_becomes_instructions():
    messages = [
        Message(role=MessageRole.SYSTEM, content="You are helpful."),
        Message(role=MessageRole.USER, content="Hello"),
    ]
    instructions, input_items = _split_instructions_and_input(messages)
    assert instructions == "You are helpful."
    assert any(item.get("role") == "user" for item in input_items)


def test_split_instructions_multiple_system_joined():
    messages = [
        Message(role=MessageRole.SYSTEM, content="Part one."),
        Message(role=MessageRole.SYSTEM, content="Part two."),
        Message(role=MessageRole.USER, content="Hi"),
    ]
    instructions, _ = _split_instructions_and_input(messages)
    assert instructions == "Part one.\n\nPart two."


def test_split_instructions_keeps_only_leading_system_prefix_unless_combining_all():
    messages = [
        Message(role=MessageRole.SYSTEM, content="S0"),
        Message(role=MessageRole.SYSTEM, content="S1"),
        Message(role=MessageRole.USER, content="U0"),
        Message(role=MessageRole.ASSISTANT, content="A0"),
        Message(role=MessageRole.SYSTEM, content="S2"),
        Message(role=MessageRole.SYSTEM, content="S3"),
        Message(role=MessageRole.USER, content="U1"),
    ]
    chat_instructions, chat_items = _split_instructions_and_input(
        messages,
        preserve_system_positions=True,
    )
    compact_instructions, compact_items = _split_instructions_and_input(messages)
    assert chat_instructions == "S0\n\nS1"
    assert [
        (item["role"], item["content"][0]["text"])
        for item in chat_items
    ] == [
        ("user", "U0"),
        ("assistant", "A0"),
        ("developer", "S2"),
        ("developer", "S3"),
        ("user", "U1"),
    ]
    assert compact_instructions == "S0\n\nS1\n\nS2\n\nS3"
    assert [
        (item["role"], item["content"][0]["text"])
        for item in compact_items
    ] == [
        ("user", "U0"),
        ("assistant", "A0"),
        ("user", "U1"),
    ]


@pytest.mark.parametrize("with_reasoning", [False, True])
def test_responses_payload_keeps_late_system_notes_after_tool_results(with_reasoning):
    provider = ChatGPTOAuthProvider()
    messages = [
        Message(role=MessageRole.SYSTEM, content="Stable instructions."),
        Message(role=MessageRole.USER, content="Read the fixture."),
        Message(role=MessageRole.SYSTEM, content="Initial environment."),
    ]
    tools = [ToolSchema(name="Read", description="Read a file.", parameters={"type": "object"})]
    previous = None
    for turn in range(3):
        payload = provider._responses_payload(  # noqa: SLF001
            messages, model="gpt-5.5", tools=tools, responses_lite=False,
            prompt_cache_key="same-session",
        )
        assert payload["instructions"] == "Stable instructions."
        assert payload["input"][-1]["role"] == "developer"
        if previous is not None:
            assert payload["input"][:len(previous["input"])] == previous["input"]
            assert payload["tools"] == previous["tools"]
            assert payload["prompt_cache_key"] == previous["prompt_cache_key"]
        if with_reasoning:
            assert sum(item.get("type") == "reasoning" for item in payload["input"]) == turn
        previous = payload
        messages.extend([
            Message(role=MessageRole.ASSISTANT, content="", tool_calls=(
                ToolCall(id=f"call_{turn}", name="Read", arguments='{"path":"fixture"}'),
            ), reasoning_items=(
                {"type": "reasoning", "encrypted_content": f"opaque_{turn}", "summary": []},
            ) if with_reasoning else ()),
            Message(role=MessageRole.TOOL, content=f"Fixture result {turn}.", tool_call_id=f"call_{turn}"),
            Message(role=MessageRole.SYSTEM, content=f"Budget remaining: {1000 - turn}."),
        ])


@pytest.mark.parametrize("responses_lite", [False, True])
def test_responses_payload_accepts_user_input_without_system_instructions(responses_lite):
    provider = ChatGPTOAuthProvider()

    payload = provider._responses_payload(  # noqa: SLF001
        [Message(role=MessageRole.USER, content="Hello")],
        model="gpt-5.6-sol",
        responses_lite=responses_lite,
    )

    assert "instructions" not in payload
    assert any(item.get("role") == "user" for item in payload["input"])


def test_split_instructions_compaction_marker_goes_to_input():
    compacted_content = (
        REMOTE_COMPACTION_MARKER
        + "\n"
        + json.dumps(
            [
                {"type": "message", "role": "assistant", "content": []},
            ]
        )
    )
    messages = [
        Message(role=MessageRole.SYSTEM, content="System prompt."),
        Message(role=MessageRole.SYSTEM, content=compacted_content),
        Message(role=MessageRole.USER, content="Hi"),
    ]
    instructions, input_items = _split_instructions_and_input(messages)
    assert instructions == "System prompt."
    assert len(input_items) >= 2


# ---------------------------------------------------------------------------
# _messages_to_response_items
# ---------------------------------------------------------------------------


def test_messages_to_response_items_user():
    messages = [Message(role=MessageRole.USER, content="Hello")]
    items = _messages_to_response_items(messages)
    assert items[0]["role"] == "user"
    assert items[0]["type"] == "message"


def test_messages_to_response_items_assistant():
    messages = [Message(role=MessageRole.ASSISTANT, content="Hi")]
    items = _messages_to_response_items(messages)
    assert items[0]["role"] == "assistant"


def test_messages_to_response_items_tool():
    messages = [Message(role=MessageRole.TOOL, content="result", tool_call_id="tc-1", name="fn")]
    items = _messages_to_response_items(messages)
    assert items[0]["type"] == "function_call_output"
    assert items[0]["output"] == "result"
    assert items[0]["call_id"] == "tc-1"


def test_messages_to_response_items_assistant_with_tool_calls():
    tc = ToolCall(id="tid", name="search", arguments='{"q":"test"}')
    messages = [Message(role=MessageRole.ASSISTANT, content="", tool_calls=(tc,))]
    items = _messages_to_response_items(messages)
    assert any(i["type"] == "function_call" and i["name"] == "search" for i in items)


def test_messages_to_response_items_compacted():
    inner = [{"type": "message", "role": "user", "content": []}]
    compacted_content = REMOTE_COMPACTION_MARKER + "\n" + json.dumps(inner)
    messages = [Message(role=MessageRole.SYSTEM, content=compacted_content)]
    items = _messages_to_response_items(messages)
    assert items == inner


def test_compacted_history_filter_matches_installed_replacement_history():
    real_user = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "continue from here"}],
    }
    assistant = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "checkpoint"}],
    }
    retained = [
        real_user,
        assistant,
        {"type": "agent_message", "author": "/root", "recipient": "/root/worker", "content": []},
        {"type": "compaction", "encrypted_content": "current"},
        {"type": "compaction_summary", "encrypted_content": "legacy"},
        {"type": "context_compaction", "encrypted_content": "context"},
    ]
    dropped = [
        {
            "type": "message",
            "role": "developer",
            "content": [{"type": "input_text", "text": "stale instructions"}],
        },
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "<environment_context>stale</environment_context>"}],
        },
        {"type": "additional_tools", "role": "developer", "tools": []},
        {"type": "reasoning", "summary": []},
        {"type": "function_call", "call_id": "call-1", "name": "lookup", "arguments": "{}"},
    ]

    assert _filter_compacted_history_items([*dropped, *retained]) == retained


def test_compacted_history_context_wrappers_require_complete_canonical_shape():
    uppercase_context = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "<ENVIRONMENT_CONTEXT>stale</ENVIRONMENT_CONTEXT>"}],
    }
    dynamic_context = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "<external_design>stale</external_design>"}],
    }
    malformed_opening = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "<environment_context>not a complete wrapper"}],
    }
    user_discussion = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "Why does <environment_context> exist?"}],
    }
    hook_prompt = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": '<hook_prompt hook_run_id="run-1">retry</hook_prompt>'}],
    }
    hook_with_image = {
        "type": "message",
        "role": "user",
        "content": [
            {"type": "input_text", "text": '<hook_prompt hook_run_id="run-1">retry</hook_prompt>'},
            {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
        ],
    }

    assert _filter_compacted_history_items(
        [
            uppercase_context,
            dynamic_context,
            malformed_opening,
            user_discussion,
            hook_prompt,
            hook_with_image,
        ]
    ) == [malformed_opening, user_discussion, hook_prompt]


def test_compaction_marker_replay_revalidates_installed_history():
    kept = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "checkpoint"}],
    }
    crafted = [
        {"type": "message", "role": "developer", "content": []},
        {"type": "reasoning", "summary": []},
        kept,
    ]
    marker = REMOTE_COMPACTION_MARKER + "\n" + json.dumps(crafted)

    assert _messages_to_response_items([Message(role=MessageRole.SYSTEM, content=marker)]) == [kept]


def test_compaction_marker_rejects_non_object_items():
    marker = (
        REMOTE_COMPACTION_MARKER
        + "\n"
        + json.dumps(
            [
                {"type": "agent_message", "author": "/root", "recipient": "/worker", "content": []},
                "invalid",
            ]
        )
    )

    with pytest.raises(ChatGPTOAuthError) as caught:
        _messages_to_response_items([Message(role=MessageRole.SYSTEM, content=marker)])
    assert "marker item 1 must be an object" in str(caught.value)


@pytest.mark.parametrize(
    "malformed",
    [
        {"type": "additional_tools", "role": "user", "tools": []},
        {"type": "additional_tools", "role": "developer", "tools": [42]},
        {"type": "reasoning", "summary": "bad"},
        {"type": "function_call", "call_id": "call-1", "name": "lookup", "arguments": 42},
        {"type": "future_item"},
        {"type": "message", "role": "system", "content": []},
    ],
)
def test_compacted_history_validates_dropped_items_and_source_error_classification(malformed):
    with pytest.raises(ChatGPTOAuthProtocolError):
        _filter_compacted_history_items([malformed], source="output")

    marker = REMOTE_COMPACTION_MARKER + "\n" + json.dumps([malformed])
    with pytest.raises(ChatGPTOAuthInvalidRequestError):
        _messages_to_response_items([Message(role=MessageRole.SYSTEM, content=marker)])


def test_compacted_history_validates_common_response_item_fields_for_all_accepted_variants():
    valid = [
        {
            "type": "message",
            "id": "",
            "role": "assistant",
            "content": [],
            "phase": "commentary",
            "internal_chat_message_metadata_passthrough": {
                "turn_id": None,
                "create_time": 1.5,
                "content_item_kinds": "default-on-error",
            },
            "future": True,
        },
        {
            "type": "agent_message",
            "id": None,
            "author": "agent",
            "recipient": "parent",
            "content": [],
        },
        {"type": "compaction", "id": "", "encrypted_content": "opaque"},
        {"type": "context_compaction", "id": None},
    ]
    assert _filter_compacted_history_items(valid) == valid

    malformed = [
        {"type": "message", "role": "assistant", "content": [], "phase": "future"},
        {"type": "agent_message", "id": 42, "author": "agent", "recipient": "parent", "content": []},
        {"type": "additional_tools", "role": "developer", "tools": [], "id": 42},
        {"type": "compaction", "encrypted_content": "opaque", "id": 42},
        {"type": "context_compaction", "internal_chat_message_metadata_passthrough": "bad"},
    ]
    for item in malformed:
        with pytest.raises(ChatGPTOAuthProtocolError):
            _filter_compacted_history_items([item], source="output")
        marker = REMOTE_COMPACTION_MARKER + "\n" + json.dumps([item])
        with pytest.raises(ChatGPTOAuthInvalidRequestError):
            _messages_to_response_items([Message(role=MessageRole.SYSTEM, content=marker)])


def test_compaction_marker_rejects_invalid_json():
    marker = REMOTE_COMPACTION_MARKER + "\nnot-json"

    with pytest.raises(ChatGPTOAuthError) as caught:
        _messages_to_response_items([Message(role=MessageRole.SYSTEM, content=marker)])
    assert "marker contains invalid JSON" in str(caught.value)


@pytest.mark.parametrize(
    "malformed",
    [
        {"role": "assistant", "content": []},
        {"type": "message", "role": "assistant"},
        {"type": "message", "role": "assistant", "content": "text"},
        {"type": "message", "role": "assistant", "content": ["text"]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text"}]},
    ],
)
def test_compacted_history_rejects_malformed_message_items(malformed):
    with pytest.raises(ChatGPTOAuthError) as caught:
        _filter_compacted_history_items([malformed])
    diagnostic = str(caught.value)
    assert (
        "remote compact output item 0" in diagnostic
        or "remote compact output message item 0" in diagnostic
    )


@pytest.mark.parametrize(
    "malformed",
    [
        {"type": "agent_message", "author": "/root", "content": []},
        {"type": "agent_message", "author": "/root", "recipient": "/worker", "content": [42]},
        {
            "type": "agent_message",
            "author": "/root",
            "recipient": "/worker",
            "content": [{"type": "encrypted_content", "encrypted_content": 42}],
        },
        {"type": "compaction"},
        {"type": "compaction_summary", "encrypted_content": None},
        {"type": "context_compaction", "encrypted_content": 42},
    ],
)
def test_compacted_history_rejects_malformed_retained_variants(malformed):
    with pytest.raises(ChatGPTOAuthError):
        _filter_compacted_history_items([malformed])


@pytest.mark.parametrize("detail", ["auto", "low", "high", "original", None])
def test_compacted_history_accepts_supported_image_detail(detail):
    image = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": detail}],
    }

    assert _filter_compacted_history_items([image]) == [image]


def test_responses_lite_treats_null_retained_image_detail_as_absent():
    image = {
        "type": "message",
        "role": "user",
        "content": [
            {
                "type": "input_image",
                "image_url": "data:image/png;base64,AAAA",
                "detail": None,
            }
        ],
    }
    marker = REMOTE_COMPACTION_MARKER + "\n" + json.dumps([image])

    payload = ChatGPTOAuthProvider()._responses_payload(  # noqa: SLF001
        [
            Message(role=MessageRole.SYSTEM, content="You are helpful."),
            Message(role=MessageRole.SYSTEM, content=marker),
        ],
        model="gpt-5.6-sol",
        responses_lite=True,
    )

    assert image in payload["input"]


def test_compacted_history_rejects_invalid_image_detail():
    image = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "full"}],
    }

    with pytest.raises(ChatGPTOAuthError) as caught:
        _filter_compacted_history_items([image])
    assert "content part 0 is invalid" in str(caught.value)


# ---------------------------------------------------------------------------
# _message_item
# ---------------------------------------------------------------------------


def test_message_item_assistant_type():
    item = _message_item("assistant", "hello")
    assert item["role"] == "assistant"
    assert item["content"][0]["type"] == "output_text"
    assert item["content"][0]["text"] == "hello"


def test_message_item_user_type():
    item = _message_item("user", "question")
    assert item["role"] == "user"
    assert item["content"][0]["type"] == "input_text"


def test_message_item_empty_content():
    item = _message_item("user", "")
    assert item["content"][0]["text"] == ""


# ---------------------------------------------------------------------------
# _tool_schema_to_response_dict
# ---------------------------------------------------------------------------


def test_tool_schema_to_response_dict():
    tool = ToolSchema(name="search", description="Search the web", parameters={"type": "object"})
    d = _tool_schema_to_response_dict(tool)
    assert d["type"] == "function"
    assert d["name"] == "search"
    assert d["description"] == "Search the web"
    assert d["parameters"] == {"type": "object"}
    assert d["strict"] is False


def test_tool_schema_to_response_dict_preserves_strict_and_omits_missing_description():
    tool = ToolSchema(
        name="search",
        description=None,
        parameters={"type": "object"},
        strict=True,
    )

    assert _tool_schema_to_response_dict(tool) == {
        "type": "function",
        "name": "search",
        "parameters": {"type": "object"},
        "strict": True,
    }


def test_tool_schema_to_response_dict_web_search():
    tool = ToolSchema(
        name="web_search",
        description="Web search",
        parameters={
            "__codex_as_api_tool_type": "web_search",
            "openai_tool": {
                "type": "web_search",
                "external_web_access": True,
                "filters": {"allowed_domains": ["example.com"]},
            },
        },
    )
    assert _tool_schema_to_response_dict(tool) == {
        "type": "web_search",
        "external_web_access": True,
        "filters": {"allowed_domains": ["example.com"]},
    }


def test_web_search_event_skips_sources_without_a_usable_url():
    result = _web_search_event_from_response_item(
        {
            "type": "web_search_call",
            "id": "ws_urlless",
            "action": {
                "type": "search",
                "query": "weather",
                "sources": [
                    {"title": "Built-in weather data"},
                    {"url": ""},
                    {"url": None},
                    {"url": "https://example.com", "title": "Example"},
                ],
            },
        }
    )
    assert result is not None
    assert result["content"] == [
        {"type": "web_search_result", "url": "https://example.com", "title": "Example"},
    ]


@pytest.mark.parametrize("bad_url", [123, True, {}, ["https://example.com"]])
def test_web_search_event_rejects_non_string_source_url(bad_url):
    with pytest.raises(ChatGPTOAuthProtocolError):
        _web_search_event_from_response_item(
            {
                "type": "web_search_call",
                "id": "ws_bad_url",
                "action": {
                    "type": "search",
                    "query": "weather",
                    "sources": [{"url": bad_url}],
                },
            }
        )


def test_web_search_event_from_response_item_action_sources():
    result = _web_search_event_from_response_item(
        {
            "type": "web_search_call",
            "id": "ws_1",
            "action": {
                "type": "search",
                "query": "hello",
                "sources": [
                    {"url": "https://example.com", "title": "Example", "page_age": "today"},
                    {"url": "https://example.com", "title": "", "page_age": ""},
                    {"url": "https://other.example"},
                ],
            },
        }
    )
    assert result is not None
    assert result["id"] == "ws_1"
    assert result["input"] == {"query": "hello"}
    assert result["content"] == [
        {
            "type": "web_search_result",
            "url": "https://example.com",
            "title": "Example",
            "page_age": "today",
        },
        {
            "type": "web_search_result",
            "url": "https://example.com",
            "title": "",
            "page_age": "",
        },
        {
            "type": "web_search_result",
            "url": "https://other.example",
        },
    ]


@pytest.mark.parametrize(
    "item",
    [
        {"type": "web_search_call", "id": 1, "action": {"type": "search", "query": "q", "sources": []}},
        {"type": "web_search_call", "action": {"type": "search", "query": "q", "sources": []}},
        {"type": "web_search_call", "id": None, "action": {"type": "search", "query": "q", "sources": []}},
        {"type": "web_search_call", "id": "ws_1", "action": {"type": "search", "query": "q"}},
        {"type": "web_search_call", "id": "ws_1", "action": {"query": "q", "sources": []}},
        {
            "type": "web_search_call",
            "id": "ws_1",
            "action": {"type": "search", "query": "q", "queries": "bad", "sources": []},
        },
        {
            "type": "web_search_call",
            "id": "ws_1",
            "action": {"type": "search", "query": "a", "queries": ["b"], "sources": []},
        },
        {"type": "web_search_call", "id": "ws_1", "action": {"type": "search", "sources": []}},
        {"type": "web_search_call", "id": "ws_1", "action": {"type": "search", "queries": [], "sources": []}},
        {
            "type": "web_search_call",
            "id": "ws_1",
            "action": {"type": "open_page", "url": 123},
        },
        {
            "type": "web_search_call",
            "id": "ws_1",
            "action": {"type": "open_page", "url": "https://example.test", "sources": "bad"},
        },
        {
            "type": "web_search_call",
            "id": "ws_1",
            "action": {"type": "find_in_page", "pattern": 123},
        },
        {
            "type": "web_search_call",
            "id": "ws_1",
            "action": {"type": "find_in_page", "pattern": "needle", "url": 123},
        },
        {"type": "web_search_call", "id": "ws_1", "action": {"type": "future", "sources": []}},
        {
            "type": "web_search_call",
            "id": "ws_1",
            "action": {"type": "search", "query": "q", "sources": [{"url": "https://a.test", "title": 1}]},
        },
        {
            "type": "web_search_call",
            "id": "ws_1",
            "action": {"type": "search", "query": "q", "sources": [{"url": "https://a.test", "page_age": 1}]},
        },
    ],
)
def test_web_search_event_rejects_fallback_or_malformed_fields(item):
    with pytest.raises(ChatGPTOAuthProtocolError):
        _web_search_event_from_response_item(item)


@pytest.mark.parametrize(
    ("action", "expected_query", "expected_content"),
    [
        (
            {"type": "open_page", "url": "https://example.test"},
            "open_page: https://example.test",
            [],
        ),
        (
            {"type": "open_page", "url": None, "sources": None},
            "open_page",
            [],
        ),
        (
            {
                "type": "open_page",
                "url": "   ",
                "sources": [{"url": "https://example.test", "title": "Example"}],
            },
            "open_page",
            [{"type": "web_search_result", "url": "https://example.test", "title": "Example"}],
        ),
        (
            {"type": "find_in_page", "pattern": "needle", "url": "https://example.test"},
            "find_in_page: needle (https://example.test)",
            [],
        ),
        (
            {"type": "find_in_page", "pattern": "needle", "url": None, "sources": None},
            "find_in_page: needle",
            [],
        ),
        (
            {"type": "find_in_page", "url": "https://example.test"},
            "find_in_page: https://example.test",
            [],
        ),
        (
            {"type": "find_in_page", "pattern": "", "url": "   "},
            "find_in_page",
            [],
        ),
        (
            {
                "type": "find_in_page",
                "pattern": "needle",
                "sources": [{"url": "https://example.test", "page_age": "1d"}],
            },
            "find_in_page: needle",
            [{"type": "web_search_result", "url": "https://example.test", "page_age": "1d"}],
        ),
    ],
)
def test_web_search_event_projects_open_page_and_find_in_page_actions(
    action,
    expected_query,
    expected_content,
):
    event = _web_search_event_from_response_item(
        {"type": "web_search_call", "id": "ws_page_1", "action": action}
    )
    assert event == {
        "type": "web_search_call",
        "id": "ws_page_1",
        "input": {"query": expected_query},
        "content": expected_content,
    }


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ({"query": "direct", "queries": None, "sources": []}, "direct"),
        ({"query": None, "queries": ["fallback"], "sources": []}, "fallback"),
        ({"query": None, "queries": ["a", "b"], "sources": []}, "a | b"),
        ({"query": "", "sources": []}, ""),
        ({"query": "same", "queries": ["same"], "sources": []}, "same"),
    ],
)
def test_web_search_event_treats_nullable_query_fields_as_omitted(action, expected):
    event = _web_search_event_from_response_item(
        {"type": "web_search_call", "id": "ws_1", "action": {"type": "search", **action}}
    )
    assert event is not None
    assert event["input"] == {"query": expected}


def test_web_search_event_preserves_empty_string_id():
    event = _web_search_event_from_response_item(
        {"type": "web_search_call", "id": "", "action": {"type": "search", "query": "q", "sources": []}}
    )
    assert event is not None
    assert event["id"] == ""


# ---------------------------------------------------------------------------
# _validate_image_content_items
# ---------------------------------------------------------------------------


def test_validate_image_content_items_valid():
    images = [{"image_url": "data:image/png;base64,abc123"}]
    items = _validate_image_content_items(images)
    assert items[0]["type"] == "input_image"
    assert items[0]["image_url"] == "data:image/png;base64,abc123"


def test_validate_image_content_items_non_dict_raises():
    with pytest.raises(ChatGPTOAuthError) as caught:
        _validate_image_content_items(["not a dict"])
    assert "must be an object" in str(caught.value)


def test_validate_image_content_items_missing_url_raises():
    with pytest.raises(ChatGPTOAuthError) as caught:
        _validate_image_content_items([{"other": "field"}])
    assert "requires image_url" in str(caught.value)


def test_validate_image_content_items_non_data_url_raises():
    with pytest.raises(ChatGPTOAuthError) as caught:
        _validate_image_content_items([{"image_url": "https://example.com/img.png"}])
    assert "data:image" in str(caught.value)


def test_validate_image_content_items_rejects_unknown_fields():
    with pytest.raises(ChatGPTOAuthError) as caught:
        _validate_image_content_items(
            [
                {
                    "image_url": "data:image/png;base64,abc123",
                    "future": True,
                }
            ]
        )
    assert "unsupported fields" in str(caught.value)


def test_validate_image_content_items_empty_list():
    assert _validate_image_content_items([]) == []


# ---------------------------------------------------------------------------
# _image_generation_from_item
# ---------------------------------------------------------------------------


def test_image_generation_from_item_correct_type():
    item = {
        "type": "image_generation_call",
        "id": "img-1",
        "status": "completed",
        "result": "data:image/png;base64,ABC",
        "revised_prompt": "a cat",
    }
    result = _image_generation_from_item(item)
    assert result is not None
    assert result["id"] == "img-1"
    assert result["status"] == "completed"
    assert result["result"] == "data:image/png;base64,ABC"
    assert result["revised_prompt"] == "a cat"


@pytest.mark.parametrize(
    "optional_value", [pytest.param({}, id="missing"), pytest.param({"id": None, "revised_prompt": None}, id="null")]
)
def test_image_generation_from_item_omits_absent_optional_fields(optional_value):
    result = _image_generation_from_item(
        {
            "type": "image_generation_call",
            "status": "completed",
            "result": "data:image/png;base64,ABC",
            **optional_value,
        }
    )

    assert result == {
        "status": "completed",
        "result": "data:image/png;base64,ABC",
    }


@pytest.mark.parametrize("item_id", [123, False])
def test_image_generation_from_item_rejects_invalid_present_id(item_id):
    with pytest.raises(ChatGPTOAuthError) as caught:
        _image_generation_from_item(
            {
                "type": "image_generation_call",
                "id": item_id,
                "status": "completed",
                "result": "data:image/png;base64,ABC",
            }
        )
    assert "id must be a string or null" in str(caught.value)


def test_image_generation_from_item_rejects_non_string_revised_prompt():
    with pytest.raises(ChatGPTOAuthError) as caught:
        _image_generation_from_item(
            {
                "type": "image_generation_call",
                "status": "completed",
                "result": "data:image/png;base64,ABC",
                "revised_prompt": 123,
            }
        )
    assert "revised_prompt must be a string or null" in str(caught.value)


def test_image_generation_from_item_wrong_type_returns_none():
    item = {"type": "message", "content": "hi"}
    assert _image_generation_from_item(item) is None


def test_image_generation_from_item_preserves_empty_plain_string_fields():
    item = {"type": "image_generation_call", "id": "", "status": "", "result": ""}
    assert _image_generation_from_item(item) == {"id": "", "status": "", "result": ""}


def test_image_generation_from_item_none_result_raises():
    item = {"type": "image_generation_call", "id": "img-3", "status": "", "result": None}
    with pytest.raises(ChatGPTOAuthError) as caught:
        _image_generation_from_item(item)
    assert "string result" in str(caught.value)


# ---------------------------------------------------------------------------
# _decode_sse_block
# ---------------------------------------------------------------------------


def test_decode_sse_block_valid_json():
    lines = ['data: {"type": "ping"}']
    event = _decode_sse_block(lines)
    assert event == {"type": "ping"}


def test_decode_sse_block_done_returns_none():
    lines = ["data: [DONE]"]
    assert _decode_sse_block(lines) is None


def test_decode_sse_block_no_data_lines_returns_none():
    lines = ["event: ping", "id: 1"]
    assert _decode_sse_block(lines) is None


def test_decode_sse_block_invalid_json_raises():
    lines = ["data: {invalid json"]
    with pytest.raises(ChatGPTOAuthError) as caught:
        _decode_sse_block(lines)
    assert "must contain valid JSON" in str(caught.value)


@pytest.mark.parametrize("value", ["NaN", "1e400", '"\\ud800"'])
def test_decode_sse_block_rejects_nonstandard_json_values(value):
    with pytest.raises(ChatGPTOAuthProtocolError) as caught:
        _decode_sse_block([f'data: {{"type":"ping","value":{value}}}'])
    assert "must contain valid JSON" in str(caught.value)


@pytest.mark.parametrize("value", ["[]", '"event"', "42", "null"])
def test_decode_sse_block_rejects_non_object_json(value):
    with pytest.raises(ChatGPTOAuthError) as caught:
        _decode_sse_block([f"data: {value}"])
    assert "SSE event JSON must be an object" in str(caught.value)


def test_decode_sse_block_strips_data_prefix():
    lines = ['data:   {"k": "v"}']
    event = _decode_sse_block(lines)
    assert event == {"k": "v"}


def test_upstream_protocol_diagnostics_do_not_reflect_unknown_values():
    secret = "access-token-sentinel"
    invocations = [
        lambda: _decode_sse_block([f"data: {secret}"]),
        lambda: _validate_response_event(
            {
                "type": "response.output_item.done",
                "item": {"type": secret},
            }
        ),
        lambda: _validate_response_event(
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": secret, "text": "ignored"}],
                },
            }
        ),
        lambda: _text_from_response_items([{"type": secret}]),
    ]
    for invoke in invocations:
        with pytest.raises(ChatGPTOAuthError) as caught:
            invoke()
        assert secret not in str(caught.value)


def test_chat_stream_and_chat_collect_reasoning_items_without_duplicating_fallback_deltas(
    monkeypatch,
):
    provider = ChatGPTOAuthProvider()

    def sse_events(_path, _payload, extra_headers=None):  # noqa: ANN001
        del extra_headers
        yield {
            "type": "response.output_item.added",
            "item": {"type": "reasoning", "id": "rs_1", "summary": []},
        }
        yield {
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_1",
            "summary_index": 0,
            "delta": "Streamed step.",
        }
        yield {
            "type": "response.output_item.done",
            "item": {
                "type": "reasoning",
                "id": "rs_1",
                "status": "completed",
                "encrypted_content": "enc_1",
                "summary": [{"type": "summary_text", "text": "Streamed step."}],
            },
        }
        yield {
            "type": "response.output_item.done",
            "item": {
                "type": "reasoning",
                "id": "rs_2",
                "encrypted_content": "enc_2",
                "summary": [{"type": "summary_text", "text": "Fallback step."}],
            },
        }
        yield {
            "type": "response.output_item.done",
            "item": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Final answer"}],
            },
        }
        yield {
            "type": "response.completed",
            "response": {"id": "resp-reasoning-items", "usage": _provider_usage()},
        }

    monkeypatch.setattr(provider, "_post_sse", sse_events)

    stream_events = list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))
    assert [event["type"] for event in stream_events] == [
        "reasoning_delta",
        "reasoning_item",
        "reasoning_delta",
        "reasoning_item",
        "content",
        "finish",
    ]
    assert stream_events[0] == {
        "type": "reasoning_delta",
        "text": "Streamed step.",
        "summary_index": 0,
        "item_id": "rs_1",
    }
    assert stream_events[1] == {
        "type": "reasoning_item",
        "model": "gpt-5.6-sol",
        "item": {
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "enc_1",
            "summary": [{"type": "summary_text", "text": "Streamed step."}],
        },
    }
    assert stream_events[2] == {
        "type": "reasoning_delta",
        "text": "Fallback step.",
        "item_id": "rs_2",
    }
    assert stream_events[3] == {
        "type": "reasoning_item",
        "model": "gpt-5.6-sol",
        "item": {
            "type": "reasoning",
            "id": "rs_2",
            "encrypted_content": "enc_2",
            "summary": [{"type": "summary_text", "text": "Fallback step."}],
        },
    }

    response = provider.chat(_provider_messages(), model="gpt-5.6-sol")
    assert response.content == "Final answer"
    assert response.reasoning_content == "Streamed step.Fallback step."
    assert response.reasoning_items == (
        {
            "model": "gpt-5.6-sol",
            "item": {
                "type": "reasoning",
                "id": "rs_1",
                "encrypted_content": "enc_1",
                "summary": [{"type": "summary_text", "text": "Streamed step."}],
            },
        },
        {
            "model": "gpt-5.6-sol",
            "item": {
                "type": "reasoning",
                "id": "rs_2",
                "encrypted_content": "enc_2",
                "summary": [{"type": "summary_text", "text": "Fallback step."}],
            },
        },
    )


def test_messages_to_response_items_and_responses_payload_replay_same_model_reasoning_items():
    provider = ChatGPTOAuthProvider()
    messages = [
        Message(role=MessageRole.SYSTEM, content="You are helpful."),
        Message(role=MessageRole.USER, content="Find the weather."),
        Message(
            role=MessageRole.ASSISTANT,
            content="Checking weather.",
            reasoning_items=(
                {
                    "v": 1,
                    "model": "gpt-5.6-sol",
                    "item": {
                        "type": "reasoning",
                        "id": "rs_match",
                        "encrypted_content": "enc_match",
                        "summary": [{"type": "summary_text", "text": "Need weather tool"}],
                    },
                },
                {
                    "v": 1,
                    "model": "gpt-5.7-other",
                    "item": {
                        "type": "reasoning",
                        "id": "rs_mismatch",
                        "encrypted_content": "enc_mismatch",
                        "summary": [],
                    },
                },
            ),
            tool_calls=(ToolCall(id="call_1", name="weather", arguments='{"city":"Seoul"}'),),
        ),
        Message(
            role=MessageRole.TOOL,
            content='{"temp_c":18}',
            tool_call_id="call_1",
            name="weather",
        ),
        Message(role=MessageRole.USER, content="Summarize it."),
    ]

    payload = provider._responses_payload(  # noqa: SLF001
        messages,
        model="gpt-5.6-sol",
        responses_lite=False,
    )
    assert payload["store"] is False
    assert "previous_response_id" not in payload
    assert [item["type"] for item in payload["input"]] == [
        "message",
        "reasoning",
        "message",
        "function_call",
        "function_call_output",
        "message",
    ]
    assert payload["input"][1] == {
        "type": "reasoning",
        "id": "rs_match",
        "encrypted_content": "enc_match",
        "summary": [{"type": "summary_text", "text": "Need weather tool"}],
    }
    assert payload["input"][2] == {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Checking weather."}],
    }
    assert payload["input"][3] == {
        "type": "function_call",
        "call_id": "call_1",
        "name": "weather",
        "arguments": '{"city":"Seoul"}',
    }


def test_provider_injects_dynamic_npm_version_across_catalog_responses_and_401_retry(
    auth_json_factory,
    model_catalog_document,
    monkeypatch,
):
    from codex_as_api.codex_version import CodexVersionResolver

    monkeypatch.setattr(ChatGPTOAuthProvider, "get_model_catalog", _ORIGINAL_GET_MODEL_CATALOG)
    current_npm_version = "0.175.2"
    resolver = CodexVersionResolver(
        fetch=lambda _url, _timeout: json.dumps(
            {"name": "@openai/codex", "version": current_npm_version}
        ).encode("utf-8"),
        ttl_seconds=3600.0,
    )
    auth_path = str(auth_json_factory())
    provider = ChatGPTOAuthProvider(
        auth_json_path=auth_path,
        base_url="https://example.test/codex",
        version_resolver=resolver,
    )

    observed_requests: list[tuple[str, dict[str, str]]] = []
    attempt = 0

    def fake_urlopen(request, timeout=None):  # noqa: ANN001
        nonlocal attempt, current_npm_version
        del timeout
        headers = {key.lower(): value for key, value in request.header_items()}
        observed_requests.append((request.full_url, headers))
        if "/models?" in request.full_url:
            attempt += 1
            if attempt == 1:
                current_npm_version = "0.176.0"
                resolver.reset()
                raise _unread_unauthorized(_UnreadUnauthorizedBody())
            body = json.dumps(model_catalog_document).encode("utf-8")
            return _BufferedUpstreamResponse(body, {"ETag": '"etag-dyn"'})
        raise AssertionError(f"unexpected URL {request.full_url}")

    monkeypatch.setattr(provider_module, "_urlopen_no_redirect", fake_urlopen)
    monkeypatch.setattr(provider_module, "refresh_after_unauthorized", lambda state: state)

    snapshot = provider.get_model_catalog()
    assert snapshot.key == ("acc-123", "https://example.test/codex", "0.175.2")
    assert len(observed_requests) == 2
    for full_url, headers in observed_requests:
        assert full_url == "https://example.test/codex/models?client_version=0.175.2"
        assert headers["user-agent"].startswith("codex_cli_rs/0.175.2 (")
        assert headers["user-agent"].endswith(f") codex-as-api/{__version__}")


def test_provider_cold_version_resolver_failure_raises_typed_503(auth_json_factory, monkeypatch):
    from codex_as_api.codex_version import (
        ChatGPTOAuthCodexVersionUnavailableError,
        CodexVersionResolver,
    )

    monkeypatch.setattr(ChatGPTOAuthProvider, "get_model_catalog", _ORIGINAL_GET_MODEL_CATALOG)

    def failing_fetch(_url: str, _timeout: float) -> bytes:
        raise OSError("unavailable")

    resolver = CodexVersionResolver(
        fetch=failing_fetch,
        retry_backoff_seconds=0.1,
    )
    provider = ChatGPTOAuthProvider(
        auth_json_path=str(auth_json_factory()),
        base_url="https://example.test/codex",
        version_resolver=resolver,
    )

    with pytest.raises(ChatGPTOAuthCodexVersionUnavailableError) as caught:
        provider.get_model_catalog()
    assert isinstance(caught.value, ChatGPTOAuthCatalogUnavailableError)


def test_fallback_output_item_done_reasoning_does_not_duplicate_at_response_completed(
    monkeypatch,
):
    provider = ChatGPTOAuthProvider()

    def sse_events(_path, _payload, extra_headers=None, **_kwargs):  # noqa: ANN001
        del extra_headers
        yield {
            "type": "response.output_item.done",
            "item": {
                "type": "reasoning",
                "id": "rs_done_1",
                "encrypted_content": "enc_1",
                "summary": [{"type": "summary_text", "text": "First step."}],
            },
        }
        yield {
            "type": "response.output_item.done",
            "item": {
                "type": "reasoning",
                "id": "rs_done_2",
                "encrypted_content": "enc_2",
                "summary": [{"type": "summary_text", "text": "Second step."}],
            },
        }
        yield {
            "type": "response.output_item.done",
            "item": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Answer"}],
            },
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp-done-only",
                "usage": _provider_usage(),
                "output": [
                    {
                        "type": "reasoning",
                        "id": "rs_done_1",
                        "encrypted_content": "enc_1",
                        "summary": [{"type": "summary_text", "text": "First step."}],
                    },
                    {
                        "type": "reasoning",
                        "id": "rs_done_2",
                        "encrypted_content": "enc_2",
                        "summary": [{"type": "summary_text", "text": "Second step."}],
                    },
                ],
            },
        }

    monkeypatch.setattr(provider, "_post_sse", sse_events)

    events = list(provider.chat_stream(_provider_messages(), model="gpt-5.6-sol"))
    reasoning_deltas = [event["text"] for event in events if event["type"] == "reasoning_delta"]
    assert reasoning_deltas == ["First step.", "Second step."]


def test_responses_payload_replays_all_25_compatible_model_pairs(
    monkeypatch,
    model_catalog_document,
):
    from codex_as_api.model_capabilities import parse_model_catalog
    from codex_as_api.reasoning_signature import REASONING_COMPATIBLE_MODELS

    provider = ChatGPTOAuthProvider()
    models = sorted(REASONING_COMPATIBLE_MODELS)
    assert len(models) == 8

    base_entry = deepcopy(model_catalog_document["models"][0])
    base_entry["use_responses_lite"] = False
    catalog_doc = deepcopy(model_catalog_document)
    for idx, slug in enumerate(models, start=len(catalog_doc["models"])):
        entry = deepcopy(base_entry)
        entry["slug"] = slug
        entry["display_name"] = slug
        entry["priority"] = idx
        catalog_doc["models"].append(entry)
    snapshot = parse_model_catalog(
        catalog_doc,
        key=("test-account", "https://example.test/codex", "0.164.0"),
        etag='"test-etag"',
        fetched_at=1000.0,
        expires_at=4600.0,
    )
    monkeypatch.setattr(provider, "get_model_catalog", lambda: snapshot)

    for source_model in models:
        for target_model in models:
            messages = [
                Message(role=MessageRole.USER, content="Question"),
                Message(
                    role=MessageRole.ASSISTANT,
                    content="Answer",
                    reasoning_items=(
                        {
                            "v": 1,
                            "model": source_model,
                            "item": {
                                "type": "reasoning",
                                "id": f"rs_{source_model}_{target_model}",
                                "encrypted_content": "enc_payload",
                                "summary": [{"type": "summary_text", "text": "summary"}],
                            },
                        },
                    ),
                ),
                Message(role=MessageRole.USER, content="Follow-up"),
            ]
            payload = provider._responses_payload(messages, model=target_model)  # noqa: SLF001
            assert payload["input"][1] == {
                "type": "reasoning",
                "id": f"rs_{source_model}_{target_model}",
                "encrypted_content": "enc_payload",
                "summary": [{"type": "summary_text", "text": "summary"}],
            }


def test_codex_session_headers_derive_from_cache_key_and_metadata():
    assert codex_session_headers({"prompt_cache_key": "key-1"}) == {
        "session-id": "key-1",
        "thread-id": "key-1",
        "x-client-request-id": "key-1",
    }
    assert codex_session_headers(
        {"prompt_cache_key": "key-1", "client_metadata": {"session_id": "s-1", "thread_id": "t-1"}}
    ) == {"session-id": "s-1", "thread-id": "t-1", "x-client-request-id": "t-1"}
    assert codex_session_headers({"client_metadata": {"session_id": "s-2"}}) == {
        "session-id": "s-2",
        "thread-id": "s-2",
        "x-client-request-id": "s-2",
    }
    leading = "c2e607dfefcd240c8da0eb926af358f652494d565004ab9df90b97aa0c1e0f8a"
    trailing = "d40dbf3e4a069460b5b3a13bd71a538e7e3dd92d522717d557734bbda07051fb"
    payload = {"prompt_cache_key": " key"}
    assert codex_session_headers(payload) == {
        "session-id": leading,
        "thread-id": leading,
        "x-client-request-id": leading,
    }
    assert payload["prompt_cache_key"] == " key"
    assert codex_session_headers({"client_metadata": {"session_id": "key ", "thread_id": " key"}}) == {
        "session-id": trailing,
        "thread-id": leading,
        "x-client-request-id": leading,
    }
    assert codex_session_headers({}) == {}
    assert codex_session_headers({"prompt_cache_key": "   "}) == {}


def test_provider_rejects_controls_in_session_identifiers():
    provider = ChatGPTOAuthProvider()
    invalid = {"prompt_cache_key": "a\r\nInjected: 1"}
    for options in (invalid, {"client_metadata": {"session_id": "s\0x"}}, {"client_metadata": {"thread_id": "t\x7fx"}}):
        with pytest.raises(ChatGPTOAuthInvalidRequestError, match="control characters"):
            provider.chat(_provider_messages(), model="gpt-5.5", **options)
        with pytest.raises(ChatGPTOAuthInvalidRequestError, match="control characters"):
            provider.create_response(input="test", model="gpt-5.5", **options)
    with pytest.raises(ChatGPTOAuthInvalidRequestError, match="control characters"):
        provider.compact_messages(_provider_messages(), model="gpt-5.5", **invalid)
    with pytest.raises(ChatGPTOAuthInvalidRequestError, match="control characters"):
        provider.compact_responses(input="test", model="gpt-5.5", **invalid)


def test_responses_requests_carry_codex_session_headers_only_with_a_key(monkeypatch):
    seen: list[tuple[str, dict[str, str]]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}))
            self.send_response(400)
            self.end_headers()

        def log_message(self, _format, *args):  # noqa: ANN001
            del args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        token = _test_token()
        provider = ChatGPTOAuthProvider(base_url=f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setattr(provider_module, "token_for_request", lambda _path: token)
        with pytest.raises(ChatGPTOAuthUpstreamError):
            list(provider._post_sse("/responses", {"prompt_cache_key": "cache-key-7"}))  # noqa: SLF001
        with pytest.raises(ChatGPTOAuthUpstreamError):
            provider._request_json("/responses/compact", {"prompt_cache_key": "cache-key-7"})  # noqa: SLF001
        with pytest.raises(ChatGPTOAuthUpstreamError):
            list(provider._post_sse("/responses", {}))  # noqa: SLF001
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    assert [path for path, _ in seen] == ["/responses", "/responses/compact", "/responses"]
    for _, headers in seen[:2]:
        assert headers["session-id"] == "cache-key-7"
        assert headers["thread-id"] == "cache-key-7"
        assert headers["x-client-request-id"] == "cache-key-7"
    assert "session-id" not in seen[2][1]
    assert "thread-id" not in seen[2][1]


def test_web_search_event_joins_multi_query_when_query_matches_queries():
    event = _web_search_event_from_response_item(
        {
            "type": "web_search_call",
            "id": "ws_multi",
            "action": {
                "type": "search",
                "query": "alpha",
                "queries": ["alpha", "beta"],
                "sources": [],
            },
        }
    )
    assert event is not None
    assert event["input"] == {"query": "alpha | beta"}

    with pytest.raises(ChatGPTOAuthProtocolError, match="conflicts with queries"):
        _web_search_event_from_response_item(
            {
                "type": "web_search_call",
                "id": "ws_conflict",
                "action": {
                    "type": "search",
                    "query": "gamma",
                    "queries": ["alpha", "beta"],
                    "sources": [],
                },
            }
        )


@pytest.mark.parametrize("patch", [{"id": ""}, {"summary": [{"type": [], "text": "invalid"}]}])
def test_native_reasoning_requires_valid_replay_fields(patch):
    with pytest.raises(ChatGPTOAuthInvalidRequestError):
        normalize_native_responses_input([{"type": "reasoning", "summary": [], "encrypted_content": "opaque", **patch}])


def test_normalize_native_responses_input_and_tools_parity():
    assert normalize_native_responses_input([], target_model="gpt-5.6-sol", allow_empty=True) == []
    with pytest.raises(ChatGPTOAuthInvalidRequestError):
        normalize_native_responses_input([], target_model="gpt-5.6-sol", allow_empty=False)

    normalized = normalize_native_responses_input(
        [
            {
                "type": "reasoning",
                "id": "rs_keep",
                "model": "gpt-5.6-sol",
                "encrypted_content": "enc_keep",
                "summary": [{"type": "summary_text", "text": "keep"}],
            },
            {
                "type": "reasoning",
                "id": "rs_drop",
                "model": "gpt-5.5",
                "encrypted_content": "enc_drop",
                "summary": [],
            },
        ],
        target_model="gpt-5.6-sol",
    )
    assert normalized == [
        {
            "type": "reasoning",
            "id": "rs_keep",
            "encrypted_content": "enc_keep",
            "summary": [{"type": "summary_text", "text": "keep"}],
        }
    ]
    with pytest.raises(ChatGPTOAuthInvalidRequestError, match="trimmed"):
        normalize_native_responses_input(
            [{"type": "reasoning", "id": "rs_bad", "model": " gpt-5.6-sol ", "encrypted_content": "enc"}]
        )

    assert normalize_native_responses_tools(
        [
            {
                "type": "function",
                "function": {
                    "name": "nested_fn",
                    "description": "Nested",
                    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                    "strict": True,
                },
            },
            {"type": "web_search_preview", "search_context_size": "low"},
            {"type": "web_search_preview_2025_03_11"},
        ]
    ) == [
        {
            "type": "function",
            "name": "nested_fn",
            "description": "Nested",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
            "strict": True,
        },
        {"type": "web_search", "search_context_size": "low"},
        {"type": "web_search"},
    ]

    for bad_tools in (
        [{"type": "function", "function": "bad"}],
        [{"type": "function", "name": "f", "parameters": "bad"}],
        [{"type": "function", "name": "f", "strict": "yes"}],
        [{"type": "code_interpreter"}],
    ):
        with pytest.raises(ChatGPTOAuthInvalidRequestError):
            normalize_native_responses_tools(bad_tools)


def test_native_invalid_event_fields_and_envelopes_never_commit(monkeypatch):
    provider = ChatGPTOAuthProvider()
    completed = {"type": "response.completed", "response": {"id": "rejected"}}
    invalid = [
        {"type": "response.created", "response": {}, "item_id": ""},
        {"type": "response.queued", "sequence_number": False},
        {"type": "response.queued", "sequence_number": -1},
        {"type": "response.queued", "sequence_number": 2**53},
        {"type": "response.output_text.delta", "delta": "ok", "logprobs": False},
        {"type": "response.output_text.done", "text": "ok", "logprobs": {}},
        {"type": "response.function_call_arguments.done", "name": False},
        {"type": "response.function_call_arguments.done", "name": ""},
        {"type": "response.output_item.done", "item": {"type": "reasoning", "summary": []}, "item_id": 42},
        {"type": "response.content_part.added", "part": {"type": "output_text", "text": ""}, "item_id": ""},
        {"type": "response.output_text.delta", "delta": "ok", "item_id": False},
        {"type": "response.web_search_call.completed", "item_id": ""},
        {"type": "response.output_text.delta"},
        {"type": "response.function_call_arguments.delta"},
        {"type": "response.function_call_arguments.delta", "delta": 42},
        {"type": "response.reasoning_summary_text.delta", "summary_index": 0, "delta": None},
        {"type": "response.reasoning_text.delta", "content_index": 0, "delta": False},
        {"type": "response.output_text.done"},
        {"type": "response.output_text.done", "text": None},
        {"type": "response.reasoning_text.done", "text": 42},
        {"type": "response.reasoning_summary_text.done", "summary_index": 0, "item_id": "r"},
        {"type": "response.reasoning_summary_text.done", "summary_index": 0, "item_id": " ", "text": "ok"},
        {"type": "response.function_call_arguments.done", "arguments": {}},
        {"type": "response.image_generation_call.partial_image", "partial_image_b64": []},
        {"type": "response.in_progress", "response": []},
        {"type": "response.queued", "response": False},
        {**completed, "item_id": ""},
    ]
    envelopes = [
        {"object": False}, {"object": "chat"}, {"model": 42}, {"model": ""}, {"status": None},
        {"error": {}}, {"incomplete_details": {}}, {"output_text": False},
    ]
    for space in " \t\n\r\v\f":
        envelopes.extend([{"model": space + "model"}, {"model": "model" + space}])
    for item in [
        {"type": "reasoning", "summary": [], "status": False},
        {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}", "status": False},
    ]:
        with pytest.raises(ChatGPTOAuthInvalidRequestError, match="status"):
            normalize_native_responses_input([item])
        envelopes.append({"output": [item]})
    for fields in envelopes:
        invalid.append({"type": "response.completed", "response": {"id": "rejected", **fields}})

    monkeypatch.setattr(provider, "_post_sse", lambda *_args, **_kwargs: (yield from events))
    for event in invalid:
        events = [event, completed]
        with pytest.raises(ChatGPTOAuthProtocolError):
            provider.create_response(model="gpt-5.5", input="test")
        with pytest.raises(ChatGPTOAuthInvalidRequestError, match="unknown"):
            provider.create_response(model="gpt-5.5", input=[], previous_response_id="rejected")


def test_native_optional_event_fields_and_completed_defaults(monkeypatch):
    provider = ChatGPTOAuthProvider()
    prefix = [
        {"type": "response.future_event", "item_id": False, "delta": 42},
        {"type": "response.reasoning_summary_part.added", "summary_index": 0},
        {"type": "response.queued", "response": None, "sequence_number": 0},
        {"type": "response.in_progress", "response": {}},
        {"type": "response.output_text.delta", "delta": "", "logprobs": []},
        {"type": "response.output_text.done", "text": "", "item_id": None, "logprobs": None},
        {"type": "response.reasoning_text.done", "text": ""},
        {"type": "response.function_call_arguments.delta", "delta": ""},
        {"type": "response.function_call_arguments.done", "arguments": None, "name": None},
        {"type": "response.function_call_arguments.done", "arguments": "{}", "name": "f"},
        {"type": "response.image_generation_call.partial_image", "partial_image_b64": None},
        {"type": "response.image_generation_call.partial_image", "partial_image_b64": "AQID"},
    ]

    monkeypatch.setattr(provider, "_post_sse", lambda *_args, **_kwargs: (yield from events))
    for fields, expected in [
        ({}, "gpt-5.5"),
        ({"object": None, "model": None, "error": None, "incomplete_details": None, "output_text": None}, "gpt-5.5"),
        ({"object": "response", "model": "served", "status": "completed"}, "served"),
    ]:
        events = [*prefix, {"type": "response.completed", "response": {"id": "accepted", **fields}}]
        result = provider.create_response(model="gpt-5.5", input="test")
        assert (result["object"], result["model"], result["status"]) == ("response", expected, "completed")


@pytest.mark.parametrize("chat", [False, True])
def test_reasoning_without_item_model_uses_completed_model(monkeypatch, chat):
    provider = ChatGPTOAuthProvider()
    account = provider.resolve_model("gpt-5.5")[0].account_id
    item = {"type": "reasoning", "encrypted_content": "shared", "summary": []}
    events = [
        {"type": "response.output_item.done", "item": item},
        {"type": "response.completed", "response": {"id": "served", "model": "gpt-5.4", "output": [item]}},
    ]
    monkeypatch.setattr(provider, "_post_sse", lambda *_args, **_kwargs: (yield from events))
    if chat:
        list(provider.chat_stream(_provider_messages(), model="gpt-5.5"))
    else:
        assert provider.create_response(model="gpt-5.5", input="test")["model"] == "gpt-5.4"
    assert provider._response_chains.reasoning_source(account, "shared") == "gpt-5.4"


def test_native_responses_commit_only_consistent_indexed_output(monkeypatch):
    golden = json.loads((Path(__file__).parent / "fixtures/native-responses-media.json").read_text())
    provider = ChatGPTOAuthProvider()
    output = deepcopy(golden["output"])
    output[0]["model"] = "gpt-5.5"
    done = [
        {"type": "response.output_item.done", "output_index": index, "item": item}
        for index, item in enumerate(output)
    ]
    events = [*reversed(done), {"type": "response.completed", "response": {"id": "first"}}]
    requests = []

    def stream(_path, payload, **kwargs):
        requests.append(payload)
        yield from events

    monkeypatch.setattr(provider, "_post_sse", stream)
    first = provider.create_response(model="gpt-5.5", input="first", responses_lite=False)
    assert first["output"] == output
    events[-1] = {"type": "response.completed", "response": {"id": "second", "output": output}}
    second = provider.create_response(model="gpt-5.5", input=[], previous_response_id="first", responses_lite=False)
    assert second["output"] == output
    assert requests[1]["input"][1:] == golden["output"]
    with pytest.raises(ChatGPTOAuthInvalidRequestError, match="image_generation_call"):
        provider.create_response(model="gpt-5.5", input=[], previous_response_id="first", responses_lite=True)
    events = golden["valid_stream"]
    valid = provider.create_response(model="gpt-5.5", input="test", responses_lite=False)
    assert valid["output"] == events[-1]["response"]["output"]
    assert valid["usage"] == events[-1]["response"]["usage"]
    assert valid["id"] == events[-1]["response"]["id"]
    assert "model" not in valid["output"][0]
    prefix = requests[-1]["input"]
    events = [{"type": "response.completed", "response": {"id": "replay", "output": []}}]
    for branch in ({"previous_response_id": valid["id"], "input": []}, {"input": [*prefix, *valid["output"]]}):
        provider.create_response(model="gpt-5.5", responses_lite=False, **branch)
        assert requests[-1]["input"] == [*prefix, *valid["output"][1:]]
    for events in golden["invalid_streams"]:
        with pytest.raises(ChatGPTOAuthProtocolError):
            provider.create_response(model="gpt-5.5", input="test")
        response_id = events[-1]["response"]["id"]
        expected = "unknown" if response_id == response_id.strip() else "trimmed"
        with pytest.raises(ChatGPTOAuthInvalidRequestError, match=expected):
            provider.create_response(model="gpt-5.5", input=[], previous_response_id=response_id)


def test_compact_responses_retains_all_items_and_completed_output_fallback_chains(monkeypatch):
    provider = ChatGPTOAuthProvider()
    seen_payloads: list[dict[str, object]] = []
    call_count = 0

    def fake_post_sse(_path: str, payload: dict[str, object], extra_headers=None, catalog_key=None):
        nonlocal call_count
        del extra_headers, catalog_key
        seen_payloads.append(deepcopy(payload))
        call_count += 1
        if call_count == 1:
            yield {
                "type": "response.completed",
                "response": {
                    "id": "resp_completed_only",
                    "object": "response",
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "from completed output"}],
                        }
                    ],
                },
            }
            return
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_continued",
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "continued ok"}],
                    }
                ],
            },
        }

    def fake_post_json(_path: str, payload: dict[str, object], extra_headers=None, catalog_key=None):
        del extra_headers, catalog_key
        seen_payloads.append(deepcopy(payload))
        return {
            "output": [
                {"type": "additional_tools", "role": "developer", "tools": []},
                {"type": "reasoning", "id": "rs_c1", "summary": [{"type": "summary_text", "text": "kept"}]},
                {"type": "function_call", "call_id": "call_c1", "name": "lookup", "arguments": "{}"},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]},
            ]
        }

    monkeypatch.setattr(provider, "_post_sse", fake_post_sse)
    monkeypatch.setattr(provider, "_post_json", fake_post_json)

    first = provider.create_response(model="gpt-5.5", input="Turn 1")
    assert first["id"] == "resp_completed_only"

    second = provider.create_response(
        model="gpt-5.5",
        input=[],
        previous_response_id="resp_completed_only",
    )
    assert second["id"] == "resp_continued"
    assert seen_payloads[1]["input"] == [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Turn 1"}]},
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "from completed output"}],
        },
    ]

    compacted = provider.compact_responses(
        model="gpt-5.5",
        input=[],
        previous_response_id="resp_continued",
        reasoning_summary="concise",
    )
    assert len(compacted["output"]) == 4
    assert seen_payloads[-1]["reasoning"]["summary"] == "concise"


def test_create_responses_stream_ignores_annotation_added_and_unknown_events(monkeypatch):
    provider = ChatGPTOAuthProvider()
    events = [
        {"type": "", "opaque": "ignored"},
        {"type": "response.future_telemetry", "opaque": True},
        {
            "type": "response.output_text.annotation.added",
            "annotation": {"type": "url_citation", "url": "https://example.com", "title": "Example"},
        },
        {"type": "response.output_text.delta", "delta": "hello"},
        {
            "type": "response.completed",
            "response": {
                "id": "resp_stream_parity",
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "hello"}],
                    }
                ],
            },
        },
    ]
    monkeypatch.setattr(provider, "_post_sse", lambda *_args, **_kwargs: (yield from events))

    emitted = list(provider.create_responses_stream(model="gpt-5.5", input="hi"))
    assert [event["type"] for event in emitted] == [
        "response.output_text.delta",
        "response.completed",
    ]


def test_usage_from_response_parses_and_validates_output_tokens_details_reasoning_tokens():
    from codex_as_api.provider import _usage_from_response

    base = {"input_tokens": 10, "output_tokens": 25, "total_tokens": 35}
    assert _usage_from_response(base).reasoning_tokens is None
    assert _usage_from_response({**base, "output_tokens_details": None}).reasoning_tokens is None
    assert _usage_from_response({**base, "output_tokens_details": {}}).reasoning_tokens is None
    assert (
        _usage_from_response({**base, "output_tokens_details": {"reasoning_tokens": None}}).reasoning_tokens is None
    )
    assert _usage_from_response({**base, "output_tokens_details": {"reasoning_tokens": 0}}).reasoning_tokens == 0
    assert _usage_from_response({**base, "output_tokens_details": {"reasoning_tokens": 17}}).reasoning_tokens == 17

    for bad_details in ("bad", 123, [], True):
        with pytest.raises(ChatGPTOAuthProtocolError) as caught:
            _usage_from_response({**base, "output_tokens_details": bad_details})
        assert "output_tokens_details" in str(caught.value)

    for bad_reasoning in (-1, True, False, 1.5, "17"):
        with pytest.raises(ChatGPTOAuthProtocolError) as caught:
            _usage_from_response({**base, "output_tokens_details": {"reasoning_tokens": bad_reasoning}})
        assert "reasoning_tokens" in str(caught.value)


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("https://chatgpt.com/backend-api/codex", "https://chatgpt.com/backend-api/transcribe"),
        ("https://chatgpt.com/backend-api/codex/", "https://chatgpt.com/backend-api/transcribe"),
        ("https://chatgpt.com/backend-api", "https://chatgpt.com/backend-api/transcribe"),
        ("https://chatgpt.com", "https://chatgpt.com/backend-api/transcribe"),
        ("https://chatgpt.com/", "https://chatgpt.com/backend-api/transcribe"),
        ("https://chat.openai.com", "https://chat.openai.com/backend-api/transcribe"),
        ("https://chat.openai.com/backend-api/codex", "https://chat.openai.com/backend-api/transcribe"),
        ("http://127.0.0.1:18081/backend-api/codex", "http://127.0.0.1:18081/backend-api/transcribe"),
        ("http://127.0.0.1:18081/codex", "http://127.0.0.1:18081/transcribe"),
        ("http://127.0.0.1:18081", "http://127.0.0.1:18081/transcribe"),
    ],
)
def test_derive_transcribe_url_matches_codex_cli_rules(base_url, expected):
    from codex_as_api.provider import _derive_transcribe_url

    assert _derive_transcribe_url(base_url) == expected


@pytest.mark.parametrize("completed_output_field", [[], None])
def test_native_responses_restores_done_items_when_completed_output_is_empty_or_null(
    monkeypatch,
    completed_output_field,
):
    provider = ChatGPTOAuthProvider()
    done_items = [
        {
            "type": "reasoning",
            "id": "rs_empty_1",
            "encrypted_content": "enc_empty_1",
            "summary": [{"type": "summary_text", "text": "Check tool"}],
        },
        {
            "type": "function_call",
            "id": "fc_empty_1",
            "call_id": "call_empty_1",
            "name": "lookup",
            "arguments": '{"q":"status"}',
        },
        {
            "type": "message",
            "id": "msg_empty_1",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Checking now."}],
        },
    ]
    seen_inputs: list[object] = []
    turn = 0

    def fake_post_sse(_path, payload, extra_headers=None, catalog_key=None):
        nonlocal turn
        del extra_headers, catalog_key
        seen_inputs.append(deepcopy(payload["input"]))
        turn += 1
        if turn == 1:
            for output_index, item in enumerate(done_items):
                yield {"type": "response.output_item.done", "output_index": output_index, "item": deepcopy(item)}
            yield {
                "type": "response.completed",
                "response": {
                    "id": "resp_empty_completed",
                    "object": "response",
                    "status": "completed",
                    "output": completed_output_field,
                },
            }
            return
        yield {
            "type": "response.completed",
            "response": {
                "id": f"resp_followup_{turn}",
                "object": "response",
                "status": "completed",
                "output": [],
            },
        }

    monkeypatch.setattr(provider, "_post_sse", fake_post_sse)

    emitted = list(provider.create_responses_stream(model="gpt-5.5", input="Turn 1", responses_lite=False))
    assert emitted[-1]["type"] == "response.completed"
    assert emitted[-1]["response"]["output"] == done_items

    # Follow-up via previous_response_id must replay the restored items in order.
    provider.create_response(
        model="gpt-5.5",
        input=[{"type": "function_call_output", "call_id": "call_empty_1", "output": "ok"}],
        previous_response_id="resp_empty_completed",
        responses_lite=False,
    )
    assert seen_inputs[1] == [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Turn 1"}]},
        *done_items,
        {"type": "function_call_output", "call_id": "call_empty_1", "output": "ok"},
    ]

    # Cross-model replay drops reasoning verified to gpt-5.5 while preserving non-reasoning items.
    provider.create_response(
        model="gpt-5.4",
        input=[],
        previous_response_id="resp_empty_completed",
        responses_lite=False,
    )
    assert seen_inputs[2] == [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Turn 1"}]},
        done_items[1],
        done_items[2],
    ]

    # Non-streaming create_response also restores output and derives output_text.
    turn = 0
    non_streaming = provider.create_response(model="gpt-5.5", input="Turn 1", responses_lite=False)
    assert non_streaming["output"] == done_items
    assert non_streaming["output_text"] == "Checking now."


@pytest.mark.parametrize("source", [{}, {"model": "gpt-5.4"}])
def test_native_responses_emit_and_replay_reasoning_sealed_at_completion(monkeypatch, model_catalog_snapshot, source):
    provider = ChatGPTOAuthProvider()
    reasoning = {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Check"}]}
    done = {**reasoning, **source, "encrypted_content": None}
    sealed = {**reasoning, "encrypted_content": "gAAAA_cipher"}
    message = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "OK"}]}
    events = [
        {"type": "response.output_item.done", "output_index": 0, "item": done},
        {"type": "response.output_item.done", "output_index": 1, "item": message},
        {"type": "response.completed", "response": {"id": "resp_1", "output": [sealed, message]}},
    ]
    inputs = []

    def open_request(request, **kwargs):
        inputs.append(json.loads(request.data)["input"])
        reply = events if len(inputs) == 1 else [{"type": "response.completed", "response": {"id": "resp_2"}}]
        return _BufferedUpstreamResponse("".join(f"data: {json.dumps(event)}\n\n" for event in reply).encode())

    token = _test_token()
    token.account_id = model_catalog_snapshot.account_id
    monkeypatch.setattr(provider_module, "token_for_request", lambda _path: token)
    monkeypatch.setattr(provider_module, "_urlopen_no_redirect", open_request)
    emitted = list(provider.create_responses_stream(model="gpt-5.5", input="hi", responses_lite=False))
    assert emitted[-1]["type"] == "response.completed"
    completed = emitted[-1]["response"]
    assert completed["output"] == [{**sealed, **source}, message]
    provider.create_response(
        model=source.get("model", "gpt-5.5"), input=[], previous_response_id=completed["id"], responses_lite=False,
    )
    assert inputs[1] == [*normalize_native_responses_input("hi"), sealed, message]


@pytest.mark.parametrize(("item_id", "ciphertext"), [("rs_1", "cipher_a"), ("rs_2", None)])
def test_native_responses_reject_changed_ciphertext_or_reasoning_id(monkeypatch, item_id, ciphertext):
    provider = ChatGPTOAuthProvider()
    sealed = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "cipher_b"}
    item = {**sealed, "id": item_id, "encrypted_content": ciphertext}
    events = [
        {"type": "response.output_item.done", "item": item},
        {"type": "response.completed", "response": {"id": "conflict", "output": [sealed]}},
    ]
    monkeypatch.setattr(provider, "_post_sse", lambda *_args, **_kwargs: (yield from events))
    with pytest.raises(ChatGPTOAuthProtocolError):
        provider.create_response(model="gpt-5.5", input="hi")


def test_native_responses_still_rejects_partial_non_empty_completed_output(monkeypatch):
    provider = ChatGPTOAuthProvider()
    first = {"type": "reasoning", "id": "rs_partial", "summary": []}
    second = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hi"}]}
    events = [
        {"type": "response.output_item.done", "output_index": 0, "item": first},
        {"type": "response.output_item.done", "output_index": 1, "item": second},
        {"type": "response.completed", "response": {"id": "resp_partial", "output": [first]}},
    ]
    monkeypatch.setattr(provider, "_post_sse", lambda *_args, **_kwargs: (yield from events))

    with pytest.raises(ChatGPTOAuthProtocolError, match="response.output disagrees with output_item.done at index 1"):
        provider.create_response(model="gpt-5.5", input="hi", responses_lite=False)

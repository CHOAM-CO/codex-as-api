use crate::auth::{self, AuthError, ChatGPTTokenData};
use crate::messages::{AssistantResponse, Message, MessageRole, ToolCall, ToolSchema, Usage};
use crate::model_capabilities::{
    apply_model_capability_fields, build_codex_client_metadata, resolve_codex_metadata_enabled,
    should_enable_parallel_tool_calls, use_responses_lite, ClientMetadata, LITE_HEADER_NAME,
    LITE_HEADER_VALUE, SESSION_ID_KEY, THREAD_ID_KEY,
};
use crate::model_catalog::{
    CatalogError, CatalogKey, ModelCatalogCache, ModelCatalogSnapshot, ModelInfo,
    DEFAULT_CATALOG_TTL,
};
use crate::protocol::{
    reasoning_from_response_items, reasoning_parts_from_response_items, response_failure_message,
};
use crate::reasoning_signature::is_reasoning_model_compatible;
use crate::strict_json;
use futures::StreamExt;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(test)]
use std::sync::OnceLock;
use std::sync::{Arc, Mutex, Weak};

pub const CHATGPT_OAUTH_DEFAULT_BASE_URL: &str = "https://chatgpt.com/backend-api/codex";
// The pinned Codex provider applies a 300-second idle timeout to each stream read rather than a
// total lifetime cutoff, so active long-lived SSE responses remain valid.
pub const CHATGPT_OAUTH_DEFAULT_TIMEOUT: std::time::Duration =
    std::time::Duration::from_secs(5 * 60);
pub(crate) const MODEL_CATALOG_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);
pub const REMOTE_COMPACTION_MARKER: &str = "[Remote Responses compacted history]";
pub const MAX_TRANSCRIBE_RESPONSE_BYTES: usize = 64 * 1024;

pub(crate) fn transcribe_url_for_base(base_url: &str) -> String {
    let trimmed = base_url.trim_end_matches('/');
    let prefix = if let Some(stripped) = trimmed.strip_suffix("/codex") {
        stripped.to_string()
    } else if (trimmed == "https://chatgpt.com"
        || trimmed.starts_with("https://chatgpt.com/")
        || trimmed.starts_with("https://chatgpt.com:")
        || trimmed == "https://chat.openai.com"
        || trimmed.starts_with("https://chat.openai.com/")
        || trimmed.starts_with("https://chat.openai.com:"))
        && !trimmed.contains("/backend-api")
    {
        format!("{trimmed}/backend-api")
    } else {
        trimmed.to_string()
    };
    format!("{prefix}/transcribe")
}
#[cfg(test)]
const CODEX_UPSTREAM_CONTRACT_JSON: &str =
    include_str!("../../config/codex-upstream-contract.json");
#[cfg(test)]
static CODEX_COMPATIBILITY_VERSION: OnceLock<String> = OnceLock::new();
const RESPONSE_CHAIN_CAPACITY: usize = 256;
const RESPONSE_CHAIN_MAX_BYTES: usize = 64 * 1024 * 1024;
// str::trim_ascii excludes vertical tab.
pub(crate) const ASCII_WHITESPACE: [char; 6] = [' ', '\t', '\n', '\r', '\x0b', '\x0c'];

fn has_malformed_percent_escape(value: &str) -> bool {
    let bytes = value.as_bytes();
    (0..bytes.len()).any(|index| {
        bytes[index] == b'%'
            && (index + 2 >= bytes.len()
                || !bytes[index + 1].is_ascii_hexdigit()
                || !bytes[index + 2].is_ascii_hexdigit())
    })
}

fn ensure_catalog_account_unchanged(
    initial_account_id: &str,
    refreshed_account_id: &str,
) -> Result<(), CatalogError> {
    if initial_account_id != refreshed_account_id {
        return Err(CatalogError::Auth(
            "authenticated account changed during model catalog refresh".to_string(),
        ));
    }
    Ok(())
}

fn catalog_error_from_refresh(error: AuthError) -> CatalogError {
    match error {
        AuthError::RefreshUpstreamHttp {
            status,
            message,
            retry_after,
        } => CatalogError::UpstreamHttp {
            status,
            message,
            retry_after,
        },
        AuthError::RefreshTransport(message) => CatalogError::RefreshTransport(message),
        AuthError::RefreshProtocol(message) => CatalogError::RefreshProtocol(message),
        AuthError::Internal(message) => CatalogError::Internal(message),
        error @ AuthError::WriteCleanup { .. } => CatalogError::Internal(error.to_string()),
        error => CatalogError::Auth(error.to_string()),
    }
}

fn redact_failure_event(value: &mut Value, secrets: &[&str]) {
    match value {
        Value::String(text) => *text = auth::redact_text(text, secrets),
        Value::Array(items) => {
            for item in items {
                redact_failure_event(item, secrets);
            }
        }
        Value::Object(fields) => {
            for item in fields.values_mut() {
                redact_failure_event(item, secrets);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

fn redact_upstream_failure_event(mut event: Value, secrets: &[&str]) -> Value {
    if matches!(
        event.get("type").and_then(Value::as_str),
        Some("error" | "response.failed" | "response.incomplete")
    ) {
        redact_failure_event(&mut event, secrets);
    }
    event
}

fn optional_header_text<'a>(
    headers: &'a reqwest::header::HeaderMap,
    name: &str,
) -> Option<&'a str> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

fn validate_session_identifier(value: &str, field: &str) -> Result<(), ProviderError> {
    if value.trim_matches(' ').is_empty() {
        return Err(ProviderError::InvalidRequest(format!(
            "{field} must be a non-empty string when provided"
        )));
    }
    if value.bytes().any(|b| b.is_ascii_control()) {
        return Err(ProviderError::InvalidRequest(format!(
            "{field} must not contain control characters"
        )));
    }
    Ok(())
}

fn resolve_prompt_cache_key(
    explicit: Option<&str>,
    client_metadata: Option<&ClientMetadata>,
) -> Result<Option<String>, ProviderError> {
    if let Some(key) = explicit {
        validate_session_identifier(key, "prompt_cache_key")?;
        return Ok(Some(key.to_string()));
    }

    Ok(client_metadata
        .and_then(|metadata| metadata.get(SESSION_ID_KEY))
        .and_then(Value::as_str)
        .map(str::to_owned))
}

fn validate_client_metadata_reserved_keys(
    client_metadata: Option<&ClientMetadata>,
) -> Result<(), ProviderError> {
    let Some(metadata) = client_metadata else {
        return Ok(());
    };
    for key in [SESSION_ID_KEY, THREAD_ID_KEY] {
        if let Some(value) = metadata.get(key).and_then(Value::as_str) {
            validate_session_identifier(value, &format!("client_metadata.{key}"))?;
        }
    }
    Ok(())
}

fn set_session_fields(
    payload: &mut Value,
    prompt_cache_key: Option<&str>,
    client_metadata: Option<&ClientMetadata>,
    codex_metadata: Option<bool>,
    auth_path: Option<&str>,
) -> Result<(), ProviderError> {
    if let Some(key) = resolve_prompt_cache_key(prompt_cache_key, client_metadata)? {
        payload["prompt_cache_key"] = Value::String(key);
    }
    if resolve_codex_metadata_enabled(codex_metadata).map_err(ProviderError::Request)? {
        let merged = build_codex_client_metadata(auth_path, client_metadata)
            .map_err(ProviderError::InvalidRequest)?;
        payload["client_metadata"] = Value::Object(merged);
    } else if let Some(metadata) = client_metadata {
        payload["client_metadata"] = Value::Object(metadata.clone());
    }
    Ok(())
}

#[cfg(test)]
mod live_catalog_tests {
    use super::*;

    fn model_with_levels(levels: &[&str], multi_agent: Option<&str>) -> Arc<ModelInfo> {
        let default_reasoning = levels.iter().copied().find(|effort| *effort != "ultra");
        let levels: Vec<Value> = levels
            .iter()
            .map(|effort| json!({"effort": effort, "description": effort}))
            .collect();
        let body = serde_json::to_vec(&json!({
            "models": [{
                "slug": "live-model",
                "display_name": "Live Model",
                "description": "test",
                "default_reasoning_level": default_reasoning,
                "supported_reasoning_levels": levels,
                "multi_agent_reasoning_effort": multi_agent,
                "visibility": "list",
                "supported_in_api": true,
                "priority": 1,
                "service_tiers": [],
                "default_service_tier": null,
                "support_verbosity": true,
                "default_verbosity": "medium",
                "supports_image_detail_original": true,
                "context_window": 100000,
                "max_context_window": 120000,
                "auto_compact_token_limit": null,
                "input_modalities": ["text", "image"],
                "use_responses_lite": false
            }]
        }))
        .unwrap();
        crate::model_catalog::parse_models_response(&body).unwrap()[0].clone()
    }

    #[test]
    fn response_history_is_scoped_by_account() {
        let store = ResponseChainStore::new(4);
        store
            .commit("account-a", "response-1", &[json!({"a": 1})], &[])
            .unwrap();
        assert!(store.resolve("account-a", "response-1").is_ok());
        assert!(store.resolve("account-b", "response-1").is_err());
    }

    #[test]
    fn ultra_uses_live_multi_agent_then_max_then_last_supported() {
        let explicit = model_with_levels(&["low", "max", "xhigh"], Some("xhigh"));
        assert_eq!(
            resolve_reasoning_effort(&explicit, "ultra").unwrap(),
            "xhigh"
        );
        let max = model_with_levels(&["low", "max"], None);
        assert_eq!(resolve_reasoning_effort(&max, "ultra").unwrap(), "max");
        let last = model_with_levels(&["low", "high"], None);
        assert_eq!(resolve_reasoning_effort(&last, "ultra").unwrap(), "high");
        let none = model_with_levels(&["ultra"], None);
        assert!(resolve_reasoning_effort(&none, "ultra").is_err());
        let self_mapping = model_with_levels(&["ultra"], Some("ultra"));
        assert!(resolve_reasoning_effort(&self_mapping, "ultra").is_err());
    }

    #[test]
    fn persistent_reasoning_maps_to_disabled() {
        let model = model_with_levels(&["persistent"], None);
        assert_eq!(
            resolve_reasoning_effort(&model, "persistent").unwrap(),
            "disabled"
        );
    }

    #[test]
    fn disabled_thinking_fallback_selects_lowest_catalog_effort_without_relaxing_explicit_effort() {
        let with_none = model_with_levels(&["none", "low", "medium"], None);
        assert_eq!(
            resolve_reasoning_effort_with_fallback(&with_none, "none", true).unwrap(),
            "none"
        );
        let with_minimal = model_with_levels(&["minimal", "low", "medium"], None);
        assert_eq!(
            resolve_reasoning_effort_with_fallback(&with_minimal, "none", true).unwrap(),
            "minimal"
        );
        let with_persistent = model_with_levels(&["persistent", "low"], None);
        assert_eq!(
            resolve_reasoning_effort_with_fallback(&with_persistent, "none", true).unwrap(),
            "disabled"
        );
        let low_only = model_with_levels(&["low", "medium", "high", "xhigh"], None);
        assert_eq!(
            resolve_reasoning_effort_with_fallback(&low_only, "none", true).unwrap(),
            "low"
        );
        assert!(resolve_reasoning_effort(&low_only, "none").is_err());
        let medium_first = model_with_levels(&["ultra", "medium", "high"], None);
        assert_eq!(
            resolve_reasoning_effort_with_fallback(&medium_first, "none", true).unwrap(),
            "medium"
        );
    }

    #[test]
    fn malformed_upstream_tool_image_and_web_items_fail() {
        assert!(tool_call_from_response_item(&json!({
            "type": "function_call",
            "name": "tool",
            "arguments": "{}"
        }))
        .is_err());
        assert!(tool_call_from_response_item(&json!({
            "type": "function_call",
            "name": "tool",
            "id": "item-id",
            "arguments": {}
        }))
        .is_err());
        assert!(tool_call_from_response_item(&json!({
            "type": "custom_tool_call",
            "name": "tool",
            "call_id": "call-id",
            "arguments": "{}"
        }))
        .is_err());
        assert!(image_generation_from_item(&json!({
            "type": "image_generation_call",
            "result": "data"
        }))
        .is_err());
        assert!(web_search_event_from_response_item(
            &json!({"type": "web_search_call", "id": "call", "action": {}}),
        )
        .is_err());
    }

    #[test]
    fn image_generation_optional_fields_are_validated_without_fabrication() {
        let missing = image_generation_from_item(&json!({
            "type": "image_generation_call",
            "status": "completed",
            "result": "data"
        }))
        .unwrap()
        .unwrap();
        assert_eq!(missing, json!({"status": "completed", "result": "data"}));

        let null = image_generation_from_item(&json!({
            "type": "image_generation_call",
            "id": null,
            "status": "completed",
            "result": "data",
            "revised_prompt": null
        }))
        .unwrap()
        .unwrap();
        assert_eq!(null, json!({"status": "completed", "result": "data"}));

        let present = image_generation_from_item(&json!({
            "type": "image_generation_call",
            "id": "image-1",
            "status": "completed",
            "result": "data",
            "revised_prompt": ""
        }))
        .unwrap()
        .unwrap();
        assert_eq!(present["id"], "image-1");
        assert_eq!(present["revised_prompt"], "");

        let empty = image_generation_from_item(&json!({
            "type": "image_generation_call",
            "id": "",
            "status": "",
            "result": ""
        }))
        .unwrap()
        .unwrap();
        assert_eq!(empty, json!({"id": "", "status": "", "result": ""}));

        for invalid_id in [json!(1), json!(false)] {
            assert!(image_generation_from_item(&json!({
                "type": "image_generation_call",
                "id": invalid_id,
                "status": "completed",
                "result": "data"
            }))
            .is_err());
        }
        assert!(image_generation_from_item(&json!({
            "type": "image_generation_call",
            "status": "completed",
            "result": "data",
            "revised_prompt": 1
        }))
        .is_err());
    }

    #[test]
    fn response_item_optional_fields_follow_pinned_nullable_and_additive_contract() {
        let valid = [
            json!({
                "type": "message",
                "id": "",
                "role": "assistant",
                "content": [],
                "phase": "final_answer",
                "internal_chat_message_metadata_passthrough": {
                    "turn_id": null,
                    "create_time": 1.5,
                    "content_item_kinds": {"future": true}
                },
                "future": true
            }),
            json!({
                "type": "reasoning",
                "summary": [],
                "content": [{"type": "text", "text": "raw", "future": true}],
                "encrypted_content": null,
                "future": true
            }),
            json!({
                "type": "function_call",
                "name": "",
                "call_id": "",
                "arguments": "not-json",
                "namespace": null,
                "encrypted_function_args": ["a", ""],
                "future": true
            }),
            json!({
                "type": "web_search_call",
                "id": "",
                "status": null,
                "action": {"type": "search", "query": "q", "sources": []},
                "future": true
            }),
            json!({
                "type": "image_generation_call",
                "id": "",
                "status": "",
                "result": "",
                "revised_prompt": null,
                "future": true
            }),
        ];
        for item in &valid {
            validate_added_response_output_item(item).unwrap();
        }

        let invalid = [
            json!({"type": "message", "id": 1, "role": "assistant", "content": []}),
            json!({
                "type": "message",
                "role": "assistant",
                "content": [],
                "internal_chat_message_metadata_passthrough": []
            }),
            json!({
                "type": "message",
                "role": "assistant",
                "content": [],
                "internal_chat_message_metadata_passthrough": {"turn_id": 1}
            }),
            json!({
                "type": "message",
                "role": "assistant",
                "content": [],
                "internal_chat_message_metadata_passthrough": {"create_time": "now"}
            }),
            json!({"type": "message", "role": "assistant", "content": [], "phase": "future"}),
            json!({
                "type": "function_call",
                "name": "f",
                "call_id": "c",
                "arguments": "{}",
                "namespace": 1
            }),
            json!({
                "type": "function_call",
                "name": "f",
                "call_id": "c",
                "arguments": "{}",
                "encrypted_function_args": [1]
            }),
            json!({"type": "custom_tool_call", "name": "f", "call_id": "c", "input": "", "status": 1}),
            json!({"type": "web_search_call", "status": 1}),
            json!({"type": "image_generation_call", "status": "", "result": "", "revised_prompt": 1}),
        ];
        for item in &invalid {
            assert!(validate_added_response_output_item(item).is_err());
        }
    }

    #[test]
    fn image_generation_and_inspection_reject_endpoint_incompatible_items() {
        let image = json!({
            "type": "image_generation_call",
            "status": "completed",
            "result": "encoded-image"
        });
        let message = json!({
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "visible"}]
        });
        let function = json!({
            "type": "function_call",
            "name": "lookup",
            "call_id": "call-1",
            "arguments": "{}"
        });
        let web = json!({
            "type": "web_search_call",
            "id": "search-1",
            "action": {"type": "search", "query": "q", "sources": []}
        });

        for unexpected in [&message, &function, &web] {
            assert!(matches!(
                image_generations_from_response_items(&[image.clone(), unexpected.clone()]),
                Err(ProviderError::UpstreamProtocol(_))
            ));
        }
        for unexpected in [&function, &image, &web] {
            assert!(matches!(
                inspection_text_from_response_items(&[message.clone(), unexpected.clone()]),
                Err(ProviderError::UpstreamProtocol(_))
            ));
        }
        assert_eq!(
            inspection_text_from_response_items(&[
                json!({"type": "reasoning", "summary": [], "content": []}),
                message
            ])
            .unwrap(),
            "visible"
        );
    }

    #[test]
    fn unknown_upstream_event_types_are_ignored() {
        assert!(validate_response_event(&json!({"type": "response.future_event"})).is_ok());
        assert!(validate_response_event(&json!({"type": ""})).is_ok());

        let mut block = vec!["data: {\"type\":\"response.future_telemetry\"}".to_string()];
        let mut delivered = 0;
        assert!(!emit_sse_block(&mut block, &[], &mut |_event, _| {
            delivered += 1;
            Ok(())
        })
        .unwrap());
        assert_eq!(delivered, 0);
    }

    #[test]
    fn known_unsupported_semantic_event_types_fail_immediately() {
        for event_type in [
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
        ] {
            assert!(matches!(
                validate_response_event(&json!({"type": event_type})),
                Err(ProviderError::UpstreamProtocol(_))
            ));
        }
    }

    #[test]
    fn content_part_events_accept_output_text_and_reject_unrepresentable_parts() {
        for event_type in ["response.content_part.added", "response.content_part.done"] {
            assert!(validate_response_event(&json!({
                "type": event_type,
                "part": {
                    "type": "output_text",
                    "text": "",
                    "annotations": [],
                    "logprobs": []
                }
            }))
            .is_ok());

            for part in [
                Value::Null,
                json!({"type": "refusal", "refusal": "blocked"}),
                json!({"type": "future_content", "value": "opaque"}),
                json!({"type": "output_text"}),
                json!({"type": "output_text", "text": "ok", "annotations": {}}),
                json!({"type": "output_text", "text": "ok", "logprobs": {}}),
            ] {
                assert!(matches!(
                    validate_response_event(&json!({"type": event_type, "part": part})),
                    Err(ProviderError::UpstreamProtocol(_))
                ));
            }
        }
    }

    #[test]
    fn unknown_added_semantic_items_fail_immediately() {
        for item_type in [
            "tool_search_call",
            "computer_call",
            "file_search_call",
            "code_interpreter_call",
            "mcp_call",
            "local_shell_call",
        ] {
            assert!(matches!(
                validate_response_event(&json!({
                    "type": "response.output_item.added",
                    "item": {"type": item_type}
                })),
                Err(ProviderError::UpstreamProtocol(_))
            ));
        }
    }

    #[test]
    fn openai_function_tool_strict_mode_is_forwarded() {
        let tool = ToolSchema {
            name: "lookup".to_string(),
            description: Some("Lookup".to_string()),
            parameters: json!({"type": "object", "properties": {}}),
            strict: true,
        };
        assert_eq!(tool_schema_to_response_dict(&tool).unwrap()["strict"], true);
    }

    #[test]
    fn web_search_event_preserves_the_upstream_id_and_query() {
        let event = web_search_event_from_response_item(&json!({
            "type": "web_search_call",
            "id": "raw-web.id-1",
            "action": {"type": "search", "query": "live query", "sources": []}
        }))
        .unwrap()
        .unwrap();
        assert_eq!(event["id"], "raw-web.id-1");
        assert_eq!(event["input"]["query"], "live query");
    }

    #[test]
    fn web_search_event_skips_sources_without_a_usable_url() {
        let event = web_search_event_from_response_item(&json!({
            "type": "web_search_call",
            "id": "raw-web.urlless",
            "action": {
                "type": "search",
                "query": "weather",
                "sources": [
                    {"title": "Built-in weather data"},
                    {"url": ""},
                    {"url": null},
                    {"url": "https://example.test", "title": "Example"}
                ]
            }
        }))
        .unwrap()
        .unwrap();
        let content = event["content"].as_array().unwrap();
        assert_eq!(content.len(), 1);
        assert_eq!(content[0]["url"], "https://example.test");
        assert_eq!(content[0]["title"], "Example");
    }

    #[test]
    fn web_search_event_rejects_non_string_source_url() {
        for bad_url in [
            json!(123),
            json!(true),
            json!({}),
            json!(["https://example.test"]),
        ] {
            assert!(matches!(
                web_search_event_from_response_item(&json!({
                    "type": "web_search_call",
                    "id": "raw-web.bad-url",
                    "action": {
                        "type": "search",
                        "query": "weather",
                        "sources": [{"url": bad_url}]
                    }
                })),
                Err(ProviderError::UpstreamProtocol(_))
            ));
        }
    }

    #[test]
    fn output_text_annotation_added_is_ignored() {
        // url_citation annotations are informational: the citations already ride
        // along on the final message, so the event must not abort the response.
        assert!(!is_unsupported_response_event_type(
            "response.output_text.annotation.added"
        ));
        assert!(validate_response_event(&json!({
            "type": "response.output_text.annotation.added",
            "annotation": {"type": "url_citation", "url": "https://example.test"}
        }))
        .is_ok());
        let mut block = vec![
            "data: {\"type\":\"response.output_text.annotation.added\",\"annotation\":{\"type\":\"url_citation\",\"url\":\"https://example.test\"}}".to_string(),
        ];
        let mut delivered = 0;
        assert!(!emit_sse_block(&mut block, &[], &mut |_event, _| {
            delivered += 1;
            Ok(())
        })
        .unwrap());
        assert_eq!(delivered, 0);
    }

    #[test]
    fn web_search_event_validates_queries_and_preserves_duplicate_sources() {
        let event = web_search_event_from_response_item(&json!({
            "type": "web_search_call",
            "id": "raw-web.id-2",
            "action": {
                "type": "search",
                "query": "preferred query",
                "queries": ["preferred query"],
                "sources": [
                    {"url": "https://example.test", "title": "", "page_age": null},
                    {"url": "https://example.test", "title": "", "page_age": null}
                ]
            }
        }))
        .unwrap()
        .unwrap();
        assert_eq!(event["input"]["query"], "preferred query");
        let content = event["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert_eq!(content[0], content[1]);
        assert_eq!(content[0]["title"], "");
        assert!(content[0].get("page_age").is_none());

        assert!(matches!(
            web_search_event_from_response_item(&json!({
                "type": "web_search_call",
                "id": "raw-web.id-3",
                "action": {"type": "search", "query": "query", "sources": null}
            })),
            Err(ProviderError::UpstreamProtocol(_))
        ));

        for (action, expected) in [
            (
                json!({"query": "direct", "queries": null, "sources": []}),
                "direct",
            ),
            (
                json!({"query": null, "queries": ["fallback"], "sources": []}),
                "fallback",
            ),
            (json!({"query": "", "sources": []}), ""),
            (
                json!({"query": "same", "queries": ["same"], "sources": []}),
                "same",
            ),
            (
                json!({"queries": ["first", "second"], "sources": []}),
                "first | second",
            ),
        ] {
            let event = web_search_event_from_response_item(&json!({
                "type": "web_search_call",
                "id": "",
                "action": {
                    "type": "search",
                    "query": action.get("query"),
                    "queries": action.get("queries"),
                    "sources": action.get("sources"),
                },
            }))
            .unwrap()
            .unwrap();
            assert_eq!(event["id"], "");
            assert_eq!(event["input"]["query"], expected);
        }

        for id in [None, Some(Value::Null)] {
            let mut item = json!({
                "type": "web_search_call",
                "action": {"type": "search", "query": "q", "sources": []},
            });
            if let Some(id) = id {
                item["id"] = id;
            }
            assert!(matches!(
                web_search_event_from_response_item(&item),
                Err(ProviderError::UpstreamProtocol(_))
            ));
        }

        for action in [
            json!({"query": "query", "sources": []}),
            json!({"type": "search", "query": "first", "queries": ["second"], "sources": []}),
            json!({"type": "search", "sources": []}),
            json!({"type": "search", "queries": [], "sources": []}),
            json!({"type": "open_page", "url": 123}),
            json!({"type": "open_page", "url": "https://example.test", "sources": "bad"}),
            json!({"type": "find_in_page", "pattern": 123}),
            json!({"type": "find_in_page", "pattern": "needle", "url": 123}),
            json!({"type": "future_action", "sources": []}),
        ] {
            assert!(matches!(
                web_search_event_from_response_item(&json!({
                    "type": "web_search_call",
                    "id": "raw-web.id-invalid",
                    "action": action,
                })),
                Err(ProviderError::UpstreamProtocol(_))
            ));
        }
    }

    #[test]
    fn web_search_event_supports_open_page_and_find_in_page() {
        let cases = [
            (
                json!({"type": "open_page", "url": "https://example.test"}),
                "open_page: https://example.test",
                json!([]),
            ),
            (
                json!({"type": "open_page", "url": null, "sources": null}),
                "open_page",
                json!([]),
            ),
            (
                json!({"type": "open_page", "url": "   ", "sources": [{"url": "https://example.test", "title": "Example"}]}),
                "open_page",
                json!([{"type": "web_search_result", "url": "https://example.test", "title": "Example"}]),
            ),
            (
                json!({"type": "find_in_page", "pattern": "needle", "url": "https://example.test"}),
                "find_in_page: needle (https://example.test)",
                json!([]),
            ),
            (
                json!({"type": "find_in_page", "pattern": "needle", "url": null, "sources": null}),
                "find_in_page: needle",
                json!([]),
            ),
            (
                json!({"type": "find_in_page", "url": "https://example.test"}),
                "find_in_page: https://example.test",
                json!([]),
            ),
            (
                json!({"type": "find_in_page", "pattern": "", "url": "   "}),
                "find_in_page",
                json!([]),
            ),
            (
                json!({"type": "find_in_page", "pattern": "needle", "sources": [{"url": "https://example.test", "page_age": "1d"}]}),
                "find_in_page: needle",
                json!([{"type": "web_search_result", "url": "https://example.test", "page_age": "1d"}]),
            ),
        ];

        for (action, expected_query, expected_content) in cases {
            let event = web_search_event_from_response_item(&json!({
                "type": "web_search_call",
                "id": "ws_page_1",
                "action": action,
            }))
            .unwrap()
            .unwrap();
            assert_eq!(
                event,
                json!({
                    "type": "web_search_call",
                    "id": "ws_page_1",
                    "input": {"query": expected_query},
                    "content": expected_content,
                })
            );
        }
    }

    #[test]
    fn completed_event_ignores_additive_output_without_done_items() {
        let event = json!({
            "type": "response.completed",
            "response": {
                "id": "resp",
                "output": [{"type": "message", "role": "assistant", "content": []}]
            }
        });
        assert!(validate_response_event(&event).is_ok());
    }

    #[test]
    fn provider_timeout_override_must_be_positive() {
        assert!(matches!(
            ChatGPTOAuthProvider::new(
                String::new(),
                "https://example.test/backend-api/codex".to_string(),
                None,
                Some(std::time::Duration::ZERO),
            ),
            Err(ProviderError::InvalidRequest(_))
        ));
    }
}

#[cfg(test)]
fn pinned_codex_compatibility_version() -> &'static str {
    CODEX_COMPATIBILITY_VERSION.get_or_init(|| {
        let contract: Value = serde_json::from_str(CODEX_UPSTREAM_CONTRACT_JSON)
            .expect("embedded Codex upstream contract must be valid JSON");
        let version = contract
            .get("upstream")
            .and_then(|value| value.get("version"))
            .and_then(Value::as_str)
            .expect("embedded Codex upstream contract must contain upstream.version");
        normalize_codex_cli_version(version)
            .expect("embedded Codex upstream contract version must be a semantic version")
    })
}

#[cfg(test)]
fn normalize_codex_cli_version(value: &str) -> Option<String> {
    crate::codex_version::require_explicit_codex_version(value).ok()
}

fn provider_error_from_version_error(
    error: crate::codex_version::CodexVersionError,
) -> ProviderError {
    match error {
        crate::codex_version::CodexVersionError::Unavailable(message) => {
            ProviderError::CatalogUnavailable(message)
        }
        crate::codex_version::CodexVersionError::InvalidVersion(message) => {
            ProviderError::InvalidRequest(message)
        }
    }
}

fn codex_cli_headers(client_version: &str) -> Result<HashMap<String, String>, ProviderError> {
    crate::codex_version::codex_cli_headers_for_version(client_version)
        .map_err(provider_error_from_version_error)
}

#[derive(Debug, thiserror::Error)]
pub enum ProviderError {
    #[error("{0}")]
    Auth(AuthError),
    #[error("{0}")]
    InvalidRequest(String),
    #[error("{0}")]
    Request(String),
    #[error("{message}")]
    UpstreamHttp {
        status: u16,
        message: String,
        retry_after: Option<auth::RetryAfter>,
    },
    #[error("{0}")]
    UpstreamTransport(String),
    #[error("{0}")]
    CatalogUnavailable(String),
    #[error("requested model is not present in the authenticated model catalog")]
    ModelNotFound(String),
    #[error("{0}")]
    UpstreamProtocol(String),
}

impl From<AuthError> for ProviderError {
    fn from(error: AuthError) -> Self {
        match error {
            AuthError::RefreshUpstreamHttp {
                status,
                message,
                retry_after,
            } => Self::UpstreamHttp {
                status,
                message,
                retry_after,
            },
            AuthError::RefreshTransport(message) => Self::UpstreamTransport(message),
            AuthError::RefreshProtocol(message) => Self::UpstreamProtocol(message),
            AuthError::Internal(message) => Self::Request(message),
            error @ AuthError::WriteCleanup { .. } => Self::Request(error.to_string()),
            error => Self::Auth(error),
        }
    }
}

pub struct ResolvedModel {
    pub snapshot: Arc<ModelCatalogSnapshot>,
    pub model: Arc<ModelInfo>,
}

#[derive(Clone, Copy)]
enum ResponsesEndpointKind {
    Standard,
    ImageGenerationWithoutReasoning,
    Compact,
}

#[derive(Default)]
struct ReasoningEntry {
    live_chains: usize,
    in_flight: usize,
    source: Arc<str>,
}

// The model is the immutable wire snapshot. Only the pin is consumed on commit.
#[derive(Debug)]
struct VerifiedSource {
    model: Arc<str>,
    pin: Mutex<Option<SourcePin>>,
}

#[derive(Debug)]
struct SourcePin {
    store: Weak<Mutex<ResponseChainStoreInner>>,
    key: (String, String),
}

impl Drop for VerifiedSource {
    fn drop(&mut self) {
        if let Some(pin) = self.pin.get_mut().unwrap() {
            if let Some(store) = pin.store.upgrade() {
                store.lock().unwrap().finish(&pin.key);
            }
        }
    }
}

type VerifiedSources = HashMap<String, VerifiedSource>;

fn reasoning_encrypted(item: &Value) -> Option<&str> {
    if item["type"] != "reasoning" {
        return None;
    }
    item["encrypted_content"].as_str().filter(|s| !s.is_empty())
}

fn reasoning_keys(items: &[Value]) -> HashSet<&str> {
    items.iter().filter_map(reasoning_encrypted).collect()
}

#[derive(Debug, Default)]
struct ReplayInput {
    items: Vec<Value>,
    verified_sources: VerifiedSources,
    provenance_only: bool,
}

impl ReplayInput {
    fn new(items: Vec<Value>, reasoning_source: impl Fn(&str) -> Option<Arc<str>>) -> Self {
        let mut verified_sources = HashMap::new();
        for encrypted in reasoning_keys(&items) {
            if let Some(source) = reasoning_source(encrypted) {
                verified_sources.insert(
                    encrypted.to_owned(),
                    VerifiedSource {
                        model: source,
                        pin: Mutex::new(None),
                    },
                );
            }
        }
        Self {
            items,
            verified_sources,
            provenance_only: false,
        }
    }

    fn wire_input(&self, target_model: &str) -> Vec<Value> {
        let compatible: HashMap<_, _> = self
            .verified_sources
            .iter()
            .map(|(encrypted, source)| {
                (
                    encrypted.as_str(),
                    is_reasoning_model_compatible(&source.model, target_model),
                )
            })
            .collect();
        let mut wire = Vec::with_capacity(self.items.len());
        for item in &self.items {
            if item["type"] != "reasoning" {
                wire.push(item.clone());
            } else if replay_reasoning(item, target_model, &compatible) {
                let mut item = item.clone();
                item.as_object_mut().unwrap().shift_remove("model");
                wire.push(item);
            }
        }
        wire
    }
}

#[derive(Debug)]
struct FinalizedResponsesRequest {
    payload: Value,
    use_responses_lite: bool,
    replay_input: ReplayInput,
    account_id: String,
    client_version: String,
    comp_hash: Option<String>,
}

pub struct PreparedChatStream {
    request: FinalizedResponsesRequest,
    extra_headers: HashMap<String, String>,
    cancellation: Option<Arc<AtomicBool>>,
    delivery: Option<tokio::sync::oneshot::Sender<PendingCommit>>,
}

impl PreparedChatStream {
    pub fn provenance_only(mut self) -> Self {
        self.request.replay_input.provenance_only = true;
        self
    }

    pub fn defer_commit(&mut self) -> tokio::sync::oneshot::Receiver<PendingCommit> {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        self.delivery = Some(sender);
        receiver
    }

    fn finish(
        self,
        store: &ResponseChainStore,
        id: String,
        output: Vec<Value>,
        model: String,
    ) -> Result<(), ProviderError> {
        let FinalizedResponsesRequest {
            account_id,
            replay_input,
            comp_hash,
            ..
        } = self.request;
        let store = store.clone();
        let commit = move || {
            store.commit_for_model(
                &account_id,
                &id,
                &replay_input,
                output,
                comp_hash.as_deref(),
                &model,
                self.cancellation.as_deref(),
            )
        };
        match self.delivery {
            Some(sender) => sender
                .send(Box::new(commit))
                .map_err(|_| ProviderError::Request("downstream client disconnected".into())),
            None => commit(),
        }
    }

    pub fn cancel_when(mut self, cancellation: Arc<AtomicBool>) -> Self {
        self.cancellation = Some(cancellation);
        self
    }
}

#[derive(Default)]
struct ChatStreamState {
    final_output: Vec<Value>,
    tool_call_ids: HashSet<String>,
    text_parts: Vec<String>,
    reasoning_summary_parts: Vec<String>,
    reasoning_raw_parts: Vec<String>,
    active_reasoning_item_id: Option<String>,
    current_item_delta_id: Option<String>,
    current_item_summary_parts: Vec<String>,
    current_item_raw_parts: Vec<String>,
    current_item_saw_summary_delta: bool,
    current_item_saw_raw_delta: bool,
    emitted_tool_call: bool,
    emitted_web_search: bool,
    saw_text_delta: bool,
    saw_reasoning_summary_delta: bool,
    saw_reasoning_raw_delta: bool,
    pending_finish: Option<(String, Value)>,
}

#[derive(Default)]
struct ResponseChainStoreInner {
    chains: HashMap<(String, String), ResponseChain>,
    history_bytes: usize,
    lru: VecDeque<(String, String)>,
    reasoning: HashMap<(String, String), ReasoningEntry>,
}

impl ResponseChainStoreInner {
    fn reasoning_source(&self, account_id: &str, encrypted: &str) -> Option<&Arc<str>> {
        self.reasoning
            .get(&(account_id.to_owned(), encrypted.to_owned()))
            .filter(|entry| entry.live_chains > 0)
            .map(|entry| &entry.source)
    }

    fn finish(&mut self, key: &(String, String)) {
        let entry = self.reasoning.get_mut(key).unwrap();
        entry.in_flight -= 1;
        if entry.live_chains == 0 && entry.in_flight == 0 {
            self.reasoning.remove(key);
        }
    }

    fn release(&mut self, chain: ResponseChain) {
        self.history_bytes -= chain.history_bytes;
        for key in chain.provenance {
            let entry = self.reasoning.get_mut(&key).unwrap();
            entry.live_chains -= 1;
            if entry.live_chains == 0 && entry.in_flight == 0 {
                self.reasoning.remove(&key);
            }
        }
    }
}

fn history_size(value: &Value) -> usize {
    match value {
        Value::String(text) => text.len(),
        Value::Array(items) => items.iter().map(history_size).sum(),
        Value::Object(fields) => fields.iter().map(|(k, v)| k.len() + history_size(v)).sum(),
        _ => 0,
    }
}

struct ResponseChain {
    history: Option<Vec<Value>>,
    history_bytes: usize,
    provenance: HashSet<(String, String)>,
    comp_hash: Option<String>,
}

pub type PendingCommit = Box<dyn FnOnce() -> Result<(), ProviderError> + Send>;

#[derive(Clone)]
struct ResponseChainStore {
    capacity: usize,
    inner: Arc<Mutex<ResponseChainStoreInner>>,
}

impl ResponseChainStore {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            inner: Arc::default(),
        }
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, ResponseChainStoreInner>, ProviderError> {
        self.inner.lock().map_err(|_| {
            ProviderError::Request("response chain store lock is poisoned".to_string())
        })
    }

    #[cfg(test)]
    fn reasoning_model(
        &self,
        account_id: &str,
        encrypted: &str,
    ) -> Result<Option<String>, ProviderError> {
        Ok(self
            .lock()?
            .reasoning_source(account_id, encrypted)
            .map(|source| source.to_string()))
    }

    #[cfg(test)]
    fn resolve(&self, account_id: &str, response_id: &str) -> Result<Vec<Value>, ProviderError> {
        Ok(self
            .replay_input(account_id, Some(response_id), None, vec![])?
            .items)
    }

    fn replay_input(
        &self,
        account_id: &str,
        previous_response_id: Option<&str>,
        current_comp_hash: Option<&str>,
        mut items: Vec<Value>,
    ) -> Result<ReplayInput, ProviderError> {
        let mut inner = self.lock()?;
        let key = previous_response_id.map(|id| (account_id.to_string(), id.to_string()));
        if let Some(key) = &key {
            let response_id = key.1.as_str();
            if response_id.is_empty() || response_id.trim_matches(ASCII_WHITESPACE) != response_id {
                return Err(ProviderError::InvalidRequest(
                    "previous_response_id must be a non-empty trimmed string".to_string(),
                ));
            }
            let Some(ResponseChain {
                history: Some(previous),
                comp_hash,
                ..
            }) = inner.chains.get(key)
            else {
                return Err(ProviderError::InvalidRequest(
                    "previous_response_id is unknown or has been evicted".to_string(),
                ));
            };
            if comp_hash.is_some()
                && current_comp_hash.is_some()
                && comp_hash.as_deref() != current_comp_hash
            {
                return Err(ProviderError::InvalidRequest(
                    "previous_response_id requires compaction because the model compatibility hash changed"
                        .to_string(),
                ));
            }
            let mut history = Vec::with_capacity(previous.len() + items.len());
            history.extend_from_slice(previous);
            history.append(&mut items);
            items = history;
        }
        let mut input = ReplayInput::new(items, |encrypted| {
            inner.reasoning_source(account_id, encrypted).cloned()
        });
        for (encrypted, source) in &mut input.verified_sources {
            let key = (account_id.to_owned(), encrypted.clone());
            inner.reasoning.get_mut(&key).unwrap().in_flight += 1;
            *source.pin.get_mut().unwrap() = Some(SourcePin {
                store: Arc::downgrade(&self.inner),
                key,
            });
        }
        if let Some(key) = key {
            inner.lru.retain(|candidate| candidate != &key);
            inner.lru.push_back(key);
        }
        Ok(input)
    }

    #[cfg(test)]
    fn commit(
        &self,
        account_id: &str,
        response_id: &str,
        conversation_input: &[Value],
        response_output: &[Value],
    ) -> Result<(), ProviderError> {
        self.commit_for_model(
            account_id,
            response_id,
            &ReplayInput {
                items: conversation_input.to_vec(),
                ..Default::default()
            },
            response_output.to_vec(),
            None,
            "test-model",
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_for_model(
        &self,
        account_id: &str,
        response_id: &str,
        input: &ReplayInput,
        response_output: Vec<Value>,
        comp_hash: Option<&str>,
        completed_model: &str,
        cancellation: Option<&AtomicBool>,
    ) -> Result<(), ProviderError> {
        if response_id.is_empty() || self.capacity == 0 {
            return Ok(());
        }

        let input_keys = reasoning_keys(&input.items);
        let mut output_sources = HashMap::new();
        // Only completed output can replace a model. Other requests' pins are not evidence.
        for item in &response_output {
            if let Some(encrypted) = reasoning_encrypted(item) {
                let key = (account_id.to_owned(), encrypted.to_owned());
                output_sources.insert(
                    key,
                    Arc::from(item["model"].as_str().unwrap_or(completed_model)),
                );
            }
        }
        let mut provenance: HashSet<_> = output_sources.keys().cloned().collect();
        let history = (!input.provenance_only).then(|| {
            let mut history = Vec::with_capacity(input.items.len() + response_output.len());
            history.extend_from_slice(&input.items);
            history.extend(response_output);
            history
        });
        let history_bytes = history.iter().flatten().map(history_size).sum();
        let mut inner = self.lock()?;
        check_sse_active(cancellation)?;
        for encrypted in input_keys {
            let key = (account_id.to_owned(), encrypted.to_owned());
            if input.verified_sources.contains_key(encrypted)
                || inner
                    .reasoning
                    .get(&key)
                    .is_some_and(|entry| entry.live_chains > 0)
            {
                provenance.insert(key);
            }
        }
        for (key, model) in output_sources {
            inner.reasoning.entry(key).or_default().source = model;
        }
        for key in &provenance {
            inner.reasoning.get_mut(key).unwrap().live_chains += 1;
        }
        let key = (account_id.to_string(), response_id.to_string());
        inner.lru.retain(|candidate| candidate != &key);
        let previous = inner.chains.insert(
            key.clone(),
            ResponseChain {
                history,
                history_bytes,
                provenance,
                comp_hash: comp_hash.map(str::to_string),
            },
        );
        if let Some(previous) = previous {
            inner.release(previous);
        }
        inner.history_bytes += history_bytes;
        inner.lru.push_back(key);
        if inner.chains.len() > self.capacity {
            let evicted = inner.lru.pop_front().unwrap();
            let chain = inner.chains.remove(&evicted).unwrap();
            inner.release(chain);
        }
        while !input.provenance_only && inner.history_bytes > RESPONSE_CHAIN_MAX_BYTES {
            let oldest = inner
                .lru
                .iter()
                .position(|id| inner.chains[id].history.is_some())
                .unwrap();
            if oldest + 1 == inner.lru.len() {
                break;
            }
            let evicted = inner.lru.remove(oldest).unwrap();
            let chain = inner.chains.remove(&evicted).unwrap();
            inner.release(chain);
        }
        for source in input.verified_sources.values() {
            if let Some(pin) = source.pin.lock().unwrap().take() {
                inner.finish(&pin.key);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default)]
pub struct GenerationControls {
    pub reasoning: Option<Value>,
    pub reasoning_summary: Option<String>,
    pub allow_disabled_reasoning_fallback: bool,
    pub safety_identifier: Option<String>,
    pub prompt_cache_options: Option<Value>,
    pub verbosity: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct CompactControls {
    pub previous_response_id: Option<String>,
    pub prompt_cache_key: Option<String>,
    pub prompt_cache_options: Option<Value>,
    pub reasoning_summary: Option<String>,
    pub allow_disabled_reasoning_fallback: bool,
    pub service_tier: Option<String>,
    pub text: Option<Value>,
    pub verbosity: Option<String>,
}

pub struct ChatGPTOAuthProvider {
    pub model: String,
    pub base_url: String,
    pub auth_json_path: Option<String>,
    pub timeout: std::time::Duration,
    pub catalog_timeout: std::time::Duration,
    response_chains: ResponseChainStore,
    model_catalog: ModelCatalogCache,
    version_resolver: crate::codex_version::CodexVersionResolver,
}

impl ChatGPTOAuthProvider {
    pub fn new(
        model: String,
        base_url: String,
        auth_json_path: Option<String>,
        timeout: Option<std::time::Duration>,
    ) -> Result<Self, ProviderError> {
        Self::new_with_catalog_timeout(model, base_url, auth_json_path, timeout, None)
    }

    pub fn new_with_catalog_timeout(
        model: String,
        base_url: String,
        auth_json_path: Option<String>,
        timeout: Option<std::time::Duration>,
        catalog_timeout: Option<std::time::Duration>,
    ) -> Result<Self, ProviderError> {
        Self::with_catalog_options(
            model,
            base_url,
            auth_json_path,
            timeout,
            catalog_timeout,
            DEFAULT_CATALOG_TTL,
        )
    }

    #[cfg(test)]
    pub fn with_version_resolver(
        mut self,
        version_resolver: crate::codex_version::CodexVersionResolver,
    ) -> Self {
        self.version_resolver = version_resolver;
        self
    }

    fn with_catalog_options(
        model: String,
        base_url: String,
        auth_json_path: Option<String>,
        timeout: Option<std::time::Duration>,
        catalog_timeout: Option<std::time::Duration>,
        catalog_ttl: std::time::Duration,
    ) -> Result<Self, ProviderError> {
        let timeout = timeout.unwrap_or(CHATGPT_OAUTH_DEFAULT_TIMEOUT);
        if timeout.is_zero() {
            return Err(ProviderError::InvalidRequest(
                "provider timeout must be greater than zero".to_string(),
            ));
        }
        let catalog_timeout = match catalog_timeout {
            Some(value) => value,
            None => match std::env::var("CODEX_AS_API_CATALOG_TIMEOUT_SECONDS") {
                Err(std::env::VarError::NotPresent) => MODEL_CATALOG_TIMEOUT,
                value => value
                    .ok()
                    .and_then(|raw| raw.trim().parse::<f64>().ok())
                    .and_then(|seconds| std::time::Duration::try_from_secs_f64(seconds).ok())
                    .ok_or_else(|| {
                        ProviderError::InvalidRequest(
                            "CODEX_AS_API_CATALOG_TIMEOUT_SECONDS must be a positive finite number"
                                .to_string(),
                        )
                    })?,
            },
        };
        if catalog_timeout.is_zero() {
            return Err(ProviderError::InvalidRequest(
                "catalog_timeout must be positive".to_string(),
            ));
        }
        if catalog_ttl.is_zero() {
            return Err(ProviderError::InvalidRequest(
                "model catalog TTL must be greater than zero".to_string(),
            ));
        }
        if !model.is_empty() && model != model.trim() {
            return Err(ProviderError::InvalidRequest(
                "model must not contain surrounding whitespace".to_string(),
            ));
        }
        if base_url != base_url.trim() {
            return Err(ProviderError::InvalidRequest(
                "provider base URL must not contain surrounding whitespace".to_string(),
            ));
        }
        if base_url
            .chars()
            .any(|character| character.is_whitespace() || character.is_control())
        {
            return Err(ProviderError::InvalidRequest(
                "provider base URL must not contain whitespace or control characters".to_string(),
            ));
        }
        if has_malformed_percent_escape(&base_url) {
            return Err(ProviderError::InvalidRequest(
                "provider base URL contains a malformed percent escape".to_string(),
            ));
        }
        let base_url = base_url.trim_end_matches('/').to_string();
        let has_raw_authority = base_url
            .split_once("://")
            .is_some_and(|(_, rest)| !rest.split('/').next().unwrap_or("").is_empty());
        let parsed_base_url = reqwest::Url::parse(&base_url).map_err(|_| {
            ProviderError::InvalidRequest("provider base URL is invalid".to_string())
        })?;
        if !matches!(parsed_base_url.scheme(), "http" | "https")
            || parsed_base_url.host_str().is_none()
            || !has_raw_authority
        {
            return Err(ProviderError::InvalidRequest(
                "provider base URL must be an absolute HTTP(S) URL with a hostname".to_string(),
            ));
        }
        if !parsed_base_url.username().is_empty()
            || parsed_base_url.password().is_some()
            || parsed_base_url.query().is_some()
            || parsed_base_url.fragment().is_some()
        {
            return Err(ProviderError::InvalidRequest(
                "provider base URL must not contain credentials, query, or fragment".to_string(),
            ));
        }
        Ok(Self {
            model,
            base_url,
            auth_json_path,
            timeout,
            catalog_timeout,
            response_chains: ResponseChainStore::new(RESPONSE_CHAIN_CAPACITY),
            model_catalog: ModelCatalogCache::new(catalog_ttl),
            version_resolver: crate::codex_version::default_codex_version_resolver().clone(),
        })
    }

    #[cfg(test)]
    pub fn new_with_catalog_ttl(
        model: String,
        base_url: String,
        auth_json_path: Option<String>,
        timeout: Option<std::time::Duration>,
        catalog_ttl: std::time::Duration,
    ) -> Result<Self, ProviderError> {
        Self::with_catalog_options(model, base_url, auth_json_path, timeout, None, catalog_ttl)
    }

    pub async fn model_catalog_snapshot(&self) -> Result<Arc<ModelCatalogSnapshot>, ProviderError> {
        let path = self.auth_json_path.clone();
        let token = tokio::task::spawn_blocking(move || auth::token_for_request(path.as_deref()))
            .await
            .map_err(|error| {
                ProviderError::Request(format!("blocking provider task failed: {error}"))
            })??;
        let client_version = self
            .version_resolver
            .resolve()
            .await
            .map_err(provider_error_from_version_error)?;
        let key = CatalogKey {
            account_id: token.account_id.clone(),
            base_url: self.base_url.clone(),
            client_version,
        };
        self.model_catalog
            .load(
                key.clone(),
                Self::fetch_models(token, key, self.catalog_timeout),
            )
            .await
            .map_err(|error| match error {
                CatalogError::Invalid(message) => ProviderError::CatalogUnavailable(format!(
                    "model catalog response is invalid: {message}"
                )),
                CatalogError::Auth(message) => ProviderError::Auth(AuthError::OAuth(message)),
                CatalogError::RefreshTransport(message) => {
                    ProviderError::UpstreamTransport(message)
                }
                CatalogError::RefreshProtocol(message) => ProviderError::UpstreamProtocol(message),
                CatalogError::Internal(message) => ProviderError::Request(message),
                CatalogError::UpstreamHttp {
                    status,
                    message,
                    retry_after,
                } => ProviderError::UpstreamHttp {
                    status,
                    message,
                    retry_after,
                },
                CatalogError::Request(message) => ProviderError::CatalogUnavailable(format!(
                    "model catalog request failed: {message}"
                )),
            })
    }

    pub async fn resolve_model(
        &self,
        requested: Option<&str>,
    ) -> Result<ResolvedModel, ProviderError> {
        if requested
            .is_some_and(|requested| requested.trim().is_empty() || requested != requested.trim())
        {
            return Err(ProviderError::InvalidRequest(
                "model must be a non-empty string".to_string(),
            ));
        }
        let snapshot = self.model_catalog_snapshot().await?;
        Self::resolve_model_from_snapshot(snapshot, requested)
    }

    fn resolve_model_from_snapshot(
        snapshot: Arc<ModelCatalogSnapshot>,
        requested: Option<&str>,
    ) -> Result<ResolvedModel, ProviderError> {
        let model = match requested {
            Some(requested) => snapshot.model(requested),
            None => snapshot.default_model(),
        }
        .ok_or_else(|| {
            requested.map_or_else(
                || {
                    ProviderError::CatalogUnavailable(
                        "upstream model catalog has no model with list visibility for default selection"
                            .to_string(),
                    )
                },
                |requested| ProviderError::ModelNotFound(requested.to_string()),
            )
        })?;
        if requested.is_none() && (model.slug.trim().is_empty() || model.slug != model.slug.trim())
        {
            return Err(ProviderError::CatalogUnavailable(
                "default model publishes an unusable slug".to_string(),
            ));
        }
        Ok(ResolvedModel { snapshot, model })
    }

    pub(crate) fn configured_or_default_model_from_snapshot(
        &self,
        snapshot: Arc<ModelCatalogSnapshot>,
    ) -> Result<ResolvedModel, ProviderError> {
        if !self.model.is_empty()
            && (self.model.trim().is_empty() || self.model != self.model.trim())
        {
            return Err(ProviderError::CatalogUnavailable(
                "configured model is unusable".to_string(),
            ));
        }
        let configured = (!self.model.is_empty()).then_some(self.model.as_str());
        Self::resolve_model_from_snapshot(snapshot, configured).map_err(|error| match error {
            ProviderError::ModelNotFound(_) if configured.is_some() => {
                ProviderError::CatalogUnavailable(
                    "configured model is unavailable in the authenticated catalog".to_string(),
                )
            }
            error => error,
        })
    }

    pub async fn configured_or_default_model(&self) -> Result<ResolvedModel, ProviderError> {
        let snapshot = self.model_catalog_snapshot().await?;
        self.configured_or_default_model_from_snapshot(snapshot)
    }

    async fn fetch_models(
        initial_token: ChatGPTTokenData,
        key: CatalogKey,
        timeout: std::time::Duration,
    ) -> Result<(Vec<u8>, Option<String>), CatalogError> {
        let client_version = &key.client_version;
        let mut token = initial_token;
        for attempt in 0..2 {
            let headers = headers_for_token(&token, client_version)
                .map_err(|error| CatalogError::Request(error.to_string()))?;
            let url = format!("{}/models?client_version={client_version}", key.base_url);
            let client = reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .map_err(|error| CatalogError::Request(error.to_string()))?;
            let mut builder = client.get(url);
            for (name, value) in &headers {
                builder = builder.header(name.as_str(), value.as_str());
            }
            builder = builder.header(reqwest::header::ACCEPT, "application/json");
            builder = builder.timeout(timeout);
            let response = builder.send().await.map_err(|error| {
                CatalogError::Request(auth::redact_text(
                    &error.to_string(),
                    &[
                        token.access_token.as_str(),
                        token.refresh_token.as_str(),
                        token.id_token.as_str(),
                        token.account_id.as_str(),
                    ],
                ))
            })?;
            let status = response.status();
            if status == reqwest::StatusCode::UNAUTHORIZED && attempt == 0 {
                drop(response);
                token =
                    tokio::task::spawn_blocking(move || auth::refresh_after_unauthorized(&token))
                        .await
                        .map_err(|error| CatalogError::Internal(error.to_string()))?
                        .map_err(catalog_error_from_refresh)?;
                ensure_catalog_account_unchanged(&key.account_id, &token.account_id)?;
                continue;
            }
            if status == reqwest::StatusCode::UNAUTHORIZED {
                let body = response
                    .text()
                    .await
                    .map_err(|error| CatalogError::UpstreamHttp {
                        status: 401,
                        retry_after: None,
                        message: format!("HTTP 401 and failed to read error body: {error}"),
                    })?;
                return Err(CatalogError::UpstreamHttp {
                    status: 401,
                    retry_after: None,
                    message: format!(
                        "ChatGPT OAuth upstream returned HTTP 401 after one refresh: {}",
                        auth::redact_text(
                            &body,
                            &[
                                token.access_token.as_str(),
                                token.refresh_token.as_str(),
                                token.id_token.as_str(),
                                token.account_id.as_str(),
                            ],
                        )
                    ),
                });
            }
            if !status.is_success() {
                let retry_after = auth::RetryAfter::from_headers(response.headers());
                let body = response.text().await.map_err(|error| {
                    CatalogError::UpstreamHttp {
                        status: status.as_u16(),
                        retry_after: retry_after.clone(),
                        message: format!(
                            "ChatGPT OAuth model catalog request failed: HTTP {} and could not read the error body: {error}",
                            status.as_u16()
                        ),
                    }
                })?;
                return Err(CatalogError::UpstreamHttp {
                    status: status.as_u16(),
                    retry_after,
                    message: format!(
                        "ChatGPT OAuth model catalog request failed: HTTP {}: {}",
                        status.as_u16(),
                        auth::redact_text(
                            &body,
                            &[
                                token.access_token.as_str(),
                                token.refresh_token.as_str(),
                                token.id_token.as_str(),
                                token.account_id.as_str(),
                            ],
                        )
                    ),
                });
            }
            let etag = optional_header_text(response.headers(), "etag").map(str::to_string);
            let bytes = response
                .bytes()
                .await
                .map_err(|error| CatalogError::Request(error.to_string()))?;
            return Ok((bytes.to_vec(), etag));
        }
        Err(CatalogError::Request(
            "authentication retry did not complete".to_string(),
        ))
    }

    pub fn chat_prepared(
        &self,
        prepared: PreparedChatStream,
    ) -> Result<AssistantResponse, ProviderError> {
        let mut content_parts: Vec<String> = Vec::new();
        let mut reasoning_parts: Vec<String> = Vec::new();
        let mut reasoning_items: Vec<Value> = Vec::new();
        let mut tool_calls: Vec<ToolCall> = Vec::new();
        let mut finish_reason: Option<String> = None;
        let mut saw_finish = false;
        let mut raw_events: Vec<Value> = Vec::new();
        let mut usage: Option<Usage> = None;
        let mut response_id: Option<String> = None;
        let mut tool_call_ids: HashSet<String> = HashSet::new();

        let mut events = Vec::new();
        self.stream_prepared_chat(prepared, |event| {
            events.push(event);
            Ok(())
        })?;

        for event in events {
            raw_events.push(event.clone());
            let typ = event.get("type").and_then(Value::as_str).ok_or_else(|| {
                ProviderError::UpstreamProtocol(
                    "normalized response event requires a string type".to_string(),
                )
            })?;
            match typ {
                "content" => {
                    let text = event.get("text").and_then(Value::as_str).ok_or_else(|| {
                        ProviderError::UpstreamProtocol(
                            "content event requires a string text".to_string(),
                        )
                    })?;
                    content_parts.push(text.to_string());
                }
                "reasoning_delta" | "reasoning_raw_delta" => {
                    let text = event.get("text").and_then(Value::as_str).ok_or_else(|| {
                        ProviderError::UpstreamProtocol(
                            "reasoning event requires a string text".to_string(),
                        )
                    })?;
                    reasoning_parts.push(text.to_string());
                }
                "reasoning_item" => {
                    let item = event
                        .get("item")
                        .filter(|value| value.is_object())
                        .ok_or_else(|| {
                            ProviderError::UpstreamProtocol(
                                "reasoning_item event requires an object item".to_string(),
                            )
                        })?;
                    validate_response_output_item(item)?;
                    if item.get("type").and_then(Value::as_str) != Some("reasoning") {
                        return Err(ProviderError::UpstreamProtocol(
                            "reasoning_item event item must have type 'reasoning'".to_string(),
                        ));
                    }
                    reasoning_items.push(item.clone());
                }
                "tool_call" => {
                    let id = event
                        .get("id")
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            ProviderError::UpstreamProtocol(
                                "tool_call event requires a string id".to_string(),
                            )
                        })?
                        .to_string();
                    let name = event
                        .get("name")
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            ProviderError::UpstreamProtocol(
                                "tool_call event requires a string name".to_string(),
                            )
                        })?
                        .to_string();
                    let arguments = event
                        .get("arguments")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .ok_or_else(|| {
                            ProviderError::UpstreamProtocol(
                                "tool_call event requires string arguments".to_string(),
                            )
                        })?;
                    if !tool_call_ids.insert(id.clone()) {
                        return Err(ProviderError::UpstreamProtocol(format!(
                            "provider response contains duplicate call_id {id:?}"
                        )));
                    }
                    tool_calls.push(ToolCall {
                        id,
                        name,
                        arguments,
                    });
                }
                "finish" => {
                    if saw_finish {
                        return Err(ProviderError::UpstreamProtocol(
                            "normalized response contains more than one finish event".to_string(),
                        ));
                    }
                    saw_finish = true;
                    finish_reason = match event.get("finish_reason") {
                        None | Some(Value::Null) => None,
                        Some(Value::String(value)) if !value.is_empty() => Some(value.clone()),
                        Some(_) => {
                            return Err(ProviderError::UpstreamProtocol(
                                "finish event finish_reason must be non-empty or null".to_string(),
                            ));
                        }
                    };
                    match event.get("reasoning_content") {
                        None | Some(Value::Null) => {}
                        Some(Value::String(reasoning)) => {
                            reasoning_parts = vec![reasoning.clone()];
                        }
                        Some(_) => {
                            return Err(ProviderError::UpstreamProtocol(
                                "finish event reasoning_content must be a string or null"
                                    .to_string(),
                            ));
                        }
                    }
                    usage = match event.get("usage") {
                        None | Some(Value::Null) => None,
                        Some(value) => Some(parse_usage(value)?),
                    };
                    response_id = Some(
                        event
                            .get("response_id")
                            .and_then(Value::as_str)
                            .filter(|value| !value.is_empty())
                            .ok_or_else(|| {
                                ProviderError::UpstreamProtocol(
                                    "finish event requires a non-empty response_id".to_string(),
                                )
                            })?
                            .to_string(),
                    );
                }
                "web_search_call" | "reasoning_section_break" => {}
                _ => {
                    return Err(ProviderError::UpstreamProtocol(format!(
                        "unsupported normalized response event type {typ:?}"
                    )));
                }
            }
        }

        let reasoning_content = {
            let joined = reasoning_parts.join("");
            if joined.is_empty() {
                None
            } else {
                Some(joined)
            }
        };

        let tail_events = compact_raw_events(&raw_events);
        if !saw_finish {
            return Err(ProviderError::UpstreamProtocol(
                "normalized response ended before a finish event".to_string(),
            ));
        }
        let response_id = response_id.ok_or_else(|| {
            ProviderError::UpstreamProtocol(
                "normalized response finish event did not provide a response id".to_string(),
            )
        })?;

        Ok(AssistantResponse {
            content: content_parts.join(""),
            tool_calls,
            finish_reason,
            usage,
            reasoning_content,
            reasoning_items: (!reasoning_items.is_empty()).then_some(reasoning_items),
            raw: Some(json!({"events": tail_events})),
            response_id: Some(response_id),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_chat_stream_for_resolved_model_with_controls(
        &self,
        messages: &[Message],
        tools: Option<&[ToolSchema]>,
        temperature: Option<f64>,
        reasoning_effort: Option<&str>,
        max_tokens: Option<i64>,
        stop: Option<&[String]>,
        prompt_cache_key: Option<&str>,
        subagent: Option<&str>,
        memgen_request: Option<bool>,
        previous_response_id: Option<&str>,
        resolved: ResolvedModel,
        tool_choice: Option<&Value>,
        service_tier: Option<&str>,
        text: Option<&Value>,
        client_metadata: Option<&ClientMetadata>,
        codex_metadata: Option<bool>,
        responses_lite: Option<&Value>,
        parallel_tool_calls: Option<bool>,
        controls: &GenerationControls,
    ) -> Result<PreparedChatStream, ProviderError> {
        validate_private_request_controls(temperature, max_tokens, stop)?;
        let request = self.responses_payload_with_controls(
            messages,
            tools,
            reasoning_effort,
            stop,
            prompt_cache_key,
            max_tokens,
            previous_response_id,
            &resolved,
            tool_choice,
            service_tier,
            text,
            client_metadata,
            codex_metadata,
            responses_lite,
            parallel_tool_calls,
            controls,
        )?;

        let mut extra_headers: HashMap<String, String> = HashMap::new();
        if request.use_responses_lite {
            extra_headers.insert(LITE_HEADER_NAME.to_string(), LITE_HEADER_VALUE.to_string());
        }
        if let Some(sa) = subagent {
            if sa.is_empty() || !sa.bytes().all(|byte| (0x21..=0x7e).contains(&byte)) {
                return Err(ProviderError::InvalidRequest(
                    "subagent must contain only visible ASCII characters without spaces"
                        .to_string(),
                ));
            }
            extra_headers.insert("x-openai-subagent".to_string(), sa.to_string());
        }
        if let Some(mg) = memgen_request {
            extra_headers.insert(
                "x-openai-memgen-request".to_string(),
                if mg { "true" } else { "false" }.to_string(),
            );
        }
        let _ = self.headers_for_account(&request.account_id, &request.client_version)?;

        Ok(PreparedChatStream {
            request,
            extra_headers,
            cancellation: None,
            delivery: None,
        })
    }

    pub fn stream_prepared_chat<F>(
        &self,
        prepared: PreparedChatStream,
        mut emit: F,
    ) -> Result<(), ProviderError>
    where
        F: FnMut(Value) -> Result<(), ProviderError>,
    {
        let account_id = prepared.request.account_id.clone();
        let client_version = prepared.request.client_version.clone();
        let mut model_slug = prepared
            .request
            .payload
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let mut state = ChatStreamState::default();

        self.request_sse_each(
            "/responses",
            &prepared.request.payload,
            Some(&prepared.extra_headers),
            &account_id,
            &client_version,
            prepared.cancellation.clone(),
            |mut event| {
                match event["type"].as_str().unwrap() {
                    "response.output_item.added" => {
                        if let Some(item) = event.get("item") {
                            if item.get("type").and_then(Value::as_str) == Some("reasoning") {
                                if state.active_reasoning_item_id.is_some()
                                    || state.current_item_delta_id.is_some()
                                    || state.current_item_saw_summary_delta
                                    || state.current_item_saw_raw_delta
                                {
                                    return Err(ProviderError::UpstreamProtocol(
                                        "overlapping reasoning output items are not supported"
                                            .to_string(),
                                    ));
                                }
                                state.active_reasoning_item_id = item
                                    .get("id")
                                    .and_then(Value::as_str)
                                    .filter(|id| !id.is_empty())
                                    .map(str::to_string);
                            }
                        }
                    }
                    "response.output_text.delta" => {
                        let delta = event.get("delta").and_then(Value::as_str).ok_or_else(|| {
                            ProviderError::UpstreamProtocol(
                                "response.output_text.delta requires a string delta".to_string(),
                            )
                        })?;
                        if !delta.is_empty() {
                            state.saw_text_delta = true;
                            state.text_parts.push(delta.to_string());
                            emit(json!({"type": "content", "text": delta}))?;
                        }
                    }
                    "response.output_item.done" => {
                        let item = event.get("item").ok_or_else(|| {
                            ProviderError::UpstreamProtocol(
                                "response.output_item.done must contain an object item".to_string(),
                            )
                        })?;
                        if item.get("type").and_then(Value::as_str)
                            == Some("image_generation_call")
                        {
                            return Err(ProviderError::UpstreamProtocol(
                                "image_generation_call cannot be represented by normal chat"
                                    .to_string(),
                            ));
                        }
                        let tool_call = tool_call_from_response_item(item)?;
                        if let Some(tc) = &tool_call {
                            if !state.tool_call_ids.insert(tc.id.clone()) {
                                return Err(ProviderError::UpstreamProtocol(format!(
                                    "provider response contains duplicate call_id {:?}",
                                    tc.id
                                )));
                            }
                        }
                        state.final_output.push(item.clone());
                        if item.get("type").and_then(Value::as_str) == Some("reasoning") {
                            let done_id = item
                                .get("id")
                                .and_then(Value::as_str)
                                .filter(|id| !id.is_empty());
                            if let Some(active_id) = state.active_reasoning_item_id.as_deref() {
                                if done_id != Some(active_id) {
                                    return Err(ProviderError::UpstreamProtocol(
                                        "response.output_item.done reasoning id does not match response.output_item.added id"
                                            .to_string(),
                                    ));
                                }
                            }
                            if let Some(delta_id) = state.current_item_delta_id.as_deref() {
                                if done_id != Some(delta_id) {
                                    return Err(ProviderError::UpstreamProtocol(
                                        "response.output_item.done reasoning id does not match streamed reasoning delta item_id"
                                            .to_string(),
                                    ));
                                }
                            }
                            let (item_summary, item_raw) =
                                reasoning_parts_from_response_items(std::slice::from_ref(item))
                                    .map_err(ProviderError::UpstreamProtocol)?;
                            if state.current_item_saw_summary_delta {
                                if state.current_item_summary_parts.join("") != item_summary {
                                    return Err(ProviderError::UpstreamProtocol(
                                        "response.completed reasoning summary does not match streamed reasoning summary"
                                            .to_string(),
                                    ));
                                }
                            } else if !item_summary.is_empty() {
                                if !state.reasoning_summary_parts.is_empty() {
                                    let mut break_event = json!({
                                        "type": "reasoning_section_break",
                                    });
                                    if let Some(id) = done_id {
                                        break_event
                                            .as_object_mut()
                                            .unwrap()
                                            .insert("item_id".to_string(), Value::String(id.to_string()));
                                    }
                                    emit(break_event)?;
                                }
                                state.saw_reasoning_summary_delta = true;
                                state.reasoning_summary_parts.push(item_summary.clone());
                                let mut delta_event = json!({
                                    "type": "reasoning_delta",
                                    "text": item_summary,
                                });
                                if let Some(id) = done_id {
                                    delta_event
                                        .as_object_mut()
                                        .unwrap()
                                        .insert("item_id".to_string(), Value::String(id.to_string()));
                                }
                                emit(delta_event)?;
                            }
                            if state.current_item_saw_raw_delta {
                                if state.current_item_raw_parts.join("") != item_raw {
                                    return Err(ProviderError::UpstreamProtocol(
                                        "response.completed reasoning content does not match streamed reasoning content"
                                            .to_string(),
                                    ));
                                }
                            } else if !item_raw.is_empty() {
                                state.saw_reasoning_raw_delta = true;
                                state.reasoning_raw_parts.push(item_raw.clone());
                                let mut raw_event = json!({
                                    "type": "reasoning_raw_delta",
                                    "text": item_raw,
                                });
                                if let Some(id) = done_id {
                                    raw_event
                                        .as_object_mut()
                                        .unwrap()
                                        .insert("item_id".to_string(), Value::String(id.to_string()));
                                }
                                emit(raw_event)?;
                            }
                            emit(json!({
                                "type": "reasoning_item",
                                "item": item,
                                "model": model_slug,
                            }))?;
                            state.active_reasoning_item_id = None;
                            state.current_item_delta_id = None;
                            state.current_item_summary_parts.clear();
                            state.current_item_raw_parts.clear();
                            state.current_item_saw_summary_delta = false;
                            state.current_item_saw_raw_delta = false;
                        }
                        if let Some(tc) = tool_call {
                            state.emitted_tool_call = true;
                            emit(json!({
                                "type": "tool_call",
                                "id": tc.id,
                                "name": tc.name,
                                "arguments": tc.arguments,
                            }))?;
                        }
                        if let Some(web_search) = web_search_event_from_response_item(item)? {
                            state.emitted_web_search = true;
                            emit(web_search)?;
                        }
                    }
                    "response.reasoning_summary_part.added" => {
                        let effective_item_id = resolve_streamed_reasoning_item_id(
                            &event,
                            &state.active_reasoning_item_id,
                            &mut state.current_item_delta_id,
                        )?;
                        let mut section_event = json!({
                            "type": "reasoning_section_break",
                            "summary_index": event.get("summary_index"),
                        });
                        if let Some(item_id) = effective_item_id {
                            section_event
                                .as_object_mut()
                                .unwrap()
                                .insert("item_id".to_string(), Value::String(item_id));
                        }
                        emit(section_event)?;
                    }
                    "response.reasoning_summary_text.delta" => {
                        let delta = event.get("delta").and_then(Value::as_str).ok_or_else(|| {
                            ProviderError::UpstreamProtocol(
                                "response.reasoning_summary_text.delta requires a string delta"
                                    .to_string(),
                            )
                        })?;
                        let effective_item_id = resolve_streamed_reasoning_item_id(
                            &event,
                            &state.active_reasoning_item_id,
                            &mut state.current_item_delta_id,
                        )?;
                        state.saw_reasoning_summary_delta = true;
                        state.reasoning_summary_parts.push(delta.to_string());
                        state.current_item_saw_summary_delta = true;
                        state.current_item_summary_parts.push(delta.to_string());
                        if !delta.is_empty() {
                            let mut delta_event = json!({
                                "type": "reasoning_delta",
                                "text": delta,
                                "summary_index": event.get("summary_index"),
                            });
                            if let Some(item_id) = effective_item_id {
                                delta_event
                                    .as_object_mut()
                                    .unwrap()
                                    .insert("item_id".to_string(), Value::String(item_id));
                            }
                            emit(delta_event)?;
                        }
                    }
                    "response.reasoning_text.delta" => {
                        let delta = event.get("delta").and_then(Value::as_str).ok_or_else(|| {
                            ProviderError::UpstreamProtocol(
                                "response.reasoning_text.delta requires a string delta".to_string(),
                            )
                        })?;
                        let effective_item_id = resolve_streamed_reasoning_item_id(
                            &event,
                            &state.active_reasoning_item_id,
                            &mut state.current_item_delta_id,
                        )?;
                        state.saw_reasoning_raw_delta = true;
                        state.reasoning_raw_parts.push(delta.to_string());
                        state.current_item_saw_raw_delta = true;
                        state.current_item_raw_parts.push(delta.to_string());
                        if !delta.is_empty() {
                            let mut raw_event = json!({
                                "type": "reasoning_raw_delta",
                                "text": delta,
                                "content_index": event.get("content_index"),
                            });
                            if let Some(item_id) = effective_item_id {
                                raw_event
                                    .as_object_mut()
                                    .unwrap()
                                    .insert("item_id".to_string(), Value::String(item_id));
                            }
                            emit(raw_event)?;
                        }
                    }
                    "response.incomplete" => {
                        return Err(ProviderError::UpstreamTransport(response_failure_message(
                            &event,
                            "incomplete",
                        )));
                    }
                    "response.completed" => {
                        if state.active_reasoning_item_id.is_some() {
                            return Err(ProviderError::UpstreamProtocol(
                                "response.completed arrived before active reasoning output item completed"
                                    .to_string(),
                            ));
                        }
                        // emit_sse_block already validated the completed response.
                        let response = event["response"].as_object_mut().unwrap();
                        let response_id = response["id"].as_str().unwrap().to_owned();
                        if let Some(model) = response.get("model").and_then(Value::as_str) {
                            model.clone_into(&mut model_slug);
                        }
                        let end_turn = response.get("end_turn").and_then(Value::as_bool);
                        let final_text = text_from_response_items(&state.final_output)?;
                        if state.saw_text_delta {
                            if state.text_parts.join("") != final_text {
                                return Err(ProviderError::UpstreamProtocol(
                                    "response.completed output text does not match streamed output text"
                                        .to_string(),
                                ));
                            }
                        } else {
                            if !final_text.is_empty() {
                                state.saw_text_delta = true;
                                state.text_parts.push(final_text.clone());
                                emit(json!({"type": "content", "text": final_text}))?;
                            }
                        }
                        let (completed_summary, completed_raw) =
                            reasoning_parts_from_response_items(&state.final_output)
                                .map_err(ProviderError::UpstreamProtocol)?;
                        if state.saw_reasoning_summary_delta {
                            if state.reasoning_summary_parts.join("") != completed_summary {
                                return Err(ProviderError::UpstreamProtocol(
                                    "response.completed reasoning summary does not match streamed reasoning summary"
                                        .to_string(),
                                ));
                            }
                        } else if !completed_summary.is_empty() {
                            state.reasoning_summary_parts.push(completed_summary.clone());
                            emit(json!({
                                "type": "reasoning_delta",
                                "text": completed_summary,
                            }))?;
                        }
                        if state.saw_reasoning_raw_delta {
                            if state.reasoning_raw_parts.join("") != completed_raw {
                                return Err(ProviderError::UpstreamProtocol(
                                    "response.completed reasoning content does not match streamed reasoning content"
                                        .to_string(),
                                ));
                            }
                        } else if !completed_raw.is_empty() {
                            state.reasoning_raw_parts.push(completed_raw.clone());
                            emit(json!({
                                "type": "reasoning_raw_delta",
                                "text": completed_raw,
                            }))?;
                        }
                        let reasoning_joined = state.reasoning_summary_parts.join("")
                            + &state.reasoning_raw_parts.join("");
                        let finish_reason = if state.emitted_tool_call {
                            Some("tool_calls")
                        } else if end_turn == Some(false) {
                            None
                        } else {
                            Some("stop")
                        };
                        let mut finish = json!({
                            "type": "finish",
                            "finish_reason": finish_reason,
                            "reasoning_content": if reasoning_joined.is_empty() { Value::Null } else { Value::String(reasoning_joined) },
                            "response_id": response_id,
                        });
                        if let Some(usage) = response.shift_remove("usage").filter(|v| !v.is_null()) {
                            finish["usage"] = usage;
                        }
                        state.pending_finish = Some((response_id, finish));
                    }
                    _ => {}
                }
                Ok(())
            },
        )?;

        let (response_id, finish) = state.pending_finish.ok_or_else(|| {
            ProviderError::UpstreamProtocol(
                "ChatGPT OAuth response stream ended before response.completed".to_string(),
            )
        })?;
        check_sse_active(prepared.cancellation.as_deref())?;
        emit(finish)?;
        prepared.finish(
            &self.response_chains,
            response_id,
            state.final_output,
            model_slug,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_image_for_resolved_model_with_controls(
        &self,
        prompt: &str,
        reference_images: &[Value],
        size: Option<&str>,
        reasoning_effort: Option<&str>,
        resolved: ResolvedModel,
        responses_lite: Option<&Value>,
        controls: &GenerationControls,
    ) -> Result<Vec<Value>, ProviderError> {
        validate_generate_image_input(prompt, reference_images, size)?;
        if !resolved
            .model
            .input_modalities
            .iter()
            .any(|modality| modality == "image")
        {
            return Err(ProviderError::InvalidRequest(
                "image generation is not supported by the requested model".to_string(),
            ));
        }

        let mut content: Vec<Value> = vec![json!({"type": "input_text", "text": prompt})];
        let validated = validate_image_content_values(reference_images)?;
        content.extend(validated);

        let mut payload = json!({
            "model": resolved.model.slug,
            "instructions": "Use the image_generation tool to create the requested image. Return the generated image through an image_generation_call result.",
            "input": [{"type": "message", "role": "user", "content": content}],
            "tools": [{"type": "image_generation", "output_format": "png"}],
            "tool_choice": "auto",
            "parallel_tool_calls": false,
            "stream": true,
            "store": false,
            "include": [],
        });

        set_reasoning_payload_with_options(
            payload.as_object_mut().unwrap(),
            reasoning_effort,
            controls.reasoning.as_ref(),
        )?;
        apply_generation_controls(
            payload.as_object_mut().unwrap(),
            &resolved.model.slug,
            controls,
        )?;
        let merged_text = merge_text_verbosity(None, controls.verbosity.as_deref())?;
        let request = finalize_responses_request_with_reasoning_controls(
            payload,
            HashMap::new(),
            &resolved,
            responses_lite,
            merged_text.as_ref(),
            None,
            if reasoning_effort.is_some() || controls.reasoning.is_some() {
                ResponsesEndpointKind::Standard
            } else {
                // The backend treats implicit text-model effort as image complexity.
                ResponsesEndpointKind::ImageGenerationWithoutReasoning
            },
            controls.reasoning_summary.as_deref(),
            controls.allow_disabled_reasoning_fallback,
        )?;
        let output_items = self.collect_response_output_items(request)?;

        let generated = image_generations_from_response_items(&output_items)?;

        if generated.is_empty() {
            return Err(ProviderError::UpstreamProtocol(
                "image generation response returned no image_generation_call".to_string(),
            ));
        }

        Ok(generated)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inspect_image_values_for_resolved_model_with_controls(
        &self,
        prompt: &str,
        images: &[Value],
        reasoning_effort: Option<&str>,
        resolved: ResolvedModel,
        responses_lite: Option<&Value>,
        controls: &GenerationControls,
    ) -> Result<String, ProviderError> {
        validate_inspect_image_values_input(prompt, images)?;
        let mut content: Vec<Value> = vec![json!({"type": "input_text", "text": prompt})];
        content.extend(validate_image_content_values(images)?);
        let mut payload = json!({
            "model": resolved.model.slug,
            "instructions": "Inspect the attached image(s) and answer the user's review prompt directly.",
            "input": [{"type": "message", "role": "user", "content": content}],
            "tools": [],
            "tool_choice": "auto",
            "parallel_tool_calls": false,
            "stream": true,
            "store": false,
            "include": [],
        });
        set_reasoning_payload_with_options(
            payload.as_object_mut().unwrap(),
            reasoning_effort,
            controls.reasoning.as_ref(),
        )?;
        apply_generation_controls(
            payload.as_object_mut().unwrap(),
            &resolved.model.slug,
            controls,
        )?;
        let merged_text = merge_text_verbosity(None, controls.verbosity.as_deref())?;
        let request = finalize_responses_request_with_reasoning_controls(
            payload,
            HashMap::new(),
            &resolved,
            responses_lite,
            merged_text.as_ref(),
            None,
            ResponsesEndpointKind::Standard,
            controls.reasoning_summary.as_deref(),
            controls.allow_disabled_reasoning_fallback,
        )?;
        let output_items = self.collect_response_output_items(request)?;
        let text = inspection_text_from_response_items(&output_items)?;
        if text.is_empty() {
            return Err(ProviderError::UpstreamProtocol(
                "image inspection response returned empty content".to_string(),
            ));
        }
        Ok(text)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compact_messages_for_resolved_model_with_controls(
        &self,
        messages: &[Message],
        tools: Option<&[ToolSchema]>,
        reasoning_effort: Option<&str>,
        resolved: ResolvedModel,
        responses_lite: Option<&Value>,
        controls: &CompactControls,
    ) -> Result<String, ProviderError> {
        let (base_instructions, input_items) =
            split_instructions_and_input_for_model(messages, Some(&resolved.model.slug))?;
        let tools_payload: Vec<Value> = match tools {
            Some(tools) => tools
                .iter()
                .map(tool_schema_to_response_dict)
                .collect::<Result<_, _>>()?,
            None => Vec::new(),
        };
        let input = self.response_chains.replay_input(
            &resolved.snapshot.key.account_id,
            controls.previous_response_id.as_deref(),
            resolved.model.comp_hash.as_deref(),
            input_items,
        )?;
        let mut payload = json!({
            "model": resolved.model.slug,
            "input": input.items,
            "tools": tools_payload,
            "parallel_tool_calls": false,
        });
        if !base_instructions.is_empty() {
            payload
                .as_object_mut()
                .unwrap()
                .insert("instructions".to_string(), Value::String(base_instructions));
        }

        set_reasoning_payload(payload.as_object_mut().unwrap(), reasoning_effort)?;
        if let Some(key) = resolve_prompt_cache_key(controls.prompt_cache_key.as_deref(), None)? {
            payload["prompt_cache_key"] = Value::String(key);
        }
        let generation_controls = GenerationControls {
            prompt_cache_options: controls.prompt_cache_options.clone(),
            reasoning_summary: controls.reasoning_summary.clone(),
            allow_disabled_reasoning_fallback: controls.allow_disabled_reasoning_fallback,
            ..GenerationControls::default()
        };
        apply_generation_controls(
            payload.as_object_mut().unwrap(),
            &resolved.model.slug,
            &generation_controls,
        )?;
        let merged_text =
            merge_text_verbosity(controls.text.as_ref(), controls.verbosity.as_deref())?;
        let request = finalize_responses_request_with_reasoning_controls(
            payload,
            input.verified_sources,
            &resolved,
            responses_lite,
            merged_text.as_ref(),
            controls.service_tier.as_deref(),
            ResponsesEndpointKind::Compact,
            controls.reasoning_summary.as_deref(),
            controls.allow_disabled_reasoning_fallback,
        )?;
        let extra_headers = responses_lite_headers(request.use_responses_lite);
        let data = self.post_json(
            "/responses/compact",
            &request.payload,
            Some(&extra_headers),
            &request.account_id,
            &request.client_version,
        )?;

        let output = data
            .get("output")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                ProviderError::UpstreamProtocol(
                    "remote compact response missing output array".to_string(),
                )
            })?;

        let compacted_history = filter_compacted_history_items(output)?;
        let serialized = serde_json::to_string(&compacted_history).unwrap();
        Ok(format!("{}\n{}", REMOTE_COMPACTION_MARKER, serialized))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_native_responses_stream(
        &self,
        input: &Value,
        instructions: Option<&str>,
        tools: Option<&[Value]>,
        tool_choice: Option<&Value>,
        parallel_tool_calls: Option<bool>,
        reasoning_effort: Option<&str>,
        prompt_cache_key: Option<&str>,
        subagent: Option<&str>,
        memgen_request: Option<bool>,
        previous_response_id: Option<&str>,
        resolved: ResolvedModel,
        service_tier: Option<&str>,
        text: Option<&Value>,
        client_metadata: Option<&ClientMetadata>,
        codex_metadata: Option<bool>,
        responses_lite: Option<&Value>,
        include: Option<&[String]>,
        controls: &GenerationControls,
    ) -> Result<PreparedChatStream, ProviderError> {
        validate_normalized_tool_choice(tool_choice)?;
        validate_client_metadata_reserved_keys(client_metadata)?;
        let input = self.response_chains.replay_input(
            &resolved.snapshot.key.account_id,
            previous_response_id,
            resolved.model.comp_hash.as_deref(),
            normalize_native_responses_input(input, previous_response_id.is_some())?,
        )?;
        let tools_array = normalize_native_responses_tools(tools)?;

        let lite = use_responses_lite(&resolved.model, responses_lite)
            .map_err(ProviderError::InvalidRequest)?;
        let parallel_tool_calls = should_enable_parallel_tool_calls(parallel_tool_calls, lite)
            .map_err(ProviderError::InvalidRequest)?;
        let mut seen = HashSet::new();
        let include_values: Vec<_> = include
            .unwrap_or_default()
            .iter()
            .filter(|item| seen.insert(*item))
            .collect();

        let mut payload = json!({
            "model": resolved.model.slug,
            "input": input.items,
            "tools": tools_array,
            "tool_choice": tool_choice.cloned().unwrap_or(json!("auto")),
            "parallel_tool_calls": parallel_tool_calls,
            "stream": true,
            "store": false,
            "include": include_values,
        });
        if let Some(inst) = instructions.filter(|s| !s.is_empty()) {
            payload
                .as_object_mut()
                .unwrap()
                .insert("instructions".to_string(), Value::String(inst.to_string()));
        }
        if tools_array
            .iter()
            .any(|tool| tool.get("type").and_then(Value::as_str) == Some("web_search"))
        {
            let include_arr = payload
                .get_mut("include")
                .and_then(Value::as_array_mut)
                .expect("include literal must be an array");
            if !include_arr
                .iter()
                .any(|item| item.as_str() == Some("web_search_call.action.sources"))
            {
                include_arr.push(Value::String("web_search_call.action.sources".to_string()));
            }
        }
        set_session_fields(
            &mut payload,
            prompt_cache_key,
            client_metadata,
            codex_metadata,
            self.auth_json_path.as_deref(),
        )?;

        set_reasoning_payload_with_options(
            payload.as_object_mut().unwrap(),
            reasoning_effort,
            controls.reasoning.as_ref(),
        )?;
        apply_generation_controls(
            payload.as_object_mut().unwrap(),
            &resolved.model.slug,
            controls,
        )?;
        let merged_text = merge_text_verbosity(text, controls.verbosity.as_deref())?;
        let request = finalize_responses_request_with_reasoning_controls(
            payload,
            input.verified_sources,
            &resolved,
            responses_lite,
            merged_text.as_ref(),
            service_tier,
            ResponsesEndpointKind::Standard,
            controls.reasoning_summary.as_deref(),
            controls.allow_disabled_reasoning_fallback,
        )?;

        let mut extra_headers: HashMap<String, String> = HashMap::new();
        if request.use_responses_lite {
            extra_headers.insert(LITE_HEADER_NAME.to_string(), LITE_HEADER_VALUE.to_string());
        }
        if let Some(sa) = subagent {
            if sa.is_empty() || !sa.bytes().all(|byte| (0x21..=0x7e).contains(&byte)) {
                return Err(ProviderError::InvalidRequest(
                    "subagent must contain only visible ASCII characters without spaces"
                        .to_string(),
                ));
            }
            extra_headers.insert("x-openai-subagent".to_string(), sa.to_string());
        }
        if let Some(mg) = memgen_request {
            extra_headers.insert(
                "x-openai-memgen-request".to_string(),
                if mg { "true" } else { "false" }.to_string(),
            );
        }
        let _ = self.headers_for_account(&request.account_id, &request.client_version)?;

        Ok(PreparedChatStream {
            request,
            extra_headers,
            cancellation: None,
            delivery: None,
        })
    }

    pub fn stream_prepared_native_responses<F>(
        &self,
        prepared: PreparedChatStream,
        mut emit: F,
    ) -> Result<(), ProviderError>
    where
        F: FnMut(Value) -> Result<(), ProviderError>,
    {
        let account_id = prepared.request.account_id.clone();
        let client_version = prepared.request.client_version.clone();
        let model_slug = prepared
            .request
            .payload
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let mut done = BTreeMap::new();
        let mut completion = None;

        self.request_sse_each(
            "/responses",
            &prepared.request.payload,
            Some(&prepared.extra_headers),
            &account_id,
            &client_version,
            prepared.cancellation.clone(),
            |mut event| {
                if let Some(committed_output) =
                    reconcile_native_response_event(&mut event, &mut done)?
                {
                    let response = event["response"].as_object_mut().unwrap();
                    for (key, default) in [
                        ("object", "response"),
                        ("status", "completed"),
                        ("model", model_slug.as_str()),
                    ] {
                        if response.get(key).is_none_or(Value::is_null) {
                            response.insert(key.to_owned(), Value::String(default.to_owned()));
                        }
                    }
                    let id = response["id"].as_str().unwrap().to_owned();
                    let model = response["model"].as_str().unwrap().to_owned();
                    check_sse_active(prepared.cancellation.as_deref())?;
                    completion = Some((id, committed_output, model));
                }
                emit(event)
            },
        )?;
        let (id, output, model) = completion.ok_or_else(|| {
            ProviderError::UpstreamProtocol(
                "ChatGPT OAuth response stream ended before response.completed".to_string(),
            )
        })?;
        prepared.finish(&self.response_chains, id, output, model)
    }

    pub fn create_native_response(
        &self,
        prepared: PreparedChatStream,
    ) -> Result<Value, ProviderError> {
        let mut completed_response: Option<Value> = None;
        self.stream_prepared_native_responses(prepared, |event| {
            if event.get("type").and_then(Value::as_str) == Some("response.completed") {
                completed_response = event.get("response").cloned();
            }
            Ok(())
        })?;
        let mut response = completed_response.ok_or_else(|| {
            ProviderError::UpstreamProtocol(
                "ChatGPT OAuth response stream ended before response.completed".to_string(),
            )
        })?;
        if let Some(obj) = response.as_object_mut() {
            if !obj.get("output_text").is_some_and(Value::is_string) {
                let output_slice = obj
                    .get("output")
                    .and_then(Value::as_array)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let output_text = text_from_response_items(output_slice)?;
                obj.insert("output_text".to_string(), Value::String(output_text));
            }
        }
        Ok(response)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compact_native_responses(
        &self,
        input: &Value,
        instructions: Option<&str>,
        tools: Option<&[Value]>,
        parallel_tool_calls: Option<bool>,
        reasoning_effort: Option<&str>,
        resolved: ResolvedModel,
        responses_lite: Option<&Value>,
        controls: &CompactControls,
    ) -> Result<Value, ProviderError> {
        let input = self.response_chains.replay_input(
            &resolved.snapshot.key.account_id,
            controls.previous_response_id.as_deref(),
            resolved.model.comp_hash.as_deref(),
            normalize_native_responses_input(input, controls.previous_response_id.is_some())?,
        )?;
        let tools_array = normalize_native_responses_tools(tools)?;
        let mut payload = json!({
            "model": resolved.model.slug,
            "input": input.items,
            "tools": tools_array,
            "parallel_tool_calls": parallel_tool_calls == Some(true),
        });
        if let Some(inst) = instructions.filter(|s| !s.is_empty()) {
            payload
                .as_object_mut()
                .unwrap()
                .insert("instructions".to_string(), Value::String(inst.to_string()));
        }
        set_reasoning_payload(payload.as_object_mut().unwrap(), reasoning_effort)?;
        if let Some(key) = resolve_prompt_cache_key(controls.prompt_cache_key.as_deref(), None)? {
            payload["prompt_cache_key"] = Value::String(key);
        }
        let generation_controls = GenerationControls {
            prompt_cache_options: controls.prompt_cache_options.clone(),
            reasoning_summary: controls.reasoning_summary.clone(),
            allow_disabled_reasoning_fallback: controls.allow_disabled_reasoning_fallback,
            ..GenerationControls::default()
        };
        apply_generation_controls(
            payload.as_object_mut().unwrap(),
            &resolved.model.slug,
            &generation_controls,
        )?;
        let merged_text =
            merge_text_verbosity(controls.text.as_ref(), controls.verbosity.as_deref())?;
        let request = finalize_responses_request_with_reasoning_controls(
            payload,
            input.verified_sources,
            &resolved,
            responses_lite,
            merged_text.as_ref(),
            controls.service_tier.as_deref(),
            ResponsesEndpointKind::Compact,
            controls.reasoning_summary.as_deref(),
            controls.allow_disabled_reasoning_fallback,
        )?;
        let extra_headers = responses_lite_headers(request.use_responses_lite);
        let mut data = self.post_json(
            "/responses/compact",
            &request.payload,
            Some(&extra_headers),
            &request.account_id,
            &request.client_version,
        )?;
        let output = data
            .get("output")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                ProviderError::UpstreamProtocol(
                    "remote compact response missing output array".to_string(),
                )
            })?;
        let mut compacted_output = Vec::with_capacity(output.len());
        for (index, item) in output.iter().enumerate() {
            let obj = item.as_object().ok_or_else(|| {
                ProviderError::UpstreamProtocol(format!(
                    "remote compact output item {index} must be an object"
                ))
            })?;
            validate_compacted_history_item(obj, index)?;
            compacted_output.push(item.clone());
        }
        if let Some(obj) = data.as_object_mut() {
            if !obj.contains_key("object") {
                obj.insert(
                    "object".to_string(),
                    Value::String("response.compaction".to_string()),
                );
            }
            obj.insert("output".to_string(), Value::Array(compacted_output));
        }
        Ok(data)
    }

    fn collect_response_output_items(
        &self,
        request: FinalizedResponsesRequest,
    ) -> Result<Vec<Value>, ProviderError> {
        let mut output_items: Vec<Value> = Vec::new();
        let mut completed_response: Option<&Value> = None;

        let extra_headers = responses_lite_headers(request.use_responses_lite);
        let events = self.post_sse(
            "/responses",
            &request.payload,
            Some(&extra_headers),
            &request.account_id,
            &request.client_version,
        )?;
        for event in &events {
            let typ = event.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match typ {
                "response.output_item.done" => {
                    if let Some(item) = event.get("item") {
                        if item.is_object() {
                            output_items.push(item.clone());
                        }
                    }
                }
                "response.incomplete" => {
                    return Err(ProviderError::UpstreamTransport(response_failure_message(
                        event,
                        "incomplete",
                    )));
                }
                "response.completed" => {
                    completed_response = event.get("response");
                }
                _ => {}
            }
        }

        if completed_response.is_none() {
            return Err(ProviderError::UpstreamProtocol(
                "ChatGPT OAuth response stream ended before response.completed".to_string(),
            ));
        }
        Ok(output_items)
    }

    #[allow(clippy::too_many_arguments)]
    fn responses_payload_with_controls(
        &self,
        messages: &[Message],
        tools: Option<&[ToolSchema]>,
        reasoning_effort: Option<&str>,
        stop: Option<&[String]>,
        prompt_cache_key: Option<&str>,
        max_tokens: Option<i64>,
        previous_response_id: Option<&str>,
        resolved: &ResolvedModel,
        tool_choice: Option<&Value>,
        service_tier: Option<&str>,
        text: Option<&Value>,
        client_metadata: Option<&ClientMetadata>,
        codex_metadata: Option<bool>,
        responses_lite: Option<&Value>,
        parallel_tool_calls: Option<bool>,
        controls: &GenerationControls,
    ) -> Result<FinalizedResponsesRequest, ProviderError> {
        validate_private_request_controls(None, max_tokens, stop)?;
        validate_normalized_tool_choice(tool_choice)?;
        validate_client_metadata_reserved_keys(client_metadata)?;
        let (instructions, input_items) =
            split_instructions_and_input_with_options(messages, Some(&resolved.model.slug), true)?;

        let tools_array: Vec<Value> = match tools {
            Some(ts) => ts
                .iter()
                .map(tool_schema_to_response_dict)
                .collect::<Result<_, _>>()?,
            None => vec![],
        };
        let input = self.response_chains.replay_input(
            &resolved.snapshot.key.account_id,
            previous_response_id,
            resolved.model.comp_hash.as_deref(),
            input_items,
        )?;

        let lite = use_responses_lite(&resolved.model, responses_lite)
            .map_err(ProviderError::InvalidRequest)?;
        let parallel_tool_calls = should_enable_parallel_tool_calls(parallel_tool_calls, lite)
            .map_err(ProviderError::InvalidRequest)?;

        let mut payload = json!({
            "model": resolved.model.slug,
            "input": input.items,
            "tools": tools_array,
            "tool_choice": tool_choice.cloned().unwrap_or(json!("auto")),
            "parallel_tool_calls": parallel_tool_calls,
            "stream": true,
            "store": false,
            "include": [],
        });
        if !instructions.is_empty() {
            payload
                .as_object_mut()
                .unwrap()
                .insert("instructions".to_string(), Value::String(instructions));
        }
        if tools_array
            .iter()
            .any(|tool| tool.get("type").and_then(|v| v.as_str()) == Some("web_search"))
        {
            payload.as_object_mut().unwrap().insert(
                "include".to_string(),
                json!(["web_search_call.action.sources"]),
            );
        }

        set_session_fields(
            &mut payload,
            prompt_cache_key,
            client_metadata,
            codex_metadata,
            self.auth_json_path.as_deref(),
        )?;

        set_reasoning_payload_with_options(
            payload.as_object_mut().unwrap(),
            reasoning_effort,
            controls.reasoning.as_ref(),
        )?;
        apply_generation_controls(
            payload.as_object_mut().unwrap(),
            &resolved.model.slug,
            controls,
        )?;
        let merged_text = merge_text_verbosity(text, controls.verbosity.as_deref())?;
        let request = finalize_responses_request_with_reasoning_controls(
            payload,
            input.verified_sources,
            resolved,
            responses_lite,
            merged_text.as_ref(),
            service_tier,
            ResponsesEndpointKind::Standard,
            controls.reasoning_summary.as_deref(),
            controls.allow_disabled_reasoning_fallback,
        )?;
        Ok(request)
    }

    fn headers(
        &self,
        client_version: &str,
    ) -> Result<(HashMap<String, String>, ChatGPTTokenData), ProviderError> {
        let token = auth::token_for_request(self.auth_json_path.as_deref())?;
        let headers = headers_for_token(&token, client_version)?;
        Ok((headers, token))
    }

    fn headers_for_account(
        &self,
        expected_account_id: &str,
        client_version: &str,
    ) -> Result<(HashMap<String, String>, ChatGPTTokenData), ProviderError> {
        let (headers, token) = self.headers(client_version)?;
        if token.account_id != expected_account_id {
            return Err(ProviderError::Auth(AuthError::Refresh(
                "ChatGPT OAuth account changed after model resolution".to_string(),
            )));
        }
        Ok((headers, token))
    }

    fn observe_models_etag(
        &self,
        token: &ChatGPTTokenData,
        headers: &reqwest::header::HeaderMap,
        client_version: &str,
    ) -> Result<(), ProviderError> {
        let Some(etag) = optional_header_text(headers, "x-models-etag") else {
            return Ok(());
        };
        self.model_catalog
            .observe_etag(
                &CatalogKey {
                    account_id: token.account_id.clone(),
                    base_url: self.base_url.clone(),
                    client_version: client_version.to_string(),
                },
                Some(etag),
            )
            .map_err(|error| ProviderError::CatalogUnavailable(error.to_string()))
    }

    fn post_json(
        &self,
        path: &str,
        payload: &Value,
        extra_headers: Option<&HashMap<String, String>>,
        expected_account_id: &str,
        client_version: &str,
    ) -> Result<Value, ProviderError> {
        let raw = self.request_json(
            path,
            payload,
            extra_headers,
            expected_account_id,
            client_version,
        )?;
        let data = strict_json::parse_slice(&raw).map_err(|error| {
            ProviderError::UpstreamProtocol(format!(
                "ChatGPT OAuth response must be valid JSON: {error}"
            ))
        })?;
        if !data.is_object() {
            return Err(ProviderError::UpstreamProtocol(
                "ChatGPT OAuth response must be a JSON object".to_string(),
            ));
        }
        Ok(data)
    }

    fn post_sse(
        &self,
        path: &str,
        payload: &Value,
        extra_headers: Option<&HashMap<String, String>>,
        expected_account_id: &str,
        client_version: &str,
    ) -> Result<Vec<Value>, ProviderError> {
        self.request_sse(
            path,
            payload,
            extra_headers,
            expected_account_id,
            client_version,
        )
    }

    fn request_sse(
        &self,
        path: &str,
        payload: &Value,
        extra_headers: Option<&HashMap<String, String>>,
        expected_account_id: &str,
        client_version: &str,
    ) -> Result<Vec<Value>, ProviderError> {
        let mut events = Vec::new();
        self.request_sse_each(
            path,
            payload,
            extra_headers,
            expected_account_id,
            client_version,
            None,
            |event| {
                events.push(event);
                Ok(())
            },
        )?;
        Ok(events)
    }

    #[allow(clippy::too_many_arguments)]
    fn request_sse_each<F>(
        &self,
        path: &str,
        payload: &Value,
        extra_headers: Option<&HashMap<String, String>>,
        expected_account_id: &str,
        client_version: &str,
        cancellation: Option<Arc<AtomicBool>>,
        mut on_event: F,
    ) -> Result<(), ProviderError>
    where
        F: FnMut(Value) -> Result<(), ProviderError>,
    {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| ProviderError::Request(error.to_string()))?;
        let mut terminal_event = None;
        runtime.block_on(async {
            for attempt in 0..2 {
                let auth_json_path = self.auth_json_path.clone();
                let expected_account_id = expected_account_id.to_string();
                let client_version_owned = client_version.to_string();
                let (mut headers, token) = tokio::task::spawn_blocking(move || {
                    let token = auth::token_for_request(auth_json_path.as_deref())?;
                    if token.account_id != expected_account_id {
                        return Err(ProviderError::Auth(AuthError::Refresh(
                            "ChatGPT OAuth account changed after model resolution".to_string(),
                        )));
                    }
                    let headers = headers_for_token(&token, &client_version_owned)?;
                    Ok((headers, token))
                })
                .await
                .map_err(|error| {
                    ProviderError::Request(format!("ChatGPT OAuth credential worker failed: {error}"))
                })??;
                headers.insert("Accept".to_string(), "text/event-stream".to_string());
                headers.extend(codex_session_headers(payload));
                if let Some(eh) = extra_headers {
                    for (key, value) in eh {
                        headers.insert(key.clone(), value.clone());
                    }
                }
                let token_values = [
                    token.access_token.as_str(),
                    token.refresh_token.as_str(),
                    token.id_token.as_str(),
                    token.account_id.as_str(),
                ];
                let body = serde_json::to_vec(payload).map_err(|error| {
                    ProviderError::InvalidRequest(format!(
                        "failed to serialize ChatGPT OAuth request: {error}"
                    ))
                })?;
                let client = reqwest::Client::builder()
                    .redirect(reqwest::redirect::Policy::none())
                    .connect_timeout(self.timeout)
                    .read_timeout(self.timeout)
                    .build()
                    .map_err(|error| ProviderError::Request(error.to_string()))?;
                let mut builder = client.post(format!("{}{}", self.base_url, path));
                for (key, value) in &headers {
                    builder = builder.header(key.as_str(), value.as_str());
                }
                let response = tokio::select! {
                    response = builder.body(body).send() => response,
                    () = wait_for_cancellation(cancellation.clone()) => {
                        return Err(ProviderError::Request(
                            "SSE downstream client disconnected".to_string(),
                        ));
                    }
                }.map_err(|error| {
                    ProviderError::UpstreamTransport(format!(
                        "ChatGPT OAuth request failed: {}",
                        auth::redact_text(&error.to_string(), &token_values)
                    ))
                })?;
                let status = response.status();
                if status == reqwest::StatusCode::UNAUTHORIZED && attempt == 0 {
                    tokio::task::spawn_blocking(move || auth::refresh_after_unauthorized(&token))
                        .await
                        .map_err(|error| {
                            ProviderError::Request(format!(
                                "ChatGPT OAuth refresh worker failed: {error}"
                            ))
                        })??;
                    continue;
                }
                if !status.is_success() {
                    let retry_after = auth::RetryAfter::from_headers(response.headers());
                    let body_text = tokio::select! {
                        body = tokio::time::timeout(self.timeout, response.text()) => body,
                        () = wait_for_cancellation(cancellation.clone()) => {
                            return Err(ProviderError::Request(
                                "SSE downstream client disconnected".to_string(),
                            ));
                        }
                    }
                    .map_err(|_| ProviderError::UpstreamHttp {
                        status: status.as_u16(),
                        retry_after: retry_after.clone(),
                        message: format!(
                            "ChatGPT OAuth request failed: HTTP {} and the error body exceeded its total timeout",
                            status.as_u16(),
                        ),
                    })?
                    .map_err(|error| {
                        ProviderError::UpstreamHttp {
                            status: status.as_u16(),
                            retry_after: retry_after.clone(),
                            message: format!(
                                "ChatGPT OAuth request failed: HTTP {} and could not read the error body: {}",
                                status.as_u16(),
                                auth::redact_text(&error.to_string(), &token_values)
                            ),
                        }
                    })?;
                    return Err(ProviderError::UpstreamHttp {
                        status: status.as_u16(),
                        retry_after,
                        message: format!(
                            "ChatGPT OAuth request failed: HTTP {}: {}",
                            status.as_u16(),
                            auth::redact_text(&body_text, &token_values)
                        ),
                    });
                }

                self.observe_models_etag(&token, response.headers(), client_version)?;
                let mut bytes_stream = response.bytes_stream();
                // A single read can hold multiple events, including response.completed.
                let mut on_event = |event, terminal| {
                    if terminal {
                        terminal_event = Some(event);
                        return Ok(());
                    }
                    check_sse_active(cancellation.as_deref())?;
                    on_event(event)
                };
                let mut raw_buffer = SseLines::default();
                let mut first_line = true;
                let mut block = Vec::<String>::new();
                loop {
                    let next = tokio::select! {
                        next = tokio::time::timeout(self.timeout, bytes_stream.next()) => next,
                        () = wait_for_cancellation(cancellation.clone()) => {
                            return Err(ProviderError::Request(
                                "SSE downstream client disconnected".to_string(),
                            ));
                        }
                    }
                        .map_err(|_| {
                            ProviderError::UpstreamTransport(
                                "ChatGPT OAuth SSE stream exceeded its idle timeout".to_string(),
                            )
                        })?;
                    let chunk = next.transpose().map_err(|error| {
                        ProviderError::UpstreamTransport(format!(
                            "ChatGPT OAuth SSE read failed: {}",
                            auth::redact_text(&error.to_string(), &token_values)
                        ))
                    })?;
                    // EOF terminates both a pending line and the last event block.
                    if consume_sse_chunk(&mut raw_buffer, chunk.as_deref().unwrap_or(b"\n"), |line| {
                        consume_sse_line(line, &mut first_line, &mut block, &token_values, &mut on_event)
                    })? {
                        return Ok(());
                    }
                    if chunk.is_none() {
                        emit_sse_block(&mut block, &token_values, &mut on_event)?;
                        return Ok(());
                    }
                }
            }
            unreachable!("ChatGPT OAuth request retry state")
        })?;
        // Hyper drives the connection on this runtime. Close it before a terminal
        // callback can block on the response chain store or downstream writes.
        drop(runtime);
        if let Some(event) = terminal_event {
            check_sse_active(cancellation.as_deref())?;
            on_event(event)?;
        }
        Ok(())
    }

    fn request_json(
        &self,
        path: &str,
        payload: &Value,
        extra_headers: Option<&HashMap<String, String>>,
        expected_account_id: &str,
        client_version: &str,
    ) -> Result<Vec<u8>, ProviderError> {
        for attempt in 0..2 {
            let (mut headers, token) =
                self.headers_for_account(expected_account_id, client_version)?;
            headers.extend(codex_session_headers(payload));
            if let Some(eh) = extra_headers {
                for (k, v) in eh {
                    headers.insert(k.clone(), v.clone());
                }
            }
            let token_values = [
                token.access_token.as_str(),
                token.refresh_token.as_str(),
                token.id_token.as_str(),
                token.account_id.as_str(),
            ];

            let url = format!("{}{}", self.base_url, path);
            let body = serde_json::to_vec(payload).map_err(|error| {
                ProviderError::InvalidRequest(format!(
                    "failed to serialize ChatGPT OAuth request: {error}"
                ))
            })?;

            let client = reqwest::blocking::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .map_err(|error| ProviderError::Request(error.to_string()))?;
            let mut builder = client.post(&url);
            for (k, v) in &headers {
                builder = builder.header(k.as_str(), v.as_str());
            }
            builder = builder.timeout(self.timeout);
            builder = builder.body(body);

            match builder.send() {
                Ok(response) => {
                    let status = response.status();
                    if status == reqwest::StatusCode::UNAUTHORIZED && attempt == 0 {
                        auth::refresh_after_unauthorized(&token)?;
                        continue;
                    }
                    if !status.is_success() {
                        let retry_after = auth::RetryAfter::from_headers(response.headers());
                        let body_text = response.text().map_err(|error| {
                            ProviderError::UpstreamHttp {
                                status: status.as_u16(),
                                retry_after: retry_after.clone(),
                                message: format!(
                                    "ChatGPT OAuth request failed: HTTP {} and could not read the error body: {}",
                                    status.as_u16(),
                                    auth::redact_text(&error.to_string(), &token_values)
                                ),
                            }
                        })?;
                        let redacted = auth::redact_text(&body_text, &token_values);
                        return Err(ProviderError::UpstreamHttp {
                            status: status.as_u16(),
                            retry_after,
                            message: format!(
                                "ChatGPT OAuth request failed: HTTP {}: {}",
                                status.as_u16(),
                                redacted
                            ),
                        });
                    }
                    self.observe_models_etag(&token, response.headers(), client_version)?;
                    let bytes = response.bytes().map_err(|e| {
                        ProviderError::UpstreamTransport(format!(
                            "ChatGPT OAuth request failed: {}",
                            auth::redact_text(&e.to_string(), &token_values)
                        ))
                    })?;
                    return Ok(bytes.to_vec());
                }
                Err(e) => {
                    let msg = auth::redact_text(&e.to_string(), &token_values);
                    return Err(ProviderError::UpstreamTransport(format!(
                        "ChatGPT OAuth request failed: {}",
                        msg
                    )));
                }
            }
        }

        unreachable!("ChatGPT OAuth request retry state")
    }
    pub fn transcribe_audio(
        &self,
        audio_bytes: &[u8],
        canonical_mime: &str,
        extension: &str,
    ) -> Result<String, ProviderError> {
        use std::io::Read;

        let mut token = auth::token_for_request(self.auth_json_path.as_deref())?;
        let initial_account_id = token.account_id.clone();
        let client_version = self
            .version_resolver
            .resolve_blocking()
            .map_err(provider_error_from_version_error)?;
        let url = transcribe_url_for_base(&self.base_url);
        let boundary = uuid::Uuid::new_v4().to_string();
        let content_type = format!("multipart/form-data; boundary={boundary}");
        let mut multipart_body = Vec::with_capacity(audio_bytes.len() + 256);
        multipart_body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.{extension}\"\r\nContent-Type: {canonical_mime}\r\n\r\n"
            )
            .as_bytes(),
        );
        multipart_body.extend_from_slice(audio_bytes);
        multipart_body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let multipart_body = axum::body::Bytes::from(multipart_body);

        for attempt in 0..2 {
            let mut headers = headers_for_token(&token, &client_version)?;
            headers.insert("Content-Type".to_string(), content_type.clone());
            headers.insert("Accept".to_string(), "application/json".to_string());
            let token_values = [
                token.access_token.as_str(),
                token.refresh_token.as_str(),
                token.id_token.as_str(),
                token.account_id.as_str(),
            ];

            let client = reqwest::blocking::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .map_err(|error| ProviderError::Request(error.to_string()))?;
            let mut builder = client.post(&url);
            for (name, value) in &headers {
                builder = builder.header(name.as_str(), value.as_str());
            }
            builder = builder.timeout(self.timeout).body(multipart_body.clone());

            match builder.send() {
                Ok(mut response) => {
                    let status = response.status();
                    if status.is_redirection() {
                        return Err(ProviderError::UpstreamTransport(format!(
                            "ChatGPT OAuth transcription request received unexpected HTTP {} redirect",
                            status.as_u16()
                        )));
                    }
                    if status == reqwest::StatusCode::UNAUTHORIZED && attempt == 0 {
                        token = auth::refresh_after_unauthorized(&token)?;
                        if token.account_id != initial_account_id {
                            return Err(ProviderError::Auth(AuthError::OAuth(
                                "authenticated account changed during transcription token refresh"
                                    .to_string(),
                            )));
                        }
                        continue;
                    }
                    if !status.is_success() {
                        let retry_after = auth::RetryAfter::from_headers(response.headers());
                        let mut error_bytes = Vec::new();
                        (&mut response)
                            .take(MAX_TRANSCRIBE_RESPONSE_BYTES as u64)
                            .read_to_end(&mut error_bytes)
                            .map_err(|error| ProviderError::UpstreamHttp {
                                status: status.as_u16(),
                                retry_after: retry_after.clone(),
                                message: format!(
                                    "ChatGPT OAuth request failed: HTTP {} and could not read the error body: {}",
                                    status.as_u16(),
                                    auth::redact_text(&error.to_string(), &token_values)
                                ),
                            })?;
                        let body_text = String::from_utf8_lossy(&error_bytes);
                        let redacted = auth::redact_text(&body_text, &token_values);
                        return Err(ProviderError::UpstreamHttp {
                            status: status.as_u16(),
                            retry_after,
                            message: format!(
                                "ChatGPT OAuth request failed: HTTP {}: {}",
                                status.as_u16(),
                                redacted
                            ),
                        });
                    }
                    if response
                        .content_length()
                        .is_some_and(|len| len > MAX_TRANSCRIBE_RESPONSE_BYTES as u64)
                    {
                        return Err(ProviderError::UpstreamProtocol(
                            "ChatGPT OAuth transcription response exceeded 64 KiB".to_string(),
                        ));
                    }
                    let mut response_bytes = Vec::new();
                    (&mut response)
                        .take((MAX_TRANSCRIBE_RESPONSE_BYTES + 1) as u64)
                        .read_to_end(&mut response_bytes)
                        .map_err(|error| {
                            ProviderError::UpstreamTransport(format!(
                                "ChatGPT OAuth request failed: {}",
                                auth::redact_text(&error.to_string(), &token_values)
                            ))
                        })?;
                    if response_bytes.len() > MAX_TRANSCRIBE_RESPONSE_BYTES {
                        return Err(ProviderError::UpstreamProtocol(
                            "ChatGPT OAuth transcription response exceeded 64 KiB".to_string(),
                        ));
                    }
                    let parsed = strict_json::parse_slice(&response_bytes).map_err(|_| {
                        ProviderError::UpstreamProtocol(
                            "ChatGPT OAuth transcription response must be valid JSON".to_string(),
                        )
                    })?;
                    let Some(object) = parsed.as_object() else {
                        return Err(ProviderError::UpstreamProtocol(
                            "ChatGPT OAuth transcription response must be a JSON object"
                                .to_string(),
                        ));
                    };
                    let Some(text) = object.get("text").and_then(Value::as_str) else {
                        return Err(ProviderError::UpstreamProtocol(
                            "ChatGPT OAuth transcription response is missing string text"
                                .to_string(),
                        ));
                    };
                    return Ok(text.to_string());
                }
                Err(error) => {
                    let redacted = auth::redact_text(&error.to_string(), &token_values);
                    return Err(ProviderError::UpstreamTransport(format!(
                        "ChatGPT OAuth request failed: {redacted}"
                    )));
                }
            }
        }

        unreachable!("ChatGPT OAuth transcription retry state")
    }
}

fn check_sse_active(cancellation: Option<&AtomicBool>) -> Result<(), ProviderError> {
    if cancellation.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(ProviderError::Request(
            "SSE downstream client disconnected".to_string(),
        ));
    }
    Ok(())
}

async fn wait_for_cancellation(cancellation: Option<Arc<AtomicBool>>) {
    let Some(cancellation) = cancellation else {
        std::future::pending::<()>().await;
        return;
    };
    while !cancellation.load(Ordering::Acquire) {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
}

/// Session headers the official Codex CLI sends on every Responses request
/// (codex-rs codex-api requests/headers.rs + endpoint/responses.rs). The ChatGPT
/// Codex backend does not reuse its prompt cache from `prompt_cache_key` alone:
/// measured 2026-10-27, an identical 7k-token prefix read 0 cached tokens on every
/// request without these headers and 7,296 with them.
fn codex_session_headers(payload: &Value) -> HashMap<String, String> {
    fn header_value(value: Option<&Value>) -> Option<String> {
        let value = value?.as_str()?;
        let trimmed = value.trim_matches(' ');
        if trimmed.is_empty() {
            return None;
        }
        if value.is_ascii() && value == trimmed {
            return Some(value.to_string());
        }
        let digest = Sha256::digest(format!("codex-as-api:session-header:{value}"));
        Some(format!("{digest:x}"))
    }
    let metadata = &payload["client_metadata"];
    let session_id = header_value(metadata.get(SESSION_ID_KEY))
        .or_else(|| header_value(payload.get("prompt_cache_key")));
    let Some(session_id) = session_id else {
        return HashMap::new();
    };
    let thread_id = header_value(metadata.get(THREAD_ID_KEY)).unwrap_or_else(|| session_id.clone());
    HashMap::from([
        ("session-id".to_string(), session_id),
        ("thread-id".to_string(), thread_id.clone()),
        ("x-client-request-id".to_string(), thread_id),
    ])
}

fn headers_for_token(
    token: &ChatGPTTokenData,
    client_version: &str,
) -> Result<HashMap<String, String>, ProviderError> {
    let mut headers = codex_cli_headers(client_version)?;
    headers.insert(
        "Authorization".to_string(),
        format!("Bearer {}", token.access_token),
    );
    headers.insert("ChatGPT-Account-Id".to_string(), token.account_id.clone());
    headers.insert("Content-Type".to_string(), "application/json".to_string());
    if token.fedramp {
        headers.insert("X-OpenAI-Fedramp".to_string(), "true".to_string());
    }
    Ok(headers)
}

fn validate_generate_image_input(
    prompt: &str,
    reference_images: &[Value],
    size: Option<&str>,
) -> Result<(), ProviderError> {
    if prompt.trim().is_empty() {
        return Err(ProviderError::InvalidRequest(
            "image generation prompt is required".to_string(),
        ));
    }
    validate_image_content_values(reference_images)?;
    if size.is_some_and(|size| size != "auto") {
        return Err(ProviderError::InvalidRequest(
            "image size is not supported by the Codex OAuth HTTP transport".to_string(),
        ));
    }
    Ok(())
}

fn validate_inspect_image_values_input(
    prompt: &str,
    images: &[Value],
) -> Result<(), ProviderError> {
    if prompt.trim().is_empty() {
        return Err(ProviderError::InvalidRequest(
            "image inspection prompt is required".to_string(),
        ));
    }
    validate_image_content_values(images)?;
    Ok(())
}

pub(crate) fn validate_image_content_values(images: &[Value]) -> Result<Vec<Value>, ProviderError> {
    let mut items = Vec::new();
    for (index, image) in images.iter().enumerate() {
        let object = image.as_object().ok_or_else(|| {
            ProviderError::InvalidRequest(format!("image reference {index} must be an object"))
        })?;
        if let Some(field) = object.keys().find(|field| {
            !matches!(
                field.as_str(),
                "image_url" | "detail" | "prompt_cache_breakpoint"
            )
        }) {
            return Err(ProviderError::InvalidRequest(format!(
                "image reference {index} contains unknown field {field:?}"
            )));
        }
        let image_url = object
            .get("image_url")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ProviderError::InvalidRequest(format!(
                    "image reference {index} requires a string image_url"
                ))
            })?;
        if image_url.trim().is_empty() {
            return Err(ProviderError::InvalidRequest(format!(
                "image reference {index} requires image_url"
            )));
        }
        if !image_url.starts_with("data:image/") {
            return Err(ProviderError::InvalidRequest(format!(
                "image reference {index} must be a data:image URL"
            )));
        }
        let mut normalized = serde_json::Map::new();
        normalized.insert("type".to_string(), json!("input_image"));
        normalized.insert("image_url".to_string(), json!(image_url));
        if let Some(detail) = object.get("detail") {
            if !detail.is_null() {
                if !matches!(detail.as_str(), Some("auto" | "low" | "high" | "original")) {
                    return Err(ProviderError::InvalidRequest(
                        "image detail must be one of: auto, low, high, original".to_string(),
                    ));
                }
                normalized.insert("detail".to_string(), detail.clone());
            }
        }
        if object
            .get("prompt_cache_breakpoint")
            .is_some_and(|value| !value.is_null())
        {
            return Err(ProviderError::InvalidRequest(
                "prompt_cache_breakpoint is not supported by the Codex OAuth HTTP transport"
                    .to_string(),
            ));
        }
        items.push(Value::Object(normalized));
    }
    Ok(items)
}

fn image_generation_from_item(item: &Value) -> Result<Option<Value>, ProviderError> {
    if item.get("type").and_then(|v| v.as_str()) != Some("image_generation_call") {
        return Ok(None);
    }
    let result = item.get("result").and_then(Value::as_str).ok_or_else(|| {
        ProviderError::UpstreamProtocol(
            "image_generation_call requires a string result".to_string(),
        )
    })?;
    let id = match item.get("id") {
        None | Some(Value::Null) => None,
        Some(Value::String(value)) => Some(value.as_str()),
        Some(_) => {
            return Err(ProviderError::UpstreamProtocol(
                "image_generation_call id must be a string or null".to_string(),
            ));
        }
    };
    let status = item.get("status").and_then(Value::as_str).ok_or_else(|| {
        ProviderError::UpstreamProtocol(
            "image_generation_call requires a string status".to_string(),
        )
    })?;
    let revised_prompt = match item.get("revised_prompt") {
        None | Some(Value::Null) => None,
        Some(Value::String(value)) => Some(value.as_str()),
        Some(_) => {
            return Err(ProviderError::UpstreamProtocol(
                "image_generation_call revised_prompt must be a string or null".to_string(),
            ));
        }
    };

    let mut image = serde_json::Map::from_iter([
        ("status".to_string(), Value::String(status.to_string())),
        ("result".to_string(), Value::String(result.to_string())),
    ]);
    if let Some(id) = id {
        image.insert("id".to_string(), Value::String(id.to_string()));
    }
    if let Some(revised_prompt) = revised_prompt {
        image.insert(
            "revised_prompt".to_string(),
            Value::String(revised_prompt.to_string()),
        );
    }
    Ok(Some(Value::Object(image)))
}

fn image_generations_from_response_items(items: &[Value]) -> Result<Vec<Value>, ProviderError> {
    let mut generated = Vec::new();
    for item in items {
        match item.get("type").and_then(Value::as_str) {
            Some("reasoning") => validate_response_output_item(item)?,
            // Empty assistant placeholders are harmless; other messages may contain refusals.
            Some("message")
                if item.get("role").and_then(Value::as_str) == Some("assistant")
                    && item
                        .get("content")
                        .and_then(Value::as_array)
                        .is_some_and(|parts| {
                            parts.iter().all(|part| {
                                part.get("type").and_then(Value::as_str) == Some("output_text")
                                    && part.get("text").and_then(Value::as_str) == Some("")
                            })
                        }) => {}
            Some("image_generation_call") => {
                if let Some(image) = image_generation_from_item(item)? {
                    generated.push(image);
                }
            }
            _ => {
                return Err(ProviderError::UpstreamProtocol(
                    "image generation response contains an unsupported output item".to_string(),
                ));
            }
        }
    }
    Ok(generated)
}

fn inspection_text_from_response_items(items: &[Value]) -> Result<String, ProviderError> {
    for item in items {
        if !matches!(
            item.get("type").and_then(Value::as_str),
            Some("reasoning" | "message")
        ) {
            return Err(ProviderError::UpstreamProtocol(
                "image inspection response contains an unsupported output item".to_string(),
            ));
        }
        validate_response_output_item(item)?;
    }
    Ok(text_from_response_items(items)?.trim().to_string())
}

fn decode_sse_block(lines: &[String]) -> Result<Option<Value>, ProviderError> {
    let data_lines: Vec<&str> = lines
        .iter()
        .filter_map(|line| {
            line.strip_prefix("data:")
                .map(|s| s.trim_matches(ASCII_WHITESPACE))
        })
        .collect();

    if data_lines.is_empty() {
        return Ok(None);
    }

    let joined = data_lines.join("\n");
    if joined == "[DONE]" {
        return Ok(None);
    }

    let event = strict_json::parse_str(&joined).map_err(|error| {
        ProviderError::UpstreamProtocol(format!(
            "ChatGPT OAuth SSE event must be valid JSON: {error}"
        ))
    })?;
    if event.is_object() {
        Ok(Some(event))
    } else {
        Err(ProviderError::UpstreamProtocol(
            "ChatGPT OAuth SSE event must be a JSON object".to_string(),
        ))
    }
}

fn emit_sse_block<F>(
    block: &mut Vec<String>,
    token_values: &[&str],
    on_event: &mut F,
) -> Result<bool, ProviderError>
where
    F: FnMut(Value, bool) -> Result<(), ProviderError>,
{
    let Some(event) = decode_sse_block(block)? else {
        block.clear();
        return Ok(false);
    };
    block.clear();
    let event = redact_upstream_failure_event(event, token_values);
    validate_response_event(&event)?;
    if !event
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(is_known_response_event_type)
    {
        return Ok(false);
    }
    let terminal = is_terminal_response_event(&event);
    on_event(event, terminal)?;
    Ok(terminal)
}

#[derive(Default)]
struct SseLines {
    pending: Vec<u8>,
    skip_lf: bool,
}

fn consume_sse_chunk(
    lines: &mut SseLines,
    chunk: &[u8],
    mut on_line: impl FnMut(&[u8]) -> Result<bool, ProviderError>,
) -> Result<bool, ProviderError> {
    for &byte in chunk {
        if lines.skip_lf {
            lines.skip_lf = false;
            if byte == b'\n' {
                continue;
            }
        }
        if matches!(byte, b'\r' | b'\n') {
            lines.skip_lf = byte == b'\r';
            if on_line(&lines.pending)? {
                return Ok(true);
            }
            lines.pending.clear();
        } else {
            lines.pending.push(byte);
        }
    }
    Ok(false)
}

fn consume_sse_line<F>(
    raw_line: &[u8],
    first_line: &mut bool,
    block: &mut Vec<String>,
    token_values: &[&str],
    on_event: &mut F,
) -> Result<bool, ProviderError>
where
    F: FnMut(Value, bool) -> Result<(), ProviderError>,
{
    let mut line = std::str::from_utf8(raw_line).map_err(|_| {
        ProviderError::UpstreamProtocol(
            "ChatGPT OAuth SSE stream contains invalid UTF-8".to_string(),
        )
    })?;
    if *first_line {
        line = line.strip_prefix('\u{feff}').unwrap_or(line);
        *first_line = false;
    }
    if line.is_empty() {
        return emit_sse_block(block, token_values, on_event);
    }
    block.push(line.to_string());
    Ok(false)
}

#[cfg(test)]
fn classify_sse_line_read_error(error: std::io::Error, secrets: &[&str]) -> ProviderError {
    let message = auth::redact_text(&error.to_string(), secrets);
    if error.kind() == std::io::ErrorKind::InvalidData {
        ProviderError::UpstreamProtocol(format!(
            "ChatGPT OAuth SSE stream contains invalid text data: {message}"
        ))
    } else {
        ProviderError::UpstreamTransport(format!("ChatGPT OAuth SSE read failed: {message}"))
    }
}

fn is_terminal_response_event(event: &Value) -> bool {
    matches!(
        event.get("type").and_then(Value::as_str),
        Some("response.completed" | "response.incomplete")
    )
}

fn is_known_response_event_type(event_type: &str) -> bool {
    matches!(
        event_type,
        "response.created"
            | "response.metadata"
            | "codex.response.metadata"
            | "responsesapi.websocket_timing"
            | "response.in_progress"
            | "response.queued"
            | "response.output_item.added"
            | "response.output_item.done"
            | "response.content_part.added"
            | "response.content_part.done"
            | "response.output_text.delta"
            | "response.output_text.done"
            | "response.function_call_arguments.delta"
            | "response.function_call_arguments.done"
            | "response.reasoning_summary_part.added"
            | "response.reasoning_summary_part.done"
            | "response.reasoning_summary_text.delta"
            | "response.reasoning_summary_text.done"
            | "response.reasoning_text.delta"
            | "response.reasoning_text.done"
            | "response.web_search_call.in_progress"
            | "response.web_search_call.searching"
            | "response.web_search_call.completed"
            | "response.image_generation_call.in_progress"
            | "response.image_generation_call.generating"
            | "response.image_generation_call.partial_image"
            | "response.image_generation_call.completed"
            | "response.failed"
            | "response.incomplete"
            | "response.completed"
    )
}

fn is_unsupported_response_event_type(event_type: &str) -> bool {
    matches!(
        event_type,
        "response.file_search_call.in_progress"
            | "response.file_search_call.searching"
            | "response.file_search_call.completed"
            | "response.code_interpreter_call.in_progress"
            | "response.code_interpreter_call.interpreting"
            | "response.code_interpreter_call_code.delta"
            | "response.code_interpreter_call_code.done"
            | "response.code_interpreter_call.completed"
            | "response.mcp_call.in_progress"
            | "response.mcp_call_arguments.delta"
            | "response.mcp_call_arguments.done"
            | "response.mcp_call.completed"
            | "response.mcp_call.failed"
            | "response.mcp_list_tools.in_progress"
            | "response.mcp_list_tools.completed"
            | "response.mcp_list_tools.failed"
            | "response.shell_call_command.added"
            | "response.shell_call_command.delta"
            | "response.shell_call_command.done"
            | "response.shell_call_output_content.delta"
            | "response.shell_call_output_content.done"
            | "response.audio.delta"
            | "response.audio.done"
            | "response.audio.transcript.delta"
            | "response.audio.transcript.done"
            | "response.refusal.delta"
            | "response.refusal.done"
            | "response.custom_tool_call_input.delta"
            | "response.custom_tool_call_input.done"
    )
}

fn non_negative_safe_integer(value: &Value) -> Option<i64> {
    value
        .as_number()
        .and_then(strict_json::as_js_safe_integer)
        .filter(|n| *n >= 0)
}

fn is_trimmed_string(value: &Value) -> bool {
    value
        .as_str()
        .is_some_and(|s| !s.is_empty() && s.trim_matches(ASCII_WHITESPACE) == s)
}

fn event_retry_after(scopes: [&Value; 4]) -> Option<auth::RetryAfter> {
    scopes
        .into_iter()
        .map(|scope| &scope["headers"])
        .filter_map(Value::as_object)
        .flatten()
        .filter(|(key, _)| key.eq_ignore_ascii_case("retry-after"))
        .find_map(|(_, value)| match value {
            Value::String(text) => auth::RetryAfter::parse(text),
            _ => auth::RetryAfter::parse(&non_negative_safe_integer(value)?.to_string()),
        })
}

fn response_failure(event: &Value, reason: &str) -> ProviderError {
    let response = &event["response"];
    let event_error = &event["error"];
    let response_error = &response["error"];
    let status = [
        &event["status"],
        &event["status_code"],
        &event_error["status"],
        &event_error["status_code"],
        &response_error["status"],
        &response_error["status_code"],
        response
            .get("status")
            .filter(|value| value.is_number())
            .unwrap_or(&response["status_code"]),
    ]
    .into_iter()
    .find(|s| !s.is_null())
    .and_then(non_negative_safe_integer);
    let message = response_failure_message(event, reason);
    if let Some(status @ 400..=599) = status {
        ProviderError::UpstreamHttp {
            status: status as u16,
            message,
            retry_after: event_retry_after([event_error, response_error, response, event]),
        }
    } else {
        ProviderError::UpstreamTransport(message)
    }
}

fn validate_response_event(event: &Value) -> Result<(), ProviderError> {
    let event_type = event.get("type").and_then(Value::as_str).ok_or_else(|| {
        ProviderError::UpstreamProtocol(
            "ChatGPT OAuth SSE event requires a string type".to_string(),
        )
    })?;
    if event_type == "error" {
        return Err(response_failure(event, "error"));
    }
    if is_unsupported_response_event_type(event_type) {
        return Err(ProviderError::UpstreamProtocol(
            "ChatGPT OAuth SSE event has an unsupported semantic type".to_string(),
        ));
    }
    if !is_known_response_event_type(event_type) {
        return Ok(());
    }
    for key in [
        "sequence_number",
        "output_index",
        "content_index",
        "summary_index",
        "partial_image_index",
    ] {
        if event
            .get(key)
            .is_some_and(|value| non_negative_safe_integer(value).is_none())
        {
            return Err(ProviderError::UpstreamProtocol(format!(
                "{event_type} has invalid {key}"
            )));
        }
    }
    if event_type == "response.reasoning_summary_text.done" {
        if event["item_id"]
            .as_str()
            .is_none_or(|id| id.trim_matches(ASCII_WHITESPACE).is_empty())
            || !event["text"].is_string()
            || event.get("summary_index").is_none()
        {
            return Err(ProviderError::UpstreamProtocol(
                "response.reasoning_summary_text.done requires non-blank item_id, string text and integer summary_index".to_string(),
            ));
        }
        return Ok(());
    }
    if !event["item_id"].is_null() && event["item_id"].as_str().is_none_or(str::is_empty) {
        return Err(ProviderError::UpstreamProtocol(format!(
            "{event_type} item_id must be a non-empty string when provided"
        )));
    }
    if matches!(event_type, "response.in_progress" | "response.queued")
        && !event["response"].is_null()
        && !event["response"].is_object()
    {
        return Err(ProviderError::UpstreamProtocol(format!(
            "{event_type} response must be an object when provided"
        )));
    }
    if event_type == "response.failed" {
        return Err(response_failure(event, "failed"));
    }
    if event_type == "response.created" {
        if !event.get("response").is_some_and(Value::is_object) {
            return Err(ProviderError::UpstreamProtocol(
                "response.created must contain an object response".to_string(),
            ));
        }
        return Ok(());
    }
    if event_type == "response.output_item.added" {
        let item = event
            .get("item")
            .filter(|item| item.is_object())
            .ok_or_else(|| {
                ProviderError::UpstreamProtocol(
                    "response.output_item.added must contain an object item".to_string(),
                )
            })?;
        validate_added_response_output_item(item)?;
        return Ok(());
    }
    if event_type == "response.output_item.done" {
        let item = event
            .get("item")
            .filter(|item| item.is_object())
            .ok_or_else(|| {
                ProviderError::UpstreamProtocol(format!("{event_type} must contain an object item"))
            })?;
        validate_response_output_item(item)?;
        return Ok(());
    }
    if matches!(
        event_type,
        "response.content_part.added" | "response.content_part.done"
    ) {
        let part = event
            .get("part")
            .filter(|part| part.is_object())
            .ok_or_else(|| {
                ProviderError::UpstreamProtocol(format!("{event_type} must contain an object part"))
            })?;
        if part.get("type").and_then(Value::as_str) != Some("output_text") {
            return Err(ProviderError::UpstreamProtocol(format!(
                "{event_type} has an unsupported semantic part type"
            )));
        }
        return validate_output_text(part).map_err(|reason| {
            ProviderError::UpstreamProtocol(format!("{event_type} output_text {reason}"))
        });
    }
    if matches!(
        event_type,
        "response.output_text.delta" | "response.function_call_arguments.delta"
    ) && !event["delta"].is_string()
    {
        return Err(ProviderError::UpstreamProtocol(format!(
            "{event_type} requires a string delta"
        )));
    }
    if matches!(
        event_type,
        "response.output_text.done" | "response.reasoning_text.done"
    ) && !event["text"].is_string()
    {
        return Err(ProviderError::UpstreamProtocol(format!(
            "{event_type} requires a string text"
        )));
    }
    if matches!(
        event_type,
        "response.output_text.delta" | "response.output_text.done"
    ) && !event["logprobs"].is_null()
        && !event["logprobs"].is_array()
    {
        return Err(ProviderError::UpstreamProtocol(format!(
            "{event_type} logprobs must be an array when provided"
        )));
    }
    if event_type == "response.function_call_arguments.done" {
        if !event["arguments"].is_null() && !event["arguments"].is_string() {
            return Err(ProviderError::UpstreamProtocol(format!(
                "{event_type} arguments must be a string when provided"
            )));
        }
        if !event["name"].is_null() && event["name"].as_str().is_none_or(str::is_empty) {
            return Err(ProviderError::UpstreamProtocol(format!(
                "{event_type} name must be a non-empty string when provided"
            )));
        }
    }
    if event_type == "response.image_generation_call.partial_image"
        && !event["partial_image_b64"].is_null()
        && !event["partial_image_b64"].is_string()
    {
        return Err(ProviderError::UpstreamProtocol(format!(
            "{event_type} partial_image_b64 must be a string when provided"
        )));
    }
    if event_type == "response.reasoning_summary_text.delta"
        && (event.get("delta").is_none_or(|value| !value.is_string())
            || event.get("summary_index").is_none())
    {
        return Err(ProviderError::UpstreamProtocol(
            "response.reasoning_summary_text.delta requires a string delta and integer summary_index"
                .to_string(),
        ));
    }
    if event_type == "response.reasoning_text.delta"
        && (event.get("delta").is_none_or(|value| !value.is_string())
            || event.get("content_index").is_none())
    {
        return Err(ProviderError::UpstreamProtocol(
            "response.reasoning_text.delta requires a string delta and integer content_index"
                .to_string(),
        ));
    }
    if event_type == "response.reasoning_summary_part.added" && event.get("summary_index").is_none()
    {
        return Err(ProviderError::UpstreamProtocol(
            "response.reasoning_summary_part.added requires integer summary_index".to_string(),
        ));
    }
    if matches!(
        event_type,
        "response.reasoning_summary_part.added" | "response.reasoning_summary_part.done"
    ) {
        if let Some(part) = event.get("part") {
            validate_response_output_item(&json!({"type":"reasoning", "summary":[part]}))?;
        }
    }
    if event_type != "response.completed" {
        return Ok(());
    }
    let response = event
        .get("response")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            ProviderError::UpstreamProtocol(
                "ChatGPT OAuth response.completed requires a response object".to_string(),
            )
        })?;
    if !response.get("id").is_some_and(is_trimmed_string) {
        return Err(ProviderError::UpstreamProtocol(
            "ChatGPT OAuth response.completed requires a non-empty response id without surrounding whitespace".to_string(),
        ));
    }
    if response
        .get("object")
        .is_some_and(|value| !value.is_null() && value != "response")
    {
        return Err(ProviderError::UpstreamProtocol(
            "response.completed response.object must be 'response' when provided".to_string(),
        ));
    }
    if response
        .get("model")
        .is_some_and(|value| !value.is_null() && !is_trimmed_string(value))
    {
        return Err(ProviderError::UpstreamProtocol(
            "response.completed response.model must be a non-empty trimmed string".to_string(),
        ));
    }
    if response
        .get("status")
        .is_some_and(|status| status != "completed")
    {
        return Err(ProviderError::UpstreamProtocol(
            "response.completed response.status must be 'completed' when provided".to_string(),
        ));
    }
    for field in ["error", "incomplete_details"] {
        if response.get(field).is_some_and(|value| !value.is_null()) {
            return Err(ProviderError::UpstreamProtocol(format!(
                "response.completed response.{field} must be null when provided"
            )));
        }
    }
    if response
        .get("output_text")
        .is_some_and(|value| !value.is_null() && !value.is_string())
    {
        return Err(ProviderError::UpstreamProtocol(
            "response.completed response.output_text must be a string or null".to_string(),
        ));
    }
    if let Some(usage) = response.get("usage").filter(|usage| !usage.is_null()) {
        parse_usage(usage)?;
    }
    if response
        .get("end_turn")
        .is_some_and(|value| !value.is_null() && !value.is_boolean())
    {
        return Err(ProviderError::UpstreamProtocol(
            "ChatGPT OAuth response.completed response.end_turn must be a boolean or null"
                .to_string(),
        ));
    }
    Ok(())
}

fn validate_added_response_output_item(item: &Value) -> Result<(), ProviderError> {
    let item_type = item
        .get("type")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            ProviderError::UpstreamProtocol(
                "response.output_item.added item requires a non-empty string type".to_string(),
            )
        })?;
    if item_type == "custom_tool_call" {
        return Err(ProviderError::UpstreamProtocol(
            "custom_tool_call is not supported by the public tool contract".to_string(),
        ));
    }
    validate_response_item_optional_fields(item, item_type)?;
    match item_type {
        "function_call" => {
            for field in ["name", "arguments", "call_id"] {
                if !item.get(field).is_some_and(Value::is_string) {
                    return Err(ProviderError::UpstreamProtocol(format!(
                        "response.output_item.added {item_type} requires string {field}"
                    )));
                }
            }
        }
        "message" => {
            if !item.get("role").is_some_and(Value::is_string) {
                return Err(ProviderError::UpstreamProtocol(
                    "response.output_item.added message requires string role and content array"
                        .to_string(),
                ));
            }
            let content = item
                .get("content")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    ProviderError::UpstreamProtocol(
                        "response.output_item.added message requires string role and content array"
                            .to_string(),
                    )
                })?;
            for (index, part) in content.iter().enumerate() {
                let Some(object) = part.as_object() else {
                    return Err(ProviderError::UpstreamProtocol(format!(
                        "response.output_item.added message content[{index}] must be an object"
                    )));
                };
                let value_field = match object.get("type").and_then(Value::as_str) {
                    Some("output_text") => {
                        validate_output_text(part).map_err(|reason| {
                            ProviderError::UpstreamProtocol(format!(
                                "response.output_item.added message content[{index}] {reason}"
                            ))
                        })?;
                        continue;
                    }
                    Some("input_text") => "text",
                    Some("input_image") => "image_url",
                    Some("input_audio") => "audio_url",
                    _ => {
                        return Err(ProviderError::UpstreamProtocol(format!(
                            "response.output_item.added message content[{index}] is invalid"
                        )));
                    }
                };
                if !object.get(value_field).is_some_and(Value::is_string) {
                    return Err(ProviderError::UpstreamProtocol(format!(
                        "response.output_item.added message content[{index}] is invalid"
                    )));
                }
            }
        }
        "reasoning" => {
            let summary = item
                .get("summary")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    ProviderError::UpstreamProtocol(
                        "response.output_item.added reasoning requires a summary array".to_string(),
                    )
                })?;
            for (index, part) in summary.iter().enumerate() {
                let valid = part.as_object().is_some_and(|object| {
                    object.get("type").and_then(Value::as_str) == Some("summary_text")
                        && object.get("text").is_some_and(Value::is_string)
                });
                if !valid {
                    return Err(ProviderError::UpstreamProtocol(format!(
                        "response.output_item.added reasoning summary[{index}] is invalid"
                    )));
                }
            }
            if let Some(content) = item.get("content").filter(|value| !value.is_null()) {
                let content = content.as_array().ok_or_else(|| {
                    ProviderError::UpstreamProtocol(
                        "response.output_item.added reasoning content must be an array or null"
                            .to_string(),
                    )
                })?;
                for (index, part) in content.iter().enumerate() {
                    let valid = part.as_object().is_some_and(|object| {
                        matches!(
                            object.get("type").and_then(Value::as_str),
                            Some("reasoning_text" | "text")
                        ) && object.get("text").is_some_and(Value::is_string)
                    });
                    if !valid {
                        return Err(ProviderError::UpstreamProtocol(format!(
                            "response.output_item.added reasoning content[{index}] is invalid"
                        )));
                    }
                }
            }
            if item
                .get("encrypted_content")
                .is_some_and(|value| !value.is_null() && !value.is_string())
            {
                return Err(ProviderError::UpstreamProtocol(
                    "response.output_item.added reasoning encrypted_content must be a string or null"
                        .to_string(),
                ));
            }
        }
        "web_search_call" => {
            if item
                .get("status")
                .is_some_and(|value| !value.is_null() && !value.is_string())
            {
                return Err(ProviderError::UpstreamProtocol(
                    "response.output_item.added web_search_call status must be a string or null"
                        .to_string(),
                ));
            }
            if item
                .get("action")
                .is_some_and(|value| !value.is_null() && !value.is_object())
            {
                return Err(ProviderError::UpstreamProtocol(
                    "response.output_item.added web_search_call action must be an object or null"
                        .to_string(),
                ));
            }
        }
        "image_generation_call" => {
            if item.get("status").and_then(Value::as_str) == Some("completed") {
                image_generation_from_item(item)?;
            } else {
                if !item.get("status").is_some_and(Value::is_string) {
                    return Err(ProviderError::UpstreamProtocol(
                        "image_generation_call requires a string status".to_string(),
                    ));
                }
                for field in ["result", "revised_prompt"] {
                    if item
                        .get(field)
                        .is_some_and(|value| !value.is_null() && !value.is_string())
                    {
                        return Err(ProviderError::UpstreamProtocol(format!(
                            "image_generation_call {field} must be a string or null when added"
                        )));
                    }
                }
            }
        }
        _ => {
            return Err(ProviderError::UpstreamProtocol(
                "response.output_item.added item has an unsupported type".to_string(),
            ));
        }
    }
    Ok(())
}

fn reconcile_native_response_event(
    event: &mut Value,
    done: &mut BTreeMap<usize, Value>,
) -> Result<Option<Vec<Value>>, ProviderError> {
    match event["type"].as_str().unwrap() {
        "response.output_item.done" => {
            let index = event["output_index"]
                .as_f64()
                .map_or(done.len(), |n| n as usize);
            if done.insert(index, event["item"].clone()).is_some() {
                return Err(ProviderError::UpstreamProtocol(
                    "response.output_item.done has duplicate output_index".to_string(),
                ));
            }
        }
        "response.incomplete" => {
            return Err(ProviderError::UpstreamTransport(response_failure_message(
                event,
                "incomplete",
            )));
        }
        "response.completed" => {
            // emit_sse_block has already validated the response envelope and done items.
            let response = event["response"].as_object_mut().unwrap();
            let has_non_empty_output = match response.get("output") {
                None | Some(Value::Null) => false,
                Some(Value::Array(output)) => {
                    for item in output {
                        validate_response_output_item(item)?;
                    }
                    !output.is_empty()
                }
                Some(_) => {
                    return Err(ProviderError::UpstreamProtocol(
                        "response.completed response.output must be an array".to_string(),
                    ));
                }
            };
            if !has_non_empty_output {
                if done.keys().copied().ne(0..done.len()) {
                    return Err(ProviderError::UpstreamProtocol(
                        "response.output_item.done has a gap in output_index".to_string(),
                    ));
                }
                let output = std::mem::take(done).into_values().collect();
                response.insert("output".to_string(), Value::Array(output));
            }
            let output = response.get_mut("output").unwrap().as_array_mut().unwrap();
            let mut committed_output = output.clone();
            for (&index, item) in done.iter() {
                let mismatch = || {
                    ProviderError::UpstreamProtocol(format!(
                        "response.output disagrees with output_item.done at index {index}"
                    ))
                };
                let completed = committed_output.get_mut(index).ok_or_else(mismatch)?;
                let sealed_at_completion = item["type"] == "reasoning"
                    && item.get("encrypted_content") == Some(&Value::Null)
                    && completed["encrypted_content"].is_string();
                for (key, value) in item.as_object().unwrap() {
                    match completed.get(key) {
                        Some(actual) if json_equal(actual, value) => {}
                        Some(_) if sealed_at_completion && key == "encrypted_content" => {}
                        None if item["type"] == "reasoning" && key == "model" => {
                            completed[key] = value.clone();
                            if sealed_at_completion {
                                output[index][key] = value.clone();
                            }
                        }
                        _ => return Err(mismatch()),
                    }
                }
            }
            return Ok(Some(committed_output));
        }
        _ => {}
    }
    Ok(None)
}

fn json_equal(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, v)| b.get(k).is_some_and(|other| json_equal(v, other)))
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| json_equal(a, b))
        }
        (Value::Number(a), Value::Number(b)) if a.is_f64() != b.is_f64() => {
            // Compare integral floats without rounding large integers to f64.
            let (float, int) = if a.is_f64() { (a, b) } else { (b, a) };
            let value = float.as_f64().unwrap();
            value.fract() == 0.0 && int.as_i128() == Some(value as i128)
        }
        _ => left == right,
    }
}

fn validate_output_text(part: &Value) -> Result<(), String> {
    if !part["text"].is_string() {
        return Err("requires string text".to_string());
    }
    if part.get("prompt_cache_breakpoint").is_some() {
        return Err("cannot contain prompt_cache_breakpoint".to_string());
    }
    for field in ["annotations", "logprobs"] {
        if !part[field].is_null() && !part[field].is_array() {
            return Err(format!("{field} must be an array or null"));
        }
    }
    Ok(())
}

fn validate_response_output_item(item: &Value) -> Result<(), ProviderError> {
    let item_type = item.get("type").and_then(Value::as_str).ok_or_else(|| {
        ProviderError::UpstreamProtocol("response output item requires a string type".to_string())
    })?;
    if item_type == "custom_tool_call" {
        return Err(ProviderError::UpstreamProtocol(
            "custom_tool_call is not supported by the public tool contract".to_string(),
        ));
    }
    validate_response_item_optional_fields(item, item_type)?;
    match item_type {
        "function_call" => {
            tool_call_from_response_item(item)?;
        }
        "image_generation_call" => {
            image_generation_from_item(item)?;
        }
        "web_search_call" => {
            web_search_event_from_response_item(item)?;
        }
        "message" => {
            if item.get("role").and_then(Value::as_str) != Some("assistant") {
                return Err(ProviderError::UpstreamProtocol(
                    "response message item role must be 'assistant'".to_string(),
                ));
            }
            let content = item
                .get("content")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    ProviderError::UpstreamProtocol(
                        "response message item requires a content array".to_string(),
                    )
                })?;
            for (index, part) in content.iter().enumerate() {
                let object = part.as_object().ok_or_else(|| {
                    ProviderError::UpstreamProtocol(format!(
                        "response message content item {index} must be an object"
                    ))
                })?;
                let part_type = object.get("type").and_then(Value::as_str).ok_or_else(|| {
                    ProviderError::UpstreamProtocol(format!(
                        "response message content item {index} requires a string type"
                    ))
                })?;
                if part_type != "output_text" {
                    return Err(ProviderError::UpstreamProtocol(format!(
                        "response message content item {index} has an unsupported type"
                    )));
                }
                validate_output_text(part).map_err(|reason| {
                    ProviderError::UpstreamProtocol(format!(
                        "response message content item {index} {reason}"
                    ))
                })?;
            }
        }
        "reasoning" => {
            reasoning_from_response_items(std::slice::from_ref(item))
                .map_err(ProviderError::UpstreamProtocol)?;
            if !matches!(
                item.get("encrypted_content"),
                None | Some(Value::Null | Value::String(_))
            ) {
                return Err(ProviderError::UpstreamProtocol(
                    "reasoning encrypted_content must be a string or null".to_string(),
                ));
            }
        }
        _ => {
            return Err(ProviderError::UpstreamProtocol(
                "response output item has an unsupported type".to_string(),
            ));
        }
    }
    Ok(())
}

fn validate_response_item_optional_fields(
    item: &Value,
    item_type: &str,
) -> Result<(), ProviderError> {
    let nullable_string = |field: &str| -> Result<(), ProviderError> {
        if !matches!(item.get(field), None | Some(Value::Null | Value::String(_))) {
            return Err(ProviderError::UpstreamProtocol(format!(
                "{item_type} {field} must be a string or null"
            )));
        }
        Ok(())
    };

    let parts = ["content", "summary", "output"]
        .into_iter()
        .filter_map(|field| item[field].as_array())
        .flatten();
    if std::iter::once(item)
        .chain(parts)
        .any(|value| !value["prompt_cache_breakpoint"].is_null())
    {
        return Err(ProviderError::UpstreamProtocol(format!(
            "{item_type} cannot contain prompt_cache_breakpoint"
        )));
    }
    nullable_string("id")?;
    if matches!(item_type, "message" | "function_call_output")
        && !item["status"].is_null()
        && !matches!(
            item["status"].as_str(),
            Some("in_progress" | "completed" | "incomplete")
        )
    {
        return Err(ProviderError::UpstreamProtocol(format!(
            "{item_type} status must be in_progress, completed, incomplete, or null"
        )));
    }
    if let Some(metadata) = item
        .get("internal_chat_message_metadata_passthrough")
        .filter(|value| !value.is_null())
    {
        let metadata = metadata.as_object().ok_or_else(|| {
            ProviderError::UpstreamProtocol(format!(
                "{item_type} internal_chat_message_metadata_passthrough must be an object or null"
            ))
        })?;
        if !matches!(
            metadata.get("turn_id"),
            None | Some(Value::Null | Value::String(_))
        ) {
            return Err(ProviderError::UpstreamProtocol(format!(
                "{item_type} internal_chat_message_metadata_passthrough.turn_id must be a string or null"
            )));
        }
        if !matches!(
            metadata.get("create_time"),
            None | Some(Value::Null | Value::Number(_))
        ) {
            return Err(ProviderError::UpstreamProtocol(format!(
                "{item_type} internal_chat_message_metadata_passthrough.create_time must be a JSON number or null"
            )));
        }
    }

    match item_type {
        "message" => match item.get("phase") {
            None | Some(Value::Null) => {}
            Some(Value::String(value)) if value == "commentary" || value == "final_answer" => {}
            _ => {
                return Err(ProviderError::UpstreamProtocol(
                    "message phase must be commentary, final_answer, or null".to_string(),
                ));
            }
        },
        "reasoning" => {
            nullable_string("status")?;
            nullable_string("encrypted_content")?;
            if item
                .get("model")
                .is_some_and(|model| !is_trimmed_string(model))
            {
                return Err(ProviderError::UpstreamProtocol(
                    "reasoning model must be a non-empty trimmed string".to_string(),
                ));
            }
            if item
                .get("id")
                .and_then(Value::as_str)
                .is_some_and(str::is_empty)
            {
                return Err(ProviderError::UpstreamProtocol(
                    "reasoning id must be a non-empty string when present".to_string(),
                ));
            }
        }
        "function_call" => {
            nullable_string("status")?;
            nullable_string("namespace")?;
            if let Some(encrypted_args) = item
                .get("encrypted_function_args")
                .filter(|value| !value.is_null())
            {
                let encrypted_args = encrypted_args.as_array().ok_or_else(|| {
                    ProviderError::UpstreamProtocol(
                        "function_call encrypted_function_args must be a string array or null"
                            .to_string(),
                    )
                })?;
                if encrypted_args.iter().any(|value| !value.is_string()) {
                    return Err(ProviderError::UpstreamProtocol(
                        "function_call encrypted_function_args must be a string array or null"
                            .to_string(),
                    ));
                }
            }
        }
        "web_search_call" => nullable_string("status")?,
        "image_generation_call" => nullable_string("revised_prompt")?,
        _ => {}
    }
    Ok(())
}

fn resolve_streamed_reasoning_item_id(
    event: &Value,
    active_reasoning_item_id: &Option<String>,
    current_item_delta_id: &mut Option<String>,
) -> Result<Option<String>, ProviderError> {
    if let Some(event_item_id) = event
        .get("item_id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
    {
        if let Some(active_id) = active_reasoning_item_id.as_deref() {
            if active_id != event_item_id {
                return Err(ProviderError::UpstreamProtocol(
                    "reasoning delta item_id does not match active reasoning item id".to_string(),
                ));
            }
        }
        if let Some(prev_id) = current_item_delta_id.as_deref() {
            if prev_id != event_item_id {
                return Err(ProviderError::UpstreamProtocol(
                    "reasoning delta item_id changed before reasoning item completed".to_string(),
                ));
            }
        }
        *current_item_delta_id = Some(event_item_id.to_string());
        return Ok(Some(event_item_id.to_string()));
    }
    Ok(active_reasoning_item_id
        .clone()
        .or_else(|| current_item_delta_id.clone()))
}

#[cfg(test)]
pub fn split_instructions_and_input(
    messages: &[Message],
) -> Result<(String, Vec<Value>), ProviderError> {
    split_instructions_and_input_for_model(messages, None)
}

pub fn split_instructions_and_input_for_model(
    messages: &[Message],
    target_model: Option<&str>,
) -> Result<(String, Vec<Value>), ProviderError> {
    split_instructions_and_input_with_options(messages, target_model, false)
}

pub fn split_instructions_and_input_with_options(
    messages: &[Message],
    target_model: Option<&str>,
    preserve_system_positions: bool,
) -> Result<(String, Vec<Value>), ProviderError> {
    let mut instructions: Vec<String> = Vec::new();
    let mut input_messages: Vec<std::borrow::Cow<'_, Message>> = Vec::new();

    for msg in messages {
        if msg.role == MessageRole::System && !msg.content.starts_with(REMOTE_COMPACTION_MARKER) {
            if msg.structured_content.as_ref().is_some_and(|parts| {
                parts.iter().any(|part| {
                    part.get("prompt_cache_breakpoint")
                        .is_some_and(|v| !v.is_null())
                })
            }) {
                return Err(ProviderError::InvalidRequest(
                    "system message content cannot use prompt_cache_breakpoint".to_string(),
                ));
            }
            if preserve_system_positions && !input_messages.is_empty() {
                // Hoisting late system notes changes the entire cached history prefix.
                let mut dev_msg = msg.clone();
                dev_msg.role = MessageRole::Developer;
                input_messages.push(std::borrow::Cow::Owned(dev_msg));
            } else {
                instructions.push(msg.content.clone());
            }
        } else {
            input_messages.push(std::borrow::Cow::Borrowed(msg));
        }
    }

    let input_refs: Vec<&Message> = input_messages.iter().map(|m| m.as_ref()).collect();
    Ok((
        instructions.join("\n\n"),
        messages_to_response_items_refs_for_model(&input_refs, target_model)?,
    ))
}

#[cfg(test)]
pub fn messages_to_response_items(messages: &[Message]) -> Result<Vec<Value>, ProviderError> {
    messages_to_response_items_for_model(messages, None)
}

#[cfg(test)]
pub fn messages_to_response_items_for_model(
    messages: &[Message],
    target_model: Option<&str>,
) -> Result<Vec<Value>, ProviderError> {
    let refs: Vec<&Message> = messages.iter().collect();
    messages_to_response_items_refs_for_model(&refs, target_model)
}

fn messages_to_response_items_refs_for_model(
    messages: &[&Message],
    target_model: Option<&str>,
) -> Result<Vec<Value>, ProviderError> {
    let mut items: Vec<Value> = Vec::new();

    for message in messages {
        if message.structured_content.as_ref().is_some_and(|parts| {
            parts.iter().any(|part| {
                part.get("prompt_cache_breakpoint")
                    .is_some_and(|value| !value.is_null())
            })
        }) {
            return Err(ProviderError::InvalidRequest(
                "prompt_cache_breakpoint is not supported by the Codex OAuth HTTP transport"
                    .to_string(),
            ));
        }
        if message.role == MessageRole::System
            && message.content.starts_with(REMOTE_COMPACTION_MARKER)
        {
            let raw = message.content[REMOTE_COMPACTION_MARKER.len()..].trim();
            let parsed = strict_json::parse_str(raw).map_err(|error| {
                ProviderError::InvalidRequest(format!(
                    "remote compaction marker must contain valid JSON: {error}"
                ))
            })?;
            let compacted = parsed.as_array().ok_or_else(|| {
                ProviderError::InvalidRequest(
                    "remote compaction marker must contain a JSON array".to_string(),
                )
            })?;
            items.extend(filter_compacted_history_items(compacted).map_err(
                |error| match error {
                    ProviderError::UpstreamProtocol(message) => {
                        ProviderError::InvalidRequest(message)
                    }
                    other => other,
                },
            )?);
            continue;
        }

        if message.role == MessageRole::Tool {
            let call_id = message.tool_call_id.as_deref().ok_or_else(|| {
                ProviderError::InvalidRequest(
                    "tool messages require a string tool_call_id".to_string(),
                )
            })?;
            items.push(json!({
                "type": "function_call_output",
                "call_id": call_id,
                "output": message.content,
            }));
            continue;
        }

        if message.role == MessageRole::Assistant {
            let mut emitted_reasoning = false;
            if let Some(reasoning_items) = message.reasoning_items.as_ref() {
                for raw_item in reasoning_items {
                    if let Some(normalized) =
                        crate::reasoning_signature::normalize_reasoning_item_for_replay(
                            raw_item,
                            target_model,
                        )
                        .map_err(ProviderError::InvalidRequest)?
                    {
                        items.push(normalized);
                        emitted_reasoning = true;
                    }
                }
            }

            if !message.tool_calls.is_empty() {
                if !message.content.is_empty() || message.structured_content.is_some() {
                    items.push(message_item(
                        "assistant",
                        &message.content,
                        &[],
                        message.structured_content.as_deref(),
                    ));
                }
                for tc in &message.tool_calls {
                    items.push(json!({
                        "type": "function_call",
                        "call_id": tc.id,
                        "name": tc.name,
                        "arguments": tc.arguments,
                    }));
                }
                continue;
            }

            if emitted_reasoning
                && message.content.is_empty()
                && message.images.is_empty()
                && message.structured_content.is_none()
            {
                continue;
            }
        }

        let role = match message.role {
            MessageRole::Assistant => "assistant",
            MessageRole::Developer => "developer",
            MessageRole::User => "user",
            MessageRole::System | MessageRole::Tool => {
                return Err(ProviderError::InvalidRequest(format!(
                    "unsupported internal message role {:?}",
                    message.role
                )));
            }
        };
        items.push(message_item(
            role,
            &message.content,
            &message.images,
            message.structured_content.as_deref(),
        ));
    }

    Ok(items)
}

fn message_item(
    role: &str,
    content: &str,
    images: &[String],
    structured_content: Option<&[Value]>,
) -> Value {
    if let Some(structured_content) = structured_content {
        let normalized_content: Vec<Value> = structured_content
            .iter()
            .map(|part| {
                let mut normalized = part.clone();
                if let Some(object) = normalized.as_object_mut() {
                    if object
                        .get("prompt_cache_breakpoint")
                        .is_some_and(Value::is_null)
                    {
                        object.shift_remove("prompt_cache_breakpoint");
                    }
                    if object.get("type").and_then(Value::as_str) == Some("input_image")
                        && object.get("detail").is_some_and(Value::is_null)
                    {
                        object.shift_remove("detail");
                    }
                }
                normalized
            })
            .collect();
        return json!({
            "type": "message",
            "role": role,
            "content": normalized_content,
        });
    }
    let typ = if role == "assistant" {
        "output_text"
    } else {
        "input_text"
    };
    let mut content_items = vec![json!({"type": typ, "text": content})];
    for image_url in images {
        content_items.push(json!({"type": "input_image", "image_url": image_url}));
    }
    json!({
        "type": "message",
        "role": role,
        "content": content_items,
    })
}

fn tool_schema_to_response_dict(tool: &ToolSchema) -> Result<Value, ProviderError> {
    if tool
        .parameters
        .get("__codex_as_api_tool_type")
        .and_then(|v| v.as_str())
        == Some("web_search")
    {
        return tool
            .parameters
            .get("openai_tool")
            .filter(|v| v.is_object())
            .cloned()
            .ok_or_else(|| {
                ProviderError::InvalidRequest(
                    "web_search tool metadata requires an openai_tool object".to_string(),
                )
            });
    }
    let mut output = json!({
        "type": "function",
        "name": tool.name,
        "parameters": tool.parameters,
        "strict": tool.strict,
    });
    if let Some(description) = tool.description.as_ref() {
        output
            .as_object_mut()
            .expect("function tool payload is an object")
            .insert(
                "description".to_string(),
                Value::String(description.clone()),
            );
    }
    Ok(output)
}

#[cfg(test)]
fn finalize_responses_request(
    payload: Value,
    resolved: &ResolvedModel,
    responses_lite: Option<&Value>,
    text: Option<&Value>,
    service_tier: Option<&str>,
    endpoint: ResponsesEndpointKind,
) -> Result<FinalizedResponsesRequest, ProviderError> {
    finalize_responses_request_with_reasoning_controls(
        payload,
        HashMap::new(),
        resolved,
        responses_lite,
        text,
        service_tier,
        endpoint,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_responses_request_with_reasoning_controls(
    mut payload: Value,
    verified_sources: VerifiedSources,
    resolved: &ResolvedModel,
    responses_lite: Option<&Value>,
    text: Option<&Value>,
    service_tier: Option<&str>,
    endpoint: ResponsesEndpointKind,
    reasoning_summary_override: Option<&str>,
    allow_disabled_reasoning_fallback: bool,
) -> Result<FinalizedResponsesRequest, ProviderError> {
    let model = &resolved.model;
    for modality in required_input_modalities(&payload) {
        if !model
            .input_modalities
            .iter()
            .any(|supported| supported == modality)
        {
            return Err(ProviderError::InvalidRequest(format!(
                "the requested model does not support {modality} input"
            )));
        }
    }
    let has_image_detail = value_has_image_detail(&payload);
    if !model.supports_image_detail_original && value_has_original_image_detail(&payload) {
        return Err(ProviderError::InvalidRequest(
            "image detail 'original' is not supported for the requested model".to_string(),
        ));
    }
    let payload_object = payload.as_object_mut().ok_or_else(|| {
        ProviderError::InvalidRequest("Responses request payload must be an object".to_string())
    })?;
    for field in [
        "previous_response_id",
        "prompt_cache_options",
        "safety_identifier",
    ] {
        if payload_object
            .get(field)
            .is_some_and(|value| !value.is_null())
        {
            return Err(ProviderError::InvalidRequest(format!(
                "{field} is not supported by the Codex OAuth HTTP transport"
            )));
        }
    }
    if let Some(mode) = payload_object
        .get("reasoning")
        .and_then(Value::as_object)
        .and_then(|reasoning| reasoning.get("mode"))
        .cloned()
    {
        match mode {
            Value::Null => {
                if let Some(reasoning) = payload_object
                    .get_mut("reasoning")
                    .and_then(Value::as_object_mut)
                {
                    reasoning.shift_remove("mode");
                }
            }
            _ => {
                return Err(ProviderError::InvalidRequest(
                    "reasoning.mode is not supported by the Codex OAuth HTTP transport".to_string(),
                ));
            }
        }
    }
    let wire_input = payload_object
        .get_mut("input")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| ProviderError::InvalidRequest("Responses input must be an array".into()))?;
    let replay_input = ReplayInput {
        items: std::mem::take(wire_input),
        verified_sources,
        provenance_only: false,
    };
    *wire_input = replay_input.wire_input(&model.slug);
    payload_object.insert("model".to_string(), Value::String(model.slug.clone()));
    apply_model_capability_fields(payload_object, model, text, service_tier)
        .map_err(ProviderError::InvalidRequest)?;
    let omit_reasoning = matches!(
        endpoint,
        ResponsesEndpointKind::ImageGenerationWithoutReasoning
    );
    if !omit_reasoning
        && payload_object
            .get("reasoning")
            .and_then(Value::as_object)
            .and_then(|reasoning| reasoning.get("effort"))
            .is_none()
    {
        if let Some(default_reasoning_level) = model.default_reasoning_level.as_deref() {
            set_reasoning_payload_with_options(
                payload_object,
                Some(default_reasoning_level),
                None,
            )?;
        }
    }
    if let Some(effort) = payload_object
        .get("reasoning")
        .and_then(Value::as_object)
        .and_then(|reasoning| reasoning.get("effort"))
        .and_then(Value::as_str)
        .map(str::to_string)
    {
        let wire_effort = resolve_reasoning_effort_with_fallback(
            model,
            &effort,
            allow_disabled_reasoning_fallback,
        )?;
        payload_object
            .get_mut("reasoning")
            .and_then(Value::as_object_mut)
            .expect("reasoning was read as an object")
            .insert("effort".to_string(), Value::String(wire_effort));
    }
    let reasoning_summary = match reasoning_summary_override {
        Some("none") => model.supports_reasoning_summary_parameter.then_some("none"),
        Some("concise" | "detailed") => {
            reasoning_summary_override.filter(|_| model.supports_reasoning_summary_parameter)
        }
        Some(override_summary) => model.supports_reasoning_summary_parameter.then(|| {
            if model.default_reasoning_summary != "none" {
                model.default_reasoning_summary.as_str()
            } else {
                override_summary
            }
        }),
        None => (model.supports_reasoning_summary_parameter
            && model.default_reasoning_summary != "none")
            .then_some(model.default_reasoning_summary.as_str()),
    };
    if let Some(summary) = reasoning_summary.filter(|_| !omit_reasoning) {
        let reasoning = payload_object
            .entry("reasoning".to_string())
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| {
                ProviderError::InvalidRequest("reasoning must be an object".to_string())
            })?;
        reasoning.insert("summary".to_string(), Value::String(summary.to_string()));
    } else if let Some(reasoning) = payload_object
        .get_mut("reasoning")
        .and_then(Value::as_object_mut)
    {
        reasoning.shift_remove("summary");
    }

    match endpoint {
        ResponsesEndpointKind::Standard => {
            let include = payload_object
                .entry("include".to_string())
                .or_insert_with(|| json!([]));
            let include_items = include.as_array_mut().ok_or_else(|| {
                ProviderError::InvalidRequest("include must be an array".to_string())
            })?;
            if !include_items
                .iter()
                .any(|value| value.as_str() == Some("reasoning.encrypted_content"))
            {
                include_items.push(json!("reasoning.encrypted_content"));
            }
            include_items.sort_unstable_by(|a, b| a.as_str().cmp(&b.as_str()));
        }
        ResponsesEndpointKind::Compact => {
            payload_object.shift_remove("include");
        }
        ResponsesEndpointKind::ImageGenerationWithoutReasoning => {}
    }

    let lite = use_responses_lite(model, responses_lite).map_err(ProviderError::InvalidRequest)?;
    if lite {
        if has_image_detail {
            return Err(ProviderError::InvalidRequest(
                "image detail is not supported by Responses Lite".to_string(),
            ));
        }
        if payload_object.get("parallel_tool_calls") == Some(&Value::Bool(true)) {
            return Err(ProviderError::InvalidRequest(
                "parallel_tool_calls=true is not supported by Responses Lite".to_string(),
            ));
        }
        match endpoint {
            ResponsesEndpointKind::Standard
            | ResponsesEndpointKind::ImageGenerationWithoutReasoning => {
                match payload_object.get("tool_choice") {
                    None => {
                        payload_object.insert("tool_choice".to_string(), json!("auto"));
                    }
                    Some(Value::String(value)) if value == "auto" => {}
                    Some(_) => {
                        return Err(ProviderError::InvalidRequest(
                            "Responses Lite tool_choice must be the exact string auto".to_string(),
                        ));
                    }
                }
            }
            ResponsesEndpointKind::Compact => {
                payload_object.shift_remove("tool_choice");
            }
        }
        apply_responses_lite_payload(payload_object)?;
    }

    Ok(FinalizedResponsesRequest {
        payload,
        use_responses_lite: lite,
        replay_input,
        account_id: resolved.snapshot.key.account_id.clone(),
        client_version: resolved.snapshot.key.client_version.clone(),
        comp_hash: resolved.model.comp_hash.clone(),
    })
}

#[cfg(test)]
pub(crate) fn resolve_reasoning_effort(
    model: &ModelInfo,
    requested: &str,
) -> Result<String, ProviderError> {
    resolve_reasoning_effort_with_fallback(model, requested, false)
}

pub(crate) fn resolve_reasoning_effort_with_fallback(
    model: &ModelInfo,
    requested: &str,
    allow_disabled_fallback: bool,
) -> Result<String, ProviderError> {
    if requested.is_empty() || requested != requested.trim() {
        return Err(ProviderError::InvalidRequest(
            "reasoning_effort must be a non-empty string without surrounding whitespace"
                .to_string(),
        ));
    }
    if requested == "ultra" {
        let candidate = model
            .multi_agent_reasoning_effort
            .as_ref()
            .filter(|effort| {
                effort.as_str() != "ultra"
                    && model
                        .supported_reasoning_levels
                        .iter()
                        .any(|level| level.effort.as_str() == effort.as_str())
            })
            .cloned()
            .or_else(|| {
                model
                    .supported_reasoning_levels
                    .iter()
                    .find(|level| level.effort == "max")
                    .map(|level| level.effort.clone())
            })
            .or_else(|| {
                model
                    .supported_reasoning_levels
                    .iter()
                    .rev()
                    .find(|level| level.effort != "ultra")
                    .map(|level| level.effort.clone())
            });
        return candidate.ok_or_else(|| {
            ProviderError::InvalidRequest(
                "the requested model has no wire reasoning effort for ultra".to_string(),
            )
        });
    }
    if allow_disabled_fallback && requested == "none" {
        for candidate in ["none", "minimal", "persistent", "low"] {
            if model
                .supported_reasoning_levels
                .iter()
                .any(|level| level.effort == candidate)
            {
                return Ok(if candidate == "persistent" {
                    "disabled".to_string()
                } else {
                    candidate.to_string()
                });
            }
        }
        if let Some(level) = model
            .supported_reasoning_levels
            .iter()
            .find(|level| level.effort != "ultra")
        {
            return Ok(if level.effort == "persistent" {
                "disabled".to_string()
            } else {
                level.effort.clone()
            });
        }
    }
    if !model
        .supported_reasoning_levels
        .iter()
        .any(|level| level.effort == requested)
    {
        return Err(ProviderError::InvalidRequest(
            "reasoning effort is not supported for the requested model".to_string(),
        ));
    }
    Ok(if requested == "persistent" {
        "disabled".to_string()
    } else {
        requested.to_string()
    })
}

fn value_has_original_image_detail(value: &Value) -> bool {
    input_has_image_matching(value, |image| {
        image.get("detail").and_then(Value::as_str) == Some("original")
    })
}

fn value_has_image_detail(value: &Value) -> bool {
    input_has_image_matching(value, |image| {
        image.get("detail").is_some_and(|detail| !detail.is_null())
    })
}

#[cfg(test)]
fn value_has_input_image(value: &Value) -> bool {
    input_has_image_matching(value, |_| true)
}

fn required_input_modalities(value: &Value) -> Vec<&'static str> {
    fn collect_parts(parts: &[Value], text: &mut bool, image: &mut bool, audio: &mut bool) {
        for part in parts {
            match part.get("type").and_then(Value::as_str) {
                Some("input_text" | "output_text") => *text = true,
                Some("input_image") => *image = true,
                Some("input_audio") => *audio = true,
                _ => {}
            }
        }
    }

    let mut text = value
        .get("instructions")
        .and_then(Value::as_str)
        .is_some_and(|instructions| !instructions.is_empty());
    let mut image = false;
    let mut audio = false;
    if let Some(items) = value.get("input").and_then(Value::as_array) {
        for item in items {
            let Some(message) = item.as_object() else {
                continue;
            };
            match message.get("type").and_then(Value::as_str) {
                Some("message") => {
                    if let Some(parts) = message.get("content").and_then(Value::as_array) {
                        collect_parts(parts, &mut text, &mut image, &mut audio);
                    }
                }
                Some("function_call_output" | "custom_tool_call_output") => {
                    match message.get("output") {
                        Some(Value::String(_)) => text = true,
                        Some(Value::Array(parts)) => {
                            collect_parts(parts, &mut text, &mut image, &mut audio)
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }
    let mut required = Vec::new();
    if text {
        required.push("text");
    }
    if image {
        required.push("image");
    }
    if audio {
        required.push("audio");
    }
    required
}

fn input_has_image_matching<F>(value: &Value, predicate: F) -> bool
where
    F: Fn(&serde_json::Map<String, Value>) -> bool,
{
    let input = value.get("input").unwrap_or(value);
    let Some(items) = input.as_array() else {
        return false;
    };
    for item in items {
        let Some(message) = item.as_object() else {
            continue;
        };
        let parts = match message.get("type").and_then(Value::as_str) {
            Some("message") => message.get("content"),
            Some("function_call_output") => message.get("output"),
            _ => continue,
        };
        let Some(content) = parts.and_then(Value::as_array) else {
            continue;
        };
        if content.iter().any(|part| {
            part.as_object().is_some_and(|part| {
                part.get("type").and_then(Value::as_str) == Some("input_image") && predicate(part)
            })
        }) {
            return true;
        }
    }
    false
}

fn responses_lite_headers(use_responses_lite: bool) -> HashMap<String, String> {
    if use_responses_lite {
        HashMap::from([(LITE_HEADER_NAME.to_string(), LITE_HEADER_VALUE.to_string())])
    } else {
        HashMap::new()
    }
}

fn apply_responses_lite_payload(
    payload: &mut serde_json::Map<String, Value>,
) -> Result<(), ProviderError> {
    let tools_payload = payload
        .get("tools")
        .and_then(|v| v.as_array())
        .cloned()
        .ok_or_else(|| {
            ProviderError::Request(
                "internal Responses Lite payload requires a tools array".to_string(),
            )
        })?;
    if let Some(tool_type) = tools_payload.iter().find_map(|tool| {
        let tool_type = tool.get("type").and_then(|v| v.as_str())?;
        matches!(tool_type, "web_search" | "image_generation").then_some(tool_type)
    }) {
        return Err(ProviderError::InvalidRequest(format!(
            "Responses Lite cannot use hosted {tool_type} without a standalone executor"
        )));
    }

    let instructions = match payload.shift_remove("instructions") {
        None => String::new(),
        Some(Value::String(instructions)) => instructions,
        Some(_) => {
            return Err(ProviderError::Request(
                "internal Responses Lite payload requires string instructions".to_string(),
            ));
        }
    };
    payload.shift_remove("tools");
    payload.insert("parallel_tool_calls".to_string(), Value::Bool(false));
    let input = payload
        .shift_remove("input")
        .and_then(|v| v.as_array().cloned())
        .ok_or_else(|| {
            ProviderError::Request(
                "internal Responses Lite payload requires an input array".to_string(),
            )
        })?;
    if input
        .iter()
        .any(|item| item["type"] == "image_generation_call")
    {
        return Err(ProviderError::InvalidRequest(
            "Responses Lite cannot replay image_generation_call".to_string(),
        ));
    }
    let mut items = vec![json!({
        "type": "additional_tools",
        "role": "developer",
        "tools": tools_payload,
    })];
    if !instructions.is_empty() {
        items.push(json!({
            "type": "message",
            "role": "developer",
            "content": [{"type": "input_text", "text": instructions}],
        }));
    }
    items.extend(input);
    payload.insert("input".to_string(), Value::Array(items));
    let reasoning = payload
        .entry("reasoning".to_string())
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(|| ProviderError::InvalidRequest("reasoning must be an object".to_string()))?;
    if reasoning
        .get("context")
        .and_then(Value::as_str)
        .is_some_and(|context| context != "all_turns")
    {
        return Err(ProviderError::InvalidRequest(
            "Responses Lite reasoning.context must be all_turns".to_string(),
        ));
    }
    reasoning.insert(
        "context".to_string(),
        Value::String("all_turns".to_string()),
    );

    Ok(())
}

fn compact_raw_events(events: &[Value]) -> Vec<Value> {
    let start = events.len().saturating_sub(20);
    events
        .iter()
        .enumerate()
        .filter(|(index, event)| {
            *index >= start || event.get("type").and_then(Value::as_str) == Some("web_search_call")
        })
        .map(|(_, event)| event.clone())
        .collect()
}

fn filter_compacted_history_items(items: &[Value]) -> Result<Vec<Value>, ProviderError> {
    let mut compacted = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let object = item.as_object().ok_or_else(|| {
            ProviderError::UpstreamProtocol(format!(
                "remote compact output item {index} must be an object"
            ))
        })?;
        validate_compacted_history_item(object, index)?;
        let keep = should_keep_compacted_history_item(object);
        if keep {
            compacted.push(item.clone());
        }
    }
    Ok(compacted)
}

fn validate_compacted_history_item(
    object: &serde_json::Map<String, Value>,
    index: usize,
) -> Result<(), ProviderError> {
    let item_type = object.get("type").and_then(Value::as_str).ok_or_else(|| {
        ProviderError::UpstreamProtocol(format!(
            "remote compact output item {index} requires a string type"
        ))
    })?;
    validate_response_item_optional_fields(&Value::Object(object.clone()), item_type)?;
    match item_type {
        "additional_tools" => {
            if object.get("role").and_then(Value::as_str) != Some("developer") {
                return Err(ProviderError::UpstreamProtocol(format!(
                    "remote compact output additional_tools item {index} requires developer role"
                )));
            }
            let tools = object.get("tools").and_then(Value::as_array).ok_or_else(|| {
                ProviderError::UpstreamProtocol(format!(
                    "remote compact output additional_tools item {index} requires a tools array"
                ))
            })?;
            if tools.iter().any(|tool| !tool.is_object()) {
                return Err(ProviderError::UpstreamProtocol(format!(
                    "remote compact output additional_tools item {index} tools must be objects"
                )));
            }
            Ok(())
        }
        "message" => validate_compacted_message(object, index),
        "agent_message" => validate_compacted_agent_message(object, index),
        "reasoning" => validate_compacted_reasoning(object, index),
        "function_call" => validate_compacted_function_call(object, index),
        "compaction" | "compaction_summary" => {
            if object
                .get("encrypted_content")
                .and_then(Value::as_str)
                .is_none()
            {
                return Err(ProviderError::UpstreamProtocol(format!(
                    "remote compact output {item_type} item {index} requires encrypted_content"
                )));
            }
            Ok(())
        }
        "context_compaction" => match object.get("encrypted_content") {
            None | Some(Value::Null | Value::String(_)) => Ok(()),
            Some(_) => Err(ProviderError::UpstreamProtocol(format!(
                "remote compact output context_compaction item {index} encrypted_content must be a string"
            ))),
        },
        _ => Err(ProviderError::UpstreamProtocol(format!(
            "remote compact output item {index} has an unsupported type"
        ))),
    }
}

fn validate_compacted_message(
    object: &serde_json::Map<String, Value>,
    index: usize,
) -> Result<(), ProviderError> {
    match object.get("role").and_then(Value::as_str) {
        Some("user" | "assistant" | "developer") => {}
        Some(_) => {
            return Err(ProviderError::UpstreamProtocol(format!(
                "remote compact output message {index} has an unsupported role"
            )));
        }
        None => {
            return Err(ProviderError::UpstreamProtocol(format!(
                "remote compact output message {index} requires a string role"
            )));
        }
    }
    let content = object
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            ProviderError::UpstreamProtocol(format!(
                "remote compact output message {index} requires a content array"
            ))
        })?;
    for (content_index, content_item) in content.iter().enumerate() {
        let content_object = content_item.as_object().ok_or_else(|| {
            ProviderError::UpstreamProtocol(format!(
                "remote compact output message {index} content item {content_index} must be an object"
            ))
        })?;
        match content_object.get("type").and_then(Value::as_str) {
            Some("input_text" | "output_text")
                if content_object.get("text").and_then(Value::as_str).is_some() => {}
            Some("input_image")
                if content_object
                    .get("image_url")
                    .and_then(Value::as_str)
                    .is_some()
                    && match content_object.get("detail") {
                        None | Some(Value::Null) => true,
                        Some(Value::String(detail)) => {
                            matches!(detail.as_str(), "auto" | "low" | "high" | "original")
                        }
                        Some(_) => false,
                    } => {}
            Some("input_audio")
                if content_object
                    .get("audio_url")
                    .and_then(Value::as_str)
                    .is_some() => {}
            _ => {
                return Err(ProviderError::UpstreamProtocol(format!(
                    "remote compact output message {index} content item {content_index} is invalid"
                )));
            }
        }
    }
    Ok(())
}

fn validate_compacted_reasoning(
    object: &serde_json::Map<String, Value>,
    index: usize,
) -> Result<(), ProviderError> {
    if !matches!(
        object.get("id"),
        None | Some(Value::Null | Value::String(_))
    ) {
        return Err(ProviderError::UpstreamProtocol(format!(
            "remote compact output reasoning item {index} id must be a string or null"
        )));
    }
    match object.get("encrypted_content") {
        None | Some(Value::Null | Value::String(_)) => {}
        Some(_) => {
            return Err(ProviderError::UpstreamProtocol(format!(
                "remote compact output reasoning item {index} encrypted_content must be a string or null"
            )));
        }
    }
    let summary = object
        .get("summary")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            ProviderError::UpstreamProtocol(format!(
                "remote compact output reasoning item {index} requires a summary array"
            ))
        })?;
    for (summary_index, part) in summary.iter().enumerate() {
        let valid = part.as_object().is_some_and(|part| {
            part.get("type").and_then(Value::as_str) == Some("summary_text")
                && part.get("text").is_some_and(Value::is_string)
        });
        if !valid {
            return Err(ProviderError::UpstreamProtocol(format!(
                "remote compact output reasoning item {index} summary item {summary_index} is invalid"
            )));
        }
    }
    if let Some(content) = object.get("content").filter(|value| !value.is_null()) {
        let content = content.as_array().ok_or_else(|| {
            ProviderError::UpstreamProtocol(format!(
                "remote compact output reasoning item {index} content must be an array or null"
            ))
        })?;
        for (content_index, part) in content.iter().enumerate() {
            let valid = part.as_object().is_some_and(|part| {
                matches!(
                    part.get("type").and_then(Value::as_str),
                    Some("reasoning_text" | "text")
                ) && part.get("text").is_some_and(Value::is_string)
            });
            if !valid {
                return Err(ProviderError::UpstreamProtocol(format!(
                    "remote compact output reasoning item {index} content item {content_index} is invalid"
                )));
            }
        }
    }
    Ok(())
}

fn validate_compacted_function_call(
    object: &serde_json::Map<String, Value>,
    index: usize,
) -> Result<(), ProviderError> {
    for field in ["call_id", "name"] {
        if object.get(field).and_then(Value::as_str).is_none() {
            return Err(ProviderError::UpstreamProtocol(format!(
                "remote compact output function_call item {index} requires string {field}"
            )));
        }
    }
    object
        .get("arguments")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            ProviderError::UpstreamProtocol(format!(
                "remote compact output function_call item {index} requires string arguments"
            ))
        })?;
    Ok(())
}

fn validate_compacted_agent_message(
    object: &serde_json::Map<String, Value>,
    index: usize,
) -> Result<(), ProviderError> {
    for field in ["author", "recipient"] {
        if object.get(field).and_then(Value::as_str).is_none() {
            return Err(ProviderError::UpstreamProtocol(format!(
                "remote compact output agent_message item {index} requires string {field}"
            )));
        }
    }
    let content = object
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            ProviderError::UpstreamProtocol(format!(
                "remote compact output agent_message item {index} requires a content array"
            ))
        })?;
    for (content_index, content_item) in content.iter().enumerate() {
        let valid = content_item.as_object().is_some_and(|content| {
            matches!(
                content.get("type").and_then(Value::as_str),
                Some("input_text")
            ) && content.get("text").and_then(Value::as_str).is_some()
                || matches!(
                    content.get("type").and_then(Value::as_str),
                    Some("encrypted_content")
                ) && content
                    .get("encrypted_content")
                    .and_then(Value::as_str)
                    .is_some()
        });
        if !valid {
            return Err(ProviderError::UpstreamProtocol(format!(
                "remote compact output agent_message item {index} content item {content_index} is invalid"
            )));
        }
    }
    Ok(())
}

fn should_keep_compacted_history_item(object: &serde_json::Map<String, Value>) -> bool {
    match object.get("type").and_then(Value::as_str) {
        Some("message") => match object.get("role").and_then(Value::as_str) {
            Some("assistant") => true,
            Some("user") => is_real_user_or_hook_message(object.get("content")),
            _ => false,
        },
        Some("agent_message" | "compaction" | "compaction_summary" | "context_compaction") => true,
        _ => false,
    }
}

fn is_real_user_or_hook_message(content: Option<&Value>) -> bool {
    let Some(content) = content.and_then(Value::as_array) else {
        return true;
    };
    let has_visible_hook = content.iter().any(|item| {
        item.get("type").and_then(Value::as_str) == Some("input_text")
            && item
                .get("text")
                .and_then(Value::as_str)
                .is_some_and(is_hook_prompt_text)
    });
    if has_visible_hook
        && content.iter().all(|item| {
            item.get("type").and_then(Value::as_str) == Some("input_text")
                && item
                    .get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|text| is_hook_prompt_text(text) || is_contextual_user_text(text))
        })
    {
        return true;
    }
    !content.iter().any(|item| {
        item.get("type").and_then(Value::as_str) == Some("input_text")
            && item
                .get("text")
                .and_then(Value::as_str)
                .is_some_and(|text| is_hook_prompt_text(text) || is_contextual_user_text(text))
    })
}

fn is_hook_prompt_text(text: &str) -> bool {
    let trimmed = text.trim();
    let Some(start_tag_end) = trimmed.find('>') else {
        return false;
    };
    let start_tag = &trimmed[..=start_tag_end];
    if !start_tag
        .get(.."<hook_prompt ".len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("<hook_prompt "))
        || !trimmed.ends_with("</hook_prompt>")
    {
        return false;
    }
    let Some(attribute_start) = start_tag.find("hook_run_id=\"") else {
        return false;
    };
    let value = &start_tag[attribute_start + "hook_run_id=\"".len()..];
    value
        .find('"')
        .is_some_and(|end| !value[..end].trim().is_empty())
}

fn is_contextual_user_text(text: &str) -> bool {
    const MARKER_PAIRS: &[(&str, &str)] = &[
        ("# AGENTS.md instructions", "</INSTRUCTIONS>"),
        ("<environment_context>", "</environment_context>"),
        ("<skill>", "</skill>"),
        ("<user_shell_command>", "</user_shell_command>"),
        ("<turn_aborted>", "</turn_aborted>"),
        ("<subagent_notification>", "</subagent_notification>"),
        ("<recommended_plugins>", "</recommended_plugins>"),
    ];
    let trimmed = text.trim();
    if MARKER_PAIRS.iter().any(|(start, end)| {
        starts_with_ignore_ascii_case(trimmed, start) && ends_with_ignore_ascii_case(trimmed, end)
    }) {
        return true;
    }
    if is_external_context_wrapper(trimmed) {
        return true;
    }
    if let Some(source) = trimmed.strip_prefix("<codex_internal_context source=\"") {
        if let Some((source, remainder)) = source.split_once("\">") {
            let mut source_chars = source.chars();
            if !source.is_empty()
                && source_chars
                    .next()
                    .is_some_and(|ch| ch.is_ascii_lowercase())
                && source_chars
                    .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_')
                && remainder.ends_with("</codex_internal_context>")
            {
                return true;
            }
        }
    }
    if starts_with_ignore_ascii_case(trimmed, "<goal_context>")
        && ends_with_ignore_ascii_case(trimmed, "</goal_context>")
    {
        return true;
    }
    trimmed
        .starts_with("Warning: The maximum number of unified exec processes you can keep open is")
        || (trimmed.starts_with("Warning: apply_patch was requested via ")
            && trimmed.ends_with("Use the apply_patch tool instead of exec_command."))
        || trimmed.starts_with(
            "Warning: Your account was flagged for potentially high-risk cyber activity",
        )
}

fn starts_with_ignore_ascii_case(value: &str, prefix: &str) -> bool {
    value
        .get(..prefix.len())
        .is_some_and(|candidate| candidate.eq_ignore_ascii_case(prefix))
}

fn ends_with_ignore_ascii_case(value: &str, suffix: &str) -> bool {
    value
        .get(value.len().saturating_sub(suffix.len())..)
        .is_some_and(|candidate| candidate.eq_ignore_ascii_case(suffix))
}

fn is_external_context_wrapper(text: &str) -> bool {
    let Some(start_tag_end) = text.find('>') else {
        return false;
    };
    let start_tag = &text[..start_tag_end];
    let Some(key) = start_tag.strip_prefix("<external_") else {
        return false;
    };
    !key.is_empty() && text.ends_with(&format!("</external_{key}>"))
}

fn web_search_event_from_response_item(item: &Value) -> Result<Option<Value>, ProviderError> {
    let item_type = item.get("type").and_then(Value::as_str).ok_or_else(|| {
        ProviderError::UpstreamProtocol("response output item requires a string type".to_string())
    })?;
    if item_type != "web_search_call" {
        return Ok(None);
    }
    let tool_id = item.get("id").and_then(Value::as_str).ok_or_else(|| {
        ProviderError::UpstreamProtocol("web_search_call requires a string id".to_string())
    })?;
    let action = item
        .get("action")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            ProviderError::UpstreamProtocol("web_search_call requires an action object".to_string())
        })?;
    let query = web_search_query_from_action(action)?;
    let sources = web_search_sources_from_action(action)?;
    Ok(Some(json!({
        "type": "web_search_call",
        "id": tool_id,
        "input": {"query": query},
        "content": sources,
    })))
}

fn optional_web_search_action_string<'a>(
    action: &'a serde_json::Map<String, Value>,
    field: &str,
) -> Result<Option<&'a str>, ProviderError> {
    match action.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok((!value.trim().is_empty()).then_some(value.as_str())),
        Some(_) => Err(ProviderError::UpstreamProtocol(format!(
            "web search action {field} must be a string"
        ))),
    }
}

fn web_search_query_from_action(
    action: &serde_json::Map<String, Value>,
) -> Result<String, ProviderError> {
    let action_type = match action.get("type") {
        Some(Value::String(action_type)) => action_type.as_str(),
        Some(_) => {
            return Err(ProviderError::UpstreamProtocol(
                "web search action type must be a string".to_string(),
            ));
        }
        None => {
            return Err(ProviderError::UpstreamProtocol(
                "web search action type must be a string".to_string(),
            ));
        }
    };
    if action_type == "open_page" {
        return Ok(match optional_web_search_action_string(action, "url")? {
            Some(url) => format!("open_page: {url}"),
            None => "open_page".to_string(),
        });
    }
    if action_type == "find_in_page" {
        let pattern = optional_web_search_action_string(action, "pattern")?;
        let url = optional_web_search_action_string(action, "url")?;
        return Ok(match (pattern, url) {
            (Some(pattern), Some(url)) => format!("find_in_page: {pattern} ({url})"),
            (Some(detail), None) | (None, Some(detail)) => format!("find_in_page: {detail}"),
            (None, None) => "find_in_page".to_string(),
        });
    }
    if action_type != "search" {
        return Err(ProviderError::UpstreamProtocol(format!(
            "web search action type {action_type:?} cannot be represented by this facade"
        )));
    }

    let query = match action.get("query") {
        None | Some(Value::Null) => None,
        Some(Value::String(query)) => Some(query.as_str()),
        Some(_) => {
            return Err(ProviderError::UpstreamProtocol(
                "web search action query must be a string".to_string(),
            ));
        }
    };
    let queries = if let Some(queries) = action.get("queries").filter(|value| !value.is_null()) {
        let queries = queries.as_array().ok_or_else(|| {
            ProviderError::UpstreamProtocol(
                "web search action queries must be an array".to_string(),
            )
        })?;
        if queries.iter().any(|query| query.as_str().is_none()) {
            return Err(ProviderError::UpstreamProtocol(
                "web search action queries must contain strings".to_string(),
            ));
        }
        Some(queries)
    } else {
        None
    };
    if let Some(items) = queries.filter(|items| !items.is_empty()) {
        let query_strings: Vec<&str> = items.iter().filter_map(Value::as_str).collect();
        if let Some(query) = query {
            if !query_strings.contains(&query) {
                return Err(ProviderError::UpstreamProtocol(
                    "web search action query conflicts with queries".to_string(),
                ));
            }
            if query_strings.len() == 1 {
                return Ok(query.to_string());
            }
            return Ok(query_strings.join(" | "));
        }
        if query_strings.len() == 1 {
            return Ok(query_strings[0].to_string());
        }
        return Ok(query_strings.join(" | "));
    }
    if let Some(query) = query {
        return Ok(query.to_string());
    }
    Err(ProviderError::UpstreamProtocol(
        "web search action requires a query".to_string(),
    ))
}

fn normalize_native_parts(
    parts: &mut [Value],
    index: usize,
    default_text_type: Option<&str>,
) -> Result<(), ProviderError> {
    let field = if default_text_type.is_some() {
        "content"
    } else {
        "output"
    };
    for (part_idx, part) in parts.iter_mut().enumerate() {
        let invalid = |reason: &str| {
            ProviderError::InvalidRequest(format!("input[{index}].{field}[{part_idx}] {reason}"))
        };
        if part["type"] == "text" {
            if let Some(kind) = default_text_type {
                part["type"] = Value::String(kind.to_string());
            }
        }
        if part["type"] == "output_text" {
            validate_output_text(part).map_err(|reason| invalid(&reason))?;
            continue;
        }
        match part.get("type").and_then(Value::as_str) {
            Some("input_text") => {
                if !part.get("text").is_some_and(Value::is_string) {
                    return Err(invalid("requires string text"));
                }
            }
            Some("input_image") => {
                if part
                    .get("image_url")
                    .and_then(Value::as_str)
                    .is_none_or(|url| url.trim_matches(ASCII_WHITESPACE).is_empty())
                {
                    return Err(invalid("requires a non-empty string image_url"));
                }
                if let Some(detail) = part.get("detail").filter(|v| !v.is_null()) {
                    if !matches!(detail.as_str(), Some("auto" | "low" | "high" | "original")) {
                        return Err(invalid(
                            "image detail must be one of: auto, low, high, original",
                        ));
                    }
                }
            }
            Some("input_audio") => {
                if part
                    .get("audio_url")
                    .and_then(Value::as_str)
                    .is_none_or(|url| url.trim_matches(ASCII_WHITESPACE).is_empty())
                {
                    return Err(invalid("requires a non-empty string audio_url"));
                }
            }
            _ => return Err(invalid("has an unsupported type")),
        }
    }
    Ok(())
}

fn replay_reasoning(item: &Value, target_model: &str, compatible: &HashMap<&str, bool>) -> bool {
    let Some(encrypted) = item["encrypted_content"].as_str().filter(|s| !s.is_empty()) else {
        return true;
    };
    if let Some(&verified) = compatible.get(encrypted) {
        return verified;
    }
    item["model"]
        .as_str()
        .is_none_or(|model| is_reasoning_model_compatible(model, target_model))
}

fn normalize_native_responses_input(
    input: &Value,
    allow_empty: bool,
) -> Result<Vec<Value>, ProviderError> {
    if let Some(s) = input.as_str() {
        return Ok(vec![json!({
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": s}],
        })]);
    }
    let items = input.as_array().ok_or_else(|| {
        ProviderError::InvalidRequest("input must be a string or an array of items".to_string())
    })?;
    if items.is_empty() && !allow_empty {
        return Err(ProviderError::InvalidRequest(
            "input must be a string or a non-empty array".to_string(),
        ));
    }
    let mut normalized = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let obj = item.as_object().ok_or_else(|| {
            ProviderError::InvalidRequest(format!("input[{index}] must be an object"))
        })?;
        let item_type = if let Some(raw_type) = obj.get("type") {
            let Some(type_str) = raw_type.as_str().filter(|s| !s.is_empty()) else {
                return Err(ProviderError::InvalidRequest(format!(
                    "input[{index}].type must be a non-empty string"
                )));
            };
            type_str
        } else if obj.get("role").and_then(Value::as_str).is_some() {
            "message"
        } else {
            return Err(ProviderError::InvalidRequest(format!(
                "input[{index}] requires a string type or role"
            )));
        };

        // Reuse the output contract without projecting hosted calls to chat events.
        let invalid_replay = |err: ProviderError| {
            ProviderError::InvalidRequest(format!("input[{index}] is invalid: {err}"))
        };
        match item_type {
            "message" => {
                validate_response_item_optional_fields(item, item_type).map_err(invalid_replay)?;
                let role = obj
                    .get("role")
                    .and_then(Value::as_str)
                    .filter(|r| matches!(*r, "user" | "assistant" | "system" | "developer"))
                    .ok_or_else(|| {
                        ProviderError::InvalidRequest(format!(
                            "input[{index}].role must be one of: user, assistant, system, developer"
                        ))
                    })?;
                let mut message = item.clone();
                message["type"] = json!("message");
                if role == "system" {
                    message["role"] = json!("developer");
                }
                let kind = if role == "assistant" {
                    "output_text"
                } else {
                    "input_text"
                };
                match message.get_mut("content") {
                    Some(Value::String(text)) => {
                        message["content"] = json!([{"type": kind, "text": text}]);
                    }
                    Some(Value::Array(parts)) => normalize_native_parts(parts, index, Some(kind))?,
                    _ => {
                        return Err(ProviderError::InvalidRequest(format!(
                            "input[{index}].content must be a string or array"
                        )))
                    }
                }
                normalized.push(message);
            }
            "function_call" | "web_search_call" | "image_generation_call" | "reasoning" => {
                validate_response_output_item(item).map_err(invalid_replay)?;
                normalized.push(item.clone());
            }
            "function_call_output" => {
                validate_response_item_optional_fields(item, item_type).map_err(invalid_replay)?;
                if obj
                    .get("call_id")
                    .and_then(Value::as_str)
                    .is_none_or(str::is_empty)
                {
                    return Err(ProviderError::InvalidRequest(format!(
                        "input[{index}] function_call_output requires string call_id"
                    )));
                }
                let mut result = item.clone();
                match result.get_mut("output") {
                    Some(Value::String(_)) => {}
                    Some(Value::Array(parts)) => normalize_native_parts(parts, index, None)?,
                    _ => {
                        return Err(ProviderError::InvalidRequest(format!(
                            "input[{index}] function_call_output requires string or array output"
                        )))
                    }
                }
                normalized.push(result);
            }
            "compaction" | "compaction_summary" | "context_compaction" | "agent_message" => {
                validate_compacted_history_item(obj, index)
                    .map_err(|err| ProviderError::InvalidRequest(err.to_string()))?;
                normalized.push(Value::Object(obj.clone()));
            }
            _ => {
                return Err(ProviderError::InvalidRequest(format!(
                    "input[{index}].type {item_type:?} is not supported by the Codex OAuth Responses endpoint"
                )));
            }
        }
    }
    Ok(normalized)
}

fn normalize_native_function_tool(
    fn_source: &serde_json::Map<String, Value>,
    index: usize,
    label: &str,
) -> Result<Value, ProviderError> {
    let name = fn_source
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim_matches(ASCII_WHITESPACE).is_empty())
        .ok_or_else(|| {
            ProviderError::InvalidRequest(format!(
                "tools[{index}]{label}.name must be a non-empty string"
            ))
        })?;
    let parameters = match fn_source.get("parameters") {
        None | Some(Value::Null) => json!({"type": "object", "properties": {}}),
        Some(Value::Object(map)) => Value::Object(map.clone()),
        Some(_) => {
            return Err(ProviderError::InvalidRequest(format!(
                "tools[{index}]{label} function parameters must be an object"
            )));
        }
    };
    let strict = match fn_source.get("strict") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(val)) => *val,
        Some(_) => {
            return Err(ProviderError::InvalidRequest(format!(
                "tools[{index}]{label} function strict must be a boolean"
            )));
        }
    };
    let mut fn_tool = serde_json::Map::from_iter([
        ("type".to_string(), Value::String("function".to_string())),
        ("name".to_string(), Value::String(name.to_string())),
        ("parameters".to_string(), parameters),
        ("strict".to_string(), Value::Bool(strict)),
    ]);
    match fn_source.get("description") {
        None | Some(Value::Null) => {}
        Some(Value::String(desc)) => {
            fn_tool.insert("description".to_string(), Value::String(desc.clone()));
        }
        Some(_) => {
            return Err(ProviderError::InvalidRequest(format!(
                "tools[{index}]{label} function description must be a string"
            )));
        }
    }
    Ok(Value::Object(fn_tool))
}

fn normalize_native_responses_tools(tools: Option<&[Value]>) -> Result<Vec<Value>, ProviderError> {
    let Some(tools) = tools else {
        return Ok(Vec::new());
    };
    let mut normalized = Vec::with_capacity(tools.len());
    for (index, tool) in tools.iter().enumerate() {
        let obj = tool.as_object().ok_or_else(|| {
            ProviderError::InvalidRequest(format!("tools[{index}] must be an object"))
        })?;
        let tool_type = obj
            .get("type")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                ProviderError::InvalidRequest(format!(
                    "tools[{index}].type must be a non-empty string"
                ))
            })?;
        match tool_type {
            "function" => match obj.get("function") {
                Some(Value::Object(nested)) => {
                    normalized.push(normalize_native_function_tool(nested, index, ".function")?);
                }
                None | Some(Value::Null) => {
                    normalized.push(normalize_native_function_tool(obj, index, "")?);
                }
                Some(_) => {
                    return Err(ProviderError::InvalidRequest(format!(
                        "tools[{index}].function must be an object"
                    )));
                }
            },
            "web_search" | "web_search_preview" | "web_search_preview_2025_03_11" => {
                let mut web_tool = serde_json::Map::from_iter([(
                    "type".to_string(),
                    Value::String("web_search".to_string()),
                )]);
                match obj.get("search_context_size") {
                    None | Some(Value::Null) => {}
                    Some(Value::String(size))
                        if matches!(size.as_str(), "low" | "medium" | "high") =>
                    {
                        web_tool.insert(
                            "search_context_size".to_string(),
                            Value::String(size.clone()),
                        );
                    }
                    Some(_) => {
                        return Err(ProviderError::InvalidRequest(format!(
                            "tools[{index}].search_context_size must be low, medium, or high"
                        )));
                    }
                }
                match obj.get("filters") {
                    None | Some(Value::Null) => {}
                    Some(Value::Object(filters)) => {
                        web_tool.insert("filters".to_string(), Value::Object(filters.clone()));
                    }
                    Some(_) => {
                        return Err(ProviderError::InvalidRequest(format!(
                            "tools[{index}].filters must be an object"
                        )));
                    }
                }
                match obj.get("user_location") {
                    None | Some(Value::Null) => {}
                    Some(Value::Object(loc)) => {
                        web_tool.insert("user_location".to_string(), Value::Object(loc.clone()));
                    }
                    Some(_) => {
                        return Err(ProviderError::InvalidRequest(format!(
                            "tools[{index}].user_location must be an object"
                        )));
                    }
                }
                normalized.push(Value::Object(web_tool));
            }
            "image_generation" => {
                normalized.push(Value::Object(obj.clone()));
            }
            _ => {
                return Err(ProviderError::InvalidRequest(format!(
                    "tools[{index}].type {tool_type:?} is not supported by the Codex OAuth transport"
                )));
            }
        }
    }
    Ok(normalized)
}

fn web_search_sources_from_action(
    action: &serde_json::Map<String, Value>,
) -> Result<Vec<Value>, ProviderError> {
    let is_page_action = matches!(
        action.get("type").and_then(Value::as_str),
        Some("open_page" | "find_in_page")
    );
    match action.get("sources") {
        None | Some(Value::Null) if is_page_action => Ok(Vec::new()),
        None => Err(ProviderError::UpstreamProtocol(
            "web search action sources are required when sources were requested".to_string(),
        )),
        Some(sources) => normalize_web_search_sources(sources),
    }
}

fn normalize_web_search_sources(value: &Value) -> Result<Vec<Value>, ProviderError> {
    let mut out = Vec::new();
    let sources = value.as_array().ok_or_else(|| {
        ProviderError::UpstreamProtocol("web search sources must be an array".to_string())
    })?;
    for (index, source) in sources.iter().enumerate() {
        let object = source.as_object().ok_or_else(|| {
            ProviderError::UpstreamProtocol(format!("web search source {index} must be an object"))
        })?;
        // Upstream can emit sources without a url (e.g. built-in data providers
        // backing a hosted web_search). Skip those rather than failing the whole
        // response; Anthropic web_search_result blocks require a url.
        let url = match object.get("url") {
            None | Some(Value::Null) => continue,
            Some(Value::String(url)) if url.is_empty() => continue,
            Some(Value::String(url)) => url.as_str(),
            Some(_) => {
                return Err(ProviderError::UpstreamProtocol(format!(
                    "web search source {index} url must be a string"
                )));
            }
        };
        let mut result = serde_json::Map::new();
        result.insert("type".to_string(), json!("web_search_result"));
        result.insert("url".to_string(), json!(url));
        if let Some(title) = object.get("title") {
            if !title.is_null() {
                let title = title.as_str().ok_or_else(|| {
                    ProviderError::UpstreamProtocol(format!(
                        "web search source {index} title must be a string"
                    ))
                })?;
                result.insert("title".to_string(), json!(title));
            }
        }
        if let Some(page_age) = object.get("page_age") {
            if !page_age.is_null() {
                let page_age = page_age.as_str().ok_or_else(|| {
                    ProviderError::UpstreamProtocol(format!(
                        "web search source {index} page_age must be a string"
                    ))
                })?;
                result.insert("page_age".to_string(), json!(page_age));
            }
        }
        out.push(Value::Object(result));
    }
    Ok(out)
}

fn set_reasoning_payload(
    payload: &mut serde_json::Map<String, Value>,
    reasoning_effort: Option<&str>,
) -> Result<(), ProviderError> {
    let effort = match reasoning_effort {
        Some(e) if !e.is_empty() && e == e.trim() => e,
        Some(_) => {
            return Err(ProviderError::InvalidRequest(
                "reasoning_effort must be a non-empty string when provided".to_string(),
            ));
        }
        None => return Ok(()),
    };

    payload.insert("reasoning".to_string(), json!({"effort": effort}));

    Ok(())
}

fn set_reasoning_payload_with_options(
    payload: &mut serde_json::Map<String, Value>,
    reasoning_effort: Option<&str>,
    reasoning: Option<&Value>,
) -> Result<(), ProviderError> {
    let mut merged = match payload.get("reasoning") {
        None => serde_json::Map::new(),
        Some(Value::Object(reasoning)) => reasoning.clone(),
        Some(_) => {
            return Err(ProviderError::InvalidRequest(
                "request payload reasoning must be an object".to_string(),
            ));
        }
    };
    if merged.get("mode").is_some_and(|mode| !mode.is_null()) {
        return Err(ProviderError::InvalidRequest(
            "reasoning.mode is not supported by the Codex OAuth HTTP transport".to_string(),
        ));
    }
    merged.shift_remove("mode");

    let mut nested_effort: Option<&str> = None;
    if let Some(reasoning) = reasoning {
        let object = reasoning.as_object().ok_or_else(|| {
            ProviderError::InvalidRequest("reasoning must be an object".to_string())
        })?;
        for key in object.keys() {
            if !matches!(key.as_str(), "effort" | "mode" | "context") {
                return Err(ProviderError::InvalidRequest(format!(
                    "reasoning.{key} is not supported"
                )));
            }
        }
        if let Some(value) = object.get("effort") {
            if !value.is_null() {
                let effort = value
                    .as_str()
                    .filter(|value| !value.is_empty() && *value == value.trim())
                    .ok_or_else(|| {
                        ProviderError::InvalidRequest(
                            "reasoning.effort must be a non-empty string when provided".to_string(),
                        )
                    })?;
                nested_effort = Some(effort);
            }
        }
        if let Some(value) = object.get("mode") {
            if !value.is_null() {
                return Err(ProviderError::InvalidRequest(
                    "reasoning.mode is not supported by the Codex OAuth HTTP transport".to_string(),
                ));
            }
        }
        if let Some(value) = object.get("context") {
            if !value.is_null() {
                let context = value.as_str().ok_or_else(|| {
                    ProviderError::InvalidRequest(
                        "reasoning.context must be one of: auto, current_turn, all_turns"
                            .to_string(),
                    )
                })?;
                if !matches!(context, "auto" | "current_turn" | "all_turns") {
                    return Err(ProviderError::InvalidRequest(
                        "reasoning.context must be one of: auto, current_turn, all_turns"
                            .to_string(),
                    ));
                }
                merged.insert("context".to_string(), Value::String(context.to_string()));
            }
        }
    }

    if let (Some(top_level), Some(nested)) = (reasoning_effort, nested_effort) {
        if top_level != nested {
            return Err(ProviderError::InvalidRequest(
                "reasoning_effort conflicts with reasoning.effort".to_string(),
            ));
        }
    }
    let effort = reasoning_effort.or(nested_effort);
    if let Some(effort) = effort {
        if effort.is_empty() || effort != effort.trim() {
            return Err(ProviderError::InvalidRequest(
                "reasoning_effort must be a non-empty string when provided".to_string(),
            ));
        }
        merged.insert("effort".to_string(), Value::String(effort.to_string()));
    }

    if !merged.is_empty() {
        payload.insert("reasoning".to_string(), Value::Object(merged));
    }
    Ok(())
}

fn apply_generation_controls(
    _payload: &mut serde_json::Map<String, Value>,
    _model: &str,
    controls: &GenerationControls,
) -> Result<(), ProviderError> {
    if controls
        .reasoning
        .as_ref()
        .and_then(Value::as_object)
        .and_then(|reasoning| reasoning.get("mode"))
        .is_some_and(|mode| !mode.is_null())
    {
        return Err(ProviderError::InvalidRequest(
            "reasoning.mode is not supported by the Codex OAuth HTTP transport".to_string(),
        ));
    }
    if controls.safety_identifier.is_some() {
        return Err(ProviderError::InvalidRequest(
            "safety_identifier is not supported by the Codex OAuth HTTP transport".to_string(),
        ));
    }
    if let Some(options) = &controls.prompt_cache_options {
        if !options.is_null() {
            return Err(ProviderError::InvalidRequest(
                "prompt_cache_options is not supported by the Codex OAuth HTTP transport"
                    .to_string(),
            ));
        }
    }
    Ok(())
}

fn validate_private_request_controls(
    temperature: Option<f64>,
    max_tokens: Option<i64>,
    stop: Option<&[String]>,
) -> Result<(), ProviderError> {
    if temperature.is_some() {
        return Err(ProviderError::InvalidRequest(
            "temperature is not supported by the private Codex OAuth HTTP transport".to_string(),
        ));
    }
    if max_tokens.is_some() {
        return Err(ProviderError::InvalidRequest(
            "max_tokens is not supported by the private Codex OAuth HTTP transport".to_string(),
        ));
    }
    if stop.is_some() {
        return Err(ProviderError::InvalidRequest(
            "stop is not supported by the private Codex OAuth HTTP transport".to_string(),
        ));
    }
    Ok(())
}

fn validate_normalized_tool_choice(tool_choice: Option<&Value>) -> Result<(), ProviderError> {
    let Some(tool_choice) = tool_choice else {
        return Ok(());
    };
    match tool_choice {
        Value::String(choice) if matches!(choice.as_str(), "auto" | "none" | "required") => Ok(()),
        Value::Object(object)
            if object.len() == 2
                && object.get("type").and_then(Value::as_str) == Some("function")
                && object
                    .get("name")
                    .and_then(Value::as_str)
                    .is_some_and(|name| !name.is_empty()) =>
        {
            Ok(())
        }
        Value::Object(object)
            if object.len() == 1
                && object.get("type").and_then(Value::as_str) == Some("web_search") =>
        {
            Ok(())
        }
        _ => Err(ProviderError::InvalidRequest(
            "tool_choice is not a valid normalized private Responses tool choice".to_string(),
        )),
    }
}

fn merge_text_verbosity(
    text: Option<&Value>,
    verbosity: Option<&str>,
) -> Result<Option<Value>, ProviderError> {
    let mut object = match text {
        None | Some(Value::Null) => serde_json::Map::new(),
        Some(Value::Object(object)) => object.clone(),
        Some(_) => {
            return Err(ProviderError::InvalidRequest(
                "text must be an object when provided".to_string(),
            ));
        }
    };
    if let Some(existing) = object.get("verbosity") {
        if !existing.is_null() && !matches!(existing.as_str(), Some("low" | "medium" | "high")) {
            return Err(ProviderError::InvalidRequest(
                "text.verbosity must be one of: low, medium, high".to_string(),
            ));
        }
    }
    if object.get("verbosity").is_some_and(Value::is_null) {
        object.shift_remove("verbosity");
    }
    let Some(verbosity) = verbosity else {
        return Ok(text
            .filter(|value| !value.is_null())
            .map(|_| Value::Object(object)));
    };
    if !matches!(verbosity, "low" | "medium" | "high") {
        return Err(ProviderError::InvalidRequest(
            "verbosity must be one of: low, medium, high".to_string(),
        ));
    }
    if let Some(existing) = object.get("verbosity") {
        if !existing.is_null() && existing.as_str() != Some(verbosity) {
            return Err(ProviderError::InvalidRequest(
                "verbosity conflicts with text.verbosity".to_string(),
            ));
        }
    }
    object.insert(
        "verbosity".to_string(),
        Value::String(verbosity.to_string()),
    );
    Ok(Some(Value::Object(object)))
}

fn tool_call_from_response_item(item: &Value) -> Result<Option<ToolCall>, ProviderError> {
    let typ = item.get("type").and_then(Value::as_str).ok_or_else(|| {
        ProviderError::UpstreamProtocol("response output item requires a string type".to_string())
    })?;
    if typ == "custom_tool_call" {
        return Err(ProviderError::UpstreamProtocol(
            "custom_tool_call is not supported by the public tool contract".to_string(),
        ));
    }
    if typ != "function_call" {
        return Ok(None);
    }
    let name = item
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            ProviderError::UpstreamProtocol(format!("{typ} requires a non-empty string name"))
        })?;
    let argument_field = "arguments";
    let raw_args = item
        .get(argument_field)
        .and_then(Value::as_str)
        .ok_or_else(|| {
            ProviderError::UpstreamProtocol(format!("{typ} {argument_field} must be a string"))
        })?;

    let call_id = item
        .get("call_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            ProviderError::UpstreamProtocol(format!("{typ} requires a non-empty string call_id"))
        })?
        .to_string();

    Ok(Some(ToolCall {
        id: call_id,
        name: name.to_string(),
        arguments: raw_args.to_string(),
    }))
}

pub fn text_from_response_items(items: &[Value]) -> Result<String, ProviderError> {
    let mut parts: Vec<String> = Vec::new();
    for item in items {
        let item_type = item.get("type").and_then(Value::as_str).ok_or_else(|| {
            ProviderError::UpstreamProtocol(
                "response output item requires a string type".to_string(),
            )
        })?;
        if item_type != "message" {
            if !matches!(
                item_type,
                "function_call" | "image_generation_call" | "reasoning" | "web_search_call"
            ) {
                return Err(ProviderError::UpstreamProtocol(
                    "response output item has an unsupported type".to_string(),
                ));
            }
            continue;
        }
        if item.get("role").and_then(Value::as_str) != Some("assistant") {
            return Err(ProviderError::UpstreamProtocol(
                "response message item role must be 'assistant'".to_string(),
            ));
        }
        let content = item
            .get("content")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                ProviderError::UpstreamProtocol(
                    "response message item requires a content array".to_string(),
                )
            })?;
        for (index, part) in content.iter().enumerate() {
            let map = part.as_object().ok_or_else(|| {
                ProviderError::UpstreamProtocol(format!(
                    "response message content[{index}] must be an object"
                ))
            })?;
            let part_type = map.get("type").and_then(Value::as_str);
            if part_type != Some("output_text") {
                return Err(ProviderError::UpstreamProtocol(
                    "response message content has an unsupported type".to_string(),
                ));
            }
            let text = map.get("text").and_then(Value::as_str).ok_or_else(|| {
                ProviderError::UpstreamProtocol(format!(
                    "response message content[{index}] requires string text"
                ))
            })?;
            if !text.is_empty() {
                parts.push(text.to_string());
            }
        }
    }
    Ok(parts.join(""))
}

pub(crate) fn parse_usage(value: &Value) -> Result<Usage, ProviderError> {
    let invalid = |message: String| ProviderError::UpstreamProtocol(message);
    let obj = value
        .as_object()
        .ok_or_else(|| invalid("usage must be an object".to_string()))?;
    if let Some(field) = [
        "prompt_tokens",
        "completion_tokens",
        "prompt_tokens_details",
        "cached_input_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
    ]
    .into_iter()
    .find(|field| obj.contains_key(*field))
    {
        return Err(invalid(format!(
            "usage contains unsupported public alias field {field:?}"
        )));
    }
    let count = |fields: &Value, key: &str| {
        non_negative_safe_integer(&fields[key])
            .ok_or_else(|| invalid(format!("usage {key} must be a non-negative integer")))
    };
    let prompt = count(value, "input_tokens")?;
    let completion = count(value, "output_tokens")?;
    let total = count(value, "total_tokens")?;
    if prompt.checked_add(completion) != Some(total) {
        return Err(invalid(
            "usage total_tokens must equal input_tokens plus output_tokens".to_string(),
        ));
    }

    let (cached_tokens, cache_write_tokens) = match obj.get("input_tokens_details") {
        None | Some(Value::Null) => (None, None),
        Some(details @ Value::Object(_)) => {
            let cached = count(details, "cached_tokens")?;
            let written = (!details["cache_write_tokens"].is_null())
                .then(|| count(details, "cache_write_tokens"))
                .transpose()?;
            (Some(cached), written)
        }
        _ => {
            return Err(invalid(
                "usage input_tokens_details must be an object or null".to_string(),
            ))
        }
    };

    let reasoning_tokens = match obj.get("output_tokens_details") {
        None | Some(Value::Null) => None,
        Some(details @ Value::Object(_)) => (!details["reasoning_tokens"].is_null())
            .then(|| count(details, "reasoning_tokens"))
            .transpose()?,
        _ => {
            return Err(invalid(
                "usage output_tokens_details must be an object or null".to_string(),
            ))
        }
    };

    Ok(Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: total,
        cached_tokens,
        cache_write_tokens,
        reasoning_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    const CHATGPT_OAUTH_DEFAULT_MODEL: &str = "test-model";
    const TEST_ACCOUNT_ID: &str = "test-account";

    fn resolved_model_for_test(
        slug: &str,
        use_responses_lite: bool,
        supports_image_detail_original: bool,
    ) -> ResolvedModel {
        resolved_model_from_row_for_test(live_model_row_for_test(
            slug,
            use_responses_lite,
            supports_image_detail_original,
        ))
    }

    fn live_model_row_for_test(
        slug: &str,
        use_responses_lite: bool,
        supports_image_detail_original: bool,
    ) -> Value {
        json!({
            "slug": slug,
            "display_name": "Test Model",
            "description": "live catalog fixture",
            "default_reasoning_level": "medium",
            "supported_reasoning_levels": [
                {"effort": "low", "description": "low"},
                {"effort": "medium", "description": "medium"},
                {"effort": "high", "description": "high"},
                {"effort": "xhigh", "description": "xhigh"},
                {"effort": "max", "description": "max"}
            ],
            "visibility": "list",
            "supported_in_api": true,
            "priority": 0,
            "service_tiers": [{"id": "priority", "name": "Priority", "description": "Priority"}],
            "default_service_tier": null,
            "support_verbosity": true,
            "default_verbosity": "medium",
            "supports_image_detail_original": supports_image_detail_original,
            "context_window": 100000,
            "max_context_window": 120000,
            "auto_compact_token_limit": null,
            "input_modalities": ["text", "image"],
            "use_responses_lite": use_responses_lite
        })
    }

    fn resolved_model_from_row_for_test(row: Value) -> ResolvedModel {
        let slug = row["slug"].as_str().unwrap().to_string();
        let snapshot = snapshot_from_rows_for_test(vec![row]);
        let model = snapshot.model(&slug).unwrap();
        ResolvedModel { snapshot, model }
    }

    fn snapshot_from_rows_for_test(rows: Vec<Value>) -> Arc<ModelCatalogSnapshot> {
        let cache = ModelCatalogCache::new(std::time::Duration::from_secs(60));
        let key = CatalogKey {
            account_id: TEST_ACCOUNT_ID.to_string(),
            base_url: "https://example.invalid".to_string(),
            client_version: pinned_codex_compatibility_version().to_string(),
        };
        let body = serde_json::to_vec(&json!({"models": rows})).unwrap();
        cache
            .snapshot(key, move || Ok((body, Some("test-etag".to_string()))))
            .unwrap()
    }

    #[test]
    fn provider_rejects_unsafe_base_urls() {
        for base_url in [
            "not-a-url",
            "ftp://example.com/codex",
            "https://user:secret@example.com/codex",
            "https://example.com/codex?mode=test",
            "https://example.com/codex#fragment",
            " https://example.com/codex",
            "https://example.com/codex ",
            "https:///codex",
            "http://example.com\n.evil/codex",
            "https://example.com/a path",
            "https://example.com/%",
            "https://example.com/%zz",
            "https://example.com/%0G",
        ] {
            assert!(
                ChatGPTOAuthProvider::new(String::new(), base_url.to_string(), None, None,)
                    .is_err()
            );
        }
        assert!(ChatGPTOAuthProvider::new(
            String::new(),
            "https://example.com/codex%20api".to_string(),
            None,
            None,
        )
        .is_ok());
    }

    #[test]
    fn image_capability_scans_only_responses_message_content() {
        let opaque_image_shape = json!({"type": "input_image", "detail": "original"});
        let mut payload = json!({
            "input": [{
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hello"}]
            }],
            "tools": [{"type": "function", "parameters": {"example": opaque_image_shape}}],
            "client_metadata": {"example": {"type": "input_image", "detail": "original"}}
        });
        assert!(!value_has_input_image(&payload));
        assert!(!value_has_image_detail(&payload));
        assert!(!value_has_original_image_detail(&payload));

        payload["input"][0]["content"] = json!([{
            "type": "input_image",
            "image_url": "data:image/png;base64,AAAA",
            "detail": "original"
        }]);
        assert!(value_has_input_image(&payload));
        assert!(value_has_image_detail(&payload));
        assert!(value_has_original_image_detail(&payload));
    }

    trait LegacyResponsesPayload {
        #[allow(clippy::too_many_arguments)]
        fn responses_payload(
            &self,
            messages: &[Message],
            tools: Option<&[ToolSchema]>,
            reasoning_effort: Option<&str>,
            stop: Option<&[String]>,
            prompt_cache_key: Option<&str>,
            max_tokens: Option<i64>,
            previous_response_id: Option<&str>,
            model: Option<&str>,
            tool_choice: Option<&Value>,
            service_tier: Option<&str>,
            text: Option<&Value>,
            client_metadata: Option<&ClientMetadata>,
            codex_metadata: Option<bool>,
            responses_lite: Option<&Value>,
            parallel_tool_calls: Option<bool>,
        ) -> Result<FinalizedResponsesRequest, ProviderError>;
    }

    impl LegacyResponsesPayload for ChatGPTOAuthProvider {
        fn responses_payload(
            &self,
            messages: &[Message],
            tools: Option<&[ToolSchema]>,
            reasoning_effort: Option<&str>,
            stop: Option<&[String]>,
            prompt_cache_key: Option<&str>,
            max_tokens: Option<i64>,
            previous_response_id: Option<&str>,
            model: Option<&str>,
            tool_choice: Option<&Value>,
            service_tier: Option<&str>,
            text: Option<&Value>,
            client_metadata: Option<&ClientMetadata>,
            codex_metadata: Option<bool>,
            responses_lite: Option<&Value>,
            parallel_tool_calls: Option<bool>,
        ) -> Result<FinalizedResponsesRequest, ProviderError> {
            let slug = model.unwrap_or("test-model");
            let explicit_lite = responses_lite.and_then(Value::as_bool).unwrap_or(false);
            let resolved = resolved_model_for_test(slug, explicit_lite, true);
            self.responses_payload_with_controls(
                messages,
                tools,
                reasoning_effort,
                stop,
                prompt_cache_key,
                max_tokens,
                previous_response_id,
                &resolved,
                tool_choice,
                service_tier,
                text,
                client_metadata,
                codex_metadata,
                responses_lite,
                parallel_tool_calls,
                &GenerationControls::default(),
            )
        }
    }

    fn finalize_responses_request(
        payload: Value,
        model: &str,
        responses_lite: Option<&Value>,
        text: Option<&Value>,
        service_tier: Option<&str>,
        endpoint: ResponsesEndpointKind,
    ) -> Result<FinalizedResponsesRequest, ProviderError> {
        let resolved = resolved_model_for_test(model, false, true);
        super::finalize_responses_request(
            payload,
            &resolved,
            responses_lite,
            text,
            service_tier,
            endpoint,
        )
    }

    fn usage_from_response(value: &Value) -> Option<Usage> {
        parse_usage(value).ok()
    }

    #[test]
    fn provider_without_an_override_uses_a_finite_request_timeout() {
        let provider = ChatGPTOAuthProvider::new(
            "gpt-5.5".to_string(),
            "http://127.0.0.1:1".to_string(),
            None,
            None,
        )
        .unwrap();
        assert_eq!(provider.timeout, CHATGPT_OAUTH_DEFAULT_TIMEOUT);
        assert_eq!(provider.catalog_timeout, MODEL_CATALOG_TIMEOUT);
    }

    #[test]
    fn catalog_timeout_is_independent_of_request_timeout() {
        let provider = |timeout| {
            ChatGPTOAuthProvider::new_with_catalog_timeout(
                String::new(),
                "http://127.0.0.1:1".to_string(),
                None,
                None,
                Some(timeout),
            )
        };
        let custom = std::time::Duration::from_millis(2500);
        let configured = provider(custom).unwrap();
        assert_eq!(configured.catalog_timeout, custom);
        assert_eq!(configured.timeout, CHATGPT_OAUTH_DEFAULT_TIMEOUT);
        assert!(provider(std::time::Duration::ZERO).is_err());
    }

    #[test]
    fn provider_rejects_zero_model_catalog_ttl() {
        let result = ChatGPTOAuthProvider::new_with_catalog_ttl(
            "gpt-5.5".to_string(),
            "http://127.0.0.1:1".to_string(),
            None,
            None,
            std::time::Duration::ZERO,
        );
        assert!(
            matches!(result, Err(ProviderError::InvalidRequest(message)) if message.contains("TTL"))
        );
    }

    #[test]
    fn optional_model_etag_headers_ignore_invalid_or_empty_metadata() {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(
            "etag",
            reqwest::header::HeaderValue::from_bytes(b"\xff").unwrap(),
        );
        assert_eq!(optional_header_text(&headers, "etag"), None);

        headers.insert("etag", reqwest::header::HeaderValue::from_static("   "));
        assert_eq!(optional_header_text(&headers, "etag"), None);

        headers.insert(
            "x-models-etag",
            reqwest::header::HeaderValue::from_static("  live-etag  "),
        );
        assert_eq!(
            optional_header_text(&headers, "x-models-etag"),
            Some("live-etag")
        );
    }

    #[test]
    fn authenticated_sse_failure_events_redact_request_credentials_before_aggregation() {
        use std::io::{Read, Write};

        let auth_path = std::env::temp_dir().join(format!(
            "codex-provider-sse-redaction-{}.json",
            uuid::Uuid::new_v4()
        ));
        let secrets = [
            "header.e30.signature",
            "refresh-token",
            "header.e30.id-signature",
            TEST_ACCOUNT_ID,
        ];
        std::fs::write(
            &auth_path,
            serde_json::to_vec(&json!({
                "auth_mode": "chatgpt",
                "tokens": {
                    "access_token": secrets[0],
                    "refresh_token": secrets[1],
                    "id_token": secrets[2],
                    "account_id": secrets[3]
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let failure_message = secrets.join(" ");
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0_u8; 8192];
            let _ = stream.read(&mut request).unwrap();
            let body = format!(
                "data: {}\n\n",
                serde_json::to_string(&json!({
                    "type": "response.failed",
                    "response": {
                        "error": {
                            "message": failure_message,
                            "metadata": {"credential_echo": failure_message}
                        }
                    }
                }))
                .unwrap()
            );
            write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        )
        .unwrap();
            stream.flush().unwrap();
        });

        let provider = ChatGPTOAuthProvider::new(
            String::new(),
            format!("http://{address}"),
            Some(auth_path.to_string_lossy().to_string()),
            Some(std::time::Duration::from_secs(2)),
        )
        .unwrap();
        let error = provider
            .collect_response_output_items(FinalizedResponsesRequest {
                payload: json!({}),
                use_responses_lite: false,
                replay_input: ReplayInput::default(),
                account_id: TEST_ACCOUNT_ID.to_string(),
                client_version: pinned_codex_compatibility_version().to_string(),
                comp_hash: None,
            })
            .unwrap_err()
            .to_string();
        assert!(error.contains("***"));
        for secret in secrets {
            assert!(!error.contains(secret));
        }

        server.join().unwrap();
        std::fs::remove_file(auth_path).unwrap();
    }

    fn with_response_events<T>(
        events: Vec<Value>,
        run: impl FnOnce(&ChatGPTOAuthProvider, PreparedChatStream) -> T,
    ) -> T {
        let body = events
            .into_iter()
            .map(|event| format!("data: {event}\n\n"))
            .collect();
        with_response_sse(body, run)
    }

    fn with_response_sse<T>(
        body: String,
        run: impl FnOnce(&ChatGPTOAuthProvider, PreparedChatStream) -> T,
    ) -> T {
        use std::io::{Read, Write};

        let auth_path = std::env::temp_dir().join(format!(
            "codex-provider-response-error-{}.json",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(
            &auth_path,
            serde_json::to_vec(&json!({
                "auth_mode": "chatgpt",
                "tokens": {
                    "access_token": "header.e30.signature",
                    "refresh_token": "refresh-token",
                    "id_token": "header.e30.signature",
                    "account_id": TEST_ACCOUNT_ID
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0_u8; 8192];
            let _ = stream.read(&mut request).unwrap();
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .unwrap();
            stream.flush().unwrap();
        });

        let provider = ChatGPTOAuthProvider::new(
            String::new(),
            format!("http://{address}"),
            Some(auth_path.to_string_lossy().to_string()),
            Some(std::time::Duration::from_secs(2)),
        )
        .unwrap();
        let prepared = PreparedChatStream {
            request: FinalizedResponsesRequest {
                payload: json!({}),
                use_responses_lite: false,
                replay_input: ReplayInput::default(),
                account_id: TEST_ACCOUNT_ID.to_string(),
                client_version: pinned_codex_compatibility_version().to_string(),
                comp_hash: None,
            },
            extra_headers: HashMap::new(),
            cancellation: None,
            delivery: None,
        };
        let result = run(&provider, prepared);
        server.join().unwrap();
        std::fs::remove_file(auth_path).unwrap();
        result
    }

    fn response_events_error(events: Vec<Value>, nonstream: bool) -> ProviderError {
        with_response_events(events, |provider, prepared| {
            if nonstream {
                provider.chat_prepared(prepared).map(|_| ())
            } else {
                provider.stream_prepared_chat(prepared, |_| Ok(()))
            }
        })
        .unwrap_err()
    }

    fn duplicate_tool_call_response_error(nonstream: bool) -> ProviderError {
        response_events_error(
            vec![
                json!({
                    "type": "response.output_item.done",
                    "item": {
                        "type": "function_call",
                        "call_id": "duplicate-call",
                        "name": "first",
                        "arguments": "{}"
                    }
                }),
                json!({
                    "type": "response.output_item.done",
                    "item": {
                        "type": "function_call",
                        "call_id": "duplicate-call",
                        "name": "second",
                        "arguments": "{}"
                    }
                }),
            ],
            nonstream,
        )
    }

    #[test]
    fn streaming_response_rejects_duplicate_function_call_ids() {
        let error = duplicate_tool_call_response_error(false);
        assert!(matches!(
            error,
            ProviderError::UpstreamProtocol(message) if message.contains("duplicate call_id")
        ));
    }

    #[test]
    fn nonstream_response_rejects_duplicate_function_call_ids() {
        let error = duplicate_tool_call_response_error(true);
        assert!(matches!(
            error,
            ProviderError::UpstreamProtocol(message) if message.contains("duplicate call_id")
        ));
    }

    #[test]
    fn streaming_response_rejects_custom_tool_calls() {
        let error = response_events_error(
            vec![json!({
                "type": "response.output_item.done",
                "item": {
                    "type": "custom_tool_call",
                    "call_id": "custom-call",
                    "name": "shell",
                    "input": "{\"command\":\"pwd\"}"
                }
            })],
            false,
        );
        assert!(matches!(
            error,
            ProviderError::UpstreamProtocol(message) if message.contains("custom_tool_call")
        ));
    }

    #[test]
    fn nonstream_response_rejects_custom_tool_calls() {
        let error = response_events_error(
            vec![json!({
                "type": "response.output_item.done",
                "item": {
                    "type": "custom_tool_call",
                    "call_id": "custom-call",
                    "name": "shell",
                    "input": "{\"command\":\"pwd\"}"
                }
            })],
            true,
        );
        assert!(matches!(
            error,
            ProviderError::UpstreamProtocol(message) if message.contains("custom_tool_call")
        ));
    }

    #[test]
    fn response_chain_store_clones_items_and_supports_branches() {
        let store = ResponseChainStore::new(256);
        let initial_input = vec![json!({"type": "message", "role": "user", "content": []})];
        let initial_output = vec![json!({
            "type": "reasoning",
            "id": "reasoning-root",
            "encrypted_content": "opaque-root",
            "summary": []
        })];
        store
            .commit(
                TEST_ACCOUNT_ID,
                "resp-root",
                &initial_input,
                &initial_output,
            )
            .unwrap();

        let expected_root: Vec<Value> = initial_input
            .iter()
            .chain(initial_output.iter())
            .cloned()
            .collect();
        let mut caller_copy = store.resolve(TEST_ACCOUNT_ID, "resp-root").unwrap();
        caller_copy[1]["encrypted_content"] = json!("mutated");
        assert_eq!(
            store.resolve(TEST_ACCOUNT_ID, "resp-root").unwrap(),
            expected_root
        );

        let mut branch_a_input = expected_root.clone();
        branch_a_input.push(json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "A"}]}));
        let mut branch_b_input = expected_root.clone();
        branch_b_input.push(json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "B"}]}));
        store
            .commit(
                TEST_ACCOUNT_ID,
                "resp-a",
                &branch_a_input,
                &[json!({"type": "function_call", "call_id": "call-a", "name": "a", "arguments": "{}"})],
            )
            .unwrap();
        store
            .commit(
                TEST_ACCOUNT_ID,
                "resp-b",
                &branch_b_input,
                &[json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "B"}]})],
            )
            .unwrap();

        assert_eq!(
            store.resolve(TEST_ACCOUNT_ID, "resp-a").unwrap()[2],
            branch_a_input[2]
        );
        assert_eq!(
            store.resolve(TEST_ACCOUNT_ID, "resp-b").unwrap()[2],
            branch_b_input[2]
        );
    }

    #[test]
    fn response_chain_store_requires_compaction_only_for_known_hash_mismatches() {
        let store = ResponseChainStore::new(4);
        store
            .commit_for_model(
                TEST_ACCOUNT_ID,
                "resp-hashed",
                &ReplayInput {
                    items: vec![json!({"type": "message", "role": "user", "content": []})],
                    ..Default::default()
                },
                vec![],
                Some("family-a"),
                "test-model",
                None,
            )
            .unwrap();

        assert!(store
            .replay_input(
                TEST_ACCOUNT_ID,
                Some("resp-hashed"),
                Some("family-a"),
                vec![]
            )
            .is_ok());
        assert!(store.resolve(TEST_ACCOUNT_ID, "resp-hashed").is_ok());
        assert!(matches!(
            store.replay_input(TEST_ACCOUNT_ID, Some("resp-hashed"), Some("family-b"), vec![]),
            Err(ProviderError::InvalidRequest(message)) if message.contains("requires compaction")
        ));
    }

    fn write_auth(path: &std::path::Path, account_id: &str) {
        std::fs::write(
            path,
            serde_json::to_vec(&json!({
                "auth_mode": "chatgpt",
                "tokens": {
                    "access_token": "header.e30.signature",
                    "refresh_token": "refresh-token",
                    "id_token": "header.e30.signature",
                    "account_id": account_id
                }
            }))
            .unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn prepared_request_rejects_an_authenticated_account_switch_before_transport() {
        let auth_path = std::env::temp_dir().join(format!(
            "codex-provider-account-switch-{}.json",
            uuid::Uuid::new_v4()
        ));
        write_auth(&auth_path, TEST_ACCOUNT_ID);
        let provider = ChatGPTOAuthProvider::new(
            String::new(),
            "http://127.0.0.1:1".to_string(),
            Some(auth_path.to_string_lossy().to_string()),
            Some(std::time::Duration::from_millis(100)),
        )
        .unwrap();
        let messages = vec![
            Message::new(
                MessageRole::System,
                "Answer.".to_string(),
                vec![],
                None,
                None,
            )
            .unwrap(),
            Message::new(MessageRole::User, "Hello".to_string(), vec![], None, None).unwrap(),
        ];
        let prepared = provider
            .prepare_chat_stream_for_resolved_model_with_controls(
                &messages,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                resolved_model_for_test("live-model", false, true),
                None,
                None,
                None,
                None,
                None,
                None,
                Some(false),
                &GenerationControls::default(),
            )
            .unwrap();

        write_auth(&auth_path, "other-account");
        let error = provider
            .stream_prepared_chat(prepared, |_| Ok(()))
            .unwrap_err();
        assert!(matches!(error, ProviderError::Auth(_)));
        std::fs::remove_file(auth_path).unwrap();
    }

    #[test]
    fn reasoning_provenance_is_account_scoped_and_bounded_to_committed_output() {
        let store = ResponseChainStore::new(1);
        let input = json!({"type":"reasoning", "encrypted_content":"input"});
        let output = json!({"type":"reasoning", "encrypted_content":"output"});
        let second = json!({"type":"reasoning", "encrypted_content":"second"});
        store
            .commit(TEST_ACCOUNT_ID, "a", &[input], &[output, second])
            .unwrap();
        assert_eq!(
            store.reasoning_model(TEST_ACCOUNT_ID, "input").unwrap(),
            None
        );
        assert_eq!(
            store.reasoning_model("other-account", "output").unwrap(),
            None
        );
        for encrypted in ["output", "second"] {
            assert_eq!(
                store
                    .reasoning_model(TEST_ACCOUNT_ID, encrypted)
                    .unwrap()
                    .as_deref(),
                Some("test-model")
            );
        }
        store.commit(TEST_ACCOUNT_ID, "b", &[], &[]).unwrap();
        for encrypted in ["output", "second"] {
            assert_eq!(
                store.reasoning_model(TEST_ACCOUNT_ID, encrypted).unwrap(),
                None
            );
        }
    }

    #[test]
    fn stripping_reasoning_model_preserves_wire_key_order() {
        let item = json!({
            "type": "reasoning", "model": "gpt-5.4", "id": "r",
            "encrypted_content": "opaque", "summary": []
        });
        let wire = ReplayInput::new(vec![item], |_| None).wire_input("gpt-5.4");
        assert_eq!(
            wire[0].as_object().unwrap().keys().collect::<Vec<_>>(),
            ["type", "id", "encrypted_content", "summary"]
        );
    }

    #[test]
    fn unverified_reasoning_hint_stays_local_across_response_ids() {
        let golden: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/native-responses-media.json"
        ))
        .unwrap();
        let cross = &golden["cross_model"];
        let source = cross["source"].as_str().unwrap();
        let target = cross["target"].as_str().unwrap();
        let case = &golden["unverified_hint"];
        let input = json!([case["user"], cross["output"][0]]);
        let wire = json!([case["user"], case["wire_reasoning"]]);
        let encrypted = case["wire_reasoning"]["encrypted_content"]
            .as_str()
            .unwrap();
        let store = ResponseChainStore::new(RESPONSE_CHAIN_CAPACITY);
        let full = |items: &Value| {
            store
                .replay_input(
                    "a",
                    None,
                    None,
                    normalize_native_responses_input(items, false).unwrap(),
                )
                .unwrap()
        };
        let replay = |id| store.replay_input("a", Some(id), None, vec![]).unwrap();
        let mut turn = full(&input);
        for id in ["r1", "r2", "r3"] {
            let request = finalize_responses_request(
                json!({"input":turn.items, "tools":[]}),
                source,
                None,
                None,
                None,
                ResponsesEndpointKind::Standard,
            )
            .unwrap();
            assert_eq!(request.payload["input"], wire);
            store
                .commit_for_model("a", id, &request.replay_input, vec![], None, source, None)
                .unwrap();
            assert_eq!(store.reasoning_model("a", encrypted).unwrap(), None);
            let switched = full(&input).wire_input(target);
            assert_eq!(switched, vec![case["user"].clone()]);
            assert_eq!(replay(id).wire_input(target), switched);
            assert_eq!(full(&wire).wire_input(target), *wire.as_array().unwrap());
            turn = replay(id);
        }
        store
            .commit_for_model(
                "a",
                "verified",
                &ReplayInput::default(),
                vec![case["wire_reasoning"].clone()],
                None,
                target,
                None,
            )
            .unwrap();
        assert_eq!(
            replay("r3").wire_input(target),
            full(&input).wire_input(target)
        );
        assert_eq!(replay("r3").wire_input(target).len(), 2);
        assert_eq!(replay("r3").wire_input(source), vec![case["user"].clone()]);
    }

    #[test]
    fn model_switch_preserves_filtered_history_for_later_replay() {
        let golden: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/native-responses-media.json"
        ))
        .unwrap();
        let case = &golden["multi_hop"];
        let source = golden["cross_model"]["source"].as_str().unwrap();
        let target = golden["cross_model"]["target"].as_str().unwrap();
        let input = case["input"].as_array().unwrap();
        let next = case["next"].as_array().unwrap();
        let output = case["output"].as_array().unwrap();
        let restored = case["restored"].as_array().unwrap();
        for (hinted, late_verification) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            let store = ResponseChainStore::new(RESPONSE_CHAIN_CAPACITY);
            let (first, reply) = input.split_at(if hinted { input.len() } else { 1 });
            let replay = |id, items: &[Value]| {
                store
                    .replay_input(
                        "a",
                        id,
                        None,
                        normalize_native_responses_input(&json!(items), id.is_some()).unwrap(),
                    )
                    .unwrap()
            };
            store
                .commit_for_model(
                    "a",
                    "r1",
                    &replay(None, first),
                    reply.to_vec(),
                    None,
                    source,
                    None,
                )
                .unwrap();
            let second = replay(Some("r1"), next);
            assert_eq!(json!(second.wire_input(target)), case["filtered"]);
            store
                .commit_for_model("a", "r2", &second, output.clone(), None, target, None)
                .unwrap();
            let model = if late_verification {
                store
                    .commit_for_model(
                        "a",
                        "verify",
                        &ReplayInput::default(),
                        restored[1..3].to_vec(),
                        None,
                        target,
                        None,
                    )
                    .unwrap();
                target
            } else {
                source
            };
            let full = [input.as_slice(), next, output].concat();
            assert_eq!(replay(None, &full).wire_input(model), *restored);
            assert_eq!(replay(Some("r2"), &[]).wire_input(model), *restored);
        }
    }

    #[test]
    fn live_reasoning_source_overrides_client_model_and_applies_to_earlier_input() {
        let golden: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/native-responses-media.json"
        ))
        .unwrap();
        let case = &golden["late_verification"];
        let source = golden["cross_model"]["source"].as_str().unwrap();
        let target = golden["cross_model"]["target"].as_str().unwrap();
        let store = ResponseChainStore::new(RESPONSE_CHAIN_CAPACITY);
        let replay = |items: &Value| {
            store
                .replay_input(
                    "a",
                    None,
                    None,
                    normalize_native_responses_input(items, false).unwrap(),
                )
                .unwrap()
        };
        let input = replay(&case["input"]);
        assert_eq!(input.items, *case["input"].as_array().unwrap());
        let output = case["output"].as_array().unwrap();
        store
            .commit_for_model("a", "first", &input, vec![], None, source, None)
            .unwrap();
        store
            .commit_for_model("a", "both", &input, output.clone(), None, source, None)
            .unwrap();
        let expected = case["expected"].as_array().unwrap();
        for id in ["first", "both"] {
            assert_eq!(
                store
                    .replay_input("a", Some(id), None, vec![])
                    .unwrap()
                    .wire_input(target),
                *expected
            );
        }
        let mut both = input.items;
        both.extend_from_slice(output);
        let mut conflicting = expected.clone();
        conflicting.push(case["conflicting"].clone());
        for items in [&case["input"], &json!(both), &json!(conflicting)] {
            assert_eq!(replay(items).wire_input(target), *expected);
        }
    }

    #[test]
    fn latest_verification_survives_lru_reads_and_inherited_commits() {
        let store = ResponseChainStore::new(RESPONSE_CHAIN_CAPACITY);
        let (source, target) = ("gpt-5.5", "gpt-5.4");
        let user = normalize_native_responses_input(&json!("first"), false).unwrap();
        let output = vec![json!({"type":"reasoning", "encrypted_content":"shared", "summary":[]})];
        let input = store.replay_input("a", None, None, user.clone()).unwrap();
        let prepare = |id| store.replay_input("a", Some(id), None, vec![]).unwrap();
        store
            .commit_for_model("a", "A", &input, output.clone(), None, source, None)
            .unwrap();
        let pending = prepare("A");
        store
            .commit_for_model("a", "B", &input, output.clone(), None, target, None)
            .unwrap();
        assert_eq!(
            prepare("B").verified_sources["shared"].model.as_ref(),
            target
        );
        let first = prepare("A").wire_input(target);
        let second = prepare("A").wire_input(target);
        assert_eq!(first, [user.as_slice(), output.as_slice()].concat());
        assert_eq!(
            serde_json::to_vec(&first).unwrap(),
            serde_json::to_vec(&second).unwrap()
        );
        assert_eq!(prepare("A").wire_input(source), user);

        // The child started before B completed and contributes no new verification.
        store
            .commit_for_model("a", "child", &pending, vec![], None, source, None)
            .unwrap();
        assert_eq!(
            prepare("child").verified_sources["shared"].model.as_ref(),
            target
        );
        for i in 0..RESPONSE_CHAIN_CAPACITY - 1 {
            store.commit("a", &i.to_string(), &[], &[]).unwrap();
        }
        assert_eq!(
            prepare("child").verified_sources["shared"].model.as_ref(),
            target
        );
        assert_eq!(prepare("child").wire_input(target), first);
        assert_eq!(prepare("child").wire_input(source), user);
    }

    #[test]
    fn wire_snapshot_survives_verification_between_resolve_and_projection() {
        let store = ResponseChainStore::new(1);
        let output = vec![json!({"type":"reasoning", "encrypted_content":"shared", "summary":[]})];
        let empty = ReplayInput::default();
        store
            .commit_for_model("a", "A", &empty, output.clone(), None, "gpt-5.5", None)
            .unwrap();
        let pending = store
            .replay_input("a", Some("A"), None, output.clone())
            .unwrap();
        store
            .commit_for_model("a", "B", &empty, output.clone(), None, "gpt-5.4", None)
            .unwrap();
        assert_eq!(
            pending.wire_input("gpt-5.5"),
            [output.clone(), output].concat()
        );
        assert!(pending.wire_input("gpt-5.4").is_empty());
    }

    #[test]
    fn unverified_input_cannot_revive_a_pinned_source() {
        let store = ResponseChainStore::new(1);
        let output = vec![json!({"type":"reasoning", "encrypted_content":"shared", "summary":[]})];
        store.commit("a", "A", &[], &output).unwrap();
        let pending = store.replay_input("a", Some("A"), None, vec![]).unwrap();
        store.commit("a", "other", &[], &[]).unwrap();
        let unrelated = store.replay_input("a", None, None, output.clone()).unwrap();
        assert!(unrelated.verified_sources.is_empty());
        store
            .commit_for_model("a", "B", &unrelated, vec![], None, "other-model", None)
            .unwrap();
        drop(pending);
        assert!(store.reasoning_model("a", "shared").unwrap().is_none());
        // A verification arriving after resolve but still live at commit does count.
        let delayed = store.replay_input("a", Some("B"), None, vec![]).unwrap();
        assert_eq!(delayed.items, output);
        store.commit("a", "C", &[], &output).unwrap();
        store
            .commit_for_model("a", "child", &delayed, vec![], None, "other-model", None)
            .unwrap();
        assert_eq!(
            store.reasoning_model("a", "shared").unwrap().as_deref(),
            Some("test-model")
        );
    }

    #[test]
    fn preparation_failure_and_unstarted_stream_drop_release_pins() {
        let auth_path =
            std::env::temp_dir().join(format!("provider-pins-{}.json", uuid::Uuid::new_v4()));
        write_auth(&auth_path, TEST_ACCOUNT_ID);
        let provider = ChatGPTOAuthProvider::new(
            "test-model".into(),
            "http://127.0.0.1:1".into(),
            Some(auth_path.to_string_lossy().into_owned()),
            None,
        )
        .unwrap();
        let store = &provider.response_chains;
        let output = [json!({"type":"reasoning", "encrypted_content":"shared", "summary":[]})];
        store.commit(TEST_ACCOUNT_ID, "A", &[], &output).unwrap();
        let prepare = |tools| {
            provider.prepare_native_responses_stream(
                &json!([]),
                None,
                tools,
                None,
                None,
                None,
                None,
                None,
                None,
                Some("A"),
                resolved_model_for_test("test-model", false, true),
                None,
                None,
                None,
                None,
                None,
                None,
                &GenerationControls::default(),
            )
        };
        let pins = || {
            store
                .lock()
                .unwrap()
                .reasoning
                .values()
                .next()
                .unwrap()
                .in_flight
        };
        let invalid = [json!({})];
        assert!(matches!(
            prepare(Some(&invalid)),
            Err(ProviderError::InvalidRequest(_))
        ));
        assert_eq!(pins(), 0);
        let prepared = prepare(None).unwrap();
        std::fs::remove_file(auth_path).unwrap();
        assert_eq!(pins(), 1);
        drop(prepared);
        assert_eq!(pins(), 0);
    }

    #[test]
    fn cancelled_request_releases_one_pin_per_distinct_source() {
        let store = ResponseChainStore::new(1);
        let output = vec![json!({"type":"reasoning", "encrypted_content":"shared", "summary":[]})];
        let input = ReplayInput::default();
        store
            .commit_for_model("a", "A", &input, output.clone(), None, "gpt-5.5", None)
            .unwrap();
        let pending = store.replay_input("a", Some("A"), None, output).unwrap();
        assert_eq!(pending.verified_sources["shared"].model.as_ref(), "gpt-5.5");
        store.commit("a", "other", &[], &[]).unwrap();
        assert!(store.reasoning_model("a", "shared").unwrap().is_none());
        assert_eq!(
            store
                .lock()
                .unwrap()
                .reasoning
                .values()
                .next()
                .unwrap()
                .in_flight,
            1
        );
        drop(pending);
        assert!(store.lock().unwrap().reasoning.is_empty());
    }

    #[test]
    fn delayed_child_after_two_separate_evictions() {
        let store = ResponseChainStore::new(1);
        let output = vec![json!({"type":"reasoning", "encrypted_content":"shared", "summary":[]})];
        let empty = ReplayInput::default();
        let evict = || {
            store.commit("a", "other", &[], &[]).unwrap();
            assert!(store.reasoning_model("a", "shared").unwrap().is_none());
        };
        store
            .commit_for_model("a", "A", &empty, output.clone(), None, "gpt-5.5", None)
            .unwrap();
        let pending = store.replay_input("a", Some("A"), None, vec![]).unwrap();
        evict();
        store
            .commit_for_model("a", "B", &empty, output, None, "gpt-5.4", None)
            .unwrap();
        evict();
        store
            .commit_for_model("a", "child", &pending, vec![], None, "gpt-5.5", None)
            .unwrap();
        assert_eq!(
            store.reasoning_model("a", "shared").unwrap().as_deref(),
            Some("gpt-5.4")
        );
        evict();
        assert!(store.lock().unwrap().reasoning.is_empty());
    }

    #[test]
    fn delayed_child_keeps_latest_verification_after_both_parents_are_evicted() {
        let store = ResponseChainStore::new(RESPONSE_CHAIN_CAPACITY);
        let output = vec![json!({"type":"reasoning", "encrypted_content":"shared", "summary":[]})];
        let empty = ReplayInput::default();
        let prepare = |id| store.replay_input("a", Some(id), None, vec![]).unwrap();
        store
            .commit_for_model("a", "A", &empty, output.clone(), None, "gpt-5.5", None)
            .unwrap();
        let pending = prepare("A");
        assert_eq!(pending.verified_sources["shared"].model.as_ref(), "gpt-5.5");
        store
            .commit_for_model("a", "B", &empty, output.clone(), None, "gpt-5.4", None)
            .unwrap();
        for i in 0..RESPONSE_CHAIN_CAPACITY {
            store.commit("a", &i.to_string(), &[], &[]).unwrap();
        }
        for id in ["A", "B"] {
            assert!(store.resolve("a", id).is_err());
        }
        store
            .commit_for_model("a", "child", &pending, vec![], None, "gpt-5.5", None)
            .unwrap();
        let child = prepare("child");
        assert_eq!(child.verified_sources["shared"].model.as_ref(), "gpt-5.4");
        assert_eq!(child.wire_input("gpt-5.4"), output);
        assert!(child.wire_input("gpt-5.5").is_empty());
    }

    #[test]
    fn only_chains_with_provenance_keep_later_verification_after_eviction() {
        let output = vec![json!({"type":"reasoning", "encrypted_content":"shared", "summary":[]})];
        let input = ReplayInput::default();
        for input_only in [true, false] {
            let store = ResponseChainStore::new(RESPONSE_CHAIN_CAPACITY);
            if input_only {
                store.commit("a", "A", &output, &[]).unwrap();
            } else {
                store
                    .commit_for_model("a", "A", &input, output.clone(), None, "gpt-5.5", None)
                    .unwrap();
            }
            store
                .commit_for_model("a", "B", &input, output.clone(), None, "gpt-5.4", None)
                .unwrap();
            store.resolve("a", "A").unwrap();
            for i in 0..RESPONSE_CHAIN_CAPACITY - 1 {
                store.commit("a", &i.to_string(), &[], &[]).unwrap();
            }
            assert!(store.resolve("a", "B").is_err());
            let replay = store.replay_input("a", Some("A"), None, vec![]).unwrap();
            assert_eq!(replay.wire_input("gpt-5.4"), output);
            if input_only {
                assert!(replay.verified_sources.is_empty());
                assert_eq!(replay.wire_input("gpt-5.5"), output);
            } else {
                assert_eq!(replay.verified_sources["shared"].model.as_ref(), "gpt-5.4");
                assert!(replay.wire_input("gpt-5.5").is_empty());
            }
        }
    }

    #[test]
    fn repeated_reasoning_keeps_its_verified_source_during_preparation() {
        let golden: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/native-responses-media.json"
        ))
        .unwrap();
        let case = &golden["chain_eviction"];
        let source = golden["cross_model"]["source"].as_str().unwrap();
        let target = golden["cross_model"]["target"].as_str().unwrap();
        let store = ResponseChainStore::new(1);
        store
            .commit_for_model(
                "a",
                "parent",
                &ReplayInput::default(),
                case["output"].as_array().unwrap().clone(),
                None,
                source,
                None,
            )
            .unwrap();
        let replay = ReplayInput::new(
            normalize_native_responses_input(&case["repeated_input"], false).unwrap(),
            |encrypted| {
                let source = store
                    .lock()
                    .unwrap()
                    .reasoning_source("a", encrypted)
                    .cloned();
                store.commit("a", "race", &[], &[]).unwrap();
                source
            },
        );
        assert!(store.resolve("a", "parent").is_err());
        assert!(replay.wire_input(target).is_empty());
        assert_eq!(
            replay.verified_sources[case["output"][0]["encrypted_content"].as_str().unwrap()]
                .model
                .as_ref(),
            source
        );
    }

    #[test]
    fn child_chain_inherits_only_live_verified_reasoning() {
        let golden: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/native-responses-media.json"
        ))
        .unwrap();
        let case = &golden["chain_eviction"];
        let source = golden["cross_model"]["source"].as_str().unwrap();
        let target = golden["cross_model"]["target"].as_str().unwrap();
        let input = case["input"].as_array().unwrap();
        let output = case["output"].as_array().unwrap();
        let history = [input.as_slice(), output.as_slice()].concat();
        let other_responses = case["other_responses"].as_u64().unwrap();
        for by_id in [true, false] {
            let store = ResponseChainStore::new(RESPONSE_CHAIN_CAPACITY);
            let replay = || {
                store
                    .replay_input("a", None, None, history.clone())
                    .unwrap()
            };
            store
                .commit_for_model(
                    "a",
                    "parent",
                    &ReplayInput {
                        items: input.clone(),
                        ..Default::default()
                    },
                    output.clone(),
                    None,
                    source,
                    None,
                )
                .unwrap();
            let fill = || {
                for i in 0..other_responses {
                    store.commit("a", &i.to_string(), &[], &[]).unwrap();
                }
            };
            let child = if by_id {
                store
                    .replay_input("a", Some("parent"), None, vec![])
                    .unwrap()
            } else {
                fill();
                let child = replay();
                let intervening =
                    normalize_native_responses_input(&case["intervening_input"], false).unwrap();
                store.commit("a", "race", &intervening, &[]).unwrap();
                assert!(store.resolve("a", "parent").is_err());
                child
            };
            assert_eq!(child.items, history);
            store
                .commit_for_model("a", "child", &child, vec![], None, source, None)
                .unwrap();
            if by_id {
                fill();
            }
            assert!(store.resolve("a", "parent").is_err());
            assert_eq!(
                store
                    .replay_input("a", Some("child"), None, vec![])
                    .unwrap()
                    .wire_input(target),
                *input
            );
            assert_eq!(replay().wire_input(target), *input);
            store.commit("b", "foreign", &history, &[]).unwrap();
            assert_eq!(
                store
                    .replay_input("b", Some("foreign"), None, vec![])
                    .unwrap()
                    .wire_input(target),
                history
            );
            for i in 0..other_responses {
                store.commit("a", &format!("new-{i}"), &[], &[]).unwrap();
            }
            assert!(store.resolve("a", "child").is_err());
            assert_eq!(replay().wire_input(target), history);
        }
    }

    #[test]
    fn responses_image_history_byte_limit_keeps_latest_and_evicts_lru() {
        let store = ResponseChainStore::new(256);
        let input = ReplayInput {
            items: vec![json!({"role": "user", "content": [{
                "type": "input_image", "image_url": format!("data:image/png;base64,{}", "A".repeat(22 * 1024 * 1024))
            }]})],
            ..Default::default()
        };
        for id in ["a", "b", "c"] {
            if id == "c" {
                store.resolve("account", "a").unwrap();
            }
            let output = vec![json!({"type":"reasoning", "encrypted_content":id, "summary":[]})];
            store
                .commit_for_model("account", id, &input, output, None, "model", None)
                .unwrap();
        }
        assert!(store.resolve("account", "b").is_err());
        assert!(store.reasoning_model("account", "b").unwrap().is_none());
        assert_eq!(store.lock().unwrap().chains.len(), 2);
        assert!(
            (44 * 1024 * 1024..=64 * 1024 * 1024).contains(&store.lock().unwrap().history_bytes)
        );
        let latest = store
            .replay_input("account", Some("c"), None, vec![])
            .unwrap();
        assert_eq!(latest.items[0], input.items[0]);
    }

    #[test]
    fn messages_keep_only_provenance_until_lru_eviction() {
        let store = ResponseChainStore::new(2);
        let input = ReplayInput {
            items: vec![json!({"type":"input_image", "image_url":"A".repeat(1024 * 1024)})],
            provenance_only: true,
            ..Default::default()
        };
        let output = vec![json!({"type":"reasoning", "encrypted_content":"cipher", "summary":[]})];
        store
            .commit_for_model("a", "m", &input, output, None, "model", None)
            .unwrap();
        assert_eq!(store.lock().unwrap().history_bytes, 0);
        assert!(store.resolve("a", "m").is_err());
        assert_eq!(
            store.reasoning_model("a", "cipher").unwrap().as_deref(),
            Some("model")
        );
        store.commit("a", "b", &[], &[]).unwrap();
        store.commit("a", "c", &[], &[]).unwrap();
        assert!(store.reasoning_model("a", "cipher").unwrap().is_none());
    }

    #[test]
    fn response_chain_store_uses_lru_eviction() {
        assert_eq!(RESPONSE_CHAIN_CAPACITY, 256);
        let store = ResponseChainStore::new(2);
        let input = [json!({"type": "message", "role": "user", "content": []})];
        store
            .commit(TEST_ACCOUNT_ID, "resp-a", &input, &[])
            .unwrap();
        store
            .commit(TEST_ACCOUNT_ID, "resp-b", &input, &[])
            .unwrap();
        store.resolve(TEST_ACCOUNT_ID, "resp-a").unwrap();
        store
            .commit(TEST_ACCOUNT_ID, "resp-c", &input, &[])
            .unwrap();

        assert!(matches!(
            store.resolve(TEST_ACCOUNT_ID, "resp-b"),
            Err(ProviderError::InvalidRequest(_))
        ));
        assert!(store.resolve(TEST_ACCOUNT_ID, "resp-a").is_ok());
        assert!(store.resolve(TEST_ACCOUNT_ID, "resp-c").is_ok());
    }

    #[test]
    fn response_chain_store_allows_concurrent_branches() {
        let store = Arc::new(ResponseChainStore::new(256));
        store
            .commit(
                TEST_ACCOUNT_ID,
                "resp-root",
                &[json!({"type": "message", "role": "user", "content": []})],
                &[json!({"type": "reasoning", "encrypted_content": "opaque"})],
            )
            .unwrap();
        let barrier = Arc::new(Barrier::new(8));
        let handles: Vec<_> = (0..8)
            .map(|index| {
                let store = Arc::clone(&store);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    let mut input = store.resolve(TEST_ACCOUNT_ID, "resp-root").unwrap();
                    input.push(json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": index.to_string()}]}));
                    store
                        .commit(TEST_ACCOUNT_ID, &format!("resp-{index}"), &input, &[])
                        .unwrap();
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
        for index in 0..8 {
            let history = store
                .resolve(TEST_ACCOUNT_ID, &format!("resp-{index}"))
                .unwrap();
            assert_eq!(history[2]["content"][0]["text"], index.to_string());
        }
    }

    #[test]
    fn lite_replay_keeps_only_the_current_developer_prefix() {
        let provider = ChatGPTOAuthProvider::new(
            "gpt-5.6-sol".to_string(),
            CHATGPT_OAUTH_DEFAULT_BASE_URL.to_string(),
            None,
            None,
        )
        .unwrap();
        let root_input = vec![json!({
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "Root"}]
        })];
        let root_output = vec![json!({
            "type": "reasoning",
            "id": "reasoning-root",
            "summary": [],
            "encrypted_content": "opaque-root"
        })];
        provider
            .response_chains
            .commit_for_model(
                TEST_ACCOUNT_ID,
                "resp-root",
                &ReplayInput {
                    items: root_input,
                    ..Default::default()
                },
                root_output,
                None,
                "gpt-5.6-sol",
                None,
            )
            .unwrap();
        let messages = vec![
            Message::new(
                MessageRole::System,
                "Current instructions".to_string(),
                vec![],
                None,
                None,
            )
            .unwrap(),
            Message::new(MessageRole::User, "Next".to_string(), vec![], None, None).unwrap(),
        ];

        let request = provider
            .responses_payload(
                &messages,
                None,
                None,
                None,
                None,
                None,
                Some("resp-root"),
                Some("gpt-5.6-sol"),
                None,
                None,
                None,
                None,
                None,
                Some(&json!(true)),
                None,
            )
            .unwrap();
        let semantic_types: Vec<_> = request
            .replay_input
            .items
            .iter()
            .map(|item| item["type"].as_str().unwrap())
            .collect();
        assert_eq!(semantic_types, vec!["message", "reasoning", "message"]);
        let wire_input = request.payload["input"].as_array().unwrap();
        assert_eq!(
            wire_input
                .iter()
                .filter(|item| item["type"] == "additional_tools")
                .count(),
            1
        );
        assert_eq!(
            wire_input
                .iter()
                .filter(|item| item["role"] == "developer")
                .count(),
            2
        );
        assert_eq!(wire_input.len(), 5);
    }

    #[test]
    fn test_responses_payload_rejects_max_tokens() {
        let provider = ChatGPTOAuthProvider::new(
            CHATGPT_OAUTH_DEFAULT_MODEL.to_string(),
            CHATGPT_OAUTH_DEFAULT_BASE_URL.to_string(),
            None,
            None,
        )
        .unwrap();
        let messages = vec![
            Message {
                role: MessageRole::System,
                content: "You are helpful.".to_string(),
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                reasoning_items: None,
                images: vec![],
                structured_content: None,
            },
            Message {
                role: MessageRole::User,
                content: "Hello".to_string(),
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                reasoning_items: None,
                images: vec![],
                structured_content: None,
            },
        ];

        let error = provider
            .responses_payload(
                &messages,
                None,
                None,
                None,
                None,
                Some(1024),
                None,
                Some("gpt-5.5"),
                None,
                None,
                None,
                None,
                None,
                Some(&json!(false)),
                None,
            )
            .unwrap_err();

        assert!(matches!(error, ProviderError::InvalidRequest(_)));

        assert!(provider
            .responses_payload(
                &messages,
                None,
                None,
                None,
                Some(""),
                None,
                None,
                Some("gpt-5.6-sol"),
                None,
                None,
                None,
                None,
                None,
                Some(&json!(false)),
                None,
            )
            .is_err());
    }

    #[test]
    fn present_empty_stop_values_are_rejected_by_private_requests() {
        let provider = ChatGPTOAuthProvider::new(
            CHATGPT_OAUTH_DEFAULT_MODEL.to_string(),
            CHATGPT_OAUTH_DEFAULT_BASE_URL.to_string(),
            None,
            None,
        )
        .unwrap();
        let messages = vec![
            Message::new(
                MessageRole::System,
                "You are helpful.".to_string(),
                vec![],
                None,
                None,
            )
            .unwrap(),
            Message::new(MessageRole::User, "Hello".to_string(), vec![], None, None).unwrap(),
        ];
        let empty_stops = [
            vec![],
            vec!["".to_string()],
            vec!["".to_string(), "".to_string()],
        ];

        for stop in &empty_stops {
            let error = provider
                .responses_payload(
                    &messages,
                    None,
                    None,
                    Some(stop),
                    None,
                    None,
                    None,
                    Some("gpt-5.5"),
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some(&json!(false)),
                    None,
                )
                .unwrap_err();
            assert!(matches!(
                error,
                ProviderError::InvalidRequest(message) if message.contains("stop is not supported")
            ));
        }

        let omitted = provider
            .responses_payload(
                &messages,
                None,
                None,
                None,
                None,
                None,
                None,
                Some("gpt-5.5"),
                None,
                None,
                None,
                None,
                None,
                Some(&json!(false)),
                None,
            )
            .unwrap();
        assert!(omitted.payload.get("stop").is_none());
    }

    #[test]
    fn non_empty_stop_is_rejected() {
        let stop = vec!["END".to_string()];
        let error = validate_private_request_controls(None, None, Some(&stop)).unwrap_err();

        assert!(matches!(
            error,
            ProviderError::InvalidRequest(message) if message.contains("stop is not supported")
        ));
    }

    #[test]
    fn provider_rejects_non_normalized_tool_choices() {
        for choice in [
            json!(true),
            json!(1),
            json!("future"),
            json!({}),
            json!({"type": "function", "name": ""}),
            json!({"type": "function", "function": {"name": "lookup"}}),
            json!({"type": "function", "name": "lookup", "extra": true}),
        ] {
            assert!(validate_normalized_tool_choice(Some(&choice)).is_err());
        }
        assert!(validate_normalized_tool_choice(Some(&json!({
            "type": "function",
            "name": "lookup"
        })))
        .is_ok());
    }

    #[test]
    fn reserved_client_metadata_identity_must_not_be_blank() {
        for key in [SESSION_ID_KEY, THREAD_ID_KEY] {
            let metadata = json!({(key): "   ", "opaque": ""});
            assert!(matches!(
                validate_client_metadata_reserved_keys(metadata.as_object()),
                Err(ProviderError::InvalidRequest(message)) if message.contains(key)
            ));
        }
        let opaque = json!({"opaque": ""});
        assert!(validate_client_metadata_reserved_keys(opaque.as_object()).is_ok());
    }

    #[test]
    fn test_responses_payload_includes_web_search_sources() {
        let provider = ChatGPTOAuthProvider::new(
            CHATGPT_OAUTH_DEFAULT_MODEL.to_string(),
            CHATGPT_OAUTH_DEFAULT_BASE_URL.to_string(),
            None,
            None,
        )
        .unwrap();
        let messages = vec![
            Message {
                role: MessageRole::System,
                content: "You are helpful.".to_string(),
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                reasoning_items: None,
                images: vec![],
                structured_content: None,
            },
            Message {
                role: MessageRole::User,
                content: "Hello".to_string(),
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                reasoning_items: None,
                images: vec![],
                structured_content: None,
            },
        ];
        let tools = vec![ToolSchema {
            name: "web_search".to_string(),
            description: Some("Web search".to_string()),
            parameters: json!({
                "__codex_as_api_tool_type": "web_search",
                "openai_tool": {"type": "web_search", "external_web_access": true},
            }),
            strict: false,
        }];

        let payload = provider
            .responses_payload(
                &messages,
                Some(&tools),
                None,
                None,
                None,
                None,
                None,
                Some("gpt-5.5"),
                Some(&json!({"type": "web_search"})),
                None,
                None,
                None,
                None,
                Some(&json!(false)),
                None,
            )
            .unwrap()
            .payload;

        assert_eq!(
            payload["tools"],
            json!([{"type": "web_search", "external_web_access": true}])
        );
        assert_eq!(payload["tool_choice"], json!({"type": "web_search"}));
        assert_eq!(
            payload["include"],
            json!([
                "reasoning.encrypted_content",
                "web_search_call.action.sources"
            ])
        );
    }

    #[test]
    fn test_responses_payload_reasoning_includes_encrypted_content() {
        let provider = ChatGPTOAuthProvider::new(
            CHATGPT_OAUTH_DEFAULT_MODEL.to_string(),
            CHATGPT_OAUTH_DEFAULT_BASE_URL.to_string(),
            None,
            None,
        )
        .unwrap();
        let messages = vec![
            Message {
                role: MessageRole::System,
                content: "You are helpful.".to_string(),
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                reasoning_items: None,
                images: vec![],
                structured_content: None,
            },
            Message {
                role: MessageRole::User,
                content: "Hello".to_string(),
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                reasoning_items: None,
                images: vec![],
                structured_content: None,
            },
        ];

        let payload = provider
            .responses_payload(
                &messages,
                None,
                Some("high"),
                None,
                None,
                None,
                None,
                Some("gpt-5.5"),
                None,
                None,
                None,
                None,
                None,
                Some(&json!(false)),
                None,
            )
            .unwrap()
            .payload;

        assert_eq!(
            payload["reasoning"],
            json!({"effort": "high", "summary": "auto"})
        );
        assert_eq!(payload["include"], json!(["reasoning.encrypted_content"]));
    }

    #[test]
    fn test_responses_payload_forces_responses_lite_shape() {
        let provider = ChatGPTOAuthProvider::new(
            CHATGPT_OAUTH_DEFAULT_MODEL.to_string(),
            CHATGPT_OAUTH_DEFAULT_BASE_URL.to_string(),
            None,
            None,
        )
        .unwrap();
        let messages = vec![
            Message {
                role: MessageRole::System,
                content: "You are helpful.".to_string(),
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                reasoning_items: None,
                images: vec![],
                structured_content: None,
            },
            Message {
                role: MessageRole::User,
                content: "Hello".to_string(),
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                reasoning_items: None,
                images: vec![],
                structured_content: None,
            },
        ];
        let tools = vec![ToolSchema {
            name: "lookup".to_string(),
            description: Some("Lookup".to_string()),
            parameters: json!({"type": "object"}),
            strict: false,
        }];

        let payload = provider
            .responses_payload(
                &messages,
                Some(&tools),
                Some("low"),
                None,
                None,
                None,
                None,
                Some("gpt-5.5"),
                None,
                None,
                None,
                None,
                None,
                Some(&json!(true)),
                None,
            )
            .unwrap()
            .payload;

        assert!(payload.get("tools").is_none());
        assert!(payload.get("instructions").is_none());
        assert_eq!(payload["tool_choice"], json!("auto"));
        assert_eq!(payload["parallel_tool_calls"], json!(false));
        assert_eq!(payload["reasoning"]["context"], json!("all_turns"));
        assert_eq!(
            payload["input"][0],
            json!({
                "type": "additional_tools",
                "role": "developer",
                "tools": [{
                    "type": "function",
                    "name": "lookup",
                    "description": "Lookup",
                    "parameters": {"type": "object"},
                    "strict": false
                }]
            })
        );
        assert_eq!(
            payload["input"][1],
            json!({
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": "You are helpful."}]
            })
        );
    }

    #[test]
    fn test_responses_payload_responses_lite_auto_uses_capability_table() {
        let provider = ChatGPTOAuthProvider::new(
            CHATGPT_OAUTH_DEFAULT_MODEL.to_string(),
            CHATGPT_OAUTH_DEFAULT_BASE_URL.to_string(),
            None,
            None,
        )
        .unwrap();
        let messages = vec![
            Message {
                role: MessageRole::System,
                content: "You are helpful.".to_string(),
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                reasoning_items: None,
                images: vec![],
                structured_content: None,
            },
            Message {
                role: MessageRole::User,
                content: "Hello".to_string(),
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                reasoning_items: None,
                images: vec![],
                structured_content: None,
            },
        ];

        let resolved = resolved_model_for_test("live-lite-model", true, true);
        let request = provider
            .responses_payload_with_controls(
                &messages,
                None,
                None,
                None,
                None,
                None,
                None,
                &resolved,
                None,
                Some("priority"),
                None,
                None,
                None,
                Some(&json!("auto")),
                None,
                &GenerationControls::default(),
            )
            .unwrap();

        assert!(request.use_responses_lite);
        let payload = request.payload;
        assert!(payload.get("tools").is_none());
        assert_eq!(payload["text"], json!({"verbosity": "medium"}));
        assert_eq!(payload["service_tier"], json!("priority"));
    }

    #[test]
    fn responses_payload_accepts_user_input_without_system_instructions() {
        let provider = ChatGPTOAuthProvider::new(
            CHATGPT_OAUTH_DEFAULT_MODEL.to_string(),
            CHATGPT_OAUTH_DEFAULT_BASE_URL.to_string(),
            None,
            None,
        )
        .unwrap();
        let messages = vec![Message {
            role: MessageRole::User,
            content: "Hello".to_string(),
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
            reasoning_content: None,
            reasoning_items: None,
            images: vec![],
            structured_content: None,
        }];

        for responses_lite in [json!(false), json!(true)] {
            let resolved = resolved_model_for_test("live-model", false, true);
            let request = provider
                .responses_payload_with_controls(
                    &messages,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    &resolved,
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some(&responses_lite),
                    None,
                    &GenerationControls::default(),
                )
                .unwrap();

            assert!(request.payload.get("instructions").is_none());
            assert!(request.payload["input"]
                .as_array()
                .unwrap()
                .iter()
                .any(|item| item.get("role") == Some(&json!("user"))));
        }
    }

    #[test]
    fn prepared_chat_rejects_header_unsafe_subagent_values() {
        let provider = ChatGPTOAuthProvider::new(
            CHATGPT_OAUTH_DEFAULT_MODEL.to_string(),
            CHATGPT_OAUTH_DEFAULT_BASE_URL.to_string(),
            None,
            None,
        )
        .unwrap();
        let messages = vec![Message {
            role: MessageRole::User,
            content: "Hello".to_string(),
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
            reasoning_content: None,
            reasoning_items: None,
            images: vec![],
            structured_content: None,
        }];
        for subagent in ["has space", "line\nbreak", "tab\tvalue", "nonascii-é"] {
            let result = provider.prepare_chat_stream_for_resolved_model_with_controls(
                &messages,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(subagent),
                None,
                None,
                resolved_model_for_test("live-model", false, true),
                None,
                None,
                None,
                None,
                None,
                Some(&json!(false)),
                None,
                &GenerationControls::default(),
            );
            let error = match result {
                Err(error) => error,
                Ok(_) => panic!("unsafe subagent was accepted"),
            };
            assert!(error.to_string().contains("visible ASCII"));
            assert!(!error.to_string().contains(subagent));
        }
    }

    #[test]
    fn test_responses_payload_parallel_tool_calls_respects_lite_mode() {
        let provider = ChatGPTOAuthProvider::new(
            CHATGPT_OAUTH_DEFAULT_MODEL.to_string(),
            CHATGPT_OAUTH_DEFAULT_BASE_URL.to_string(),
            None,
            None,
        )
        .unwrap();
        let messages = vec![
            Message {
                role: MessageRole::System,
                content: "You are helpful.".to_string(),
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                reasoning_items: None,
                images: vec![],
                structured_content: None,
            },
            Message {
                role: MessageRole::User,
                content: "Hello".to_string(),
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                reasoning_items: None,
                images: vec![],
                structured_content: None,
            },
        ];

        let build = |resolved: &ResolvedModel,
                     requested: Option<bool>,
                     lite: Value|
         -> Result<FinalizedResponsesRequest, ProviderError> {
            provider.responses_payload_with_controls(
                &messages,
                None,
                None,
                None,
                None,
                None,
                None,
                resolved,
                None,
                None,
                None,
                None,
                None,
                Some(&lite),
                requested,
                &GenerationControls::default(),
            )
        };
        let classic = resolved_model_for_test("parallel-model", false, true);
        let lite = resolved_model_for_test("lite-model", true, true);

        assert_eq!(
            build(&classic, Some(true), json!(false)).unwrap().payload["parallel_tool_calls"],
            json!(true)
        );
        assert!(matches!(
            build(&lite, Some(true), json!("auto")),
            Err(ProviderError::InvalidRequest(_))
        ));
        assert_eq!(
            build(&classic, Some(false), json!(false)).unwrap().payload["parallel_tool_calls"],
            json!(false)
        );
    }

    #[test]
    fn test_codex_cli_headers_include_official_originator_and_pinned_user_agent() {
        let headers = codex_cli_headers(pinned_codex_compatibility_version()).unwrap();

        assert_eq!(headers.get("originator").unwrap(), "codex_cli_rs");
        let user_agent = headers.get("User-Agent").unwrap();
        assert!(user_agent.starts_with("codex_cli_rs/0.164.0 ("));
        assert!(user_agent.ends_with(&format!(") codex-as-api/{}", env!("CARGO_PKG_VERSION"))));
    }

    #[test]
    fn test_codex_cli_version_parser_rejects_invalid_version() {
        assert!(normalize_codex_cli_version("not-a-version").is_none());
        assert!(normalize_codex_cli_version(" 0.164.0").is_none());
        assert!(normalize_codex_cli_version("0.164.0 ").is_none());
    }

    #[test]
    fn test_codex_cli_version_defaults_to_pinned_upstream_contract() {
        assert_eq!(pinned_codex_compatibility_version(), "0.164.0");
    }

    #[test]
    fn test_split_instructions_and_input() {
        let messages = vec![
            Message {
                role: MessageRole::System,
                content: "You are helpful.".to_string(),
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                reasoning_items: None,
                images: vec![],
                structured_content: None,
            },
            Message {
                role: MessageRole::User,
                content: "Hello".to_string(),
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                reasoning_items: None,
                images: vec![],
                structured_content: None,
            },
        ];
        let (instructions, input) = split_instructions_and_input(&messages).unwrap();
        assert_eq!(instructions, "You are helpful.");
        assert_eq!(input.len(), 1);

        let sequence = vec![
            Message::new(MessageRole::System, "S0".to_string(), vec![], None, None).unwrap(),
            Message::new(MessageRole::System, "S1".to_string(), vec![], None, None).unwrap(),
            Message::new(MessageRole::User, "U0".to_string(), vec![], None, None).unwrap(),
            Message::new(MessageRole::Assistant, "A0".to_string(), vec![], None, None).unwrap(),
            Message::new(MessageRole::System, "S2".to_string(), vec![], None, None).unwrap(),
            Message::new(MessageRole::System, "S3".to_string(), vec![], None, None).unwrap(),
            Message::new(MessageRole::User, "U1".to_string(), vec![], None, None).unwrap(),
        ];
        let (chat_instructions, chat_items) =
            split_instructions_and_input_with_options(&sequence, None, true).unwrap();
        let (compact_instructions, compact_items) =
            split_instructions_and_input(&sequence).unwrap();
        assert_eq!(chat_instructions, "S0\n\nS1");
        let chat_roles_texts: Vec<(&str, &str)> = chat_items
            .iter()
            .map(|item| {
                (
                    item["role"].as_str().unwrap(),
                    item["content"][0]["text"].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            chat_roles_texts,
            vec![
                ("user", "U0"),
                ("assistant", "A0"),
                ("developer", "S2"),
                ("developer", "S3"),
                ("user", "U1"),
            ]
        );
        assert_eq!(compact_instructions, "S0\n\nS1\n\nS2\n\nS3");
        let compact_roles_texts: Vec<(&str, &str)> = compact_items
            .iter()
            .map(|item| {
                (
                    item["role"].as_str().unwrap(),
                    item["content"][0]["text"].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            compact_roles_texts,
            vec![("user", "U0"), ("assistant", "A0"), ("user", "U1")]
        );
    }

    #[test]
    fn test_responses_payload_keeps_late_system_notes_after_tool_results() {
        for with_reasoning in [false, true] {
            let provider = ChatGPTOAuthProvider::new(
                CHATGPT_OAUTH_DEFAULT_MODEL.to_string(),
                CHATGPT_OAUTH_DEFAULT_BASE_URL.to_string(),
                None,
                None,
            )
            .unwrap();
            let mut messages = vec![
                Message::new(
                    MessageRole::System,
                    "Stable instructions.".to_string(),
                    vec![],
                    None,
                    None,
                )
                .unwrap(),
                Message::new(
                    MessageRole::User,
                    "Read the fixture.".to_string(),
                    vec![],
                    None,
                    None,
                )
                .unwrap(),
                Message::new(
                    MessageRole::System,
                    "Initial environment.".to_string(),
                    vec![],
                    None,
                    None,
                )
                .unwrap(),
            ];
            let tools = vec![ToolSchema {
                name: "Read".to_string(),
                description: Some("Read a file.".to_string()),
                parameters: json!({"type": "object"}),
                strict: false,
            }];
            let mut previous: Option<Value> = None;

            for turn in 0..3 {
                let request = provider
                    .responses_payload(
                        &messages,
                        Some(&tools),
                        None,
                        None,
                        Some("same-session"),
                        None,
                        None,
                        Some("gpt-5.5"),
                        None,
                        None,
                        None,
                        None,
                        None,
                        Some(&json!(false)),
                        None,
                    )
                    .unwrap();
                let payload = request.payload;
                let input = payload["input"].as_array().unwrap();
                assert_eq!(payload["instructions"], "Stable instructions.");
                assert_eq!(input.last().unwrap()["role"], "developer");
                if let Some(prev) = &previous {
                    let prev_input = prev["input"].as_array().unwrap();
                    assert_eq!(&input[..prev_input.len()], prev_input.as_slice());
                    assert_eq!(payload["tools"], prev["tools"]);
                    assert_eq!(payload["prompt_cache_key"], prev["prompt_cache_key"]);
                }
                if with_reasoning {
                    let reasoning_count = input
                        .iter()
                        .filter(|item| item["type"] == "reasoning")
                        .count();
                    assert_eq!(reasoning_count, turn);
                }
                previous = Some(payload);

                let mut assistant_msg = Message::new(
                    MessageRole::Assistant,
                    String::new(),
                    vec![crate::messages::ToolCall {
                        id: format!("call_{turn}"),
                        name: "Read".to_string(),
                        arguments: "{\"path\":\"fixture\"}".to_string(),
                    }],
                    None,
                    None,
                )
                .unwrap();
                if with_reasoning {
                    assistant_msg.reasoning_items = Some(vec![json!({
                        "type": "reasoning",
                        "encrypted_content": format!("opaque_{turn}"),
                        "summary": [],
                    })]);
                }
                messages.push(assistant_msg);
                messages.push(
                    Message::new(
                        MessageRole::Tool,
                        format!("Fixture result {turn}."),
                        vec![],
                        Some(format!("call_{turn}")),
                        None,
                    )
                    .unwrap(),
                );
                messages.push(
                    Message::new(
                        MessageRole::System,
                        format!("Budget remaining: {}.", 1000 - turn),
                        vec![],
                        None,
                        None,
                    )
                    .unwrap(),
                );
            }
        }
    }

    #[test]
    fn compact_history_filter_matches_official_replacement_history_shape() {
        let items = json!([
            {"type": "additional_tools", "role": "developer", "tools": []},
            {"type": "message", "role": "developer", "content": []},
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "<environment_context>\n<cwd>/tmp</cwd>\n</environment_context>"}]
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "<skill>\nname: review\n</skill>"}]
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "<external_design>\ncontext\n</external_design>"}]
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "<hook_prompt hook_run_id=\"run-1\">retry</hook_prompt>"}]
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "real question"}]
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "answer"}]
            },
            {"type": "reasoning", "id": "r1", "summary": [], "encrypted_content": null},
            {"type": "function_call", "call_id": "c1", "name": "lookup", "arguments": "{}"},
            {"type": "compaction_summary", "encrypted_content": "summary"},
            {"type": "context_compaction", "id": "context-1"}
        ]);
        let filtered = filter_compacted_history_items(items.as_array().unwrap()).unwrap();

        assert_eq!(
            filtered,
            vec![
                items[5].clone(),
                items[6].clone(),
                items[7].clone(),
                items[10].clone(),
                items[11].clone()
            ]
        );
    }

    #[test]
    fn malformed_remote_compaction_markers_fail_loudly() {
        for history in ["not-json", "{}", "[42]"] {
            let marker = Message {
                role: MessageRole::System,
                content: format!("{REMOTE_COMPACTION_MARKER}\n{history}"),
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
                reasoning_content: None,
                reasoning_items: None,
                images: vec![],
                structured_content: None,
            };
            assert!(matches!(
                messages_to_response_items(&[marker]),
                Err(ProviderError::InvalidRequest(_))
            ));
        }
    }

    #[test]
    fn malformed_compacted_message_objects_fail_before_filtering() {
        for item in [
            json!({"type": "message", "content": []}),
            json!({"type": "message", "role": "developer", "content": "stale"}),
            json!({"type": "message", "role": "user", "content": [42]}),
            json!({"type": "message", "role": "assistant", "content": [{"type": "output_text"}]}),
            json!({"role": "user", "content": []}),
            json!({"type": "agent_message", "author": "worker", "content": []}),
            json!({"type": "agent_message", "author": "worker", "recipient": "parent", "content": [{"type": "input_text"}]}),
            json!({"type": "compaction"}),
            json!({"type": "compaction_summary", "encrypted_content": 42}),
            json!({"type": "context_compaction", "encrypted_content": 42}),
            json!({"type": "message", "role": "system", "content": []}),
        ] {
            assert!(matches!(
                filter_compacted_history_items(&[item]),
                Err(ProviderError::UpstreamProtocol(_))
            ));
        }

        let valid = json!([
            {
                "type": "agent_message",
                "author": "worker",
                "recipient": "parent",
                "content": [
                    {"type": "input_text", "text": "done"},
                    {"type": "encrypted_content", "encrypted_content": "opaque"}
                ]
            },
            {"type": "compaction", "encrypted_content": "summary"},
            {"type": "context_compaction", "encrypted_content": null}
        ]);
        assert_eq!(
            filter_compacted_history_items(valid.as_array().unwrap()).unwrap(),
            valid.as_array().unwrap().clone()
        );
    }

    #[test]
    fn compact_variants_validate_common_response_item_fields() {
        let valid = json!([
            {
                "type": "message",
                "id": "",
                "role": "assistant",
                "content": [],
                "phase": "commentary",
                "internal_chat_message_metadata_passthrough": {
                    "turn_id": null,
                    "create_time": 1.5,
                    "content_item_kinds": "default-on-error"
                },
                "future": true
            },
            {"type": "agent_message", "id": null, "author": "agent", "recipient": "parent", "content": []},
            {"type": "compaction", "id": "", "encrypted_content": "opaque"},
            {"type": "context_compaction", "id": null}
        ]);
        assert_eq!(
            filter_compacted_history_items(valid.as_array().unwrap()).unwrap(),
            valid.as_array().unwrap().clone()
        );

        for item in [
            json!({"type": "message", "role": "assistant", "content": [], "phase": "future"}),
            json!({"type": "agent_message", "id": 42, "author": "agent", "recipient": "parent", "content": []}),
            json!({"type": "additional_tools", "role": "developer", "tools": [], "id": 42}),
            json!({"type": "compaction", "encrypted_content": "opaque", "id": 42}),
            json!({"type": "context_compaction", "internal_chat_message_metadata_passthrough": "bad"}),
        ] {
            assert!(matches!(
                filter_compacted_history_items(&[item]),
                Err(ProviderError::UpstreamProtocol(_))
            ));
        }
    }

    #[test]
    fn visible_hook_messages_are_kept_only_when_every_part_is_hook_context() {
        let hook = json!({
            "type": "input_text",
            "text": "<hook_prompt hook_run_id=\"run-1\">retry</hook_prompt>"
        });
        assert!(is_real_user_or_hook_message(Some(&json!([hook.clone()]))));
        assert!(!is_real_user_or_hook_message(Some(&json!([
            hook,
            {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
        ]))));
        assert!(is_real_user_or_hook_message(Some(&json!([
            {"type": "input_text", "text": "real question"},
            {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
        ]))));
    }

    #[test]
    fn test_message_item_user() {
        let item = message_item("user", "hello", &[], None);
        assert_eq!(item["type"], "message");
        assert_eq!(item["role"], "user");
        let content = item["content"].as_array().unwrap();
        assert_eq!(content[0]["type"], "input_text");
        assert_eq!(content[0]["text"], "hello");
    }

    #[test]
    fn test_message_item_assistant() {
        let item = message_item("assistant", "response", &[], None);
        let content = item["content"].as_array().unwrap();
        assert_eq!(content[0]["type"], "output_text");
    }

    #[test]
    fn test_tool_schema_to_response_dict() {
        let schema = ToolSchema {
            name: "my_tool".to_string(),
            description: Some("Does stuff".to_string()),
            parameters: json!({"type": "object"}),
            strict: false,
        };
        let result = tool_schema_to_response_dict(&schema).unwrap();
        assert_eq!(result["type"], "function");
        assert_eq!(result["name"], "my_tool");
        assert_eq!(result["strict"], false);
    }

    #[test]
    fn test_set_reasoning_payload_valid() {
        let mut payload = serde_json::Map::new();
        set_reasoning_payload(&mut payload, Some("high")).unwrap();
        assert_eq!(payload["reasoning"], json!({"effort": "high"}));
        assert!(payload.get("include").is_none());
    }

    #[test]
    fn test_set_reasoning_payload_rejects_empty_effort() {
        let mut payload = serde_json::Map::new();
        let result = set_reasoning_payload(&mut payload, Some(""));
        assert!(result.is_err());
    }

    #[test]
    fn test_set_reasoning_payload_preserves_efforts_until_live_resolution() {
        let cases = [
            ("HIGH", "HIGH"),
            ("MaX", "MaX"),
            ("ultra", "ultra"),
            ("ULTRA", "ULTRA"),
            ("FutureEffort", "FutureEffort"),
        ];

        for (provided, expected_wire) in cases {
            let mut payload = serde_json::Map::new();
            set_reasoning_payload(&mut payload, Some(provided)).unwrap();
            assert_eq!(payload["reasoning"]["effort"], json!(expected_wire));
        }
    }

    #[test]
    fn test_lite_finalizer_rejects_hosted_tools_without_an_executor() {
        for tool_type in ["web_search", "image_generation"] {
            let payload = json!({
                "model": "gpt-5.6-sol",
                "instructions": "Use the tool.",
                "input": [],
                "tools": [{"type": tool_type}],
                "tool_choice": "auto",
                "parallel_tool_calls": true,
            });

            let result = finalize_responses_request(
                payload,
                "gpt-5.6-sol",
                Some(&json!(true)),
                None,
                None,
                ResponsesEndpointKind::Standard,
            );

            assert!(matches!(result, Err(ProviderError::InvalidRequest(_))));
        }
    }

    #[test]
    fn catalog_default_persistent_reasoning_uses_disabled_wire_value() {
        let mut row = live_model_row_for_test("persistent-model", false, true);
        row["default_reasoning_level"] = json!("persistent");
        row["supported_reasoning_levels"] = json!([
            {"effort": "persistent", "description": "persistent"}
        ]);
        let resolved = resolved_model_from_row_for_test(row);

        let request = super::finalize_responses_request(
            json!({"input": [], "tools": []}),
            &resolved,
            None,
            None,
            None,
            ResponsesEndpointKind::Standard,
        )
        .unwrap();

        assert_eq!(request.payload["reasoning"]["effort"], json!("disabled"));
        assert_eq!(request.payload["reasoning"]["summary"], json!("auto"));
    }

    #[test]
    fn live_reasoning_summary_controls_determine_private_wire_payload() {
        for (supported, summary, expected) in [
            (true, "detailed", Some("detailed")),
            (true, "none", None),
            (false, "concise", None),
        ] {
            let mut row = live_model_row_for_test("summary-model", false, true);
            row["default_reasoning_level"] = Value::Null;
            row["supported_reasoning_levels"] = json!([]);
            row["supports_reasoning_summary_parameter"] = json!(supported);
            row["default_reasoning_summary"] = json!(summary);
            let resolved = resolved_model_from_row_for_test(row);

            let request = super::finalize_responses_request(
                json!({"input": [], "tools": []}),
                &resolved,
                None,
                None,
                None,
                ResponsesEndpointKind::Standard,
            )
            .unwrap();
            assert_eq!(
                request
                    .payload
                    .get("reasoning")
                    .and_then(|reasoning| reasoning.get("summary")),
                expected.map(Value::from).as_ref()
            );
            assert!(request.payload["include"]
                .as_array()
                .is_some_and(|include| include
                    .iter()
                    .any(|value| { value.as_str() == Some("reasoning.encrypted_content") })));
        }
    }

    #[test]
    fn explicit_summary_suppression_is_forwarded_only_when_supported() {
        for supported in [true, false] {
            let mut row = live_model_row_for_test("summary-model", false, true);
            row["supports_reasoning_summary_parameter"] = json!(supported);
            row["default_reasoning_summary"] = json!("detailed");
            let resolved = resolved_model_from_row_for_test(row);
            let request = super::finalize_responses_request_with_reasoning_controls(
                json!({"input": [], "tools": []}),
                HashMap::new(),
                &resolved,
                None,
                None,
                None,
                ResponsesEndpointKind::Standard,
                Some("none"),
                false,
            )
            .unwrap();
            let summary = request
                .payload
                .get("reasoning")
                .and_then(|value| value.get("summary"));
            assert_eq!(summary, supported.then_some(json!("none")).as_ref());
        }
    }

    #[test]
    fn standard_lite_rejects_non_auto_tool_choice_and_defaults_missing_choice() {
        for tool_choice in [
            json!("required"),
            json!({"type": "function", "name": "lookup"}),
        ] {
            let payload = json!({
                "model": "gpt-5.6-sol",
                "instructions": "Use tools.",
                "input": [],
                "tools": [],
                "tool_choice": tool_choice,
                "parallel_tool_calls": false,
            });
            assert!(finalize_responses_request(
                payload,
                "gpt-5.6-sol",
                Some(&json!(true)),
                None,
                None,
                ResponsesEndpointKind::Standard,
            )
            .is_err());
        }

        let request = finalize_responses_request(
            json!({
                "model": "gpt-5.6-sol",
                "instructions": "No tools.",
                "input": [],
                "tools": [],
                "parallel_tool_calls": false,
            }),
            "gpt-5.6-sol",
            Some(&json!(true)),
            None,
            None,
            ResponsesEndpointKind::Standard,
        )
        .unwrap();
        assert_eq!(request.payload["tool_choice"], json!("auto"));
    }

    #[test]
    fn test_lite_can_be_disabled_for_catalog_lite_model() {
        let payload = json!({
            "model": "gpt-5.6-sol",
            "instructions": "Stay classic.",
            "input": [],
            "tools": [],
            "tool_choice": "auto",
            "parallel_tool_calls": true,
        });

        let request = finalize_responses_request(
            payload,
            "gpt-5.6-sol",
            Some(&json!(false)),
            None,
            None,
            ResponsesEndpointKind::Standard,
        )
        .unwrap();

        assert!(!request.use_responses_lite);
        assert_eq!(request.payload["instructions"], json!("Stay classic."));
        assert_eq!(request.payload["tools"], json!([]));
        assert_eq!(request.payload["parallel_tool_calls"], json!(true));
    }

    #[test]
    fn original_image_detail_is_gated_by_live_model_capability() {
        let payload = || {
            json!({
                "model": "placeholder",
                "instructions": "Inspect the image.",
                "input": [{
                    "type": "message",
                    "role": "user",
                    "content": [{
                        "type": "input_image",
                        "image_url": "data:image/png;base64,AAAA",
                        "detail": "original"
                    }]
                }],
                "tools": [],
                "tool_choice": "auto",
                "parallel_tool_calls": false,
            })
        };

        let supported = resolved_model_for_test("image-model", false, true);
        let unsupported = resolved_model_for_test("text-model", false, false);
        let request = super::finalize_responses_request(
            payload(),
            &supported,
            Some(&json!(false)),
            None,
            None,
            ResponsesEndpointKind::Standard,
        )
        .unwrap();
        assert_eq!(
            request.payload["input"][0]["content"][0]["detail"],
            "original"
        );

        assert!(matches!(
            super::finalize_responses_request(
                payload(),
                &unsupported,
                Some(&json!(false)),
                None,
                None,
                ResponsesEndpointKind::Standard,
            ),
            Err(ProviderError::InvalidRequest(_))
        ));
    }

    #[test]
    fn non_original_image_detail_modes_do_not_require_original_capability() {
        let resolved = resolved_model_for_test("text-model", false, false);
        for detail in ["auto", "low", "high"] {
            let request = super::finalize_responses_request(
                json!({
                    "model": "placeholder",
                    "instructions": "Inspect the image.",
                    "input": [{
                        "type": "message",
                        "role": "user",
                        "content": [{
                            "type": "input_image",
                            "image_url": "data:image/png;base64,AAAA",
                            "detail": detail
                        }]
                    }],
                    "tools": [],
                    "tool_choice": "auto",
                    "parallel_tool_calls": false,
                }),
                &resolved,
                Some(&json!(false)),
                None,
                None,
                ResponsesEndpointKind::Standard,
            )
            .unwrap();
            assert_eq!(request.payload["input"][0]["content"][0]["detail"], detail);
        }
    }

    #[test]
    fn live_input_modalities_gate_only_present_content() {
        let mut text_only_row = live_model_row_for_test("text-only", false, false);
        text_only_row["input_modalities"] = json!(["text"]);
        let text_only = resolved_model_from_row_for_test(text_only_row);
        let image_payload = json!({
            "model": "placeholder",
            "input": [{
                "type": "message",
                "role": "user",
                "content": [{
                    "type": "input_image",
                    "image_url": "data:image/png;base64,AAAA"
                }]
            }],
            "tools": [],
            "tool_choice": "auto",
            "parallel_tool_calls": false
        });
        assert!(matches!(
            super::finalize_responses_request(
                image_payload.clone(),
                &text_only,
                Some(&json!(false)),
                None,
                None,
                ResponsesEndpointKind::Standard,
            ),
            Err(ProviderError::InvalidRequest(_))
        ));

        let mut image_only_row = live_model_row_for_test("image-only", false, true);
        image_only_row["input_modalities"] = json!(["image"]);
        let image_only = resolved_model_from_row_for_test(image_only_row);
        assert!(super::finalize_responses_request(
            image_payload,
            &image_only,
            Some(&json!(false)),
            None,
            None,
            ResponsesEndpointKind::Standard,
        )
        .is_ok());
        assert!(matches!(
            super::finalize_responses_request(
                json!({
                    "model": "placeholder",
                    "input": [{
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "hello"}]
                    }],
                    "tools": [],
                    "tool_choice": "auto",
                    "parallel_tool_calls": false
                }),
                &image_only,
                Some(&json!(false)),
                None,
                None,
                ResponsesEndpointKind::Standard,
            ),
            Err(ProviderError::InvalidRequest(_))
        ));

        let mut audio_only_row = live_model_row_for_test("audio-only", false, false);
        audio_only_row["input_modalities"] = json!(["audio"]);
        let audio_only = resolved_model_from_row_for_test(audio_only_row);
        assert!(super::finalize_responses_request(
            json!({
                "model": "placeholder",
                "input": [{
                    "type": "message",
                    "role": "user",
                    "content": [{
                        "type": "input_audio",
                        "audio_url": "data:audio/wav;base64,AAAA"
                    }]
                }],
                "tools": [],
                "tool_choice": "auto",
                "parallel_tool_calls": false
            }),
            &audio_only,
            Some(&json!(false)),
            None,
            None,
            ResponsesEndpointKind::Standard,
        )
        .is_ok());

        assert!(matches!(
            super::finalize_responses_request(
                json!({
                    "model": "placeholder",
                    "input": [{
                        "type": "function_call_output",
                        "call_id": "call-1",
                        "output": "result"
                    }],
                    "tools": [],
                    "tool_choice": "auto",
                    "parallel_tool_calls": false
                }),
                &audio_only,
                Some(&json!(false)),
                None,
                None,
                ResponsesEndpointKind::Standard,
            ),
            Err(ProviderError::InvalidRequest(_))
        ));
    }

    #[test]
    fn image_generation_requires_live_image_input_capability_before_transport() {
        let provider = ChatGPTOAuthProvider::new(
            "text-only".to_string(),
            "http://127.0.0.1:1".to_string(),
            None,
            None,
        )
        .unwrap();
        let mut row = live_model_row_for_test("text-only", false, false);
        row["input_modalities"] = json!(["text"]);
        let result = provider.generate_image_for_resolved_model_with_controls(
            "draw a square",
            &[],
            None,
            None,
            resolved_model_from_row_for_test(row),
            Some(&json!(false)),
            &GenerationControls::default(),
        );
        assert!(matches!(result, Err(ProviderError::InvalidRequest(_))));
    }

    #[test]
    fn test_finalizer_applies_catalog_reasoning_and_verbosity_defaults() {
        let resolved = resolved_model_for_test("live-lite-model", true, true);
        let payload = json!({
            "model": "placeholder",
            "instructions": "Use catalog defaults.",
            "input": [],
            "tools": [],
            "tool_choice": "auto",
            "parallel_tool_calls": false,
            "include": [],
        });

        let request = super::finalize_responses_request(
            payload,
            &resolved,
            Some(&json!("auto")),
            None,
            None,
            ResponsesEndpointKind::Standard,
        )
        .unwrap();

        assert!(request.use_responses_lite);
        assert_eq!(request.payload["reasoning"]["effort"], json!("medium"));
        assert_eq!(request.payload["reasoning"]["context"], json!("all_turns"));
        assert_eq!(request.payload["text"], json!({"verbosity": "medium"}));
        assert_eq!(
            request.payload["include"],
            json!(["reasoning.encrypted_content"])
        );
    }

    #[test]
    fn requested_model_uses_the_exact_live_slug() {
        let snapshot = snapshot_from_rows_for_test(vec![
            live_model_row_for_test("gpt-5.6", false, true),
            live_model_row_for_test("gpt-5.6-sol", false, true),
        ]);
        let resolved =
            ChatGPTOAuthProvider::resolve_model_from_snapshot(snapshot, Some("gpt-5.6")).unwrap();
        assert_eq!(resolved.model.slug, "gpt-5.6");
    }

    #[tokio::test]
    async fn opaque_live_slug_is_preserved_but_unusable_implicit_default_fails() {
        let snapshot = snapshot_from_rows_for_test(vec![live_model_row_for_test(" ", false, true)]);

        assert!(matches!(
            ChatGPTOAuthProvider::resolve_model_from_snapshot(snapshot.clone(), None),
            Err(ProviderError::CatalogUnavailable(_))
        ));
        let provider = ChatGPTOAuthProvider::new(
            String::new(),
            CHATGPT_OAUTH_DEFAULT_BASE_URL.to_string(),
            None,
            None,
        )
        .unwrap();
        assert!(matches!(
            provider.resolve_model(Some(" ")).await,
            Err(ProviderError::InvalidRequest(_))
        ));
    }

    #[test]
    fn implicit_hidden_only_and_removed_configured_models_are_catalog_unavailable() {
        let mut hidden = live_model_row_for_test("hidden-model", false, true);
        hidden["visibility"] = json!("hide");
        let snapshot = snapshot_from_rows_for_test(vec![hidden]);
        assert_eq!(
            ChatGPTOAuthProvider::resolve_model_from_snapshot(
                snapshot.clone(),
                Some("hidden-model")
            )
            .unwrap()
            .model
            .slug,
            "hidden-model"
        );
        assert!(matches!(
            ChatGPTOAuthProvider::resolve_model_from_snapshot(snapshot.clone(), None),
            Err(ProviderError::CatalogUnavailable(_))
        ));

        let provider = ChatGPTOAuthProvider::new(
            "removed-model".to_string(),
            CHATGPT_OAUTH_DEFAULT_BASE_URL.to_string(),
            None,
            None,
        )
        .unwrap();
        assert!(matches!(
            provider.configured_or_default_model_from_snapshot(snapshot.clone()),
            Err(ProviderError::CatalogUnavailable(_))
        ));
        assert!(matches!(
            ChatGPTOAuthProvider::resolve_model_from_snapshot(snapshot, Some("removed-model")),
            Err(ProviderError::ModelNotFound(_))
        ));
    }

    #[test]
    fn invalid_model_control_diagnostics_do_not_reflect_values() {
        let secret = "access-token-sentinel";
        let mut row = live_model_row_for_test(secret, false, false);
        row["service_tiers"] = json!([]);
        let resolved = resolved_model_from_row_for_test(row);

        let errors = [
            should_enable_parallel_tool_calls(Some(true), true).unwrap_err(),
            apply_model_capability_fields(
                &mut serde_json::Map::new(),
                &resolved.model,
                None,
                Some(secret),
            )
            .unwrap_err(),
            resolve_reasoning_effort(&resolved.model, secret)
                .unwrap_err()
                .to_string(),
            ResponseChainStore::new(1)
                .resolve(TEST_ACCOUNT_ID, secret)
                .unwrap_err()
                .to_string(),
        ];
        for error in errors {
            assert!(!error.contains(secret));
        }
    }

    #[test]
    fn catalog_refresh_account_switch_fails_before_snapshot_publication() {
        let cache = ModelCatalogCache::new(std::time::Duration::from_secs(60));
        let catalog_key = CatalogKey {
            account_id: "account-a".to_string(),
            base_url: "https://example.invalid".to_string(),
            client_version: "0.153.3".to_string(),
        };
        let result = cache.snapshot(catalog_key.clone(), || {
            ensure_catalog_account_unchanged("account-a", "account-b")?;
            Ok((
                serde_json::to_vec(&json!({"models": [live_model_row_for_test(
                    "model-b", false, true
                )]}))
                .unwrap(),
                Some("etag-b".to_string()),
            ))
        });
        assert!(matches!(result, Err(CatalogError::Auth(_))));
        let recovered = cache
            .snapshot(catalog_key, || {
                Ok((
                    serde_json::to_vec(&json!({"models": [live_model_row_for_test(
                        "model-a", false, true
                    )]}))
                    .unwrap(),
                    Some("etag-a".to_string()),
                ))
            })
            .unwrap();
        assert_eq!(recovered.models[0].slug, "model-a");
    }

    #[test]
    fn test_forced_lite_live_model_without_reasoning_does_not_invent_reasoning() {
        let resolved = resolved_model_from_row_for_test(json!({
            "slug": "live-no-reasoning-model",
            "display_name": "No reasoning model",
            "description": null,
            "default_reasoning_level": null,
            "supported_reasoning_levels": [],
            "visibility": "list",
            "supported_in_api": true,
            "priority": 0,
            "service_tiers": [],
            "default_service_tier": null,
            "support_verbosity": false,
            "default_verbosity": null,
            "supports_image_detail_original": false,
            "context_window": null,
            "max_context_window": null,
            "auto_compact_token_limit": null,
            "input_modalities": ["text"],
            "use_responses_lite": false
        }));
        let payload = json!({
            "model": "placeholder",
            "instructions": "No reasoning metadata exists.",
            "input": [],
            "tools": [],
            "tool_choice": "auto",
            "parallel_tool_calls": false,
            "include": [],
        });

        let request = super::finalize_responses_request(
            payload,
            &resolved,
            Some(&json!(true)),
            None,
            None,
            ResponsesEndpointKind::Standard,
        )
        .unwrap();

        assert!(request.use_responses_lite);
        assert_eq!(
            request.payload["reasoning"],
            json!({"summary": "auto", "context": "all_turns"})
        );
        assert_eq!(
            request.payload["include"],
            json!(["reasoning.encrypted_content"])
        );
    }

    #[test]
    fn test_compact_finalizer_omits_include_and_uses_lite_shape() {
        let mut payload = json!({
            "model": "gpt-5.6-sol",
            "instructions": "Compact the conversation.",
            "input": [],
            "tools": [],
            "tool_choice": "required",
            "parallel_tool_calls": false,
        });
        set_reasoning_payload(payload.as_object_mut().unwrap(), Some("low")).unwrap();

        let request = finalize_responses_request(
            payload,
            "gpt-5.6-sol",
            Some(&json!(true)),
            None,
            None,
            ResponsesEndpointKind::Compact,
        )
        .unwrap();

        assert!(request.use_responses_lite);
        assert!(request.payload.get("include").is_none());
        assert!(request.payload.get("tool_choice").is_none());
        assert_eq!(
            request.payload["reasoning"],
            json!({"effort": "low", "summary": "auto", "context": "all_turns"})
        );
        assert_eq!(
            request.payload["input"][0]["type"],
            json!("additional_tools")
        );
    }

    #[test]
    fn test_set_reasoning_payload_none() {
        let mut payload = serde_json::Map::new();
        set_reasoning_payload(&mut payload, None).unwrap();
        assert!(!payload.contains_key("reasoning"));
    }

    #[test]
    fn test_text_from_response_items() {
        let items = vec![json!({"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": "Hello "},
            {"type": "output_text", "text": "world"}
        ]})];
        assert_eq!(text_from_response_items(&items).unwrap(), "Hello world");
    }

    #[test]
    fn test_text_from_response_items_empty() {
        let items: Vec<Value> = vec![];
        assert_eq!(text_from_response_items(&items).unwrap(), "");
    }

    #[test]
    fn text_from_response_items_rejects_unrepresentable_message_content() {
        for item in [
            json!({"type": "message", "role": "user", "content": []}),
            json!({"type": "message", "role": "assistant", "content": [{"type": "refusal", "refusal": "no"}]}),
            json!({"type": "message", "role": "assistant", "content": [{"type": "output_text"}]}),
        ] {
            assert!(matches!(
                text_from_response_items(&[item]),
                Err(ProviderError::UpstreamProtocol(_))
            ));
        }
    }

    #[test]
    fn test_usage_from_response_valid() {
        let val = json!({
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
            "input_tokens_details": {"cached_tokens": 30}
        });
        let usage = usage_from_response(&val).unwrap();
        assert_eq!(usage.prompt_tokens, 100);
        assert_eq!(usage.completion_tokens, 50);
        assert_eq!(usage.total_tokens, 150);
        assert_eq!(usage.cached_tokens, Some(30));
    }

    #[test]
    fn test_usage_from_response_rejects_public_alias_keys() {
        let val = json!({
            "prompt_tokens": 200,
            "completion_tokens": 100,
            "total_tokens": 300,
            "prompt_tokens_details": {"cached_tokens": 50}
        });
        assert!(usage_from_response(&val).is_none());
        assert!(matches!(
            parse_usage(&val),
            Err(ProviderError::UpstreamProtocol(_))
        ));
    }

    #[test]
    fn test_usage_from_response_invalid() {
        let val = json!({"foo": "bar"});
        assert!(usage_from_response(&val).is_none());
    }

    #[test]
    fn retry_after_imf_fixdate() {
        let cases: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/retry-after.json")).unwrap();
        for value in cases["invalid"].as_array().unwrap() {
            assert!(
                auth::RetryAfter::parse(value.as_str().unwrap()).is_none(),
                "{value}"
            );
        }
        for value in cases["valid"].as_array().unwrap() {
            let padded = format!("\t{} ", value.as_str().unwrap());
            assert_eq!(json!(auth::RetryAfter::parse(&padded)), *value);
        }
    }

    #[test]
    fn cancellation_stops_buffered_sse_before_commit() {
        let events = vec![
            json!({"type":"response.created","response":{"id":"aborted"}}),
            json!({"type":"response.completed","response":{"id":"aborted","output":[
                {"type":"reasoning","encrypted_content":"cancelled","summary":[]}
            ]}}),
        ];
        with_response_events(events, |provider, prepared| {
            let cancelled = Arc::new(AtomicBool::new(false));
            let mut seen = Vec::new();
            let result = provider.stream_prepared_native_responses(
                prepared.cancel_when(cancelled.clone()),
                |event| {
                    seen.push(event["type"].clone());
                    cancelled.store(true, Ordering::Release);
                    Ok(())
                },
            );
            assert_eq!(seen, ["response.created"]);
            assert!(matches!(result, Err(ProviderError::Request(_))));
            let store = &provider.response_chains;
            assert!(store.resolve(TEST_ACCOUNT_ID, "aborted").is_err());
            assert_eq!(
                store.reasoning_model(TEST_ACCOUNT_ID, "cancelled").unwrap(),
                None
            );
        });
    }

    #[test]
    fn cancellation_while_waiting_for_chain_lock_prevents_commit() {
        let events = vec![
            json!({"type":"response.created","response":{"id":"waiting"}}),
            json!({"type":"response.completed","response":{"id":"waiting","output":[
                {"type":"reasoning","encrypted_content":"waiting","summary":[]}
            ]}}),
        ];
        let (result, stored, source) = with_response_events(events, |provider, prepared| {
            let store = &provider.response_chains;
            let cancelled = Arc::new(AtomicBool::new(false));
            let result = std::thread::scope(|scope| {
                let prepared = prepared.cancel_when(cancelled.clone());
                let lock = store.lock().unwrap();
                let (started, ready) = std::sync::mpsc::channel();
                let worker = scope.spawn(move || {
                    provider.stream_prepared_native_responses(prepared, |event| {
                        if event["type"] == "response.created" {
                            started.send(()).unwrap();
                        }
                        Ok(())
                    })
                });
                ready.recv().unwrap();
                // The completion is already buffered, but the store is held by this thread.
                std::thread::sleep(std::time::Duration::from_millis(50));
                cancelled.store(true, Ordering::Release);
                drop(lock);
                worker.join().unwrap()
            });
            (
                result,
                store.resolve(TEST_ACCOUNT_ID, "waiting").is_ok(),
                store.reasoning_model(TEST_ACCOUNT_ID, "waiting").unwrap(),
            )
        });
        assert!(!stored && source.is_none());
        assert!(matches!(result, Err(ProviderError::Request(_))));
    }

    #[test]
    fn cancellation_during_chain_commit_keeps_completion_and_store_consistent() {
        let events = vec![
            json!({"type":"response.completed","response":{"id":"race","output":[
                {"type":"reasoning","encrypted_content":"race","summary":[]}
            ]}}),
        ];
        with_response_events(events, |provider, mut prepared| {
            prepared.request.replay_input.items = (0..8192)
                .map(|i| json!({"type":"reasoning","encrypted_content":i.to_string()}))
                .collect();
            let store = &provider.response_chains;
            let cancelled = Arc::new(AtomicBool::new(false));
            let mut completed = false;
            let result = std::thread::scope(|scope| {
                let prepared = prepared.cancel_when(cancelled.clone());
                let worker = scope.spawn(|| {
                    provider.stream_prepared_native_responses(prepared, |event| {
                        completed = event["type"] == "response.completed";
                        Ok(())
                    })
                });
                while !worker.is_finished() {
                    if store.inner.try_lock().is_err() {
                        // Cancel after lock acquisition, during a long history scan if it is still locked.
                        std::thread::sleep(std::time::Duration::from_millis(1));
                        cancelled.store(true, Ordering::Release);
                        break;
                    }
                    std::thread::yield_now();
                }
                worker.join().unwrap()
            });
            if let Err(error) = &result {
                assert!(
                    matches!(error, ProviderError::Request(message) if message.contains("disconnected")),
                    "{error}"
                );
            }
            assert_eq!(result.is_ok(), completed);
            assert_eq!(store.resolve(TEST_ACCOUNT_ID, "race").is_ok(), completed);
            assert_eq!(
                store
                    .reasoning_model(TEST_ACCOUNT_ID, "race")
                    .unwrap()
                    .is_some(),
                completed
            );
        });
    }

    #[test]
    fn rejected_terminal_emit_does_not_commit() {
        for terminal in ["response.completed", "finish"] {
            let events = vec![
                json!({"type":"response.output_item.done","item":{
                    "type":"reasoning","encrypted_content":"rejected","summary":[]
                }}),
                json!({"type":"response.completed","response":{"id":"rejected"}}),
            ];
            with_response_events(events, |provider, prepared| {
                let emit = |event: Value| {
                    if event["type"] == terminal {
                        return Err(ProviderError::Request("send failed".to_string()));
                    }
                    Ok(())
                };
                let result = if terminal == "finish" {
                    provider.stream_prepared_chat(prepared, emit)
                } else {
                    provider.stream_prepared_native_responses(prepared, emit)
                };
                assert!(
                    matches!(result, Err(ProviderError::Request(message)) if message == "send failed")
                );
                let store = provider.response_chains.lock().unwrap();
                assert!(
                    store.chains.is_empty() && store.reasoning.is_empty(),
                    "{terminal}"
                );
            });
        }
    }

    #[test]
    fn cancellation_during_native_completion_stops_commit_and_emit() {
        let events = vec![
            json!({"type":"response.output_item.done","item":{
                "type":"reasoning","encrypted_content":"late","summary":[]
            }}),
            json!({"type":"response.output_item.done","item":{
                "type":"message","role":"assistant","content":[{
                    "type":"output_text","text":"x".repeat(16 * 1024 * 1024)
                }]
            }}),
            json!({"type":"response.completed","response":{"id":"late"}}),
        ];
        let (result, seen, stored, source) = with_response_events(events, |provider, prepared| {
            let cancelled = Arc::new(AtomicBool::new(false));
            let mut seen = Vec::new();
            let result = std::thread::scope(|scope| {
                provider.stream_prepared_native_responses(
                    prepared.cancel_when(cancelled.clone()),
                    |event| {
                        seen.push(event["type"].clone());
                        if seen.len() == 2 {
                            // The small completion is buffered; copying the assembled output takes longer.
                            scope.spawn(|| {
                                std::thread::sleep(std::time::Duration::from_millis(1));
                                cancelled.store(true, Ordering::Release);
                            });
                        }
                        Ok(())
                    },
                )
            });
            let store = &provider.response_chains;
            (
                result,
                seen,
                store.resolve(TEST_ACCOUNT_ID, "late").is_ok(),
                store.reasoning_model(TEST_ACCOUNT_ID, "late").unwrap(),
            )
        });
        assert!(!stored && source.is_none());
        assert_eq!(
            seen,
            ["response.output_item.done", "response.output_item.done"]
        );
        assert!(matches!(result, Err(ProviderError::Request(_))));
    }

    #[test]
    fn cancellation_during_chat_completion_stops_commit_and_finish() {
        let events = vec![
            json!({"type":"response.output_item.done","item":{
                "type":"message","role":"assistant","content":[{"type":"output_text","text":"last"}]
            }}),
            json!({"type":"response.completed","response":{"id":"late"}}),
        ];
        let (result, seen, stored) = with_response_events(events, |provider, prepared| {
            let cancelled = Arc::new(AtomicBool::new(false));
            let mut seen = Vec::new();
            let result =
                provider.stream_prepared_chat(prepared.cancel_when(cancelled.clone()), |event| {
                    seen.push(event["type"].clone());
                    cancelled.store(true, Ordering::Release);
                    Ok(())
                });
            (
                result,
                seen,
                provider
                    .response_chains
                    .resolve(TEST_ACCOUNT_ID, "late")
                    .is_ok(),
            )
        });
        assert!(!stored);
        assert_eq!(seen, ["content"]);
        assert!(matches!(result, Err(ProviderError::Request(_))));
    }

    #[test]
    fn nested_failure_status_and_header_precedence() {
        for (mut event, status, hint) in [
            (
                json!({"type":"error","error":{"status":429,"headers":{"Retry-After":7}}}),
                429,
                "7",
            ),
            (
                json!({"type":"response.failed","response":{
                    "error":{"status_code":503,"headers":{"Retry-After":"bad"}},"headers":{"retry-after":"11"}
                }}),
                503,
                "11",
            ),
            (
                json!({"type":"response.failed","response":{"status":503,"status_code":429}}),
                503,
                "13",
            ),
            (
                json!({"type":"response.failed","response":{"status":"failed","status_code":429}}),
                429,
                "13",
            ),
            (
                json!({"type":"response.failed","response":{"status_code":429}}),
                429,
                "13",
            ),
        ] {
            event["headers"] = json!({"Retry-After":"13"});
            let error =
                with_response_events(vec![event], ChatGPTOAuthProvider::create_native_response)
                    .unwrap_err();
            let ProviderError::UpstreamHttp {
                status: actual,
                retry_after,
                ..
            } = error
            else {
                panic!("unexpected error: {error}");
            };
            assert_eq!(actual, status);
            assert_eq!(json!(retry_after), hint);
        }
    }

    #[test]
    fn direct_http_retry_after_trims_only_ows() {
        assert_eq!(json!(auth::RetryAfter::parse("\t 17 \t")), "17");
        assert!(auth::RetryAfter::parse("17\r\n").is_none());
    }

    #[test]
    fn sse_line_endings() {
        for separator in ["\n\n", "\r\n\r\n", "\r\r", "\n\r\r\n"] {
            let body = [
                r#"data: {"type":"response.queued"}"#,
                separator,
                r#"data: {"type":"response.completed","#,
                "\r\n",
                r#"data: "response":{"id":"ok"}}"#,
                "\r",
            ]
            .concat();
            let events = with_response_sse(body, |provider, prepared| {
                provider.request_sse(
                    "/responses",
                    &json!({}),
                    None,
                    TEST_ACCOUNT_ID,
                    &prepared.request.client_version,
                )
            })
            .unwrap();
            assert_eq!(
                events,
                [
                    json!({"type":"response.queued"}),
                    json!({"type":"response.completed","response":{"id":"ok"}})
                ]
            );
        }
    }

    #[test]
    fn sse_dispatches_trailing_cr_and_skips_only_one_lf() {
        let mut pending = SseLines::default();
        let mut lines = Vec::new();
        for (chunk, count) in [("a\r", 1), ("\nb\r", 2), ("c\r\r", 4), ("\n", 4)] {
            consume_sse_chunk(&mut pending, chunk.as_bytes(), |line| {
                lines.push(line.to_vec());
                Ok(false)
            })
            .unwrap();
            assert_eq!(lines.len(), count);
        }
        assert_eq!(lines, [b"a", b"b", b"c", b"".as_slice()]);
    }

    #[test]
    fn sse_strips_only_the_leading_utf8_bom() {
        let completed = r#"data: {"type":"response.completed","response":{"id":"ok"}}"#;
        let request = |body| with_response_sse(body, ChatGPTOAuthProvider::create_native_response);
        assert_eq!(request(format!("\u{feff}{completed}")).unwrap()["id"], "ok");
        assert_eq!(
            request(format!("\n\u{feff}data: invalid\n\n{completed}")).unwrap()["id"],
            "ok"
        );
        assert!(matches!(
            request(format!("\u{feff}data: invalid\n\n{completed}")),
            Err(ProviderError::UpstreamProtocol(_))
        ));
    }

    #[test]
    fn sse_rejects_non_ascii_whitespace_in_data() {
        for prefix in ['\u{a0}', '\u{feff}'] {
            let body =
                format!(r#"data:{prefix}{{"type":"response.completed","response":{{"id":"ok"}}}}"#);
            assert!(matches!(
                with_response_sse(body, ChatGPTOAuthProvider::create_native_response),
                Err(ProviderError::UpstreamProtocol(_))
            ));
        }
    }

    #[test]
    fn sse_error_numeric_status() {
        for (fields, expected) in [
            (r#""status":429.0"#, Some(429)),
            (r#""status":null,"status_code":5.03e2"#, Some(503)),
            (
                r#""error":{"headers":{"Retry-After":"bad"}},"response":{"error":{"status_code":429,"headers":{"Retry-After":17}},"status_code":400,"headers":{"Retry-After":23}}"#,
                Some(429),
            ),
            (
                r#""status":429.5,"response":{"error":{"status":429}}"#,
                None,
            ),
            (r#""status":true"#, None),
        ] {
            let body =
                format!(r#"data: {{"type":"error",{fields},"headers":{{"Retry-After":17.0}}}}"#);
            let error =
                with_response_sse(body, ChatGPTOAuthProvider::create_native_response).unwrap_err();
            match error {
                ProviderError::UpstreamHttp {
                    status,
                    retry_after,
                    ..
                } => {
                    assert_eq!(Some(status), expected);
                    assert_eq!(json!(retry_after), "17");
                }
                ProviderError::UpstreamTransport(_) => assert_eq!(expected, None, "{fields}"),
                _ => panic!("unexpected error: {error}"),
            }
        }
    }

    #[test]
    fn test_decode_sse_block_valid() {
        let lines = vec!["data: {\"type\": \"response.completed\"}".to_string()];
        let event = decode_sse_block(&lines).unwrap().unwrap();
        assert_eq!(event["type"], "response.completed");
    }

    #[test]
    fn test_decode_sse_block_done() {
        let lines = vec!["data: [DONE]".to_string()];
        assert!(decode_sse_block(&lines).unwrap().is_none());
    }

    #[test]
    fn test_decode_sse_block_no_data() {
        let lines = vec!["event: ping".to_string()];
        assert!(decode_sse_block(&lines).unwrap().is_none());
    }

    #[test]
    fn test_decode_sse_block_rejects_invalid_json_and_nonobject_data() {
        for line in ["data: {", "data: []"] {
            assert!(decode_sse_block(&[line.to_string()]).is_err());
        }
    }

    #[test]
    fn sse_line_decode_errors_are_protocol_failures_but_io_errors_are_transport_failures() {
        let secret = "access-token-sentinel";
        let invalid_text = classify_sse_line_read_error(
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("invalid UTF-8 near {secret}"),
            ),
            &[secret],
        );
        assert!(matches!(
            invalid_text,
            ProviderError::UpstreamProtocol(ref message)
                if message.contains("***") && !message.contains(secret)
        ));

        let read_failure = classify_sse_line_read_error(
            std::io::Error::new(std::io::ErrorKind::ConnectionReset, "connection reset"),
            &[],
        );
        assert!(matches!(
            read_failure,
            ProviderError::UpstreamTransport(ref message)
                if message.contains("connection reset")
        ));
    }

    #[test]
    fn upstream_protocol_diagnostics_do_not_reflect_unknown_values() {
        let secret = "access-token-sentinel";
        let errors = [
            decode_sse_block(&[format!("data: {secret}")]).unwrap_err(),
            validate_response_event(&json!({
                "type": "response.output_item.done",
                "item": {"type": secret}
            }))
            .unwrap_err(),
            validate_response_event(&json!({
                "type": "response.output_item.done",
                "item": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": secret, "text": "ignored"}]
                }
            }))
            .unwrap_err(),
            text_from_response_items(&[json!({"type": secret})]).unwrap_err(),
            filter_compacted_history_items(&[json!({"type": secret})]).unwrap_err(),
            filter_compacted_history_items(&[json!({
                "type": "message",
                "role": secret,
                "content": []
            })])
            .unwrap_err(),
        ];
        for error in errors {
            assert!(!error.to_string().contains(secret));
        }
    }

    #[test]
    fn added_reasoning_items_accept_pinned_typed_content() {
        let official = json!({
            "type": "response.output_item.added",
            "item": {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "summary"}],
                "content": [{"type": "text", "text": "raw"}]
            }
        });
        assert!(validate_response_event(&official).is_ok());

        let mut text_variant = official.clone();
        text_variant["item"]["content"][0]["type"] = json!("text");
        assert!(validate_response_event(&text_variant).is_ok());

        let mut unsupported = official;
        unsupported["item"]["content"][0]["type"] = json!("future");
        assert!(matches!(
            validate_response_event(&unsupported),
            Err(ProviderError::UpstreamProtocol(_))
        ));
    }

    #[test]
    fn response_events_require_output_item_objects_and_completed_ids() {
        assert!(validate_response_event(&json!({
            "type": "response.completed",
            "response": {
                "id": "resp-1",
                "output": ["ignored by the private completed event contract"]
            }
        }))
        .is_ok());
        assert!(validate_response_event(&json!({
            "type": "response.output_item.done",
            "item": {"type": "message", "role": "assistant", "content": []}
        }))
        .is_ok());
        for event in [
            json!({"type": "response.completed"}),
            json!({"type": "response.completed", "response": []}),
            json!({"type": "response.completed", "response": {}}),
            json!({"type": "response.completed", "response": {"id": ""}}),
            json!({"type": "response.completed", "response": {"id": 42}}),
            json!({"type": "response.output_item.done"}),
            json!({"type": "response.output_item.done", "item": []}),
        ] {
            assert!(validate_response_event(&event).is_err());
        }
    }

    #[test]
    fn consumed_lifecycle_events_require_the_official_fields() {
        for event in [
            json!({"type": "response.metadata", "metadata": {"trace": "ignored"}}),
            json!({"type": "codex.response.metadata", "headers": {}}),
            json!({"type": "responsesapi.websocket_timing", "elapsed_ms": 1}),
            json!({"type": "response.created", "response": {}}),
            json!({
                "type": "response.output_item.added",
                "item": {"type": "message", "role": "assistant", "content": []}
            }),
            json!({
                "type": "response.output_item.added",
                "item": {
                    "type": "function_call",
                    "call_id": "call-1",
                    "name": "apply_patch",
                    "arguments": ""
                }
            }),
            json!({
                "type": "response.output_item.added",
                "item": {"type": "web_search_call", "id": "search-1", "status": "searching"}
            }),
            json!({"type": "response.output_text.delta", "delta": ""}),
            json!({
                "type": "response.reasoning_summary_text.delta",
                "delta": "",
                "summary_index": 0
            }),
            json!({
                "type": "response.reasoning_summary_text.done",
                "item_id": "rs_1",
                "text": "",
                "summary_index": 0
            }),
            json!({
                "type": "response.reasoning_text.delta",
                "delta": "",
                "content_index": 0
            }),
            json!({
                "type": "response.reasoning_summary_part.added",
                "summary_index": 0
            }),
        ] {
            assert!(validate_response_event(&event).is_ok(), "{event}");
        }

        for event in [
            json!({"type": "response.created"}),
            json!({"type": "response.output_item.added", "item": null}),
            json!({"type": "response.custom_tool_call_input.delta", "delta": ""}),
            json!({
                "type": "response.output_item.added",
                "item": {"type": "custom_tool_call", "call_id": "call-1", "name": "apply_patch"}
            }),
            json!({
                "type": "response.reasoning_summary_text.delta",
                "delta": "summary"
            }),
            json!({
                "type": "response.reasoning_summary_text.done",
                "item_id": "reasoning-1",
                "text": "summary"
            }),
            json!({
                "type": "response.reasoning_text.delta",
                "delta": "raw",
                "summary_index": 0
            }),
            json!({
                "type": "response.reasoning_summary_part.added",
                "part_index": 0
            }),
        ] {
            assert!(validate_response_event(&event).is_err(), "{event}");
        }

        assert!(validate_response_event(&json!({
            "type": "response.completed",
            "response": {"id": "response-1", "end_turn": "true"}
        }))
        .is_err());
        for response in [
            json!({"id": "response-1"}),
            json!({"id": "response-1", "end_turn": false}),
            json!({"id": "response-1", "end_turn": true}),
        ] {
            assert!(validate_response_event(&json!({
                "type": "response.completed",
                "response": response
            }))
            .is_ok());
        }
    }

    #[test]
    fn test_tool_call_from_response_item_function() {
        let item = json!({
            "type": "function_call",
            "name": "read_file",
            "call_id": "call-1",
            "arguments": "{\"path\": \"/tmp/test\"}"
        });
        let tc = tool_call_from_response_item(&item).unwrap().unwrap();
        assert_eq!(tc.name, "read_file");
        assert_eq!(tc.id, "call-1");
        assert_eq!(tc.arguments, "{\"path\": \"/tmp/test\"}");
    }

    #[test]
    fn function_calls_ignore_additive_input_fields_and_custom_calls_fail() {
        let function = tool_call_from_response_item(&json!({
            "type": "function_call",
            "call_id": "call-1",
            "name": "read_file",
            "arguments": "{\"path\":\"/tmp/test\"}",
            "input": "additive"
        }))
        .unwrap()
        .unwrap();
        assert_eq!(function.arguments, "{\"path\":\"/tmp/test\"}");

        let custom_error = tool_call_from_response_item(&json!({
            "type": "custom_tool_call",
            "call_id": "call-2",
            "name": "apply_patch",
            "input": "{\"patch\":\"content\"}",
            "arguments": "additive"
        }))
        .unwrap_err();
        assert!(matches!(
            custom_error,
            ProviderError::UpstreamProtocol(message) if message.contains("custom_tool_call")
        ));
    }

    #[test]
    fn test_tool_call_from_response_item_not_function() {
        let item = json!({"type": "message"});
        assert!(tool_call_from_response_item(&item).unwrap().is_none());
    }

    #[test]
    fn test_messages_to_response_items_tool() {
        let msg = Message {
            role: MessageRole::Tool,
            content: "result".to_string(),
            tool_calls: vec![],
            tool_call_id: Some("call-1".to_string()),
            name: Some("my_tool".to_string()),
            reasoning_content: None,
            reasoning_items: None,
            images: vec![],
            structured_content: None,
        };
        let items = messages_to_response_items(&[msg]).unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["type"], "function_call_output");
        assert_eq!(items[0]["call_id"], "call-1");
    }

    #[test]
    fn test_validate_image_content_items_valid() {
        let result = validate_image_content_values(&[json!({
            "image_url": "data:image/png;base64,abc",
            "detail": "high"
        })])
        .unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0]["type"], "input_image");
        assert_eq!(result[0]["detail"], "high");
    }

    #[test]
    fn test_validate_image_content_items_missing_url() {
        let result = validate_image_content_values(&[json!({})]);
        assert!(result.is_err());
    }

    #[test]
    fn test_validate_image_content_items_wrong_prefix() {
        let result = validate_image_content_values(&[json!({
            "image_url": "https://example.com/img.png"
        })]);
        assert!(result.is_err());
    }

    #[test]
    fn reasoning_modes_and_non_object_existing_payloads_fail_loudly() {
        for mode in ["standard", "pro", "future"] {
            let mut payload = json!({"reasoning": {"summary": "auto"}});
            assert!(matches!(
                set_reasoning_payload_with_options(
                    payload.as_object_mut().unwrap(),
                    None,
                    Some(&json!({"mode": mode})),
                ),
                Err(ProviderError::InvalidRequest(_))
            ));
        }

        for existing in [json!(null), json!("medium"), json!(42)] {
            let mut payload = json!({"reasoning": existing});
            assert!(matches!(
                set_reasoning_payload_with_options(payload.as_object_mut().unwrap(), None, None),
                Err(ProviderError::InvalidRequest(_))
            ));
        }

        let mut payload = json!({"reasoning": {"mode": "standard"}});
        assert!(matches!(
            set_reasoning_payload_with_options(payload.as_object_mut().unwrap(), None, None),
            Err(ProviderError::InvalidRequest(_))
        ));

        let mut payload = json!({"reasoning": {"summary": "auto"}});
        set_reasoning_payload_with_options(
            payload.as_object_mut().unwrap(),
            Some("high"),
            Some(&json!({"mode": null, "context": "current_turn"})),
        )
        .unwrap();
        assert_eq!(
            payload["reasoning"],
            json!({"summary": "auto", "effort": "high", "context": "current_turn"})
        );
    }

    #[test]
    fn reasoning_options_reject_conflicts_and_invalid_values() {
        let cases = [
            (Some("high"), json!({"effort": "low"})),
            (None, json!({"mode": "turbo"})),
            (None, json!({"context": "forever"})),
            (None, json!({"effort": ""})),
        ];
        for (effort, reasoning) in cases {
            let mut payload = json!({});
            assert!(set_reasoning_payload_with_options(
                payload.as_object_mut().unwrap(),
                effort,
                Some(&reasoning),
            )
            .is_err());
        }
    }

    #[test]
    fn lite_rejects_explicit_non_all_turns_context() {
        let mut payload = json!({
            "instructions": "test",
            "input": [],
            "tools": [],
            "reasoning": {"context": "current_turn"}
        });
        let error = apply_responses_lite_payload(payload.as_object_mut().unwrap()).unwrap_err();
        assert!(matches!(error, ProviderError::InvalidRequest(_)));
    }

    #[test]
    fn explicit_cache_breakpoint_is_rejected_before_lite_rewrite() {
        let images = vec![json!({
            "image_url": "data:image/png;base64,AAAA",
            "detail": "original",
            "prompt_cache_breakpoint": {"mode": "explicit"}
        })];
        assert!(matches!(
            validate_image_content_values(&images),
            Err(ProviderError::InvalidRequest(_))
        ));
    }

    #[test]
    fn generation_controls_reject_standard_mode_for_every_model() {
        let controls = GenerationControls {
            reasoning: Some(json!({"mode": "standard"})),
            verbosity: Some("high".to_string()),
            ..GenerationControls::default()
        };
        for model in ["live-model-a", "live-model-b"] {
            let mut payload = json!({});
            assert!(matches!(
                apply_generation_controls(payload.as_object_mut().unwrap(), model, &controls),
                Err(ProviderError::InvalidRequest(_))
            ));
        }
    }

    #[test]
    fn generation_controls_reject_all_safety_and_prompt_cache_options() {
        for controls in [
            GenerationControls {
                safety_identifier: Some(" ".to_string()),
                ..GenerationControls::default()
            },
            GenerationControls {
                safety_identifier: Some("x".repeat(65)),
                ..GenerationControls::default()
            },
            GenerationControls {
                prompt_cache_options: Some(json!({"mode": "manual"})),
                ..GenerationControls::default()
            },
            GenerationControls {
                prompt_cache_options: Some(json!({"ttl": "1h"})),
                ..GenerationControls::default()
            },
            GenerationControls {
                prompt_cache_options: Some(json!({"mode": "implicit", "ttl": "30m"})),
                ..GenerationControls::default()
            },
            GenerationControls {
                prompt_cache_options: Some(json!({"mode": "explicit", "ttl": "30m"})),
                ..GenerationControls::default()
            },
        ] {
            let mut payload = json!({});
            assert!(matches!(
                apply_generation_controls(
                    payload.as_object_mut().unwrap(),
                    "gpt-5.6-sol",
                    &controls,
                ),
                Err(ProviderError::InvalidRequest(_))
            ));
        }
    }

    #[test]
    fn cache_breakpoints_are_always_rejected() {
        let message = Message {
            role: MessageRole::User,
            content: "cache here".to_string(),
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
            reasoning_content: None,
            reasoning_items: None,
            images: vec![],
            structured_content: Some(vec![json!({
                "type": "input_text",
                "text": "cache here",
                "prompt_cache_breakpoint": {"mode": "explicit"}
            })]),
        };

        assert!(matches!(
            messages_to_response_items(&[message]),
            Err(ProviderError::InvalidRequest(_))
        ));
    }

    #[test]
    fn tool_schema_property_named_prompt_cache_breakpoint_is_preserved() {
        let request = finalize_responses_request(
            json!({
                "model": "gpt-5.6-sol",
                "instructions": "Use tools.",
                "input": [],
                "tools": [{
                    "type": "function",
                    "name": "lookup",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "prompt_cache_breakpoint": {"type": "string"}
                        }
                    }
                }],
                "tool_choice": "auto",
                "parallel_tool_calls": true
            }),
            "gpt-5.6-sol",
            Some(&json!(false)),
            None,
            None,
            ResponsesEndpointKind::Standard,
        )
        .unwrap();

        assert_eq!(
            request.payload["tools"][0]["parameters"]["properties"]["prompt_cache_breakpoint"],
            json!({"type": "string"})
        );
    }

    #[test]
    fn merge_text_verbosity_rejects_conflict() {
        assert_eq!(
            merge_text_verbosity(Some(&json!({"format": {"type": "text"}})), Some("high")).unwrap(),
            Some(json!({"format": {"type": "text"}, "verbosity": "high"}))
        );
        assert!(merge_text_verbosity(Some(&json!({"verbosity": "low"})), Some("high")).is_err());
        assert!(merge_text_verbosity(Some(&json!(42)), None).is_err());
        assert!(merge_text_verbosity(Some(&json!({"verbosity": "verbose"})), None).is_err());
    }

    #[test]
    fn structured_message_cache_breakpoint_is_rejected() {
        let message = Message {
            role: MessageRole::User,
            content: "look".to_string(),
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
            reasoning_content: None,
            reasoning_items: None,
            images: vec![],
            structured_content: Some(vec![
                json!({
                    "type": "input_text",
                    "text": "look",
                    "prompt_cache_breakpoint": {"mode": "explicit"}
                }),
                json!({
                    "type": "input_image",
                    "image_url": "data:image/png;base64,AAAA",
                    "detail": "original"
                }),
            ]),
        };
        assert!(matches!(
            messages_to_response_items(&[message]),
            Err(ProviderError::InvalidRequest(_))
        ));
    }

    #[test]
    fn null_prompt_cache_breakpoint_is_omitted_from_structured_content() {
        let message = Message {
            role: MessageRole::User,
            content: "hello".to_string(),
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
            reasoning_content: None,
            reasoning_items: None,
            images: vec![],
            structured_content: Some(vec![json!({
                "type": "input_text",
                "text": "hello",
                "prompt_cache_breakpoint": null
            })]),
        };

        let items = messages_to_response_items(&[message]).unwrap();
        assert_eq!(
            items[0]["content"],
            json!([{"type": "input_text", "text": "hello"}])
        );
    }

    #[test]
    fn direct_non_user_message_cache_breakpoints_are_rejected() {
        let system_message = Message {
            role: MessageRole::System,
            content: "system".to_string(),
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
            reasoning_content: None,
            reasoning_items: None,
            images: vec![],
            structured_content: Some(vec![json!({
                "type": "input_text",
                "text": "system",
                "prompt_cache_breakpoint": {"mode": "explicit"}
            })]),
        };
        assert!(split_instructions_and_input(&[system_message]).is_err());

        let assistant_message = Message {
            role: MessageRole::Assistant,
            content: "prior".to_string(),
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
            reasoning_content: None,
            reasoning_items: None,
            images: vec![],
            structured_content: Some(vec![json!({
                "type": "output_text",
                "text": "prior",
                "prompt_cache_breakpoint": {"mode": "explicit"}
            })]),
        };
        assert!(messages_to_response_items(&[assistant_message]).is_err());
    }

    #[test]
    fn usage_parses_cache_write_tokens() {
        let usage = usage_from_response(&json!({
            "input_tokens": 10,
            "output_tokens": 2,
            "total_tokens": 12,
            "input_tokens_details": {
                "cached_tokens": 3,
                "cache_write_tokens": 7
            }
        }))
        .unwrap();
        assert_eq!(usage.cached_tokens, Some(3));
        assert_eq!(usage.cache_write_tokens, Some(7));
    }

    #[test]
    fn usage_ignores_additive_telemetry_without_inventing_cache_counts() {
        let usage = parse_usage(&json!({
            "input_tokens": 10,
            "output_tokens": 2,
            "total_tokens": 12,
            "codex_rollout_budget_units": 4.5,
            "input_tokens_details": null
        }))
        .unwrap();
        assert_eq!(usage.cached_tokens, None);
        assert_eq!(usage.cache_write_tokens, None);

        let usage = parse_usage(&json!({
            "input_tokens": 10,
            "output_tokens": 2,
            "total_tokens": 12,
            "input_tokens_details": {
                "cached_tokens": 3,
                "future_telemetry": {"value": 1}
            }
        }))
        .unwrap();
        assert_eq!(usage.cached_tokens, Some(3));
        assert_eq!(usage.cache_write_tokens, None);
    }

    #[test]
    fn usage_rejects_public_alias_fields_in_private_upstream_payloads() {
        for alias in [
            "prompt_tokens",
            "completion_tokens",
            "prompt_tokens_details",
            "cached_input_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        ] {
            let mut value = json!({
                "input_tokens": 10,
                "output_tokens": 2,
                "total_tokens": 12
            });
            value
                .as_object_mut()
                .unwrap()
                .insert(alias.to_string(), json!(0));
            assert!(matches!(
                parse_usage(&value),
                Err(ProviderError::UpstreamProtocol(_))
            ));
        }
    }

    #[test]
    fn compact_raw_events_preserves_identical_web_search_calls_by_position() {
        let duplicate = json!({
            "type": "web_search_call",
            "id": "web-1",
            "input": {"query": "same"},
            "content": []
        });
        let mut events = vec![duplicate.clone(), duplicate];
        events.extend((0..25).map(|index| json!({"type": "content", "text": index.to_string()})));

        let compacted = compact_raw_events(&events);
        assert_eq!(
            compacted
                .iter()
                .filter(|event| event.get("type") == Some(&json!("web_search_call")))
                .count(),
            2
        );
        assert_eq!(compacted.len(), 22);
    }

    #[test]
    fn messages_to_response_items_replays_matching_reasoning_items_and_filters_mismatched_models() {
        let mut assistant = Message::new(
            MessageRole::Assistant,
            String::new(),
            vec![ToolCall {
                id: "call-1".to_string(),
                name: "lookup".to_string(),
                arguments: "{\"q\":\"weather\"}".to_string(),
            }],
            None,
            None,
        )
        .unwrap();
        assistant.reasoning_items = Some(vec![
            json!({
                "v": 1,
                "model": "gpt-6-luna",
                "item": {
                    "type": "reasoning",
                    "id": "rs_match",
                    "summary": [{"type": "summary_text", "text": "Need tool"}],
                    "encrypted_content": "enc_match"
                }
            }),
            json!({
                "v": 1,
                "model": "gpt-5.4",
                "item": {
                    "type": "reasoning",
                    "id": "rs_mismatch",
                    "summary": [],
                    "encrypted_content": "enc_mismatch"
                }
            }),
        ]);

        let items =
            messages_to_response_items_for_model(&[assistant], Some("gpt-6.1-sol")).unwrap();
        assert_eq!(
            items,
            vec![
                json!({
                    "type": "reasoning",
                    "id": "rs_match",
                    "summary": [{"type": "summary_text", "text": "Need tool"}],
                    "encrypted_content": "enc_match"
                }),
                json!({
                    "type": "function_call",
                    "call_id": "call-1",
                    "name": "lookup",
                    "arguments": "{\"q\":\"weather\"}"
                }),
            ]
        );
    }

    #[test]
    fn thinking_only_assistant_turn_with_replayed_reasoning_omits_fabricated_empty_message() {
        let mut thinking_only =
            Message::new(MessageRole::Assistant, String::new(), vec![], None, None).unwrap();
        thinking_only.reasoning_items = Some(vec![json!({
            "v": 1,
            "model": "gpt-5.6-sol",
            "item": {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [{"type": "summary_text", "text": "Thought only"}],
                "encrypted_content": "enc_1"
            }
        })]);

        let items =
            messages_to_response_items_for_model(&[thinking_only], Some("gpt-5.6-sol")).unwrap();
        assert_eq!(
            items,
            vec![json!({
                "type": "reasoning",
                "id": "rs_1",
                "summary": [{"type": "summary_text", "text": "Thought only"}],
                "encrypted_content": "enc_1"
            })]
        );
    }

    #[test]
    fn validate_response_event_rejects_empty_or_non_string_reasoning_ids() {
        for event in [
            json!({
                "type": "response.output_item.added",
                "item": {"type": "reasoning", "id": ""}
            }),
            json!({
                "type": "response.output_item.done",
                "item": {"type": "reasoning", "id": "", "summary": [], "encrypted_content": "enc"}
            }),
            json!({
                "type": "response.output_item.done",
                "item": {"type": "reasoning", "id": 42, "summary": [], "encrypted_content": "enc"}
            }),
            json!({
                "type": "response.reasoning_summary_text.delta",
                "delta": "step",
                "summary_index": 0,
                "item_id": ""
            }),
            json!({
                "type": "response.reasoning_summary_text.delta",
                "delta": "step",
                "summary_index": 0,
                "item_id": 42
            }),
            json!({
                "type": "response.reasoning_text.delta",
                "delta": "raw",
                "content_index": 0,
                "item_id": ""
            }),
            json!({
                "type": "response.reasoning_summary_part.added",
                "summary_index": 0,
                "item_id": ""
            }),
        ] {
            assert!(
                matches!(
                    validate_response_event(&event),
                    Err(ProviderError::UpstreamProtocol(_))
                ),
                "expected UpstreamProtocol for {event}"
            );
        }
    }

    #[test]
    fn stream_and_nonstream_emit_reasoning_item_and_synthesize_unstreamed_summary_before_item() {
        use std::io::{Read, Write};

        let auth_path = std::env::temp_dir().join(format!(
            "codex-provider-reasoning-item-{}.json",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(
            &auth_path,
            serde_json::to_vec(&json!({
                "auth_mode": "chatgpt",
                "tokens": {
                    "access_token": "header.e30.signature",
                    "refresh_token": "refresh-token",
                    "id_token": "header.e30.signature",
                    "account_id": TEST_ACCOUNT_ID
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let sse_events = vec![
            json!({
                "type": "response.output_item.done",
                "item": {
                    "type": "reasoning",
                    "id": "rs_done_only",
                    "summary": [{"type": "summary_text", "text": "Unstreamed summary"}],
                    "encrypted_content": "enc_done_only"
                }
            }),
            json!({
                "type": "response.output_item.done",
                "item": {
                    "type": "reasoning",
                    "id": "rs_done_only_2",
                    "summary": [{"type": "summary_text", "text": "Second unstreamed summary"}],
                    "encrypted_content": "enc_done_only_2"
                }
            }),
            json!({
                "type": "response.output_item.done",
                "item": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Hello"}]
                }
            }),
            json!({
                "type": "response.completed",
                "response": {
                    "id": "resp-reasoning-1",
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 5,
                        "total_tokens": 15
                    }
                }
            }),
        ];

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let sse_events_clone = sse_events.clone();
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = [0_u8; 8192];
                let _ = stream.read(&mut request).unwrap();
                let body = sse_events_clone
                    .iter()
                    .map(|event| format!("data: {}\n\n", serde_json::to_string(event).unwrap()))
                    .collect::<String>();
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
                .unwrap();
                stream.flush().unwrap();
            }
        });

        let provider = ChatGPTOAuthProvider::new(
            String::new(),
            format!("http://{address}"),
            Some(auth_path.to_string_lossy().to_string()),
            Some(std::time::Duration::from_secs(2)),
        )
        .unwrap();
        let make_prepared = || PreparedChatStream {
            request: FinalizedResponsesRequest {
                payload: json!({"model": "gpt-5.6-sol"}),
                use_responses_lite: false,
                replay_input: ReplayInput::default(),
                account_id: TEST_ACCOUNT_ID.to_string(),
                client_version: pinned_codex_compatibility_version().to_string(),
                comp_hash: None,
            },
            extra_headers: HashMap::new(),
            cancellation: None,
            delivery: None,
        };

        let mut streamed = Vec::new();
        provider
            .stream_prepared_chat(make_prepared(), |event| {
                streamed.push(event);
                Ok(())
            })
            .unwrap();

        let types: Vec<_> = streamed
            .iter()
            .filter_map(|event| event.get("type").and_then(Value::as_str))
            .collect();
        assert_eq!(
            types,
            vec![
                "reasoning_delta",
                "reasoning_item",
                "reasoning_section_break",
                "reasoning_delta",
                "reasoning_item",
                "content",
                "finish"
            ]
        );
        assert_eq!(
            streamed[0],
            json!({
                "type": "reasoning_delta",
                "text": "Unstreamed summary",
                "item_id": "rs_done_only"
            })
        );
        assert_eq!(
            streamed[1],
            json!({
                "type": "reasoning_item",
                "item": {
                    "type": "reasoning",
                    "id": "rs_done_only",
                    "summary": [{"type": "summary_text", "text": "Unstreamed summary"}],
                    "encrypted_content": "enc_done_only"
                },
                "model": "gpt-5.6-sol"
            })
        );
        assert_eq!(
            streamed[2],
            json!({
                "type": "reasoning_section_break",
                "item_id": "rs_done_only_2"
            })
        );
        assert_eq!(
            streamed[3],
            json!({
                "type": "reasoning_delta",
                "text": "Second unstreamed summary",
                "item_id": "rs_done_only_2"
            })
        );

        let response = provider.chat_prepared(make_prepared()).unwrap();
        assert_eq!(
            response.reasoning_content.as_deref(),
            Some("Unstreamed summarySecond unstreamed summary")
        );
        assert_eq!(
            response.reasoning_items,
            Some(vec![
                json!({
                    "type": "reasoning",
                    "id": "rs_done_only",
                    "summary": [{"type": "summary_text", "text": "Unstreamed summary"}],
                    "encrypted_content": "enc_done_only"
                }),
                json!({
                    "type": "reasoning",
                    "id": "rs_done_only_2",
                    "summary": [{"type": "summary_text", "text": "Second unstreamed summary"}],
                    "encrypted_content": "enc_done_only_2"
                }),
            ])
        );

        server.join().unwrap();
        std::fs::remove_file(auth_path).unwrap();
    }

    #[tokio::test]
    async fn provider_model_catalog_uses_dynamic_version_resolver_and_fails_closed_when_unavailable(
    ) {
        use std::io::{Read, Write};

        let auth_path = std::env::temp_dir().join(format!(
            "codex-provider-dynamic-version-{}.json",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(
            &auth_path,
            serde_json::to_vec(&json!({
                "auth_mode": "chatgpt",
                "tokens": {
                    "access_token": "header.e30.signature",
                    "refresh_token": "refresh-token",
                    "id_token": "header.e30.signature",
                    "account_id": TEST_ACCOUNT_ID
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let cold_fail_resolver = crate::codex_version::CodexVersionResolver::new_for_test(
            crate::codex_version::CODEX_NPM_LATEST_URL.to_string(),
            crate::codex_version::CODEX_VERSION_CACHE_TTL,
            std::time::Duration::from_secs(1),
            || {
                Err(crate::codex_version::CodexVersionError::Unavailable(
                    "mock npm registry offline".to_string(),
                ))
            },
        );
        let failing_provider = ChatGPTOAuthProvider::new(
            String::new(),
            "http://127.0.0.1:1".to_string(),
            Some(auth_path.to_string_lossy().to_string()),
            Some(std::time::Duration::from_secs(1)),
        )
        .unwrap()
        .with_version_resolver(cold_fail_resolver);
        assert!(matches!(
            failing_provider.model_catalog_snapshot().await,
            Err(ProviderError::CatalogUnavailable(message)) if message.contains("mock npm registry offline")
        ));

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let model_row = live_model_row_for_test("gpt-6-sol", false, true);
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0_u8; 8192];
            let read_len = stream.read(&mut request).unwrap();
            let req_text = String::from_utf8_lossy(&request[..read_len]).to_string();
            let body = serde_json::to_string(&json!({"models": [model_row]})).unwrap();
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .unwrap();
            stream.flush().unwrap();
            req_text
        });

        let dynamic_resolver = crate::codex_version::CodexVersionResolver::new_for_test(
            crate::codex_version::CODEX_NPM_LATEST_URL.to_string(),
            crate::codex_version::CODEX_VERSION_CACHE_TTL,
            std::time::Duration::from_secs(1),
            || Ok(br#"{"name":"@openai/codex","version":"0.165.0"}"#.to_vec()),
        );
        let provider = ChatGPTOAuthProvider::new(
            String::new(),
            format!("http://{address}"),
            Some(auth_path.to_string_lossy().to_string()),
            Some(std::time::Duration::from_secs(2)),
        )
        .unwrap()
        .with_version_resolver(dynamic_resolver);

        let snapshot = provider.model_catalog_snapshot().await.unwrap();
        assert_eq!(snapshot.key.client_version, "0.165.0");
        let req_text = server.join().unwrap();
        assert!(req_text.starts_with("GET /models?client_version=0.165.0 HTTP/1.1\r\n"));
        assert!(req_text
            .to_ascii_lowercase()
            .contains("user-agent: codex_cli_rs/0.165.0 ("));
        assert!(req_text.contains(&format!(") codex-as-api/{}\r\n", env!("CARGO_PKG_VERSION"))));

        std::fs::remove_file(auth_path).unwrap();
    }

    #[test]
    fn codex_session_headers_derive_from_cache_key_and_metadata() {
        let expect = |s: &str, t: &str| {
            HashMap::from([
                ("session-id".to_string(), s.to_string()),
                ("thread-id".to_string(), t.to_string()),
                ("x-client-request-id".to_string(), t.to_string()),
            ])
        };
        assert_eq!(
            codex_session_headers(&json!({"prompt_cache_key": "key-1"})),
            expect("key-1", "key-1")
        );
        assert_eq!(
            codex_session_headers(&json!({
                "prompt_cache_key": "key-1",
                "client_metadata": {"session_id": "s-1", "thread_id": "t-1"}
            })),
            expect("s-1", "t-1")
        );
        assert_eq!(
            codex_session_headers(&json!({"client_metadata": {"session_id": "s-2"}})),
            expect("s-2", "s-2")
        );
        let leading = "c2e607dfefcd240c8da0eb926af358f652494d565004ab9df90b97aa0c1e0f8a";
        let trailing = "d40dbf3e4a069460b5b3a13bd71a538e7e3dd92d522717d557734bbda07051fb";
        assert_eq!(
            codex_session_headers(&json!({"prompt_cache_key": " key"})),
            expect(leading, leading)
        );
        assert_eq!(
            codex_session_headers(&json!({
                "client_metadata": {"session_id": "key ", "thread_id": " key"}
            })),
            expect(trailing, leading)
        );
        assert!(codex_session_headers(&json!({})).is_empty());
        assert!(codex_session_headers(&json!({"prompt_cache_key": "   "})).is_empty());
    }

    #[test]
    fn provider_rejects_control_characters_in_session_identifiers() {
        assert!(matches!(
            resolve_prompt_cache_key(Some("a\r\nInjected: 1"), None),
            Err(ProviderError::InvalidRequest(_))
        ));
        for key in [SESSION_ID_KEY, THREAD_ID_KEY] {
            let metadata = json!({(key): "a\u{7f}b"});
            assert!(matches!(
                validate_client_metadata_reserved_keys(metadata.as_object()),
                Err(ProviderError::InvalidRequest(message)) if message.contains(key)
            ));
        }
    }

    #[test]
    fn terminal_callback_runs_after_upstream_eof() {
        use std::io::{Read, Write};
        use std::time::Duration;

        let auth_path =
            std::env::temp_dir().join(format!("codex-sse-{}.json", uuid::Uuid::new_v4()));
        write_auth(&auth_path, TEST_ACCOUNT_ID);
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let provider = ChatGPTOAuthProvider::new(
            String::new(),
            format!("http://{}", listener.local_addr().unwrap()),
            Some(auth_path.to_string_lossy().into_owned()),
            Some(Duration::from_secs(5)),
        )
        .unwrap();
        let (closed, eof) = std::sync::mpsc::channel();
        let upstream = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            while !request.ends_with(b"\r\n\r\n{}") {
                let mut byte = [0];
                socket.read_exact(&mut byte).unwrap();
                request.push(byte[0]);
            }
            socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp-end\"}}\n\n").unwrap();
            assert_eq!(socket.read(&mut [0]).unwrap(), 0);
            let _ = closed.send(());
        });
        let mut saw_eof = false;
        provider
            .request_sse_each(
                "/responses",
                &json!({}),
                None,
                TEST_ACCOUNT_ID,
                pinned_codex_compatibility_version(),
                None,
                |_| {
                    saw_eof = eof.recv_timeout(Duration::from_secs(2)).is_ok();
                    Ok(())
                },
            )
            .unwrap();
        upstream.join().unwrap();
        std::fs::remove_file(auth_path).unwrap();
        assert!(saw_eof, "terminal callback held the upstream socket");
    }

    #[test]
    fn responses_requests_carry_codex_session_headers_only_with_a_key() {
        use std::io::{Read, Write};

        let auth_path = std::env::temp_dir().join(format!(
            "codex-provider-session-headers-{}.json",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(
            &auth_path,
            serde_json::to_vec(&json!({
                "auth_mode": "chatgpt",
                "tokens": {
                    "access_token": "header.e30.signature",
                    "refresh_token": "refresh-token",
                    "id_token": "header.e30.signature",
                    "account_id": TEST_ACCOUNT_ID
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let mut seen = Vec::new();
            for _ in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = [0_u8; 16384];
                let read = stream.read(&mut request).unwrap();
                let head = String::from_utf8_lossy(&request[..read]).to_string();
                let path = head
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or_default()
                    .to_string();
                let headers: HashMap<String, String> = head
                    .split("\r\n\r\n")
                    .next()
                    .unwrap_or_default()
                    .lines()
                    .skip(1)
                    .filter_map(|line| line.split_once(": "))
                    .map(|(k, v)| (k.to_ascii_lowercase(), v.to_string()))
                    .collect();
                seen.push((path, headers));
                write!(
                    stream,
                    "HTTP/1.1 400 Bad Request\r\nContent-Length: 7\r\nConnection: close\r\n\r\nrefused"
                )
                .unwrap();
                stream.flush().unwrap();
            }
            seen
        });
        let provider = ChatGPTOAuthProvider::new(
            String::new(),
            format!("http://{address}"),
            Some(auth_path.to_string_lossy().to_string()),
            Some(std::time::Duration::from_secs(2)),
        )
        .unwrap();
        let version = pinned_codex_compatibility_version().to_string();
        assert!(provider
            .post_sse(
                "/responses",
                &json!({"prompt_cache_key": "cache-key-7"}),
                None,
                TEST_ACCOUNT_ID,
                &version
            )
            .is_err());
        assert!(provider
            .request_json(
                "/responses/compact",
                &json!({"prompt_cache_key": "cache-key-7"}),
                None,
                TEST_ACCOUNT_ID,
                &version
            )
            .is_err());
        assert!(provider
            .post_sse("/responses", &json!({}), None, TEST_ACCOUNT_ID, &version)
            .is_err());
        let seen = server.join().unwrap();
        std::fs::remove_file(auth_path).unwrap();
        assert_eq!(
            seen.iter()
                .map(|(path, _)| path.as_str())
                .collect::<Vec<_>>(),
            vec!["/responses", "/responses/compact", "/responses"]
        );
        for (_, headers) in &seen[..2] {
            assert_eq!(
                headers.get("session-id").map(String::as_str),
                Some("cache-key-7")
            );
            assert_eq!(
                headers.get("thread-id").map(String::as_str),
                Some("cache-key-7")
            );
            assert_eq!(
                headers.get("x-client-request-id").map(String::as_str),
                Some("cache-key-7")
            );
        }
        assert!(!seen[2].1.contains_key("session-id"));
        assert!(!seen[2].1.contains_key("thread-id"));
    }

    #[test]
    fn web_search_query_from_action_handles_multi_query_matches() {
        let matched = serde_json::Map::from_iter([
            ("type".to_string(), json!("search")),
            ("query".to_string(), json!("alpha")),
            ("queries".to_string(), json!(["alpha", "beta"])),
        ]);
        assert_eq!(
            web_search_query_from_action(&matched).unwrap(),
            "alpha | beta"
        );

        let single = serde_json::Map::from_iter([
            ("type".to_string(), json!("search")),
            ("query".to_string(), json!("only")),
            ("queries".to_string(), json!(["only"])),
        ]);
        assert_eq!(web_search_query_from_action(&single).unwrap(), "only");

        let conflict = serde_json::Map::from_iter([
            ("type".to_string(), json!("search")),
            ("query".to_string(), json!("gamma")),
            ("queries".to_string(), json!(["alpha", "beta"])),
        ]);
        assert!(matches!(
            web_search_query_from_action(&conflict),
            Err(ProviderError::UpstreamProtocol(_))
        ));
    }

    #[test]
    fn native_function_tool_preserves_schema_wire_order() {
        let tools = normalize_native_responses_tools(Some(&[json!({
            "type": "function", "name": "lookup", "description": "Lookup",
            "parameters": {"type": "object", "properties": {"z": {}, "a": {}}}
        })]))
        .unwrap();
        assert_eq!(
            tools[0].to_string(),
            r#"{"type":"function","name":"lookup","parameters":{"type":"object","properties":{"z":{},"a":{}}},"strict":false,"description":"Lookup"}"#
        );
    }

    #[test]
    fn normalize_native_responses_input_and_tools_parity() {
        assert_eq!(
            normalize_native_responses_input(&json!([]), true).unwrap(),
            Vec::<Value>::new()
        );
        assert!(matches!(
            normalize_native_responses_input(&json!([]), false),
            Err(ProviderError::InvalidRequest(_))
        ));

        let mixed_reasoning = json!([
            {
                "type": "reasoning",
                "id": "rs_keep",
                "model": "gpt-5.6-sol",
                "encrypted_content": "enc_keep",
                "summary": [{"type": "summary_text", "text": "keep"}]
            },
            {
                "type": "reasoning",
                "id": "rs_drop",
                "model": "gpt-5.5",
                "encrypted_content": "enc_drop",
                "summary": []
            }
        ]);
        let normalized = normalize_native_responses_input(&mixed_reasoning, false).unwrap();
        let request = finalize_responses_request(
            json!({"input": normalized, "tools": []}),
            "gpt-5.6-sol",
            None,
            None,
            None,
            ResponsesEndpointKind::Standard,
        )
        .unwrap();
        assert_eq!(
            request.payload["input"],
            json!([{
                "type": "reasoning",
                "id": "rs_keep",
                "encrypted_content": "enc_keep",
                "summary": [{"type": "summary_text", "text": "keep"}]
            }])
        );

        assert!(matches!(
            normalize_native_responses_input(
                &json!([{"type": "reasoning", "id": "rs_bad", "model": " gpt-5.6-sol ", "encrypted_content": "enc"}]),
                false,
            ),
            Err(ProviderError::InvalidRequest(_))
        ));

        let normalized_tools = normalize_native_responses_tools(Some(&[
            json!({
                "type": "function",
                "function": {
                    "name": "nested_fn",
                    "description": "Nested fn",
                    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                    "strict": true
                }
            }),
            json!({"type": "web_search_preview", "search_context_size": "low"}),
            json!({"type": "web_search_preview_2025_03_11"}),
        ]))
        .unwrap();
        assert_eq!(
            normalized_tools,
            vec![
                json!({
                    "type": "function",
                    "name": "nested_fn",
                    "description": "Nested fn",
                    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                    "strict": true
                }),
                json!({"type": "web_search", "search_context_size": "low"}),
                json!({"type": "web_search"}),
            ]
        );

        for bad_tool in [
            json!({"type": "function", "function": "bad"}),
            json!({"type": "function", "name": "f", "parameters": "bad"}),
            json!({"type": "function", "name": "f", "strict": "yes"}),
            json!({"type": "code_interpreter"}),
        ] {
            assert!(matches!(
                normalize_native_responses_tools(Some(&[bad_tool])),
                Err(ProviderError::InvalidRequest(_))
            ));
        }
    }

    #[test]
    fn native_invalid_event_fields_and_envelopes_never_commit() {
        let completed = json!({"type":"response.completed", "response":{"id":"rejected"}});
        let mut invalid = vec![
            json!({"type": "response.created", "response": {}, "item_id": ""}),
            json!({"type": "response.queued", "sequence_number": false}),
            json!({"type": "response.queued", "sequence_number": -1}),
            json!({"type": "response.queued", "sequence_number": 9007199254740992_u64}),
            json!({"type": "response.output_text.delta", "delta": "ok", "logprobs": false}),
            json!({"type": "response.output_text.done", "text": "ok", "logprobs": {}}),
            json!({"type": "response.function_call_arguments.done", "name": false}),
            json!({"type": "response.function_call_arguments.done", "name": ""}),
            json!({"type": "response.output_item.done", "item": {"type": "reasoning", "summary": []}, "item_id": 42}),
            json!({"type": "response.content_part.added", "part": {"type": "output_text", "text": ""}, "item_id": ""}),
            json!({"type": "response.output_text.delta", "delta": "ok", "item_id": false}),
            json!({"type": "response.web_search_call.completed", "item_id": ""}),
            json!({"type": "response.output_text.delta"}),
            json!({"type": "response.function_call_arguments.delta"}),
            json!({"type": "response.function_call_arguments.delta", "delta": 42}),
            json!({"type": "response.reasoning_summary_text.delta", "summary_index": 0, "delta": null}),
            json!({"type": "response.reasoning_text.delta", "content_index": 0, "delta": false}),
            json!({"type": "response.output_text.done"}),
            json!({"type": "response.output_text.done", "text": null}),
            json!({"type": "response.reasoning_text.done", "text": 42}),
            json!({"type": "response.reasoning_summary_text.done", "summary_index": 0, "item_id": "r"}),
            json!({"type": "response.reasoning_summary_text.done", "summary_index": 0, "item_id": " ", "text": "ok"}),
            json!({"type": "response.function_call_arguments.done", "arguments": {}}),
            json!({"type": "response.image_generation_call.partial_image", "partial_image_b64": []}),
            json!({"type": "response.in_progress", "response": []}),
            json!({"type": "response.queued", "response": false}),
            json!({"type":"response.completed", "response":{"id":"rejected"}, "item_id":""}),
        ];
        let mut envelopes = vec![
            json!({"object":false}),
            json!({"object":"chat"}),
            json!({"model":42}),
            json!({"model":""}),
            json!({"status":null}),
            json!({"error":{}}),
            json!({"incomplete_details":{}}),
            json!({"output_text":false}),
        ];
        for space in [' ', '\t', '\n', '\r', '\x0b', '\x0c'] {
            envelopes.push(json!({"model":format!("{space}model")}));
            envelopes.push(json!({"model":format!("model{space}")}));
        }
        for item in [
            json!({"type":"reasoning", "summary":[], "status":false}),
            json!({"type":"function_call", "call_id":"c", "name":"f", "arguments":"{}", "status":false}),
        ] {
            assert!(matches!(
                normalize_native_responses_input(&json!([item]), false),
                Err(ProviderError::InvalidRequest(message)) if message.contains("status")
            ));
            envelopes.push(json!({"output":[item]}));
        }
        for mut response in envelopes {
            response["id"] = json!("rejected");
            invalid.push(json!({"type":"response.completed", "response":response}));
        }
        for event in invalid {
            with_response_events(
                vec![event.clone(), completed.clone()],
                |provider, mut prepared| {
                    prepared.request.payload["model"] = json!("gpt-5.5");
                    let result = provider.create_native_response(prepared);
                    assert!(
                        matches!(result, Err(ProviderError::UpstreamProtocol(_))),
                        "{event}: {result:?}"
                    );
                    assert!(matches!(
                        provider
                            .response_chains
                            .resolve(TEST_ACCOUNT_ID, "rejected"),
                        Err(ProviderError::InvalidRequest(_))
                    ));
                },
            );
        }
    }

    #[test]
    fn native_optional_event_fields_and_completed_defaults() {
        let prefix = vec![
            json!({"type": "response.future_event", "item_id": false, "delta": 42}),
            json!({"type": "response.reasoning_summary_part.added", "summary_index": 0}),
            json!({"type": "response.queued", "response": null, "sequence_number": 0}),
            json!({"type": "response.in_progress", "response": {}}),
            json!({"type": "response.output_text.delta", "delta": "", "logprobs": []}),
            json!({"type": "response.output_text.done", "text": "", "item_id": null, "logprobs": null}),
            json!({"type": "response.reasoning_text.done", "text": ""}),
            json!({"type": "response.function_call_arguments.delta", "delta": ""}),
            json!({"type": "response.function_call_arguments.done", "arguments": null, "name": null}),
            json!({"type": "response.function_call_arguments.done", "arguments": "{}", "name": "f"}),
            json!({"type": "response.image_generation_call.partial_image", "partial_image_b64": null}),
            json!({"type": "response.image_generation_call.partial_image", "partial_image_b64": "AQID"}),
        ];
        for (mut response, expected) in [
            (json!({}), "gpt-5.5"),
            (
                json!({"object":null, "model":null, "error":null, "incomplete_details":null, "output_text":null}),
                "gpt-5.5",
            ),
            (
                json!({"object":"response", "model":"served", "status":"completed"}),
                "served",
            ),
        ] {
            response["id"] = json!("accepted");
            let mut events = prefix.clone();
            events.push(json!({"type":"response.completed", "response":response}));
            let result = with_response_events(events, |provider, mut prepared| {
                prepared.request.payload["model"] = json!("gpt-5.5");
                provider.create_native_response(prepared)
            })
            .unwrap();
            assert_eq!(result["object"], "response");
            assert_eq!(result["model"], expected);
            assert_eq!(result["status"], "completed");
        }
    }

    #[test]
    fn reasoning_without_item_model_uses_completed_model() {
        let item = json!({"type":"reasoning", "encrypted_content":"shared", "summary":[]});
        for chat in [false, true] {
            let events = vec![
                json!({"type":"response.output_item.done", "item":item}),
                json!({"type":"response.completed", "response":{"id":"served", "model":"gpt-5.4", "output":[item]}}),
            ];
            with_response_events(events, |provider, mut prepared| {
                prepared.request.payload["model"] = json!("gpt-5.5");
                if chat {
                    provider.stream_prepared_chat(prepared, |_| Ok(())).unwrap();
                } else {
                    let response = provider.create_native_response(prepared).unwrap();
                    assert_eq!(response["model"], "gpt-5.4");
                }
                let source = provider
                    .response_chains
                    .reasoning_model(TEST_ACCOUNT_ID, "shared")
                    .unwrap();
                assert_eq!(source.as_deref(), Some("gpt-5.4"));
            });
        }
    }

    #[test]
    fn native_responses_completed_output_fallback_chains_and_compact_retains_all_items() {
        use std::io::{Read, Write};

        let auth_path = std::env::temp_dir().join(format!(
            "codex-provider-native-parity-{}.json",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(
            &auth_path,
            serde_json::to_vec(&json!({
                "auth_mode": "chatgpt",
                "tokens": {
                    "access_token": "header.e30.signature",
                    "refresh_token": "refresh-token",
                    "id_token": "header.e30.signature",
                    "account_id": TEST_ACCOUNT_ID
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let mut seen_bodies: Vec<Value> = Vec::new();
            for step in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = Vec::new();
                let mut chunk = [0_u8; 4096];
                let mut content_length = None;
                let mut header_end = None;
                loop {
                    let read = stream.read(&mut chunk).unwrap();
                    if read == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..read]);
                    if header_end.is_none() {
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let head = String::from_utf8_lossy(&buf[..pos]);
                            for line in head.lines() {
                                if let Some((k, v)) = line.split_once(':') {
                                    if k.eq_ignore_ascii_case("content-length") {
                                        content_length = v.trim().parse::<usize>().ok();
                                    }
                                }
                            }
                        }
                    }
                    if let (Some(end), Some(len)) = (header_end, content_length) {
                        if buf.len() >= end + len {
                            let body: Value = serde_json::from_slice(&buf[end..end + len]).unwrap();
                            seen_bodies.push(body);
                            break;
                        }
                    }
                }
                if step == 0 {
                    let event = json!({
                        "type": "response.completed",
                        "response": {
                            "id": "resp_completed_only",
                            "object": "response",
                            "status": "completed",
                            "output": [{
                                "type": "message",
                                "role": "assistant",
                                "content": [{"type": "output_text", "text": "from completed output"}]
                            }]
                        }
                    });
                    let body = format!("data: {}\n\n", serde_json::to_string(&event).unwrap());
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                    .unwrap();
                } else if step == 1 {
                    let event = json!({
                        "type": "response.completed",
                        "response": {
                            "id": "resp_continued",
                            "object": "response",
                            "status": "completed",
                            "output": [{
                                "type": "message",
                                "role": "assistant",
                                "content": [{"type": "output_text", "text": "continued ok"}]
                            }]
                        }
                    });
                    let body = format!("data: {}\n\n", serde_json::to_string(&event).unwrap());
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                    .unwrap();
                } else {
                    let body = json!({
                        "output": [
                            {"type": "additional_tools", "role": "developer", "tools": []},
                            {"type": "reasoning", "id": "rs_c1", "summary": [{"type": "summary_text", "text": "kept"}]},
                            {"type": "function_call", "call_id": "call_c1", "name": "lookup", "arguments": "{}"},
                            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]}
                        ]
                    });
                    let raw = serde_json::to_string(&body).unwrap();
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        raw.len(),
                        raw
                    )
                    .unwrap();
                }
                stream.flush().unwrap();
            }
            seen_bodies
        });

        let provider = ChatGPTOAuthProvider::new(
            "gpt-5.5".to_string(),
            format!("http://{address}"),
            Some(auth_path.to_string_lossy().to_string()),
            Some(std::time::Duration::from_secs(2)),
        )
        .unwrap();

        let prepared1 = provider
            .prepare_native_responses_stream(
                &json!("Turn 1"),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                resolved_model_for_test("gpt-5.5", false, true),
                None,
                None,
                None,
                None,
                None,
                None,
                &GenerationControls::default(),
            )
            .unwrap();
        let resp1 = provider.create_native_response(prepared1).unwrap();
        assert_eq!(resp1["id"], "resp_completed_only");

        let prepared2 = provider
            .prepare_native_responses_stream(
                &json!([]),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                Some("resp_completed_only"),
                resolved_model_for_test("gpt-5.5", false, true),
                None,
                None,
                None,
                None,
                None,
                None,
                &GenerationControls::default(),
            )
            .unwrap();
        let resp2 = provider.create_native_response(prepared2).unwrap();
        assert_eq!(resp2["id"], "resp_continued");

        let compact_controls = CompactControls {
            previous_response_id: Some("resp_continued".to_string()),
            reasoning_summary: Some("concise".to_string()),
            ..CompactControls::default()
        };
        let compacted = provider
            .compact_native_responses(
                &json!([]),
                None,
                None,
                None,
                None,
                resolved_model_for_test("gpt-5.5", false, true),
                None,
                &compact_controls,
            )
            .unwrap();
        assert_eq!(compacted["output"].as_array().unwrap().len(), 4);

        let seen_bodies = server.join().unwrap();
        std::fs::remove_file(auth_path).unwrap();
        assert_eq!(
            seen_bodies[1]["input"],
            json!([
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Turn 1"}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "from completed output"}]}
            ])
        );
        assert_eq!(seen_bodies[2]["reasoning"]["summary"], json!("concise"));
    }
    #[test]
    fn transcribe_url_derivation_maps_codex_and_chatgpt_bases_to_backend_api_transcribe() {
        assert_eq!(
            transcribe_url_for_base("https://chatgpt.com/backend-api/codex"),
            "https://chatgpt.com/backend-api/transcribe"
        );
        assert_eq!(
            transcribe_url_for_base("https://chatgpt.com/backend-api/codex/"),
            "https://chatgpt.com/backend-api/transcribe"
        );
        assert_eq!(
            transcribe_url_for_base("https://chatgpt.com"),
            "https://chatgpt.com/backend-api/transcribe"
        );
        assert_eq!(
            transcribe_url_for_base("https://chatgpt.com/"),
            "https://chatgpt.com/backend-api/transcribe"
        );
        assert_eq!(
            transcribe_url_for_base("https://chat.openai.com"),
            "https://chat.openai.com/backend-api/transcribe"
        );
        assert_eq!(
            transcribe_url_for_base("https://chatgpt.com/backend-api"),
            "https://chatgpt.com/backend-api/transcribe"
        );
        assert_eq!(
            transcribe_url_for_base("http://127.0.0.1:18081/backend-api/codex"),
            "http://127.0.0.1:18081/backend-api/transcribe"
        );
        assert_eq!(
            transcribe_url_for_base("http://127.0.0.1:18081"),
            "http://127.0.0.1:18081/transcribe"
        );
    }

    #[test]
    fn native_responses_restores_done_items_when_completed_output_is_empty_or_null() {
        use std::io::{Read, Write};

        let done_items = vec![
            json!({
                "type": "reasoning",
                "id": "rs_empty_1",
                "encrypted_content": "enc_empty_1",
                "summary": [{"type": "summary_text", "text": "Check tool"}]
            }),
            json!({
                "type": "function_call",
                "id": "fc_empty_1",
                "call_id": "call_empty_1",
                "name": "lookup",
                "arguments": "{\"q\":\"status\"}"
            }),
            json!({
                "type": "message",
                "id": "msg_empty_1",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Checking now."}]
            }),
        ];

        for completed_output_field in [json!([]), Value::Null] {
            let auth_path = std::env::temp_dir().join(format!(
                "codex-provider-empty-completed-{}.json",
                uuid::Uuid::new_v4()
            ));
            std::fs::write(
                &auth_path,
                serde_json::to_vec(&json!({
                    "auth_mode": "chatgpt",
                    "tokens": {
                        "access_token": "header.e30.signature",
                        "refresh_token": "refresh-token",
                        "id_token": "header.e30.signature",
                        "account_id": TEST_ACCOUNT_ID
                    }
                }))
                .unwrap(),
            )
            .unwrap();

            let server_items = done_items.clone();
            let server_output_field = completed_output_field.clone();
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let server = std::thread::spawn(move || {
                let mut seen_bodies: Vec<Value> = Vec::new();
                for step in 0..4 {
                    let (mut stream, _) = listener.accept().unwrap();
                    let mut buf = Vec::new();
                    let mut chunk = [0_u8; 4096];
                    let mut content_length = None;
                    let mut header_end = None;
                    loop {
                        let read = stream.read(&mut chunk).unwrap();
                        if read == 0 {
                            break;
                        }
                        buf.extend_from_slice(&chunk[..read]);
                        if header_end.is_none() {
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                header_end = Some(pos + 4);
                                let head = String::from_utf8_lossy(&buf[..pos]);
                                for line in head.lines() {
                                    if let Some((k, v)) = line.split_once(':') {
                                        if k.eq_ignore_ascii_case("content-length") {
                                            content_length = v.trim().parse::<usize>().ok();
                                        }
                                    }
                                }
                            }
                        }
                        if let (Some(end), Some(len)) = (header_end, content_length) {
                            if buf.len() >= end + len {
                                let body: Value =
                                    serde_json::from_slice(&buf[end..end + len]).unwrap();
                                seen_bodies.push(body);
                                break;
                            }
                        }
                    }

                    let body = if step == 0 || step == 3 {
                        let mut sse = String::new();
                        for (output_index, item) in server_items.iter().enumerate() {
                            let ev = json!({
                                "type": "response.output_item.done",
                                "output_index": output_index,
                                "item": item
                            });
                            sse.push_str(&format!(
                                "data: {}\n\n",
                                serde_json::to_string(&ev).unwrap()
                            ));
                        }
                        let completed = json!({
                            "type": "response.completed",
                            "response": {
                                "id": if step == 0 { "resp_empty_completed" } else { "resp_empty_nonstream" },
                                "object": "response",
                                "status": "completed",
                                "output": server_output_field
                            }
                        });
                        sse.push_str(&format!(
                            "data: {}\n\n",
                            serde_json::to_string(&completed).unwrap()
                        ));
                        sse
                    } else {
                        let completed = json!({
                            "type": "response.completed",
                            "response": {
                                "id": format!("resp_followup_{step}"),
                                "object": "response",
                                "status": "completed",
                                "output": []
                            }
                        });
                        format!("data: {}\n\n", serde_json::to_string(&completed).unwrap())
                    };
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                    .unwrap();
                    stream.flush().unwrap();
                }
                seen_bodies
            });

            let provider = ChatGPTOAuthProvider::new(
                "gpt-5.5".to_string(),
                format!("http://{address}"),
                Some(auth_path.to_string_lossy().to_string()),
                Some(std::time::Duration::from_secs(2)),
            )
            .unwrap();
            let responses_lite = json!(false);

            // 1. Streaming path restores committed output in the emitted response.completed event.
            let prepared1 = provider
                .prepare_native_responses_stream(
                    &json!("Turn 1"),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    resolved_model_for_test("gpt-5.5", false, true),
                    None,
                    None,
                    None,
                    None,
                    Some(&responses_lite),
                    None,
                    &GenerationControls::default(),
                )
                .unwrap();
            let mut emitted_events = Vec::new();
            provider
                .stream_prepared_native_responses(prepared1, |ev| {
                    emitted_events.push(ev);
                    Ok(())
                })
                .unwrap();
            let completed_event = emitted_events.last().unwrap();
            assert_eq!(completed_event["type"], "response.completed");
            assert_eq!(completed_event["response"]["output"], json!(done_items));

            // 2. Follow-up via previous_response_id replays restored items in order.
            let prepared2 = provider
                .prepare_native_responses_stream(
                    &json!([{"type": "function_call_output", "call_id": "call_empty_1", "output": "ok"}]),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some("resp_empty_completed"),
                    resolved_model_for_test("gpt-5.5", false, true),
                    None,
                    None,
                    None,
                    None,
                    Some(&responses_lite),
                    None,
                    &GenerationControls::default(),
                )
                .unwrap();
            provider.create_native_response(prepared2).unwrap();

            // 3. Cross-model replay drops reasoning verified to gpt-5.5 while preserving other items.
            let prepared3 = provider
                .prepare_native_responses_stream(
                    &json!([]),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some("resp_empty_completed"),
                    resolved_model_for_test("gpt-5.4", false, true),
                    None,
                    None,
                    None,
                    None,
                    Some(&responses_lite),
                    None,
                    &GenerationControls::default(),
                )
                .unwrap();
            provider.create_native_response(prepared3).unwrap();

            // 4. Non-streaming create_native_response restores output and derives output_text.
            let prepared4 = provider
                .prepare_native_responses_stream(
                    &json!("Turn 1"),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    resolved_model_for_test("gpt-5.5", false, true),
                    None,
                    None,
                    None,
                    None,
                    Some(&responses_lite),
                    None,
                    &GenerationControls::default(),
                )
                .unwrap();
            let non_streaming = provider.create_native_response(prepared4).unwrap();
            assert_eq!(non_streaming["output"], json!(done_items));
            assert_eq!(non_streaming["output_text"], "Checking now.");

            let seen_bodies = server.join().unwrap();
            std::fs::remove_file(auth_path).unwrap();
            assert_eq!(
                seen_bodies[1]["input"],
                json!([
                    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Turn 1"}]},
                    done_items[0],
                    done_items[1],
                    done_items[2],
                    {"type": "function_call_output", "call_id": "call_empty_1", "output": "ok"}
                ])
            );
            assert_eq!(
                seen_bodies[2]["input"],
                json!([
                    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Turn 1"}]},
                    done_items[1],
                    done_items[2]
                ])
            );
        }
    }

    #[test]
    fn native_responses_emit_and_replay_reasoning_sealed_at_completion() {
        let sealed = json!({
            "type": "reasoning", "id": "rs_1", "encrypted_content": "gAAAA_cipher",
            "summary": [{"type": "summary_text", "text": "Check"}]
        });
        let message = json!({"type":"message", "role":"assistant", "content":[{"type":"output_text", "text":"OK"}]});
        for model in [None, Some("gpt-5.4")] {
            let mut expected = sealed.clone();
            if let Some(model) = model {
                expected["model"] = json!(model);
            }
            let mut item = expected.clone();
            item["encrypted_content"] = Value::Null;
            let events = [
                json!({"type":"response.output_item.done", "output_index":0, "item":item}),
                json!({"type":"response.output_item.done", "output_index":1, "item":message}),
                json!({"type":"response.completed", "response":{"id":"resp_1", "output":[sealed, message]}}),
            ];
            let store = ResponseChainStore::new(RESPONSE_CHAIN_CAPACITY);
            let mut done = BTreeMap::new();
            for event in events {
                let mut block = vec![format!("data: {event}")];
                emit_sse_block(&mut block, &[], &mut |mut event, terminal| {
                    let output = reconcile_native_response_event(&mut event, &mut done)?;
                    assert_eq!(output.is_some(), terminal);
                    if let Some(output) = output {
                        let response = &event["response"];
                        assert_eq!(response["output"], json!([expected, message]));
                        store.commit_for_model(
                            TEST_ACCOUNT_ID,
                            response["id"].as_str().unwrap(),
                            &ReplayInput::default(),
                            output,
                            None,
                            "gpt-5.5",
                            None,
                        )?;
                    }
                    Ok(())
                })
                .unwrap();
            }
            let replay = store
                .replay_input(TEST_ACCOUNT_ID, Some("resp_1"), None, vec![])
                .unwrap();
            assert_eq!(replay.items, [expected, message.clone()]);
            assert_eq!(
                replay.wire_input(model.unwrap_or("gpt-5.5")),
                [sealed.clone(), message.clone()]
            );
        }
    }

    #[test]
    fn native_responses_reject_changed_ciphertext_or_reasoning_id() {
        let sealed =
            json!({"type":"reasoning", "id":"rs_1", "summary":[], "encrypted_content":"cipher_b"});
        for (id, ciphertext) in [("rs_1", Some("cipher_a")), ("rs_2", None)] {
            let item =
                json!({"type":"reasoning", "id":id, "summary":[], "encrypted_content":ciphertext});
            let mut done = BTreeMap::from([(0, item)]);
            let mut event = json!({"type":"response.completed", "response":{"id":"conflict", "output":[sealed]}});
            assert!(matches!(
                reconcile_native_response_event(&mut event, &mut done),
                Err(ProviderError::UpstreamProtocol(_))
            ));
        }
    }

    #[test]
    fn native_responses_still_rejects_partial_non_empty_completed_output() {
        let first = json!({"type": "reasoning", "id": "rs_partial", "summary": []});
        let second = json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hi"}]});
        let events = vec![
            json!({"type": "response.output_item.done", "output_index": 0, "item": first}),
            json!({"type": "response.output_item.done", "output_index": 1, "item": second}),
            json!({"type": "response.completed", "response": {"id": "resp_partial", "output": [first]}}),
        ];
        with_response_events(events, |provider, mut prepared| {
            prepared.request.payload["model"] = json!("gpt-5.5");
            let err = provider.create_native_response(prepared).unwrap_err();
            assert!(
                matches!(err, ProviderError::UpstreamProtocol(ref msg) if msg.contains("response.output disagrees with output_item.done at index 1")),
                "unexpected error: {err:?}"
            );
        });
    }
}

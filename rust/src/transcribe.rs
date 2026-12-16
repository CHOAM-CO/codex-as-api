use axum::extract::multipart::Multipart;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Json, Response};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tokio::process::Command;

use crate::provider::ProviderError;

pub const TRANSCRIPTION_MODEL_ID: &str = "cx/transcribe";
pub const TRANSCRIPTION_MODEL_ALIASES: &[&str] = &[
    TRANSCRIPTION_MODEL_ID,
    "codex/transcribe",
    "transcribe",
    "gpt-transcribe",
    "gpt-4o-transcribe",
    "gpt-4o-mini-transcribe",
    "whisper-1",
];
pub const MAX_AUDIO_BYTES: usize = 25 * 1024 * 1024;
pub const MAX_AUDIO_SECONDS: u32 = 120;
pub const MAX_PCM_BYTES: usize = (MAX_AUDIO_SECONDS as usize) * 24_000 * 2;
pub const MAX_CONCURRENT_TRANSCRIPTIONS: usize = 2;
pub const CONVERSION_TIMEOUT: Duration = Duration::from_secs(15);
pub const UPSTREAM_TIMEOUT: Duration = Duration::from_secs(60);
pub const MAX_TRANSCRIPTION_RESPONSE_BYTES: usize = 1024 * 1024;
pub const MAX_TRANSCRIPTION_TEXT_CHARS: usize = 250_000;

static ACTIVE_TRANSCRIPTIONS: AtomicUsize = AtomicUsize::new(0);

pub fn is_transcribe_model(model: &str) -> bool {
    TRANSCRIPTION_MODEL_ALIASES.contains(&model)
}

pub fn model_value_for_id(id: &str, created: i64) -> Value {
    let id = if id.is_empty() {
        TRANSCRIPTION_MODEL_ID
    } else {
        id
    };
    json!({
        "id": id,
        "object": "model",
        "created": created,
        "owned_by": "openai",
        "display_name": "Codex Transcription",
        "description": "Speech-to-text transcription through the ChatGPT Codex OAuth backend",
        "priority": 1000,
        "visibility": "list",
        "supported_in_api": true,
        "default_reasoning_level": null,
        "supported_reasoning_levels": [],
        "reasoning": {
            "supported_efforts": [],
            "default_effort": null,
        },
        "supports_reasoning": false,
        "multi_agent_reasoning_effort": null,
        "supports_reasoning_summary_parameter": false,
        "default_reasoning_summary": null,
        "comp_hash": null,
        "service_tiers": [],
        "default_service_tier": null,
        "support_verbosity": false,
        "default_verbosity": null,
        "supports_image_detail_original": false,
        "context_window": null,
        "max_context_window": null,
        "auto_compact_token_limit": null,
        "effective_context_window_percent": null,
        "input_modalities": ["audio"],
        "use_responses_lite": false,
        "type": "stt",
        "aliases": TRANSCRIPTION_MODEL_ALIASES
            .iter()
            .filter(|alias| **alias != TRANSCRIPTION_MODEL_ID)
            .collect::<Vec<_>>(),
    })
}

pub fn model_value(created: i64) -> Value {
    model_value_for_id(TRANSCRIPTION_MODEL_ID, created)
}

pub fn wav_from_pcm(pcm: &[u8]) -> Vec<u8> {
    let mut wav = Vec::with_capacity(44 + pcm.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&((36 + pcm.len()) as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&24_000u32.to_le_bytes());
    wav.extend_from_slice(&48_000u32.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    wav.extend_from_slice(pcm);
    wav
}

#[derive(Debug, PartialEq, Eq)]
pub enum ResponseFormat {
    Json,
    Text,
}

#[derive(Debug)]
pub struct ParsedTranscription {
    pub audio: Vec<u8>,
    pub response_format: ResponseFormat,
}

#[derive(Debug)]
pub enum TranscribeError {
    BadRequest(String),
    PayloadTooLarge(String),
    ServiceUnavailable(String),
    GatewayTimeout(String),
    Upstream(ProviderError),
    Internal(String),
}

fn retry_after_is_valid(value: &str) -> bool {
    const HTTP_DATE: &str = "%a, %d %b %Y %H:%M:%S GMT";
    (!value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit()))
        || chrono::NaiveDateTime::parse_from_str(value, HTTP_DATE)
            .is_ok_and(|date| date.format(HTTP_DATE).to_string() == value)
}

impl IntoResponse for TranscribeError {
    fn into_response(self) -> Response {
        let (status, message, error_type, retry_after) = match self {
            Self::BadRequest(message) => (
                StatusCode::BAD_REQUEST,
                message,
                "invalid_request_error",
                None,
            ),
            Self::PayloadTooLarge(message) => (
                StatusCode::PAYLOAD_TOO_LARGE,
                message,
                "invalid_request_error",
                None,
            ),
            Self::ServiceUnavailable(message) => (
                StatusCode::SERVICE_UNAVAILABLE,
                message,
                "server_error",
                None,
            ),
            Self::GatewayTimeout(message) => {
                (StatusCode::GATEWAY_TIMEOUT, message, "server_error", None)
            }
            Self::Internal(message) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                message,
                "server_error",
                None,
            ),
            Self::Upstream(error) => match error {
                ProviderError::Auth(_) => (
                    StatusCode::UNAUTHORIZED,
                    "ChatGPT OAuth credentials are unavailable; use the native login API"
                        .to_string(),
                    "authentication_error",
                    None,
                ),
                ProviderError::InvalidRequest(message) => (
                    StatusCode::BAD_REQUEST,
                    message,
                    "invalid_request_error",
                    None,
                ),
                ProviderError::UpstreamHttp {
                    status,
                    retry_after,
                    ..
                } => {
                    let retry_after = retry_after.and_then(|header| {
                        let value = header.to_str().ok()?.to_string();
                        retry_after_is_valid(&value).then_some(value)
                    });
                    let (status, message) = if status == 429 || status == 503 {
                        (
                            StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY),
                            "Codex transcription failed".to_string(),
                        )
                    } else if status == 401 {
                        (
                            StatusCode::UNAUTHORIZED,
                            "Codex transcription failed".to_string(),
                        )
                    } else if status == 504 {
                        (
                            StatusCode::GATEWAY_TIMEOUT,
                            "Codex transcription timed out".to_string(),
                        )
                    } else {
                        (
                            StatusCode::BAD_GATEWAY,
                            "Codex transcription failed".to_string(),
                        )
                    };
                    (status, message, "upstream_error", retry_after)
                }
                ProviderError::UpstreamTransport(_) => (
                    StatusCode::BAD_GATEWAY,
                    "Codex transcription failed".to_string(),
                    "upstream_error",
                    None,
                ),
                ProviderError::UpstreamProtocol(_) => (
                    StatusCode::BAD_GATEWAY,
                    "Invalid transcription response".to_string(),
                    "upstream_protocol_error",
                    None,
                ),
                _ => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Transcription failed".to_string(),
                    "server_error",
                    None,
                ),
            },
        };
        let mut body = json!({"error": {
            "message": message,
            "type": error_type,
            "code": error_type,
        }});
        if let Some(value) = retry_after.as_deref() {
            body["error"]["retry_after"] = json!(value);
        }
        let mut response = (status, Json(body)).into_response();
        if let Some(value) = retry_after {
            if let Ok(header_value) = HeaderValue::from_str(&value) {
                response
                    .headers_mut()
                    .insert(header::RETRY_AFTER, header_value);
            }
        }
        response
    }
}

pub async fn parse_form(mut multipart: Multipart) -> Result<ParsedTranscription, TranscribeError> {
    let mut seen = HashSet::new();
    let mut audio: Option<Vec<u8>> = None;
    let mut response_format: Option<String> = None;

    while let Some(mut field) = multipart.next_field().await.map_err(|_| {
        TranscribeError::BadRequest("Unsupported or duplicate form field".to_string())
    })? {
        let name = field.name().unwrap_or("").to_string();
        let allowed = matches!(
            name.as_str(),
            "file" | "model" | "response_format" | "language" | "prompt" | "temperature"
        );
        if !allowed || !seen.insert(name.clone()) {
            return Err(TranscribeError::BadRequest(
                "Unsupported or duplicate form field".to_string(),
            ));
        }
        if name == "file" {
            let mut data = Vec::new();
            while let Some(chunk) = field.chunk().await.map_err(|_| {
                TranscribeError::BadRequest("Unsupported or duplicate form field".to_string())
            })? {
                if data.len().saturating_add(chunk.len()) > MAX_AUDIO_BYTES {
                    return Err(TranscribeError::PayloadTooLarge(
                        "Audio exceeds 25 MiB".to_string(),
                    ));
                }
                data.extend_from_slice(&chunk);
            }
            if data.is_empty() {
                return Err(TranscribeError::BadRequest(
                    "A non-empty audio file is required".to_string(),
                ));
            }
            audio = Some(data);
        } else {
            let text = field.text().await.map_err(|_| {
                TranscribeError::BadRequest("Unsupported or duplicate form field".to_string())
            })?;
            match name.as_str() {
                "model" => {
                    if !text.is_empty() && !is_transcribe_model(&text) {
                        return Err(TranscribeError::BadRequest(
                            "model is not supported by Codex transcription".to_string(),
                        ));
                    }
                }
                "response_format" => response_format = Some(text),
                "language" | "prompt" | "temperature" => {
                    if !text.is_empty() {
                        return Err(TranscribeError::BadRequest(format!(
                            "{name} is not supported by Codex transcription"
                        )));
                    }
                }
                _ => {
                    return Err(TranscribeError::BadRequest(
                        "Unsupported or duplicate form field".to_string(),
                    ));
                }
            }
        }
    }

    let audio = audio.ok_or_else(|| {
        TranscribeError::BadRequest("A non-empty audio file is required".to_string())
    })?;
    let response_format = match response_format.as_deref() {
        None | Some("json") => ResponseFormat::Json,
        Some("text") => ResponseFormat::Text,
        Some(_) => {
            return Err(TranscribeError::BadRequest(
                "Only json and text response formats are supported".to_string(),
            ));
        }
    };
    Ok(ParsedTranscription {
        audio,
        response_format,
    })
}

pub struct TranscriptionSlot;

impl Drop for TranscriptionSlot {
    fn drop(&mut self) {
        ACTIVE_TRANSCRIPTIONS.fetch_sub(1, Ordering::AcqRel);
    }
}

pub fn acquire_slot() -> Result<TranscriptionSlot, TranscribeError> {
    ACTIVE_TRANSCRIPTIONS
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
            (current < MAX_CONCURRENT_TRANSCRIPTIONS).then_some(current + 1)
        })
        .map(|_| TranscriptionSlot)
        .map_err(|_| {
            TranscribeError::ServiceUnavailable("Transcription capacity reached".to_string())
        })
}

pub(crate) fn find_ffmpeg() -> Option<PathBuf> {
    if let Ok(value) = std::env::var("CODEX_AS_API_FFMPEG") {
        let trimmed = value.trim();
        if !trimmed.is_empty() {
            let candidate = PathBuf::from(trimmed);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            let candidate = dir.join(if cfg!(windows) {
                "ffmpeg.exe"
            } else {
                "ffmpeg"
            });
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    for candidate in [
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/usr/bin/ffmpeg",
        "/bin/ffmpeg",
    ] {
        let path = PathBuf::from(candidate);
        if path.is_file() {
            return Some(path);
        }
    }
    None
}

struct TempAudio {
    dir: PathBuf,
    input: PathBuf,
}

impl TempAudio {
    fn new(audio: &[u8]) -> Result<Self, TranscribeError> {
        let dir =
            std::env::temp_dir().join(format!("codex-as-api-transcribe-{}", uuid::Uuid::new_v4()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            std::fs::DirBuilder::new()
                .mode(0o700)
                .create(&dir)
                .map_err(|_| TranscribeError::Internal("Transcription failed".to_string()))?;
        }
        #[cfg(not(unix))]
        {
            std::fs::create_dir(&dir)
                .map_err(|_| TranscribeError::Internal("Transcription failed".to_string()))?;
        }
        let input = dir.join("input");
        if std::fs::write(&input, audio).is_err() {
            let _ = std::fs::remove_dir_all(&dir);
            return Err(TranscribeError::Internal(
                "Transcription failed".to_string(),
            ));
        }
        Ok(Self { dir, input })
    }
}

impl Drop for TempAudio {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

pub async fn convert_to_wav(audio: Vec<u8>) -> Result<Vec<u8>, TranscribeError> {
    let ffmpeg = find_ffmpeg().ok_or_else(|| {
        TranscribeError::ServiceUnavailable("ffmpeg is required for transcription".to_string())
    })?;
    let temp = tokio::task::spawn_blocking(move || TempAudio::new(&audio))
        .await
        .map_err(|_| TranscribeError::Internal("Transcription failed".to_string()))??;
    let mut command = Command::new(&ffmpeg);
    command
        .arg("-nostdin")
        .arg("-hide_banner")
        .arg("-loglevel")
        .arg("error")
        .arg("-threads")
        .arg("1")
        .arg("-protocol_whitelist")
        .arg("file,pipe")
        .arg("-format_whitelist")
        .arg("wav,mp3,mov,matroska,webm,ogg,flac,aac")
        .arg("-i")
        .arg(&temp.input)
        .arg("-map")
        .arg("0:a:0")
        .arg("-vn")
        .arg("-t")
        .arg("120.01")
        .arg("-threads")
        .arg("1")
        .arg("-ac")
        .arg("1")
        .arg("-ar")
        .arg("24000")
        .arg("-c:a")
        .arg("pcm_s16le")
        .arg("-f")
        .arg("s16le")
        .arg("pipe:1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let output = match tokio::time::timeout(CONVERSION_TIMEOUT, command.output()).await {
        Ok(Ok(output)) => output,
        Ok(Err(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(TranscribeError::ServiceUnavailable(
                "ffmpeg is required for transcription".to_string(),
            ));
        }
        Ok(Err(_)) => {
            return Err(TranscribeError::Internal(
                "Transcription failed".to_string(),
            ));
        }
        Err(_) => {
            return Err(TranscribeError::GatewayTimeout(
                "Audio conversion timed out".to_string(),
            ));
        }
    };
    drop(temp);
    if !output.status.success() || output.stdout.is_empty() || output.stdout.len() % 2 != 0 {
        return Err(TranscribeError::BadRequest(
            "Invalid or unsupported audio".to_string(),
        ));
    }
    if output.stdout.len() > MAX_PCM_BYTES {
        return Err(TranscribeError::BadRequest(
            "Audio duration exceeds 120 seconds".to_string(),
        ));
    }
    Ok(wav_from_pcm(&output.stdout))
}

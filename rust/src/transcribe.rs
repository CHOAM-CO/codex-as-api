use axum::http::{HeaderMap, HeaderName};
use std::collections::HashSet;

pub const MAX_AUDIO_FILE_BYTES: usize = 50 * 1024 * 1024;
pub const TRANSCRIPTION_MULTIPART_OVERHEAD_BYTES: usize = 64 * 1024;
pub const TRANSCRIPTION_REQUEST_BODY_LIMIT_BYTES: usize =
    MAX_AUDIO_FILE_BYTES + TRANSCRIPTION_MULTIPART_OVERHEAD_BYTES;

const UNSUPPORTED_AUDIO_FORMAT_MESSAGE: &str =
    "unsupported audio format; supported formats are wav, mp3, m4a, webm, and ogg";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscriptionResponseFormat {
    Json,
    Text,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptionRequest {
    pub audio_bytes: Vec<u8>,
    pub canonical_mime: &'static str,
    pub extension: &'static str,
    pub model: Option<String>,
    pub response_format: TranscriptionResponseFormat,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TranscriptionInputError {
    UnsupportedMediaType(String),
    PayloadTooLarge(String),
    InvalidRequest(String),
}

pub fn validate_multipart_content_type(
    headers: &HeaderMap,
) -> Result<String, TranscriptionInputError> {
    let mut values = headers.get_all(axum::http::header::CONTENT_TYPE).iter();
    let Some(first) = values.next() else {
        return Err(TranscriptionInputError::UnsupportedMediaType(
            "request Content-Type must be multipart/form-data".to_string(),
        ));
    };
    if values.next().is_some() {
        return Err(TranscriptionInputError::InvalidRequest(
            "request must not contain multiple Content-Type headers".to_string(),
        ));
    }
    let Ok(raw) = first.to_str() else {
        return Err(TranscriptionInputError::UnsupportedMediaType(
            "request Content-Type must be multipart/form-data".to_string(),
        ));
    };
    parse_multipart_boundary(raw)
}

fn parse_multipart_boundary(content_type: &str) -> Result<String, TranscriptionInputError> {
    let (media_type, rest) = match content_type.split_once(';') {
        Some((media, params)) => (media.trim_matches([' ', '\t']), Some(params)),
        None => (content_type.trim_matches([' ', '\t']), None),
    };
    if !media_type.eq_ignore_ascii_case("multipart/form-data") {
        return Err(TranscriptionInputError::UnsupportedMediaType(
            "request Content-Type must be multipart/form-data".to_string(),
        ));
    }
    let Some(rest) = rest else {
        return Err(TranscriptionInputError::InvalidRequest(
            "multipart/form-data Content-Type requires a boundary parameter".to_string(),
        ));
    };
    let params = parse_header_params(rest).map_err(|()| {
        TranscriptionInputError::InvalidRequest(
            "invalid multipart/form-data Content-Type parameters".to_string(),
        )
    })?;
    let mut boundary: Option<String> = None;
    for (name, value) in params {
        if name.eq_ignore_ascii_case("boundary") {
            if boundary.is_some() {
                return Err(TranscriptionInputError::InvalidRequest(
                    "multipart/form-data Content-Type must not specify multiple boundary parameters"
                        .to_string(),
                ));
            }
            boundary = Some(value);
        }
    }
    let Some(boundary) = boundary else {
        return Err(TranscriptionInputError::InvalidRequest(
            "multipart/form-data Content-Type requires a boundary parameter".to_string(),
        ));
    };
    if !is_valid_boundary(&boundary) {
        return Err(TranscriptionInputError::InvalidRequest(
            "invalid multipart/form-data boundary".to_string(),
        ));
    }
    Ok(boundary)
}

fn is_valid_boundary(boundary: &str) -> bool {
    (1..=70).contains(&boundary.len()) && boundary.bytes().all(|byte| (0x21..=0x7e).contains(&byte))
}

fn is_http_token(value: &str) -> bool {
    !value.is_empty() && HeaderName::from_bytes(value.as_bytes()).is_ok()
}

fn parse_header_params(mut input: &str) -> Result<Vec<(String, String)>, ()> {
    let mut params = Vec::new();
    loop {
        input = input.trim_start_matches([' ', '\t']);
        if input.is_empty() {
            return Err(());
        }
        let eq_pos = input.find('=').ok_or(())?;
        let name = input[..eq_pos].trim_end_matches([' ', '\t']);
        if !is_http_token(name) {
            return Err(());
        }
        let after_eq = input[eq_pos + 1..].trim_start_matches([' ', '\t']);
        if let Some(after_quote) = after_eq.strip_prefix('"') {
            let mut value = String::new();
            let mut chars = after_quote.char_indices();
            let mut end_offset = None;
            while let Some((idx, ch)) = chars.next() {
                match ch {
                    '"' => {
                        end_offset = Some(idx + 1);
                        break;
                    }
                    '\\' => {
                        let (_, escaped) = chars.next().ok_or(())?;
                        if escaped == '\r' || escaped == '\n' || escaped == '\0' {
                            return Err(());
                        }
                        value.push(escaped);
                    }
                    ch if ch == '\r' || ch == '\n' || (ch.is_control() && ch != '\t') => {
                        return Err(());
                    }
                    ch => value.push(ch),
                }
            }
            let end_offset = end_offset.ok_or(())?;
            let remainder = after_quote[end_offset..].trim_start_matches([' ', '\t']);
            params.push((name.to_ascii_lowercase(), value));
            if remainder.is_empty() {
                break;
            }
            input = remainder.strip_prefix(';').ok_or(())?;
        } else {
            let (raw_val, next) = match after_eq.split_once(';') {
                Some((val, rest)) => (val, Some(rest)),
                None => (after_eq, None),
            };
            let value = raw_val.trim_end_matches([' ', '\t']);
            if value.is_empty()
                || value
                    .bytes()
                    .any(|b| b <= 0x20 || b == 0x7f || matches!(b, b'"' | b';'))
            {
                return Err(());
            }
            params.push((name.to_ascii_lowercase(), value.to_string()));
            match next {
                Some(rest) => input = rest,
                None => break,
            }
        }
    }
    Ok(params)
}

#[cfg(test)]
pub fn parse_transcription_multipart(
    headers: &HeaderMap,
    body: &[u8],
) -> Result<TranscriptionRequest, TranscriptionInputError> {
    let boundary = validate_multipart_content_type(headers)?;
    parse_transcription_multipart_with_boundary(&boundary, body)
}

pub fn parse_transcription_multipart_with_boundary(
    boundary: &str,
    body: &[u8],
) -> Result<TranscriptionRequest, TranscriptionInputError> {
    let mut opening = Vec::with_capacity(boundary.len() + 4);
    opening.extend_from_slice(b"--");
    opening.extend_from_slice(boundary.as_bytes());
    opening.extend_from_slice(b"\r\n");

    if !body.starts_with(&opening) {
        return Err(TranscriptionInputError::InvalidRequest(
            "malformed multipart/form-data body".to_string(),
        ));
    }

    let mut dash_boundary = Vec::with_capacity(boundary.len() + 2);
    dash_boundary.extend_from_slice(b"--");
    dash_boundary.extend_from_slice(boundary.as_bytes());

    let mut delimiter = Vec::with_capacity(boundary.len() + 4);
    delimiter.extend_from_slice(b"\r\n--");
    delimiter.extend_from_slice(boundary.as_bytes());

    let mut cursor = opening.len();
    let mut seen_names: HashSet<String> = HashSet::new();
    let mut file_part: Option<(Vec<u8>, &'static str, &'static str)> = None;
    let mut model: Option<String> = None;
    let mut response_format = TranscriptionResponseFormat::Json;

    loop {
        let (disposition_raw, content_type_raw, headers_end) =
            parse_part_headers(body, cursor, &dash_boundary)?;
        cursor = headers_end;

        let (field_name, filename) = parse_content_disposition(&disposition_raw)?;
        if !seen_names.insert(field_name.clone()) {
            return Err(TranscriptionInputError::InvalidRequest(
                "duplicate multipart/form-data field name".to_string(),
            ));
        }

        let (part_body, next_cursor, has_more) = find_part_boundary(body, cursor, &delimiter)?;
        cursor = next_cursor;

        match field_name.as_str() {
            "file" => {
                if part_body.is_empty() {
                    return Err(TranscriptionInputError::InvalidRequest(
                        "audio file must not be empty".to_string(),
                    ));
                }
                if part_body.len() > MAX_AUDIO_FILE_BYTES {
                    return Err(TranscriptionInputError::PayloadTooLarge(
                        "audio file exceeds 50 MiB".to_string(),
                    ));
                }
                let (canonical_mime, extension) =
                    resolve_audio_format(filename.as_deref(), content_type_raw.as_deref())?;
                file_part = Some((part_body.to_vec(), canonical_mime, extension));
            }
            "model" => {
                validate_non_file_part("model", filename.as_deref(), content_type_raw.as_deref())?;
                let text = std::str::from_utf8(part_body).map_err(|_| {
                    TranscriptionInputError::InvalidRequest(
                        "model must contain valid UTF-8".to_string(),
                    )
                })?;
                if text.is_empty() || text != text.trim() {
                    return Err(TranscriptionInputError::InvalidRequest(
                        "model must be a non-empty string without surrounding whitespace"
                            .to_string(),
                    ));
                }
                if !matches!(
                    text,
                    "gpt-4o-transcribe" | "gpt-4o-mini-transcribe" | "whisper-1"
                ) {
                    return Err(TranscriptionInputError::InvalidRequest(
                        "unsupported transcription model; supported models are gpt-4o-transcribe, gpt-4o-mini-transcribe, and whisper-1"
                            .to_string(),
                    ));
                }
                model = Some(text.to_string());
            }
            "response_format" => {
                validate_non_file_part(
                    "response_format",
                    filename.as_deref(),
                    content_type_raw.as_deref(),
                )?;
                let text = std::str::from_utf8(part_body).map_err(|_| {
                    TranscriptionInputError::InvalidRequest(
                        "response_format must contain valid UTF-8".to_string(),
                    )
                })?;
                response_format = match text {
                    "json" => TranscriptionResponseFormat::Json,
                    "text" => TranscriptionResponseFormat::Text,
                    _ => {
                        return Err(TranscriptionInputError::InvalidRequest(
                            "unsupported transcription response_format; supported formats are json and text"
                                .to_string(),
                        ));
                    }
                };
            }
            other => {
                let message = if other.len() <= 64
                    && other.bytes().all(|byte| (0x21..=0x7e).contains(&byte))
                {
                    format!("unsupported transcription field {other:?}")
                } else {
                    "unsupported transcription field".to_string()
                };
                return Err(TranscriptionInputError::InvalidRequest(message));
            }
        }

        if !has_more {
            break;
        }
    }

    let Some((audio_bytes, canonical_mime, extension)) = file_part else {
        return Err(TranscriptionInputError::InvalidRequest(
            "missing required multipart field \"file\"".to_string(),
        ));
    };

    Ok(TranscriptionRequest {
        audio_bytes,
        canonical_mime,
        extension,
        model,
        response_format,
    })
}

fn parse_part_headers(
    body: &[u8],
    mut cursor: usize,
    dash_boundary: &[u8],
) -> Result<(String, Option<String>, usize), TranscriptionInputError> {
    let mut disposition: Option<String> = None;
    let mut content_type: Option<String> = None;
    let mut saw_header = false;

    loop {
        let Some(rel_crlf) = find_crlf(&body[cursor..]) else {
            return Err(TranscriptionInputError::InvalidRequest(
                "malformed multipart/form-data part headers".to_string(),
            ));
        };
        let line = &body[cursor..cursor + rel_crlf];
        cursor += rel_crlf + 2;

        if line.is_empty() {
            if !saw_header {
                return Err(TranscriptionInputError::InvalidRequest(
                    "multipart/form-data part is missing headers".to_string(),
                ));
            }
            break;
        }

        saw_header = true;
        if line == dash_boundary
            || (line.starts_with(dash_boundary) && &line[dash_boundary.len()..] == b"--")
        {
            return Err(TranscriptionInputError::InvalidRequest(
                "malformed multipart/form-data part headers".to_string(),
            ));
        }
        if matches!(line.first(), Some(b' ' | b'\t'))
            || line.iter().any(|&b| b == b'\r' || b == b'\n')
        {
            return Err(TranscriptionInputError::InvalidRequest(
                "malformed multipart/form-data part header line".to_string(),
            ));
        }

        let Some(colon_pos) = line.iter().position(|&b| b == b':') else {
            return Err(TranscriptionInputError::InvalidRequest(
                "malformed multipart/form-data part header".to_string(),
            ));
        };
        let raw_name = &line[..colon_pos];
        if HeaderName::from_bytes(raw_name).is_err() {
            return Err(TranscriptionInputError::InvalidRequest(
                "invalid multipart/form-data part header name".to_string(),
            ));
        }
        let raw_value = std::str::from_utf8(&line[colon_pos + 1..]).map_err(|_| {
            TranscriptionInputError::InvalidRequest(
                "multipart/form-data part header must be valid UTF-8".to_string(),
            )
        })?;
        let value = raw_value.trim_matches([' ', '\t']);
        if value.bytes().any(|b| (b < 0x20 && b != b'\t') || b == 0x7f) {
            return Err(TranscriptionInputError::InvalidRequest(
                "multipart/form-data part header contains control characters".to_string(),
            ));
        }

        if raw_name.eq_ignore_ascii_case(b"content-disposition") {
            if disposition.is_some() {
                return Err(TranscriptionInputError::InvalidRequest(
                    "duplicate Content-Disposition header in multipart part".to_string(),
                ));
            }
            disposition = Some(value.to_string());
        } else if raw_name.eq_ignore_ascii_case(b"content-type") {
            if content_type.is_some() {
                return Err(TranscriptionInputError::InvalidRequest(
                    "duplicate Content-Type header in multipart part".to_string(),
                ));
            }
            content_type = Some(value.to_string());
        } else if raw_name.eq_ignore_ascii_case(b"content-transfer-encoding")
            && !matches!(
                value.to_ascii_lowercase().as_str(),
                "binary" | "8bit" | "7bit"
            )
        {
            return Err(TranscriptionInputError::InvalidRequest(
                "unsupported Content-Transfer-Encoding in multipart part".to_string(),
            ));
        }
    }

    let Some(disposition) = disposition else {
        return Err(TranscriptionInputError::InvalidRequest(
            "multipart/form-data part requires Content-Disposition".to_string(),
        ));
    };
    Ok((disposition, content_type, cursor))
}

fn parse_content_disposition(
    disposition: &str,
) -> Result<(String, Option<String>), TranscriptionInputError> {
    let (kind, rest) = match disposition.split_once(';') {
        Some((kind, rest)) => (kind.trim_matches([' ', '\t']), rest),
        None => {
            return Err(TranscriptionInputError::InvalidRequest(
                "Content-Disposition must be form-data with a name parameter".to_string(),
            ));
        }
    };
    if !kind.eq_ignore_ascii_case("form-data") {
        return Err(TranscriptionInputError::InvalidRequest(
            "Content-Disposition must be form-data".to_string(),
        ));
    }
    let params = parse_header_params(rest).map_err(|()| {
        TranscriptionInputError::InvalidRequest(
            "invalid Content-Disposition parameters".to_string(),
        )
    })?;

    let mut name: Option<String> = None;
    let mut filename: Option<String> = None;
    for (param_name, param_value) in params {
        match param_name.as_str() {
            "name" => {
                if name.is_some() || param_value.is_empty() {
                    return Err(TranscriptionInputError::InvalidRequest(
                        "Content-Disposition requires a single non-empty name parameter"
                            .to_string(),
                    ));
                }
                name = Some(param_value);
            }
            "filename" => {
                if filename.is_some() {
                    return Err(TranscriptionInputError::InvalidRequest(
                        "Content-Disposition must not specify duplicate filename parameters"
                            .to_string(),
                    ));
                }
                filename = Some(param_value);
            }
            _ => {}
        }
    }

    let Some(name) = name else {
        return Err(TranscriptionInputError::InvalidRequest(
            "Content-Disposition requires a name parameter".to_string(),
        ));
    };
    Ok((name, filename))
}

fn validate_non_file_part(
    field_name: &str,
    filename: Option<&str>,
    content_type: Option<&str>,
) -> Result<(), TranscriptionInputError> {
    if filename.is_some() {
        return Err(TranscriptionInputError::InvalidRequest(format!(
            "{field_name} must not be uploaded as a file part"
        )));
    }
    if let Some(raw_ct) = content_type {
        let base = raw_ct
            .split(';')
            .next()
            .unwrap_or("")
            .trim_matches([' ', '\t']);
        if !base.eq_ignore_ascii_case("text/plain") {
            return Err(TranscriptionInputError::InvalidRequest(format!(
                "{field_name} part Content-Type must be text/plain when specified"
            )));
        }
    }
    Ok(())
}

fn resolve_audio_format(
    filename: Option<&str>,
    content_type: Option<&str>,
) -> Result<(&'static str, &'static str), TranscriptionInputError> {
    let ext_format = match filename {
        None | Some("") => None,
        Some(raw_filename) => {
            let basename = raw_filename
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or(raw_filename);
            match basename.rfind('.') {
                None => None,
                Some(dot) => {
                    let ext = basename[dot + 1..].to_ascii_lowercase();
                    Some(match ext.as_str() {
                        "wav" => ("audio/wav", "wav"),
                        "mp3" => ("audio/mpeg", "mp3"),
                        "m4a" => ("audio/mp4", "m4a"),
                        "webm" => ("audio/webm", "webm"),
                        "ogg" => ("audio/ogg", "ogg"),
                        _ => {
                            return Err(TranscriptionInputError::InvalidRequest(
                                UNSUPPORTED_AUDIO_FORMAT_MESSAGE.to_string(),
                            ));
                        }
                    })
                }
            }
        }
    };

    let mime_format = match content_type {
        None => None,
        Some(raw_ct) => {
            let media_type = raw_ct
                .split(';')
                .next()
                .unwrap_or("")
                .trim_matches([' ', '\t'])
                .to_ascii_lowercase();
            match media_type.as_str() {
                "application/octet-stream" => None,
                "audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave" => {
                    Some(("audio/wav", "wav"))
                }
                "audio/mpeg" | "audio/mp3" => Some(("audio/mpeg", "mp3")),
                "audio/mp4" | "audio/m4a" | "audio/x-m4a" => Some(("audio/mp4", "m4a")),
                "audio/webm" | "video/webm" => Some(("audio/webm", "webm")),
                "audio/ogg" | "application/ogg" => Some(("audio/ogg", "ogg")),
                _ => {
                    return Err(TranscriptionInputError::InvalidRequest(
                        UNSUPPORTED_AUDIO_FORMAT_MESSAGE.to_string(),
                    ));
                }
            }
        }
    };

    match (ext_format, mime_format) {
        (Some(ext_fmt), Some(mime_fmt)) => {
            if ext_fmt != mime_fmt {
                Err(TranscriptionInputError::InvalidRequest(format!(
                    "audio filename extension .{} does not match part Content-Type",
                    ext_fmt.1
                )))
            } else {
                Ok(ext_fmt)
            }
        }
        (Some(fmt), None) | (None, Some(fmt)) => Ok(fmt),
        (None, None) => Err(TranscriptionInputError::InvalidRequest(
            UNSUPPORTED_AUDIO_FORMAT_MESSAGE.to_string(),
        )),
    }
}

fn find_crlf(haystack: &[u8]) -> Option<usize> {
    let mut offset = 0;
    while offset < haystack.len() {
        let rel = haystack[offset..].iter().position(|&b| b == b'\r')?;
        let pos = offset + rel;
        if haystack.get(pos + 1) == Some(&b'\n') {
            return Some(pos);
        }
        offset = pos + 1;
    }
    None
}

fn find_part_boundary<'a>(
    body: &'a [u8],
    part_start: usize,
    delimiter: &[u8],
) -> Result<(&'a [u8], usize, bool), TranscriptionInputError> {
    let mut search_from = part_start;
    while search_from + delimiter.len() <= body.len() {
        let Some(rel) = body[search_from..].iter().position(|&b| b == b'\r') else {
            break;
        };
        let pos = search_from + rel;
        if pos + delimiter.len() > body.len() {
            break;
        }
        if body[pos..].starts_with(delimiter) {
            let after = &body[pos + delimiter.len()..];
            if after.starts_with(b"\r\n") {
                return Ok((&body[part_start..pos], pos + delimiter.len() + 2, true));
            }
            if let Some(tail) = after.strip_prefix(b"--") {
                if tail.is_empty() || tail == b"\r\n" {
                    return Ok((&body[part_start..pos], body.len(), false));
                }
                return Err(TranscriptionInputError::InvalidRequest(
                    "malformed multipart/form-data closing boundary".to_string(),
                ));
            }
        }
        search_from = pos + 1;
    }
    Err(TranscriptionInputError::InvalidRequest(
        "malformed multipart/form-data body: missing closing boundary".to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    fn headers_with_ct(ct: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            axum::http::header::CONTENT_TYPE,
            HeaderValue::from_str(ct).unwrap(),
        );
        headers
    }

    type TestMultipartPart<'a> = (&'a str, Option<&'a str>, Option<&'a str>, &'a [u8]);

    fn build_multipart(boundary: &str, parts: &[TestMultipartPart<'_>]) -> Vec<u8> {
        let mut out = Vec::new();
        for (name, filename, ct, data) in parts {
            out.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
            match filename {
                Some(fname) => out.extend_from_slice(
                    format!(
                        "Content-Disposition: form-data; name=\"{name}\"; filename=\"{fname}\"\r\n"
                    )
                    .as_bytes(),
                ),
                None => out.extend_from_slice(
                    format!("Content-Disposition: form-data; name=\"{name}\"\r\n").as_bytes(),
                ),
            }
            if let Some(ct) = ct {
                out.extend_from_slice(format!("Content-Type: {ct}\r\n").as_bytes());
            }
            out.extend_from_slice(b"\r\n");
            out.extend_from_slice(data);
            out.extend_from_slice(b"\r\n");
        }
        out.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        out
    }

    #[test]
    fn content_type_validation_enforces_415_and_400_boundary_rules() {
        let empty = HeaderMap::new();
        assert_eq!(
            validate_multipart_content_type(&empty),
            Err(TranscriptionInputError::UnsupportedMediaType(
                "request Content-Type must be multipart/form-data".to_string()
            ))
        );
        for non_multipart in ["application/json", "audio/wav", "text/plain; boundary=abc"] {
            assert!(matches!(
                validate_multipart_content_type(&headers_with_ct(non_multipart)),
                Err(TranscriptionInputError::UnsupportedMediaType(_))
            ));
        }
        for bad_boundary in [
            "multipart/form-data",
            "multipart/form-data; boundary=",
            "multipart/form-data; boundary=\"\"",
            "multipart/form-data; boundary=\"has space\"",
            "multipart/form-data; boundary=a; boundary=b",
            &format!("multipart/form-data; boundary={}", "a".repeat(71)),
        ] {
            assert!(
                matches!(
                    validate_multipart_content_type(&headers_with_ct(bad_boundary)),
                    Err(TranscriptionInputError::InvalidRequest(_))
                ),
                "{bad_boundary}"
            );
        }
        assert_eq!(
            validate_multipart_content_type(&headers_with_ct(
                "Multipart/Form-Data; charset=utf-8; boundary=\"----CodexBoundary_1\""
            ))
            .unwrap(),
            "----CodexBoundary_1"
        );
    }

    #[test]
    fn all_five_official_formats_and_mime_aliases_resolve_canonically() {
        let cases = [
            (Some("clip.WAV"), Some("audio/x-wav"), ("audio/wav", "wav")),
            (Some("clip.wav"), Some("audio/wave"), ("audio/wav", "wav")),
            (
                Some("clip.wav"),
                Some("audio/vnd.wave"),
                ("audio/wav", "wav"),
            ),
            (Some("clip.MP3"), Some("audio/mp3"), ("audio/mpeg", "mp3")),
            (Some("clip.mp3"), None, ("audio/mpeg", "mp3")),
            (Some("clip.m4a"), Some("audio/x-m4a"), ("audio/mp4", "m4a")),
            (Some("clip.M4A"), Some("audio/m4a"), ("audio/mp4", "m4a")),
            (
                Some("blob"),
                Some("audio/webm; codecs=opus"),
                ("audio/webm", "webm"),
            ),
            (
                Some("clip.webm"),
                Some("video/webm"),
                ("audio/webm", "webm"),
            ),
            (
                None,
                Some("application/ogg; codecs=opus"),
                ("audio/ogg", "ogg"),
            ),
            (
                Some("clip.ogg"),
                Some("application/octet-stream"),
                ("audio/ogg", "ogg"),
            ),
        ];
        let payload = b"\x00\xff\r\n--not-boundary\r\nRIFF\x00binary";
        for (filename, ct, expected) in cases {
            let body = build_multipart("bnd-123", &[("file", filename, ct, payload)]);
            let parsed = parse_transcription_multipart(
                &headers_with_ct("multipart/form-data; boundary=bnd-123"),
                &body,
            )
            .unwrap();
            assert_eq!((parsed.canonical_mime, parsed.extension), expected);
            assert_eq!(parsed.audio_bytes, payload);
            assert_eq!(parsed.response_format, TranscriptionResponseFormat::Json);
            assert_eq!(parsed.model, None);
        }
    }

    #[test]
    fn rejects_mismatched_or_unsupported_formats_and_missing_or_empty_file() {
        let hdrs = headers_with_ct("multipart/form-data; boundary=bnd");
        let mismatch = build_multipart(
            "bnd",
            &[("file", Some("clip.wav"), Some("audio/mpeg"), b"123")],
        );
        assert!(matches!(
            parse_transcription_multipart(&hdrs, &mismatch),
            Err(TranscriptionInputError::InvalidRequest(_))
        ));

        for (fname, ct) in [
            (Some("clip.flac"), Some("audio/flac")),
            (Some("clip.aac"), Some("audio/aac")),
            (Some("clip.flac"), None),
            (Some("clip.flac"), Some("application/octet-stream")),
            (None, Some("audio/flac")),
            (None, None),
            (Some("blob"), Some("application/octet-stream")),
        ] {
            let body = build_multipart("bnd", &[("file", fname, ct, b"123")]);
            assert!(
                matches!(
                    parse_transcription_multipart(&hdrs, &body),
                    Err(TranscriptionInputError::InvalidRequest(_))
                ),
                "{fname:?} / {ct:?}"
            );
        }

        let empty_file =
            build_multipart("bnd", &[("file", Some("clip.wav"), Some("audio/wav"), b"")]);
        assert_eq!(
            parse_transcription_multipart(&hdrs, &empty_file),
            Err(TranscriptionInputError::InvalidRequest(
                "audio file must not be empty".to_string()
            ))
        );

        let missing_file = build_multipart("bnd", &[("model", None, None, b"whisper-1")]);
        assert!(matches!(
            parse_transcription_multipart(&hdrs, &missing_file),
            Err(TranscriptionInputError::InvalidRequest(_))
        ));
    }

    #[test]
    fn enforces_model_allowlist_response_format_non_file_and_unknown_field_rejection() {
        let hdrs = headers_with_ct("multipart/form-data; boundary=bnd");
        for allowed_model in ["gpt-4o-transcribe", "gpt-4o-mini-transcribe", "whisper-1"] {
            let body = build_multipart(
                "bnd",
                &[
                    ("file", Some("a.wav"), Some("audio/wav"), b"abc"),
                    ("model", None, None, allowed_model.as_bytes()),
                    ("response_format", None, None, b"text"),
                ],
            );
            let parsed = parse_transcription_multipart(&hdrs, &body).unwrap();
            assert_eq!(parsed.model.as_deref(), Some(allowed_model));
            assert_eq!(parsed.response_format, TranscriptionResponseFormat::Text);
        }

        for rejected_model in [
            "gpt-4o-transcribe-diarize",
            "gpt-4o",
            " whisper-1",
            "whisper-1 ",
            "",
        ] {
            let body = build_multipart(
                "bnd",
                &[
                    ("file", Some("a.wav"), Some("audio/wav"), b"abc"),
                    ("model", None, None, rejected_model.as_bytes()),
                ],
            );
            assert!(
                matches!(
                    parse_transcription_multipart(&hdrs, &body),
                    Err(TranscriptionInputError::InvalidRequest(_))
                ),
                "{rejected_model}"
            );
        }

        for rejected_fmt in ["verbose_json", "srt", "vtt", "diarized_json", " json", ""] {
            let body = build_multipart(
                "bnd",
                &[
                    ("file", Some("a.wav"), Some("audio/wav"), b"abc"),
                    ("response_format", None, None, rejected_fmt.as_bytes()),
                ],
            );
            assert!(
                matches!(
                    parse_transcription_multipart(&hdrs, &body),
                    Err(TranscriptionInputError::InvalidRequest(_))
                ),
                "{rejected_fmt}"
            );
        }

        for unsupported_field in [
            "language",
            "prompt",
            "temperature",
            "stream",
            "timestamp_granularities",
            "timestamp_granularities[]",
            "include",
            "include[]",
            "chunking_strategy",
            "known_speaker_names",
            "known_speaker_references",
            "unknown_extra",
        ] {
            let body = build_multipart(
                "bnd",
                &[
                    ("file", Some("a.wav"), Some("audio/wav"), b"abc"),
                    (unsupported_field, None, None, b"en"),
                ],
            );
            assert!(
                matches!(
                    parse_transcription_multipart(&hdrs, &body),
                    Err(TranscriptionInputError::InvalidRequest(_))
                ),
                "{unsupported_field}"
            );
        }

        // Duplicate field name rejected.
        let duplicate = build_multipart(
            "bnd",
            &[
                ("file", Some("a.wav"), Some("audio/wav"), b"abc"),
                ("model", None, None, b"whisper-1"),
                ("model", None, None, b"whisper-1"),
            ],
        );
        assert!(matches!(
            parse_transcription_multipart(&hdrs, &duplicate),
            Err(TranscriptionInputError::InvalidRequest(_))
        ));

        // model uploaded as file part rejected.
        let model_as_file = build_multipart(
            "bnd",
            &[
                ("file", Some("a.wav"), Some("audio/wav"), b"abc"),
                ("model", Some("model.txt"), Some("text/plain"), b"whisper-1"),
            ],
        );
        assert!(matches!(
            parse_transcription_multipart(&hdrs, &model_as_file),
            Err(TranscriptionInputError::InvalidRequest(_))
        ));
    }
}

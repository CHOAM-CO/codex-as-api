import { ChatGPTOAuthInvalidRequestError } from "./auth.js";
import { decodeUtf8Strict } from "./utf8-json.js";

export const AUDIO_TRANSCRIPTIONS_ROUTE = "/v1/audio/transcriptions";
export const MAX_AUDIO_FILE_BYTES = 50 * 1024 * 1024;
export const MAX_TRANSCRIPTION_REQUEST_BYTES = MAX_AUDIO_FILE_BYTES + 64 * 1024;

export const SUPPORTED_AUDIO_EXTENSIONS = ["wav", "mp3", "m4a", "webm", "ogg"] as const;
export type SupportedAudioExtension = (typeof SUPPORTED_AUDIO_EXTENSIONS)[number];

export type TranscriptionResponseFormat = "json" | "text";

export const TRANSCRIPTION_MODELS = new Set<string>([
  "gpt-4o-transcribe",
  "gpt-4o-mini-transcribe",
  "whisper-1",
]);

export const TRANSCRIPTION_RESPONSE_FORMATS = new Set<TranscriptionResponseFormat>([
  "json",
  "text",
]);

export const UNSUPPORTED_AUDIO_FORMAT_MESSAGE =
  "unsupported audio format; supported formats are wav, mp3, m4a, webm, and ogg";

const HTTP_TOKEN_RE = /^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$/;
const VISIBLE_BOUNDARY_RE = /^[\x21-\x7E]{1,70}$/;
const MAX_PART_HEADER_BYTES = 16 * 1024;

const CRLF = Buffer.from("\r\n", "ascii");
const DOUBLE_CRLF = Buffer.from("\r\n\r\n", "ascii");

interface AudioFormatDescriptor {
  readonly extension: SupportedAudioExtension;
  readonly canonicalMime: string;
}

const EXTENSION_TO_FORMAT: Record<SupportedAudioExtension, AudioFormatDescriptor> = {
  wav: { extension: "wav", canonicalMime: "audio/wav" },
  mp3: { extension: "mp3", canonicalMime: "audio/mpeg" },
  m4a: { extension: "m4a", canonicalMime: "audio/mp4" },
  webm: { extension: "webm", canonicalMime: "audio/webm" },
  ogg: { extension: "ogg", canonicalMime: "audio/ogg" },
};

const MIME_TO_FORMAT: Record<string, AudioFormatDescriptor> = {
  "audio/wav": EXTENSION_TO_FORMAT.wav,
  "audio/x-wav": EXTENSION_TO_FORMAT.wav,
  "audio/wave": EXTENSION_TO_FORMAT.wav,
  "audio/vnd.wave": EXTENSION_TO_FORMAT.wav,
  "audio/mpeg": EXTENSION_TO_FORMAT.mp3,
  "audio/mp3": EXTENSION_TO_FORMAT.mp3,
  "audio/mp4": EXTENSION_TO_FORMAT.m4a,
  "audio/m4a": EXTENSION_TO_FORMAT.m4a,
  "audio/x-m4a": EXTENSION_TO_FORMAT.m4a,
  "audio/webm": EXTENSION_TO_FORMAT.webm,
  "video/webm": EXTENSION_TO_FORMAT.webm,
  "audio/ogg": EXTENSION_TO_FORMAT.ogg,
  "application/ogg": EXTENSION_TO_FORMAT.ogg,
};

export class TranscriptionPayloadTooLargeError extends ChatGPTOAuthInvalidRequestError {
  readonly status = 413;

  constructor(message = "audio file exceeds 50 MiB") {
    super(message);
    this.name = "TranscriptionPayloadTooLargeError";
  }
}

export interface ParsedTranscriptionRequest {
  readonly audioBytes: Buffer;
  readonly canonicalMime: string;
  readonly extension: SupportedAudioExtension;
  readonly model?: string;
  readonly responseFormat: TranscriptionResponseFormat;
}

export function isMultipartFormDataContentType(contentType: string | undefined): boolean {
  if (contentType == null) return false;
  const mediaType = contentType.split(";", 1)[0]!.trim().toLowerCase();
  return mediaType === "multipart/form-data";
}

function parseHeaderParameters(
  rawParams: string,
  opts: { allowBackslashEscapesInBoundary: boolean },
): Array<{ name: string; value: string; quoted: boolean }> {
  const params: Array<{ name: string; value: string; quoted: boolean }> = [];
  let i = 0;
  const n = rawParams.length;

  while (i < n) {
    while (i < n && (rawParams[i] === " " || rawParams[i] === "\t")) i++;
    if (i >= n) {
      throw new ChatGPTOAuthInvalidRequestError("malformed multipart header parameter");
    }
    const eqIdx = rawParams.indexOf("=", i);
    if (eqIdx === -1) {
      throw new ChatGPTOAuthInvalidRequestError("malformed multipart header parameter");
    }
    const rawName = rawParams.slice(i, eqIdx);
    if (!HTTP_TOKEN_RE.test(rawName)) {
      throw new ChatGPTOAuthInvalidRequestError("malformed multipart header parameter name");
    }
    const name = rawName.toLowerCase();
    i = eqIdx + 1;
    if (i >= n) {
      throw new ChatGPTOAuthInvalidRequestError(`multipart parameter ${name} must not be empty`);
    }

    let value = "";
    let quoted = false;
    if (rawParams[i] === '"') {
      quoted = true;
      i++;
      const allowEscapes = name !== "boundary" || opts.allowBackslashEscapesInBoundary;
      let closed = false;
      while (i < n) {
        const ch = rawParams[i]!;
        const code = ch.charCodeAt(0);
        if (ch === '"') {
          i++;
          closed = true;
          break;
        }
        if (ch === "\\") {
          if (!allowEscapes || i + 1 >= n) {
            throw new ChatGPTOAuthInvalidRequestError(`invalid quoted value in multipart parameter ${name}`);
          }
          const escaped = rawParams[i + 1]!;
          const escapedCode = escaped.charCodeAt(0);
          if ((escapedCode < 0x20 && escaped !== "\t") || escapedCode === 0x7f) {
            throw new ChatGPTOAuthInvalidRequestError(`invalid escaped character in multipart parameter ${name}`);
          }
          value += escaped;
          i += 2;
          continue;
        }
        if ((code < 0x20 && ch !== "\t") || code === 0x7f) {
          throw new ChatGPTOAuthInvalidRequestError(`invalid control character in multipart parameter ${name}`);
        }
        value += ch;
        i++;
      }
      if (!closed) {
        throw new ChatGPTOAuthInvalidRequestError(`unterminated quoted value in multipart parameter ${name}`);
      }
      while (i < n && (rawParams[i] === " " || rawParams[i] === "\t")) i++;
      if (i < n) {
        if (rawParams[i] !== ";") {
          throw new ChatGPTOAuthInvalidRequestError(`unexpected trailing characters after multipart parameter ${name}`);
        }
        i++;
        if (i >= n) {
          throw new ChatGPTOAuthInvalidRequestError("trailing semicolon in multipart header");
        }
      }
    } else {
      const semiIdx = rawParams.indexOf(";", i);
      const rawSegment = semiIdx === -1 ? rawParams.slice(i) : rawParams.slice(i, semiIdx);
      const trimmed = rawSegment.replace(/[ \t]+$/, "");
      if (trimmed.length === 0) {
        throw new ChatGPTOAuthInvalidRequestError(`multipart parameter ${name} must not be empty`);
      }
      for (let j = 0; j < trimmed.length; j++) {
        const ch = trimmed[j]!;
        const code = ch.charCodeAt(0);
        if (code <= 0x20 || code >= 0x7f || ch === '"' || ch === "\\") {
          throw new ChatGPTOAuthInvalidRequestError(`invalid unquoted value in multipart parameter ${name}`);
        }
      }
      value = trimmed;
      if (semiIdx === -1) {
        i = n;
      } else {
        i = semiIdx + 1;
        if (i >= n) {
          throw new ChatGPTOAuthInvalidRequestError("trailing semicolon in multipart header");
        }
      }
    }

    params.push({ name, value, quoted });
  }

  return params;
}

export function parseMultipartBoundary(contentType: string | undefined): string {
  if (contentType == null) {
    throw new ChatGPTOAuthInvalidRequestError("request Content-Type must be multipart/form-data");
  }
  const semiIdx = contentType.indexOf(";");
  const mediaType = (semiIdx === -1 ? contentType : contentType.slice(0, semiIdx)).trim().toLowerCase();
  if (mediaType !== "multipart/form-data") {
    throw new ChatGPTOAuthInvalidRequestError("request Content-Type must be multipart/form-data");
  }
  if (semiIdx === -1) {
    throw new ChatGPTOAuthInvalidRequestError("multipart/form-data Content-Type is missing boundary parameter");
  }
  const rest = contentType.slice(semiIdx + 1);
  if (rest.trim().length === 0) {
    throw new ChatGPTOAuthInvalidRequestError("multipart/form-data Content-Type is missing boundary parameter");
  }

  const params = parseHeaderParameters(rest, { allowBackslashEscapesInBoundary: false });
  let boundary: string | undefined;
  for (const param of params) {
    if (param.name === "boundary") {
      if (boundary !== undefined) {
        throw new ChatGPTOAuthInvalidRequestError("multipart/form-data Content-Type must specify boundary only once");
      }
      if (!VISIBLE_BOUNDARY_RE.test(param.value) || param.value.includes('"') || param.value.includes("\\")) {
        throw new ChatGPTOAuthInvalidRequestError(
          "multipart boundary must be 1 to 70 visible ASCII characters",
        );
      }
      boundary = param.value;
    }
  }
  if (boundary === undefined) {
    throw new ChatGPTOAuthInvalidRequestError("multipart/form-data Content-Type is missing boundary parameter");
  }
  return boundary;
}

interface ParsedPartHeaders {
  readonly name: string;
  readonly filename?: string;
  readonly contentType?: string;
}

function parseContentDisposition(headerValue: string): { name: string; filename?: string } {
  const semiIdx = headerValue.indexOf(";");
  const disposition = (semiIdx === -1 ? headerValue : headerValue.slice(0, semiIdx)).trim().toLowerCase();
  if (disposition !== "form-data" || semiIdx === -1) {
    throw new ChatGPTOAuthInvalidRequestError("multipart part Content-Disposition must be form-data with a name");
  }
  const rest = headerValue.slice(semiIdx + 1);
  if (rest.trim().length === 0) {
    throw new ChatGPTOAuthInvalidRequestError("multipart part Content-Disposition is missing name parameter");
  }

  const params = parseHeaderParameters(rest, { allowBackslashEscapesInBoundary: true });
  const seen = new Set<string>();
  let name: string | undefined;
  let filename: string | undefined;

  for (const param of params) {
    if (seen.has(param.name)) {
      throw new ChatGPTOAuthInvalidRequestError(`duplicate Content-Disposition parameter: ${param.name}`);
    }
    seen.add(param.name);
    if (param.name === "name") {
      if (param.value.length === 0) {
        throw new ChatGPTOAuthInvalidRequestError("multipart part name must not be empty");
      }
      name = param.value;
    } else if (param.name === "filename") {
      filename = param.value;
    } else if (param.name === "filename*") {
      throw new ChatGPTOAuthInvalidRequestError("RFC 5987 filename* is not supported in multipart/form-data");
    }
  }

  if (name === undefined) {
    throw new ChatGPTOAuthInvalidRequestError("multipart part Content-Disposition is missing name parameter");
  }

  return filename === undefined ? { name } : { name, filename };
}

function parsePartHeaders(headerBytes: Buffer): ParsedPartHeaders {
  if (headerBytes.length === 0 || headerBytes.length > MAX_PART_HEADER_BYTES) {
    throw new ChatGPTOAuthInvalidRequestError("invalid multipart part headers");
  }
  let headerText: string;
  try {
    headerText = decodeUtf8Strict(headerBytes);
  } catch {
    throw new ChatGPTOAuthInvalidRequestError("multipart part headers must be valid UTF-8");
  }

  const lines = headerText.split("\r\n");
  const seenHeaders = new Set<string>();
  let disposition: { name: string; filename?: string } | undefined;
  let contentType: string | undefined;

  for (const line of lines) {
    if (line.length === 0 || line[0] === " " || line[0] === "\t") {
      throw new ChatGPTOAuthInvalidRequestError("invalid multipart part header line");
    }
    for (let i = 0; i < line.length; i++) {
      const code = line.charCodeAt(i);
      if ((code < 0x20 && line[i] !== "\t") || code === 0x7f) {
        throw new ChatGPTOAuthInvalidRequestError("multipart part header contains control characters");
      }
    }
    const colonIdx = line.indexOf(":");
    if (colonIdx <= 0) {
      throw new ChatGPTOAuthInvalidRequestError("malformed multipart part header");
    }
    const rawName = line.slice(0, colonIdx);
    if (!HTTP_TOKEN_RE.test(rawName)) {
      throw new ChatGPTOAuthInvalidRequestError("invalid multipart part header name");
    }
    const headerName = rawName.toLowerCase();
    if (seenHeaders.has(headerName)) {
      throw new ChatGPTOAuthInvalidRequestError(`duplicate multipart part header: ${headerName}`);
    }
    seenHeaders.add(headerName);

    const headerValue = line.slice(colonIdx + 1).trim();
    if (headerName === "content-disposition") {
      disposition = parseContentDisposition(headerValue);
    } else if (headerName === "content-type") {
      if (headerValue.length === 0) {
        throw new ChatGPTOAuthInvalidRequestError("multipart part Content-Type must not be empty");
      }
      contentType = headerValue;
    } else if (headerName === "content-transfer-encoding") {
      throw new ChatGPTOAuthInvalidRequestError("Content-Transfer-Encoding is not supported in multipart/form-data");
    }
  }

  if (disposition === undefined) {
    throw new ChatGPTOAuthInvalidRequestError("multipart part is missing Content-Disposition header");
  }

  return {
    name: disposition.name,
    ...(disposition.filename === undefined ? {} : { filename: disposition.filename }),
    ...(contentType === undefined ? {} : { contentType }),
  };
}

function extractFilenameExtension(filename: string | undefined): string | null {
  if (filename === undefined) return null;
  const trimmed = filename.trim();
  const slashIdx = Math.max(trimmed.lastIndexOf("/"), trimmed.lastIndexOf("\\"));
  const basename = slashIdx >= 0 ? trimmed.slice(slashIdx + 1) : trimmed;
  const dotIdx = basename.lastIndexOf(".");
  if (dotIdx < 0) return null;
  return basename.slice(dotIdx + 1).toLowerCase();
}

export function resolveAudioFormat(
  filename: string | undefined,
  rawContentType: string | undefined,
): AudioFormatDescriptor {
  let mime: string | null = null;
  if (rawContentType !== undefined) {
    const semiIdx = rawContentType.indexOf(";");
    mime = (semiIdx === -1 ? rawContentType : rawContentType.slice(0, semiIdx)).trim().toLowerCase();
    if (mime.length === 0 || !/^[a-z0-9!#$&^_.+-]+\/[a-z0-9!#$&^_.+-]+$/.test(mime)) {
      throw new ChatGPTOAuthInvalidRequestError(UNSUPPORTED_AUDIO_FORMAT_MESSAGE);
    }
    if (semiIdx !== -1) {
      const rest = rawContentType.slice(semiIdx + 1);
      if (rest.trim().length === 0) {
        throw new ChatGPTOAuthInvalidRequestError("malformed part Content-Type parameter");
      }
      parseHeaderParameters(rest, { allowBackslashEscapesInBoundary: true });
    }
  }

  const ext = extractFilenameExtension(filename);
  let extFormat: AudioFormatDescriptor | null = null;
  if (ext !== null) {
    if (!Object.hasOwn(EXTENSION_TO_FORMAT, ext)) {
      throw new ChatGPTOAuthInvalidRequestError(UNSUPPORTED_AUDIO_FORMAT_MESSAGE);
    }
    extFormat = EXTENSION_TO_FORMAT[ext as SupportedAudioExtension];
  }

  let mimeFormat: AudioFormatDescriptor | null = null;
  if (mime !== null && mime !== "application/octet-stream") {
    if (!Object.hasOwn(MIME_TO_FORMAT, mime)) {
      throw new ChatGPTOAuthInvalidRequestError(UNSUPPORTED_AUDIO_FORMAT_MESSAGE);
    }
    mimeFormat = MIME_TO_FORMAT[mime]!;
  }

  if (extFormat !== null && mimeFormat !== null && extFormat.extension !== mimeFormat.extension) {
    throw new ChatGPTOAuthInvalidRequestError(UNSUPPORTED_AUDIO_FORMAT_MESSAGE);
  }

  const resolved = extFormat ?? mimeFormat;
  if (resolved === null) {
    throw new ChatGPTOAuthInvalidRequestError(UNSUPPORTED_AUDIO_FORMAT_MESSAGE);
  }
  return resolved;
}

export function parseTranscriptionMultipart(
  body: Buffer,
  contentType: string | undefined,
): ParsedTranscriptionRequest {
  const boundary = parseMultipartBoundary(contentType);
  const opening = Buffer.from(`--${boundary}\r\n`, "ascii");
  const delimiter = Buffer.from(`\r\n--${boundary}`, "ascii");

  if (body.length < opening.length || !body.subarray(0, opening.length).equals(opening)) {
    throw new ChatGPTOAuthInvalidRequestError("malformed multipart/form-data body");
  }

  const seenFields = new Set<string>();
  let filePart: { bytes: Buffer; filename?: string; contentType?: string } | undefined;
  let model: string | undefined;
  let responseFormat: TranscriptionResponseFormat = "json";

  let cursor = opening.length;
  let sawClosingBoundary = false;

  while (cursor <= body.length) {
    const headerEnd = body.indexOf(DOUBLE_CRLF, cursor);
    if (headerEnd === -1) {
      throw new ChatGPTOAuthInvalidRequestError("malformed multipart/form-data part headers");
    }
    const nextDelimiterBeforeHeaderEnd = body.indexOf(delimiter, cursor);
    if (nextDelimiterBeforeHeaderEnd !== -1 && nextDelimiterBeforeHeaderEnd < headerEnd) {
      throw new ChatGPTOAuthInvalidRequestError("malformed multipart/form-data part headers");
    }

    const headers = parsePartHeaders(body.subarray(cursor, headerEnd));
    if (seenFields.has(headers.name)) {
      throw new ChatGPTOAuthInvalidRequestError(`duplicate multipart field: ${headers.name}`);
    }
    seenFields.add(headers.name);

    const partBodyStart = headerEnd + DOUBLE_CRLF.length;
    let searchFrom = partBodyStart;
    let delimIdx = -1;
    let isClosing = false;

    while (true) {
      const candidate = body.indexOf(delimiter, searchFrom);
      if (candidate === -1) {
        throw new ChatGPTOAuthInvalidRequestError("missing closing multipart boundary");
      }
      const afterDelim = candidate + delimiter.length;
      if (
        afterDelim + 2 <= body.length
        && body[afterDelim] === 0x0d
        && body[afterDelim + 1] === 0x0a
      ) {
        delimIdx = candidate;
        isClosing = false;
        break;
      }
      if (
        afterDelim + 2 <= body.length
        && body[afterDelim] === 0x2d
        && body[afterDelim + 1] === 0x2d
      ) {
        const epilogueStart = afterDelim + 2;
        const remaining = body.length - epilogueStart;
        if (
          remaining === 0
          || (remaining === 2 && body.subarray(epilogueStart, epilogueStart + 2).equals(CRLF))
        ) {
          delimIdx = candidate;
          isClosing = true;
          break;
        }
        throw new ChatGPTOAuthInvalidRequestError("unexpected trailing data after closing multipart boundary");
      }
      searchFrom = candidate + 2;
    }

    const partBody = body.subarray(partBodyStart, delimIdx);

    if (headers.name === "file") {
      filePart = {
        bytes: partBody,
        ...(headers.filename === undefined ? {} : { filename: headers.filename }),
        ...(headers.contentType === undefined ? {} : { contentType: headers.contentType }),
      };
    } else if (headers.name === "model") {
      if (headers.filename !== undefined) {
        throw new ChatGPTOAuthInvalidRequestError("model must not be a file upload");
      }
      let modelValue: string;
      try {
        modelValue = decodeUtf8Strict(partBody);
      } catch {
        throw new ChatGPTOAuthInvalidRequestError("model must be valid UTF-8");
      }
      if (modelValue.length === 0 || modelValue.trim() !== modelValue) {
        throw new ChatGPTOAuthInvalidRequestError(
          "model must be a non-empty string without surrounding whitespace",
        );
      }
      if (!TRANSCRIPTION_MODELS.has(modelValue)) {
        throw new ChatGPTOAuthInvalidRequestError(
          "unsupported transcription model; supported models are gpt-4o-transcribe, gpt-4o-mini-transcribe, and whisper-1",
        );
      }
      model = modelValue;
    } else if (headers.name === "response_format") {
      if (headers.filename !== undefined) {
        throw new ChatGPTOAuthInvalidRequestError("response_format must not be a file upload");
      }
      let formatValue: string;
      try {
        formatValue = decodeUtf8Strict(partBody);
      } catch {
        throw new ChatGPTOAuthInvalidRequestError("response_format must be valid UTF-8");
      }
      if (!TRANSCRIPTION_RESPONSE_FORMATS.has(formatValue as TranscriptionResponseFormat)) {
        throw new ChatGPTOAuthInvalidRequestError(
          "unsupported response_format; supported formats are json and text",
        );
      }
      responseFormat = formatValue as TranscriptionResponseFormat;
    } else {
      throw new ChatGPTOAuthInvalidRequestError(`unsupported transcription field: ${headers.name}`);
    }

    if (isClosing) {
      sawClosingBoundary = true;
      break;
    }
    cursor = delimIdx + delimiter.length + CRLF.length;
  }

  if (!sawClosingBoundary) {
    throw new ChatGPTOAuthInvalidRequestError("missing closing multipart boundary");
  }
  if (filePart === undefined) {
    throw new ChatGPTOAuthInvalidRequestError("file is required");
  }
  if (filePart.bytes.length === 0) {
    throw new ChatGPTOAuthInvalidRequestError("audio file must not be empty");
  }
  if (filePart.bytes.length > MAX_AUDIO_FILE_BYTES) {
    throw new TranscriptionPayloadTooLargeError("audio file exceeds 50 MiB");
  }

  const format = resolveAudioFormat(filePart.filename, filePart.contentType);
  return {
    audioBytes: filePart.bytes,
    canonicalMime: format.canonicalMime,
    extension: format.extension,
    ...(model === undefined ? {} : { model }),
    responseFormat,
  };
}

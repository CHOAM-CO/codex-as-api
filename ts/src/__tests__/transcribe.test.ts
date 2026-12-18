import { describe, it } from "node:test";
import * as assert from "node:assert/strict";
import * as fs from "node:fs";
import { createServer, request as httpRequest, type IncomingMessage, type ServerResponse } from "node:http";
import * as os from "node:os";
import * as path from "node:path";
import {
  ChatGPTOAuthInvalidRequestError,
  commitLoginCredentials,
} from "../auth.js";
import {
  ChatGPTOAuthProvider,
  resolveTranscribeUrl,
} from "../provider.js";
import { createApp } from "../server.js";
import {
  MAX_AUDIO_FILE_BYTES,
  MAX_TRANSCRIPTION_REQUEST_BYTES,
  TranscriptionPayloadTooLargeError,
  UNSUPPORTED_AUDIO_FORMAT_MESSAGE,
  parseMultipartBoundary,
  parseTranscriptionMultipart,
  resolveAudioFormat,
} from "../transcribe.js";
import { useHttpFixture } from "./http-fixture.js";

useHttpFixture();

function makeJwt(payload: Record<string, unknown>): string {
  const header = Buffer.from(JSON.stringify({ alg: "RS256", typ: "JWT" })).toString("base64url");
  const body = Buffer.from(JSON.stringify(payload)).toString("base64url");
  return `${header}.${body}.sig`;
}

interface MultipartPartSpec {
  name?: string;
  filename?: string;
  contentType?: string;
  rawDisposition?: string;
  extraHeaders?: string[];
  body: Buffer | string;
}

function buildMultipart(
  boundary: string,
  parts: MultipartPartSpec[],
  opts?: { omitClosing?: boolean; trailing?: string },
): { contentType: string; body: Buffer } {
  const chunks: Buffer[] = [];
  for (const part of parts) {
    chunks.push(Buffer.from(`--${boundary}\r\n`, "utf8"));
    const disposition =
      part.rawDisposition
      ?? `Content-Disposition: form-data; name="${part.name ?? ""}"${
        part.filename !== undefined ? `; filename="${part.filename}"` : ""
      }`;
    chunks.push(Buffer.from(`${disposition}\r\n`, "utf8"));
    if (part.contentType !== undefined) {
      chunks.push(Buffer.from(`Content-Type: ${part.contentType}\r\n`, "utf8"));
    }
    for (const extra of part.extraHeaders ?? []) {
      chunks.push(Buffer.from(`${extra}\r\n`, "utf8"));
    }
    chunks.push(Buffer.from("\r\n", "utf8"));
    chunks.push(typeof part.body === "string" ? Buffer.from(part.body, "utf8") : part.body);
    chunks.push(Buffer.from("\r\n", "utf8"));
  }
  if (!opts?.omitClosing) {
    chunks.push(Buffer.from(`--${boundary}--${opts?.trailing ?? "\r\n"}`, "utf8"));
  }
  return {
    contentType: `multipart/form-data; boundary=${boundary}`,
    body: Buffer.concat(chunks),
  };
}

describe("resolveTranscribeUrl", () => {
  it("derives the upstream /transcribe URL across Codex and custom base URLs", () => {
    assert.equal(
      resolveTranscribeUrl("https://chatgpt.com/backend-api/codex"),
      "https://chatgpt.com/backend-api/transcribe",
    );
    assert.equal(
      resolveTranscribeUrl("https://chatgpt.com/backend-api/codex/"),
      "https://chatgpt.com/backend-api/transcribe",
    );
    assert.equal(
      resolveTranscribeUrl("https://chatgpt.com"),
      "https://chatgpt.com/backend-api/transcribe",
    );
    assert.equal(
      resolveTranscribeUrl("https://chatgpt.com/"),
      "https://chatgpt.com/backend-api/transcribe",
    );
    assert.equal(
      resolveTranscribeUrl("https://chat.openai.com"),
      "https://chat.openai.com/backend-api/transcribe",
    );
    assert.equal(
      resolveTranscribeUrl("https://chatgpt.com:8443"),
      "https://chatgpt.com:8443/backend-api/transcribe",
    );
    assert.equal(
      resolveTranscribeUrl("https://chatgpt.com:8443/"),
      "https://chatgpt.com:8443/backend-api/transcribe",
    );
    assert.equal(
      resolveTranscribeUrl("https://chat.openai.com:8443"),
      "https://chat.openai.com:8443/backend-api/transcribe",
    );
    assert.equal(
      resolveTranscribeUrl("https://chat.openai.com:8443/backend-api/codex"),
      "https://chat.openai.com:8443/backend-api/transcribe",
    );
    assert.equal(
      resolveTranscribeUrl("https://chatgpt.com/backend-api"),
      "https://chatgpt.com/backend-api/transcribe",
    );
    assert.equal(
      resolveTranscribeUrl("https://chatgpt.com.example.test"),
      "https://chatgpt.com.example.test/transcribe",
    );
    assert.equal(
      resolveTranscribeUrl("http://127.0.0.1:18081/backend-api/codex"),
      "http://127.0.0.1:18081/backend-api/transcribe",
    );
    assert.equal(
      resolveTranscribeUrl("http://127.0.0.1:18081"),
      "http://127.0.0.1:18081/transcribe",
    );
  });
});

describe("RFC 7578 multipart parser and audio format validation", () => {
  it("validates single 1-70 visible ASCII boundaries and rejects malformed Content-Type headers", () => {
    assert.equal(parseMultipartBoundary("multipart/form-data; boundary=abc-123"), "abc-123");
    const maxBoundary = "b".repeat(70);
    assert.equal(
      parseMultipartBoundary(`Multipart/Form-Data; charset=utf-8; boundary="${maxBoundary}"`),
      maxBoundary,
    );
    assert.equal(
      parseMultipartBoundary('multipart/form-data; boundary="---rfc2046=123:456/789?"'),
      "---rfc2046=123:456/789?",
    );

    for (const badContentType of [
      undefined,
      "application/json",
      "multipart/form-data",
      "multipart/form-data;",
      "multipart/form-data; boundary=",
      'multipart/form-data; boundary=""',
      `multipart/form-data; boundary=${"b".repeat(71)}`,
      'multipart/form-data; boundary="has space"',
      "multipart/form-data; boundary=first; boundary=second",
      "multipart/form-data; boundary=abc;",
      'multipart/form-data; boundary="unterminated',
    ]) {
      assert.throws(() => parseMultipartBoundary(badContentType), ChatGPTOAuthInvalidRequestError);
    }
  });

  it("maps all 5 supported Codex audio formats and rejects mismatches or unsupported formats", () => {
    assert.deepEqual(resolveAudioFormat("clip.WAV", "audio/x-wav"), {
      extension: "wav",
      canonicalMime: "audio/wav",
    });
    assert.deepEqual(resolveAudioFormat("clip.wav", "audio/wave"), {
      extension: "wav",
      canonicalMime: "audio/wav",
    });
    assert.deepEqual(resolveAudioFormat("clip.wav", "audio/vnd.wave"), {
      extension: "wav",
      canonicalMime: "audio/wav",
    });
    assert.deepEqual(resolveAudioFormat("clip.mp3", "audio/mp3"), {
      extension: "mp3",
      canonicalMime: "audio/mpeg",
    });
    assert.deepEqual(resolveAudioFormat("clip.m4a", "audio/x-m4a"), {
      extension: "m4a",
      canonicalMime: "audio/mp4",
    });
    assert.deepEqual(resolveAudioFormat("clip.webm", "video/webm; codecs=opus"), {
      extension: "webm",
      canonicalMime: "audio/webm",
    });
    assert.deepEqual(resolveAudioFormat("clip.ogg", "application/ogg"), {
      extension: "ogg",
      canonicalMime: "audio/ogg",
    });
    assert.deepEqual(resolveAudioFormat("clip.m4a", "application/octet-stream"), {
      extension: "m4a",
      canonicalMime: "audio/mp4",
    });
    assert.deepEqual(resolveAudioFormat("clip.ogg", undefined), {
      extension: "ogg",
      canonicalMime: "audio/ogg",
    });
    assert.deepEqual(resolveAudioFormat("blob", "audio/webm; codecs=opus"), {
      extension: "webm",
      canonicalMime: "audio/webm",
    });
    assert.deepEqual(resolveAudioFormat("blob", "audio/webm; codecs=vp8, opus"), {
      extension: "webm",
      canonicalMime: "audio/webm",
    });
    assert.deepEqual(resolveAudioFormat("blob", "audio/ogg; codecs=opus;"), {
      extension: "ogg",
      canonicalMime: "audio/ogg",
    });

    for (const [filename, mime] of [
      ["clip.flac", "audio/flac"],
      ["clip.flac", "audio/wav"],
      ["video.mp4", "audio/mp4"],
      ["clip.wav", "audio/mpeg"],
      ["clip.wav", "text/plain"],
      ["blob", "application/octet-stream"],
      [undefined, undefined],
      ["exploit.toString", undefined],
      ["clip.wav ", "audio/wav"],
      ["clip.wav ", undefined],
    ] as const) {
      assert.throws(
        () => resolveAudioFormat(filename, mime),
        (err: unknown) =>
          err instanceof ChatGPTOAuthInvalidRequestError
          && err.message === UNSUPPORTED_AUDIO_FORMAT_MESSAGE,
      );
    }
  });

  it("parses binary audio payloads accurately and rejects malformed multipart, unsupported fields, models, and formats", () => {
    const boundary = "test-boundary-99";
    // Include 0x00, 0xff, and an embedded "\r\n--test-boundary-99NOT_END" prefix inside binary audio
    const binaryAudio = Buffer.concat([
      Buffer.from([0x52, 0x49, 0x46, 0x46, 0x00, 0xff, 0xfe]),
      Buffer.from(`\r\n--${boundary}NOT_A_DELIMITER`),
      Buffer.from([0x01, 0x02, 0x03]),
    ]);
    const valid = buildMultipart(boundary, [
      { name: "file", filename: "sample.wav", contentType: "audio/wav", body: binaryAudio },
      { name: "model", body: "gpt-4o-transcribe" },
      { name: "response_format", body: "text" },
    ]);
    const parsed = parseTranscriptionMultipart(valid.body, valid.contentType);
    assert.deepEqual(parsed.audioBytes, binaryAudio);
    assert.equal(parsed.canonicalMime, "audio/wav");
    assert.equal(parsed.extension, "wav");
    assert.equal(parsed.model, "gpt-4o-transcribe");
    assert.equal(parsed.responseFormat, "text");

    // Empty audio -> 400 "audio file must not be empty"
    const emptyFile = buildMultipart(boundary, [
      { name: "file", filename: "empty.wav", contentType: "audio/wav", body: Buffer.alloc(0) },
    ]);
    assert.throws(
      () => parseTranscriptionMultipart(emptyFile.body, emptyFile.contentType),
      (err: unknown) =>
        err instanceof ChatGPTOAuthInvalidRequestError
        && err.message === "audio file must not be empty",
    );

    // > 50 MiB audio -> TranscriptionPayloadTooLargeError ("audio file exceeds 50 MiB")
    const tooLargeFile = buildMultipart(boundary, [
      {
        name: "file",
        filename: "huge.wav",
        contentType: "audio/wav",
        body: Buffer.alloc(MAX_AUDIO_FILE_BYTES + 1, 0xaa),
      },
    ]);
    assert.throws(
      () => parseTranscriptionMultipart(tooLargeFile.body, tooLargeFile.contentType),
      (err: unknown) =>
        err instanceof TranscriptionPayloadTooLargeError
        && err.status === 413
        && err.message === "audio file exceeds 50 MiB",
    );

    // Unsupported models (including gpt-4o-transcribe-diarize and surrounding whitespace)
    for (const badModel of ["gpt-4o-transcribe-diarize", "gpt-5.6-sol", " whisper-1", "whisper-1 ", ""]) {
      const m = buildMultipart(boundary, [
        { name: "file", filename: "a.mp3", contentType: "audio/mpeg", body: "abc" },
        { name: "model", body: badModel },
      ]);
      assert.throws(() => parseTranscriptionMultipart(m.body, m.contentType), ChatGPTOAuthInvalidRequestError);
    }

    // Unsupported response_format
    for (const badFmt of ["verbose_json", "srt", "vtt", "diarized_json", " json", ""]) {
      const m = buildMultipart(boundary, [
        { name: "file", filename: "a.mp3", contentType: "audio/mpeg", body: "abc" },
        { name: "response_format", body: badFmt },
      ]);
      assert.throws(() => parseTranscriptionMultipart(m.body, m.contentType), ChatGPTOAuthInvalidRequestError);
    }

    // Unsupported extra fields
    for (const unsupportedField of [
      "language",
      "prompt",
      "temperature",
      "stream",
      "timestamp_granularities",
      "timestamp_granularities[]",
      "include[]",
    ]) {
      const m = buildMultipart(boundary, [
        { name: "file", filename: "a.mp3", contentType: "audio/mpeg", body: "abc" },
        { name: unsupportedField, body: "en" },
      ]);
      assert.throws(() => parseTranscriptionMultipart(m.body, m.contentType), ChatGPTOAuthInvalidRequestError);
    }

    // Duplicate fields, missing closing boundary, trailing bytes, file-part model, Content-Transfer-Encoding
    const duplicateField = buildMultipart(boundary, [
      { name: "file", filename: "a.wav", contentType: "audio/wav", body: "123" },
      { name: "model", body: "whisper-1" },
      { name: "model", body: "gpt-4o-transcribe" },
    ]);
    assert.throws(() => parseTranscriptionMultipart(duplicateField.body, duplicateField.contentType), ChatGPTOAuthInvalidRequestError);

    const noClosing = buildMultipart(
      boundary,
      [{ name: "file", filename: "a.wav", contentType: "audio/wav", body: "123" }],
      { omitClosing: true },
    );
    assert.throws(() => parseTranscriptionMultipart(noClosing.body, noClosing.contentType), ChatGPTOAuthInvalidRequestError);

    const trailingGarbage = buildMultipart(
      boundary,
      [{ name: "file", filename: "a.wav", contentType: "audio/wav", body: "123" }],
      { trailing: "\r\nextra" },
    );
    assert.throws(() => parseTranscriptionMultipart(trailingGarbage.body, trailingGarbage.contentType), ChatGPTOAuthInvalidRequestError);

    const fileModel = buildMultipart(boundary, [
      { name: "file", filename: "a.wav", contentType: "audio/wav", body: "123" },
      { name: "model", filename: "model.txt", body: "whisper-1" },
    ]);
    assert.throws(() => parseTranscriptionMultipart(fileModel.body, fileModel.contentType), ChatGPTOAuthInvalidRequestError);

    for (const badTransferEncoding of ["base64", "quoted-printable"]) {
      const transferEncoded = buildMultipart(boundary, [
        {
          name: "file",
          filename: "a.wav",
          contentType: "audio/wav",
          extraHeaders: [`Content-Transfer-Encoding: ${badTransferEncoding}`],
          body: "MTIz",
        },
      ]);
      assert.throws(() => parseTranscriptionMultipart(transferEncoded.body, transferEncoded.contentType), ChatGPTOAuthInvalidRequestError);
    }

    // Identity Content-Transfer-Encoding (binary, 8bit, 7bit), RFC 5987 filename*, repeated custom X-* headers,
    // extra disposition params, media-type params ("codecs=vp8, opus", trailing ";"), and text/plain on text fields succeed
    for (const identityEncoding of ["binary", "8bit", "7bit", "BINARY", "8Bit", "7BIT"]) {
      const okIdentity = buildMultipart(boundary, [
        {
          rawDisposition: `Content-Disposition: form-data; name="file"; filename="clip.webm"; filename*=UTF-8''clip.webm; extra="1"; extra="2"`,
          contentType: "audio/webm; codecs=vp8, opus",
          extraHeaders: [
            `Content-Transfer-Encoding: ${identityEncoding}`,
            "X-Custom-Trace: first",
            "X-Custom-Trace: second",
          ],
          body: binaryAudio,
        },
        { name: "model", contentType: "text/plain; charset=utf-8;", body: "whisper-1" },
        { name: "response_format", contentType: "TEXT/PLAIN; charset=utf-8", body: "json" },
      ]);
      const parsedIdentity = parseTranscriptionMultipart(okIdentity.body, okIdentity.contentType);
      assert.deepEqual(parsedIdentity.audioBytes, binaryAudio);
      assert.equal(parsedIdentity.canonicalMime, "audio/webm");
      assert.equal(parsedIdentity.extension, "webm");
      assert.equal(parsedIdentity.model, "whisper-1");
      assert.equal(parsedIdentity.responseFormat, "json");
    }

    // Duplicate Content-Disposition / Content-Type part headers and duplicate name / filename disposition params still reject
    const dupPartCt = buildMultipart(boundary, [
      {
        name: "file",
        filename: "a.wav",
        contentType: "audio/wav",
        extraHeaders: ["content-type: audio/wav"],
        body: "123",
      },
    ]);
    assert.throws(() => parseTranscriptionMultipart(dupPartCt.body, dupPartCt.contentType), ChatGPTOAuthInvalidRequestError);

    const dupPartCd = buildMultipart(boundary, [
      {
        name: "file",
        filename: "a.wav",
        contentType: "audio/wav",
        extraHeaders: ['Content-Disposition: form-data; name="file"; filename="a.wav"'],
        body: "123",
      },
    ]);
    assert.throws(() => parseTranscriptionMultipart(dupPartCd.body, dupPartCd.contentType), ChatGPTOAuthInvalidRequestError);

    for (const badDisp of [
      'Content-Disposition: form-data; name="file"; name="file"; filename="a.wav"',
      'Content-Disposition: form-data; name="file"; filename="a.wav"; filename="b.wav"',
    ]) {
      const dupDispParam = buildMultipart(boundary, [
        { rawDisposition: badDisp, contentType: "audio/wav", body: "123" },
      ]);
      assert.throws(() => parseTranscriptionMultipart(dupDispParam.body, dupDispParam.contentType), ChatGPTOAuthInvalidRequestError);
    }

    // Non-text/plain Content-Type on model or response_format rejects
    for (const field of ["model", "response_format"] as const) {
      for (const badTextCt of ["application/json", "audio/wav", "application/octet-stream"]) {
        const badTextPart = buildMultipart(boundary, [
          { name: "file", filename: "a.wav", contentType: "audio/wav", body: "123" },
          { name: field, contentType: badTextCt, body: field === "model" ? "whisper-1" : "json" },
        ]);
        assert.throws(() => parseTranscriptionMultipart(badTextPart.body, badTextPart.contentType), ChatGPTOAuthInvalidRequestError);
      }
    }

    // Trailing whitespace in filename ("clip.wav ") rejects
    const trailingSpaceFilename = buildMultipart(boundary, [
      { name: "file", filename: "clip.wav ", contentType: "audio/wav", body: "123" },
    ]);
    assert.throws(
      () => parseTranscriptionMultipart(trailingSpaceFilename.body, trailingSpaceFilename.contentType),
      ChatGPTOAuthInvalidRequestError,
    );
  });
});

describe("POST /v1/audio/transcriptions end-to-end", () => {
  it("proxies multipart audio to /backend-api/transcribe, refreshes on 401, and enforces 415/413/502 contracts", async () => {
    const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), "caa-transcribe-e2e-"));
    const authPath = path.join(tempDir, "auth.json");
    const claims = {
      "https://api.openai.com/auth": {
        chatgpt_account_id: "acct-transcribe-1",
        chatgpt_account_is_fedramp: true,
      },
    };
    const initialAccessToken = makeJwt({ exp: 9_999_999_999, ...claims });
    const refreshedAccessToken = makeJwt({ exp: 9_999_999_999, ...claims, refreshed: true });
    commitLoginCredentials(authPath, {
      access_token: initialAccessToken,
      refresh_token: "rt-transcribe-secret",
      id_token: makeJwt(claims),
    });

    let upstreamMode:
      | "ok"
      | "401_then_ok"
      | "redirect_302"
      | "rate_limit_429"
      | "oversized_content_length"
      | "oversized_stream"
      | "bad_json_shape" = "ok";
    let transcribeAttempts = 0;
    let lastUpstreamUrl = "";
    let lastUpstreamHeaders: Record<string, string | string[] | undefined> = {};
    let lastUpstreamBody = Buffer.alloc(0);

    const upstream = createServer(async (req: IncomingMessage, res: ServerResponse) => {
      const chunks: Buffer[] = [];
      for await (const chunk of req) chunks.push(chunk as Buffer);
      const body = Buffer.concat(chunks);

      if (req.method === "POST" && req.url === "/oauth/token") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ access_token: refreshedAccessToken }));
        return;
      }

      if (req.method === "POST" && req.url === "/backend-api/transcribe") {
        transcribeAttempts++;
        lastUpstreamUrl = req.url;
        lastUpstreamHeaders = req.headers;
        lastUpstreamBody = body;

        if (upstreamMode === "401_then_ok" && transcribeAttempts === 1) {
          res.writeHead(401, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ detail: "expired" }));
          return;
        }
        if (upstreamMode === "redirect_302") {
          res.writeHead(302, { Location: "https://example.test/login" });
          res.end();
          return;
        }
        if (upstreamMode === "rate_limit_429") {
          res.writeHead(429, {
            "Content-Type": "text/plain",
            "Retry-After": "9",
          });
          res.end(`rate limited for token ${refreshedAccessToken}`);
          return;
        }
        if (upstreamMode === "oversized_content_length") {
          const big = JSON.stringify({ text: "x".repeat(70 * 1024) });
          res.writeHead(200, {
            "Content-Type": "application/json",
            "Content-Length": String(Buffer.byteLength(big)),
          });
          res.end(big);
          return;
        }
        if (upstreamMode === "oversized_stream") {
          res.writeHead(200, { "Content-Type": "application/json" });
          res.write('{"text":"');
          res.write("y".repeat(65 * 1024));
          res.end('"}');
          return;
        }
        if (upstreamMode === "bad_json_shape") {
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ text: 12345, secret_transcript: "never-leak-this-transcript" }));
          return;
        }

        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ text: "Transcribed speech output" }));
        return;
      }

      res.writeHead(404).end();
    });

    await new Promise<void>((resolve) => upstream.listen(0, "127.0.0.1", resolve));
    const upstreamAddr = upstream.address();
    assert.ok(upstreamAddr && typeof upstreamAddr === "object");
    const upstreamOrigin = `http://127.0.0.1:${upstreamAddr.port}`;

    const prevRefreshOverride = process.env.CODEX_REFRESH_TOKEN_URL_OVERRIDE;
    process.env.CODEX_REFRESH_TOKEN_URL_OVERRIDE = `${upstreamOrigin}/oauth/token`;

    const provider = new ChatGPTOAuthProvider({
      baseUrl: `${upstreamOrigin}/backend-api/codex`,
      authJsonPath: authPath,
    });
    const app = createApp({
      provider,
      authPath,
      codexConfig: { codexHome: tempDir, configPath: path.join(tempDir, "config.toml") },
    });
    const apiServer = createServer(app);
    await new Promise<void>((resolve) => apiServer.listen(0, "127.0.0.1", resolve));
    const apiAddr = apiServer.address();
    assert.ok(apiAddr && typeof apiAddr === "object");
    const apiBase = `http://127.0.0.1:${apiAddr.port}`;

    try {
      // 1. 415 on non-multipart Content-Type
      const wrongCt = await fetch(`${apiBase}/v1/audio/transcriptions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: "whisper-1" }),
      });
      assert.equal(wrongCt.status, 415);
      assert.deepEqual(await wrongCt.json(), {
        error: {
          message: "request Content-Type must be multipart/form-data",
          type: "invalid_request_error",
          code: "invalid_request_error",
        },
      });
      // 1b. 400 on duplicate top-level Content-Type headers
      const sampleMultipart = buildMultipart("dup-ct-boundary", [
        { name: "file", filename: "clip.ogg", contentType: "application/ogg", body: Buffer.from([1, 2, 3]) },
      ]);
      for (const rawCtHeaders of [
        [sampleMultipart.contentType, sampleMultipart.contentType],
        ["application/json", sampleMultipart.contentType],
      ]) {
        const dupRes = await new Promise<{ status: number; body: unknown }>((resolve, reject) => {
          const req = httpRequest(
            `${apiBase}/v1/audio/transcriptions`,
            { method: "POST", headers: { "Content-Type": rawCtHeaders } },
            (res) => {
              const chunks: Buffer[] = [];
              res.on("data", (chunk: Buffer) => chunks.push(chunk));
              res.on("end", () => {
                resolve({
                  status: res.statusCode ?? 0,
                  body: JSON.parse(Buffer.concat(chunks).toString("utf8")),
                });
              });
            },
          );
          req.on("error", reject);
          req.end(sampleMultipart.body);
        });
        assert.equal(dupRes.status, 400);
        assert.deepEqual(dupRes.body, {
          error: {
            message: "request must not contain multiple Content-Type headers",
            type: "invalid_request_error",
            code: "invalid_request_error",
          },
        });
      }

      // 1c. 400 on non-text/plain Content-Type for text form fields and trailing-whitespace filename
      for (const badMultipart of [
        buildMultipart("bad-model-ct", [
          { name: "file", filename: "clip.ogg", contentType: "application/ogg", body: Buffer.from([1, 2, 3]) },
          { name: "model", contentType: "application/json", body: "whisper-1" },
        ]),
        buildMultipart("bad-fmt-ct", [
          { name: "file", filename: "clip.ogg", contentType: "application/ogg", body: Buffer.from([1, 2, 3]) },
          { name: "response_format", contentType: "application/json", body: "json" },
        ]),
        buildMultipart("bad-filename-space", [
          { name: "file", filename: "clip.wav ", contentType: "audio/wav", body: Buffer.from([1, 2, 3]) },
        ]),
      ]) {
        const badRes = await fetch(`${apiBase}/v1/audio/transcriptions`, {
          method: "POST",
          headers: { "Content-Type": badMultipart.contentType },
          body: new Uint8Array(badMultipart.body),
        });
        assert.equal(badRes.status, 400);
        const badJson = await badRes.json() as { error: { type: string } };
        assert.equal(badJson.error.type, "invalid_request_error");
      }

      // 2. Successful JSON transcription + verify upstream request wire format
      const audioPayload = Buffer.from([0x4f, 0x67, 0x67, 0x53, 0x00, 0xff, 0x10, 0x20]);
      const req1 = buildMultipart("client-boundary-1", [
        { name: "file", filename: "clip.ogg", contentType: "application/ogg", body: audioPayload },
        { name: "model", body: "whisper-1" },
      ]);
      const res1 = await fetch(`${apiBase}/v1/audio/transcriptions`, {
        method: "POST",
        headers: { "Content-Type": req1.contentType },
        body: new Uint8Array(req1.body),
      });
      assert.equal(res1.status, 200);
      assert.deepEqual(await res1.json(), { text: "Transcribed speech output" });
      assert.equal(lastUpstreamUrl, "/backend-api/transcribe");
      assert.equal(lastUpstreamHeaders["authorization"], `Bearer ${initialAccessToken}`);
      assert.equal(lastUpstreamHeaders["chatgpt-account-id"], "acct-transcribe-1");
      assert.equal(lastUpstreamHeaders["x-openai-fedramp"], "true");
      assert.equal(lastUpstreamHeaders["session-id"], undefined);
      const upstreamParsed = parseTranscriptionMultipart(
        lastUpstreamBody,
        String(lastUpstreamHeaders["content-type"]),
      );
      assert.deepEqual(upstreamParsed.audioBytes, audioPayload);
      assert.equal(upstreamParsed.canonicalMime, "audio/ogg");
      assert.equal(upstreamParsed.extension, "ogg");
      assert.equal(
        lastUpstreamBody.includes(Buffer.from('filename="audio.ogg";', "utf8"))
          || lastUpstreamBody.includes(Buffer.from('filename="audio.ogg"\r\n', "utf8")),
        true,
      );

      // 3. response_format=text + 401 -> OAuth refresh retry
      upstreamMode = "401_then_ok";
      transcribeAttempts = 0;
      const req2 = buildMultipart("client-boundary-2", [
        { name: "file", filename: "voice.m4a", contentType: "audio/x-m4a", body: audioPayload },
        { name: "model", body: "gpt-4o-mini-transcribe" },
        { name: "response_format", body: "text" },
      ]);
      const res2 = await fetch(`${apiBase}/v1/audio/transcriptions`, {
        method: "POST",
        headers: { "Content-Type": req2.contentType },
        body: new Uint8Array(req2.body),
      });
      assert.equal(res2.status, 200);
      assert.equal(res2.headers.get("content-type"), "text/plain; charset=utf-8");
      assert.equal(await res2.text(), "Transcribed speech output");
      assert.equal(transcribeAttempts, 2);
      assert.equal(lastUpstreamHeaders["authorization"], `Bearer ${refreshedAccessToken}`);

      // 4. 302 redirect rejected as 502 upstream_error
      upstreamMode = "redirect_302";
      const res302 = await fetch(`${apiBase}/v1/audio/transcriptions`, {
        method: "POST",
        headers: { "Content-Type": req1.contentType },
        body: new Uint8Array(req1.body),
      });
      assert.equal(res302.status, 502);
      const body302 = await res302.json() as { error: { type: string } };
      assert.equal(body302.error.type, "upstream_error");

      // 5. 429 preserves Retry-After and redacts tokens
      upstreamMode = "rate_limit_429";
      const res429 = await fetch(`${apiBase}/v1/audio/transcriptions`, {
        method: "POST",
        headers: { "Content-Type": req1.contentType },
        body: new Uint8Array(req1.body),
      });
      assert.equal(res429.status, 429);
      assert.equal(res429.headers.get("retry-after"), "9");
      const text429 = await res429.text();
      assert.equal(text429.includes(refreshedAccessToken), false);

      // 6. > 64 KiB upstream 200 JSON (Content-Length and chunked) & malformed JSON shape -> 502 without leaking transcript
      for (const mode of ["oversized_content_length", "oversized_stream", "bad_json_shape"] as const) {
        upstreamMode = mode;
        const res502 = await fetch(`${apiBase}/v1/audio/transcriptions`, {
          method: "POST",
          headers: { "Content-Type": req1.contentType },
          body: new Uint8Array(req1.body),
        });
        assert.equal(res502.status, 502, mode);
        const errText = await res502.text();
        assert.equal(errText.includes("never-leak-this-transcript"), false);
        const errJson = JSON.parse(errText) as { error: { type: string } };
        assert.equal(errJson.error.type, "upstream_protocol_error");
      }

      // 7. 413 when audio file exceeds 50 MiB (within 50 MiB + 64 KiB raw limit)
      upstreamMode = "ok";
      const overFile = buildMultipart("b413", [
        {
          name: "file",
          filename: "big.wav",
          contentType: "audio/wav",
          body: Buffer.alloc(MAX_AUDIO_FILE_BYTES + 1, 0x11),
        },
      ]);
      const res413File = await fetch(`${apiBase}/v1/audio/transcriptions`, {
        method: "POST",
        headers: { "Content-Type": overFile.contentType },
        body: new Uint8Array(overFile.body),
      });
      assert.equal(res413File.status, 413);
      assert.deepEqual(await res413File.json(), {
        error: {
          message: "audio file exceeds 50 MiB",
          type: "invalid_request_error",
          code: "invalid_request_error",
        },
      });

      // 8. 413 when raw request body exceeds 50 MiB + 64 KiB
      const overRaw = Buffer.alloc(MAX_TRANSCRIPTION_REQUEST_BYTES + 1024, 0x22);
      const res413Raw = await fetch(`${apiBase}/v1/audio/transcriptions`, {
        method: "POST",
        headers: { "Content-Type": "multipart/form-data; boundary=raw413" },
        body: new Uint8Array(overRaw),
      });
      assert.equal(res413Raw.status, 413);
      assert.deepEqual(await res413Raw.json(), {
        error: {
          message: "request body exceeds 50 MiB",
          type: "invalid_request_error",
          code: "invalid_request_error",
        },
      });
    } finally {
      if (prevRefreshOverride === undefined) delete process.env.CODEX_REFRESH_TOKEN_URL_OVERRIDE;
      else process.env.CODEX_REFRESH_TOKEN_URL_OVERRIDE = prevRefreshOverride;
      await new Promise<void>((resolve) => apiServer.close(() => resolve()));
      await new Promise<void>((resolve) => upstream.close(() => resolve()));
      fs.rmSync(tempDir, { recursive: true, force: true });
    }
  });
});

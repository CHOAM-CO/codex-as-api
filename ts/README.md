# codex-as-api

Use ChatGPT / Codex OAuth as a local OpenAI-compatible API server.

## Authentication

Credentials are stored separately in `~/.codex-as-api/auth.json`, or in
`auth.json` under `CODEX_AS_API_HOME`. `CODEX_AS_API_AUTH_PATH` explicitly
selects a different project store. The proxy does not automatically read or
import the Codex CLI credential file. Run only one server process per store.

Set a strong, independent `CODEX_AS_API_ADMIN_KEY` before starting the server;
management routes are disabled if it is unset. Use that key as a Bearer token
for `POST /auth/login` (empty body, `{}`, or `{"method":"browser"}`). Open the
returned `auth_url` in your browser; the server does not open it for you. The
browser returns to a local callback on 127.0.0.1:1455, or 1457 if needed. For
headless or remote login explicitly send `{"method":"device"}`, then open its
`verification_url` and enter its `user_code` yourself. Treat authorization URLs
and device codes as private. Poll `GET /auth/login/{id}` for `pending`, `succeeded`, `failed`,
`cancelled`, or `expired`; use `DELETE /auth/login/{id}` to cancel. A supplied
browser Origin must match the server's own scheme and host. All management
responses are `no-store`; do not send credentials or endpoint overrides to them.
`GET /auth/status` reports only local credential availability and does not
verify provider-side validity.

`login_storage_error` indicates the new login could not be stored.
`login_persistence_uncertain` means replacement occurred but durable storage
could not be confirmed; the new credentials may already be visible. Check local
status and retry login if needed rather than assuming the old store survived.
A failed or cancelled attempt does not automatically log out an existing user.
The store accepts a nested `tokens` object with `auth_mode` equal to `chatgpt`,
`null`, or absent. External `chatgptAuthTokens` files require a host refresh
bridge and are rejected rather than being refreshed or rewritten.

Set `CODEX_AS_API_ENCRYPTION_KEY` to a 32-byte key (64-character hex or strict
base64/base64url, such as `openssl rand -base64 32`) to encrypt `auth.json` at
rest with AES-256-GCM (`codex-as-api-auth-encrypted-v1`, wire-compatible across
Python, Rust, and TypeScript). When set, new logins and token refreshes write
the encrypted envelope and existing valid plaintext stores migrate on first
authenticated load (`GET /auth/status` remains read-only). A missing, wrong, or
malformed key fails closed with no plaintext fallback.

## Install and run

```bash
npm install -g codex-as-api
codex-as-api
```

The server listens on `127.0.0.1:18080` by default.

Model membership and capabilities come only from the authenticated Codex
`/models` response. `GET /v1/models` returns the current fresh catalog (including `created`, `reasoning.supported_efforts`, and `supports_reasoning`), and `GET /v1/models/{id}` retrieves a single catalog entry or returns `404 model_not_found`; no bundled, stale, or synthetic model entries are shipped. On `/v1/chat/completions`, `max_tokens` and `max_completion_tokens` are validated as positive integer compatibility hints, usage includes `completion_tokens_details.reasoning_tokens` when reported upstream, and browser-extension origins (`chrome-extension://`, `moz-extension://`, `safari-web-extension://`) receive CORS headers on API routes (never on `/auth` or `/auth/*`). `/health` returns `503` unless OAuth, catalog refresh, and effective-model resolution are ready.

`/v1/messages/count_tokens` bundles a dependency-free port of official
`tiktoken` `o200k_base` ordinary encoding, including the Unicode text split,
BPE merge logic, and rank data. No `tiktoken` package or runtime download is
required. The last upstream synchronization check was 2026-07-14 against
`tiktoken` 0.13.0 commit `08a5f3b2c987ada4fc5aa1f16c643c203fa8acaa`.

For configuration, supported endpoints, model behavior, and examples, see the [canonical GitHub documentation](https://github.com/CHOAM-CO/codex-as-api#readme).

`/v1/messages`, `/v1/messages/count_tokens`, and `/v1/messages/compact` accept Anthropic-shaped requests from any client. No Claude Code header is required. `max_tokens` and validated ephemeral `cache_control` are compatibility hints; Codex OAuth does not expose the matching output cap or cache TTL/breakpoints.

## Native Responses (v1.2.0)

`POST /v1/responses` alone accepts two SDK hints: a positive safe integer `max_output_tokens` and `prompt_cache_retention: "24h"`. The proxy lists supplied names in that order in `x-codex-as-api-ignored-fields` for JSON and SSE; neither hint is forwarded or enforced. Invalid values (including `null`), `store: true`, `temperature`, `max_tokens`, and `max_completion_tokens` return 400.

Append completed `output` unchanged before new input: keep `web_search_call`, assistant `phase`, reasoning summaries and ciphertext, and function IDs and arguments. A matching `function_call_output.output` array preserves ordered `input_text`, `input_image.image_url` and `input_audio.audio_url` (flat WAV data URI) parts. Check `GET /v1/models` for `input_modalities`, `comp_hash` and `use_responses_lite`. Set `responses_lite: false` for Classic; Lite rejects hosted search and explicit image detail including `auto`.

With `store: false`, `codex_metadata: false` and no metadata overrides, reuse a stable `prompt_cache_key` to populate `session-id`, `thread-id` and `x-client-request-id`. Eligible turns on the same socket send only `previous_response_id` and new input; HTTP and upgrade fallback retain the identity and send full history. A cache hit is not guaranteed.

## Identifier and cache behavior

| Input | `/v1/chat/completions` | `/v1/messages` |
|---|---|---|
| `client_metadata.session_id` | Forwarded, used as default cache affinity, and required by Codex metadata mode | Not used |
| `client_metadata.thread_id` | Codex metadata identity; root defaults to the session and an explicit child thread is preserved | Not used or synthesized |
| `prompt_cache_key` | Explicit value, then non-empty session ID, then omission | Explicit proxy extension, then hashed Claude Code session header |
| `previous_response_id` | 256-chain process-local, account-scoped replay; only matching WebSocket continuations send an ID upstream | Non-null values return HTTP 400 |
| `cache_control` | Not a Chat control | Validated as an Anthropic hint and stripped before Codex |

Claude Code's exact `x-claude-code-session-id` value is hashed as
`SHA-256("codex-as-api:claude-code-session:" + sessionId)` for cache affinity
and connection reuse. It is not converted to Codex session or thread metadata. Accepted
Anthropic cache hints use `type: "ephemeral"` with optional TTL `5m` or `1h`;
the private Codex transport cannot apply Anthropic breakpoint or TTL semantics.
This behavior was rechecked against Codex `0.153.3` at
`b1a547b1f73ce86205d9222ac19cff334b3b7a2e`; Claude Code compatibility was
last checked with `2.1.220`.

## Upstream transport

`CODEX_AS_API_TRANSPORT=auto` uses WebSockets for Chat, Messages and Responses with a session ID or cache key, falling back to HTTP SSE on upgrade failure. Use `ws` to disable fallback or `http` to force HTTP. Keyless requests always use HTTP. The `ChatGPTOAuthProvider` option `transport` overrides the environment.

When settings and history match the last completed turn, only the new input and previous response ID are uploaded. Other requests send full input. Call `provider.close()` at shutdown when embedding the provider.

To route outbound requests through `HTTPS_PROXY`, `HTTP_PROXY`, and `NO_PROXY` on Node.js (22.15+), set `NODE_USE_ENV_PROXY=1` together with `CODEX_AS_API_TRANSPORT=http` so all upstream traffic uses Node's proxy-aware `fetch` transport rather than direct WebSocket upgrades:

```bash
NODE_USE_ENV_PROXY=1 CODEX_AS_API_TRANSPORT=http \
HTTPS_PROXY=http://127.0.0.1:8080 NO_PROXY=localhost,127.0.0.1,::1 codex-as-api
```

## Client identity and hidden experimental models

Outbound Codex client identity follows the stable `latest` version of npm
`@openai/codex`, rather than the historical protocol reference above. Catalog
queries and request headers use the same resolved version.

The effective model catalog also explicitly includes the verified hidden models
`gpt-6-chat-thinking`, `gpt-reserve`, and `codex-auto-review`. **Their upstream
support can stop at any time. If one stops responding, [open an issue](https://github.com/CHOAM-CO/codex-as-api/issues)
with its ID and a sanitized error; we will remove the discontinued entry.** Never
post credentials. These experimental entries are not automatic defaults; current
live capability metadata takes precedence. See the repository README for observed
purposes and the basic authenticated conversation/tool/coding checks.

## Claude Code with GPT

Start `codex-as-api` with the desired live Codex model:

```bash
CODEX_AS_API_MODEL=gpt-5.6-terra codex-as-api
```

Then launch Claude Code with one live Codex model entry alongside the built-in Fable, Opus, Sonnet, and Haiku rows:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:18080 \
ANTHROPIC_AUTH_TOKEN=unused \
ANTHROPIC_CUSTOM_MODEL_OPTION=gpt-5.6-sol \
ANTHROPIC_CUSTOM_MODEL_OPTION_NAME='GPT-5.6 Sol' \
ANTHROPIC_CUSTOM_MODEL_OPTION_DESCRIPTION='GPT-5.6 Sol through codex-as-api' \
CLAUDE_CODE_ATTRIBUTION_HEADER=0 \
claude
```

Run `/model` and select **GPT-5.6 Sol**. Change `ANTHROPIC_CUSTOM_MODEL_OPTION` to another ID returned by `/v1/models` when needed. Any live Codex ID can also be selected directly with the same base URL and token variables, for example `ANTHROPIC_BASE_URL=http://127.0.0.1:18080 ANTHROPIC_AUTH_TOKEN=unused claude --model gpt-5.6-terra --effort high`.

Hosted Anthropic WebSearch (`web_search`, `web_search_20250305`, `web_search_20260209`)
is supported on Classic Responses and translates Codex `web_search_call` items (`search`,
`open_page`, and `find_in_page` actions) and sources into `server_tool_use` and
`web_search_tool_result` blocks (while rejecting
`blocked_domains`, `strict: true`, or explicit Responses Lite mode). WebFetch remains a client-side
auxiliary request; call-level disabled thinking wins over ambient effort and uses the selected model's least reasoning level (`none` when supported, otherwise the lowest advertised level). Explicit unsupported OpenAI effort requests still return 400.

Final responses require authoritative provider usage and a real
`response.completed` event. Function calls map to `tool_use`; otherwise a
missing, `null`, or `true` `end_turn` maps to `end_turn`, matching pinned Codex,
where only explicit `false` requests another sampling turn. A nonterminal
completion without a representable client tool call fails; after streaming
headers it produces an Anthropic `error` event without a successful
`message_stop`. The immediate `message_start` includes provisional numeric zero
usage counters so standard stream consumers can initialize; final cumulative
usage supplies the authoritative counts.

Generated direct-caller tool blocks and empty assistant content arrays can be
replayed. Malformed, null, or server-tool caller variants fail before transport.

If managed settings define an `availableModels` allowlist, include the exact custom option ID, such as `gpt-5.6-sol`, or Claude Code will hide or reject the GPT row.

The base URL applies to the entire Claude Code process. Built-in `claude-*` rows use the configured `CODEX_AS_API_MODEL` or the fresh catalog default; they do not contact Anthropic while the gateway variables are active. Unknown non-facade names are not routed to a default. Keep these variables out of global settings when a second, direct-Anthropic Claude Code process is required. See the [full Claude Code guide](https://github.com/CHOAM-CO/codex-as-api#using-with-claude-code) for routing details and current compatibility limits.

Summarized thinking exposes actual Codex summaries as unsigned `thinking`
blocks / `thinking_delta` content and the existing `codex_reasoning` extensions.
Omitted and disabled thinking suppress reasoning output. No signature is
fabricated. Valid Anthropic thinking history is validated and stripped during
replay. OpenAI Chat `reasoning_content` remains response-only.

## Audio transcription

`POST /v1/audio/transcriptions` proxies `multipart/form-data` audio uploads to the authenticated Codex `/backend-api/transcribe` endpoint (zero `ffmpeg` or external media dependencies).

- `file` (required): non-empty audio file up to 50 MiB in one of the 5 supported Codex formats: `wav`, `mp3`, `m4a`, `webm`, or `ogg`.
- `model` (optional compatibility hint): `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`, or `whisper-1` (never fabricated in `GET /v1/models`). `gpt-4o-transcribe-diarize` and unknown models return `400`.
- `response_format` (optional): `json` (default, `{"text": "..."}`) or `text` (`text/plain; charset=utf-8`). Formats requiring timestamps or diarization (`verbose_json`, `srt`, `vtt`, `diarized_json`) and unsupported fields (`language`, `prompt`, `temperature`, `stream`, `timestamp_granularities`, etc.) fail loud with `400`.

## Realtime voice (ChatGPT Live)

This runtime also proxies ChatGPT Live realtime voice over the same OAuth login.
`POST /v1/realtime/calls` takes a client-owned WebRTC SDP offer plus an optional
`session` object (`instructions`, `voice`, ...), returns the SDP answer as
`text/plain`, and mirrors the call id as `Location: /v1/realtime/calls/{call_id}`.
The client keeps the media plane; the proxy never relays audio.
`WS /v1/realtime/sideband/{call_id}` relays realtime events to
`wss://api.openai.com/v1/live/{call_id}` for headless clients such as a bot or an
observer attached to the same call.

The Python and Rust runtimes stay HTTP-only in this release. Realtime is a
TypeScript-only capability and is documented as such rather than claimed as
cross-runtime parity.

# Design Decision Agenda

This is the fixed repository-local agenda for design-affecting work.

## D-001: Identifier and cache semantics by facade

Status: APPROVED; CONTINUATION SCOPE AMENDED BY D-003

### Evidence

User words, verbatim:

> thread_id는 어디서 쓴느거고, session_id, prompt_cache_key, previous_response_id 는 어디서 쓰는건데? codex 랑 claude 각각 어디야? 지금 구현기준으로만 말해

> 이건 뭔데. cache_control이 애초에 뭔데

> 그럼 다시 수정계획. 특히 낡은거 고치는거까지

> 작업 후 새 버전 릴리즈 업데이트, pypi/npm/github 배포 모두 수행한다. 인증은 [$aside-browser](/Users/cayde/.agents/skills/aside-browser/SKILL.md) 에 등록된 인증 수단을 활용한다.

### Decision

- Remove process-global generated Codex session and thread identities.
- Use explicit `client_metadata.session_id` as the Codex session and default
  prompt-cache affinity. Preserve an explicit thread ID and otherwise use the
  session ID for the root thread.
- Keep Chat `previous_response_id` as bounded process-local HTTP history replay.
  Do not forward it to the private Codex HTTP request.
- Keep normal Anthropic Messages stateless. Reject a non-null
  `previous_response_id` and do not expose the nonstandard Chat `response_id`.
- Use Claude Code's session header only to derive a privacy-safe prompt cache
  key. Do not synthesize Codex metadata for Anthropic Messages.
- Accept Anthropic `cache_control` only as a validated compatibility hint and
  strip it before the Codex request. Do not claim Anthropic breakpoint or TTL
  semantics on a transport that cannot represent them.
- Update active documentation and tests to the current Codex and Claude Code
  behavior, then release the change to PyPI, npm, and GitHub.

### Rejected Alternatives

- Process-wide generated session/thread IDs: unrelated callers share identity.
- Treating `thread_id`, `previous_response_id`, and `prompt_cache_key` as aliases:
  the current Codex implementation assigns them different roles.
- Claiming that stripped Anthropic `cache_control` applies cache boundaries or
  TTLs: the private Codex request has no equivalent fields.

### Affected Components

- Python, TypeScript, and Rust request providers and Anthropic routes
- Cross-runtime request/transport tests
- `README.md`, `ts/README.md`, and `RELEASES.md`
- Python, npm, Rust, and GitHub release metadata

## D-002: Codex 0.147 compatibility and automated releases

Status: APPROVED; MODEL-CATALOG CLAUSES SUPERSEDED AND AUTH SCOPE AMENDED BY D-003

### Evidence

User words, verbatim:

> 바로고칠항목 다 고치자. 그리고 배포도 자동화 가능한가? 깃허브 actions로? 거기서 토큰 필요하거나 인증필요한거 정리해서 알려주고, 너는 작업 들어가

### Decision

- Align the bundled GPT-5.6 capability limits with the stable Codex 0.147
  catalog and derive the matching compact limit.
- Preserve upstream HTTP status semantics across Python, TypeScript, and Rust,
  including rate-limit and overload responses.
- Refresh OAuth credentials proactively and coalesce concurrent refreshes.
  Before refreshing after an unauthorized response, reload the credential file
  and reuse a matching credential update made by another request.
- Replace the startup npm lookup and moving CLI-version impersonation with a
  deterministic User-Agent that identifies both the validated Codex
  compatibility baseline and the `codex-as-api` package version.
- Add pinned, structured upstream contract fixtures and automated drift checks
  for the model catalog, Responses request surface, Responses Lite behavior,
  SSE usage, and relevant headers.
- Require a cross-runtime GitHub Actions test and package-build gate.
- Automate tag-based PyPI, npm, GitHub Packages, and GitHub Release publishing.
  Prefer registry-supported GitHub OIDC trusted publishing, use the repository
  `GITHUB_TOKEN` for same-repository GitHub publishing, and fail loudly when a
  required publisher or credential is not configured.
- Publish only after the tag and every package version agree and all tests and
  package checks pass.

### Rejected Alternatives

- Discover the newest npm Codex version at server startup: that version is not
  evidence that the private request contract was validated.
- Silently skip a registry publish when credentials are absent: a green release
  workflow must mean every configured release target completed.
- Replace the approved private HTTP facade with App Server, native Responses,
  or WebSocket lifecycle behavior as part of this compatibility update.
- Add live runtime model-catalog state before a separate design decision.

### Affected Components

- Python, TypeScript, and Rust authentication, providers, and HTTP servers
- Shared model capability data and version-pinned contract fixtures
- Cross-runtime tests and release metadata
- GitHub Actions CI and release workflows
- `README.md`, `ts/README.md`, and `RELEASES.md`

## D-003: Live model authority and fail-loud proxy semantics

Status: APPROVED

### Evidence

User words, verbatim:

> 수동 업데이트 안하게 가능한가? 모델 카탈로그 받는 API도 제공해야하지 않아?

> 정적 `model-capabilities.json`은 시작용 bootstrap과 보수적 fallback으로만 유지 이거 필요 한거야? 그냥 다 없애는게 낫지 않나?

> 불필요한 fallback이 있지 않은지, 필요없는데 과하게 동작하는 예외처리가 있는건 아닌지.

> 이거 다 고쳐야해. 앞선 내용 포함해서 모두 작업해줘. 배포까지

### Decision

- Treat the authenticated ChatGPT Codex `GET /models` response as the only
  runtime authority for model membership and model capabilities.
- Remove bundled model catalogs, hard-coded model and context defaults, unknown
  model metadata, stale-cache recovery, and bootstrap catalog data from every
  runtime package. Test-only fixtures are not runtime fallback data.
- Cache only fresh in-memory catalog snapshots for five minutes. Scope each
  snapshot to the authenticated account, backend base URL, and validated Codex
  client version; coalesce concurrent refreshes and invalidate on a changed
  `X-Models-Etag` response header.
- Resolve and validate the effective model before opening streaming response
  headers. Return explicit authentication, catalog-unavailable, model-not-found,
  request-validation, and upstream-protocol errors without substituting data.
- Expose every model in the authenticated fresh snapshot through `GET /v1/models`.
  Preserve upstream visibility and API-support metadata instead of inferring an
  additional local filter.
- Do not maintain public GPT model aliases. Requests use exact slugs from the
  fresh authenticated snapshot.
  Recognized `claude-*` compatibility names use the configured backend model
  from the same snapshot, or its catalog default when no backend is configured;
  arbitrary unknown names and unavailable configured models fail.
- Namespace process-local `previous_response_id` history by authenticated account
  so one account's content cannot be replayed under another account.
- Accept only the official nested `tokens` layout for managed ChatGPT auth.
  Reject root-level token aliases, noncanonical `auth_mode` aliases, and
  external-host `chatgptAuthTokens`; the standalone proxy has no host callback
  that can resolve or refresh externally owned credentials.
- Reject unsupported or malformed caller controls before transport and reject
  malformed upstream protocol data instead of dropping fields, inventing IDs,
  synthesizing values, or emitting placeholder signatures.
- For Anthropic JSON schema output, use pinned Codex's deterministic
  `codex_output_schema` transport label when the official Anthropic shape omits
  a name. This required wire label is not model data, an alias, or a recovery
  fallback; caller-supplied names are validated and never rewritten.
- Preserve the Anthropic typed distinction between an omitted field and
  explicit `null`. Accept `null` only for fields whose supported Anthropic type
  is nullable or for a separately documented private-transport no-op; reject
  it for non-nullable optional fields before transport.
- Accept Anthropic `max_tokens` and validated `cache_control` as client-neutral
  compatibility hints. Keep managed-ChatGPT OAuth refresh-once behavior and
  protocol-correct in-stream error events after response headers have begun.
- Reject Anthropic hosted WebSearch instead of fabricating its server-tool
  provenance from OpenAI hosted-search output. Require authoritative final
  usage and a real `response.completed`; derive terminal status from emitted
  tool calls and pinned Codex's `end_turn` semantics, where only explicit
  `false` is nonterminal. Send `message_start` immediately with provisional
  numeric zero usage, then authoritative cumulative usage in `message_delta`.
- Implement and verify the same behavior in Python, TypeScript, and Rust, then
  publish one versioned release to every configured registry and GitHub target.

### Rejected Alternatives

- Bundled or stale model data as a fallback when the authenticated catalog is
  unavailable.
- Routing arbitrary unknown model IDs to a configured default model.
- Reporting healthy readiness without valid authentication, a fresh catalog, and
  a valid effective model.
- Accepting unsupported controls as no-ops outside the explicitly approved
  Anthropic compatibility surface.
- Treating externally hosted ChatGPT auth tokens as locally refreshable OAuth
  credentials without the required external-host callback.
- Recovering malformed request or upstream data with fabricated IDs, empty
  objects, default roles, default completion reasons, or placeholder signatures.

### Affected Components

- Python, TypeScript, and Rust authentication, catalog, provider, and HTTP server
  modules
- Cross-runtime integration, error, package-content, and account-isolation tests
- `README.md`, `ts/README.md`, `RELEASES.md`, package metadata, and release
  workflows

## D-004: Realtime (ChatGPT Live) proxy scope

Status: APPROVED

### Evidence

User words, verbatim:

> codex-as-api 쪽에 realtime 프록시를 넣고 싶은 거면 그건 다른 작업이니 말해줘. -> 이거부터 하자

> 이 레포 내꺼니까, 필요하면 업데이트하고 배포하자

Verified wire evidence (2026-10-23): an OAuth-authenticated ChatGPT account
can create a realtime call only with `POST
https://chatgpt.com/backend-api/codex/realtime/calls?intent=quicksilver&architecture=avas`,
the `version` + `openai-alpha: quicksilver=v2` headers, one identity carried in
`x-session-id`/`session-id`/`thread-id`, and a session payload that does **not**
choose its own voice-session id. The returned SDP answer reaches ICE
`connected` and the `oai-events` data channel delivers `session.started`.
The server-side event sideband lives on `wss://api.openai.com/v1/live/{call_id}`,
not on the ChatGPT backend host.

### Decision

- Add `POST /v1/realtime/calls` and a sideband WebSocket relay
  (`/v1/realtime/sideband/{call_id}`) to the TypeScript runtime, because the
  consuming client (Scheherazade voice) is TypeScript.
- Keep the media plane client-owned: the client sends its own SDP offer and
  applies the returned answer, and the proxy never proxies RTP.
- Mint one call identity per request and send it as `x-session-id`,
  `session-id`, and `thread-id`; reject a caller-supplied voice-session id.
- Default to model `gpt-live-1-codex` and voice `cove`, forward
  `instructions`, and force `delegation: {type: "client"}` when the caller omits
  it.
- Relay sideband frames verbatim (text and binary) with OAuth headers only, and
  expose the OpenAI call id so a client can attach a codex app-server or another
  observer to the same call.
- Leave the Python and Rust runtimes HTTP-only in this release and state that
  difference in `README.md` and `RELEASES.md` rather than claiming parity.

### Rejected Alternatives

- Proxying RTP/media through the server: WebRTC belongs to the client, and a
  server-side media plane would add latency, codecs, and a second failure mode.
- Reusing the API-key realtime route (`https://api.openai.com/v1/realtime/calls`):
  it rejects ChatGPT OAuth credentials.
- Letting callers pick a voice-session id: the backend denies those calls.
- Sending the sideband through the ChatGPT backend host: that path is 403.
- Claiming a `model` request field: the live model is fixed by the call intent;
  the proxy rejects unknown top-level fields instead of ignoring them.

### Affected Components

- `ts/src/realtime.ts`, `ts/src/server.ts`, `ts/src/index.ts`, `ts/package.json`
- `ts/src/__tests__/realtime.test.ts`
- `README.md`, `ts/README.md`, `RELEASES.md`, package metadata

## D-005 — Client-neutral Anthropic compatibility (0.8.3)

Status: APPROVED FOR IMPLEMENTATION (2026-10-24)

The user reported valid Scheherazade requests being rejected and asked for an
independent Gemini 4 review, removal of unnecessary proxy restrictions, and a
0.8.3 release. The review identified client-identity gates, missing initial
stream usage, display handling, and disabled-thinking effort mapping.

### Decision

- Client identity does not determine whether valid Anthropic hints are accepted.
  Validate `max_tokens`, ephemeral `cache_control`, and client metadata for every
  client. The optional Claude session header only supplies cache affinity.
- Initial stream usage has numeric provisional zeros; final cumulative usage is
  authoritative. Preserve the disjoint cache accounting fixed in 0.8.2.
- Treat thinking display as an output choice: actual summary in standard
  thinking blocks/deltas for summarized, no reasoning output for omitted or
  disabled. Do not invent provider signatures. Validate and strip replayed
  thinking/redacted-thinking history when translating to Codex.
- Derived disabled-thinking effort uses the least reasoning supported by the
  selected catalog row. Explicit OpenAI effort requests retain exact validation.
- A Claude facade uses the configured Codex model, or the live catalog default
  if no backend is configured. Unknown non-facade models remain errors.
- Client-side tool streaming/loading hints do not become backend capabilities.
  Accept supported advisory hints without claiming native Anthropic lifecycle
  equivalence. Keep real execution/protocol validation and account isolation.

### Verification

The release requires the same request/response policies in Python, TypeScript,
and Rust, plus a smoke test through Scheherazade's installed engine serializer
and SSE consumer. A successful reviewer report is not a substitute for tests.

## D-006 — Encrypted OAuth store, OpenAI client compatibility, and official Codex audio transcription (1.1.0)

Status: APPROVED FOR IMPLEMENTATION (2026-12-18)

### Evidence

User words, verbatim:

> 7번 -> 바로 머지 ㅇㅇ 다만 이것도 검토 및 정렬은 맞춰야해. 외부인 PR은 항상 이상한거 없나 빡세게 검토
> 8,9번 -> 파이썬/타입스크립트/러스트 동작 맞춰서 테스트 통과하면 머지
> 10/11번 -> 외부에 맞추는 PR은 안돼. 공식 코덱스 쪽 구현만 우리가 따로 업데이트 해서 1.1.0으로 내겠다 + 타 패키지 의존성을 별도 포맷 호환을 위해 덕지덕지 붙이는건 지양하고 있으니 이 PR은 반려하겠다고 코멘트 달아줘. 실제 작업도 그렇게 하면 되고. 1.1.0 준비해보자

### Decision

- **Optional AES-256-GCM credential-store encryption (Python, TypeScript, and Rust)**:
  When `CODEX_AS_API_ENCRYPTION_KEY` is set to a 32-byte key (64-character hex or strict base64/base64url), all three runtimes encrypt and decrypt `auth.json` using the shared `codex-as-api-auth-encrypted-v1` (`AES-256-GCM`, AAD `codex-as-api-auth-v1`, 12-byte random nonce) envelope, migrate plaintext files safely under lock on read, keep `GET /auth/status` read-only, validate the key at startup and read time, and fail closed without writing plaintext or echoing key material.
- **OpenAI client compatibility & model retrieval (amending D-003, all three runtimes)**:
  - Accept positive-integer `max_tokens` and `max_completion_tokens` (and explicit `null`) on `POST /v1/chat/completions` as validated compatibility hints without forwarding them to the private Codex transport. Other unsupported OpenAI controls (`temperature`, `top_p`, etc.) and `/v1/responses` / `/v1/compact` remain fail-loud.
  - Include `created` (Unix seconds), `reasoning.supported_efforts`, `reasoning.default_effort`, and `supports_reasoning` in `GET /v1/models`, and add `GET /v1/models/{id}` (authenticated live catalog lookup, `404 model_not_found` for unknown IDs).
  - Expose upstream `output_tokens_details.reasoning_tokens` as `completion_tokens_details.reasoning_tokens` on both streaming and non-streaming `/v1/chat/completions`.
  - Allow browser-extension-only CORS (`chrome-extension://`, `moz-extension://`, `safari-web-extension://` with strict authority validation), mirroring validated `Access-Control-Request-Headers` on `OPTIONS` preflight (so `Authorization` succeeds under WHATWG Fetch) and exposing `Retry-After` / `retry-after-ms`. Never attach CORS headers to `/auth/*` management routes or non-extension origins.
- **Official Codex CLI audio transcription (`POST /v1/audio/transcriptions`, all three runtimes)**:
  - Align directly with official OpenAI Codex CLI (`codex-rs/backend-client/src/client.rs` -> `POST https://chatgpt.com/backend-api/transcribe`, single multipart `file` part, redirects disabled, 2-attempt `401` refresh, bounded 64 KiB JSON `{"text": "..."}` response).
  - Zero external binary dependencies (no `ffmpeg`) and zero third-party multipart dependencies; enforce exact 5 Codex audio formats (`wav`, `mp3`, `m4a`, `webm`, `ogg`, up to 50 MiB).
  - Accept only `response_format` of `json` (default) or `text` and optional `model` compatibility hints (`gpt-4o-transcribe`, `gpt-4o-mini-transcribe`, `whisper-1`) without injecting synthetic audio models into `GET /v1/models`. Fail loud (`400`) on unsupported fields (`language`, `prompt`, `temperature`, `stream`, `timestamp_granularities`, etc.), unsupported formats, and fabricated formats (`verbose_json`, `srt`, `vtt`, `diarized_json`).

### Rejected Alternatives

- Pulling in external `ffmpeg` or third-party router shims (`cx/transcribe`, 11 hardcoded aliases, synthetic SSE streaming, or synthetic SRT/VTT duration fabrication).
- Applying `Access-Control-Allow-Headers: *` (fails WHATWG Fetch `Authorization` preflight) or exposing `/auth/*` management endpoints to CORS.


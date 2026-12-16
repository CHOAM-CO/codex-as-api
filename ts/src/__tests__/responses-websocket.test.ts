import * as assert from "node:assert/strict";
import { once } from "node:events";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createServer, type IncomingHttpHeaders, type Server } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { it, type TestContext } from "node:test";
import WebSocket, { WebSocketServer } from "ws";
import { ChatGPTOAuthProvider } from "../provider.js";
import { createApp } from "../server.js";

type Item = Record<string, unknown>;
type Frame = Item & { input: Item[]; previous_response_id?: string };
const model = "gpt-5.5";
const image = Buffer.alloc(256 * 1024, 123).toString("base64");
const imageUrl = `data:image/png;base64,${image}`;
const first = { role: "user", content: [{ type: "input_image", image_url: imageUrl }] };
const request = { model, promptCacheKey: "test-session", input: [first] };
const reasoning = {
  type: "reasoning", id: "rs_1", encrypted_content: "encrypted-a",
  summary: [{ type: "summary_text", text: "check" }],
};
const call = {
  type: "function_call", id: "fc_1", status: "completed", call_id: "call_1", name: "lookup",
  arguments: '{ "q": "hello", "count": 1 }',
};

function message(text: string) {
  return {
    type: "message", id: "msg_1", role: "assistant", status: "completed", phase: "final_answer",
    content: [{ type: "output_text", text, annotations: [], logprobs: [] }],
  };
}

function events(n: number, output: Item[] = [message(`hello ${n}`)]): Item[] {
  const id = `resp_${n}`;
  return [
    { type: "response.created", response: { id, status: "in_progress" } },
    ...output.flatMap(item => [
      ...(item.type === "message" ? [
        { type: "response.output_item.added", item: { ...item, status: "in_progress", content: [] } },
        { type: "response.output_text.delta", delta: (item.content as Item[])[0].text },
      ] : []),
      { type: "response.output_item.done", item },
    ]),
    { type: "response.completed", response: { id, output, status: "completed",
      usage: { input_tokens: 10, output_tokens: 2, total_tokens: 12 },
    } },
  ];
}

function jwt(payload: Item) {
  return `e30.${Buffer.from(JSON.stringify({ exp: 9999999999, ...payload })).toString("base64url")}.sig`;
}

function urlOf(server: Server): string {
  const address = server.address();
  assert.ok(address && typeof address === "object");
  return `http://127.0.0.1:${address.port}`;
}

async function fixture(t: TestContext, opts: {
  transport?: "auto" | "http" | "ws";
  timeout?: number;
  refuse?: (number | "timeout")[];
  reply?: (n: number, frame: Frame, socket: WebSocket) => Item[];
  etag?: string;
} = {}) {
  const directory = mkdtempSync(join(tmpdir(), "caa-responses-ws-"));
  const authPath = join(directory, "auth.json");
  const access = jwt({ version: 1 });
  const refreshed = jwt({ version: 2 });
  writeFileSync(authPath, JSON.stringify({ tokens: {
    access_token: access, refresh_token: "refresh-secret",
    id_token: jwt({ "https://api.openai.com/auth": { chatgpt_account_id: "test-account" } }),
  } }));
  const frames: Frame[] = [];
  const handshakes: IncomingHttpHeaders[] = [];
  const sockets: WebSocket[] = [];
  const posts: Item[] = [];
  const counts = { catalog: 0, refresh: 0 };
  const upstream = createServer(async (req, res) => {
    if (req.url?.startsWith("/codex/models?")) {
      counts.catalog++;
      res.writeHead(200, { ETag: "catalog-one" });
      res.end(JSON.stringify({ models: [model, "gpt-other"].map(slug => ({
        slug, display_name: slug, description: null, default_reasoning_level: "low",
        supported_reasoning_levels: ["none", "low", "medium", "high", "xhigh"].map(effort => ({ effort, description: effort })),
        priority: 10, visibility: "list", supported_in_api: true, service_tiers: [],
        support_verbosity: true, default_verbosity: "low", supports_image_detail_original: true,
        context_window: 272000, max_context_window: 272000, input_modalities: ["text", "image"],
        use_responses_lite: false,
      })) }));
      return;
    }
    let body = "";
    for await (const chunk of req) body += chunk;
    if (req.url === "/refresh") {
      counts.refresh++;
      res.end(JSON.stringify({ access_token: refreshed }));
      return;
    }
    assert.equal(req.url, "/codex/responses");
    posts.push(JSON.parse(body));
    res.writeHead(200, { "Content-Type": "text/event-stream" });
    res.end(events(1).map(event => `data: ${JSON.stringify(event)}\n\n`).join(""));
  });
  const wss = new WebSocketServer({ noServer: true });
  wss.on("headers", headers => {
    if (opts.etag) headers.push(`x-models-etag: ${opts.etag}`);
  });
  upstream.on("upgrade", (req, socket, head) => {
    assert.equal(req.url, "/codex/responses");
    handshakes.push(req.headers);
    const refusal = opts.refuse?.shift();
    if (refusal === "timeout") {
      socket.on("end", () => socket.destroy());
      socket.resume();
      return;
    }
    if (refusal) {
      socket.end(`HTTP/1.1 ${refusal} Refused\r\nConnection: close\r\nContent-Length: 0\r\n\r\n`);
      return;
    }
    wss.handleUpgrade(req, socket, head, ws => {
      sockets.push(ws);
      ws.on("message", (data, binary) => {
        assert.equal(binary, false);
        const raw = data.toString();
        if (t.name.startsWith("/v1/")) t.diagnostic(`response.create: ${Buffer.byteLength(raw)} bytes`);
        const frame: Frame = JSON.parse(raw);
        const n = frames.push(frame);
        const output = opts.reply ? opts.reply(n, frame, ws) : events(n);
        for (const event of output) ws.send(JSON.stringify(event));
      });
    });
  });
  upstream.listen(0, "127.0.0.1");
  await once(upstream, "listening");
  const priorRefresh = process.env.CODEX_REFRESH_TOKEN_URL_OVERRIDE;
  process.env.CODEX_REFRESH_TOKEN_URL_OVERRIDE = `${urlOf(upstream)}/refresh`;
  const provider = new ChatGPTOAuthProvider({
    model, baseUrl: `${urlOf(upstream)}/codex`, authJsonPath: authPath,
    versionResolver: () => "0.164.0", transport: opts.transport, timeout: opts.timeout ?? 3000,
  });
  const app = createApp({ provider, model, authPath, codexConfig: {
    codexHome: directory, configPath: join(directory, "config.toml"),
  } });
  const server = app.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(async () => {
    if (priorRefresh === undefined) delete process.env.CODEX_REFRESH_TOKEN_URL_OVERRIDE;
    else process.env.CODEX_REFRESH_TOKEN_URL_OVERRIDE = priorRefresh;
    if (server.listening) await new Promise<void>(resolve => server.close(() => resolve()));
    await new Promise<void>(resolve => wss.close(() => resolve()));
    await new Promise<void>(resolve => upstream.close(() => resolve()));
    rmSync(directory, { recursive: true, force: true });
  });
  const post = async (route: string, body: Item) => {
    const response = await fetch(`${urlOf(server)}/v1/${route}`, {
      method: "POST", headers: {
        "Content-Type": "application/json",
        ...(route === "messages" ? { "x-claude-code-session-id": "claude-session" } : {}),
      }, body: JSON.stringify(body),
    });
    const result = await response.text();
    assert.equal(response.status, 200, result);
    return JSON.parse(result);
  };
  return { provider, post, frames, handshakes, sockets, posts, counts, access, refreshed, server };
}

function assertThreeTurns(frames: Frame[], handshakes: IncomingHttpHeaders[]) {
  assert.equal(handshakes.length, 1);
  assert.equal(frames.length, 3);
  const [headers] = handshakes;
  assert.equal(headers["openai-beta"], "responses_websockets=2026-02-06");
  assert.equal(headers.originator, "codex_cli_rs");
  assert.equal(headers["chatgpt-account-id"], "test-account");
  assert.match(headers["user-agent"]!, /0\.164\.0/);
  assert.equal(headers["session-id"], frames[0].prompt_cache_key);
  assert.equal(headers["x-client-request-id"], headers["thread-id"]);
  assert.ok(JSON.stringify(frames[0]).includes(image));
  assert.ok(!Object.hasOwn(frames[0], "previous_response_id"));
  for (const [i, frame] of frames.entries()) {
    assert.equal(frame.type, "response.create");
    assert.equal(frame.stream, true);
    assert.equal(frame.store, false);
    if (!i) continue;
    assert.equal(frame.previous_response_id, `resp_${i}`);
    assert.equal(frame.input.length, 1);
    assert.ok(!JSON.stringify(frame).includes("base64"));
  }
}

it("/v1/messages: replays signed thinking, tool_use and text, sending only tool_result and follow-up", async t => {
  const { post, frames, handshakes } = await fixture(t, {
    reply: n => n === 1 ? events(n, [{ ...reasoning, status: "completed" }, message("checking"), call]) : events(n),
  });
  const messages: Item[] = [{ role: "user", content: [
    { type: "image", source: { type: "base64", media_type: "image/png", data: image } },
    { type: "text", text: "look" },
  ] }];
  const run = () => post("messages", {
    model: "claude-sonnet-4-6", system: "help", messages, max_tokens: 8192, thinking: { type: "adaptive" },
    tools: [{ name: "lookup", description: "Lookup", input_schema: { type: "object" } }],
  });
  const a = await run();
  assert.ok(a.content[0].signature);
  assert.equal(a.content[1].text, "checking");
  assert.equal(a.content[2].type, "tool_use");
  messages.push({ role: "assistant", content: a.content }, { role: "user", content: [
    { type: "tool_result", tool_use_id: a.content[2].id, content: "found" },
  ] });
  const b = await run();
  messages.push({ role: "assistant", content: b.content }, { role: "user", content: "again" });
  await run();
  assertThreeTurns(frames, handshakes);
  assert.deepEqual(frames[1].input, [{ type: "function_call_output", call_id: "call_1", output: "found" }]);
  assert.deepEqual(frames[2].input[0].content, [{ type: "input_text", text: "again" }]);
});

it("/v1/chat/completions: a single socket carries three image-chat turns", async t => {
  const { post, frames, handshakes } = await fixture(t);
  const messages: Item[] = [{ role: "user", content: [{ type: "image_url", image_url: { url: imageUrl } }] }];
  for (let i = 1; i <= 3; i++) {
    const result = await post("chat/completions", { model, messages, prompt_cache_key: "chat" });
    messages.push(result.choices[0].message, { role: "user", content: `next ${i}` });
  }
  assertThreeTurns(frames, handshakes);
  assert.deepEqual(frames[2].input[0].content, [{ type: "input_text", text: "next 2" }]);
});

it("/v1/responses: explicit IDs expand locally but use deltas on the Lite socket", async t => {
  const { post, frames, handshakes } = await fixture(t, { transport: "ws" });
  let previous_response_id;
  for (let i = 1; i <= 3; i++) {
    const result = await post("responses", {
      model, input: i === 1 ? [first] : `next ${i}`, previous_response_id,
      responses_lite: true, client_metadata: { session_id: "responses", thread_id: "thread" },
    });
    previous_response_id = result.id;
  }
  assertThreeTurns(frames, handshakes);
  assert.equal(handshakes[0]["thread-id"], "thread");
  assert.equal((frames[0].client_metadata as Item).ws_request_header_x_openai_internal_codex_responses_lite, "true");
  assert.deepEqual(frames[1].input[0].content, [{ type: "input_text", text: "next 2" }]);
});

it("requires exact input, assistant text, encrypted reasoning, tool arguments, and non-input properties", async t => {
  const { provider, frames } = await fixture(t, { reply: n => events(n, [reasoning, message("old"), call]) });
  const replay = [reasoning, message("old"), call];
  const follow = { role: "user", content: "next" };
  const input = [first, ...replay, follow];
  await provider.createResponse(request);
  await provider.createResponse({ ...request, input: [
    first, reasoning, message("old"), { ...call, arguments: '{"count":1,"q":"hello"}' }, follow,
  ] });
  assert.equal(frames[1].previous_response_id, "resp_1");
  for (const change of [
    { input: [follow] },
    { input: [{ ...first, content: [{ type: "input_image", image_url: `${imageUrl}AAAA` }] }, ...replay, follow] },
    { input: [first, reasoning, message("edited"), call, follow] },
    { input: [first, { ...reasoning, encrypted_content: "encrypted-b" }, message("old"), call, follow] },
    { input: [first, reasoning, message("old"), { ...call, arguments: '{"q":"edited"}' }, follow] },
    { instructions: "new system prompt" }, { model: "gpt-other" },
    { tools: [{ type: "function", name: "other", parameters: { type: "object" } }] },
    { responsesLite: true }, { subagent: "review" }, { parallelToolCalls: true },
    { clientMetadata: { tag: "edited" } }, { reasoningEffort: "high" },
  ]) {
    await provider.createResponse(request);
    await provider.createResponse({ ...request, input, ...change });
    const frame = frames.at(-1)!;
    assert.equal(frame.previous_response_id, undefined);
    assert.ok(frame.input.length >= (change.input ?? input).length);
  }
});

it("reconnects after idle disconnect, then retries a rejected continuation only once with full input", async t => {
  const { provider, frames, sockets, handshakes, posts } = await fixture(t, {
    reply: n => n === 3 ? [{ type: "error", status: 400, error: { code: "previous_response_not_found" } }] : events(n),
  });
  await provider.createResponse(request);
  sockets[0].close();
  await once(sockets[0], "close");
  await provider.createResponse({ ...request, previousResponseId: "resp_1", input: "next" });
  const result = await provider.createResponse({ ...request, previousResponseId: "resp_2", input: "again" });
  assert.equal(result.id, "resp_4");
  assert.equal(handshakes.length, 2);
  assert.deepEqual(frames.map(frame => frame.previous_response_id), [undefined, undefined, "resp_2", undefined]);
  assert.deepEqual(frames.map(frame => frame.input.length), [1, 3, 1, 5]);
  assert.ok(JSON.stringify(frames[3]).includes(image));
  assert.equal(posts.length, 0);
});

for (const status of [426, 502, "timeout"] as const) {
  it(`auto falls back to HTTP SSE on upgrade ${status}`, async t => {
    const { provider, posts, handshakes } = await fixture(t, { refuse: [status], timeout: 500 });
    assert.equal((await provider.createResponse(request)).output_text, "hello 1");
    assert.equal(handshakes.length, 1);
    assert.equal(posts.length, 1);
    assert.equal(posts[0].previous_response_id, undefined);
    assert.ok(JSON.stringify(posts[0]).includes(image));
  });
}

it("refreshes a 401 once and retries the upgrade with the new token; honors catalog invalidation", async t => {
  const { provider, counts, posts, handshakes, access, refreshed } = await fixture(t, {
    refuse: [401], etag: "catalog-two",
  });
  await provider.createResponse(request);
  await provider.prepareModel(model);
  assert.deepEqual(handshakes.map(h => h.authorization), [`Bearer ${access}`, `Bearer ${refreshed}`]);
  assert.deepEqual(counts, { refresh: 1, catalog: 2 });
  assert.equal(posts.length, 0);
});

it("aborts a streaming socket without falling back or retaining the chain", async t => {
  const { provider, sockets, posts } = await fixture(t, { reply: () => events(1).slice(0, 3) });
  const controller = new AbortController();
  const stream = await provider.createResponsesStream({ ...request, signal: controller.signal });
  await stream.next();
  const closed = once(sockets[0], "close");
  controller.abort();
  await assert.rejects(stream.next());
  await closed;
  assert.equal(posts.length, 0);
});

it("isolates concurrent requests for a session, and provider.close ends active and idle sockets", async t => {
  const { provider, sockets, frames } = await fixture(t, { reply: n => n === 1 ? events(n).slice(0, 1) : events(n) });
  const first = await provider.createResponsesStream(request);
  assert.equal((await first.next()).value.type, "response.created");
  assert.equal((await provider.createResponse(request)).id, "resp_2");
  assert.equal(sockets.length, 2);
  assert.equal(frames.length, 2);
  const closed = Promise.all(sockets.map(socket => once(socket, "close")));
  provider.close();
  await assert.rejects(first.next());
  await closed;
});

it("server shutdown evicts warm connections; keyless requests stay on HTTP", async t => {
  const { provider, posts, sockets, server } = await fixture(t);
  await provider.createResponse({ model, input: "keyless" });
  await provider.createResponse(request);
  assert.equal(posts.length, 1);
  assert.equal(sockets.length, 1);
  const closed = once(sockets[0], "close");
  server.close();
  await closed;
});

it("does not replay after output or expose credentials from upstream stream errors", async t => {
  const { provider, frames, posts } = await fixture(t, {
    reply: n => n === 1 ? events(n) : [
      ...events(n).slice(0, 3),
      { type: "response.failed", response: { error: { code: "previous_response_not_found", message: "failed refresh-secret test-account" } } },
    ],
  });
  await provider.createResponse(request);
  await assert.rejects(provider.createResponse({ ...request, previousResponseId: "resp_1", input: "again" }), err => {
    assert.doesNotMatch(String(err), /refresh-secret|test-account/);
    assert.match(String(err), /failed/);
    return true;
  });
  assert.equal(frames.length, 2);
  assert.equal(posts.length, 0);
});

it("hides a rejected response prelude and echoes turn routing only on the full-input retry", async t => {
  const { provider, frames } = await fixture(t, {
    reply: n => n === 2 ? [
      { type: "response.metadata", headers: { "x-codex-turn-state": "retry-only" } },
      { type: "response.created", response: { id: "rejected" } },
      { type: "response.failed", response: { error: { param: "previous_response_id", message: "expired" } } },
    ] : events(n),
  });
  await provider.createResponse(request);
  const stream = await provider.createResponsesStream({ ...request, previousResponseId: "resp_1", input: "next" });
  const observed = [];
  for await (const event of stream) observed.push(event);
  assert.deepEqual(observed.map(event => event.type), events(3).map(event => event.type));
  assert.equal((frames[2].client_metadata as Item)["x-codex-turn-state"], "retry-only");
  assert.equal(frames[2].previous_response_id, undefined);
  await provider.createResponse({ ...request, previousResponseId: "resp_3", input: "again" });
  assert.equal(frames[3].previous_response_id, "resp_3");
  assert.equal(frames[3].client_metadata, undefined);
});

it("never falls back on a second 401 or refreshes twice", async t => {
  const { provider, counts, posts, handshakes } = await fixture(t, { refuse: [401, 401] });
  await assert.rejects(provider.createResponse(request), { status: 401 });
  assert.equal(counts.refresh, 1);
  assert.equal(handshakes.length, 2);
  assert.equal(posts.length, 0);
});

it("keeps forced ws and http distinct and gives constructor settings precedence", async t => {
  const previous = process.env.CODEX_AS_API_TRANSPORT;
  process.env.CODEX_AS_API_TRANSPORT = "http";
  try {
    await t.test("http from environment", async t => {
      const { provider, posts, handshakes } = await fixture(t);
      await provider.createResponse(request);
      assert.equal(posts.length, 1);
      assert.equal(handshakes.length, 0);
    });
    await t.test("ws from constructor", async t => {
      const { provider, posts } = await fixture(t, { transport: "ws", refuse: [426] });
      await assert.rejects(provider.createResponse(request), { status: 426 });
      assert.equal(posts.length, 0);
    });
  } finally {
    if (previous === undefined) delete process.env.CODEX_AS_API_TRANSPORT;
    else process.env.CODEX_AS_API_TRANSPORT = previous;
  }
});

it("evicts the least recently used socket rather than a recently reused one", async t => {
  const { provider, sockets } = await fixture(t);
  const run = (n: number) => provider.createResponse({ model, input: "hi", promptCacheKey: `s-${n}` });
  for (let i = 0; i < 32; i++) await run(i);
  await run(0);
  const closed = once(sockets[1], "close");
  await run(32);
  await closed;
  assert.equal(sockets.length, 33);
  assert.equal(sockets[0].readyState, WebSocket.OPEN);
});

it("tears down a malformed stream without retry and preserves wrapped error status", async t => {
  const { provider, sockets, posts } = await fixture(t, {
    reply: n => n === 1 ? [{ type: "response.completed", response: {} }]
      : [{ type: "error", status: 429, error: { message: "limited refresh-secret" } }],
  });
  await assert.rejects(provider.createResponse(request), /response.id/);
  await assert.rejects(provider.createResponse(request), { status: 429 });
  assert.equal(sockets.length, 2);
  assert.equal(posts.length, 0);
});

import * as assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { getEventListeners, once } from "node:events";
import { Session } from "node:inspector";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer, request as httpRequest, type IncomingHttpHeaders, type IncomingMessage, type Server } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { it, type TestContext } from "node:test";
import { inspect, promisify } from "node:util";
import WebSocket, { WebSocketServer } from "ws";
import { ChatGPTOAuthProtocolError } from "../auth.js";
import { MessageRole } from "../messages.js";
import { LITE_HEADER_NAME } from "../model-capabilities.js";
import { ChatGPTOAuthProvider, normalizeNativeResponsesInput } from "../provider.js";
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
  media?: boolean;
  catalogGate?: (socket: IncomingMessage["socket"]) => Promise<void>;
  timeout?: number;
  refuse?: (number | "timeout")[];
  reply?: (n: number, frame: Frame, socket: WebSocket) => Item[];
  httpEvents?: Item[];
  httpBody?: Buffer;
  httpStatus?: number;
  etag?: string;
  maxBytes?: number;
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
  const wire: string[] = [];
  const handshakes: IncomingHttpHeaders[] = [];
  const sockets: WebSocket[] = [];
  const posts: Item[] = [];
  const postHeaders: IncomingHttpHeaders[] = [];
  const counts = { catalog: 0, refresh: 0 };
  const upstream = createServer(async (req, res) => {
    if (req.url?.startsWith("/codex/models?")) {
      counts.catalog++;
      if (opts.catalogGate) await opts.catalogGate(req.socket);
      res.writeHead(200, { ETag: "catalog-one" });
      res.end(JSON.stringify({ models: [model, "gpt-other", "gpt-5.4"].map(slug => ({
        slug, display_name: slug, description: null, default_reasoning_level: "low",
        supported_reasoning_levels: ["none", "low", "medium", "high", "xhigh"].map(effort => ({ effort, description: effort })),
        priority: 10, visibility: "list", supported_in_api: true, service_tiers: [],
        support_verbosity: true, default_verbosity: "low", supports_image_detail_original: true,
        context_window: 272000, max_context_window: 272000,
        input_modalities: opts.media && slug === model ? ["text", "image", "audio"] : ["text", "image"],
        use_responses_lite: !!opts.media, comp_hash: `revision-${counts.catalog}`,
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
    wire.push(body);
    posts.push(JSON.parse(body));
    postHeaders.push(req.headers);
    if (opts.httpStatus) {
      res.writeHead(opts.httpStatus, { "Retry-After": "23" });
      res.end("upstream rejected request");
      return;
    }
    res.writeHead(200, { "Content-Type": "text/event-stream" });
    res.end(opts.httpBody ?? (opts.httpEvents ?? events(1)).map(event => `data: ${JSON.stringify(event)}\n\n`).join(""));
  });
  const wss = new WebSocketServer({ noServer: true });
  wss.on("headers", headers => {
    if (opts.etag) headers.push(`x-models-etag: ${opts.etag}`);
    if (opts.maxBytes) headers.push(`X-Codex-WebSocket-Max-Message-Bytes: ${opts.maxBytes}`);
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
      socket.end(`HTTP/1.1 ${refusal} Refused\r\nRetry-After: 23\r\nConnection: close\r\nContent-Length: 0\r\n\r\n`);
      return;
    }
    wss.handleUpgrade(req, socket, head, ws => {
      sockets.push(ws);
      ws.on("message", (data, binary) => {
        assert.equal(binary, false);
        const raw = data.toString();
        if (t.name.startsWith("/v1/")) t.diagnostic(`response.create: ${Buffer.byteLength(raw)} bytes`);
        wire.push(raw);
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
  const post = async (route: string, body: Item | string) => {
    const response = await fetch(`${urlOf(server)}/v1/${route}`, {
      method: "POST", headers: {
        "Content-Type": "application/json",
        ...(route === "messages" ? { "x-claude-code-session-id": "claude-session" } : {}),
      }, body: typeof body === "string" ? body : JSON.stringify(body),
    });
    const result = await response.text();
    assert.equal(response.status, 200, result);
    return JSON.parse(result);
  };
  return { provider, post, frames, wire, handshakes, sockets, posts, postHeaders, counts, access, refreshed, server,
    baseUrl: `${urlOf(upstream)}/codex`, authPath };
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

it("keeps neither the messages image nor instructions on the idle socket", async t => {
  const { provider, post, frames } = await fixture(t);
  const system = "unique system instructions for this turn";
  await post("messages", {
    model, max_tokens: 128, system, messages: [{ role: "user", content: [
      { type: "image", source: { type: "base64", media_type: "image/png", data: image } },
    ] }],
  });
  assert.ok(JSON.stringify(frames[0].input).includes(image));
  assert.equal(frames[0].instructions, system);
  const retained = inspect(provider, { depth: null, maxStringLength: null });
  assert.ok(!retained.includes(image));
  assert.ok(!retained.includes(system));
});

it("sends full input instead of continuing a messages-only ID on responses", async t => {
  const { post, server, frames, handshakes } = await fixture(t);
  const opts = { model, prompt_cache_key: "shared" };
  await post("messages", { ...opts, max_tokens: 128, messages: [{ role: "user", content: "hello" }] });
  const rejected = await sendNative(server, { ...opts, previous_response_id: "resp_1", input: "next" });
  assert.equal(rejected.status, 400);
  assert.match(await rejected.text(), /unknown or has been evicted/);
  const input = [...frames[0].input, message("hello 1"), ...frames[0].input];
  await post("responses", { ...opts, input });
  assert.equal(handshakes.length, 1);
  assert.equal(frames[1].previous_response_id, undefined);
  assert.deepEqual(frames[1].input, input);
});

it("sends full input when messages borrows a chat socket", async t => {
  const { post, frames, handshakes } = await fixture(t);
  const opts = { model, prompt_cache_key: "shared" };
  const user = { role: "user", content: "hello" };
  await post("chat/completions", { ...opts, messages: [user] });
  await post("messages", { ...opts, max_tokens: 128, messages: [user, { role: "assistant", content: "hello 1" }, user] });
  assert.equal(handshakes.length, 1);
  assert.equal(frames[1].previous_response_id, undefined);
  assert.equal(frames[1].input.length, 3);
});

it("sends full messages input after eviction on a warm socket", async t => {
  const { post, frames, handshakes } = await fixture(t);
  const user = { role: "user", content: "hello" };
  const opts = { model, prompt_cache_key: "warm", max_tokens: 128, messages: [user] };
  const { content } = await post("messages", opts);
  for (let i = 0; i < 256; i++) await post("messages", { ...opts, prompt_cache_key: "other" });
  await post("messages", { ...opts, messages: [user, { role: "assistant", content }, user] });
  assert.equal(handshakes.length, 2);
  const frame = frames.at(-1)!;
  assert.equal(frame.previous_response_id, undefined);
  assert.deepEqual(frame.input, [
    ...frames[0].input,
    { type: "message", role: "assistant", content: [{ type: "output_text", text: "hello 1" }] },
    ...frames[0].input,
  ]);
});

for (const invalidation of ["eviction", "compatibility hash change"]) {
  it(`sends full input after ${invalidation} even on a warm socket`, async t => {
    const evicted = invalidation === "eviction";
    const { provider, frames, server, post } = await fixture(t, { etag: evicted ? undefined : "catalog-two" });
    const opts = { model, prompt_cache_key: "warm" };
    const { id, output } = await post("responses", { ...opts, input: "hello" });
    if (evicted) {
      for (let i = 0; i < 256; i++) await provider.createResponse({ model, promptCacheKey: "other", input: "other" });
    }
    const rejected = await sendNative(server, { ...opts, previous_response_id: id, input: "next" });
    assert.equal(rejected.status, 400);
    assert.match(await rejected.text(), evicted ? /evicted/ : /requires compaction/);
    const input = [...frames[0].input, ...output, ...frames[0].input];
    await post("responses", { ...opts, input });
    assert.equal(frames.at(-1)!.previous_response_id, undefined);
    assert.deepEqual(frames.at(-1)!.input, input);
  });
}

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

for (const api of ["responses", "chat"]) {
  it(`does not substitute an identical idle branch for an explicit ${api} response ID`, async t => {
    const { provider, frames } = await fixture(t, { reply: n => events(n, [message("same")]) });
    const send = async (previousResponseId?: string) => {
      const opts = { model, promptCacheKey: "branch", previousResponseId };
      if (api === "responses") await provider.createResponse({ ...opts, input: "hello" });
      else await provider.chat([{ role: MessageRole.USER, content: "hello" }], opts);
    };
    await send();
    await send();
    await send("resp_1");
    assert.equal(frames[2].previous_response_id, undefined);
    assert.deepEqual(frames[2].input, [...frames[0].input, message("same"), ...frames[0].input]);
  });
}

it("keeps the parent socket warm across a child thread in the same session", async t => {
  const { provider, frames, handshakes } = await fixture(t);
  await provider.createResponse(request);
  await provider.createResponse({ ...request, clientMetadata: { thread_id: "child" } });
  await provider.createResponse({ ...request, previousResponseId: "resp_1", input: "next" });
  assert.deepEqual(handshakes.map(h => h["thread-id"]), [request.promptCacheKey, "child"]);
  assert.equal(frames[2].previous_response_id, "resp_1");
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
    if (change.model) {
      assert.deepEqual(frame.input, normalizeNativeResponsesInput([first, message("old"), call, follow]));
    } else {
      assert.ok(frame.input.length >= (change.input ?? input).length);
    }
  }
});

for (const transport of ["http", "ws"] as const) {
  it(`preserves numeric schema key order on ${transport} and compares the exact prefix`, async t => {
    const { post, wire, frames, handshakes } = await fixture(t, { transport });
    const original = '{"z":{},"10":{},"2":{},"a":{}}';
    const changed = '{"z":{},"2":{},"10":{},"a":{}}';
    const send = (properties: string, previous_response_id?: string) => post("responses", JSON.stringify({
      model, prompt_cache_key: "ordered", input: "hello", previous_response_id,
      tools: [{ type: "function", name: "lookup", parameters: { type: "object", properties: {} } }],
    }).replace('"properties":{}', `"properties":${properties}`));
    const first = await send(original);
    const second = await send(changed, first.id);
    if (transport === "ws") {
      await send(changed, second.id);
      assert.equal(handshakes.length, 1);
      assert.deepEqual(frames.map(f => f.previous_response_id), [undefined, undefined, second.id]);
      assert.equal(frames[1].input.length, 3);
    }
    assert.ok(wire[0].includes(original));
    assert.ok(wire[1].includes(changed));
  });

  it(`preserves numeric output key order in ${transport} JSON, SSE and replay`, async t => {
    const metadata = '{"z":0,"10":1,"2":2,"a":3}';
    const output = [{ ...message("ok"), internal_chat_message_metadata_passthrough: "META" }];
    const frames = events(1, output).map(event => JSON.stringify(event).replace('"META"', metadata));
    const { server, wire } = await fixture(t, {
      transport, httpBody: Buffer.from(frames.map(frame => `data: ${frame}\n\n`).join("")),
      reply: (_n, _frame, socket) => {
        for (const frame of frames) socket.send(frame);
        return [];
      },
    });
    const first = await sendNative(server, { model, input: "hello", prompt_cache_key: "first" });
    const json = await first.text();
    assert.equal(first.status, 200, json);
    const second = await sendNative(server, {
      model, input: "next", previous_response_id: "resp_1", prompt_cache_key: "second", stream: true,
    });
    const sse = await second.text();
    assert.equal(second.status, 200, sse);
    assert.ok(json.includes(metadata), json);
    assert.ok(sse.includes(metadata), sse);
    assert.ok(wire[1].includes(metadata), wire[1]);
  });

  for (const consumer of ["createResponse", "for await", "await next"]) {
    it(`keeps ${transport} ${consumer} alive across GC during a pending read`, { timeout: 2500 }, async t => {
      let ready!: () => void;
      const waiting = new Promise<void>(resolve => { ready = resolve; });
      const { provider, sockets } = await fixture(t, {
        transport, reply: () => { ready(); return []; },
      });
      const prepared = await provider.prepareModel(model);
      const store = provider["responseChains"];
      store.commit(prepared, "parent", store.resolve([], undefined, prepared), [reasoning]);
      const entry = [...store["reasoning"].values()][0];
      let source!: ReadableStreamDefaultController<Uint8Array>;
      if (transport === "http") {
        const body = new ReadableStream<Uint8Array>({ start(c) { source = c; } });
        t.mock.method(globalThis, "fetch", async () => { ready(); return new Response(body); });
      }
      const options = { model, input: "hello", promptCacheKey: "gc", previousResponseId: "parent" };
      async function consume() {
        if (consumer === "createResponse") return (await provider.createResponse(options)).id;
        const stream = await provider.createResponsesStream(options);
        if (consumer === "await next") return (await stream.next()).value.response.id;
        for await (const event of stream) return (event.response as Item).id;
      }
      const result = consume();
      await waiting;
      const session = new Session();
      session.connect();
      t.after(() => session.disconnect());
      for (let i = 0; i < 4; i++) {
        await new Promise<void>(resolve => setImmediate(resolve));
        session.post("HeapProfiler.collectGarbage");
      }
      assert.equal(entry.inFlight, 1);
      const done = JSON.stringify(events(1, []).at(-1));
      if (transport === "http") source.enqueue(Buffer.from(`data: ${done}\n\n`));
      else sockets[0].send(done);
      assert.equal(await result, "resp_1");
      assert.equal(entry.inFlight, 0);
      assert.equal(entry.liveChains, 2);
    });
  }

  for (const action of ["abort", "return", "throw", "drop paused", "drop pending", "keep pending"]) {
    it(`releases a started ${transport} stream on ${action} while its AbortSignal stays alive`, async t => {
      const created = events(1)[0];
      const { provider, sockets } = await fixture(t, { transport, reply: () => [created], timeout: 30000 });
      const prepared = await provider.prepareModel(model);
      const store = provider["responseChains"];
      store.commit(prepared, "parent", store.resolve([], undefined, prepared), [reasoning]);
      const entry = [...store["reasoning"].values()][0];
      const controller = new AbortController();
      const { signal } = controller;
      const active = provider["sockets"]["active"];
      let body: ReadableStream | undefined;
      if (transport === "http") {
        body = new ReadableStream({
          start(c) { c.enqueue(Buffer.from(`data: ${JSON.stringify(created)}\n\n`)); },
        });
        t.mock.method(globalThis, "fetch", async () => new Response(body));
      }
      const start = async () => {
        const stream = await provider.createResponsesStream({
          model, input: "hello", promptCacheKey: "session", previousResponseId: "parent", signal,
        });
        assert.equal((await stream.next()).value.type, "response.created");
        assert.equal(entry.inFlight, 1);
        assert.ok(body?.locked || active.size);
        if (action === "abort" || action === "return" || action === "throw") return { stream };
        if (action === "keep pending") return { pending: stream.next() };
        if (action === "drop pending") void stream.next();
      };
      const retained = await start();
      const closed = transport === "ws" ? once(sockets[0], "close") : undefined;
      const state = () => [entry.inFlight, getEventListeners(signal, "abort").length, active.size, body?.locked ?? false];
      if (retained?.stream && action !== "abort") {
        const { stream } = retained;
        const pending = assert.rejects(stream.next(), { name: "AbortError" });
        await new Promise<void>(resolve => setImmediate(resolve));
        const error = new Error("stop");
        const stop = action === "return" ? stream.return("stop") : assert.rejects(stream.throw(error), error);
        const released = state();
        controller.abort(); // Unblock the test even if the iterator queued the stop behind next().
        await Promise.all([pending, stop, closed]);
        assert.deepEqual(released, [0, 0, 0, false]);
        assert.equal(store["chains"].size, 1);
        return;
      }
      if (retained?.stream) {
        controller.abort();
      } else {
        const session = new Session();
        session.connect();
        t.after(() => session.disconnect());
        for (let i = 0; i < 10 && state().some(Boolean); i++) {
          await new Promise<void>(resolve => setImmediate(resolve));
          session.post("HeapProfiler.collectGarbage");
        }
        if (retained?.pending) {
          assert.equal(entry.inFlight, 1);
          controller.abort();
        }
      }
      assert.deepEqual(state(), [0, 0, 0, false]);
      if (retained) await assert.rejects(retained.pending ?? retained.stream.next(), err => err === signal.reason);
      await closed;
    });
  }
}

it("sends full history when only output metadata key order changes", async t => {
  const original = '{"z":0,"10":1,"2":2,"a":3}';
  const changed = '{"z":0,"2":2,"10":1,"a":3}';
  const output = { ...message("ok"), internal_chat_message_metadata_passthrough: "META" };
  const { post, wire, frames } = await fixture(t, {
    reply: (n, _frame, socket) => {
      if (n !== 1) return events(n, []);
      for (const event of events(n, [output])) socket.send(JSON.stringify(event).replace('"META"', original));
      return [];
    },
  });
  const user = { role: "user", content: "first" };
  const send = (input: Item[]) => post("responses", JSON.stringify({
    model, prompt_cache_key: "ordered", input,
  }).replace('"META"', changed));
  await send([user]);
  const replay = [user, output, { role: "user", content: "next" }];
  await send(replay);
  await send([...replay, user]);
  assert.deepEqual(frames.map(f => f.previous_response_id), [undefined, undefined, "resp_2"]);
  assert.ok(wire[1].includes(changed));
});

for (const transport of ["http", "ws"] as const) {
  for (const stream of [true, false]) {
    it(`discards partial terminal write over ${transport}, stream=${stream}`, async t => {
      const completed = { type: "response.completed", response: {
        id: "unseen", output: [reasoning], padding: "x".repeat(8 * 1024 * 1024),
      } };
      const { server, provider, frames } = await fixture(t, {
        transport, httpEvents: [completed], reply: () => [completed],
      });
      const prepared = await provider.prepareModel(model);
      const store = provider["responseChains"];
      store.commit(prepared, "parent", store.resolve([], undefined, prepared), [{ ...reasoning, encrypted_content: "parent" }]);
      const parent = [...store["reasoning"].values()][0];
      let finished = false;
      const closed = new Promise<void>(resolve => server.once("request", (request, res) => {
        res.once("finish", () => { finished = !request.socket.destroyed; });
        res.once("close", resolve);
      }));
      const req = httpRequest(`${urlOf(server)}/v1/responses`, {
        method: "POST", headers: { "content-type": "application/json" },
      });
      req.end(JSON.stringify({
        model, input: "hello", stream, previous_response_id: "parent", client_metadata: { session_id: "partial" },
      }));
      const [response] = await once(req, "response");
      const [chunk] = await once(response, "data");
      const duringWrite = [parent.inFlight, store["chains"].size, provider["sockets"]["idle"].size];
      response.destroy();
      await closed;
      assert.equal(response.statusCode, 200);
      assert.ok(chunk.includes("unseen"));
      assert.equal(frames.length, transport === "ws" ? 1 : 0);
      assert.equal(finished, false);
      await new Promise(resolve => setImmediate(resolve));
      assert.deepEqual(duringWrite, [1, 1, 0]);
      assert.deepEqual([parent.inFlight, parent.liveChains, store["chains"].size, store["reasoning"].size], [0, 1, 1, 1]);
      assert.deepEqual([provider["sockets"]["idle"].size, provider["sockets"]["active"].size], [0, 0]);
    });
  }
}

it("closes a cold catalog socket on disconnect and allows a fresh request", async t => {
  let started!: (socket: IncomingMessage["socket"]) => void;
  const waiting = new Promise<IncomingMessage["socket"]>(resolve => { started = resolve; });
  let release!: () => void;
  const gate = new Promise<void>(resolve => { release = resolve; });
  const { provider, server, counts } = await fixture(t, { catalogGate: socket => { started(socket); return gate; } });
  const controller = new AbortController();
  const pending = fetch(`${urlOf(server)}/v1/responses`, {
    method: "POST", headers: { "content-type": "application/json" }, signal: controller.signal,
    body: JSON.stringify({ model, input: "hello", stream: true }),
  });
  const socket = await waiting;
  const closed = once(socket, "close", { signal: AbortSignal.timeout(1500) });
  controller.abort();
  try {
    await assert.rejects(pending, { name: "AbortError" });
    await closed;
  } finally {
    release();
  }
  assert.equal((await provider.prepareModel(model)).slug, model);
  assert.equal(counts.catalog, 2);
});

for (const stage of ["stream catalog", "nonstream catalog", "nonstream upstream"]) {
  it(`stops a disconnected responses request during ${stage}`, async t => {
    let started!: () => void;
    const waiting = new Promise<void>(resolve => { started = resolve; });
    const { provider, server, frames, sockets } = await fixture(t, {
      reply: () => { started(); return []; },
    });
    let release!: () => void;
    const gate = new Promise<void>(resolve => { release = resolve; });
    const dispatch = t.mock.method(provider, stage.startsWith("stream") ? "createResponsesStream" : "createResponse");
    if (stage.endsWith("catalog")) {
      const prepare = provider.prepareModel.bind(provider);
      t.mock.method(provider, "prepareModel", async () => {
        const prepared = await prepare(model);
        started();
        await gate;
        return prepared;
      });
    }
    const controller = new AbortController();
    const closed = new Promise<void>(resolve => server.once("request", (_req, res) => res.once("close", resolve)));
    const pending = fetch(`${urlOf(server)}/v1/responses`, {
      method: "POST", headers: { "content-type": "application/json" }, signal: controller.signal,
      body: JSON.stringify({ model, input: "hello", stream: stage.startsWith("stream"), prompt_cache_key: "gone" }),
    });
    await waiting;
    controller.abort();
    await assert.rejects(pending, { name: "AbortError" });
    await closed;
    release();
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(provider["sockets"]["active"].size, 0);
    if (stage.endsWith("catalog")) assert.deepEqual([dispatch.mock.callCount(), frames.length], [0, 0]);
    else if (sockets[0].readyState !== WebSocket.CLOSED) await once(sockets[0], "close");
    assert.equal(provider["responseChains"]["chains"].size, 0);
  });
}

it("compares numeric keys on normalized input and client metadata in wire order", async t => {
  const { post, wire, frames } = await fixture(t, { reply: n => events(n, []) });
  const original = '"z":"","10":"","2":"","a":""';
  const changed = '"z":"","2":"","10":"","a":""';
  const send = (input: string, metadata: string) => post("responses", `{
    "model":"${model}","client_metadata":{"session_id":"ordered",${metadata}},
    "input":[{"role":"user",${input},"content":"hello"}]
  }`);
  await send(original, original);
  await send(changed, original);
  await send(changed, changed);
  await send(changed, changed);
  assert.deepEqual(frames.map(f => f.previous_response_id), [undefined, undefined, undefined, "resp_3"]);
  assert.ok(wire[1].includes(`"role":"user",${changed}`));
  assert.ok(wire[1].includes(`"session_id":"ordered",${original}`));
});

for (const changed of ["tools", "input"]) {
  it(`sends full history when only the ${changed} key order changes`, async t => {
    const { provider, frames, handshakes } = await fixture(t);
    const tool = (properties: Item) => ({ type: "function", name: "lookup", parameters: { type: "object", properties } });
    const user = { role: "user", content: "first" };
    const tools = [tool({ z: {}, a: {} })];
    await provider.createResponse({ ...request, input: [user], tools });
    await provider.createResponse({
      ...request,
      input: [
        changed === "input" ? { content: "first", role: "user" } : user,
        message("hello 1"), { role: "user", content: "next" },
      ],
      tools: changed === "tools" ? [tool({ a: {}, z: {} })] : tools,
    });
    assert.equal(handshakes.length, 1);
    assert.equal(frames[1].previous_response_id, undefined);
    assert.equal(frames[1].input.length, 3);
  });
}

const notFound = { type: "error", status: 400, error: { code: "previous_response_not_found" } };

it("reconnects after idle disconnect, then retries a rejected continuation only once with full input", async t => {
  const { provider, frames, sockets, handshakes, posts } = await fixture(t, {
    reply: n => n === 3 ? [notFound] : events(n),
  });
  await provider.createResponse(request);
  sockets[0].close();
  await once(sockets[0], "close");
  await provider.createResponse({ ...request, previousResponseId: "resp_1", input: "next" });
  const result = await provider.createResponse({ ...request, previousResponseId: "resp_2", input: "again" });
  assert.equal(result.id, "resp_4");
  assert.equal(handshakes.length, 3);
  assert.deepEqual(frames.map(frame => frame.previous_response_id), [undefined, undefined, "resp_2", undefined]);
  assert.deepEqual(frames.map(frame => frame.input.length), [1, 3, 1, 5]);
  assert.ok(JSON.stringify(frames[3]).includes(image));
  assert.equal(posts.length, 0);
});

for (const invalid of [
  [{ type: "response.failed", output_index: false, item_id: 42, response: { error: notFound.error } }],
  [{ type: "response.created", response: 7 }, notFound],
]) {
  it(`rejects malformed ${invalid[0].type} before retrying a continuation`, async t => {
    const { provider, frames, handshakes, posts } = await fixture(t, {
      reply: n => n === 2 ? invalid : events(n),
    });
    await provider.createResponse(request);
    await assert.rejects(
      provider.createResponse({ ...request, previousResponseId: "resp_1", input: "next" }),
      ChatGPTOAuthProtocolError,
    );
    assert.deepEqual(frames.map(f => f.previous_response_id), [undefined, "resp_1"]);
    assert.equal(handshakes.length, 1);
    assert.equal(posts.length, 0);
  });
}

const connectionLimit = {
  type: "error", status: 400, error: {
    type: "invalid_request_error", code: "websocket_connection_limit_reached",
    message: "Responses websocket connection limit reached (60 minutes). Create a new websocket connection to continue.",
  },
};

for (const error of [notFound.error, connectionLimit.error]) {
  it(`retries a nested ${error.code} despite an outer error object`, async t => {
    const { provider, frames } = await fixture(t, {
      reply: n => n === 2 ? [{ type: "error", error: {}, response: { error: { ...error, status: 400 } } }] : events(n),
    });
    await provider.createResponse(request);
    const result = await provider.createResponse({ ...request, previousResponseId: "resp_1", input: "next" });
    assert.equal(result.id, "resp_3");
    assert.deepEqual(frames.map(f => f.previous_response_id), [undefined, "resp_1", undefined]);
  });
}

for (const { code } of [notFound.error, connectionLimit.error]) {
  for (const scope of ["event", "error", "response.error", "response"]) {
    for (const key of ["status", "status_code"]) {
      for (const status of [401, 429, 503]) {
        it(`protects ${scope}.${key} ${status} against ${code} on a reused socket`, async t => {
          const response = { status: "failed", error: {} };
          const failure = { type: "response.failed", error: { code }, response };
          const scopes: Record<string, Item> = {
            event: failure, error: failure.error, "response.error": response.error, response,
          };
          scopes[scope][key] = status;
          const { provider, frames, handshakes, posts } = await fixture(t, {
            reply: n => n === 2 ? [failure] : events(n),
          });
          const options = { ...request, input: "hi" };
          await provider.createResponse(options);
          await assert.rejects(provider.createResponse({ ...options, previousResponseId: "resp_1" }), { status });
          assert.deepEqual(frames.map(f => f.previous_response_id), [undefined, "resp_1"]);
          assert.equal(handshakes.length, 1);
          assert.equal(posts.length, 0);
        });
      }
    }
  }
}

const limitError = { ...connectionLimit.error, param: "previous_response_id" };
for (const [status, fields, reason = "a connection limit"] of [
  [401, { status: 401, error: limitError }],
  [429, { status: 429, error: { ...limitError, status: 400 } }],
  [500, { status_code: 500, error: limitError }],
  [503, { type: "response.failed", response: { error: { ...limitError, status: 503 } } }],
  [504, { error: { ...limitError, status_code: 504 } }],
  [400, { error: { status: 400 }, response: { error: { ...notFound.error, status: 429 } } }, "nested 429"],
  [400, { status: 400, error: { ...notFound.error, status_code: 403 } }, "detail 403"],
  [400, { status: 400, error: { ...limitError, status: 400, status_code: 401 } }, "shadowed 401"],
  [400, { ...notFound, response: { status_code: 503 } }, "response 503"],
  [400, { ...connectionLimit, status_code: 600 }, "outer 600"],
] as const) {
  it(`preserves ${status} on ${reason} without replaying the delta`, async t => {
    const { post, server, frames, handshakes, posts } = await fixture(t, {
      reply: n => n === 2 ? [{ type: "error", ...fields, headers: { "Retry-After": "17" } }] : events(n),
    });
    const body = { model, prompt_cache_key: "limit", input: "hi" };
    const { id } = await post("responses", body);
    const response = await sendNative(server, { ...body, previous_response_id: id });
    assert.deepEqual(frames.map(f => f.previous_response_id), [undefined, id]);
    assert.equal(handshakes.length, 1);
    assert.equal(posts.length, 0);
    assert.equal(response.status, status);
    assert.equal(response.headers.get("retry-after"), status === 429 || status === 503 ? "17" : null);
  });
}

it("preserves 429 and Retry-After on a fresh socket's connection limit", async t => {
  const { server, frames } = await fixture(t, {
    reply: () => [{ ...connectionLimit, status: 429, headers: { "Retry-After": "17" } }],
  });
  const response = await sendNative(server, { model, prompt_cache_key: "limit", input: "hi", stream: true });
  assert.equal(response.status, 429);
  assert.equal(response.headers.get("retry-after"), "17");
  assert.equal((await response.json()).error.retry_after, "17");
  assert.equal(frames.length, 1);
});

it("reconnects an expired delta socket with full input and continues on the replacement", async t => {
  const { provider, frames, handshakes, sockets, posts } = await fixture(t, {
    reply: n => n === 2 ? [connectionLimit] : events(n),
  });
  await provider.createResponse(request);
  const closed = once(sockets[0], "close");
  const result = await provider.createResponse({ ...request, previousResponseId: "resp_1", input: "next" });
  assert.equal(result.id, "resp_3");
  await closed;
  await provider.createResponse({ ...request, previousResponseId: result.id, input: "again" });
  assert.equal(handshakes.length, 2);
  const headers = handshakes.map(({ "sec-websocket-key": _, ...rest }) => rest);
  assert.deepEqual(headers[1], headers[0]);
  assert.deepEqual(frames.map(f => f.previous_response_id), [undefined, "resp_1", undefined, "resp_3"]);
  assert.deepEqual(frames[2].input, [...frames[0].input, message("hello 1"), ...frames[1].input]);
  assert.equal(frames[2].prompt_cache_key, request.promptCacheKey);
  assert.equal(posts.length, 0);
});

it("hides the expired full-input socket's metadata and created prelude before reconnecting", async t => {
  const { provider, frames, handshakes } = await fixture(t, {
    reply: n => n === 2 ? [
      { type: "response.metadata", headers: { "x-codex-turn-state": "expired" } },
      events(n)[0],
      { type: "response.failed", response: { error: connectionLimit.error } },
    ] : events(n),
  });
  await provider.createResponse(request);
  const stream = await provider.createResponsesStream({ ...request, input: "compacted" });
  const observed = [];
  for await (const event of stream) observed.push(event);
  assert.deepEqual(observed.map(e => e.type), events(3).map(e => e.type));
  assert.equal(handshakes.length, 2);
  assert.equal(frames[1].previous_response_id, undefined);
  assert.deepEqual(frames[2], frames[1]);
});

it("returns 503 and Retry-After on a fresh socket's connection limit without replay", async t => {
  const { server, frames, handshakes, sockets, posts } = await fixture(t, {
    reply: n => n === 1 ? [{ ...connectionLimit, headers: { "Retry-After": "7" } }] : events(n),
  });
  const response = await fetch(`${urlOf(server)}/v1/responses`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model, prompt_cache_key: "limit", input: "hi" }),
  });
  assert.equal(response.status, 503);
  assert.equal(response.headers.get("retry-after"), "7");
  const { error } = await response.json() as { error: Item };
  assert.equal(error.type, "upstream_error");
  assert.equal(error.retry_after, "7");
  assert.equal(handshakes.length, 1);
  assert.equal(frames.length, 1);
  assert.equal(posts.length, 0);
  if (sockets[0].readyState !== WebSocket.CLOSED) await once(sockets[0], "close");
});

it("does not reconnect or replay a connection limit after visible output", async t => {
  const { provider, frames, handshakes, posts } = await fixture(t, {
    reply: n => n === 2 ? [...events(n).slice(0, 3), connectionLimit] : events(n),
  });
  await provider.createResponse(request);
  const stream = await provider.createResponsesStream({ ...request, previousResponseId: "resp_1", input: "next" });
  for (const event of events(2).slice(0, 3)) assert.deepEqual((await stream.next()).value, event);
  await assert.rejects(stream.next(), { status: 503 });
  assert.equal(frames.length, 2);
  assert.equal(handshakes.length, 1);
  assert.equal(posts.length, 0);
});

for (const retire of ["close", "terminate"] as const) {
  it(`reopens for full input if the server ${retire}s with previous_response_not_found`, async t => {
    const { provider, frames, handshakes } = await fixture(t, {
      reply(n, _, socket) {
        if (n !== 2) return events(n);
        // Flush the rejection, then retire the socket before the retry can reuse it.
        socket.send(JSON.stringify(notFound), () => socket[retire]());
        return [];
      },
    });
    await provider.createResponse(request);
    const result = await provider.createResponse({ ...request, previousResponseId: "resp_1", input: "next" });
    assert.equal(result.id, "resp_3");
    assert.equal(handshakes.length, 2);
    assert.deepEqual(frames.map(f => f.previous_response_id), [undefined, "resp_1", undefined]);
    assert.equal(frames[2].input.length, 3);
  });
}

it("returns 503 instead of resending full input when the replacement socket hits the connection limit", async t => {
  const { provider, frames, handshakes, posts } = await fixture(t, {
    reply: n => n === 1 ? events(n) : n === 2 ? [notFound] : [connectionLimit],
  });
  await provider.createResponse(request);
  await assert.rejects(
    provider.createResponse({ ...request, previousResponseId: "resp_1", input: "next" }),
    { status: 503 },
  );
  assert.deepEqual(frames.map(frame => frame.input.length), [1, 1, 3]);
  assert.equal(handshakes.length, 2);
  assert.equal(posts.length, 0);
});

for (const transport of ["ws", "auto"] as const) {
  for (const status of [429, 503]) {
    it(`${transport} preserves upgrade ${status} and Retry-After without HTTP replay`, async t => {
      const { server, handshakes, posts } = await fixture(t, { transport, refuse: [status] });
      const response = await sendNative(server, { model, prompt_cache_key: "limits", input: "test", stream: true });
      assert.equal(handshakes.length, 1);
      assert.equal(posts.length, 0);
      assert.equal(response.status, status);
      assert.equal(response.headers.get("retry-after"), "23");
      assert.equal((await response.json()).error.retry_after, "23");
    });
  }
}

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
      { type: "codex.rate_limits" },
      { type: "responsesapi.websocket_timing" },
      { type: "response.metadata", metadata: { "X-Codex-Turn-State": "retry-only" } },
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

it("sends fresh codex_metadata every turn, ignoring only rotating turn keys for continuation", async t => {
  const { post, frames, handshakes } = await fixture(t);
  let previous_response_id;
  for (const tag of ["same", "same", "edited"]) {
    const result = await post("responses", {
      model, input: "next", previous_response_id, codex_metadata: true,
      client_metadata: { session_id: "codex", tag },
    });
    previous_response_id = result.id;
  }
  assert.equal(handshakes.length, 1);
  assert.deepEqual(frames.map(f => f.previous_response_id), [undefined, "resp_1", undefined]);
  const [a, b] = frames.map(f => f.client_metadata as Record<string, string>);
  assert.notEqual(a.turn_id, b.turn_id);
  assert.notEqual(a["x-codex-turn-metadata"], b["x-codex-turn-metadata"]);
  assert.equal(JSON.parse(b["x-codex-turn-metadata"]).turn_id, b.turn_id);
});

it("keeps a borrowed socket alive but lets Node exit with an idle socket without provider.close", async t => {
  const { baseUrl, authPath, frames, handshakes } = await fixture(t);
  const { stdout } = await promisify(execFile)(process.execPath, [
    "--import", "tsx", "--input-type=module", "-e", `
      import { ChatGPTOAuthProvider } from ${JSON.stringify(new URL("../provider.ts", import.meta.url).href)};
      const provider = new ChatGPTOAuthProvider({
        baseUrl: process.argv[1], authJsonPath: process.argv[2], model: "gpt-5.5",
        versionResolver: () => "0.164.0", transport: "ws",
      });
      const req = { model: "gpt-5.5", input: "hello", promptCacheKey: "child" };
      const first = await provider.createResponse(req);
      console.log((await provider.createResponse({ ...req, previousResponseId: first.id })).id);
    `, baseUrl, authPath,
  ], { timeout: 5000 });
  assert.equal(stdout.trim(), "resp_2");
  assert.equal(handshakes.length, 1);
  assert.equal(frames[1].previous_response_id, "resp_1");
});

it("isolates stored input, tool schemas and output from SDK mutations", async t => {
  const { provider, frames } = await fixture(t);
  const input = [{ role: "user", content: "original" }];
  const tools = [{ type: "function", name: "lookup", parameters: { type: "object", description: "old" } }];
  const opts = { ...request, input, tools };
  for await (const event of await provider.createResponsesStream(opts)) {
    if (event.type === "response.output_item.done") {
      (event.item as ReturnType<typeof message>).content[0].text = "edited";
    }
    if (event.type === "response.completed") {
      (event.response as { output: ReturnType<typeof message>[] }).output[0].content[0].text = "edited";
    }
  }
  input[0].content = "edited";
  await provider.createResponse({ ...opts, input: [{ role: "user", content: "original" }, message("hello 1"), ...input] });
  assert.equal(frames[1].previous_response_id, "resp_1");
  tools[0].parameters.description = "new";
  await provider.createResponse({ ...opts, previousResponseId: "resp_2", input: "again" });
  assert.equal(frames[2].previous_response_id, undefined);
  assert.deepEqual(frames[2].input[1].content, message("hello 1").content);
  await provider.createResponse({ ...opts, previousResponseId: "resp_1", input: "branch" });
  assert.deepEqual(frames[3].input[1], message("hello 1"));
});

it("sends full history when arguments moves and its JSON whitespace changes", async t => {
  const { provider, frames } = await fixture(t, { reply: n => events(n, [call]) });
  const { name, ...rest } = call;
  const moved = { ...rest, arguments: JSON.stringify(JSON.parse(call.arguments)), name };
  await provider.createResponse(request);
  await provider.createResponse({ ...request, input: [first, moved, { role: "user", content: "next" }] });
  assert.equal(frames[1].previous_response_id, undefined);
  assert.deepEqual(Object.keys(frames[1].input[1]), Object.keys(moved));
});

it("does not equate distinct function arguments rounded to the same double", async t => {
  const a = { ...call, arguments: '{"n":0.123456789123456789}' };
  const b = { ...call, arguments: '{"n":0.123456789123456790}' };
  const { provider, frames } = await fixture(t, { reply: n => events(n, [a]) });
  await provider.createResponse(request);
  await provider.createResponse({ ...request, input: [first, b, { role: "user", content: "next" }] });
  assert.equal(frames[1].previous_response_id, undefined);
  assert.equal(frames[1].input[1].arguments, b.arguments);
});

for (const type of ["codex.response.metadata", "response.metadata"]) {
  it(`${type} updates the catalog and preserves mixed-case turn state across a rejected delta`, async t => {
    const { provider, frames, handshakes, counts } = await fixture(t, {
      reply: n => n === 2 ? [
        { type: "codex.rate_limits" }, { type: "responsesapi.websocket_timing" },
        { type, headers: { "X-Models-ETag": "catalog-two", "X-Codex-Turn-State": "route" } },
        { type: "error", status: 404, error: { code: "previous_response_not_found" } },
      ] : events(n),
    });
    await provider.createResponse(request);
    await provider.createResponse({ ...request, previousResponseId: "resp_1", input: "next" });
    assert.equal(handshakes.length, 2);
    assert.equal(frames[1].previous_response_id, "resp_1");
    assert.equal(frames[2].previous_response_id, undefined);
    assert.equal((frames[2].client_metadata as Item)["x-codex-turn-state"], "route");
    await assert.rejects(provider.createResponse({ ...request, previousResponseId: "resp_3" }), /compatibility hash changed/);
    assert.equal(counts.catalog, 2);
  });
}

for (const [nested, expected] of [
  [undefined, "12"], ["17", "17"], ["\n5\n", "12"], ["\t5\t", "5"], [17, "17"], [" \t", "12"], [-1, "12"],
] as const) {
  it(`preserves 429 Retry-After with nested ${JSON.stringify(nested)} without replaying a delta`, async t => {
    const { post, frames, server } = await fixture(t, {
      reply: n => n === 2 ? [{
        type: "error", status: 429, headers: { "Retry-After": "12" },
        error: { code: "rate_limit_exceeded", message: "invalid previous_response_id due to rate limit",
          headers: { "ReTrY-AfTeR": nested } },
      }] : events(n),
    });
    const body = { model, prompt_cache_key: "limits", input: "hi" };
    const { id } = await post("responses", body);
    const response = await fetch(`${urlOf(server)}/v1/responses`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...body, previous_response_id: id }),
    });
    assert.equal(response.status, 429);
    assert.equal(response.headers.get("retry-after"), expected);
    assert.equal((await response.json() as { error: Item }).error.retry_after, expected);
    assert.deepEqual(frames.map(f => f.previous_response_id), [undefined, id]);
  });
}

it("does not replay a 5xx merely mentioning previous_response_id", async t => {
  const { provider, frames } = await fixture(t, {
    reply: n => n === 2 ? [{ type: "error", status: 503, error: { message: "invalid previous_response_id" } }] : events(n),
  });
  await provider.createResponse(request);
  await assert.rejects(provider.createResponse({ ...request, previousResponseId: "resp_1" }), { status: 503 });
  assert.equal(frames.length, 2);
});

it("never resends full input on a new socket if the full retry disconnected before output", async t => {
  const { provider, frames, handshakes, posts } = await fixture(t, {
    reply(n, _, socket) {
      if (n === 2) return [{ type: "error", status: 400, error: { message: "Invalid previous_response_id" } }];
      if (n === 3) {
        socket.terminate();
        return [];
      }
      return events(n);
    },
  });
  await provider.createResponse(request);
  await assert.rejects(provider.createResponse({ ...request, previousResponseId: "resp_1", input: "next" }));
  assert.deepEqual(frames.map(f => f.input.length), [1, 1, 3]);
  assert.equal(handshakes.length, 2);
  assert.equal(posts.length, 0);
});

for (const [terminal, status, hint] of [
  [{ type: "response.completed", response: { id: "bad", output: {} } }, 502, null],
  [{ type: "error", status: 429, headers: { "Retry-After": 17 } }, 429, "17"],
] as const) {
  it(`keeps ignored annotations from exposing a reused WS prelude before ${status}`, async t => {
    const { server, post, frames } = await fixture(t, {
      reply: n => n === 2 ? [events(n)[0], { type: "response.output_text.annotation.added" }, terminal] : events(n),
    });
    const body = { model, input: "hi", prompt_cache_key: "annotation" };
    const { id } = await post("responses", body);
    const response = await sendNative(server, { ...body, previous_response_id: id, stream: true });
    assert.deepEqual(frames.map(f => f.previous_response_id), [undefined, id]);
    assert.equal(response.status, status);
    assert.equal(response.headers.get("retry-after"), hint);
    assert.equal((await response.json()).error.retry_after, hint ?? undefined);
  });
}

for (const output of [{}, [null], [{ type: "web_search_call" }]]) {
  it(`rejects malformed completed output ${JSON.stringify(output)} before reused WS prelude`, async t => {
    const { server, post, frames } = await fixture(t, {
      reply: n => n === 2 ? [events(n)[0], { type: "response.completed", response: { id: "bad", output } }] : events(n),
    });
    const body = { model, input: "hi", prompt_cache_key: "output" };
    const { id } = await post("responses", body);
    const response = await sendNative(server, { ...body, previous_response_id: id, stream: true });
    assert.equal(frames[1].previous_response_id, id);
    assert.equal(response.status, 502);
    assert.equal((await response.json()).error.type, "upstream_protocol_error");
  });
}

for (const fields of [{ status: "in_progress" }, { usage: {} }]) {
  it(`rejects malformed completed ${Object.keys(fields)[0]} before releasing a reused socket's prelude`, async t => {
    const { provider, frames } = await fixture(t, {
      reply: n => n === 2 ? [
        events(n)[0],
        { type: "response.completed", response: { id: "resp_2", ...fields } },
      ] : events(n),
    });
    await provider.createResponse(request);
    const stream = await provider.createResponsesStream({ ...request, previousResponseId: "resp_1" });
    await assert.rejects(stream.next(), ChatGPTOAuthProtocolError);
    assert.equal(frames[1].previous_response_id, "resp_1");
  });
}

it("discards a direct SDK turn aborted during WebSocket iterator return after validation", async t => {
  const { provider, sockets } = await fixture(t, { transport: "ws", reply: n => events(n, [reasoning]) });
  const prepared = await provider.prepareModel(model);
  const store = provider["responseChains"];
  store.commit(prepared, "parent", store.resolve([], undefined, prepared), [{ ...reasoning, encrypted_content: "parent" }]);
  const parent = [...store["reasoning"].values()][0];
  const controller = new AbortController();
  const reason = new Error("cancel after validation");
  const pool = provider["sockets"];
  const stream = pool.stream.bind(pool);
  t.mock.method(pool, "stream", async function* (...args: Parameters<typeof stream>) {
    try {
      yield* stream(...args);
    } finally {
      assert.ok(args[0].validated);
      assert.equal(parent.inFlight, 1);
      queueMicrotask(() => controller.abort(reason));
    }
  });
  await assert.rejects(provider.createResponse({
    model, input: "next", promptCacheKey: "session", previousResponseId: "parent", signal: controller.signal,
  }), error => error === reason);
  assert.deepEqual([parent.inFlight, parent.liveChains, store["chains"].size, store["reasoning"].size], [0, 1, 1, 1]);
  assert.deepEqual([pool["active"].size, pool["idle"].size], [0, 0]);
  await once(sockets[0], "close");
});

it("stops at abort during a buffered prelude, before the next event or commit", async t => {
  const { provider, frames } = await fixture(t, {
    reply: n => n === 2 ? [events(n)[0], { type: "response.in_progress" }, events(n).at(-1)!] : events(n),
  });
  await provider.createResponse(request);
  const controller = new AbortController();
  const stream = await provider.createResponsesStream({ ...request, previousResponseId: "resp_1", signal: controller.signal });
  assert.equal((await stream.next()).value.type, "response.created");
  controller.abort();
  await assert.rejects(stream.next(), { name: "AbortError" });
  await assert.rejects(provider.createResponse({ ...request, previousResponseId: "resp_2" }), /unknown or has been evicted/);
  assert.equal(frames[1].previous_response_id, "resp_1");
});

it("strict WS maps a non-upgrade HTTP 200 to a downstream 502", async t => {
  const { server, posts } = await fixture(t, { refuse: [200], transport: "ws" });
  const response = await fetch(`${urlOf(server)}/v1/responses`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model, prompt_cache_key: "upgrade", input: "hi" }),
  });
  assert.equal(response.status, 502);
  assert.match(await response.text(), /handshake failed: HTTP 200/);
  assert.equal(posts.length, 0);
});

for (const scenario of ["initial 1009", "delta 1009", "oversized full retry"]) {
  it(`auto falls back directly to SSE on ${scenario}`, async t => {
    const initial = scenario === "initial 1009";
    const retry = scenario === "oversized full retry";
    const { provider, frames, posts, handshakes } = await fixture(t, {
      maxBytes: retry ? 2048 : undefined,
      reply(n, _, socket) {
        if (!initial && n === 1) return events(n, [message("x".repeat(3000))]);
        if (retry) return [notFound];
        socket.close(1009);
        return [];
      },
    });
    if (!initial) await provider.createResponse({ ...request, input: "small" });
    const result = await provider.createResponse(initial ? request : { ...request, previousResponseId: "resp_1", input: "next" });
    assert.equal(result.output_text, "hello 1");
    assert.equal(handshakes.length, retry ? 2 : 1);
    assert.deepEqual(frames.map(f => f.previous_response_id), initial ? [undefined] : [undefined, "resp_1"]);
    assert.equal(posts.length, 1);
    assert.equal((posts[0].input as Item[]).length, initial ? 1 : 3);
  });
}

it("auto falls back to SSE before sending an oversized UTF-8 delta on a reused socket", async t => {
  const { provider, frames, posts, handshakes } = await fixture(t, { maxBytes: 2048 });
  await provider.createResponse({ ...request, input: "small" });
  const input = "雪".repeat(800);
  const result = await provider.createResponse({ ...request, previousResponseId: "resp_1", input });
  assert.equal(result.output_text, "hello 1");
  assert.equal(handshakes.length, 1);
  assert.equal(frames.length, 1);
  assert.equal(posts.length, 1);
  assert.ok(JSON.stringify(posts[0]).includes(input));
  assert.equal((posts[0].input as Item[]).length, 3);
});

it("strict WS rejects an oversized first frame before transmission", async t => {
  const { provider, frames, posts } = await fixture(t, { transport: "ws", maxBytes: 1024 });
  await assert.rejects(provider.createResponse(request), /server limit of 1024 bytes/);
  assert.equal(frames.length, 0);
  assert.equal(posts.length, 0);
});

const media = JSON.parse(readFileSync(
  new URL("../../../tests/fixtures/native-responses-media.json", import.meta.url), "utf8",
));
const mediaRequest = { model, ...media.request };
const audioMessage = { type: "message", role: "user", content: [media.result.output[2]] };
const ignoredHeader = "x-codex-as-api-ignored-fields";

function sendNative(server: Server, body: Item) {
  return fetch(`${urlOf(server)}/v1/responses`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
}

for (const status of [400, 401, 429, 502, 503]) {
  it(`preserves HTTP ${status} before the first Responses event`, async t => {
    const { server } = await fixture(t, { transport: "http", httpStatus: status });
    const response = await sendNative(server, { model, input: "test", stream: true });
    assert.equal(response.status, status);
    assert.match(response.headers.get("content-type")!, /^application\/json/);
    const hint = status === 429 || status === 503 ? "23" : null;
    assert.equal(response.headers.get("retry-after"), hint);
    const { error } = await response.json();
    assert.equal(error.type, "upstream_error");
    assert.equal(error.retry_after, hint ?? undefined);
  });
}

for (const [frame, status, hint] of [
  [{ type: "error", error: { status: 429, headers: { "Retry-After": 7 } } }, 429, "7"],
  [{ type: "response.failed", response: {
    error: { status_code: 503, headers: { "Retry-After": "bad" } }, headers: { "retry-after": "11" },
  } }, 503, "11"],
  [{ type: "response.failed", response: { status_code: 429 } }, 429, "13"],
  [{ type: "response.failed", status_code: 400, error: { status: 429 } }, 400, null],
  [{ type: "response.failed", status: 600, error: { status: 429 } }, 502, null],
  [{ type: "error", error: { ...notFound.error, headers: { "Retry-After": "bad" } }, response: {
    error: { status_code: 429, headers: { "Retry-After": 17 } }, status_code: 400, headers: { "Retry-After": 23 },
  } }, 429, "17"],
  [{ type: "response.failed", error: connectionLimit.error, response: { error: { status: 401 } } }, 401, null],
  [{ type: "error", error: notFound.error, response: { error: { status: 503 } } }, 503, "13"],
  [{ type: "error", status: 429.5, error: {}, response: { error: { status: 429 } } }, 502, null],
] as const) {
  for (const transport of ["http", "ws"] as const) {
    it(`preserves nested failure status ${status} for ${frame.type} on ${transport}`, async t => {
      const failure = { ...frame, headers: { "Retry-After": "13" } };
      const { server, post, frames } = await fixture(t, {
        transport, httpEvents: [failure], reply: n => n === 1 ? events(n) : [events(n)[0], failure],
      });
      const body = { model, prompt_cache_key: "nested", input: "hi" };
      const id = transport === "ws" ? (await post("responses", body)).id : undefined;
      const response = await sendNative(server, { ...body, previous_response_id: id, stream: true });
      if (id) assert.deepEqual(frames.map(f => f.previous_response_id), [undefined, id]);
      assert.equal(response.status, status);
      assert.equal(response.headers.get("retry-after"), hint);
      assert.equal((await response.json()).error.retry_after, hint ?? undefined);
    });
  }
}

for (const [fields, status, hint] of [
  ['"status":429.0', 429, "17"],
  ['"status":null,"status_code":5.03e2', 503, "17"],
  ['"status":429.5', 502, null],
  ['"status":true', 502, null],
] as const) {
  it(`handles HTTP SSE error ${fields} without coercing non-integers`, async t => {
    const httpBody = Buffer.from(`data: {"type":"error",${fields},"headers":{"Retry-After":17.0}}\n\n`);
    const { server } = await fixture(t, { transport: "http", httpBody });
    const response = await sendNative(server, { model, input: "test", stream: true });
    assert.equal(response.status, status);
    assert.equal(response.headers.get("retry-after"), hint);
    assert.equal((await response.json()).error.retry_after, hint ?? undefined);
  });
}

for (const [status, fields, nested, hint] of [
  [429, { status: 429 }, 17, "17"],
  [503, { status: null, status_code: 503 }, "7\r\n", "23"],
  [429, { status: 429 }, "7\0", "23"],
  [429, { status: 429 }, "oops", "23"],
  [429, { status: 429 }, 0.5, "23"],
  [429, { status: 429 }, "\tWed, 21 Oct 2015 07:28:00 GMT ", "Wed, 21 Oct 2015 07:28:00 GMT"],
  [429, { status: 429 }, "Thu, 21 Oct 2015 07:28:00 GMT", "23"],
  [429, { status: 429 }, "Sat, 21 Oct 10000 07:28:00 GMT", "23"],
] as const) {
  it(`preserves HTTP SSE error ${status} with nested Retry-After ${JSON.stringify(nested)} before and after the first event`, async t => {
    const httpEvents: Item[] = [{
      type: "error", ...fields, headers: { "RETRY-AFTER": " \t23 " },
      error: { message: "limited refresh-secret", headers: { "ReTrY-AfTeR": nested } },
    }];
    const { server } = await fixture(t, { transport: "http", httpEvents });
    const body = { model, input: "test", stream: true };
    const early = await sendNative(server, body);
    assert.equal(early.status, status);
    assert.match(early.headers.get("content-type")!, /^application\/json/);
    assert.equal(early.headers.get("retry-after"), hint);
    const { error } = await early.json();
    assert.equal(error.type, "upstream_error");
    assert.equal(error.retry_after, hint);
    assert.doesNotMatch(error.message, /refresh-secret/);

    httpEvents.unshift({ type: "response.created", response: {} });
    const late = await sendNative(server, body);
    assert.equal(late.status, 200);
    const text = await late.text();
    assert.match(text, /^event: response\.created\ndata: [^\n]+\n\nevent: error\n/);
    assert.equal(JSON.parse(text.split("event: error\ndata: ")[1]).error.retry_after, hint);
    assert.doesNotMatch(text, /refresh-secret/);
  });
}

for (const phase of ["fresh", "delta", "after output"] as const) {
  it(`classifies invalid WS UTF-8 as a protocol error without retry: ${phase}`, async t => {
    const { server, post, frames, handshakes, posts } = await fixture(t, {
      reply: (n, _frame, socket) => {
        if (n !== (phase === "delta" ? 2 : 1)) return events(n);
        if (phase === "after output") socket.send(JSON.stringify(events(n)[0]));
        socket.send(Buffer.of(0xff), { binary: false });
        return [];
      },
    });
    const body = { model, input: "test", prompt_cache_key: "wire" };
    const id = phase === "delta" ? (await post("responses", body)).id : undefined;
    const response = await sendNative(server, { ...body, previous_response_id: id, stream: true });
    assert.deepEqual(frames.map(f => f.previous_response_id), id ? [undefined, id] : [undefined]);
    assert.equal(handshakes.length, 1);
    assert.equal(posts.length, 0);
    const text = await response.text();
    assert.doesNotMatch(text, /refresh-secret|test-account/);
    if (phase === "after output") {
      assert.equal(response.status, 200);
      assert.match(text, /^event: response\.created\ndata: [^\n]+\n\nevent: error\ndata: .*upstream_protocol_error/);
    } else {
      assert.equal(response.status, 502);
      assert.equal(JSON.parse(text).error.type, "upstream_protocol_error");
    }
  });
}

it("emits response.created before invalid UTF-8 in the same HTTP SSE chunk", async t => {
  const httpBody = Buffer.concat([
    Buffer.from('data: {"type":"response.created","response":{}}\n\n'), Buffer.of(0xff),
  ]);
  const { server } = await fixture(t, { transport: "http", httpBody });
  const response = await sendNative(server, { model, input: "test", stream: true });
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type")!, /^text\/event-stream/);
  assert.match(await response.text(), /^event: response\.created\ndata: [^\n]+\n\nevent: error\ndata: .*upstream_protocol_error/);
});

for (const [name, prefix] of [["BOM", "\uFEFF"], ["NBSP", "\u00a0"]]) {
  it(`rejects ${name} inside an HTTP SSE data field`, async t => {
    const httpBody = Buffer.from(`data:${prefix}{"type":"response.completed","response":{"id":"ok"}}\n\n`);
    const { server } = await fixture(t, { transport: "http", httpBody });
    const response = await sendNative(server, { model, input: "test", stream: true });
    assert.equal(response.status, 502);
    assert.equal((await response.json()).error.type, "upstream_protocol_error");
  });
}

for (const transport of ["http", "ws"] as const) {
  it(`reports malformed ${transport} events as JSON before streaming and SSE after the first event`, async t => {
    const events = [{ type: "response.created", response: 7 }] as Item[];
    const { server } = await fixture(t, { transport, reply: () => events, httpEvents: events });
    const body = { model, input: "test", prompt_cache_key: "test-session", stream: true };
    const early = await sendNative(server, body);
    assert.equal(early.status, 502);
    assert.match(early.headers.get("content-type")!, /^application\/json/);
    assert.equal((await early.json()).error.type, "upstream_protocol_error");

    events.unshift({ type: "response.queued" });
    const late = await sendNative(server, body);
    assert.equal(late.status, 200);
    assert.match(late.headers.get("content-type")!, /^text\/event-stream/);
    assert.match(await late.text(), /^event: response\.queued\ndata: [^\n]+\n\nevent: error\n/);
  });
}

function assertIdentity(headers: IncomingHttpHeaders) {
  assert.equal(headers[LITE_HEADER_NAME], undefined);
  for (const name of ["session-id", "thread-id", "x-client-request-id"]) {
    assert.equal(headers[name], media.session_header);
  }
}

function assertNativeWire(wire: Item, input: Item[]) {
  assert.deepEqual(wire.input, input);
  assert.equal(wire.prompt_cache_key, mediaRequest.prompt_cache_key);
  assert.equal(wire.store, false);
  assert.equal(wire.stream, true);
  assert.deepEqual(wire.include, media.include);
  assert.deepEqual(wire.tools, [{ ...mediaRequest.tools[0], strict: false }, { type: "web_search" }]);
  for (const name of ["max_output_tokens", "prompt_cache_retention", "truncation", "client_metadata"]) {
    assert.ok(!Object.hasOwn(wire, name));
  }
}

it("native media golden: derives modalities and Classic defaults from the catalog; rejects before dispatch", async t => {
  const { server, posts, handshakes } = await fixture(t, { media: true });
  const catalog = await (await fetch(`${urlOf(server)}/v1/models`)).json();
  const entry = catalog.data.find((item: Item) => item.id === model);
  assert.deepEqual(entry.input_modalities, ["text", "image", "audio"]);
  assert.equal(entry.use_responses_lite, true);
  assert.equal(entry.comp_hash, "revision-1");
  const unsupported = [media.result, audioMessage].map(item => ({ model: "gpt-other", input: [item] }));
  for (const patch of [...media.rejected, ...unsupported]) {
    const response = await sendNative(server, { ...mediaRequest, ...patch });
    const text = await response.text();
    assert.equal(response.status, 400, `${JSON.stringify(patch)}: ${text}`);
    if ("truncation" in patch) {
      assert.equal(JSON.parse(text).error.message, "truncation is not supported by the private Codex OAuth transport");
    }
    assert.equal(response.headers.get(ignoredHeader), null);
  }
  assert.equal(handshakes.length + posts.length, 0);
});

for (const transport of ["ws", "auto"] as const) {
  it(`native media golden: ${transport} sends only fresh input on every eligible full-history turn`, async t => {
    const output: Item[] = structuredClone(media.output);
    output[0].model = model;
    const { server, frames, handshakes, posts } = await fixture(t, {
      media: true, transport,
      reply: n => n === 1 ? [
        ...output.map((item, output_index) => ({ type: "response.output_item.done", output_index, item })).reverse(),
        { type: "response.completed", response: { id: "resp_1" } },
      ] : events(n).slice(-1),
    });
    const input: Item[] = [...mediaRequest.input];
    const next = { type: "message", role: "user", content: [{ type: "input_text", text: "again" }] };
    const turns = [
      { hints: { ...media.hints, include: undefined }, header: media.ignored, delta: media.normalized },
      { hints: { ...media.hints, include: ["reasoning.encrypted_content"] }, header: media.ignored, delta: [media.result] },
      { hints: { truncation: "disabled" }, header: null, delta: [next] },
      { hints: { max_output_tokens: Number.MAX_SAFE_INTEGER, truncation: null }, header: "max_output_tokens", delta: [next] },
      { hints: { prompt_cache_retention: "24h" }, header: "prompt_cache_retention", delta: [next] },
    ];
    for (const [i, { hints, header, delta }] of turns.entries()) {
      if (i) input.push(...delta);
      const stream = i === 1;
      const response = await sendNative(server, { ...mediaRequest, input, stream, ...hints });
      const text = await response.text();
      assert.equal(response.status, 200, text);
      assert.equal(response.headers.get(ignoredHeader), header);
      const completed = stream
        ? JSON.parse(text.split("\n").filter(line => line.startsWith("data: ")).at(-1)!.slice(6)).response
        : JSON.parse(text);
      if (!i) {
        assert.deepEqual(completed.output, output);
        if (transport === "auto") delete completed.output[0].model;
      }
      input.push(...completed.output);
      assertNativeWire(frames[i], delta);
      assert.equal(frames[i].previous_response_id, i ? `resp_${i}` : undefined);
      if (i >= 2) assert.ok(!JSON.stringify(frames[i]).includes("input_audio"));
    }
    assert.equal(frames.length, turns.length);
    assert.equal(handshakes.length, 1);
    assertIdentity(handshakes[0]);
    assert.equal(posts.length, 0);
  });
}

for (const transport of ["http", "auto"] as const) {
  it(`native media golden: ${transport} mode keeps full replay and cache identity on HTTP`, async t => {
    const { server, posts, postHeaders, handshakes } = await fixture(t, { media: true, transport, refuse: [426] });
    const input = [...media.normalized, ...media.output, media.result, audioMessage];
    assert.deepEqual(normalizeNativeResponsesInput(normalizeNativeResponsesInput(input)), input);
    const response = await sendNative(server, { ...mediaRequest, input, ...media.hints, ...media.accepted });
    const text = await response.text();
    assert.equal(response.status, 200, text);
    assert.equal(JSON.parse(text).object, "response");
    assert.deepEqual(posts[0].tool_choice, { type: "web_search" });
    assert.ok(!Object.hasOwn(posts[0], "instructions"));
    assert.equal(response.headers.get(ignoredHeader), media.ignored);
    assert.equal(handshakes.length, transport === "auto" ? 1 : 0);
    if (transport === "auto") assertIdentity(handshakes[0]);
    assert.equal(posts.length, 1);
    assertIdentity(postHeaders[0]);
    assertNativeWire(posts[0], input);
    assert.ok(!Object.hasOwn(posts[0], "previous_response_id"));
  });
}

for (const status of [401, 503]) {
  it(`does not resend a delta on ${status} even when the error names previous_response_id`, async t => {
    const { provider, frames, posts } = await fixture(t, {
      reply: n => n === 2 ? [{
        type: "error", status, error: { param: "previous_response_id", message: "request failed" },
      }] : events(n),
    });
    const { id } = await provider.createResponse(request);
    await assert.rejects(provider.createResponse({ ...request, previousResponseId: String(id) }), { status });
    assert.deepEqual(frames.map(frame => frame.previous_response_id), [undefined, id]);
    assert.equal(posts.length, 0);
  });
}

it("does not commit an invalid completed-only native output to local or WS history", async t => {
  const { provider, frames } = await fixture(t, {
    reply: n => events(n, [{ type: "web_search_call", id: "ws_bad", action: null }]).slice(-1),
  });
  await assert.rejects(provider.createResponse(request), /action/);
  await assert.rejects(provider.createResponse({ ...request, previousResponseId: "resp_1" }), /unknown/);
  assert.equal(frames.length, 1);
});

it("commits the same indexed reasoning history for local chains and full replay", async t => {
  const output = [{ ...reasoning, model }, media.output[1]];
  const { provider, frames } = await fixture(t, {
    reply: n => n === 1 ? [
      { type: "response.output_item.done", output_index: 1, item: output[1] },
      { type: "response.output_item.done", output_index: 0, item: reasoning },
      { type: "response.completed", response: { id: "resp_1", output } },
    ] : events(n),
  });
  const first = await provider.createResponse({ ...request, input: "hello" });
  assert.deepEqual(first.output, output);
  await provider.createResponse({ ...request, input: "next", previousResponseId: "resp_1", instructions: "changed" });
  assert.deepEqual(frames[1].input, [
    ...frames[0].input, reasoning, media.output[1], ...normalizeNativeResponsesInput("next"),
  ]);
});

it("matches the wire prefix while carrying an input-only reasoning hint across WS turns", async t => {
  const { source, target, output } = media.cross_model;
  const { user, wire_reasoning } = media.unverified_hint;
  const { provider, frames } = await fixture(t, {
    reply: n => events(n, n === 2 ? [{ ...reasoning, model: source }] : []),
  });
  const opts = { model: source, promptCacheKey: mediaRequest.prompt_cache_key };
  const first = await provider.createResponse({ ...opts, input: [user, output[0]] });
  assert.deepEqual(first.output, []);
  assert.deepEqual(frames[0].input, [user, wire_reasoning]);
  const second = await provider.createResponse({ ...opts, previousResponseId: String(first.id), input: [] });
  const third = await provider.createResponse({ ...opts, previousResponseId: String(second.id), input: "next" });
  assert.deepEqual(frames[1].input, []);
  assert.deepEqual(frames[2].input, normalizeNativeResponsesInput("next"));
  await provider.createResponse({ ...opts, model: target, previousResponseId: String(third.id), input: [] });
  assert.deepEqual(frames.map(frame => frame.previous_response_id), [undefined, first.id, second.id, undefined]);
  assert.deepEqual(frames[3].input, [user, ...normalizeNativeResponsesInput("next")]);
});

it("uses the same encrypted reasoning prefix after a model switch for local and full replay", async t => {
  const { source, target, output, expected } = media.cross_model;
  const { provider, frames, handshakes } = await fixture(t, { reply: n => events(n, n === 1 ? output : []) });
  const clientMetadata = { session_id: mediaRequest.prompt_cache_key, thread_id: media.thread_id };
  const first = await provider.createResponse({ model: source, input: "first", clientMetadata });
  const options = { model: target, clientMetadata };
  await provider.createResponse({ ...options, previousResponseId: String(first.id), input: [] });
  assert.deepEqual(first.output, output);
  assert.ok(Array.isArray(first.output));
  await provider.createResponse({ ...options, input: [...frames[0].input, ...first.output], instructions: "full" });
  assert.deepEqual(frames[1].input, [...frames[0].input, ...expected]);
  assert.deepEqual(frames[2].input, frames[1].input);
  assert.ok(frames.every(frame => frame.prompt_cache_key === clientMetadata.session_id));
  assert.equal(handshakes.length, 1);
  assert.equal(handshakes[0]["session-id"], media.session_header);
  assert.equal(handshakes[0]["thread-id"], media.thread_header);
  assert.equal(handshakes[0]["x-client-request-id"], media.thread_header);
});

for (const [hinted, lateVerification] of [[false, false], [true, false], [false, true], [true, true]]) {
  for (const byId of [true, false]) {
    const reason = lateVerification ? "late verification" : "model return";
    const origin = hinted ? "input hint" : "verified output";
    it(`resends ${origin} on ${reason} via ${byId ? "previous_response_id" : "full replay"}`, async t => {
      const { source, target } = media.cross_model;
      const { input, next, output, filtered, restored } = media.multi_hop;
      const outputs = [hinted ? [] : input.slice(1), output];
      if (lateVerification) outputs.push(restored.slice(1, 3));
      const { provider, frames, handshakes } = await fixture(t, {
        reply: n => events(n, outputs[n - 1] ?? []),
      });
      const promptCacheKey = mediaRequest.prompt_cache_key;
      const first = await provider.createResponse({
        model: source, promptCacheKey, input: hinted ? input : input.slice(0, 1),
      });
      const second = await provider.createResponse({
        model: target, promptCacheKey, previousResponseId: String(first.id), input: next,
      });
      assert.deepEqual(frames[1].input, filtered);
      if (lateVerification) {
        // Verify on a separate socket without changing the second turn's prefix.
        await provider.createResponse({ model: target, promptCacheKey: "other", input: "verify" });
      }
      const opts = { model: lateVerification ? target : source, promptCacheKey };
      const third = await provider.createResponse({
        ...opts, ...(byId ? { previousResponseId: String(second.id), input: [] } : { input: [...input, ...next, ...output] }),
      });
      assert.equal(frames.at(-1)!.previous_response_id, undefined);
      assert.deepEqual(frames.at(-1)!.input, restored);
      await provider.createResponse({ ...opts, previousResponseId: String(third.id), input: [] });
      assert.equal(frames.at(-1)!.previous_response_id, third.id);
      assert.deepEqual(frames.at(-1)!.input, []);
      assert.equal(handshakes.length, lateVerification ? 2 : 1);
    });
  }
}

it("normalizes both native function selections to the same wire choice", async t => {
  const { server, posts } = await fixture(t, { media: true, transport: "http" });
  for (const tool_choice of media.function_choices) {
    const response = await sendNative(server, { ...mediaRequest, tool_choice });
    assert.equal(response.status, 200, await response.text());
    assert.deepEqual(posts.at(-1)!.tool_choice, media.function_choices[0]);
  }
});

for (const transport of ["http", "ws"] as const) {
  it(`${transport} hashes only session headers for keys with outer spaces`, async t => {
    const { provider, posts, postHeaders, frames, handshakes } = await fixture(t, { transport });
    const headers = transport === "http" ? postHeaders : handshakes;
    const bodies = transport === "http" ? posts : frames;
    const leading = "c2e607dfefcd240c8da0eb926af358f652494d565004ab9df90b97aa0c1e0f8a";
    const trailing = "d40dbf3e4a069460b5b3a13bd71a538e7e3dd92d522717d557734bbda07051fb";
    await provider.createResponse({ model, input: "hi", promptCacheKey: " key" });
    await provider.createResponse({ model, input: "hi", clientMetadata: { session_id: "key ", thread_id: " key" } });
    assert.deepEqual(bodies.map(b => b.prompt_cache_key), [" key", "key "]);
    assert.deepEqual(headers.map(h => h["session-id"]), [leading, trailing]);
    assert.deepEqual(headers.map(h => h["thread-id"]), [leading, leading]);
    assert.deepEqual(headers.map(h => h["x-client-request-id"]), [leading, leading]);
  });
}

it("keeps Unicode-only identifiers in metadata and derives their session headers", async t => {
  const { server, frames, handshakes } = await fixture(t, { media: true });
  const response = await sendNative(server, { ...mediaRequest, ...media.unicode_session });
  assert.equal(response.status, 200, await response.text());
  assert.equal(frames[0].prompt_cache_key, media.unicode_session.prompt_cache_key);
  const include = frames[0].include;
  assert.ok(Array.isArray(include));
  for (const entry of media.unicode_session.include) assert.ok(include.includes(entry));
  for (const [key, value] of Object.entries(media.unicode_headers)) assert.equal(handshakes[0][key], value);
});

it("continues after JSON round trips normalize signed zero in both input and output", async t => {
  const { provider, frames } = await fixture(t, {
    reply: (n, _frame, socket) => {
      if (n !== 1) return events(n);
      // Send a raw frame so JSON.stringify cannot normalize the upstream -0.0 first.
      socket.send(`{"type":"response.completed","response":{"id":"resp_1","output":[
        {"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok","logprobs":[-0.0]}]}
      ]}}`);
      return [];
    },
  });
  const input = [media.valid_stream[2].item];
  const first = await provider.createResponse({ ...request, input });
  assert.ok(Array.isArray(first.output));
  const replay = JSON.parse(JSON.stringify([...input, ...first.output]));
  const next = normalizeNativeResponsesInput("next");
  await provider.createResponse({ ...request, input: [...replay, ...next] });
  assert.equal(frames[1].previous_response_id, first.id);
  assert.deepEqual(frames[1].input, next);
});

it("only ignores omitted assistant decorations when matching a WebSocket continuation", async t => {
  const original = media.output[2];
  const { provider, frames } = await fixture(t, { reply: n => events(n, [original]) });
  const options = { model, input: "first", promptCacheKey: mediaRequest.prompt_cache_key };
  const prefix = normalizeNativeResponsesInput(options.input);
  const next = normalizeNativeResponsesInput("next");
  const { phase, internal_chat_message_metadata_passthrough } = original;
  const bare = {
    type: "message", role: "assistant", phase, internal_chat_message_metadata_passthrough,
    content: [{ type: "output_text", text: "Checking." }],
  };
  for (const patch of [{}, ...media.replay_edits]) {
    const first = await provider.createResponse(options);
    const input = [...prefix, { ...bare, ...patch }, ...next];
    await provider.createResponse({ ...options, input });
    const frame = frames.at(-1)!;
    const edited = Object.keys(patch).length > 0;
    assert.equal(frame.previous_response_id, edited ? undefined : first.id);
    assert.deepEqual(frame.input, edited ? input : next);
  }
});

for (const field of ["phase", "internal_chat_message_metadata_passthrough"]) {
  it(`sends full history when native replay omits assistant ${field}`, async t => {
    const original = media.output[2];
    const { provider, frames } = await fixture(t, { reply: n => events(n, [original]) });
    const replay: Item = { ...original };
    delete replay[field];
    const input = [...normalizeNativeResponsesInput("first"), replay, ...normalizeNativeResponsesInput("next")];
    await provider.createResponse({ ...request, input: "first" });
    await provider.createResponse({ ...request, input });
    assert.equal(frames[1].previous_response_id, undefined);
    assert.deepEqual(frames[1].input, input);
  });
}

it("does not commit malformed, incomplete, or conflicting output to local or WS history", async t => {
  const { provider, frames, handshakes } = await fixture(t, {
    reply: n => media.invalid_streams[n - 1],
  });
  for (const stream of media.invalid_streams) {
    const previousResponseId = stream.at(-1).response.id;
    await assert.rejects(provider.createResponse(request), ChatGPTOAuthProtocolError, previousResponseId);
    const expected = previousResponseId === previousResponseId.trim() ? /unknown/ : /previous_response_id must/;
    await assert.rejects(provider.createResponse({ ...request, previousResponseId }), expected);
  }
  assert.equal(frames.length, media.invalid_streams.length);
  assert.equal(handshakes.length, frames.length);
  assert.ok(frames.every(frame => frame.previous_response_id === undefined));
});

it("continues on the same socket with reasoning sealed at completion", async t => {
  const sealed = { ...reasoning, encrypted_content: "gAAAA_cipher" };
  const { provider, frames, handshakes } = await fixture(t, {
    transport: "ws",
    reply: n => n === 1 ? [
      { type: "response.output_item.done", output_index: 0, item: { ...reasoning, encrypted_content: null } },
      { type: "response.output_item.done", output_index: 1, item: call },
      { type: "response.completed", response: { id: "resp_1", output: [sealed, call] } },
    ] : events(n),
  });
  const options = { model, promptCacheKey: "test-session", responsesLite: false };
  const first = await provider.createResponse({ ...options, input: "first" });
  assert.deepEqual(first.output, [sealed, call]);
  const result = { type: "function_call_output", call_id: call.call_id, output: "done" };
  await provider.createResponse({ ...options, input: [...frames[0].input, sealed, call, result] });
  assert.equal(handshakes.length, 1);
  assert.equal(frames[1].previous_response_id, first.id);
  assert.deepEqual(frames[1].input, [result]);
});

it("restores done items when WS response.completed arrives with empty output and continues on the same socket", async t => {
  const doneItems: Item[] = [
    { type: "reasoning", id: "rs_ws_1", encrypted_content: "enc_ws_1", summary: [{ type: "summary_text", text: "plan" }] },
    { type: "function_call", id: "fc_ws_1", call_id: "call_ws_1", name: "lookup", arguments: "{\"id\":1}" },
    { type: "message", id: "msg_ws_1", role: "assistant", content: [{ type: "output_text", text: "Calling tool." }] },
  ];
  const { provider, frames, handshakes } = await fixture(t, {
    transport: "ws",
    reply: n => n === 1 ? [
      ...doneItems.map((item, output_index) => ({ type: "response.output_item.done", output_index, item })),
      { type: "response.completed", response: { id: "resp_ws_empty", output: [] } },
    ] : events(n),
  });
  const first = await provider.createResponse({ ...request, input: "first", responsesLite: false });
  assert.deepEqual(first.output, doneItems);
  assert.equal(first.output_text, "Calling tool.");
  const toolResult = { type: "function_call_output", call_id: "call_ws_1", output: "done" };
  await provider.createResponse({
    ...request,
    input: [...frames[0].input, ...doneItems, toolResult],
    responsesLite: false,
  });
  assert.equal(handshakes.length, 1);
  assert.equal(frames[1].previous_response_id, "resp_ws_empty");
  assert.deepEqual(frames[1].input, [toolResult]);
});

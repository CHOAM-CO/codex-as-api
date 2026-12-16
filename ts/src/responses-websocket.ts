import { on, once } from "node:events";
import { isDeepStrictEqual } from "node:util";
import WebSocket from "ws";
import { ChatGPTOAuthProtocolError, ChatGPTOAuthUnavailableError } from "./auth.js";
import { parseJsonStrict } from "./utf8-json.js";

type Item = Record<string, unknown>;
type Headers = Record<string, string>;

export interface ResponseTurn {
  payload: Item;
  // Set by the consumer only after it has validated response.completed.
  completed?: { id: string; output: Item[] };
}

interface StreamOptions {
  url: string;
  headers: Headers;
  lite: boolean;
  timeout: number;
  signal?: AbortSignal;
  onEtag: (etag: string | null) => void;
}

interface IdleSession {
  socket: WebSocket;
  headers: Headers;
  attributes: Item;
  input: Item[];
  output: Item[];
  id: string;
  timer: NodeJS.Timeout;
}

export class UpgradeError extends Error {
  constructor(readonly status?: number) {
    super(`Responses WebSocket handshake failed${status ? `: HTTP ${status}` : ""}`);
  }
}

// The chat facades replay assistant items without server-generated decorations.
// Never apply this normalization to prior request input (including old images).
function replayItem(item: Item): Item {
  if (item.type !== "message" && item.type !== "function_call" && item.type !== "reasoning") return item;
  const { id, status, phase, internal_chat_message_metadata_passthrough, ...rest } = item;
  if (item.type === "message" && item.role === "assistant") {
    rest.content = (item.content as Item[]).map(({ annotations, logprobs, ...part }) => part);
  } else if (item.type === "reasoning") {
    rest.summary ??= [];
    if (rest.content == null || (Array.isArray(rest.content) && !rest.content.length)) delete rest.content;
  } else if (item.type === "function_call") {
    if (rest.namespace == null) delete rest.namespace;
    if (rest.encrypted_function_args == null) delete rest.encrypted_function_args;
  }
  return rest;
}

function sameOutput(a: Item, b: Item): boolean {
  if (isDeepStrictEqual(a, b)) return true;
  if (a.type !== b.type) return false;
  const previous = replayItem(a);
  const replay = replayItem(b);
  if (a.type === "function_call" && a.arguments !== b.arguments) {
    // Anthropic tool_use.input is an object, not the original JSON string.
    try {
      previous.arguments = parseJsonStrict(a.arguments as string);
      replay.arguments = parseJsonStrict(b.arguments as string);
    } catch {
      return false;
    }
  }
  return isDeepStrictEqual(previous, replay);
}

function continuation(session: IdleSession, attributes: Item, input: Item[]) {
  const offset = session.input.length;
  const end = offset + session.output.length;
  if (input.length < end || !isDeepStrictEqual(attributes, session.attributes)
    || !isDeepStrictEqual(input.slice(0, offset), session.input)
    || !session.output.every((item, i) => sameOutput(item, input[offset + i]))) return;
  return { previous_response_id: session.id, input: input.slice(end) };
}

function rejectsContinuation(event: Item): boolean {
  const error = event.type === "error" ? event.error : event.type === "response.failed"
    ? (event.response as Item)?.error : undefined;
  const detail = error as Item | undefined;
  return detail?.code === "previous_response_not_found"
    || detail?.param === "previous_response_id"
    || /previous_response_id/i.test(String(detail?.code ?? "") + " " + String(detail?.message ?? ""));
}

function decodeFrame(data: Buffer, binary: boolean): Item {
  if (binary) throw new ChatGPTOAuthProtocolError("Responses WebSocket expected a text frame");
  let event: unknown;
  try {
    event = parseJsonStrict(data.toString());
  } catch {
    throw new ChatGPTOAuthProtocolError("Responses WebSocket event is not valid JSON");
  }
  if (!event || typeof event !== "object" || Array.isArray(event)) {
    throw new ChatGPTOAuthProtocolError("Responses WebSocket event must be a JSON object");
  }
  return event as Item;
}

// A continuation may be rejected after routing metadata, before output starts.
// Keep that prelude private until we know which response the caller will see.
const PRELUDE = new Set([
  "response.created", "response.queued", "response.in_progress", "response.metadata", "codex.response.metadata",
]);

async function* exchange(
  socket: WebSocket, attributes: Item, input: Item[], session: IdleSession | undefined,
  { timeout, signal }: StreamOptions,
): AsyncGenerator<Item> {
  let delta = session && continuation(session, attributes, input);
  const send = (turnState?: string) => socket.send(JSON.stringify({
    type: "response.create", ...attributes, ...(delta ?? { input }),
    ...(turnState ? { client_metadata: { ...attributes.client_metadata as Item, "x-codex-turn-state": turnState } } : {}),
  }));
  const disconnected = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    socket.terminate();
  }, timeout).unref();
  const disconnect = () => {
    clearTimeout(timer);
    disconnected.abort();
  };
  socket.once("close", disconnect);
  const frames = on(socket, "message", { signal: disconnected.signal });
  const prelude: Item[] = [];
  try {
    send();
    for await (const [data, binary] of frames) {
      timer.refresh();
      signal?.throwIfAborted();
      const event = decodeFrame(data, binary);
      if (delta && PRELUDE.has(event.type as string)) {
        prelude.push(event);
        continue;
      }
      if (delta && rejectsContinuation(event)) {
        const metadata = prelude.find(e => e.type === "response.metadata");
        const turnState = (metadata?.headers as Headers)?.["x-codex-turn-state"];
        prelude.length = 0;
        delta = undefined;
        send(turnState);
        continue;
      }
      if (delta) {
        delta = undefined;
        yield* prelude;
        prelude.length = 0;
      }
      yield event;
      if (event.type === "response.completed") return;
    }
  } catch (err) {
    if (timedOut) throw new ChatGPTOAuthUnavailableError("Responses WebSocket exceeded its idle timeout");
    throw err;
  } finally {
    socket.off("close", disconnect);
    disconnect();
  }
}

export class ResponsesWebSockets {
  // Only idle sockets are available to borrow. Concurrent turns get their own
  // connection and can never send a frame to an in-flight turn's socket.
  private readonly idle = new Map<string, IdleSession>();
  private readonly active = new Set<WebSocket>();
  private closed = false;

  close(): void {
    this.closed = true;
    for (const key of this.idle.keys()) this.evict(key);
    for (const socket of this.active) socket.terminate();
  }

  private evict(key: string): void {
    const session = this.idle.get(key);
    if (!session) return;
    this.idle.delete(key);
    clearTimeout(session.timer);
    session.socket.terminate();
  }

  private async handshake(key: string, socket: WebSocket, options: StreamOptions): Promise<void> {
    let status: number | undefined;
    socket.once("unexpected-response", (_, response) => {
      status = response.statusCode;
      response.destroy();
      socket.terminate();
    });
    socket.once("upgrade", response => {
      options.onEtag(response.headers["x-models-etag"] as string ?? null);
    });
    socket.on("error", () => socket.terminate());
    socket.once("close", () => {
      if (this.idle.get(key)?.socket === socket) this.evict(key);
    });
    try {
      await once(socket, "open");
    } catch {
      options.signal?.throwIfAborted();
      if (this.closed) throw new ChatGPTOAuthUnavailableError("Responses WebSocket provider closed");
      throw new UpgradeError(status);
    }
  }

  async *stream(turn: ResponseTurn, options: StreamOptions): AsyncGenerator<Item> {
    const { headers, signal, timeout } = options;
    const key = JSON.stringify([headers["ChatGPT-Account-Id"], headers["session-id"]]);
    signal?.throwIfAborted();
    const { input: items, ...properties } = turn.payload;
    const attributes = structuredClone(properties);
    const input = items as Item[];
    if (options.lite) {
      attributes.client_metadata = {
        ...attributes.client_metadata as Item,
        ws_request_header_x_openai_internal_codex_responses_lite: "true",
      };
    }
    let session = this.idle.get(key);
    if (session && (session.socket.readyState !== WebSocket.OPEN || !isDeepStrictEqual(session.headers, headers))) {
      this.evict(key);
      session = undefined;
    }
    if (session) {
      clearTimeout(session.timer);
      this.idle.delete(key);
    }
    while (!this.closed) {
      signal?.throwIfAborted();
      const socket = session?.socket ?? new WebSocket(options.url.replace(/^http/i, "ws"), {
        headers, handshakeTimeout: timeout,
      });
      this.active.add(socket);
      const terminate = () => socket.terminate();
      signal?.addEventListener("abort", terminate, { once: true });
      let yielded = false;
      try {
        if (!session) await this.handshake(key, socket, options);
        for await (const event of exchange(socket, attributes, input, session, options)) {
          yielded = true;
          yield event;
        }
        return;
      } catch (err) {
        signal?.throwIfAborted();
        // A remote close can race borrowing an idle socket. Never replay output.
        if (!session || yielded || socket.readyState !== WebSocket.CLOSED
          || err instanceof ChatGPTOAuthProtocolError || err instanceof ChatGPTOAuthUnavailableError) {
          throw err;
        }
        session = undefined;
      } finally {
        signal?.removeEventListener("abort", terminate);
        this.active.delete(socket);
        if (!this.closed && turn.completed && socket.readyState === WebSocket.OPEN) {
          this.evict(key);
          this.idle.set(key, {
            socket, headers, attributes, input,
            id: turn.completed.id, output: structuredClone(turn.completed.output),
            timer: setTimeout(() => this.evict(key), 300_000).unref(),
          });
          if (this.idle.size > 32) this.evict(this.idle.keys().next().value!);
        } else {
          socket.terminate();
        }
      }
    }
    throw new ChatGPTOAuthUnavailableError("Responses WebSocket provider closed");
  }
}

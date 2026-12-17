import { on, once } from "node:events";
import type { Socket } from "node:net";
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

interface Connection {
  socket: WebSocket;
  tcpSocket?: Socket;
  maxMessageBytes?: number;
}

interface IdleSession extends Connection {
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

export class MessageTooLargeError extends ChatGPTOAuthUnavailableError {}

export function wsHeader(headers: unknown, name: string): string | undefined {
  for (const [key, value] of Object.entries(headers ?? {})) {
    if (key.toLowerCase() !== name) continue;
    if (name !== "retry-after") return typeof value === "string" ? value : undefined;
    if (typeof value === "number" && Number.isFinite(value) && value >= 0) return String(value);
    if (typeof value === "string" && !/[\r\n]/.test(value)) return value.replace(/^[ \t]+|[ \t]+$/g, "") || undefined;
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

function replayArguments(text: string): unknown {
  const parsed = parseJsonStrict(text);
  // Skip quoted strings. Only normalize JSON whose numeric tokens round-trip exactly.
  for (const [token] of text.matchAll(/"(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g)) {
    if (token[0] !== '"' && String(Number(token)) !== token) throw new SyntaxError("Inexact argument number");
  }
  return parsed;
}

function sameOutput(a: Item, b: Item): boolean {
  if (isDeepStrictEqual(a, b)) return true;
  if (a.type !== b.type) return false;
  const previous = replayItem(a);
  const replay = replayItem(b);
  if (a.type === "function_call" && a.arguments !== b.arguments) {
    // Anthropic tool_use.input is an object, not the original JSON string.
    try {
      previous.arguments = replayArguments(a.arguments as string);
      replay.arguments = replayArguments(b.arguments as string);
    } catch {
      return false;
    }
  }
  return isDeepStrictEqual(previous, replay);
}

function stableAttributes({ client_metadata, ...attributes }: Item): Item {
  const { turn_id, "x-codex-turn-metadata": turnMetadata, ...stable } = (client_metadata ?? {}) as Item;
  return { ...attributes, client_metadata: stable };
}

function continuation(session: IdleSession, attributes: Item, input: Item[]) {
  const offset = session.input.length;
  const end = offset + session.output.length;
  if (input.length < end || !isDeepStrictEqual(stableAttributes(attributes), stableAttributes(session.attributes))
    || !isDeepStrictEqual(input.slice(0, offset), session.input)
    || !session.output.every((item, i) => sameOutput(item, input[offset + i]))) return;
  return { previous_response_id: session.id, input: input.slice(end) };
}

function frameError(event: Item): Item | undefined {
  const error = event.type === "error" ? event.error : event.type === "response.failed"
    ? (event.response as Item)?.error : undefined;
  return error as Item | undefined;
}

function rejectsContinuation(event: Item, detail: Item): boolean {
  const status = event.status ?? event.status_code ?? detail.status ?? detail.status_code;
  if (status === 429 || /rate_limit|auth|quota|invalid_api_key/i.test(String(detail.code))) return false;
  if (detail.code === "previous_response_not_found" || detail.param === "previous_response_id") return true;
  return (status == null || status === 400 || status === 404)
    && /\bprevious_response_id\b/i.test(String(detail.message))
    && /invalid|unknown|not found|expired|unsupported|not supported|rejected|does not exist/i.test(String(detail.message));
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

// A reused socket can expire after routing metadata, even on a full-input send.
// Keep that prelude private until we know which response the caller will see.
const TERMINAL = new Set(["error", "response.completed", "response.failed", "response.incomplete"]);
const OUTPUT = /^response\.(?:output_|reasoning_|content_part\.|\w+_call|audio\.|refusal\.|mcp_|shell_|code_interpreter_)/;

interface Attempt {
  sent?: "full" | "delta";
  yielded: boolean;
  closeCode?: number;
}

async function* exchange(
  connection: Connection, attributes: Item, input: Item[], session: IdleSession | undefined,
  { timeout, signal, onEtag }: StreamOptions, attempt: Attempt, retryTurnState?: string,
): AsyncGenerator<Item, { turnState?: string } | void> {
  const { socket, maxMessageBytes } = connection;
  let turnState = retryTurnState;
  let delta = session && continuation(session, attributes, input);
  const send = () => {
    const frame = JSON.stringify({
      type: "response.create", ...attributes, ...(delta ?? { input }),
      ...(turnState ? { client_metadata: { ...attributes.client_metadata as Item, "x-codex-turn-state": turnState } } : {}),
    });
    if (maxMessageBytes && Buffer.byteLength(frame, "utf8") > maxMessageBytes) {
      throw new MessageTooLargeError(`Responses WebSocket message exceeds the server limit of ${maxMessageBytes} bytes`);
    }
    socket.send(frame);
    attempt.sent = delta ? "delta" : "full";
  };
  const disconnected = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    socket.terminate();
  }, timeout).unref();
  const disconnect = (code?: number) => {
    if (code !== undefined) attempt.closeCode = code;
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
      if (event.type === "response.metadata" || event.type === "codex.response.metadata") {
        const etag = wsHeader(event.headers, "x-models-etag");
        if (etag) onEtag(etag);
        turnState = wsHeader(event.headers, "x-codex-turn-state") ?? wsHeader(event.metadata, "x-codex-turn-state") ?? turnState;
      }
      const canReconnect = session && !attempt.yielded;
      const detail = frameError(event);
      if (detail?.code === "websocket_connection_limit_reached") {
        if (canReconnect) return {};
        // Use the provider's wrapped error path for redaction and Retry-After.
        yield { type: "error", status: 503, error: detail, headers: event.headers };
        return;
      }
      if (canReconnect && typeof event.type === "string" && !TERMINAL.has(event.type) && !OUTPUT.test(event.type)) {
        prelude.push(event);
        continue;
      }
      if (delta && detail && rejectsContinuation(event, detail)) {
        // The provider rejected the continuation, so retire this socket and resend the full input
        // on a fresh one, echoing the turn state only for that retry.
        return { turnState };
      }
      if (!attempt.yielded) {
        attempt.yielded = true;
        delta = undefined;
        for (const buffered of prelude) {
          yield buffered;
          signal?.throwIfAborted();
        }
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

  private async handshake(key: string, connection: Connection, options: StreamOptions): Promise<void> {
    const { socket } = connection;
    let status: number | undefined;
    socket.once("unexpected-response", (_, response) => {
      status = response.statusCode;
      response.destroy();
      socket.terminate();
    });
    socket.once("upgrade", response => {
      connection.tcpSocket = response.socket;
      const bytes = response.headers["x-codex-websocket-max-message-bytes"];
      if (typeof bytes === "string" && /^\d+$/.test(bytes) && Number(bytes) > 0) {
        connection.maxMessageBytes = Number(bytes);
      }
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
    const key = JSON.stringify([headers["ChatGPT-Account-Id"], headers["session-id"], headers["thread-id"]]);
    signal?.throwIfAborted();
    const { input: items, ...attributes } = structuredClone(turn.payload);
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
      session.tcpSocket?.ref();
    }
    let retryTurnState: string | undefined;
    while (!this.closed) {
      signal?.throwIfAborted();
      const socket = session?.socket ?? new WebSocket(options.url.replace(/^http/i, "ws"), {
        headers, handshakeTimeout: timeout,
      });
      const connection: Connection = session ?? { socket };
      const attempt: Attempt = { yielded: false };
      this.active.add(socket);
      const terminate = () => socket.terminate();
      signal?.addEventListener("abort", terminate, { once: true });
      try {
        if (!session) await this.handshake(key, connection, options);
        const result = yield* exchange(connection, attributes, input, session, options, attempt, retryTurnState);
        if (!result) return;
        retryTurnState = result.turnState;
      } catch (err) {
        signal?.throwIfAborted();
        if (!attempt.yielded && attempt.closeCode === 1009) {
          throw new MessageTooLargeError("Responses WebSocket message too large (close 1009)");
        }
        // A remote close can race borrowing an idle socket. Never replay output.
        if (!session || attempt.yielded || attempt.sent === "full" || socket.readyState !== WebSocket.CLOSED
          || err instanceof ChatGPTOAuthProtocolError || err instanceof ChatGPTOAuthUnavailableError) {
          throw err;
        }
      } finally {
        signal?.removeEventListener("abort", terminate);
        this.active.delete(socket);
        if (!this.closed && turn.completed && socket.readyState === WebSocket.OPEN) {
          this.evict(key);
          connection.tcpSocket?.unref();
          this.idle.set(key, {
            ...connection, headers, attributes, input,
            id: turn.completed.id, output: turn.completed.output,
            timer: setTimeout(() => this.evict(key), 300_000).unref(),
          });
          if (this.idle.size > 32) this.evict(this.idle.keys().next().value!);
        } else {
          socket.terminate();
        }
      }
      session = undefined;
    }
    throw new ChatGPTOAuthUnavailableError("Responses WebSocket provider closed");
  }
}

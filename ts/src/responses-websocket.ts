import { createHash } from "node:crypto";
import { on, once } from "node:events";
import type { Socket } from "node:net";
import WebSocket from "ws";
import {
  ChatGPTOAuthError, ChatGPTOAuthProtocolError, ChatGPTOAuthUnavailableError, parseRetryAfter, upstreamEventError,
} from "./auth.js";
import { cloneJson, copyJsonObject, jsonEqual, parseJsonStrict, stringifyJson } from "./utf8-json.js";

type Item = Record<string, unknown>;
type Headers = Record<string, string>;

export interface ResponseTurn {
  payload: Item;
  previousResponseId?: string;
  native: boolean;
  provenanceOnly: boolean;
  compHash?: string;
  hasChain: (id: string) => boolean;
  // Set by the consumer only after it has validated response.completed.
  validated?: boolean;
  release?: (completed?: { id: string; output: Item[] }) => void;
}

interface ResponsesWebSocketOptions {
  url: string;
  headers: Headers;
  lite: boolean;
  timeout: number;
  signal: AbortSignal;
  onEtag: (etag: string | null) => void;
  validateEvent: (event: Item) => {
    details: Item[];
    protectedStatus: boolean;
    status?: number;
    message: string;
    retryAfter?: string;
  } | "ignore" | undefined;
}

interface Connection {
  socket: WebSocket;
  tcpSocket?: Socket;
  maxMessageBytes?: number;
  protocolError?: ChatGPTOAuthProtocolError;
}

interface RequestPrefix {
  inputHashes: Buffer[];
  attributesHash: Buffer;
  provenanceOnly: boolean;
  compHash?: string;
}

interface IdleSession extends RequestPrefix {
  connection: Connection;
  headers: Headers;
  output: Item[];
  id: string;
  timer: NodeJS.Timeout;
}

export class UpgradeError extends Error {
  constructor(readonly status?: number, readonly retryAfter?: string) {
    super(`Responses WebSocket handshake failed${status ? `: HTTP ${status}` : ""}`);
  }
}

export class MessageTooLargeError extends ChatGPTOAuthUnavailableError {}

export function wsHeader(headers: unknown, name: string): string | undefined {
  for (const [key, value] of Object.entries(headers ?? {})) {
    if (key.toLowerCase() !== name) continue;
    if (name !== "retry-after") return typeof value === "string" ? value : undefined;
    const hint = typeof value === "string" ? parseRetryAfter(value)
      : typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? String(value) : undefined;
    if (hint !== undefined) return hint;
  }
}

// The chat facades replay assistant items without server-generated decorations.
// Never apply this normalization to prior request input (including old images).
function replayItem(item: Item, supplied: Item, native: boolean): Item {
  if (item.type !== "message" && item.type !== "function_call" && item.type !== "reasoning") return item;
  const rest = copyJsonObject(item);
  const decorations = native ? ["id", "status"] : ["id", "status", "phase", "internal_chat_message_metadata_passthrough"];
  for (const field of decorations) {
    if (supplied[field] === undefined) delete rest[field];
  }
  if (item.type === "message" && item.role === "assistant") {
    const content = supplied.content as Item[];
    rest.content = (item.content as Item[]).map((part, i) => {
      const normalized = copyJsonObject(part);
      if (content[i]?.annotations === undefined) delete normalized.annotations;
      if (content[i]?.logprobs === undefined) delete normalized.logprobs;
      return normalized;
    });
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

function sameOutput(a: Item, b: Item, native: boolean): boolean {
  if (a.type !== b.type) return false;
  const previous = replayItem(a, b, native);
  const replay = replayItem(b, b, native);
  if (a.type === "function_call" && a.arguments !== b.arguments) {
    // Anthropic tool_use.input is an object, not the original JSON string.
    try {
      if (!jsonEqual(replayArguments(a.arguments as string), replayArguments(b.arguments as string))) return false;
      previous.arguments = "";
      replay.arguments = "";
    } catch {
      return false;
    }
  }
  return stringifyJson(previous) === stringifyJson(replay);
}

function stableAttributes(attributes: Item): string {
  const stable = copyJsonObject((attributes.client_metadata ?? {}) as Item);
  delete stable.turn_id;
  delete stable["x-codex-turn-metadata"];
  return stringifyJson({ ...attributes, client_metadata: stable });
}

function sha256(text: string): Buffer {
  return createHash("sha256").update(text).digest();
}

function continuation(session: IdleSession, prefix: RequestPrefix, input: Item[], turn: ResponseTurn) {
  if (turn.previousResponseId !== undefined && turn.previousResponseId !== session.id) return;
  if (session.provenanceOnly !== turn.provenanceOnly || !turn.hasChain(session.id)) return;
  if (session.compHash !== undefined && turn.compHash !== undefined && session.compHash !== turn.compHash) return;
  const offset = session.inputHashes.length;
  const end = offset + session.output.length;
  // The request prefix, including tool schemas, must match in wire order.
  if (input.length < end || !session.attributesHash.equals(prefix.attributesHash)
    || !session.inputHashes.every((hash, i) => hash.equals(prefix.inputHashes[i]))
    || !session.output.every((item, i) => sameOutput(item, input[offset + i], turn.native))) return;
  return { previous_response_id: session.id, input: input.slice(end) };
}

function continuationStatus(status: unknown): boolean {
  return status == null || status === 400 || status === 404;
}

function rejectsContinuation(status: unknown, detail: Item): boolean {
  if (!continuationStatus(detail.status ?? detail.status_code)) return false;
  if (/rate_limit|auth|quota|invalid_api_key/i.test(String(detail.code))) return false;
  if (detail.code === "previous_response_not_found" || detail.param === "previous_response_id") return true;
  return continuationStatus(status)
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
const OUTPUT = /^response\.(?:output_|reasoning_|content_part\.|\w+_call|audio\.|refusal\.|mcp_|shell_|code_interpreter_)/;

interface Attempt {
  sent?: "full" | "delta";
  yielded: boolean;
  closeCode?: number;
}

async function* exchange(
  connection: Connection, attributes: Item, input: Item[], session: IdleSession | undefined,
  delta: ReturnType<typeof continuation>, { timeout, signal, onEtag, validateEvent }: ResponsesWebSocketOptions,
  attempt: Attempt, retryTurnState?: string,
): AsyncGenerator<Item, { turnState?: string } | void> {
  const { socket, maxMessageBytes } = connection;
  let turnState = retryTurnState;
  const send = () => {
    const frame = stringifyJson({
      type: "response.create", ...attributes, ...(delta ?? { input }),
      ...(turnState ? {
        client_metadata: copyJsonObject(attributes.client_metadata as Item, { "x-codex-turn-state": turnState }),
      } : {}),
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
      signal.throwIfAborted();
      const event = decodeFrame(data, binary);
      const failure = validateEvent(event);
      if (event.type === "response.metadata" || event.type === "codex.response.metadata") {
        const etag = wsHeader(event.headers, "x-models-etag");
        if (etag) onEtag(etag);
        turnState = wsHeader(event.headers, "x-codex-turn-state") ?? wsHeader(event.metadata, "x-codex-turn-state") ?? turnState;
      }
      if (failure === "ignore") continue;
      const canReconnect = session && !attempt.yielded;
      if (failure) {
        const { status, protectedStatus, details, message, retryAfter } = failure;
        if (!protectedStatus && details.some(detail => detail.code === "websocket_connection_limit_reached")) {
          if (canReconnect) return {};
          throw upstreamEventError(503, message, retryAfter);
        }
        if (delta && !protectedStatus && details.some(detail => rejectsContinuation(status, detail))) return { turnState };
        throw upstreamEventError(status ?? 502, message, retryAfter);
      }
      if (canReconnect && event.type !== "response.completed" && !OUTPUT.test(event.type as string)) {
        prelude.push(event);
        continue;
      }
      if (!attempt.yielded) {
        attempt.yielded = true;
        delta = undefined;
        for (const buffered of prelude) {
          yield buffered;
          signal.throwIfAborted();
        }
        prelude.length = 0;
      }
      yield event;
      signal.throwIfAborted();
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
    session.connection.socket.terminate();
  }

  private async handshake(key: string, connection: Connection, options: ResponsesWebSocketOptions): Promise<void> {
    const { socket } = connection;
    let status: number | undefined;
    let retryAfter: string | undefined;
    socket.once("unexpected-response", (_, response) => {
      status = response.statusCode;
      retryAfter = wsHeader(response.headers, "retry-after");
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
    socket.on("error", (error: NodeJS.ErrnoException) => {
      // Remember receiver failures before close can look like a stale idle socket.
      if (error.code?.startsWith("WS_ERR_")) {
        connection.protocolError = new ChatGPTOAuthProtocolError("Responses WebSocket received an invalid frame");
      }
      socket.terminate();
    });
    socket.once("close", () => {
      this.active.delete(socket);
      if (this.idle.get(key)?.connection.socket === socket) this.evict(key);
    });
    try {
      await once(socket, "open");
    } catch {
      options.signal.throwIfAborted();
      if (this.closed) throw new ChatGPTOAuthUnavailableError("Responses WebSocket provider closed");
      throw new UpgradeError(status, retryAfter);
    }
  }

  async *stream(turn: ResponseTurn, options: ResponsesWebSocketOptions): AsyncGenerator<Item> {
    const { headers, signal, timeout } = options;
    const key = JSON.stringify([headers["ChatGPT-Account-Id"], headers["session-id"], headers["thread-id"]]);
    signal.throwIfAborted();
    const { input: items, ...attributes } = cloneJson(turn.payload);
    const input = items as Item[];
    if (options.lite) {
      attributes.client_metadata = copyJsonObject(attributes.client_metadata as Item, {
        ws_request_header_x_openai_internal_codex_responses_lite: "true",
      });
    }
    const prefix: RequestPrefix = {
      inputHashes: input.map(item => sha256(stringifyJson(item))),
      attributesHash: sha256(stableAttributes(attributes)),
      provenanceOnly: turn.provenanceOnly, compHash: turn.compHash,
    };
    let session = this.idle.get(key);
    if (session && (session.connection.socket.readyState !== WebSocket.OPEN || !jsonEqual(session.headers, headers))) {
      this.evict(key);
      session = undefined;
    }
    if (session) {
      clearTimeout(session.timer);
      this.idle.delete(key);
      session.connection.tcpSocket?.ref();
    }
    let retryTurnState: string | undefined;
    while (!this.closed) {
      const connection: Connection = session?.connection ?? {
        socket: new WebSocket(options.url.replace(/^http/i, "ws"), { headers, handshakeTimeout: timeout }),
      };
      const { socket } = connection;
      const attempt: Attempt = { yielded: false };
      this.active.add(socket);
      const abort = () => {
        this.active.delete(socket);
        socket.terminate();
      };
      signal.addEventListener("abort", abort, { once: true });
      try {
        if (!session) {
          await this.handshake(key, connection, options);
          signal.throwIfAborted();
        }
        const delta = session && continuation(session, prefix, input, turn);
        const result = yield* exchange(connection, attributes, input, session, delta, options, attempt, retryTurnState);
        if (!result) return;
        signal.throwIfAborted();
        retryTurnState = result.turnState;
      } catch (err) {
        signal.throwIfAborted();
        if (connection.protocolError) throw connection.protocolError;
        if (!attempt.yielded && attempt.closeCode === 1009) {
          throw new MessageTooLargeError("Responses WebSocket message too large (close 1009)");
        }
        // A remote close can race borrowing an idle socket. Never replay output.
        if (!session || attempt.yielded || attempt.sent === "full" || socket.readyState !== WebSocket.CLOSED
          || err instanceof ChatGPTOAuthError) {
          throw err;
        }
      } finally {
        signal.removeEventListener("abort", abort);
        if (turn.validated) {
          // Keep a validated turn unavailable to borrowers until downstream delivery.
          turn.release = completed => {
            this.active.delete(socket);
            if (!completed || this.closed || socket.readyState !== WebSocket.OPEN) {
              socket.terminate();
              return;
            }
            this.evict(key);
            connection.tcpSocket?.unref();
            this.idle.set(key, {
              connection, headers, ...prefix, ...completed,
              timer: setTimeout(this.evict.bind(this, key), 300_000).unref(),
            });
            if (this.idle.size > 32) this.evict(this.idle.keys().next().value!);
          };
        } else {
          abort();
        }
      }
      session = undefined;
    }
    throw new ChatGPTOAuthUnavailableError("Responses WebSocket provider closed");
  }
}

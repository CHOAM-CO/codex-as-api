export function decodeUtf8Strict(bytes: Uint8Array): string {
  return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
}

export function isRecordValue(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function jsonEqual(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (Array.isArray(a) && Array.isArray(b)) {
    return a.length === b.length && a.every((value, i) => jsonEqual(value, b[i]));
  }
  if (!isRecordValue(a) || !isRecordValue(b)) return false;
  const keys = Object.keys(a);
  return keys.length === Object.keys(b).length
    && keys.every(key => Object.hasOwn(b, key) && jsonEqual(a[key], b[key]));
}

function hasUnpairedSurrogate(value: string): boolean {
  for (let index = 0; index < value.length; index++) {
    const code = value.charCodeAt(index);
    if (code >= 0xd800 && code <= 0xdbff) {
      const next = value.charCodeAt(index + 1);
      if (!(next >= 0xdc00 && next <= 0xdfff)) return true;
      index++;
    } else if (code >= 0xdc00 && code <= 0xdfff) {
      return true;
    }
  }
  return false;
}

function validateJsonValue(value: unknown): void {
  if (typeof value === "number") {
    if (!Number.isFinite(value)) throw new SyntaxError("JSON numbers must be finite");
    if (Number.isInteger(value) && !Number.isSafeInteger(value)) {
      throw new SyntaxError("JSON integers must be exactly representable");
    }
    return;
  }
  if (typeof value === "string") {
    if (hasUnpairedSurrogate(value)) {
      throw new SyntaxError("JSON strings must not contain unpaired surrogates");
    }
    return;
  }
  if (Array.isArray(value)) {
    for (const item of value) validateJsonValue(item);
    return;
  }
  if (value !== null && typeof value === "object") {
    for (const [key, item] of Object.entries(value)) {
      if (hasUnpairedSurrogate(key)) {
        throw new SyntaxError("JSON object keys must not contain unpaired surrogates");
      }
      validateJsonValue(item);
    }
  }
}

// Object.keys moves array-index names ahead of other keys. Prefix every member
// name before parsing those documents so even escaped and duplicate keys retain
// JSON.parse's normal last-value, first-position semantics.
const wireOrder = new WeakMap<object, string[]>();

function restoreKeys(_key: string, value: unknown): unknown {
  if (!isRecordValue(value)) return value;
  const keys = Object.keys(value).map(key => key.slice(1));
  const result = Object.fromEntries(keys.map(key => [key, value["_" + key]]));
  if (Object.keys(result).some((key, i) => key !== keys[i])) wireOrder.set(result, keys);
  return result;
}

export function parseJsonStrict(text: string): unknown {
  const indexed = /"(?:\d|\\u003\d)+"\s*:/.test(text);
  if (indexed) {
    text = text.replace(/"[^"\\]*(?:\\.[^"\\]*)*"(\s*:)?/g,
      (token, colon) => colon ? '"_' + token.slice(1) : token);
  }
  const value: unknown = JSON.parse(text, indexed ? restoreKeys : undefined);
  validateJsonValue(value);
  return value;
}

export function copyJsonObject(value: Record<string, unknown>, changes?: Record<string, unknown>) {
  const copy = { ...value, ...changes };
  const order = wireOrder.get(value);
  if (order) wireOrder.set(copy, order);
  return copy;
}

export function cloneJson<T>(value: T): T {
  if (Array.isArray(value)) return value.map(cloneJson) as T;
  if (!isRecordValue(value)) return value;
  const copy = copyJsonObject(value);
  for (const key of Object.keys(copy)) copy[key] = cloneJson(copy[key]);
  return copy as T;
}

export function stringifyJson(value: unknown): string {
  return JSON.stringify(value, (_key, item) => {
    const order = wireOrder.get(item);
    if (!order) return item;
    return new Proxy(item, {
      ownKeys: target => [...new Set([...order, ...Reflect.ownKeys(target)])],
    });
  });
}

export async function parseJsonResponseStrict(
  response: globalThis.Response,
): Promise<unknown> {
  const bytes = new Uint8Array(await response.arrayBuffer());
  return parseJsonStrict(decodeUtf8Strict(bytes));
}

/**
 * Strict JSON Lines framing for the ovo RPC stream.
 *
 * Records are split on LF (`\n`) only — U+2028/U+2029 inside a JSON string do not terminate a
 * record. One trailing CR before the LF is stripped (CRLF peers); any other `\r` is left for
 * `JSON.parse` to reject. Records that are empty or whitespace-only are skipped.
 */

/** A line that was framed correctly but did not parse as JSON. */
export class JsonlError extends Error {
  /** The offending record text, without its line terminator. */
  readonly line: string;

  constructor(line: string, options?: { cause?: unknown }) {
    super(`invalid JSONL record: ${JSON.stringify(truncate(line))}`, options);
    this.name = "JsonlError";
    this.line = line;
  }
}

/** A record whose UTF-8 input crossed the decoder's byte limit. */
export class JsonlLimitError extends Error {
  /** The configured record limit in UTF-8 bytes. */
  readonly limitBytes: number;

  /** The record size at the first byte over the limit. */
  readonly actualBytes: number;

  constructor(limitBytes: number) {
    super(`JSONL record exceeds ${limitBytes} UTF-8 bytes`);
    this.name = "JsonlLimitError";
    this.limitBytes = limitBytes;
    this.actualBytes = limitBytes + 1;
  }
}

const MAX_LINE_PREVIEW = 80;
const DEFAULT_MAX_RECORD_BYTES = 64 * 1024 * 1024;
const LF = 0x0a;
const CR = 0x0d;
const HIGH_SURROGATE_START = 0xd800;
const HIGH_SURROGATE_END = 0xdbff;
const LOW_SURROGATE_START = 0xdc00;
const LOW_SURROGATE_END = 0xdfff;

function truncate(line: string): string {
  return line.length <= MAX_LINE_PREVIEW ? line : `${line.slice(0, MAX_LINE_PREVIEW)}…`;
}

function parseRecord(raw: string): unknown {
  const line = raw.endsWith("\r") ? raw.slice(0, -1) : raw;
  try {
    return JSON.parse(line) as unknown;
  } catch (error) {
    throw new JsonlError(line, { cause: error });
  }
}

function utf16CodeUnitAt(text: string, index: number): number {
  // oxlint-disable-next-line unicorn/prefer-code-point -- surrogate accounting needs UTF-16 code units
  return text.charCodeAt(index);
}

function replaceUnpairedSurrogates(text: string): string {
  const parts: string[] = [];
  let start = 0;
  let index = 0;
  while (index < text.length) {
    const code = utf16CodeUnitAt(text, index);
    if (code >= HIGH_SURROGATE_START && code <= HIGH_SURROGATE_END) {
      const next = index + 1 < text.length ? utf16CodeUnitAt(text, index + 1) : 0;
      if (next >= LOW_SURROGATE_START && next <= LOW_SURROGATE_END) {
        index += 2;
      } else {
        parts.push(text.slice(start, index), "\uFFFD");
        index += 1;
        start = index;
      }
    } else if (code >= LOW_SURROGATE_START && code <= LOW_SURROGATE_END) {
      parts.push(text.slice(start, index), "\uFFFD");
      index += 1;
      start = index;
    } else {
      index += 1;
    }
  }
  if (parts.length === 0) {
    return text;
  }
  parts.push(text.slice(start));
  return parts.join("");
}

/** Encodes one value as a JSONL record: `JSON.stringify(value)` plus LF. */
export function encodeJsonl(value: unknown): string {
  return `${JSON.stringify(value)}\n`;
}

class RecordByteLimit {
  readonly #limitBytes: number;
  #count = 0;
  #pendingCr = false;
  #pendingHighSurrogate = false;

  constructor(limitBytes: number) {
    this.#limitBytes = limitBytes;
  }

  pushBytes(bytes: Uint8Array): void {
    this.#resolveHighSurrogate();
    for (const byte of bytes) {
      this.#addUnit(1, byte === LF, byte === CR);
    }
  }

  pushText(text: string): void {
    let index = 0;
    if (this.#pendingHighSurrogate) {
      if (text.length === 0) {
        return;
      }
      const first = utf16CodeUnitAt(text, 0);
      if (first >= LOW_SURROGATE_START && first <= LOW_SURROGATE_END) {
        this.#addUnit(4, false, false);
        index = 1;
      } else {
        this.#addUnit(3, false, false);
      }
      this.#pendingHighSurrogate = false;
    }

    while (index < text.length) {
      const code = utf16CodeUnitAt(text, index);
      index += 1;
      if (code <= 0x7f) {
        this.#addUnit(1, code === LF, code === CR);
      } else if (code <= 0x7ff) {
        this.#addUnit(2, false, false);
      } else if (code >= HIGH_SURROGATE_START && code <= HIGH_SURROGATE_END) {
        if (index === text.length) {
          this.#deferHighSurrogate();
        } else {
          const next = utf16CodeUnitAt(text, index);
          if (next >= LOW_SURROGATE_START && next <= LOW_SURROGATE_END) {
            index += 1;
            this.#addUnit(4, false, false);
          } else {
            this.#addUnit(3, false, false);
          }
        }
      } else {
        this.#addUnit(3, false, false);
      }
    }
  }

  end(): void {
    this.#resolveHighSurrogate();
    this.#pendingCr = false;
    this.#count = 0;
  }

  #resolveHighSurrogate(): void {
    if (this.#pendingHighSurrogate) {
      this.#pendingHighSurrogate = false;
      this.#addUnit(3, false, false);
    }
  }

  #deferHighSurrogate(): void {
    this.#resolvePendingCrAsPayload();
    this.#pendingHighSurrogate = true;
  }

  #resolvePendingCrAsPayload(): void {
    if (this.#pendingCr) {
      this.#pendingCr = false;
      this.#addCount(1);
    }
  }

  #addUnit(size: number, isLf: boolean, isCr: boolean): void {
    if (this.#pendingCr) {
      this.#pendingCr = false;
      if (isLf) {
        this.#count = 0;
        return;
      }
      this.#addCount(1);
    }
    if (isLf) {
      this.#count = 0;
    } else if (isCr) {
      this.#pendingCr = true;
    } else {
      this.#addCount(size);
    }
  }

  #addCount(count: number): void {
    if (count > this.#limitBytes - this.#count) {
      this.#count = this.#limitBytes + 1;
      throw new JsonlLimitError(this.#limitBytes);
    }
    this.#count += count;
  }
}

/**
 * Incremental JSONL decoder. `push` accepts text or UTF-8 bytes — multibyte sequences may span
 * chunks — and returns the records completed so far. `end` flushes the decoder and parses a final
 * unterminated record.
 */
export class JsonlDecoder {
  #decoder = new TextDecoder();
  #tail = "";
  #pendingHighSurrogate: string | undefined;
  readonly #limit: RecordByteLimit;
  #failure: JsonlLimitError | undefined;

  constructor(maxRecordBytes: number = DEFAULT_MAX_RECORD_BYTES) {
    if (!Number.isSafeInteger(maxRecordBytes) || maxRecordBytes <= 0) {
      throw new RangeError("maxRecordBytes must be a positive safe integer");
    }
    this.#limit = new RecordByteLimit(maxRecordBytes);
  }

  /** Feeds a chunk and returns every record completed by it. */
  push(chunk: string | Uint8Array): unknown[] {
    this.#throwIfFailed();
    try {
      if (typeof chunk === "string") {
        this.#limit.pushText(chunk);
      } else {
        this.#limit.pushBytes(chunk);
      }
    } catch (error) {
      this.#poisonOnLimitError(error);
      throw error;
    }

    const records: unknown[] = [];
    if (typeof chunk === "string") {
      this.#pushText(chunk, records);
    } else {
      this.#pushBytes(chunk, records);
    }
    return records;
  }

  /** Flushes pending bytes and returns remaining records, including an unterminated tail. */
  end(): unknown[] {
    this.#throwIfFailed();
    try {
      this.#limit.end();
    } catch (error) {
      this.#poisonOnLimitError(error);
      throw error;
    }

    const records: unknown[] = [];
    this.#acceptFragment(this.#decoder.decode(), records);
    if (this.#pendingHighSurrogate !== undefined) {
      this.#pendingHighSurrogate = undefined;
      this.#acceptFragment("\uFFFD", records);
    }
    if (this.#tail.trim() !== "") {
      records.push(parseRecord(this.#tail));
    }
    this.#tail = "";
    return records;
  }

  #pushText(input: string, records: unknown[]): void {
    let prefix = this.#decoder.decode();
    if (input.length === 0) {
      this.#acceptFragment(prefix, records);
      return;
    }

    let rest = input;
    if (this.#pendingHighSurrogate !== undefined) {
      const first = utf16CodeUnitAt(rest, 0);
      if (first >= LOW_SURROGATE_START && first <= LOW_SURROGATE_END) {
        prefix += this.#pendingHighSurrogate + rest.slice(0, 1);
        rest = rest.slice(1);
      } else {
        prefix += "\uFFFD";
      }
      this.#pendingHighSurrogate = undefined;
    }

    if (rest.length > 0) {
      const last = utf16CodeUnitAt(rest, rest.length - 1);
      if (last >= HIGH_SURROGATE_START && last <= HIGH_SURROGATE_END) {
        this.#pendingHighSurrogate = rest.slice(-1);
        rest = rest.slice(0, -1);
      }
    }
    this.#acceptFragment(prefix, records);
    this.#acceptFragment(replaceUnpairedSurrogates(rest), records);
  }

  #pushBytes(bytes: Uint8Array, records: unknown[]): void {
    if (this.#pendingHighSurrogate !== undefined) {
      this.#pendingHighSurrogate = undefined;
      this.#acceptFragment("\uFFFD", records);
    }
    if (bytes.length > 0) {
      this.#acceptFragment(this.#decoder.decode(bytes, { stream: true }), records);
    }
  }

  #acceptFragment(fragment: string, records: unknown[]): void {
    let start = 0;
    for (;;) {
      const nl = fragment.indexOf("\n", start);
      if (nl === -1) {
        break;
      }
      const raw = this.#tail + fragment.slice(start, nl);
      if (raw.trim() !== "") {
        records.push(parseRecord(raw));
      }
      this.#tail = "";
      start = nl + 1;
    }
    this.#tail += fragment.slice(start);
  }

  #throwIfFailed(): void {
    if (this.#failure !== undefined) {
      throw this.#failure;
    }
  }

  #poisonOnLimitError(error: unknown): void {
    if (error instanceof JsonlLimitError) {
      this.#failure = error;
      this.#tail = "";
      this.#pendingHighSurrogate = undefined;
      this.#decoder = new TextDecoder();
    }
  }
}

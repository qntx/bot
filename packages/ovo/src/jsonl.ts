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
      this.#addByte(byte);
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
        this.#addOtherBytes(4);
        index = 1;
      } else {
        this.#addOtherBytes(3);
      }
      this.#pendingHighSurrogate = false;
    }

    while (index < text.length) {
      const code = utf16CodeUnitAt(text, index);
      index += 1;
      if (code <= 0x7f) {
        this.#addByte(code);
      } else if (code <= 0x7ff) {
        this.#addOtherBytes(2);
      } else if (code >= HIGH_SURROGATE_START && code <= HIGH_SURROGATE_END) {
        if (index === text.length) {
          this.#pendingHighSurrogate = true;
        } else {
          const next = utf16CodeUnitAt(text, index);
          if (next >= LOW_SURROGATE_START && next <= LOW_SURROGATE_END) {
            index += 1;
            this.#addOtherBytes(4);
          } else {
            this.#addOtherBytes(3);
          }
        }
      } else {
        this.#addOtherBytes(3);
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
      this.#addOtherBytes(3);
    }
  }

  #addByte(byte: number): void {
    if (this.#pendingCr) {
      this.#pendingCr = false;
      if (byte === LF) {
        this.#count = 0;
        return;
      }
      this.#addCount(1);
    }
    if (byte === LF) {
      this.#count = 0;
    } else if (byte === CR) {
      this.#pendingCr = true;
    } else {
      this.#addCount(1);
    }
  }

  #addOtherBytes(count: number): void {
    if (this.#pendingCr) {
      this.#pendingCr = false;
      this.#addCount(1);
    }
    this.#addCount(count);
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
  #buffer = "";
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
    this.#buffer +=
      typeof chunk === "string" ? chunk : this.#decoder.decode(chunk, { stream: true });
    return this.#drain(false);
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
    this.#buffer += this.#decoder.decode();
    return this.#drain(true);
  }

  #throwIfFailed(): void {
    if (this.#failure !== undefined) {
      throw this.#failure;
    }
  }

  #poisonOnLimitError(error: unknown): void {
    if (error instanceof JsonlLimitError) {
      this.#failure = error;
      this.#buffer = "";
      this.#decoder = new TextDecoder();
    }
  }

  #drain(flush: boolean): unknown[] {
    const records: unknown[] = [];
    let start = 0;
    for (;;) {
      const nl = this.#buffer.indexOf("\n", start);
      if (nl === -1) {
        break;
      }
      const raw = this.#buffer.slice(start, nl);
      if (raw.trim() !== "") {
        records.push(parseRecord(raw));
      }
      start = nl + 1;
    }
    this.#buffer = this.#buffer.slice(start);
    if (flush && this.#buffer.trim() !== "") {
      records.push(parseRecord(this.#buffer));
      this.#buffer = "";
    }
    return records;
  }
}

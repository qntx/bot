// Ported from earendil-works/pi packages/coding-agent/src/modes/rpc/jsonl.ts (MIT).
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
const INITIAL_RECORD_CAPACITY = 1024;
const LF = 0x0a;
const CR = 0x0d;

function truncate(line: string): string {
  return line.length <= MAX_LINE_PREVIEW ? line : `${line.slice(0, MAX_LINE_PREVIEW)}…`;
}

/** Encodes one value as a JSONL record: `JSON.stringify(value)` plus LF. */
export function encodeJsonl(value: unknown): string {
  return `${JSON.stringify(value)}\n`;
}

/** Incremental JSONL byte framer. Complete records are decoded once and parsed at LF or EOF. */
export class JsonlDecoder {
  readonly #limitBytes: number;
  readonly #decoder = new TextDecoder("utf-8", { ignoreBOM: true });
  #buffer: Uint8Array;
  #length = 0;
  #failed = false;
  #failure: unknown;

  constructor(maxRecordBytes: number = DEFAULT_MAX_RECORD_BYTES) {
    if (!Number.isSafeInteger(maxRecordBytes) || maxRecordBytes <= 0) {
      throw new RangeError("maxRecordBytes must be a positive safe integer");
    }
    this.#limitBytes = maxRecordBytes;
    this.#buffer = new Uint8Array(Math.min(INITIAL_RECORD_CAPACITY, maxRecordBytes + 1));
  }

  /** Feeds UTF-8 bytes and returns every record completed by them. */
  push(chunk: Uint8Array): unknown[] {
    this.#throwIfFailed();
    try {
      const records: unknown[] = [];
      let start = 0;
      while (start < chunk.length) {
        const lf = chunk.indexOf(LF, start);
        const end = lf === -1 ? chunk.length : lf;
        this.#append(chunk, start, end);
        if (lf === -1) {
          break;
        }
        this.#complete(records);
        start = lf + 1;
      }
      return records;
    } catch (error) {
      this.#poison(error);
      throw error;
    }
  }

  /** Returns a final unterminated record, if present. */
  end(): unknown[] {
    this.#throwIfFailed();
    try {
      const records: unknown[] = [];
      this.#complete(records);
      return records;
    } catch (error) {
      this.#poison(error);
      throw error;
    }
  }

  #append(chunk: Uint8Array, start: number, end: number): void {
    const length = this.#length + (end - start);
    // Only a possible CRLF terminator may occupy the extra byte, even across pushes.
    if (
      length > this.#limitBytes + 1 ||
      (length > this.#limitBytes && end > start && chunk[end - 1] !== CR)
    ) {
      this.#fail(new JsonlLimitError(this.#limitBytes));
    }
    if (length > this.#buffer.length) {
      const capacity = Math.min(Math.max(length, this.#buffer.length * 2), this.#limitBytes + 1);
      const next = new Uint8Array(capacity);
      next.set(this.#buffer.subarray(0, this.#length));
      this.#buffer = next;
    }
    this.#buffer.set(chunk.subarray(start, end), this.#length);
    this.#length = length;
  }

  #complete(records: unknown[]): void {
    if (this.#length === 0) {
      return;
    }
    const raw = this.#decoder.decode(this.#buffer.subarray(0, this.#length));
    this.#length = 0;
    const line = raw.endsWith("\r") ? raw.slice(0, -1) : raw;
    if (line.trim() === "") {
      return;
    }
    try {
      records.push(JSON.parse(line) as unknown);
    } catch (error) {
      this.#fail(new JsonlError(line, { cause: error }));
    }
  }

  #throwIfFailed(): void {
    if (this.#failed) {
      throw this.#failure;
    }
  }

  #poison(error: unknown): void {
    if (!this.#failed) {
      this.#failed = true;
      this.#failure = error;
      this.#length = 0;
      this.#buffer = new Uint8Array(0);
    }
  }

  #fail(error: JsonlError | JsonlLimitError): never {
    this.#poison(error);
    throw error;
  }
}

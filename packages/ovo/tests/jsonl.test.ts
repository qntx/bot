import { describe, expect, test } from "vite-plus/test";

import { JsonlDecoder, JsonlError, JsonlLimitError, encodeJsonl } from "../src/index.ts";

function captureThrow(fn: () => unknown): unknown {
  try {
    fn();
    return undefined;
  } catch (error) {
    return error;
  }
}

function decodeAll(chunks: ReadonlyArray<string | Uint8Array>, maxRecordBytes: number): unknown[] {
  const decoder = new JsonlDecoder(maxRecordBytes);
  const output: unknown[] = [];
  for (const chunk of chunks) {
    output.push(...decoder.push(chunk));
  }
  output.push(...decoder.end());
  return output;
}

function expectLimitError(error: unknown, limitBytes: number): void {
  expect(error).toBeInstanceOf(JsonlLimitError);
  if (!(error instanceof JsonlLimitError)) {
    return;
  }
  expect(error.limitBytes).toBe(limitBytes);
  expect(error.actualBytes).toBe(limitBytes + 1);
  expect(error.message).toBe(`JSONL record exceeds ${limitBytes} UTF-8 bytes`);
  expect((error as { line?: unknown }).line).toBeUndefined();
}

describe("encodeJsonl", () => {
  test("appends a single LF", () => {
    expect(encodeJsonl({ a: 1 })).toBe('{"a":1}\n');
    expect(encodeJsonl("x")).toBe('"x"\n');
  });
});

describe("JsonlDecoder", () => {
  test("does not split on U+2028/U+2029 inside a string", () => {
    const value = { text: "a\u2028b\u2029c" };
    const decoder = new JsonlDecoder();
    expect(decoder.push(encodeJsonl(value))).toStrictEqual([value]);
  });

  test("strips one CR from CRLF records", () => {
    const decoder = new JsonlDecoder();
    expect(decoder.push('{"a":1}\r\n{"b":2}\r\n')).toStrictEqual([{ a: 1 }, { b: 2 }]);
  });

  test("assembles a record spread over three chunks", () => {
    const decoder = new JsonlDecoder();
    expect(decoder.push('{"he')).toStrictEqual([]);
    expect(decoder.push('llo":"wor')).toStrictEqual([]);
    expect(decoder.push('ld"}\n')).toStrictEqual([{ hello: "world" }]);
  });

  test("assembles a 4-byte emoji split across byte chunks", () => {
    const bytes = new TextEncoder().encode('{"emoji":"😀"}\n');
    const decoder = new JsonlDecoder();
    const out: unknown[] = [];
    for (const byte of bytes) {
      out.push(...decoder.push(Uint8Array.of(byte)));
    }
    expect(out).toStrictEqual([{ emoji: "😀" }]);
  });

  test("parses multiple records from one chunk", () => {
    const decoder = new JsonlDecoder();
    expect(decoder.push('{"a":1}\n{"b":2}\n')).toStrictEqual([{ a: 1 }, { b: 2 }]);
  });

  test("flushes an unterminated tail on end", () => {
    const decoder = new JsonlDecoder();
    expect(decoder.push('{"a":1}')).toStrictEqual([]);
    expect(decoder.end()).toStrictEqual([{ a: 1 }]);
  });

  test("end ignores an empty or whitespace-only tail", () => {
    expect(new JsonlDecoder().end()).toStrictEqual([]);
    const decoder = new JsonlDecoder();
    decoder.push("  \t");
    expect(decoder.end()).toStrictEqual([]);
  });

  test("skips empty lines between records", () => {
    const decoder = new JsonlDecoder();
    expect(decoder.push('\n{"a":1}\n\n\n{"b":2}\n')).toStrictEqual([{ a: 1 }, { b: 2 }]);
  });

  test("throws JsonlError carrying the offending line on invalid JSON", () => {
    const decoder = new JsonlDecoder();
    let thrown: unknown;
    try {
      decoder.push("{oops}\n");
    } catch (error) {
      thrown = error;
    }
    expect(thrown).toBeInstanceOf(JsonlError);
    expect((thrown as JsonlError).line).toBe("{oops}");
  });

  test("enforces UTF-8 record limits while buffering", () => {
    const encoder = new TextEncoder();
    const separators = "\u2028\u2029";
    const record = `{"emoji":"😀","separators":"${separators}","fill":"ab"}`;
    const value = { emoji: "😀", separators, fill: "ab" };
    const limit = encoder.encode(record).length;
    const input = `${record}\n`;

    expect(decodeAll([input], limit)).toStrictEqual([value]);
    for (let split = 0; split <= input.length; split += 1) {
      expect(decodeAll([input.slice(0, split), input.slice(split)], limit)).toStrictEqual([value]);
    }

    const bytes = encoder.encode(input);
    expect(
      decodeAll(
        [...bytes].map((byte) => Uint8Array.of(byte)),
        limit,
      ),
    ).toStrictEqual([value]);

    const mixedChunks: Array<string | Uint8Array> = [
      '{"emoji":"',
      encoder.encode("😀"),
      '","separators":"',
      encoder.encode(separators),
      '","fill":"ab"}\n',
    ];
    expect(decodeAll(mixedChunks, limit)).toStrictEqual([value]);
    expect(decodeAll([`${record}\n${record}\n`], limit)).toStrictEqual([value, value]);

    const byteToText = new JsonlDecoder(3);
    expect(byteToText.push(Uint8Array.of(0x22, 0xe2))).toStrictEqual([]);
    expect(byteToText.push('"\n')).toStrictEqual(["�"]);
    expect(byteToText.end()).toStrictEqual([]);

    const emptyTextInterrupts = new JsonlDecoder(6);
    expect(emptyTextInterrupts.push(Uint8Array.of(0x22, 0xf0, 0x9f))).toStrictEqual([]);
    expect(emptyTextInterrupts.push("")).toStrictEqual([]);
    expect(emptyTextInterrupts.push(Uint8Array.of(0x98, 0x80, 0x22, 0x0a))).toStrictEqual([
      "\uFFFD\uFFFD\uFFFD",
    ]);

    const oversizedRecord = record.replace(
      '"fill":"ab"',
      '"fill":"abcxxxxxxxxxxxxxxxxxxxxxxxxxxxx"',
    );
    const oversizedInput = `${oversizedRecord}\n`;
    for (let split = 0; split <= oversizedInput.length; split += 1) {
      const decoder = new JsonlDecoder(limit);
      const error = captureThrow(() => {
        decoder.push(oversizedInput.slice(0, split));
        decoder.push(oversizedInput.slice(split));
      });
      expectLimitError(error, limit);
    }

    const poisoned = new JsonlDecoder(4);
    const failure = captureThrow(() => poisoned.push("12345"));
    expectLimitError(failure, 4);
    expect(captureThrow(() => poisoned.push("1\n"))).toBe(failure);
    expect(captureThrow(() => poisoned.end())).toBe(failure);

    const partial = new JsonlDecoder(4);
    expectLimitError(
      captureThrow(() => partial.push("1\n12345")),
      4,
    );

    const simple = '{"a":1}';
    const simpleLimit = encoder.encode(simple).length;
    const crlf = new JsonlDecoder(simpleLimit);
    expect(crlf.push(`${simple}\r`)).toStrictEqual([]);
    expect(crlf.push("\n")).toStrictEqual([{ a: 1 }]);

    const mixedCrlf = new JsonlDecoder(simpleLimit);
    expect(mixedCrlf.push(encoder.encode(`${simple}\r`))).toStrictEqual([]);
    expect(mixedCrlf.push("\n")).toStrictEqual([{ a: 1 }]);

    const tail = new JsonlDecoder(simpleLimit);
    tail.push(`${simple}\r`);
    expect(tail.end()).toStrictEqual([{ a: 1 }]);

    expect(decodeAll([" \r \n"], 3)).toStrictEqual([]);
    expectLimitError(
      captureThrow(() => new JsonlDecoder(2).push(" \r ")),
      2,
    );

    const crBeforeHigh = new JsonlDecoder(1);
    expect(crBeforeHigh.push("1\r")).toStrictEqual([]);
    const crFailure = captureThrow(() => crBeforeHigh.push("\uD800"));
    expectLimitError(crFailure, 1);
    expect(captureThrow(() => crBeforeHigh.push("1\n"))).toBe(crFailure);
    expect(captureThrow(() => crBeforeHigh.end())).toBe(crFailure);

    const prefix = '{"e":"';
    const prefixBytes = encoder.encode(prefix).length;
    const high = "😀".charAt(0);
    const low = "😀".charAt(1);
    const paired = new JsonlDecoder(prefixBytes + 4 + encoder.encode('"}').length);
    paired.push(`${prefix}${high}`);
    expect(paired.push(`${low}"}\n`)).toStrictEqual([{ e: "😀" }]);

    const byteResolved = new JsonlDecoder(prefixBytes + 2);
    byteResolved.push(`${prefix}${high}`);
    expectLimitError(
      captureThrow(() => byteResolved.push(encoder.encode('"}'))),
      prefixBytes + 2,
    );

    const eofResolved = new JsonlDecoder(prefixBytes + 2);
    eofResolved.push(`${prefix}${high}`);
    expectLimitError(
      captureThrow(() => eofResolved.end()),
      prefixBytes + 2,
    );

    const eofExact = new JsonlDecoder(prefixBytes + 3);
    eofExact.push(`${prefix}${high}`);
    expect(captureThrow(() => eofExact.end())).toBeInstanceOf(JsonlError);

    const unpairedAtByte = new JsonlDecoder(5);
    expect(unpairedAtByte.push('"\uD800')).toStrictEqual([]);
    expect(unpairedAtByte.push(Uint8Array.of(0x22, 0x0a))).toStrictEqual(["\uFFFD"]);

    const unpairedText = `"a${high}b"`;
    expect(decodeAll([`${unpairedText}\n`], 7)).toStrictEqual(["a\uFFFDb"]);
    expect(decodeAll([`"a${high}`, 'b"\n'], 7)).toStrictEqual(["a\uFFFDb"]);

    const emptyByteInterrupts = new JsonlDecoder(8);
    expect(emptyByteInterrupts.push(`"${high}`)).toStrictEqual([]);
    expect(emptyByteInterrupts.push(new Uint8Array(0))).toStrictEqual([]);
    expect(emptyByteInterrupts.push(`${low}"\n`)).toStrictEqual(["\uFFFD\uFFFD"]);

    const continuation = new JsonlDecoder(3);
    expect(continuation.push(Uint8Array.of(0xf0, 0x9f, 0x98))).toStrictEqual([]);
    const continuationFailure = captureThrow(() => continuation.push(Uint8Array.of(0x80)));
    expectLimitError(continuationFailure, 3);
    expect(captureThrow(() => continuation.push(Uint8Array.of(0x80)))).toBe(continuationFailure);
    expect(captureThrow(() => continuation.end())).toBe(continuationFailure);

    const incomplete = new JsonlDecoder(2);
    incomplete.push(Uint8Array.of(0xe2, 0x82));
    expect(captureThrow(() => incomplete.end())).toBeInstanceOf(JsonlError);

    for (const invalid of [
      0,
      -1,
      0.5,
      Number.NaN,
      Number.POSITIVE_INFINITY,
      Number.MAX_SAFE_INTEGER + 1,
    ]) {
      expect(captureThrow(() => new JsonlDecoder(invalid))).toBeInstanceOf(RangeError);
    }

    const defaultLimit = 64 * 1024 * 1024;
    const exactDefaultRecord = `1${" ".repeat(defaultLimit - 1)}`;
    const defaultPass = new JsonlDecoder();
    expect(defaultPass.push(exactDefaultRecord)).toStrictEqual([]);
    expect(defaultPass.end()).toStrictEqual([1]);
    const defaultFail = new JsonlDecoder();
    defaultFail.push(exactDefaultRecord);
    expectLimitError(
      captureThrow(() => defaultFail.push(" ")),
      defaultLimit,
    );
  });
});

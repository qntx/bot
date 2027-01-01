// Ported from earendil-works/pi packages/coding-agent/test/rpc-jsonl.test.ts (MIT).
import { describe, expect, test, vi } from "vite-plus/test";

import jsonlVectors from "../../../vectors/sdk/jsonl.json" with { type: "json" };
import { JsonlDecoder, JsonlError, JsonlLimitError, encodeJsonl } from "../src/index.ts";

const encoder = new TextEncoder();

function bytes(text: string): Uint8Array {
  return encoder.encode(text);
}

function captureThrow(fn: () => unknown): unknown {
  try {
    fn();
    return undefined;
  } catch (error) {
    return error;
  }
}

function decodeAll(chunks: ReadonlyArray<Uint8Array>, maxRecordBytes = 1024): unknown[] {
  const decoder = new JsonlDecoder(maxRecordBytes);
  const output: unknown[] = [];
  for (const chunk of chunks) {
    output.push(...decoder.push(chunk));
  }
  output.push(...decoder.end());
  return output;
}

function outcomeSnapshot(chunks: ReadonlyArray<Uint8Array>, maxRecordBytes: number): unknown {
  try {
    return { records: decodeAll(chunks, maxRecordBytes) };
  } catch (error) {
    if (error instanceof JsonlLimitError) {
      return {
        limitError: {
          actualBytes: error.actualBytes,
          limitBytes: error.limitBytes,
          message: error.message,
        },
      };
    }
    if (error instanceof JsonlError) {
      return { jsonError: { line: error.line, message: error.message } };
    }
    throw error;
  }
}

function splitOutcome(input: Uint8Array, split: number, maxRecordBytes: number): unknown {
  return outcomeSnapshot([input.slice(0, split), input.slice(split)], maxRecordBytes);
}

function firstFailureAtSplit(
  input: Uint8Array,
  split: number,
  maxRecordBytes: number,
): { error: unknown; stage: string } {
  const decoder = new JsonlDecoder(maxRecordBytes);
  const chunks = [input.slice(0, split), input.slice(split)];
  for (const [index, chunk] of chunks.entries()) {
    try {
      decoder.push(chunk);
    } catch (error) {
      return { error, stage: `push ${index}` };
    }
  }
  try {
    decoder.end();
  } catch (error) {
    return { error, stage: "end" };
  }
  return { error: undefined, stage: "none" };
}

function expectedPushStage(byteIndex: number, split: number): string {
  return byteIndex < split ? "push 0" : "push 1";
}

function expectFirstExcessFailure(
  input: Uint8Array,
  maxRecordBytes: number,
  excessByteIndex: number,
): void {
  for (let split = 0; split <= input.length; split += 1) {
    const outcome = firstFailureAtSplit(input, split, maxRecordBytes);
    expect(outcome.stage).toBe(expectedPushStage(excessByteIndex, split));
    expectLimitError(outcome.error, maxRecordBytes);
  }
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
    expect(decoder.push(bytes(encodeJsonl(value)))).toStrictEqual([value]);
  });

  test("strips one CR from CRLF records", () => {
    const decoder = new JsonlDecoder();
    expect(decoder.push(bytes('{"a":1}\r\n{"b":2}\r\n'))).toStrictEqual([{ a: 1 }, { b: 2 }]);
  });

  test("assembles a record spread over three chunks", () => {
    const decoder = new JsonlDecoder();
    expect(decoder.push(bytes('{"he'))).toStrictEqual([]);
    expect(decoder.push(bytes('llo":"wor'))).toStrictEqual([]);
    expect(decoder.push(bytes('ld"}\n'))).toStrictEqual([{ hello: "world" }]);
  });

  test("assembles a 4-byte emoji split across byte chunks", () => {
    const input = bytes('{"emoji":"😀"}\n');
    const decoder = new JsonlDecoder();
    const out: unknown[] = [];
    for (const byte of input) {
      out.push(...decoder.push(Uint8Array.of(byte)));
    }
    expect(out).toStrictEqual([{ emoji: "😀" }]);
  });

  test("parses multiple records from one chunk", () => {
    const decoder = new JsonlDecoder();
    expect(decoder.push(bytes('{"a":1}\n{"b":2}\n'))).toStrictEqual([{ a: 1 }, { b: 2 }]);
  });

  test("flushes an unterminated tail on end", () => {
    const decoder = new JsonlDecoder();
    expect(decoder.push(bytes('{"a":1}'))).toStrictEqual([]);
    expect(decoder.end()).toStrictEqual([{ a: 1 }]);
  });

  test("end ignores an empty or whitespace-only tail", () => {
    expect(new JsonlDecoder().end()).toStrictEqual([]);
    const decoder = new JsonlDecoder();
    decoder.push(bytes("  \t"));
    expect(decoder.end()).toStrictEqual([]);
  });

  test("skips empty lines between records", () => {
    const decoder = new JsonlDecoder();
    expect(decoder.push(bytes('\n{"a":1}\n\n\n{"b":2}\n'))).toStrictEqual([{ a: 1 }, { b: 2 }]);
  });

  test("decodes invalid UTF-8 bytes as U+FFFD", () => {
    expect(decodeAll([Uint8Array.of(0x22, 0xe2, 0x82, 0x22, 0x0a)])).toStrictEqual(["\uFFFD"]);
    expect(decodeAll([Uint8Array.of(0x22, 0xff, 0x22, 0x0a)])).toStrictEqual(["\uFFFD"]);
  });

  test("does not strip a leading UTF-8 BOM", () => {
    const input = Uint8Array.of(0xef, 0xbb, 0xbf, 0x31, 0x0a);
    const error = captureThrow(() => decodeAll([input]));
    expect(error).toBeInstanceOf(JsonlError);
    expect((error as JsonlError).line).toBe("\uFEFF1");
  });

  test("throws JsonlError carrying the offending line and cause on invalid JSON", () => {
    const decoder = new JsonlDecoder();
    const thrown = captureThrow(() => decoder.push(bytes("{oops}\n")));
    expect(thrown).toBeInstanceOf(JsonlError);
    expect((thrown as JsonlError).line).toBe("{oops}");
    expect((thrown as JsonlError).cause).toBeInstanceOf(SyntaxError);
  });

  test("ends the decoder on a split malformed record", () => {
    const decoder = new JsonlDecoder();
    expect(decoder.push(bytes("{"))).toStrictEqual([]);
    const failure = captureThrow(() => decoder.push(bytes("x\n1\n")));
    expect(failure).toBeInstanceOf(JsonlError);
    expect((failure as JsonlError).line).toBe("{x");
    expect(captureThrow(() => decoder.push(bytes("2\n")))).toBe(failure);
    expect(captureThrow(() => decoder.end())).toBe(failure);
  });

  test("ends the decoder when decoding fails", () => {
    const failure = new Error("decode failed");
    const decode = vi.spyOn(TextDecoder.prototype, "decode").mockImplementationOnce(() => {
      throw failure;
    });
    try {
      const decoder = new JsonlDecoder();
      expect(decoder.push(bytes("1"))).toStrictEqual([]);
      expect(captureThrow(() => decoder.end())).toBe(failure);
      expect(captureThrow(() => decoder.push(new Uint8Array(0)))).toBe(failure);
      expect(captureThrow(() => decoder.end())).toBe(failure);
    } finally {
      decode.mockRestore();
    }
  });

  test("preserves U+FEFF inside a string at every byte split", () => {
    const input = bytes('"ab\uFEFFc"\n');
    for (let split = 0; split <= input.length; split += 1) {
      expect(decodeAll([input.slice(0, split), input.slice(split)])).toStrictEqual(["ab\uFEFFc"]);
    }
  });

  test("copies caller chunks while buffering a record", () => {
    const chunk = bytes('{"a":1}');
    const decoder = new JsonlDecoder();
    expect(decoder.push(chunk)).toStrictEqual([]);
    chunk.fill(0x20);
    expect(decoder.end()).toStrictEqual([{ a: 1 }]);
  });

  test("scans a stream without LF linearly", () => {
    class CountedBytes extends Uint8Array {
      scanned = 0;

      override indexOf(searchElement: number, fromIndex = 0): number {
        this.scanned += this.length - fromIndex;
        return super.indexOf(searchElement, fromIndex);
      }
    }

    const chunk = new CountedBytes(256);
    chunk.fill(0x20);
    const chunkCount = 128;
    const decoder = new JsonlDecoder(chunk.length * chunkCount);
    for (let index = 0; index < chunkCount; index += 1) {
      decoder.push(chunk);
    }
    expect(chunk.scanned).toBe(chunk.length * chunkCount);
  });

  test("enforces UTF-8 record limits while buffering", () => {
    const separators = "\u2028\u2029";
    const record = `{"emoji":"😀","separators":"${separators}","fill":"ab"}`;
    const value = { emoji: "😀", separators, fill: "ab" };
    const limit = bytes(record).length;
    const singleCrlf = bytes(`${record}\r\n`);

    for (const candidateLimit of [limit - 1, limit, limit + 1]) {
      const oneShot = outcomeSnapshot([singleCrlf], candidateLimit);
      for (let split = 0; split <= singleCrlf.length; split += 1) {
        expect(splitOutcome(singleCrlf, split, candidateLimit)).toStrictEqual(oneShot);
      }
    }
    expect(outcomeSnapshot([singleCrlf], limit)).toStrictEqual({ records: [value] });

    const severalRecords = bytes(`${record}\r\n${record}\r\n`);
    const severalOneShot = outcomeSnapshot([severalRecords], limit);
    expect(severalOneShot).toStrictEqual({ records: [value, value] });
    for (let split = 0; split <= severalRecords.length; split += 1) {
      expect(splitOutcome(severalRecords, split, limit)).toStrictEqual(severalOneShot);
    }

    const finalTail = bytes(`${record}\r`);
    const tailOneShot = outcomeSnapshot([finalTail], limit);
    expect(tailOneShot).toStrictEqual({ records: [value] });
    for (let split = 0; split <= finalTail.length; split += 1) {
      expect(splitOutcome(finalTail, split, limit)).toStrictEqual(tailOneShot);
    }

    const oversizedRecord = record.replace(
      '"fill":"ab"',
      '"fill":"abcxxxxxxxxxxxxxxxxxxxxxxxxxxxx"',
    );
    const oversizedInput = bytes(`${oversizedRecord}\n`);
    const oversizedOneShot = outcomeSnapshot([oversizedInput], limit);
    expect(oversizedOneShot).toStrictEqual({
      limitError: {
        actualBytes: limit + 1,
        limitBytes: limit,
        message: `JSONL record exceeds ${limit} UTF-8 bytes`,
      },
    });
    for (let split = 0; split <= oversizedInput.length; split += 1) {
      expect(splitOutcome(oversizedInput, split, limit)).toStrictEqual(oversizedOneShot);
    }

    const smallLimit = 4;
    const validFirstCrlf = bytes("1\r\n");
    const excessByteIndex = validFirstCrlf.length + smallLimit;
    expectFirstExcessFailure(bytes("1\r\n12345\r\n"), smallLimit, excessByteIndex);
    expectFirstExcessFailure(bytes("1\r\n12345"), smallLimit, excessByteIndex);

    const oversizedBytes = bytes(oversizedRecord);
    const firstExcess = new JsonlDecoder(limit);
    for (let index = 0; index < limit; index += 1) {
      expect(firstExcess.push(oversizedBytes.slice(index, index + 1))).toStrictEqual([]);
    }
    const failure = captureThrow(() => firstExcess.push(oversizedBytes.slice(limit, limit + 1)));
    expectLimitError(failure, limit);
    expect(captureThrow(() => firstExcess.push(bytes("1\n")))).toBe(failure);
    expect(captureThrow(() => firstExcess.end())).toBe(failure);

    const simple = '{"a":1}';
    const simpleLimit = bytes(simple).length;
    const crlf = new JsonlDecoder(simpleLimit);
    expect(crlf.push(bytes(`${simple}\r`))).toStrictEqual([]);
    expect(crlf.push(bytes("\n"))).toStrictEqual([{ a: 1 }]);

    const tail = new JsonlDecoder(simpleLimit);
    tail.push(bytes(`${simple}\r`));
    expect(tail.end()).toStrictEqual([{ a: 1 }]);

    expect(decodeAll([bytes(" \r \n")], 3)).toStrictEqual([]);
    expectLimitError(
      captureThrow(() => decodeAll([bytes(" \r ")], 2)),
      2,
    );

    const pendingCr = new JsonlDecoder(1);
    expect(pendingCr.push(bytes("1\r"))).toStrictEqual([]);
    const crFailure = captureThrow(() => pendingCr.push(bytes("x")));
    expectLimitError(crFailure, 1);
    expect(captureThrow(() => pendingCr.push(bytes("1\n")))).toBe(crFailure);
    expect(captureThrow(() => pendingCr.end())).toBe(crFailure);

    const continuation = new JsonlDecoder(3);
    expect(continuation.push(Uint8Array.of(0xf0, 0x9f, 0x98))).toStrictEqual([]);
    const continuationFailure = captureThrow(() => continuation.push(Uint8Array.of(0x80)));
    expectLimitError(continuationFailure, 3);
    expect(captureThrow(() => continuation.push(Uint8Array.of(0x80)))).toBe(continuationFailure);
    expect(captureThrow(() => continuation.end())).toBe(continuationFailure);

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
    const exactDefaultRecord = new Uint8Array(defaultLimit).fill(0x20);
    exactDefaultRecord[0] = 0x31;
    const defaultPass = new JsonlDecoder();
    expect(defaultPass.push(exactDefaultRecord)).toStrictEqual([]);
    expect(defaultPass.end()).toStrictEqual([1]);
    const defaultFail = new JsonlDecoder();
    defaultFail.push(exactDefaultRecord);
    expectLimitError(
      captureThrow(() => defaultFail.push(bytes(" "))),
      defaultLimit,
    );
  });
});

type ParitySample = {
  id: string;
  chunks: number[][];
  ovoDecoded?: unknown[];
  ovoErrorLine?: string;
  ovoLimitError?: { limitBytes: number; actualBytes: number; message: string };
  followUpChunk?: number[];
};

type ParityCase = {
  name: string;
  input: {
    encodeValues?: unknown[];
    maxRecordBytes?: number;
    defaultMaxRecordBytes?: number;
    samples: ParitySample[];
  };
  expected: {
    serialized?: string[];
    piLines: string[][];
    decoded?: unknown[][];
  };
};

function toBytes(chunks: ReadonlyArray<ReadonlyArray<number>>): Uint8Array[] {
  return chunks.map((chunk) => Uint8Array.from(chunk));
}

function assertLatchedSample(sample: ParitySample, maxRecordBytes?: number): void {
  const decoder = new JsonlDecoder(maxRecordBytes);
  const inputChunks = toBytes(sample.chunks);
  const thrown = captureThrow(() => {
    for (const chunk of inputChunks) {
      decoder.push(chunk);
    }
    decoder.end();
  });
  const limit = sample.ovoLimitError;
  if (limit === undefined) {
    expect(thrown).toBeInstanceOf(JsonlError);
    expect((thrown as JsonlError).line).toBe(sample.ovoErrorLine);
  } else {
    expectLimitError(thrown, limit.limitBytes);
    expect((thrown as JsonlLimitError).message).toBe(limit.message);
  }
  const followUp = Uint8Array.from(sample.followUpChunk ?? []);
  expect(captureThrow(() => decoder.push(followUp))).toBe(thrown);
  expect(captureThrow(() => decoder.end())).toBe(thrown);
}

function assertLfAndCrlfCase(vectorCase: ParityCase): void {
  const encodeValues = vectorCase.input.encodeValues ?? [];
  const expectedSerialized = vectorCase.expected.serialized ?? [];
  expect(encodeValues.map((value) => encodeJsonl(value))).toStrictEqual(expectedSerialized);
  const { samples } = vectorCase.input;
  const expectedDecoded = vectorCase.expected.decoded ?? [];
  expect(samples.map((sample) => decodeAll(toBytes(sample.chunks)))).toStrictEqual(expectedDecoded);
  const perByteActual = samples.map((sample) => {
    const chunks = toBytes(sample.chunks);
    const total = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
    const combined = new Uint8Array(total);
    let offset = 0;
    for (const chunk of chunks) {
      combined.set(chunk, offset);
      offset += chunk.length;
    }
    return decodeAll([...combined].map((byte) => Uint8Array.of(byte)));
  });
  expect(perByteActual).toStrictEqual(expectedDecoded);
}

function assertFramingDiffCase(vectorCase: ParityCase): void {
  const { samples, maxRecordBytes } = vectorCase.input;
  expect(samples).toHaveLength(vectorCase.expected.piLines.length);
  const decoded = samples.filter((sample) => sample.ovoDecoded !== undefined);
  const latched = samples.filter((sample) => sample.ovoDecoded === undefined);
  expect(decoded.map((sample) => decodeAll(toBytes(sample.chunks), maxRecordBytes))).toStrictEqual(
    decoded.map((sample) => sample.ovoDecoded),
  );
  for (const sample of latched) {
    assertLatchedSample(sample, maxRecordBytes);
  }
}

function verifySdkJsonlVectors(): void {
  const cases = jsonlVectors.cases as ParityCase[];
  const lfCase = cases.find((entry) => entry.name === "lf-and-crlf-records");
  const blankCase = cases.find((entry) => entry.name === "blank-lines-and-malformed-latch");
  const limitCase = cases.find((entry) => entry.name === "record-byte-limit");
  expect(lfCase).toBeDefined();
  expect(blankCase).toBeDefined();
  expect(limitCase).toBeDefined();
  assertLfAndCrlfCase(lfCase!);
  assertFramingDiffCase(blankCase!);
  expect(limitCase!.input.defaultMaxRecordBytes).toBe(64 * 1024 * 1024);
  assertFramingDiffCase(limitCase!);
}

/// parity: SDK-JSONL
describe("SDK-JSONL", () => {
  test("jsonl_codec_parity", () => {
    expect(jsonlVectors.cases).toHaveLength(3);
    verifySdkJsonlVectors();
  });
});

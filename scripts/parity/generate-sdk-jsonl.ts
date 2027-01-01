/// <reference types="node" />
import { mkdirSync, writeFileSync } from "node:fs";
import { PassThrough } from "node:stream";

type JsonlModule = {
  attachJsonlLineReader: (
    stream: NodeJS.ReadableStream,
    onLine: (line: string) => void,
  ) => () => void;
  serializeJsonLine: (value: unknown) => string;
};

type Case = {
  name: string;
  input: Record<string, unknown>;
  expected: Record<string, unknown>;
  classes: string[];
};

const jsonlUrl = new URL(
  "modes/rpc/jsonl.js",
  import.meta.resolve("@earendil-works/pi-coding-agent"),
);
function isJsonlModule(value: unknown): value is JsonlModule {
  return (
    typeof value === "object" &&
    value !== null &&
    "attachJsonlLineReader" in value &&
    typeof value.attachJsonlLineReader === "function" &&
    "serializeJsonLine" in value &&
    typeof value.serializeJsonLine === "function"
  );
}
const loaded: unknown = await import(jsonlUrl.href);
if (!isJsonlModule(loaded)) {
  throw new TypeError("pi modes/rpc/jsonl.js did not export expected helpers");
}
const { attachJsonlLineReader, serializeJsonLine } = loaded;

async function readRawLines(chunks: ReadonlyArray<Uint8Array>): Promise<string[]> {
  const stream = new PassThrough();
  const lines: string[] = [];
  const detach = attachJsonlLineReader(stream, (line) => {
    lines.push(line);
  });
  const ended = new Promise<void>((resolve) => {
    stream.once("end", resolve);
  });
  for (const chunk of chunks) {
    stream.write(chunk);
  }
  stream.end();
  await ended;
  detach();
  return lines;
}

const enc = new TextEncoder();

function encode(text: string): number[] {
  return [...enc.encode(text)];
}

async function recordEntry(
  chunks: ReadonlyArray<Uint8Array>,
): Promise<{ chunks: number[][]; piLines: string[] }> {
  return {
    chunks: chunks.map((chunk) => [...chunk]),
    piLines: await readRawLines(chunks),
  };
}

const emojiBytes = enc.encode('{"emoji":"😀"}\n');
const emojiChunks = [...emojiBytes].map((byte) => Uint8Array.of(byte));

const encodedSamples: Array<{ value: unknown; serialized: string }> = [
  { value: { a: 1 }, serialized: serializeJsonLine({ a: 1 }) },
  { value: "x", serialized: serializeJsonLine("x") },
  {
    value: { text: "a\u2028b\u2029c" },
    serialized: serializeJsonLine({ text: "a\u2028b\u2029c" }),
  },
];

const lfAndCrlfSamples = await Promise.all([
  recordEntry([enc.encode('{"a":1}\n{"b":2}\n')]),
  recordEntry([enc.encode('{"a":1}\r\n{"b":2}\r\n')]),
  recordEntry([enc.encode(serializeJsonLine({ text: "a\u2028b\u2029c" }))]),
  recordEntry([enc.encode('{"he'), enc.encode('llo":"wor'), enc.encode('ld"}\n')]),
  recordEntry(emojiChunks),
  recordEntry([enc.encode('{"tail":true}')]),
]);

const framingDiffSamples = await Promise.all([
  recordEntry([enc.encode("\n{\n{}\n")]),
  recordEntry([enc.encode('  \t\n{"ok":1}\n\n')]),
  recordEntry([enc.encode('{"a":1}x\n{"b":2}\n')]),
  recordEntry([Uint8Array.of(0xef, 0xbb, 0xbf, 0x31, 0x0a)]),
  recordEntry([Uint8Array.of(0x22, 0xff, 0x22, 0x0a)]),
]);

const limitBytes = 8;
const exactLimitCrlf = enc.encode('{"a":12}\r\n');
const overLimit = enc.encode('{"a":123}\n');
const limitSamples = await Promise.all([
  recordEntry([exactLimitCrlf]),
  recordEntry([overLimit]),
  recordEntry([overLimit.slice(0, limitBytes), overLimit.slice(limitBytes)]),
]);

const cases: Case[] = [
  {
    name: "lf-and-crlf-records",
    input: {
      encodeValues: encodedSamples.map((sample) => sample.value),
      samples: lfAndCrlfSamples.map((sample, index) => ({
        id: [
          "lf-multiple",
          "crlf-strip",
          "unicode-separators",
          "split-record",
          "split-emoji",
          "unterminated-tail",
        ][index],
        chunks: sample.chunks,
      })),
    },
    expected: {
      serialized: encodedSamples.map((sample) => sample.serialized),
      piLines: lfAndCrlfSamples.map((sample) => sample.piLines),
      decoded: [
        [{ a: 1 }, { b: 2 }],
        [{ a: 1 }, { b: 2 }],
        [{ text: "a\u2028b\u2029c" }],
        [{ hello: "world" }],
        [{ emoji: "😀" }],
        [{ tail: true }],
      ],
    },
    classes: [],
  },
  {
    name: "blank-lines-and-malformed-latch",
    input: {
      samples: [
        {
          id: "audit-347-blank-then-brace",
          chunks: framingDiffSamples[0]?.chunks ?? [],
          ovoErrorLine: "{",
          followUpChunk: encode("{}\n"),
        },
        {
          id: "whitespace-only-skip",
          chunks: framingDiffSamples[1]?.chunks ?? [],
          ovoDecoded: [{ ok: 1 }],
        },
        {
          id: "trailing-garbage",
          chunks: framingDiffSamples[2]?.chunks ?? [],
          ovoErrorLine: '{"a":1}x',
          followUpChunk: encode('{"b":2}\n'),
        },
        {
          id: "leading-bom",
          chunks: framingDiffSamples[3]?.chunks ?? [],
          ovoErrorLine: "\uFEFF1",
          followUpChunk: encode("2\n"),
        },
        {
          id: "invalid-utf8",
          chunks: framingDiffSamples[4]?.chunks ?? [],
          ovoDecoded: ["\uFFFD"],
        },
      ],
    },
    expected: {
      piLines: framingDiffSamples.map((sample) => sample.piLines),
    },
    classes: ["sdk-jsonl-framing"],
  },
  {
    name: "record-byte-limit",
    input: {
      maxRecordBytes: limitBytes,
      defaultMaxRecordBytes: 64 * 1024 * 1024,
      samples: [
        {
          id: "exact-limit-crlf",
          chunks: limitSamples[0]?.chunks ?? [],
          ovoDecoded: [{ a: 12 }],
        },
        {
          id: "over-limit-by-one",
          chunks: limitSamples[1]?.chunks ?? [],
          ovoLimitError: {
            limitBytes,
            actualBytes: limitBytes + 1,
            message: `JSONL record exceeds ${limitBytes} UTF-8 bytes`,
          },
          followUpChunk: encode("1\n"),
        },
        {
          id: "over-limit-split",
          chunks: limitSamples[2]?.chunks ?? [],
          ovoLimitError: {
            limitBytes,
            actualBytes: limitBytes + 1,
            message: `JSONL record exceeds ${limitBytes} UTF-8 bytes`,
          },
          followUpChunk: encode("1\n"),
        },
      ],
    },
    expected: {
      piLines: limitSamples.map((sample) => sample.piLines),
    },
    classes: ["sdk-jsonl-framing"],
  },
];

mkdirSync("vectors/sdk", { recursive: true });
const path = "vectors/sdk/jsonl.json";
writeFileSync(
  path,
  `${JSON.stringify(
    {
      generator: {
        script: "scripts/parity/generate-sdk-jsonl.ts",
        node: process.version,
        upstream: "@earendil-works/pi-coding-agent@1.10.0",
      },
      cases,
    },
    null,
    2,
  )}\n`,
);
console.log(`${path}: ${cases.length} cases`);

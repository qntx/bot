/// <reference types="node" />
import { writeFileSync } from "node:fs";

import {
  createFauxCore,
  fauxAssistantMessage,
  fauxText,
  fauxThinking,
  fauxToolCall,
  normalizeContext,
} from "@earendil-works/pi-ai";
import type { AssistantMessage, AssistantMessageEvent, Context } from "@earendil-works/pi-ai";

// AI-FAUX vectors: scripted messages streamed through the published faux
// provider (`createFauxCore`) with fixed-size chunks. Each case records every
// event with the `partial` it carried when the provider pushed it (terminal
// events keep only their type and reason) and the final message. Date.now()
// values (timestamps >= 1e12) become 0 and `durationMs` becomes 0, so only
// their presence is compared. Run with `node scripts/parity/generate-faux.ts`.

type Case = {
  name: string;
  /** The scripted response; absent when the queue is empty. */
  scripted?: AssistantMessage;
  /** Respond through a factory that stamps `timestamp: Date.now()`. */
  stampNow?: boolean;
  /** Respond through a factory that throws `Error(throws)`. */
  throws?: string;
  /** Abort the request signal before streaming. */
  abort?: "before";
  options?: { sessionId?: string };
};

const CONTEXT: Context = {
  systemPrompt: "Be brief.",
  messages: [{ role: "user", content: "Read a.txt please", timestamp: 0 }],
};
const TIMESTAMP = 1234;

const CASES: Case[] = [
  {
    name: "text-with-response-id",
    scripted: fauxAssistantMessage([fauxText("Hello from the faux world")], {
      responseId: "resp-1",
      timestamp: TIMESTAMP,
    }),
  },
  {
    name: "thinking-text-tool-call",
    scripted: fauxAssistantMessage(
      [
        fauxThinking("Let me look at the file"),
        fauxText("Reading it now"),
        fauxToolCall("read", { path: "a.txt", limit: 20 }, { id: "call-1" }),
      ],
      { stopReason: "toolUse", responseId: "resp-2", timestamp: TIMESTAMP },
    ),
  },
  {
    name: "two-tool-calls",
    scripted: fauxAssistantMessage(
      [
        fauxToolCall("read", { path: "a.txt" }, { id: "call-1" }),
        fauxToolCall("write", { path: "b.txt", content: "x" }, { id: "call-2" }),
      ],
      { stopReason: "toolUse", timestamp: TIMESTAMP },
    ),
  },
  {
    name: "length-stop",
    scripted: fauxAssistantMessage([fauxText("Cut off mid sentence")], {
      stopReason: "length",
      responseId: "resp-3",
      timestamp: TIMESTAMP,
    }),
  },
  {
    name: "error-with-message",
    scripted: fauxAssistantMessage([fauxText("Partial answer")], {
      stopReason: "error",
      errorMessage: "upstream exploded",
      responseId: "resp-4",
      timestamp: TIMESTAMP,
    }),
  },
  {
    name: "stop-with-error-message",
    scripted: fauxAssistantMessage([fauxText("Fine")], {
      errorMessage: "carried along",
      timestamp: TIMESTAMP,
    }),
  },
  {
    name: "aborted-message",
    scripted: fauxAssistantMessage([fauxText("Stopped")], {
      stopReason: "aborted",
      errorMessage: "Request was aborted",
      timestamp: TIMESTAMP,
    }),
  },
  {
    name: "timestamp-zero",
    scripted: fauxAssistantMessage([fauxText("Epoch")], { timestamp: 0 }),
  },
  {
    name: "stamped-now",
    scripted: fauxAssistantMessage([fauxText("Timed reply")], {
      responseId: "resp-5",
      timestamp: TIMESTAMP,
    }),
    stampNow: true,
  },
  {
    name: "session-cache-usage",
    scripted: fauxAssistantMessage([fauxText("Cached")], { timestamp: TIMESTAMP }),
    options: { sessionId: "session-1" },
  },
  {
    name: "abort-before-start",
    scripted: fauxAssistantMessage([fauxText("Never sent")], {
      responseId: "resp-6",
      timestamp: TIMESTAMP,
    }),
    abort: "before",
  },
  {
    name: "queue-exhausted",
  },
  {
    name: "factory-throws",
    throws: "factory failed",
  },
];

/** Date.now() values and durations become 0 (presence only), recursively. */
function normalize(value: unknown, key = ""): unknown {
  if (key === "durationMs" && typeof value === "number") {
    return 0;
  }
  if (key === "timestamp" && typeof value === "number" && value >= 1e12) {
    return 0;
  }
  if (Array.isArray(value)) {
    return value.map((item) => normalize(item));
  }
  if (typeof value === "object" && value !== null) {
    return Object.fromEntries(
      Object.entries(value).map(([name, child]) => [name, normalize(child, name)]),
    );
  }
  return value;
}

/**
 * An event as recorded: terminal events keep type and reason; others keep a deep copy of their
 * push-time `partial` (the provider mutates its blocks in place afterwards).
 */
function recordEvent(event: AssistantMessageEvent): unknown {
  if (event.type === "done" || event.type === "error") {
    return { type: event.type, reason: event.reason };
  }
  return normalize(structuredClone(event));
}

const results: Array<Record<string, unknown>> = [];
for (const testCase of CASES) {
  const core = createFauxCore({ api: "faux", tokenSize: { min: 2, max: 2 } });
  const { scripted, stampNow, throws } = testCase;
  if (throws !== undefined) {
    core.setResponses([
      () => {
        throw new Error(throws);
      },
    ]);
  } else if (scripted !== undefined) {
    core.setResponses([
      stampNow === true ? () => ({ ...scripted, timestamp: Date.now() }) : scripted,
    ]);
  }
  const controller = new AbortController();
  if (testCase.abort === "before") {
    controller.abort();
  }
  const stream = core.stream(core.getModel(), normalizeContext(CONTEXT), {
    ...testCase.options,
    signal: controller.signal,
  });
  const events: unknown[] = [];
  const push = stream.push.bind(stream);
  stream.push = (event) => {
    events.push(recordEvent(event));
    push(event);
  };
  // Cases run one at a time so each records only its own events.
  // oxlint-disable-next-line no-await-in-loop -- sequential by design
  for await (const _event of stream) {
    // Drained only: events are recorded at push time.
  }
  // oxlint-disable-next-line no-await-in-loop -- sequential by design
  const result = normalize(await stream.result());
  results.push({ ...testCase, events, message: result });
}

const document = {
  generator: {
    script: "scripts/parity/generate-faux.ts",
    node: process.version,
    upstream: "@earendil-works/pi-ai@1.10.0",
  },
  context: CONTEXT,
  cases: results,
};
const target = "vectors/ai/faux.json";
writeFileSync(target, `${JSON.stringify(document, null, 2)}\n`);
console.log(`${target}: ${results.length} cases`);

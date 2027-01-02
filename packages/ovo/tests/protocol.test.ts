import { describe, expect, test } from "vite-plus/test";

import type {
  CompactionReason,
  JsonSessionEvent,
  ModelThinkingLevel,
  RpcCommand,
  RpcExtensionUiRequest,
  RpcExtensionUiResponse,
  RpcResponse,
  RpcSessionState,
  RpcSlashCommand,
  RpcTreeNode,
} from "../src/index.ts";

const MODEL = {
  id: "faux-1",
  name: "Faux 1",
  api: "openai-completions",
  provider: "faux",
  baseUrl: "https://example.invalid/v1",
  input: ["text"],
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  reasoning: false,
  contextWindow: 128000,
  maxTokens: 4096,
} as const;

const USAGE = {
  input: 1,
  output: 2,
  cacheRead: 3,
  cacheWrite: 4,
  totalTokens: 10,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
} as const;

function summarizeResponse(res: RpcResponse): {
  kind: "error" | "success";
  command: string;
  detail: string;
} {
  if (!res.success) {
    const msg: string = res.error;
    return { kind: "error", command: res.command, detail: msg };
  }
  if (res.command === "prompt") {
    const disposition: "started" | "queued" | "handled" = res.data.disposition;
    return { kind: "success", command: res.command, detail: disposition };
  }
  if (res.command === "steer" || res.command === "follow_up") {
    const disposition: "queued" | "handled" = res.data.disposition;
    return { kind: "success", command: res.command, detail: disposition };
  }
  if (res.command === "fork") {
    const detail: string = res.data.cancelled ? "veto" : res.data.text;
    return { kind: "success", command: res.command, detail };
  }
  if (res.command === "get_last_assistant_text") {
    const text: string | null = res.data.text;
    return { kind: "success", command: res.command, detail: String(text) };
  }
  if (res.command === "cycle_model") {
    return { kind: "success", command: res.command, detail: String(res.data) };
  }
  if (res.command === "abort") {
    return { kind: "success", command: res.command, detail: String("data" in res) };
  }
  return { kind: "success", command: res.command, detail: "ok" };
}

function eventChange(
  event: JsonSessionEvent,
): CompactionReason | ModelThinkingLevel | "branchSummary" | undefined {
  if (event.type === "thinking_level_changed") {
    return event.level;
  }
  if (event.type === "summarization_retry_attempt_start") {
    if (event.source === "compaction") {
      const reason: CompactionReason = event.reason;
      return reason;
    }
    return event.source;
  }
  return undefined;
}

/// parity: SDK-PROTOCOL-TYPES
describe("protocol types", () => {
  /// parity: EXT-COMPOSE
  test.each(["prompt", "steer", "follow_up"] as const)("narrows handled %s", (command) => {
    const response: RpcResponse = {
      type: "response",
      command,
      success: true,
      data: { disposition: "handled" },
    };
    expect(summarizeResponse(response).detail).toBe("handled");
  });

  /// parity: EXT-EVENTS
  test("narrows the selected text only for applied forks", () => {
    const fork = { command: "fork", type: "response", success: true } as const;
    expect(summarizeResponse({ ...fork, data: { cancelled: true } }).detail).toBe("veto");
    expect(summarizeResponse({ ...fork, data: { cancelled: false, text: "root" } }).detail).toBe(
      "root",
    );
  });

  test("narrows_protocol_records", () => {
    const commands: RpcCommand[] = [
      { type: "prompt", message: "hi", id: "req_1" },
      {
        type: "prompt",
        message: "hi",
        images: [{ type: "image", data: "AA==", mimeType: "image/png" }],
        streamingBehavior: "steer",
      },
      { type: "steer", message: "s" },
      { type: "follow_up", message: "f" },
      { type: "abort" },
      { type: "clear_queue" },
      { type: "new_session", parentSession: "/tmp/p.jsonl" },
      { type: "get_state" },
      { type: "set_model", provider: "faux", modelId: "faux-1" },
      { type: "cycle_model" },
      { type: "get_available_models" },
      { type: "set_thinking_level", level: "medium" },
      { type: "cycle_thinking_level" },
      { type: "get_available_thinking_levels" },
      { type: "set_steering_mode", mode: "all" },
      { type: "set_follow_up_mode", mode: "one-at-a-time" },
      { type: "compact", customInstructions: "brief" },
      { type: "set_auto_compaction", enabled: true },
      { type: "set_auto_retry", enabled: false },
      { type: "abort_retry" },
      { type: "bash", command: "echo hi", excludeFromContext: true },
      { type: "abort_bash" },
      { type: "get_session_stats" },
      { type: "export_html", outputPath: "/tmp/out.html" },
      { type: "switch_session", sessionPath: "/tmp/s.jsonl" },
      { type: "fork", entryId: "e1" },
      { type: "clone" },
      { type: "get_fork_messages" },
      { type: "get_entries", since: "e1" },
      { type: "get_tree" },
      { type: "get_last_assistant_text" },
      { type: "set_session_name", name: "demo" },
      { type: "get_messages" },
      { type: "get_commands" },
    ];
    const commandTypes = new Set(commands.map((cmd) => cmd.type));
    expect(commandTypes.size).toBe(33);

    const state: RpcSessionState = {
      model: { ...MODEL, input: [...MODEL.input] },
      thinkingLevel: "off",
      isStreaming: false,
      isCompacting: false,
      steeringMode: "one-at-a-time",
      followUpMode: "one-at-a-time",
      sessionId: "s-1",
      autoCompactionEnabled: true,
      messageCount: 0,
      pendingMessageCount: 0,
    };

    const slashCommand: RpcSlashCommand = {
      name: "skill:demo",
      description: "Demo skill",
      source: "skill",
      sourceInfo: {
        path: "/tmp/skill.md",
        source: "local",
        scope: "project",
        origin: "top-level",
      },
    };

    const treeNode: RpcTreeNode = {
      entry: { type: "message", id: "e1" },
      label: "start",
      labelTimestamp: "2026-01-01T00:00:00.000Z",
      children: [{ entry: { type: "message", id: "e2" }, children: [] }],
    };

    const responses: RpcResponse[] = [
      {
        id: "1",
        type: "response",
        command: "prompt",
        success: true,
        data: { disposition: "started" },
      },
      {
        id: "2",
        type: "response",
        command: "prompt",
        success: true,
        data: { disposition: "queued" },
      },
      {
        id: "3",
        type: "response",
        command: "steer",
        success: true,
        data: { disposition: "queued" },
      },
      {
        id: "4",
        type: "response",
        command: "follow_up",
        success: true,
        data: { disposition: "queued" },
      },
      { id: "5", type: "response", command: "abort", success: true },
      {
        id: "6",
        type: "response",
        command: "clear_queue",
        success: true,
        data: { steering: ["a"], followUp: ["b"] },
      },
      {
        id: "7",
        type: "response",
        command: "new_session",
        success: true,
        data: { cancelled: false },
      },
      { id: "8", type: "response", command: "get_state", success: true, data: state },
      {
        id: "9",
        type: "response",
        command: "set_model",
        success: true,
        data: { ...MODEL, input: [...MODEL.input] },
      },
      { id: "10", type: "response", command: "cycle_model", success: true, data: null },
      {
        id: "11",
        type: "response",
        command: "get_available_models",
        success: true,
        data: { models: [{ ...MODEL, input: [...MODEL.input] }] },
      },
      { id: "12", type: "response", command: "set_thinking_level", success: true },
      { id: "13", type: "response", command: "cycle_thinking_level", success: true, data: null },
      {
        id: "14",
        type: "response",
        command: "get_available_thinking_levels",
        success: true,
        data: { levels: ["off", "low"] },
      },
      { id: "15", type: "response", command: "set_steering_mode", success: true },
      { id: "16", type: "response", command: "set_follow_up_mode", success: true },
      {
        id: "17",
        type: "response",
        command: "compact",
        success: true,
        data: { summary: "ok", firstKeptEntryId: "e1", tokensBefore: 100 },
      },
      { id: "18", type: "response", command: "set_auto_compaction", success: true },
      { id: "19", type: "response", command: "set_auto_retry", success: true },
      { id: "20", type: "response", command: "abort_retry", success: true },
      {
        id: "21",
        type: "response",
        command: "bash",
        success: true,
        data: { output: "hi\n", exitCode: 0, cancelled: false, truncated: false },
      },
      { id: "22", type: "response", command: "abort_bash", success: true },
      {
        id: "23",
        type: "response",
        command: "get_session_stats",
        success: true,
        data: {
          sessionId: "s-1",
          userMessages: 1,
          assistantMessages: 1,
          toolCalls: 0,
          toolResults: 0,
          totalMessages: 2,
          tokens: { input: 1, output: 2, cacheRead: 3, cacheWrite: 4, total: 10 },
          cost: 0,
        },
      },
      {
        id: "24",
        type: "response",
        command: "export_html",
        success: true,
        data: { path: "/tmp/out.html" },
      },
      {
        id: "25",
        type: "response",
        command: "switch_session",
        success: true,
        data: { cancelled: false },
      },
      {
        id: "26",
        type: "response",
        command: "fork",
        success: true,
        data: { text: "hi", cancelled: false },
      },
      { id: "27", type: "response", command: "clone", success: true, data: { cancelled: false } },
      {
        id: "28",
        type: "response",
        command: "get_fork_messages",
        success: true,
        data: { messages: [{ entryId: "e1", text: "hi" }] },
      },
      {
        id: "29",
        type: "response",
        command: "get_entries",
        success: true,
        data: { entries: [{ type: "message", id: "e1" }], leafId: null },
      },
      {
        id: "30",
        type: "response",
        command: "get_tree",
        success: true,
        data: { tree: [treeNode], leafId: null },
      },
      {
        id: "31",
        type: "response",
        command: "get_last_assistant_text",
        success: true,
        data: { text: null },
      },
      { id: "32", type: "response", command: "set_session_name", success: true },
      {
        id: "33",
        type: "response",
        command: "get_messages",
        success: true,
        data: {
          messages: [
            { role: "user", content: "hi", timestamp: 0 },
            { role: "custom_note", body: "preserved" },
          ],
        },
      },
      {
        id: "34",
        type: "response",
        command: "get_commands",
        success: true,
        data: { commands: [slashCommand] },
      },
      {
        id: "35",
        type: "response",
        command: "parse",
        success: false,
        error: "Failed to parse command: bad JSON",
      },
    ];

    // @ts-expect-error -- null id is rejected by the RPC envelope decoder
    const invalidNullId: RpcCommand = { type: "get_state", id: null };
    expect(invalidNullId.type).toBe("get_state");

    const summaries = responses.map(summarizeResponse);
    const successCommands = new Set(
      summaries.filter((entry) => entry.kind === "success").map((entry) => entry.command),
    );
    expect(successCommands.size).toBe(33);
    expect(summaries.find((entry) => entry.kind === "error")).toStrictEqual({
      kind: "error",
      command: "parse",
      detail: "Failed to parse command: bad JSON",
    });
    expect(summaries.find((entry) => entry.command === "prompt")?.detail).toBe("started");
    expect(summaries.find((entry) => entry.command === "get_last_assistant_text")?.detail).toBe(
      "null",
    );
    expect(summaries.find((entry) => entry.command === "cycle_model")?.detail).toBe("null");
    expect(summaries.find((entry) => entry.command === "abort")?.detail).toBe("false");

    const retry = "summarization_retry_attempt_start";
    const invalidEvents: JsonSessionEvent[] = [
      // @ts-expect-error -- only levels emitted by model selection are valid
      { type: "thinking_level_changed", level: "bogus" },
      // @ts-expect-error -- compaction always carries its trigger
      { type: retry, source: "compaction" },
      // @ts-expect-error -- a branch summary has no compaction trigger
      { type: retry, source: "branchSummary", reason: "manual" },
      // @ts-expect-error -- retry sources are a closed set
      { type: retry, source: "other" },
    ];
    expect(invalidEvents).toHaveLength(4);

    const events: JsonSessionEvent[] = [
      { type: "thinking_level_changed", level: "high" },
      { type: retry, source: "compaction", reason: "threshold" },
      { type: retry, source: "branchSummary" },
      { type: "agent_start" },
      { type: "turn_start" },
      {
        type: "message_update",
        usage: USAGE,
        assistantMessageEvent: { type: "text_delta", contentIndex: 0, delta: "hi" },
      },
      {
        type: "message_update",
        usage: USAGE,
        assistantMessageEvent: {
          type: "toolcall_start",
          contentIndex: 0,
          id: "c1",
          toolName: "bash",
        },
      },
      {
        type: "message_update",
        usage: USAGE,
        assistantMessageEvent: {
          type: "done",
          reason: "stop",
          message: {
            role: "assistant",
            content: [{ type: "text", text: "hi" }],
            api: "openai-completions",
            provider: "faux",
            model: "faux-1",
            usage: USAGE,
            stopReason: "stop",
            timestamp: 0,
          },
        },
      },
      { type: "bash_execution_update", id: "req_1", delta: "ok\n" },
      { type: "agent_settled", aborted: false },
    ];
    expect(events.map((event) => event.type)).toContain("agent_settled");
    expect(events.slice(0, 3).map(eventChange)).toStrictEqual([
      "high",
      "threshold",
      "branchSummary",
    ]);
  });

  /// parity: RPC-EXT-UI
  test("narrows extension UI request and response unions", () => {
    const requests: RpcExtensionUiRequest[] = [
      { type: "extension_ui_request", id: "1", method: "select", title: "Pick", options: ["a"] },
      {
        type: "extension_ui_request",
        id: "2",
        method: "confirm",
        title: "Ok",
        message: "Sure?",
        timeout: 100,
      },
      { type: "extension_ui_request", id: "3", method: "input", title: "In", placeholder: "x" },
      { type: "extension_ui_request", id: "4", method: "editor", title: "Ed", prefill: "y" },
      {
        type: "extension_ui_request",
        id: "5",
        method: "notify",
        message: "Note",
        notifyType: "info",
      },
      { type: "extension_ui_request", id: "6", method: "setStatus", statusKey: "s" },
      {
        type: "extension_ui_request",
        id: "7",
        method: "setWidget",
        widgetKey: "w",
        widgetLines: ["a"],
        widgetPlacement: "belowEditor",
      },
      { type: "extension_ui_request", id: "8", method: "setTitle", title: "T" },
      { type: "extension_ui_request", id: "9", method: "set_editor_text", text: "draft" },
    ];
    expect(new Set(requests.map((req) => req.method)).size).toBe(9);

    const responses: RpcExtensionUiResponse[] = [
      { type: "extension_ui_response", id: "1", value: "a" },
      { type: "extension_ui_response", id: "2", confirmed: false },
      { type: "extension_ui_response", id: "3", cancelled: true },
    ];
    expect(responses).toHaveLength(3);

    const badCancelled: RpcExtensionUiResponse = {
      type: "extension_ui_response",
      id: "3",
      // @ts-expect-error -- cancelled must be literal true
      cancelled: false,
    };
    expect(badCancelled.id).toBe("3");
  });
});

import { Channel } from "@tauri-apps/api/core";
import { open as openFolderDialog } from "@tauri-apps/plugin-dialog";
import { useEffect, useRef, useState } from "react";
import type { JSX } from "react";

import {
  Button,
  EmptyState,
  ScrollView,
  Spinner,
  Text,
  TextField,
  ThemeSync,
  UiProvider,
  View,
} from "@qntx/ui";

import { commands } from "./bindings.gen.ts";
import type { SessionError, SessionState_Serialize, SessionUpdate } from "./bindings.gen.ts";

type SessionState = SessionState_Serialize;

type TranscriptEntryInput =
  | { kind: "user" | "assistant"; text: string }
  | {
      kind: "tool";
      callId: string;
      tool: string;
      result?: string;
      isError: boolean;
    }
  | { kind: "notice" | "error"; text: string };

type TranscriptEntry = TranscriptEntryInput & { id: number };

const CLOSED_SESSION: SessionState = {
  open: false,
  folder: null,
  running: false,
  trusted: null,
  modelAvailable: false,
  modelGuidance: null,
};

function sessionErrorText(error: SessionError): string {
  if (error.code === "noSession") {
    return "Open a folder first.";
  }
  if (error.code === "alreadyOpen") {
    return "A session is already open.";
  }
  if (error.code === "notRunning") {
    return "The agent is not running.";
  }
  if (error.code === "open" || error.code === "prompt") {
    return error.message;
  }
  return "Unexpected session error.";
}

function unknownErrorText(error: unknown): string {
  if (error instanceof Error) {
    return error.message;
  }
  if (typeof error === "string") {
    return error;
  }
  return "Unexpected error.";
}

function applySessionUpdate(
  entries: TranscriptEntry[],
  update: SessionUpdate,
  id: number,
): TranscriptEntry[] {
  if (update.type === "messageStarted") {
    return [...entries, { id, kind: "assistant", text: "" }];
  }
  if (update.type === "text") {
    for (let index = entries.length - 1; index >= 0; index -= 1) {
      const entry = entries[index];
      if (entry?.kind === "assistant") {
        const next = [...entries];
        next[index] = { ...entry, text: update.text };
        return next;
      }
    }
    return [...entries, { id, kind: "assistant", text: update.text }];
  }
  if (update.type === "toolStarted") {
    return [...entries, { id, kind: "tool", callId: update.id, tool: update.tool, isError: false }];
  }
  if (update.type === "toolFinished") {
    for (let index = entries.length - 1; index >= 0; index -= 1) {
      const entry = entries[index];
      if (entry?.kind === "tool" && entry.callId === update.id && entry.result === undefined) {
        const next = [...entries];
        next[index] = {
          ...entry,
          result: update.result,
          isError: update.isError,
        };
        return next;
      }
    }
    return [
      ...entries,
      {
        id,
        kind: "tool",
        callId: update.id,
        tool: update.tool,
        result: update.result,
        isError: update.isError,
      },
    ];
  }
  if (update.type === "notice") {
    return [...entries, { id, kind: "notice", text: update.message }];
  }
  if (update.type === "error") {
    return [...entries, { id, kind: "error", text: update.message }];
  }
  return entries;
}

function StatusBanner(props: { tone: "warning" | "error"; text: string }): JSX.Element {
  const color = props.tone === "error" ? "text-danger" : "text-warning";
  return (
    <View className="border-line shrink-0 border-b px-5 py-2">
      <Text role="alert" className={`text-xs font-medium ${color}`}>
        {props.text}
      </Text>
    </View>
  );
}

function TranscriptRow(props: { entry: TranscriptEntry }): JSX.Element {
  const { entry } = props;
  if (entry.kind === "user" || entry.kind === "assistant") {
    return (
      <View className="gap-1">
        <Text className="text-2xs text-muted font-bold tracking-wide">
          {entry.kind === "user" ? "YOU" : "AGENT"}
        </Text>
        <Text selectable className="text-body text-ink block whitespace-pre-wrap">
          {entry.text}
        </Text>
      </View>
    );
  }
  if (entry.kind === "tool") {
    const status = entry.result ?? "running";
    return (
      <Text
        selectable
        numberOfLines={1}
        className={`block text-xs ${entry.isError ? "text-danger" : "text-muted"}`}
      >
        {`${entry.tool} · ${status}`}
      </Text>
    );
  }
  return (
    <Text
      role={entry.kind === "error" ? "alert" : undefined}
      selectable
      className={`block text-xs ${entry.kind === "error" ? "text-danger" : "text-muted"}`}
    >
      {entry.kind === "error" ? `Error: ${entry.text}` : entry.text}
    </Text>
  );
}

export function App(): JSX.Element {
  const [session, setSession] = useState<SessionState>(CLOSED_SESSION);
  const [entries, setEntries] = useState<TranscriptEntry[]>([]);
  const [prompt, setPrompt] = useState("");
  const [opening, setOpening] = useState(false);
  const [closing, setClosing] = useState(false);
  const [stopping, setStopping] = useState(false);
  const nextId = useRef(1);

  const appendEntry = (entry: TranscriptEntryInput): void => {
    const id = nextId.current;
    nextId.current += 1;
    setEntries((current) => [...current, { ...entry, id }]);
  };

  const appendError = (text: string): void => {
    appendEntry({ kind: "error", text });
  };

  const refreshState = async (): Promise<void> => {
    try {
      const result = await commands.sessionState();
      if (result.status === "ok") {
        setSession(result.data);
      }
    } catch {
      // Plain browser development has no Tauri backend.
    }
  };

  useEffect(() => {
    if (entries.length === 0) {
      return;
    }
    const transcript = document.querySelector("[data-testid='session-transcript']");
    if (transcript instanceof HTMLElement) {
      transcript.scrollTo({ top: transcript.scrollHeight });
    }
  }, [entries]);

  const applyUpdate = (update: SessionUpdate): void => {
    const id = nextId.current;
    nextId.current += 1;
    setEntries((current) => applySessionUpdate(current, update, id));
    if (update.type === "runEnded") {
      setSession((current) => ({ ...current, running: false }));
    }
  };

  const chooseFolder = async (): Promise<void> => {
    if (opening || session.open) {
      return;
    }
    setOpening(true);
    try {
      const selected = await openFolderDialog({
        title: "Choose a project folder",
        directory: true,
        multiple: false,
        canCreateDirectories: true,
      });
      if (typeof selected !== "string") {
        return;
      }
      const channel = new Channel<SessionUpdate>(applyUpdate);
      setEntries([]);
      const result = await commands.sessionOpen(selected, channel);
      if (result.status === "ok") {
        setPrompt("");
        setSession(result.data);
      } else {
        appendError(sessionErrorText(result.error));
      }
    } catch (error) {
      appendError(unknownErrorText(error));
    } finally {
      setOpening(false);
    }
  };

  const closeSession = async (): Promise<void> => {
    if (closing || !session.open) {
      return;
    }
    setClosing(true);
    try {
      const result = await commands.sessionClose();
      if (result.status === "ok") {
        setSession(CLOSED_SESSION);
        setEntries([]);
        setPrompt("");
      } else {
        appendError(sessionErrorText(result.error));
      }
    } catch (error) {
      appendError(unknownErrorText(error));
    } finally {
      setClosing(false);
    }
  };

  const sendPrompt = async (): Promise<void> => {
    const text = prompt.trim();
    if (text === "" || !session.open || opening || closing) {
      return;
    }
    appendEntry({ kind: "user", text });
    setPrompt("");
    setSession((current) => ({ ...current, running: true }));
    try {
      const result = await commands.sessionSend(text);
      if (result.status === "error") {
        appendError(sessionErrorText(result.error));
        await refreshState();
      }
    } catch (error) {
      appendError(unknownErrorText(error));
      await refreshState();
    }
  };

  const stopRun = async (): Promise<void> => {
    if (stopping || !session.open) {
      return;
    }
    setStopping(true);
    try {
      const result = await commands.sessionStop();
      if (result.status === "error") {
        appendError(sessionErrorText(result.error));
      }
      await refreshState();
    } catch (error) {
      appendError(unknownErrorText(error));
      await refreshState();
    } finally {
      setStopping(false);
    }
  };

  const inputDisabled = !session.open || opening || closing;
  const sendDisabled = inputDisabled || prompt.trim() === "" || !session.modelAvailable;
  const status = session.open ? (session.running ? "Running" : "Ready") : "No folder open";

  return (
    <UiProvider>
      <ThemeSync theme="system" accent="green" textSize="default" />
      <View className="bg-base text-ink h-dvh overflow-hidden">
        <View className="border-line shrink-0 flex-row items-center justify-between gap-4 border-b px-5 py-3">
          <View className="min-w-0 flex-1 gap-1">
            <View className="flex-row items-center gap-2">
              <h1 className="text-ink text-xl font-bold">Bot</h1>
              {session.running ? <Spinner size="sm" /> : null}
              <Text className="text-muted text-xs">{status}</Text>
            </View>
            <Text numberOfLines={1} className="text-muted text-xs">
              {session.folder ?? "Choose a folder to start an agent session."}
            </Text>
          </View>
          {session.open ? (
            <Button
              label={closing ? "Closing…" : "Close"}
              variant="secondary"
              onPress={() => void closeSession()}
              loading={closing}
            />
          ) : (
            <Button
              label={opening ? "Opening…" : "Open folder"}
              onPress={() => void chooseFolder()}
              loading={opening}
            />
          )}
        </View>

        {session.open && session.trusted === false ? (
          <StatusBanner
            tone="warning"
            text="This folder is not trusted, so project settings are not loaded."
          />
        ) : null}
        {session.open && session.modelGuidance !== null ? (
          <StatusBanner
            tone={session.modelAvailable ? "warning" : "error"}
            text={session.modelGuidance}
          />
        ) : null}

        <ScrollView
          className="min-h-0 flex-1 overflow-y-auto"
          contentClassName="gap-5 px-5 py-5"
          testID="session-transcript"
        >
          {entries.length === 0 ? (
            <EmptyState
              title={session.open ? "Ask the agent" : "Choose a folder"}
              description={
                session.open
                  ? "Write a request below. The answer appears here as plain text."
                  : "Open a project folder, write a request, and watch the agent answer."
              }
              action={
                session.open
                  ? undefined
                  : { label: "Open folder", onPress: () => void chooseFolder() }
              }
            />
          ) : (
            entries
              .filter(
                (entry) =>
                  (entry.kind !== "user" && entry.kind !== "assistant") || entry.text !== "",
              )
              .map((entry) => <TranscriptRow key={entry.id} entry={entry} />)
          )}
        </ScrollView>

        <View className="border-line shrink-0 flex-row items-end gap-3 border-t px-5 py-4">
          <View className="min-w-0 flex-1">
            <TextField
              value={prompt}
              onChangeText={setPrompt}
              label={session.running ? "Steer the agent" : "Request"}
              placeholder={session.open ? "What should the agent do?" : "Open a folder first"}
              onSubmit={() => void sendPrompt()}
              disabled={inputDisabled}
              testID="session-prompt"
            />
          </View>
          {session.running ? (
            <Button
              label={stopping ? "Stopping…" : "Stop"}
              variant="danger"
              onPress={() => void stopRun()}
              loading={stopping}
              testID="session-stop"
            />
          ) : null}
          <Button
            label={session.running ? "Steer" : "Send"}
            onPress={() => void sendPrompt()}
            disabled={sendDisabled}
            testID="session-send"
          />
        </View>
      </View>
    </UiProvider>
  );
}

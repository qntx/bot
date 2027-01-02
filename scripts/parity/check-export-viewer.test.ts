/// <reference types="node" />
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import vm from "node:vm";

import { describe, expect, test } from "vite-plus/test";

type EntryRecord = {
  type: string;
  id: string;
  parentId: string | null;
  timestamp: string;
  message?: {
    role: string;
    content: string;
    timestamp: number;
  };
};

type Snapshot = {
  header: {
    type: string;
    version: number;
    id: string;
    cwd: string;
  };
  entries: EntryRecord[];
  leafId: string | null;
};

class StubClassList {
  private readonly classes = new Set<string>();

  add(name: string): void {
    this.classes.add(name);
  }

  toggle(name: string, force?: boolean): boolean {
    if (force === true) {
      this.classes.add(name);
      return true;
    }
    if (force === false) {
      this.classes.delete(name);
      return false;
    }
    if (this.classes.has(name)) {
      this.classes.delete(name);
      return false;
    }
    this.classes.add(name);
    return true;
  }

  remove(name: string): void {
    this.classes.delete(name);
  }

  contains(name: string): boolean {
    return this.classes.has(name);
  }
}

class StubNode {
  readonly tagName: string;
  className = "";
  textContent = "";
  type = "";
  value = "";
  dataset: Record<string, string> = {};
  style: Record<string, string> = {};
  children: StubNode[] = [];
  readonly classList = new StubClassList();
  private readonly attrs = new Map<string, string>();

  constructor(tagName: string) {
    this.tagName = tagName;
  }

  appendChild(child: StubNode): StubNode {
    this.children.push(child);
    return child;
  }

  replaceChildren(...nodes: StubNode[]): void {
    this.children = [...nodes];
  }

  setAttribute(name: string, value: string): void {
    this.attrs.set(name, value);
  }

  getAttribute(name: string): string | null {
    return this.attrs.get(name) ?? null;
  }

  removeAttribute(name: string): void {
    this.attrs.delete(name);
  }

  addEventListener(_event: string, _handler: (event?: unknown) => void): void {}

  scrollIntoView(_opts?: { block?: string }): void {}
}

function extractViewerScript(): string {
  const templatePath = resolve("crates/ovo-harness/src/export/template.html");
  const html = readFileSync(templatePath, "utf8");
  const dataMarker = '<script id="session-data" type="application/json">{{SESSION_DATA}}</script>';
  const dataIndex = html.indexOf(dataMarker);
  if (dataIndex === -1) {
    throw new Error("session-data marker not found in template.html");
  }
  const scriptStart = html.indexOf("<script>", dataIndex + dataMarker.length);
  const scriptEnd = html.indexOf("</script>", scriptStart);
  if (scriptStart === -1 || scriptEnd === -1) {
    throw new Error("viewer script block not found in template.html");
  }
  return html.slice(scriptStart + "<script>".length, scriptEnd);
}

const VIEWER_SCRIPT = extractViewerScript();

function runViewer(snapshot: Snapshot): {
  treeContainer: StubNode;
  messagesContainer: StubNode;
  treeStatus: StubNode;
} {
  const encoded = Buffer.from(JSON.stringify(snapshot), "utf8").toString("base64");
  const dataNode = new StubNode("script");
  dataNode.textContent = encoded;

  const elements = new Map<string, StubNode>();
  for (const id of [
    "hamburger",
    "sidebar",
    "sidebar-overlay",
    "tree-search",
    "tree-container",
    "tree-status",
    "content",
    "header-container",
    "messages",
    "image-modal",
    "modal-image",
    "modal-close",
  ]) {
    elements.set(id, new StubNode("div"));
  }
  elements.set("session-data", dataNode);

  const documentStub = {
    getElementById: (id: string): StubNode | null => elements.get(id) ?? null,
    createElement: (tag: string): StubNode => new StubNode(tag),
    createTextNode: (text: string): StubNode => {
      const node = new StubNode("#text");
      node.textContent = text;
      return node;
    },
    querySelectorAll: (_selector: string): StubNode[] => [],
    addEventListener: (_event: string, _handler: (event?: unknown) => void): void => {},
  };

  const sandbox = {
    document: documentStub,
    location: { search: "" },
    URLSearchParams,
    TextDecoder,
    atob: (value: string): string => Buffer.from(value, "base64").toString("binary"),
    Map,
    Set,
    Array,
    String,
    JSON,
    Math,
  };
  vm.runInNewContext(VIEWER_SCRIPT, { ...sandbox, globalThis: sandbox });

  const treeContainer = elements.get("tree-container");
  const messagesContainer = elements.get("messages");
  const treeStatus = elements.get("tree-status");
  if (!treeContainer || !messagesContainer || !treeStatus) {
    throw new Error("missing stub viewer containers");
  }
  return { treeContainer, messagesContainer, treeStatus };
}

function messageEntry(id: string, parentId: string | null, text = id): EntryRecord {
  return {
    type: "message",
    id,
    parentId,
    timestamp: "2026-01-01T00:00:00.000Z",
    message: { role: "user", content: text, timestamp: 1_767_225_600_000 },
  };
}

function makeSnapshot(entries: EntryRecord[], leafId: string | null): Snapshot {
  return {
    header: { type: "session", version: 3, id: "viewer-test", cwd: "/tmp" },
    entries,
    leafId,
  };
}

function buildLinearChain(count: number): EntryRecord[] {
  const entries: EntryRecord[] = [];
  for (let i = 0; i < count; i += 1) {
    entries.push(messageEntry(`e${i}`, i === 0 ? null : `e${i - 1}`));
  }
  return entries;
}

function generateParentGraph(nextInt: (max: number) => number): EntryRecord[] {
  const size = 1 + nextInt(150);
  const entries: EntryRecord[] = [];
  for (let i = 0; i < size; i += 1) {
    const id = nextInt(10) === 0 && i > 0 ? `e${nextInt(i)}` : `e${i}`;
    const mode = nextInt(5);
    let parentId: string | null = null;
    if (mode === 1) {
      parentId = id;
    } else if (mode === 2) {
      parentId = `e${nextInt(size)}`;
    } else if (mode === 3) {
      parentId = `missing-${nextInt(5)}`;
    } else if (mode === 4 && i > 0) {
      parentId = `e${nextInt(i)}`;
    }
    entries.push(messageEntry(id, parentId));
  }
  return entries;
}

describe("export viewer renderTree", () => {
  test("renders a 12,000-entry linear chain without stack overflow", () => {
    const count = 12_000;
    const entries = buildLinearChain(count);
    const { treeContainer, messagesContainer, treeStatus } = runViewer(
      makeSnapshot(entries, `e${count - 1}`),
    );
    expect(treeContainer.children).toHaveLength(count);
    expect(messagesContainer.children).toHaveLength(count);
    expect(treeStatus.textContent).toBe(`${count} / ${count} entries`);
  });

  test("treats self-parented entries as roots", () => {
    const entries = [messageEntry("e0", "e0", "self")];
    const { treeContainer, messagesContainer } = runViewer(makeSnapshot(entries, "e0"));
    expect(treeContainer.children).toHaveLength(1);
    expect(treeContainer.children[0]?.style["paddingLeft"]).toBe("0.5rem");
    expect(messagesContainer.children).toHaveLength(1);
  });

  test("handles duplicate-id parent cycles without stack overflow", () => {
    const entries = [
      messageEntry("e0", null, "root"),
      messageEntry("e1", "e0", "first e1"),
      messageEntry("e2", "e1", "child e2"),
      messageEntry("e1", "e2", "duplicate e1"),
    ];
    const { treeContainer, messagesContainer } = runViewer(makeSnapshot(entries, "e2"));
    expect(treeContainer.children).toHaveLength(4);
    expect(messagesContainer.children.length).toBeGreaterThan(0);
  });

  test("handles disconnected cycles without infinite loop", () => {
    const entries = [messageEntry("e1", "e2", "first"), messageEntry("e2", "e1", "second")];
    const { treeContainer, messagesContainer } = runViewer(makeSnapshot(entries, "e1"));
    expect(treeContainer.children).toHaveLength(2);
    expect(messagesContainer.children.length).toBeGreaterThan(0);
  });

  test("preserves pre-order DFS order and indentation on branched trees", () => {
    const entries = [
      messageEntry("root", null),
      messageEntry("c1", "root"),
      messageEntry("g1", "c1"),
      messageEntry("g2", "c1"),
      messageEntry("c2", "root"),
    ];
    const { treeContainer } = runViewer(makeSnapshot(entries, "g2"));
    const order = treeContainer.children.map((node) => node.dataset["entryId"]);
    const paddings = treeContainer.children.map((node) => node.style["paddingLeft"]);
    expect(order).toStrictEqual(["root", "c1", "g1", "g2", "c2"]);
    expect(paddings).toStrictEqual(["0.5rem", "1.25rem", "2rem", "2rem", "1.25rem"]);
  });

  test("terminates with unique entry visits on generated parent graphs", () => {
    let seed = 305_419_896;
    const nextInt = (max: number): number => {
      seed = (seed * 48_271) % 2_147_483_647;
      return seed % max;
    };

    for (let trial = 0; trial < 50; trial += 1) {
      const entries = generateParentGraph(nextInt);
      const { treeContainer, messagesContainer } = runViewer(makeSnapshot(entries, "e0"));
      expect(treeContainer.children.length).toBeLessThanOrEqual(entries.length);
      expect(messagesContainer.children.length).toBeGreaterThan(0);
    }
  });
});

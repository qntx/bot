// Ported from earendil-works/pi packages/coding-agent/src/core/key-id-schema.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/keybindings-schema.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/keybindings.ts (MIT).
// Ported from earendil-works/pi packages/tui/src/keybindings.ts (MIT).
//! Keybinding defaults, key identifiers, and keybindings.json data loading.

use std::path::{Path, PathBuf};

use ovo_ai::json::from_str;
use serde_json::{Map, Value};

use crate::storage::read_text;

/// Platform facts that select upstream's default keybindings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct KeybindingPlatform {
    /// `process.platform === "win32"`.
    pub windows: bool,
    /// Windows Subsystem for Linux.
    pub wsl: bool,
    /// `process.platform === "darwin"`.
    pub macos: bool,
}

impl KeybindingPlatform {
    /// Creates platform facts.
    #[must_use]
    pub const fn new(windows: bool, wsl: bool, macos: bool) -> Self {
        Self {
            windows,
            wsl,
            macos,
        }
    }
}

/// One upstream keybinding definition.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct KeybindingDefinition {
    /// Keybinding id.
    pub id: &'static str,
    /// Default key identifiers.
    pub default_keys: Vec<&'static str>,
    /// User-visible description.
    pub description: &'static str,
}

const KEYBINDING_DATA: &[(&str, &[&str], &str)] = &[
    ("tui.editor.cursorUp", &["up"], "Move cursor up"),
    ("tui.editor.cursorDown", &["down"], "Move cursor down"),
    (
        "tui.editor.historyPrevious",
        &[],
        "Select previous prompt history entry",
    ),
    (
        "tui.editor.historyNext",
        &[],
        "Select next prompt history entry",
    ),
    (
        "tui.editor.cursorLeft",
        &["left", "ctrl+b"],
        "Move cursor left",
    ),
    (
        "tui.editor.cursorRight",
        &["right", "ctrl+f"],
        "Move cursor right",
    ),
    (
        "tui.editor.cursorWordLeft",
        &["alt+left", "ctrl+left", "alt+b"],
        "Move cursor word left",
    ),
    (
        "tui.editor.cursorWordRight",
        &["alt+right", "ctrl+right", "alt+f"],
        "Move cursor word right",
    ),
    (
        "tui.editor.cursorLineStart",
        &["home", "ctrl+a"],
        "Move to line start",
    ),
    (
        "tui.editor.cursorLineEnd",
        &["end", "ctrl+e"],
        "Move to line end",
    ),
    (
        "tui.editor.jumpForward",
        &["ctrl+]"],
        "Jump forward to character",
    ),
    (
        "tui.editor.jumpBackward",
        &["ctrl+alt+]"],
        "Jump backward to character",
    ),
    ("tui.editor.pageUp", &["pageUp", "ctrl+pageUp"], "Page up"),
    (
        "tui.editor.pageDown",
        &["pageDown", "ctrl+pageDown"],
        "Page down",
    ),
    (
        "tui.editor.deleteCharBackward",
        &["backspace", "shift+backspace"],
        "Delete character backward",
    ),
    (
        "tui.editor.deleteCharForward",
        &["delete", "shift+delete", "ctrl+d"],
        "Delete character forward",
    ),
    (
        "tui.editor.deleteWordBackward",
        &["ctrl+w", "alt+backspace"],
        "Delete word backward",
    ),
    (
        "tui.editor.deleteWordForward",
        &["alt+d", "alt+delete"],
        "Delete word forward",
    ),
    (
        "tui.editor.deleteToLineStart",
        &["ctrl+u"],
        "Delete to line start",
    ),
    (
        "tui.editor.deleteToLineEnd",
        &["ctrl+k"],
        "Delete to line end",
    ),
    ("tui.editor.yank", &["ctrl+y"], "Yank"),
    ("tui.editor.yankPop", &["alt+y"], "Yank pop"),
    ("tui.editor.undo", &["ctrl+-"], "Undo"),
    (
        "tui.input.newLine",
        &["shift+enter", "ctrl+j"],
        "Insert newline",
    ),
    ("tui.input.submit", &["enter"], "Submit input"),
    ("tui.input.tab", &["tab"], "Tab / autocomplete"),
    ("tui.input.copy", &["ctrl+c"], "Copy selection"),
    ("tui.select.up", &["up"], "Move selection up"),
    ("tui.select.down", &["down"], "Move selection down"),
    ("tui.select.pageUp", &["pageUp"], "Selection page up"),
    ("tui.select.pageDown", &["pageDown"], "Selection page down"),
    ("tui.select.confirm", &["enter"], "Confirm selection"),
    (
        "tui.select.cancel",
        &["escape", "ctrl+c"],
        "Cancel selection",
    ),
    (
        "tui.altScreen.pageUp",
        &["pageUp"],
        "Scroll viewport up one page",
    ),
    (
        "tui.altScreen.pageDown",
        &["pageDown"],
        "Scroll viewport down one page",
    ),
    (
        "tui.altScreen.halfPageUp",
        &[],
        "Scroll viewport up half a page",
    ),
    (
        "tui.altScreen.halfPageDown",
        &[],
        "Scroll viewport down half a page",
    ),
    ("tui.altScreen.lineUp", &[], "Scroll viewport up one line"),
    (
        "tui.altScreen.lineDown",
        &[],
        "Scroll viewport down one line",
    ),
    (
        "tui.altScreen.previousPrompt",
        &["ctrl+shift+up", "ctrl+up"],
        "Jump to previous semantic prompt",
    ),
    (
        "tui.altScreen.nextPrompt",
        &["ctrl+shift+down", "ctrl+down"],
        "Jump to next semantic prompt",
    ),
    (
        "tui.altScreen.search",
        &["ctrl+shift+f"],
        "Search the primary scroll view",
    ),
    (
        "tui.altScreen.searchNext",
        &["enter", "ctrl+g"],
        "Select the next search match",
    ),
    (
        "tui.altScreen.searchPrevious",
        &["shift+enter", "ctrl+shift+g"],
        "Select the previous search match",
    ),
    (
        "tui.altScreen.searchClose",
        &["escape"],
        "Close transcript search",
    ),
    (
        "tui.altScreen.top",
        &["ctrl+home"],
        "Scroll viewport to top",
    ),
    (
        "tui.altScreen.bottom",
        &["ctrl+end"],
        "Scroll viewport to bottom",
    ),
    ("app.interrupt", &["escape"], "Cancel or abort"),
    ("app.clear", &["ctrl+c"], "Clear editor"),
    ("app.exit", &["ctrl+d"], "Exit when editor is empty"),
    ("app.suspend", &["ctrl+z"], "Suspend to background"),
    ("app.thinking.cycle", &["shift+tab"], "Cycle thinking level"),
    ("app.thinking.save", &["ctrl+s"], "Save thinking level"),
    ("app.model.cycleForward", &["ctrl+p"], "Cycle to next model"),
    (
        "app.model.cycleBackward",
        &["shift+ctrl+p"],
        "Cycle to previous model",
    ),
    ("app.model.select", &["ctrl+l"], "Open model selector"),
    ("app.tools.expand", &["ctrl+o"], "Toggle tool output"),
    ("app.thinking.toggle", &["ctrl+t"], "Toggle thinking blocks"),
    (
        "app.session.toggleNamedFilter",
        &["ctrl+n"],
        "Toggle named session filter",
    ),
    ("app.editor.external", &["ctrl+g"], "Open external editor"),
    (
        "app.message.copy",
        &["ctrl+x"],
        "Copy selection or last assistant message",
    ),
    (
        "app.message.followUp",
        &["alt+enter"],
        "Queue follow-up message",
    ),
    (
        "app.message.dequeue",
        &["alt+up"],
        "Restore queued messages",
    ),
    (
        "app.clipboard.pasteImage",
        &["ctrl+v"],
        "Paste files on macOS, images, or text from clipboard",
    ),
    ("app.session.new", &[], "Start a new session"),
    ("app.session.tree", &[], "Open session tree"),
    ("app.session.fork", &[], "Fork current session"),
    ("app.session.resume", &[], "Resume a session"),
    (
        "app.tree.foldOrUp",
        &["alt+left", "ctrl+left"],
        "Fold tree branch or move up",
    ),
    (
        "app.tree.unfoldOrDown",
        &["alt+right", "ctrl+right"],
        "Unfold tree branch or move down",
    ),
    ("app.tree.editLabel", &["shift+l"], "Edit tree label"),
    (
        "app.tree.toggleLabelTimestamp",
        &["shift+t"],
        "Toggle tree label timestamps",
    ),
    (
        "app.session.togglePath",
        &["ctrl+p"],
        "Toggle session path display",
    ),
    (
        "app.session.toggleSort",
        &["ctrl+s"],
        "Toggle session sort mode",
    ),
    ("app.session.rename", &["ctrl+r"], "Rename session"),
    ("app.session.delete", &["ctrl+d"], "Delete session"),
    (
        "app.session.deleteNoninvasive",
        &["ctrl+backspace"],
        "Delete session when query is empty",
    ),
    ("app.models.save", &["ctrl+s"], "Save model selection"),
    ("app.models.enableAll", &["ctrl+a"], "Enable all models"),
    ("app.models.clearAll", &["ctrl+x"], "Clear all models"),
    (
        "app.models.toggleProvider",
        &["ctrl+p"],
        "Toggle all models for provider",
    ),
    (
        "app.models.reorderUp",
        &["alt+up"],
        "Move model up in order",
    ),
    (
        "app.models.reorderDown",
        &["alt+down"],
        "Move model down in order",
    ),
    (
        "app.tree.filter.default",
        &["ctrl+d"],
        "Tree filter: default view",
    ),
    (
        "app.tree.filter.noTools",
        &["ctrl+t"],
        "Tree filter: hide tool results",
    ),
    (
        "app.tree.filter.userOnly",
        &["ctrl+u"],
        "Tree filter: user messages only",
    ),
    (
        "app.tree.filter.labeledOnly",
        &["ctrl+l"],
        "Tree filter: labeled entries only",
    ),
    (
        "app.tree.filter.all",
        &["ctrl+a"],
        "Tree filter: show all entries",
    ),
    (
        "app.tree.filter.cycleForward",
        &["ctrl+o"],
        "Tree filter: cycle forward",
    ),
    (
        "app.tree.filter.cycleBackward",
        &["shift+ctrl+o"],
        "Tree filter: cycle backward",
    ),
];

const fn windows_keybindings(platform: KeybindingPlatform) -> bool {
    platform.windows || platform.wsl
}

fn default_keys(
    base: &[&'static str],
    id: &str,
    platform: KeybindingPlatform,
) -> Vec<&'static str> {
    let windows_keys = windows_keybindings(platform);
    match id {
        "tui.editor.undo" if platform.windows => vec!["ctrl+z"],
        "tui.editor.undo" if windows_keys => vec!["alt+z"],
        "tui.altScreen.previousPrompt" if windows_keys => vec!["ctrl+up"],
        "tui.altScreen.nextPrompt" if windows_keys => vec!["ctrl+down"],
        "tui.altScreen.search" if windows_keys => vec!["ctrl+f"],
        "app.suspend" if platform.windows => Vec::new(),
        "app.model.cycleBackward" if windows_keys => vec!["alt+p"],
        "app.message.followUp" if windows_keys => vec!["ctrl+q"],
        "app.message.dequeue" if windows_keys => vec!["alt+q"],
        "app.clipboard.pasteImage" if windows_keys => vec!["alt+v", "ctrl+v"],
        "app.tree.foldOrUp" if !platform.macos => vec!["ctrl+left", "alt+left"],
        "app.tree.unfoldOrDown" if !platform.macos => vec!["ctrl+right", "alt+right"],
        _ => base.to_vec(),
    }
}

/// The 23b38e60 `KEYBINDINGS` table in upstream order.
///
/// Windows, WSL, and macOS conditionals are selected from `platform`.
#[must_use]
pub fn keybinding_definitions(platform: KeybindingPlatform) -> Vec<KeybindingDefinition> {
    KEYBINDING_DATA
        .iter()
        .map(|(id, keys, description)| KeybindingDefinition {
            id,
            default_keys: default_keys(keys, id, platform),
            description,
        })
        .collect()
}

/// Base keys from pi-tui's `Key` object, in object order.
pub const KEY_ID_BASE_KEYS: &[&str] = &[
    "escape",
    "esc",
    "enter",
    "return",
    "tab",
    "space",
    "backspace",
    "delete",
    "insert",
    "clear",
    "home",
    "end",
    "pageUp",
    "pageDown",
    "up",
    "down",
    "left",
    "right",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "f6",
    "f7",
    "f8",
    "f9",
    "f10",
    "f11",
    "f12",
    "`",
    "-",
    "=",
    "[",
    "]",
    "\\",
    ";",
    "'",
    ",",
    ".",
    "/",
    "!",
    "@",
    "#",
    "$",
    "%",
    "^",
    "&",
    "*",
    "(",
    ")",
    "_",
    "+",
    "|",
    "~",
    "{",
    "}",
    ":",
    "<",
    ">",
    "?",
];

const MODIFIERS: &[&str] = &["ctrl", "shift", "alt", "super"];

/// Whether `text` is a `KeyIdSchema` key identifier.
#[must_use]
pub fn is_key_id(text: &str) -> bool {
    let mut rest = text;
    let mut seen = 0_u8;
    loop {
        let modifier = MODIFIERS.iter().position(|modifier| {
            rest.starts_with(modifier) && rest.as_bytes().get(modifier.len()) == Some(&b'+')
        });
        let Some(index) = modifier else { break };
        if seen & (1 << index) != 0 {
            return false;
        }
        seen |= 1 << index;
        let Some(matched_modifier) = MODIFIERS.get(index) else {
            return false;
        };
        rest = &rest[matched_modifier.len() + 1..];
    }
    if rest.len() == 1
        && rest
            .bytes()
            .next()
            .is_some_and(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
    {
        return true;
    }
    KEY_ID_BASE_KEYS.contains(&rest)
}

const LEGACY_NAMES: &[&str] = &[
    "cursorUp",
    "cursorDown",
    "cursorLeft",
    "cursorRight",
    "cursorWordLeft",
    "cursorWordRight",
    "cursorLineStart",
    "cursorLineEnd",
    "jumpForward",
    "jumpBackward",
    "pageUp",
    "pageDown",
    "deleteCharBackward",
    "deleteCharForward",
    "deleteWordBackward",
    "deleteWordForward",
    "deleteToLineStart",
    "deleteToLineEnd",
    "yank",
    "yankPop",
    "undo",
    "newLine",
    "submit",
    "tab",
    "copy",
    "selectUp",
    "selectDown",
    "selectPageUp",
    "selectPageDown",
    "selectConfirm",
    "selectCancel",
    "interrupt",
    "clear",
    "exit",
    "suspend",
    "cycleThinkingLevel",
    "cycleModelForward",
    "cycleModelBackward",
    "selectModel",
    "expandTools",
    "toggleThinking",
    "toggleSessionNamedFilter",
    "externalEditor",
    "followUp",
    "dequeue",
    "pasteImage",
    "newSession",
    "tree",
    "fork",
    "resume",
    "treeFoldOrUp",
    "treeUnfoldOrDown",
    "treeEditLabel",
    "treeToggleLabelTimestamp",
    "toggleSessionPath",
    "toggleSessionSort",
    "renameSession",
    "deleteSession",
    "deleteSessionNoninvasive",
];

/// The result of loading keybindings.json.
#[derive(Debug)]
#[non_exhaustive]
pub struct KeybindingsLoad {
    /// Valid entries only; `$schema` is dropped. Legacy names remain as given.
    pub bindings: Map<String, Value>,
    /// Parse or shape error.
    pub error: Option<KeybindingsError>,
    /// Legacy binding names present in the file, in file order.
    pub legacy_names: Vec<String>,
}

/// A keybindings file failure.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum KeybindingsError {
    /// JSON parsing failed.
    #[error("Invalid keybindings file {}: {source}", path.display())]
    Parse {
        /// The keybindings file.
        path: PathBuf,
        /// Parse error.
        #[source]
        source: ovo_ai::json::JsonError,
    },
    /// File I/O failed.
    #[error("Invalid keybindings file {}: {source}", path.display())]
    Io {
        /// The keybindings file.
        path: PathBuf,
        /// I/O error.
        #[source]
        source: std::io::Error,
    },
    /// The document is not an object.
    #[error("Invalid keybindings file {}: expected a JSON object", path.display())]
    NotAnObject {
        /// The keybindings file.
        path: PathBuf,
    },
}

fn valid_value(value: &Value) -> bool {
    match value {
        Value::String(key) => is_key_id(key),
        Value::Array(keys) => keys.iter().all(|key| key.as_str().is_some_and(is_key_id)),
        _ => false,
    }
}

fn empty_load(error: Option<KeybindingsError>, legacy_names: Vec<String>) -> KeybindingsLoad {
    KeybindingsLoad {
        bindings: Map::new(),
        error,
        legacy_names,
    }
}

pub(crate) fn parse_document(text: &str, path: &Path) -> KeybindingsLoad {
    let parsed = match from_str::<Value>(text) {
        Ok(parsed) => parsed,
        Err(source) => {
            return empty_load(
                Some(KeybindingsError::Parse {
                    path: path.to_path_buf(),
                    source,
                }),
                Vec::new(),
            );
        }
    };
    let Value::Object(object) = parsed else {
        return empty_load(
            Some(KeybindingsError::NotAnObject {
                path: path.to_path_buf(),
            }),
            Vec::new(),
        );
    };
    let mut bindings = Map::new();
    let mut legacy_names = Vec::new();
    for (key, value) in object {
        if key == "$schema" {
            continue;
        }
        if LEGACY_NAMES.contains(&key.as_str()) {
            legacy_names.push(key.clone());
        }
        if valid_value(&value) {
            bindings.insert(key, value);
        }
    }
    KeybindingsLoad {
        bindings,
        error: None,
        legacy_names,
    }
}

/// Loads plain keybindings.json data without migrating or rewriting it.
#[must_use]
pub fn load_keybindings(path: &Path) -> KeybindingsLoad {
    let text = match read_text(path) {
        Ok(text) => text,
        Err(source) => {
            return empty_load(
                Some(KeybindingsError::Io {
                    path: path.to_path_buf(),
                    source,
                }),
                Vec::new(),
            );
        }
    };
    let Some(text) = text else {
        return empty_load(None, Vec::new());
    };
    parse_document(&text, path)
}

#[cfg(test)]
#[allow(clippy::panic, reason = "test assertions fail by panicking")]
#[allow(clippy::unwrap_used, reason = "tests unwrap fixed table entries")]
mod tests {
    use super::*;

    fn definition<'a>(
        definitions: &'a [KeybindingDefinition],
        id: &str,
    ) -> &'a KeybindingDefinition {
        definitions
            .iter()
            .find(|definition| definition.id == id)
            .unwrap()
    }

    #[test]
    fn windows_table_uses_windows_alternatives() {
        let definitions = keybinding_definitions(KeybindingPlatform::new(true, false, false));
        assert_eq!(
            definition(&definitions, "tui.editor.undo").default_keys,
            ["ctrl+z"]
        );
        assert_eq!(
            definition(&definitions, "tui.altScreen.previousPrompt").default_keys,
            ["ctrl+up"]
        );
        assert_eq!(
            definition(&definitions, "tui.altScreen.nextPrompt").default_keys,
            ["ctrl+down"]
        );
        assert_eq!(
            definition(&definitions, "tui.altScreen.search").default_keys,
            ["ctrl+f"]
        );
        assert_eq!(
            definition(&definitions, "app.suspend").default_keys,
            Vec::<&str>::new()
        );
        assert_eq!(
            definition(&definitions, "app.model.cycleBackward").default_keys,
            ["alt+p"]
        );
        assert_eq!(
            definition(&definitions, "app.message.followUp").default_keys,
            ["ctrl+q"]
        );
        assert_eq!(
            definition(&definitions, "app.message.dequeue").default_keys,
            ["alt+q"]
        );
        assert_eq!(
            definition(&definitions, "app.clipboard.pasteImage").default_keys,
            ["alt+v", "ctrl+v"]
        );
    }

    #[test]
    fn wsl_uses_windows_keybindings_except_suspend() {
        let definitions = keybinding_definitions(KeybindingPlatform::new(false, true, false));
        assert_eq!(
            definition(&definitions, "tui.editor.undo").default_keys,
            ["alt+z"]
        );
        assert_eq!(
            definition(&definitions, "tui.altScreen.previousPrompt").default_keys,
            ["ctrl+up"]
        );
        assert_eq!(
            definition(&definitions, "app.suspend").default_keys,
            ["ctrl+z"]
        );
        assert_eq!(
            definition(&definitions, "app.clipboard.pasteImage").default_keys,
            ["alt+v", "ctrl+v"]
        );
    }

    #[test]
    fn non_windows_table_uses_default_alternatives() {
        let definitions = keybinding_definitions(KeybindingPlatform::new(false, false, false));
        assert_eq!(
            definition(&definitions, "tui.editor.undo").default_keys,
            ["ctrl+-"]
        );
        assert_eq!(
            definition(&definitions, "tui.altScreen.previousPrompt").default_keys,
            ["ctrl+shift+up", "ctrl+up"]
        );
        assert_eq!(
            definition(&definitions, "app.model.cycleBackward").default_keys,
            ["shift+ctrl+p"]
        );
        assert_eq!(
            definition(&definitions, "app.tree.foldOrUp").default_keys,
            ["ctrl+left", "alt+left"]
        );
        assert_eq!(
            definition(&definitions, "app.tree.unfoldOrDown").default_keys,
            ["ctrl+right", "alt+right"]
        );
    }

    #[test]
    fn darwin_table_uses_macos_tree_key_order() {
        let definitions = keybinding_definitions(KeybindingPlatform::new(false, false, true));
        assert_eq!(
            definition(&definitions, "app.tree.foldOrUp").default_keys,
            ["alt+left", "ctrl+left"]
        );
        assert_eq!(
            definition(&definitions, "app.tree.unfoldOrDown").default_keys,
            ["alt+right", "ctrl+right"]
        );
    }

    #[test]
    fn key_id_samples_match_the_schema_grammar() {
        for accepted in [
            "a",
            "9",
            "ctrl+a",
            "ctrl+shift+alt+super+a",
            "escape",
            "ctrl+escape",
            "enter",
            "up",
            "f12",
            "ctrl+space",
            "backspace",
            "shift+backspace",
            "ctrl+-",
            "alt+`",
            "ctrl+]",
            "super+shift+z",
            "pageUp",
            "+",
            "ctrl++",
        ] {
            assert!(is_key_id(accepted), "{accepted}");
        }
        for rejected in [
            "ctrl+ctrl+a",
            "shift+ctrl+shift+a",
            "ctrl+shift+alt+super+ctrl+a",
            "A",
            "ctrl+",
            "+a",
            "ctrl+aa",
            "meta+a",
            "",
            "pageup",
        ] {
            assert!(!is_key_id(rejected), "{rejected}");
        }
    }

    #[test]
    fn legacy_names_are_reported_and_not_renamed() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("keybindings.json");
        std::fs::write(&path, r#"{"interrupt":"escape","app.exit":"ctrl+d"}"#).unwrap();
        let load = load_keybindings(&path);
        assert_eq!(load.legacy_names, ["interrupt"]);
        assert!(load.bindings.contains_key("interrupt"));
        assert!(!load.bindings.contains_key("app.interrupt"));
    }
}

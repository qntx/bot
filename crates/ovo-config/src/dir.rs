// Ported from earendil-works/pi packages/coding-agent/src/config.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/migrations.ts (MIT).
//! Agent-directory locations and legacy pi layout detection.

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

use crate::paths;
use crate::storage::read_text;

/// Environment variable overriding the agent directory.
pub const ENV_AGENT_DIR: &str = "OVO_CODING_AGENT_DIR";

/// Environment variable overriding the session directory.
pub const ENV_SESSION_DIR: &str = "OVO_CODING_AGENT_SESSION_DIR";

/// Configuration directory name used in the home and project directories.
pub const CONFIG_DIR_NAME: &str = ".ovo";

/// Application name used in user-visible configuration text.
pub const APP_NAME: &str = "ovo";

/// The project-local configuration directory for `cwd`.
#[must_use]
pub fn project_config_dir(cwd: &Path) -> PathBuf {
    cwd.join(CONFIG_DIR_NAME)
}

/// The resolved agent directory (by default `<home>/.ovo/agent`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentDir {
    path: PathBuf,
}

impl AgentDir {
    /// Resolve the agent directory from an optional environment value and the
    /// caller-provided home directory.
    ///
    /// A non-empty environment value is normalized like pi's
    /// `PI_CODING_AGENT_DIR`; otherwise the default location is used.
    #[must_use]
    pub fn resolve(env_value: Option<&OsStr>, home: &Path) -> Self {
        let Some(value) = env_value.filter(|value| !value.is_empty()) else {
            return Self::new(home.join(CONFIG_DIR_NAME).join("agent"));
        };
        if let Some(text) = value.to_str() {
            return Self::new(paths::normalize(text, home));
        }
        let lossy = value.to_string_lossy();
        if lossy == "~" || lossy.starts_with("~/") || (cfg!(windows) && lossy.starts_with("~\\")) {
            return Self::new(paths::normalize(&lossy, home));
        }
        Self::new(PathBuf::from(value))
    }

    /// Construct an agent directory from an already chosen path.
    #[must_use]
    pub const fn new(path: PathBuf) -> Self {
        Self { path }
    }

    /// The agent directory itself.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// `<agent>/settings.json`.
    #[must_use]
    pub fn settings_path(&self) -> PathBuf {
        self.path.join("settings.json")
    }

    /// `<agent>/auth.json`.
    #[must_use]
    pub fn auth_path(&self) -> PathBuf {
        self.path.join("auth.json")
    }

    /// `<agent>/models.json`.
    #[must_use]
    pub fn models_path(&self) -> PathBuf {
        self.path.join("models.json")
    }

    /// `<agent>/models-store.json`.
    #[must_use]
    pub fn models_store_path(&self) -> PathBuf {
        self.path.join("models-store.json")
    }

    /// `<agent>/trust.json`.
    #[must_use]
    pub fn trust_path(&self) -> PathBuf {
        self.path.join("trust.json")
    }

    /// `<agent>/mcp.json`.
    #[must_use]
    pub fn mcp_path(&self) -> PathBuf {
        self.path.join("mcp.json")
    }

    /// `<agent>/keybindings.json`.
    #[must_use]
    pub fn keybindings_path(&self) -> PathBuf {
        self.path.join("keybindings.json")
    }

    /// `<agent>/sessions`.
    #[must_use]
    pub fn sessions_dir(&self) -> PathBuf {
        self.path.join("sessions")
    }

    /// `<agent>/prompts`.
    #[must_use]
    pub fn prompts_dir(&self) -> PathBuf {
        self.path.join("prompts")
    }

    /// `<agent>/themes`.
    #[must_use]
    pub fn themes_dir(&self) -> PathBuf {
        self.path.join("themes")
    }

    /// Whether this directory is the default `<home>/.ovo/agent` by pi's path
    /// comparison rules.
    #[must_use]
    pub fn uses_default(&self, home: &Path) -> bool {
        paths::paths_equal(&self.path, &home.join(CONFIG_DIR_NAME).join("agent"))
    }

    /// Report legacy pi-layout items that upstream would migrate.
    ///
    /// ovo deliberately does not migrate files. The check mirrors upstream's
    /// migration predicates exactly and returns every finding at once.
    ///
    /// # Errors
    ///
    /// Returns [`LegacyLayoutError`] when at least one legacy item is present.
    /// Filesystem read errors are ignored exactly as upstream's migration
    /// checks ignore them.
    pub fn check_layout(&self, cwd: &Path) -> Result<(), LegacyLayoutError> {
        let mut found = Vec::new();
        let auth_exists = self.auth_path().exists();
        let oauth = self.path.join("oauth.json");
        if oauth.exists() && !auth_exists {
            found.push(LegacyItem::OAuthJson { path: oauth });
        }

        let settings = self.settings_path();
        if !auth_exists && settings_has_api_keys(&settings) {
            found.push(LegacyItem::SettingsApiKeys { path: settings });
        }

        let sessions = root_session_files(&self.path);
        if !sessions.is_empty() {
            found.push(LegacyItem::RootSessionFiles { paths: sessions });
        }

        let binaries = tools_binaries(&self.path.join("tools"));
        if !binaries.is_empty() {
            found.push(LegacyItem::ToolsBinaries { paths: binaries });
        }

        for base in [self.path.clone(), project_config_dir(cwd)] {
            let commands = base.join("commands");
            if commands.exists() && !base.join("prompts").exists() {
                found.push(LegacyItem::CommandsDir { path: commands });
            }
        }

        if found.is_empty() {
            Ok(())
        } else {
            Err(LegacyLayoutError {
                dir: self.path.clone(),
                found,
            })
        }
    }
}

fn settings_has_api_keys(path: &Path) -> bool {
    let Ok(Some(text)) = read_text(path) else {
        return false;
    };
    let Ok(value) = ovo_ai::json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    value
        .as_object()
        .and_then(|object| object.get("apiKeys"))
        .is_some_and(|keys| {
            matches!(
                keys,
                serde_json::Value::Object(_) | serde_json::Value::Array(_)
            )
        })
}

fn json_truthy(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Null => false,
        serde_json::Value::Bool(value) => *value,
        serde_json::Value::Number(number) => number.as_f64().is_some_and(|n| n != 0.0),
        serde_json::Value::String(value) => !value.is_empty(),
        serde_json::Value::Array(_) | serde_json::Value::Object(_) => true,
    }
}

fn root_session_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() || path.extension() != Some(OsStr::new("jsonl")) {
            continue;
        }
        let Ok(Some(text)) = read_text(&path) else {
            continue;
        };
        let Some(first_line) = text.lines().next().filter(|line| !line.trim().is_empty()) else {
            continue;
        };
        let Ok(value) = ovo_ai::json::from_str::<serde_json::Value>(first_line) else {
            continue;
        };
        let Some(object) = value.as_object() else {
            continue;
        };
        if object.get("type").and_then(|v| v.as_str()) == Some("session")
            && object.get("cwd").is_some_and(json_truthy)
        {
            files.push(path);
        }
    }
    files.sort();
    files
}

fn tools_binaries(tools: &Path) -> Vec<PathBuf> {
    let mut paths = ["fd", "rg", "fd.exe", "rg.exe"]
        .into_iter()
        .map(|name| tools.join(name))
        .filter(|path| path.exists())
        .collect::<Vec<_>>();
    paths.sort();
    paths
}

/// One legacy pi-layout item detected by [`AgentDir::check_layout`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LegacyItem {
    /// Legacy OAuth credentials at `oauth.json`.
    OAuthJson {
        /// The legacy file.
        path: PathBuf,
    },
    /// Legacy provider keys in `settings.json`'s `apiKeys` object.
    SettingsApiKeys {
        /// The settings file.
        path: PathBuf,
    },
    /// Session JSONL files stored directly in the agent directory.
    RootSessionFiles {
        /// The legacy session files, sorted.
        paths: Vec<PathBuf>,
    },
    /// Managed `fd`/`rg` binaries still below `tools/`.
    ToolsBinaries {
        /// The legacy binaries present, sorted.
        paths: Vec<PathBuf>,
    },
    /// A `commands/` directory without its replacement `prompts/`.
    CommandsDir {
        /// The legacy directory.
        path: PathBuf,
    },
}

impl std::fmt::Display for LegacyItem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OAuthJson { path } => write!(f, "legacy OAuth credentials {}", path.display()),
            Self::SettingsApiKeys { path } => {
                write!(f, "legacy settings apiKeys in {}", path.display())
            }
            Self::RootSessionFiles { paths } => {
                write!(f, "root session files")?;
                for path in paths {
                    write!(f, " {}", path.display())?;
                }
                Ok(())
            }
            Self::ToolsBinaries { paths } => {
                write!(f, "tools binaries")?;
                for path in paths {
                    write!(f, " {}", path.display())?;
                }
                Ok(())
            }
            Self::CommandsDir { path } => write!(f, "legacy commands directory {}", path.display()),
        }
    }
}

/// The legacy pi layout found in an agent directory.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct LegacyLayoutError {
    /// The agent directory that was checked.
    pub dir: PathBuf,
    /// Every legacy item found, in upstream check order.
    pub found: Vec<LegacyItem>,
}

impl LegacyLayoutError {
    fn message(&self) -> String {
        let items = self
            .found
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("; ");
        format!("old pi layout in {}: {items}", self.dir.display())
    }
}

impl std::fmt::Display for LegacyLayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message())
    }
}

impl std::error::Error for LegacyLayoutError {}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    fn fixture() -> (tempfile::TempDir, AgentDir, PathBuf) {
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let cwd = temp.path().join("cwd");
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(&cwd).unwrap();
        let dir = AgentDir::resolve(None, &home);
        fs::create_dir_all(dir.path()).unwrap();
        (temp, dir, cwd)
    }

    #[test]
    fn resolves_the_default_and_environment_directories() {
        let home = Path::new("/home/user");
        assert_eq!(
            AgentDir::resolve(None, home).path(),
            home.join(".ovo/agent"),
        );
        assert_eq!(
            AgentDir::resolve(Some(OsStr::new("~/conf")), home).path(),
            home.join("conf"),
        );
        assert_eq!(
            AgentDir::resolve(Some(OsStr::new("/tmp/conf")), home).path(),
            Path::new("/tmp/conf"),
        );
        assert_eq!(
            AgentDir::resolve(Some(OsStr::new("file:///tmp/conf")), home).path(),
            Path::new("/tmp/conf"),
        );
        assert!(AgentDir::resolve(None, home).uses_default(home));
        assert!(!AgentDir::new(PathBuf::from("/tmp/conf")).uses_default(home));
    }

    #[test]
    fn clean_layout_passes() {
        let (_temp, dir, cwd) = fixture();
        assert!(dir.check_layout(&cwd).is_ok());
    }

    #[test]
    fn oauth_json_is_reported_only_without_auth_json() {
        let (_temp, dir, cwd) = fixture();
        fs::write(dir.path().join("oauth.json"), "{}").unwrap();
        let error = dir.check_layout(&cwd).unwrap_err();
        assert!(matches!(
            error.found.as_slice(),
            [LegacyItem::OAuthJson { .. }]
        ));
        fs::write(dir.auth_path(), "{}").unwrap();
        assert!(dir.check_layout(&cwd).is_ok());
    }

    #[test]
    fn settings_api_keys_are_reported_only_without_auth_json() {
        let (_temp, dir, cwd) = fixture();
        fs::write(dir.settings_path(), "\u{feff}{\"apiKeys\":{\"x\":\"y\"}}").unwrap();
        let error = dir.check_layout(&cwd).unwrap_err();
        assert!(matches!(
            error.found.as_slice(),
            [LegacyItem::SettingsApiKeys { .. }]
        ));
        fs::write(dir.auth_path(), "{}").unwrap();
        assert!(dir.check_layout(&cwd).is_ok());
    }

    #[test]
    fn settings_api_keys_arrays_match_upstreams_object_typeof_check() {
        let (_temp, dir, cwd) = fixture();
        fs::write(dir.settings_path(), r#"{"apiKeys":[]}"#).unwrap();
        let error = dir.check_layout(&cwd).unwrap_err();
        assert!(matches!(
            error.found.as_slice(),
            [LegacyItem::SettingsApiKeys { .. }]
        ));
    }

    #[test]
    fn root_jsonl_requires_a_session_header_with_truthy_cwd() {
        let (_temp, dir, cwd) = fixture();
        fs::write(
            dir.path().join("one.jsonl"),
            "{\"type\":\"session\",\"cwd\":\"/x\"}\n{}\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("two.jsonl"),
            "{\"type\":\"other\",\"cwd\":\"/x\"}\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("three.jsonl"),
            "{\"type\":\"session\",\"cwd\":\"\"}\n",
        )
        .unwrap();
        let error = dir.check_layout(&cwd).unwrap_err();
        assert!(matches!(
            error.found.as_slice(),
            [LegacyItem::RootSessionFiles { paths }] if paths.len() == 1
        ));
        let [LegacyItem::RootSessionFiles { paths }] = error.found.as_slice() else {
            return;
        };
        assert!(
            paths
                .first()
                .is_some_and(|path| path.ends_with("one.jsonl"))
        );
    }

    #[test]
    fn tools_binaries_are_reported_by_exact_name() {
        let (_temp, dir, cwd) = fixture();
        let tools = dir.path().join("tools");
        fs::create_dir(&tools).unwrap();
        fs::write(tools.join("fd"), "").unwrap();
        fs::write(tools.join("rg.exe"), "").unwrap();
        fs::write(tools.join("other"), "").unwrap();
        let error = dir.check_layout(&cwd).unwrap_err();
        assert!(matches!(
            error.found.as_slice(),
            [LegacyItem::ToolsBinaries { paths }] if paths.len() == 2
        ));
    }

    #[test]
    fn commands_dirs_are_reported_for_agent_and_project_without_prompts() {
        let (_temp, dir, cwd) = fixture();
        fs::create_dir(dir.path().join("commands")).unwrap();
        let project = project_config_dir(&cwd);
        fs::create_dir_all(&project).unwrap();
        fs::create_dir(project.join("commands")).unwrap();
        let error = dir.check_layout(&cwd).unwrap_err();
        let commands = error
            .found
            .iter()
            .filter(|item| matches!(item, LegacyItem::CommandsDir { .. }))
            .count();
        assert_eq!(commands, 2);
    }

    #[test]
    fn prompts_dir_suppresses_commands_report() {
        let (_temp, dir, cwd) = fixture();
        fs::create_dir(dir.path().join("commands")).unwrap();
        fs::create_dir(dir.path().join("prompts")).unwrap();
        assert!(dir.check_layout(&cwd).is_ok());
    }

    #[test]
    fn display_names_every_item_and_path() {
        let dir = PathBuf::from("/agent");
        let error = LegacyLayoutError {
            dir,
            found: vec![
                LegacyItem::OAuthJson {
                    path: PathBuf::from("/agent/oauth.json"),
                },
                LegacyItem::CommandsDir {
                    path: PathBuf::from("/agent/commands"),
                },
            ],
        };
        let text = error.to_string();
        assert!(text.contains("old pi layout in /agent"));
        assert!(text.contains("/agent/oauth.json"));
        assert!(text.contains("/agent/commands"));
    }

    #[test]
    fn models_store_path_is_the_pi_agent_file() {
        let temp = tempfile::tempdir().unwrap();
        assert_eq!(
            AgentDir::new(temp.path().join("agent")).models_store_path(),
            temp.path().join("agent/models-store.json")
        );
    }
}

// Ported from earendil-works/pi packages/coding-agent/src/core/mcp-config-schema.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/mcp-servers.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/extensions/mcp/config.ts (MIT).
// Ported from earendil-works/pi packages/mcp/src/config.ts (MIT).
//! MCP server configuration loading and validation.
//!
//! The module ports pi 1.10's `mcp.json` layering and validation. It reads
//! configuration only from local files, never expands `${NAME}` or `!cmd`
//! values, and never starts or connects to a server.
//!
//! parity: MCP-CONFIG

use std::io;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};
use url::Url;

use crate::dir::{AgentDir, project_config_dir};
use crate::storage::{
    Create, DirMode, FileLock, LockError, ensure_dir, read_text, read_text_strict,
    settings_lock_options, write_atomic,
};

const DEFAULT_TIMEOUT_SECONDS: f64 = 60.0;
const STATELESS_PROTOCOL_VERSION: &str = "2026-07-28";
const OVERRIDE_KEYS: [&str; 3] = ["enabled", "exposure", "toolExposure"];

/// How a server's tools reach the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Exposure {
    /// Callable from codemode scripts, but not declared to the model.
    Codemode,
    /// Not declared until tool search loads it, then directly callable.
    Deferred,
    /// Declared to the model like a built-in tool.
    Direct,
    /// Registered but unreachable.
    Hidden,
}

impl Exposure {
    /// The persisted exposure name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Codemode => "codemode",
            Self::Deferred => "deferred",
            Self::Direct => "direct",
            Self::Hidden => "hidden",
        }
    }
}

fn exposure(value: &str) -> Option<Exposure> {
    match value {
        "codemode" => Some(Exposure::Codemode),
        "deferred" => Some(Exposure::Deferred),
        "direct" => Some(Exposure::Direct),
        "hidden" => Some(Exposure::Hidden),
        _ => None,
    }
}

/// The MCP protocol revision selected for a server.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum McpProtocol {
    /// Initialize first, then probe stateless servers when they reject it.
    #[default]
    Auto,
    /// Speak only the stateless `2026-07-28` revision.
    Stateless,
}

impl McpProtocol {
    /// The persisted protocol value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Stateless => STATELESS_PROTOCOL_VERSION,
        }
    }
}

/// How OAuth identifies this client without a pre-registered client id.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum McpClientRegistration {
    /// Use a client metadata document when supported, otherwise dynamic registration.
    #[default]
    Auto,
    /// Always use dynamic client registration.
    Dcr,
    /// Always use a client metadata document.
    Cimd,
}

impl McpClientRegistration {
    /// The persisted registration value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Dcr => "dcr",
            Self::Cimd => "cimd",
        }
    }
}

/// OAuth client settings of an HTTP MCP server.
#[derive(Clone)]
#[non_exhaustive]
pub struct McpOAuth {
    /// Pre-registered client id.
    pub client_id: Option<String>,
    /// Client secret or its unresolved configuration expression.
    pub client_secret: Option<secrecy::SecretString>,
    /// Loopback callback port.
    pub callback_port: Option<u16>,
    /// Loopback callback URL.
    pub callback_url: Option<Url>,
    /// Space-separated scopes to request.
    pub scope: Option<String>,
    /// Client name sent with dynamic registration.
    pub client_name: Option<String>,
    /// Client registration mode.
    pub client_registration: McpClientRegistration,
    /// Explicit authorization-server metadata URL.
    pub auth_server_metadata_url: Option<Url>,
}

impl Default for McpOAuth {
    fn default() -> Self {
        Self {
            client_id: None,
            client_secret: None,
            callback_port: None,
            callback_url: None,
            scope: None,
            client_name: None,
            client_registration: McpClientRegistration::Auto,
            auth_server_metadata_url: None,
        }
    }
}

impl PartialEq for McpOAuth {
    fn eq(&self, other: &Self) -> bool {
        use secrecy::ExposeSecret;
        self.client_id == other.client_id
            && self
                .client_secret
                .as_ref()
                .map(secrecy::SecretString::expose_secret)
                == other
                    .client_secret
                    .as_ref()
                    .map(secrecy::SecretString::expose_secret)
            && self.callback_port == other.callback_port
            && self.callback_url == other.callback_url
            && self.scope == other.scope
            && self.client_name == other.client_name
            && self.client_registration == other.client_registration
            && self.auth_server_metadata_url == other.auth_server_metadata_url
    }
}

impl std::fmt::Debug for McpOAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpOAuth")
            .field("client_id", &self.client_id)
            .field(
                "client_secret",
                &self.client_secret.as_ref().map(|_| "<redacted>"),
            )
            .field("callback_port", &self.callback_port)
            .field("callback_url", &self.callback_url.as_ref().map(RedactedUrl))
            .field("scope", &self.scope)
            .field("client_name", &self.client_name)
            .field("client_registration", &self.client_registration)
            .field(
                "auth_server_metadata_url",
                &self.auth_server_metadata_url.as_ref().map(RedactedUrl),
            )
            .finish()
    }
}

struct RedactedMap<'a>(&'a Map<String, Value>);

impl std::fmt::Debug for RedactedMap<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut map = f.debug_map();
        for key in self.0.keys() {
            map.entry(key, &"<redacted>");
        }
        map.finish()
    }
}

/// Debug form of a URL reduced to its origin: userinfo, path, query and
/// fragment all carry credentials in MCP configurations.
struct RedactedUrl<'a>(&'a Url);

impl std::fmt::Debug for RedactedUrl<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.0.origin().ascii_serialization(), f)
    }
}

/// Debug form of arguments whose values can carry tokens.
struct RedactedArgs<'a>(&'a [String]);

impl std::fmt::Debug for RedactedArgs<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut list = f.debug_list();
        for _ in self.0 {
            list.entry(&"<redacted>");
        }
        list.finish()
    }
}

/// The transport and transport-specific settings of one MCP server.
#[derive(Clone, PartialEq)]
#[expect(
    clippy::large_enum_variant,
    reason = "the contract requires the inline Http OAuth value"
)]
pub enum McpTransport {
    /// A local program speaking MCP over standard input and output.
    Stdio {
        /// One executable, not a shell command string.
        command: String,
        /// Executable arguments.
        args: Vec<String>,
        /// Additional environment values, still unresolved.
        env: Map<String, Value>,
        /// Optional working directory as configured.
        cwd: Option<PathBuf>,
    },
    /// A server reached over streamable HTTP.
    Http {
        /// Streamable HTTP endpoint.
        url: Url,
        /// Request headers, still unresolved.
        headers: Map<String, Value>,
        /// OAuth client settings.
        oauth: Option<McpOAuth>,
        /// Provider whose credential is sent to the endpoint.
        auth_provider: Option<String>,
    },
}

impl std::fmt::Debug for McpTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Stdio {
                command: _,
                args,
                env,
                cwd,
            } => f
                .debug_struct("Stdio")
                .field("command", &"<redacted>")
                .field("args", &RedactedArgs(args))
                .field("env", &RedactedMap(env))
                .field("cwd", cwd)
                .finish(),
            Self::Http {
                url,
                headers,
                oauth,
                auth_provider,
            } => f
                .debug_struct("Http")
                .field("url", &RedactedUrl(url))
                .field("headers", &RedactedMap(headers))
                .field("oauth", oauth)
                .field("auth_provider", auth_provider)
                .finish(),
        }
    }
}

/// One validated MCP server entry and where it came from.
#[derive(Clone, PartialEq)]
#[non_exhaustive]
pub struct McpServer {
    /// Server name.
    pub name: String,
    /// Configuration file that defined the entry.
    pub source: PathBuf,
    /// Project file overriding exposure fields of this entry.
    pub override_path: Option<PathBuf>,
    /// Whether the defining file is the trusted project file.
    pub project: bool,
    /// Configured server description.
    pub description: Option<String>,
    /// Whether the server is enabled.
    pub enabled: bool,
    /// Positive per-request timeout in seconds.
    pub timeout_seconds: f64,
    /// Protocol selection.
    pub protocol: McpProtocol,
    /// Server-wide tool exposure.
    pub exposure: Exposure,
    /// Ordered per-tool exposure entries. Exact names win over wildcard entries.
    pub tool_exposure: Vec<(String, Exposure)>,
    /// Transport and its settings.
    pub transport: McpTransport,
}

impl std::fmt::Debug for McpServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpServer")
            .field("name", &self.name)
            .field("source", &self.source)
            .field("override_path", &self.override_path)
            .field("project", &self.project)
            .field("description", &self.description)
            .field("enabled", &self.enabled)
            .field("timeout_seconds", &self.timeout_seconds)
            .field("protocol", &self.protocol)
            .field("exposure", &self.exposure)
            .field("tool_exposure", &self.tool_exposure)
            .field("transport", &self.transport)
            .finish_non_exhaustive()
    }
}

impl McpServer {
    /// Creates a default stdio server definition for [`McpConfig::add`].
    ///
    /// `source`, `override_path` and `project` describe a loaded entry and are
    /// ignored when the definition is written.
    #[must_use]
    pub fn stdio(name: impl Into<String>, command: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            source: PathBuf::new(),
            override_path: None,
            project: false,
            description: None,
            enabled: true,
            timeout_seconds: DEFAULT_TIMEOUT_SECONDS,
            protocol: McpProtocol::Auto,
            exposure: Exposure::Codemode,
            tool_exposure: Vec::new(),
            transport: McpTransport::Stdio {
                command: command.into(),
                args: Vec::new(),
                env: Map::new(),
                cwd: None,
            },
        }
    }

    /// Creates a default HTTP server definition for [`McpConfig::add`].
    ///
    /// `source`, `override_path` and `project` describe a loaded entry and are
    /// ignored when the definition is written.
    #[must_use]
    pub fn http(name: impl Into<String>, url: Url) -> Self {
        Self {
            name: name.into(),
            source: PathBuf::new(),
            override_path: None,
            project: false,
            description: None,
            enabled: true,
            timeout_seconds: DEFAULT_TIMEOUT_SECONDS,
            protocol: McpProtocol::Auto,
            exposure: Exposure::Codemode,
            tool_exposure: Vec::new(),
            transport: McpTransport::Http {
                url,
                headers: Map::new(),
                oauth: None,
                auth_provider: None,
            },
        }
    }

    /// Recheck an in-memory definition before use, including edits made after loading.
    ///
    /// # Errors
    /// Returns the same validation failures as [`McpConfig::add`].
    pub fn validate(&self) -> Result<(), McpConfigError> {
        validated_server_json(&self.source, &self.name, self).map(drop)
    }

    /// The exposure of one tool: an exact entry, then the first matching
    /// ordered wildcard entry, then the server exposure.
    #[must_use]
    pub fn exposure_for_tool(&self, tool_name: &str) -> Exposure {
        for (pattern, exposure) in &self.tool_exposure {
            if pattern == tool_name {
                return *exposure;
            }
        }
        for (pattern, exposure) in &self.tool_exposure {
            if pattern.contains('*') && wildcard_match(pattern, tool_name) {
                return *exposure;
            }
        }
        self.exposure
    }
}

/// One MCP configuration diagnostic or edit failure.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum McpConfigError {
    /// File I/O failed.
    #[error("failed to access MCP config {}: {source}", path.display())]
    Io {
        /// Configuration file.
        path: PathBuf,
        /// I/O error.
        #[source]
        source: io::Error,
    },
    /// The file or one entry is invalid.
    #[error("{}: {message}", path.display())]
    Invalid {
        /// Configuration file.
        path: PathBuf,
        /// Validation or parse message.
        message: String,
    },
    /// Locking an edit target failed.
    #[error("failed to lock MCP config {}: {source}", path.display())]
    Lock {
        /// Configuration file.
        path: PathBuf,
        /// Lock error.
        #[source]
        source: LockError,
    },
    /// Two server names share one MCP namespace.
    #[error("{}: server \"{name}\" conflicts with \"{other}\"", path.display())]
    Conflict {
        /// Configuration file.
        path: PathBuf,
        /// Server being loaded or added.
        name: String,
        /// Earlier server with the same namespace.
        other: String,
    },
}

impl McpConfigError {
    fn invalid(path: &Path, message: impl Into<String>) -> Self {
        Self::Invalid {
            path: path.to_path_buf(),
            message: message.into(),
        }
    }

    fn io(path: &Path, source: io::Error) -> Self {
        Self::Io {
            path: path.to_path_buf(),
            source,
        }
    }
}

/// Effective MCP configuration loaded from the user and trusted project files.
#[derive(Debug)]
#[non_exhaustive]
pub struct McpConfig {
    /// Ordered validated servers. Disabled servers stay present.
    pub servers: Vec<McpServer>,
    /// Whether codemode activates automatically for codemode servers.
    pub auto_enable_codemode: bool,
    /// Ordered file and entry diagnostics. Invalid entries do not remove valid peers.
    pub errors: Vec<McpConfigError>,
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
}

fn namespace(name: &str) -> String {
    format!("mcp__{}", name.replace('-', "_"))
}

fn resolve_alias(value: &mut Value) {
    if let Value::String(text) = value
        && text == "codemode-deferred"
    {
        "codemode".clone_into(text);
    }
}

fn resolve_exposure_aliases(raw: &mut Map<String, Value>) {
    if let Some(value) = raw.get_mut("exposure") {
        resolve_alias(value);
    }
    if let Some(Value::Object(tool_exposure)) = raw.get_mut("toolExposure") {
        for value in tool_exposure.values_mut() {
            resolve_alias(value);
        }
    }
}

// JavaScript's `.` excludes the four line terminators; the regex crate's
// only excludes `\n`.
const fn is_js_line_terminator(ch: char) -> bool {
    matches!(ch, '\n' | '\r' | '\u{2028}' | '\u{2029}')
}

fn wildcard_match(pattern: &str, name: &str) -> bool {
    let mut pat = pattern;
    let mut text = name;
    let mut star: Option<(&str, &str)> = None;

    loop {
        if let Some(rest_pat) = pat.strip_prefix('*') {
            pat = rest_pat;
            star = Some((pat, text));
            continue;
        }
        let mut pat_chars = pat.chars();
        let mut text_chars = text.chars();
        if let (Some(pat_ch), Some(text_ch)) = (pat_chars.next(), text_chars.next())
            && pat_ch == text_ch
        {
            pat = pat_chars.as_str();
            text = text_chars.as_str();
            continue;
        }
        if pat.is_empty() && text.is_empty() {
            return true;
        }
        if let Some((saved_pat, saved_text)) = star {
            let mut saved_chars = saved_text.chars();
            if let Some(text_ch) = saved_chars.next()
                && !is_js_line_terminator(text_ch)
            {
                let next_text = saved_chars.as_str();
                star = Some((saved_pat, next_text));
                pat = saved_pat;
                text = next_text;
                continue;
            }
        }
        return false;
    }
}

struct BaseFields {
    description: Option<String>,
    enabled: bool,
    timeout_seconds: f64,
    protocol: McpProtocol,
}

fn validate_base_fields(raw: &Map<String, Value>) -> Result<BaseFields, String> {
    let enabled = match raw.get("enabled") {
        None => true,
        Some(Value::Bool(value)) => *value,
        Some(_) => return Err("enabled must be a boolean".to_owned()),
    };
    let protocol = match raw.get("protocol") {
        None => McpProtocol::Auto,
        Some(Value::String(value)) if value == "auto" => McpProtocol::Auto,
        Some(Value::String(value)) if value == STATELESS_PROTOCOL_VERSION => McpProtocol::Stateless,
        Some(_) => {
            return Err(format!(
                "protocol must be \"auto\" or \"{STATELESS_PROTOCOL_VERSION}\""
            ));
        }
    };
    let description = match raw.get("description") {
        None => None,
        Some(Value::String(value)) => Some(value.clone()),
        Some(_) => return Err("description must be a string".to_owned()),
    };
    let timeout_seconds = match raw.get("timeout") {
        None => DEFAULT_TIMEOUT_SECONDS,
        Some(value) => {
            let Some(timeout) = value.as_f64() else {
                return Err("timeout must be a positive number of seconds".to_owned());
            };
            if timeout.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                return Err("timeout must be a positive number of seconds".to_owned());
            }
            timeout
        }
    };
    Ok(BaseFields {
        description,
        enabled,
        timeout_seconds,
        protocol,
    })
}

fn string_map(value: Option<&Value>, error: &str) -> Result<Map<String, Value>, String> {
    let Some(value) = value else {
        return Ok(Map::new());
    };
    let Some(object) = value.as_object() else {
        return Err(error.to_owned());
    };
    if object.values().all(Value::is_string) {
        Ok(object.clone())
    } else {
        Err(error.to_owned())
    }
}

fn is_loopback(url: &Url) -> bool {
    match url.host() {
        Some(url::Host::Domain(host)) => host == "localhost",
        Some(url::Host::Ipv4(address)) => address == std::net::Ipv4Addr::LOCALHOST,
        Some(url::Host::Ipv6(address)) => address == std::net::Ipv6Addr::LOCALHOST,
        None => false,
    }
}

fn is_loopback_redirect(url: &Url) -> bool {
    url.scheme() == "http"
        && is_loopback(url)
        && url.query().is_none_or(str::is_empty)
        && url.fragment().is_none_or(str::is_empty)
}

fn validate_callback_url(text: &str, callback_port: Option<u16>) -> Result<Url, String> {
    let url = Url::parse(text).map_err(|_| {
        "oauth.callbackUrl must be an http URI on localhost, 127.0.0.1, or [::1] without query or fragment"
            .to_owned()
    })?;
    if !is_loopback_redirect(&url) {
        return Err(
            "oauth.callbackUrl must be an http URI on localhost, 127.0.0.1, or [::1] without query or fragment"
                .to_owned(),
        );
    }
    if let (Some(url_port), Some(port)) = (url.port(), callback_port)
        && url_port != port
    {
        return Err("oauth.callbackUrl and oauth.callbackPort name different ports".to_owned());
    }
    Ok(url)
}

fn validate_port(value: Option<&Value>) -> Result<Option<u16>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(port) = value.as_f64() else {
        return Err("oauth.callbackPort must be a port number".to_owned());
    };
    if !(port.is_finite() && port.fract() == 0.0 && (1.0..=65_535.0).contains(&port)) {
        return Err("oauth.callbackPort must be a port number".to_owned());
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the range and integer checks above constrain the conversion"
    )]
    let port = port as u16;
    Ok(Some(port))
}

fn metadata_callback_error(callback_url: Option<&Url>) -> Option<&'static str> {
    let valid = callback_url.is_none_or(|url| {
        !matches!(url.host(), Some(url::Host::Ipv6(address)) if address == std::net::Ipv6Addr::LOCALHOST)
            && url.path() == "/callback"
    });
    if valid {
        None
    } else {
        Some(
            "oauth.clientRegistration \"cimd\" requires oauth.callbackUrl on localhost or 127.0.0.1 with path /callback",
        )
    }
}

fn validate_oauth(value: Option<&Value>) -> Result<Option<McpOAuth>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(object) = value.as_object() else {
        return Err("oauth must be an object".to_owned());
    };
    let client_id = match object.get("clientId") {
        None => None,
        Some(Value::String(text)) => Some(text.clone()),
        Some(_) => return Err("oauth.clientId must be a string".to_owned()),
    };
    let client_secret = match object.get("clientSecret") {
        None => None,
        Some(Value::String(text)) => Some(secrecy::SecretString::from(text.clone())),
        Some(_) => return Err("oauth.clientSecret must be a string".to_owned()),
    };
    let callback_port = validate_port(object.get("callbackPort"))?;
    let callback_url = match object.get("callbackUrl") {
        None => None,
        Some(Value::String(text)) => Some(validate_callback_url(text, callback_port)?),
        Some(_) => {
            return Err(
                "oauth.callbackUrl must be an http URI on localhost, 127.0.0.1, or [::1] without query or fragment"
                    .to_owned(),
            );
        }
    };
    let scope = match object.get("scope") {
        None => None,
        Some(Value::String(text)) => Some(text.clone()),
        Some(_) => return Err("oauth.scope must be a string".to_owned()),
    };
    let client_name = match object.get("clientName") {
        None => None,
        Some(Value::String(text)) if !text.trim().is_empty() => Some(text.clone()),
        Some(_) => return Err("oauth.clientName must be a non-empty string".to_owned()),
    };
    let client_registration = match object.get("clientRegistration") {
        None => McpClientRegistration::Auto,
        Some(Value::String(registration)) if registration == "auto" => McpClientRegistration::Auto,
        Some(Value::String(registration)) if registration == "dcr" => McpClientRegistration::Dcr,
        Some(Value::String(registration)) if registration == "cimd" => {
            if object.contains_key("clientId") || object.contains_key("clientName") {
                return Err(
                    "oauth.clientRegistration \"cimd\" cannot be combined with oauth.clientId or oauth.clientName"
                        .to_owned(),
                );
            }
            if let Some(error) = metadata_callback_error(callback_url.as_ref()) {
                return Err(error.to_owned());
            }
            McpClientRegistration::Cimd
        }
        Some(_) => {
            return Err(
                "oauth.clientRegistration must be \"auto\", \"dcr\", or \"cimd\"".to_owned(),
            );
        }
    };
    let auth_server_metadata_url = match object.get("authServerMetadataUrl") {
        None => None,
        Some(Value::String(text)) => {
            let url = Url::parse(text).ok().filter(|url| {
                url.scheme() == "https" || (url.scheme() == "http" && is_loopback(url))
            });
            let Some(url) = url else {
                return Err(
                    "oauth.authServerMetadataUrl must be an https URL, or http on localhost, 127.0.0.1, or [::1]"
                        .to_owned(),
                );
            };
            Some(url)
        }
        Some(_) => {
            return Err(
                "oauth.authServerMetadataUrl must be an https URL, or http on localhost, 127.0.0.1, or [::1]"
                    .to_owned(),
            );
        }
    };
    Ok(Some(McpOAuth {
        client_id,
        client_secret,
        callback_port,
        callback_url,
        scope,
        client_name,
        client_registration,
        auth_server_metadata_url,
    }))
}

fn validate_stdio(raw: &Map<String, Value>, command: &str) -> Result<McpTransport, String> {
    let args = match raw.get("args") {
        None => Vec::new(),
        Some(Value::Array(items)) if items.iter().all(Value::is_string) => items
            .iter()
            .filter_map(|item| item.as_str().map(str::to_owned))
            .collect(),
        Some(_) => return Err("args must be an array of strings".to_owned()),
    };
    let env = string_map(raw.get("env"), "env must map names to strings")?;
    let cwd = match raw.get("cwd") {
        None => None,
        Some(Value::String(text)) => Some(PathBuf::from(text)),
        Some(_) => return Err("cwd must be a string".to_owned()),
    };
    Ok(McpTransport::Stdio {
        command: command.to_owned(),
        args,
        env,
        cwd,
    })
}

type HttpParts = (Url, Map<String, Value>, Option<McpOAuth>);

fn validate_http(raw: &Map<String, Value>, url_text: &str) -> Result<HttpParts, String> {
    let url = Url::parse(url_text)
        .ok()
        .filter(|url| matches!(url.scheme(), "http" | "https"))
        .ok_or_else(|| "url must be an http or https URL".to_owned())?;
    let headers = string_map(raw.get("headers"), "headers must map names to strings")?;
    let oauth = validate_oauth(raw.get("oauth"))?;
    Ok((url, headers, oauth))
}

fn exposure_error_suffix() -> String {
    "\"codemode\", \"deferred\", \"direct\", \"hidden\"".to_owned()
}

fn validate_exposures(
    raw: &Map<String, Value>,
) -> Result<(Exposure, Vec<(String, Exposure)>), String> {
    let values = exposure_error_suffix();
    let server_exposure = match raw.get("exposure") {
        None => Exposure::Codemode,
        Some(Value::String(value)) => {
            exposure(value).ok_or_else(|| format!("exposure must be one of {values}"))?
        }
        Some(_) => return Err(format!("exposure must be one of {values}")),
    };
    let tool_exposure = match raw.get("toolExposure") {
        None => Vec::new(),
        Some(Value::Object(entries)) => {
            let mut out = Vec::new();
            for (tool, value) in ovo_ai::json::js_entries(entries) {
                let Some(value) = value.as_str().and_then(exposure) else {
                    return Err(format!("toolExposure \"{tool}\" must be one of {values}"));
                };
                out.push((tool.clone(), value));
            }
            out
        }
        Some(_) => return Err("toolExposure must map tool names to exposures".to_owned()),
    };
    Ok((server_exposure, tool_exposure))
}

fn validate_auth(raw: &Map<String, Value>, url: &Url) -> Result<Option<String>, String> {
    let Some(value) = raw.get("auth") else {
        return Ok(None);
    };
    let provider = value
        .as_object()
        .and_then(|object| object.get("provider"))
        .and_then(Value::as_str)
        .filter(|provider| !provider.is_empty());
    let Some(provider) = provider else {
        return Err("auth.provider must be a provider name".to_owned());
    };
    if url.scheme() != "https" && !(url.scheme() == "http" && is_loopback(url)) {
        return Err(
            "auth requires an https URL, or http on localhost, 127.0.0.1, or [::1]".to_owned(),
        );
    }
    Ok(Some(provider.to_owned()))
}

struct ValidatedServer {
    raw: Map<String, Value>,
    description: Option<String>,
    enabled: bool,
    timeout_seconds: f64,
    protocol: McpProtocol,
    exposure: Exposure,
    tool_exposure: Vec<(String, Exposure)>,
    transport: McpTransport,
}

fn field_error(name: &str, error: &str) -> String {
    format!("server \"{name}\": {error}")
}

fn type_is(raw: &Map<String, Value>, accepted: &[&str]) -> bool {
    match raw.get("type") {
        None => true,
        Some(Value::String(value)) => accepted.contains(&value.as_str()),
        Some(_) => false,
    }
}

fn validate_server(name: &str, input: &Value) -> Result<ValidatedServer, String> {
    if !valid_name(name) {
        return Err(format!(
            "invalid server name \"{name}\" (use letters, digits, \"_\" and \"-\")"
        ));
    }
    let Some(input) = input.as_object() else {
        return Err(format!("server \"{name}\" must be an object"));
    };
    let mut raw = input.clone();
    resolve_exposure_aliases(&mut raw);
    let base = validate_base_fields(&raw).map_err(|error| field_error(name, &error))?;

    if raw.get("type").and_then(Value::as_str) == Some("sse") {
        return Err(field_error(
            name,
            "legacy SSE transport is not supported; use the streamable HTTP URL",
        ));
    }
    let url_text = raw.get("url").and_then(Value::as_str);
    let command = raw.get("command").and_then(Value::as_str);
    let mut transport =
        if let Some(url_text) = url_text.filter(|_| type_is(&raw, &["http", "streamable-http"])) {
            let (url, headers, oauth) =
                validate_http(&raw, url_text).map_err(|error| field_error(name, &error))?;
            McpTransport::Http {
                url,
                headers,
                oauth,
                auth_provider: None,
            }
        } else if let Some(command) = command.filter(|_| type_is(&raw, &["stdio"])) {
            validate_stdio(&raw, command).map_err(|error| field_error(name, &error))?
        } else {
            return Err(format!(
                "server \"{name}\" needs either \"command\" (stdio) or \"url\" (streamable HTTP)"
            ));
        };
    let (exposure, tool_exposure) =
        validate_exposures(&raw).map_err(|error| field_error(name, &error))?;
    if let McpTransport::Http {
        url, auth_provider, ..
    } = &mut transport
    {
        *auth_provider = validate_auth(&raw, url).map_err(|error| field_error(name, &error))?;
    }
    Ok(ValidatedServer {
        raw,
        description: base.description,
        enabled: base.enabled,
        timeout_seconds: base.timeout_seconds,
        protocol: base.protocol,
        exposure,
        tool_exposure,
        transport,
    })
}

struct StateServer {
    raw: Map<String, Value>,
    server: McpServer,
}

struct LoadState {
    servers: Vec<StateServer>,
    auto_enable_codemode: bool,
    errors: Vec<McpConfigError>,
}

impl LoadState {
    fn position(&self, name: &str) -> Option<usize> {
        self.servers
            .iter()
            .position(|entry| entry.server.name == name)
    }

    fn store(
        &mut self,
        name: &str,
        validated: ValidatedServer,
        source: &Path,
        project: bool,
        override_path: Option<PathBuf>,
    ) {
        let server = McpServer {
            name: name.to_owned(),
            source: source.to_path_buf(),
            override_path,
            project,
            description: validated.description,
            enabled: validated.enabled,
            timeout_seconds: validated.timeout_seconds,
            protocol: validated.protocol,
            exposure: validated.exposure,
            tool_exposure: validated.tool_exposure,
            transport: validated.transport,
        };
        let entry = StateServer {
            raw: validated.raw,
            server,
        };
        if let Some(slot) = self
            .servers
            .iter_mut()
            .find(|existing| existing.server.name == name)
        {
            *slot = entry;
        } else {
            self.servers.push(entry);
        }
    }
}

fn is_override_entry(object: &Map<String, Value>) -> bool {
    !object.contains_key("command") && !object.contains_key("url") && !object.contains_key("type")
}

fn merge_override(
    base: &Map<String, Value>,
    override_entry: &Map<String, Value>,
) -> Map<String, Value> {
    let mut merged = base.clone();
    for key in OVERRIDE_KEYS {
        if let Some(value) = override_entry.get(key) {
            merged.insert(key.to_owned(), value.clone());
        }
    }
    merged
}

fn load_override(state: &mut LoadState, path: &Path, name: &str, object: &Map<String, Value>) {
    let Some(index) = state.position(name) else {
        state.errors.push(McpConfigError::invalid(
            path,
            format!(
                "server \"{name}\" needs \"command\" or \"url\", or a global server to override"
            ),
        ));
        return;
    };
    let extra = object
        .keys()
        .filter(|key| !OVERRIDE_KEYS.contains(&key.as_str()))
        .count();
    if extra != 0 {
        state.errors.push(McpConfigError::invalid(
            path,
            format!("server \"{name}\": an override can only set enabled, exposure, toolExposure"),
        ));
        return;
    }
    let Some((base_raw, source, project)) = state.servers.get(index).map(|base| {
        (
            base.raw.clone(),
            base.server.source.clone(),
            base.server.project,
        )
    }) else {
        return;
    };
    let merged = merge_override(&base_raw, object);
    match validate_server(name, &Value::Object(merged)) {
        Ok(validated) => state.store(name, validated, &source, project, Some(path.to_path_buf())),
        Err(message) => state.errors.push(McpConfigError::invalid(path, message)),
    }
}

fn load_full_entry(state: &mut LoadState, path: &Path, project: bool, name: &str, value: &Value) {
    let validated = match validate_server(name, value) {
        Ok(validated) => validated,
        Err(message) => {
            state.errors.push(McpConfigError::invalid(path, message));
            return;
        }
    };
    let clash = state.servers.iter().find(|entry| {
        entry.server.name != name && namespace(&entry.server.name) == namespace(name)
    });
    if let Some(clash) = clash {
        state.errors.push(McpConfigError::Conflict {
            path: path.to_path_buf(),
            name: name.to_owned(),
            other: clash.server.name.clone(),
        });
        return;
    }
    if project
        && validated.raw.contains_key("url")
        && validated
            .raw
            .get("auth")
            .is_some_and(ovo_ai::json::is_truthy)
    {
        state.errors.push(McpConfigError::invalid(
            path,
            format!("server \"{name}\": auth is only allowed in the global mcp.json"),
        ));
        return;
    }
    state.store(name, validated, path, project, None);
}

fn read_config_file(path: &Path, project: bool, state: &mut LoadState) {
    let text = match read_text(path) {
        Ok(Some(text)) => text,
        Ok(None) => return,
        Err(source) => {
            state.errors.push(McpConfigError::io(path, source));
            return;
        }
    };
    let parsed = match ovo_ai::json::from_str::<Value>(&text) {
        Ok(parsed) => parsed,
        Err(error) => {
            state
                .errors
                .push(McpConfigError::invalid(path, error.to_string()));
            return;
        }
    };
    let Some(document) = parsed.as_object() else {
        state.errors.push(McpConfigError::invalid(
            path,
            "expected an object with an \"mcpServers\" object",
        ));
        return;
    };
    if let Some(servers) = document.get("mcpServers")
        && !servers.is_object()
    {
        state.errors.push(McpConfigError::invalid(
            path,
            "expected an object with an \"mcpServers\" object",
        ));
        return;
    }
    match document.get("autoEnableCodemode") {
        Some(Value::Bool(value)) => state.auto_enable_codemode = *value,
        Some(_) => state.errors.push(McpConfigError::invalid(
            path,
            "autoEnableCodemode must be a boolean",
        )),
        None => {}
    }
    let Some(servers) = document.get("mcpServers").and_then(Value::as_object) else {
        return;
    };
    for (name, value) in ovo_ai::json::js_entries(servers) {
        if project
            && let Some(object) = value.as_object().filter(|object| is_override_entry(object))
        {
            load_override(state, path, name, object);
        } else {
            load_full_entry(state, path, project, name, value);
        }
    }
}

fn insert_field(object: &mut Map<String, Value>, key: &str, value: Value) {
    object.insert(key.to_owned(), value);
}

fn oauth_json(oauth: &McpOAuth) -> Map<String, Value> {
    use secrecy::ExposeSecret;

    let mut object = Map::new();
    if let Some(client_id) = &oauth.client_id {
        insert_field(&mut object, "clientId", Value::String(client_id.clone()));
    }
    if let Some(client_secret) = &oauth.client_secret {
        insert_field(
            &mut object,
            "clientSecret",
            Value::String(client_secret.expose_secret().to_owned()),
        );
    }
    if let Some(callback_port) = oauth.callback_port {
        insert_field(
            &mut object,
            "callbackPort",
            Value::Number(serde_json::Number::from(callback_port)),
        );
    }
    if let Some(callback_url) = &oauth.callback_url {
        insert_field(
            &mut object,
            "callbackUrl",
            Value::String(callback_url.as_str().to_owned()),
        );
    }
    if let Some(scope) = &oauth.scope {
        insert_field(&mut object, "scope", Value::String(scope.clone()));
    }
    if let Some(client_name) = &oauth.client_name {
        insert_field(
            &mut object,
            "clientName",
            Value::String(client_name.clone()),
        );
    }
    if oauth.client_registration != McpClientRegistration::Auto {
        insert_field(
            &mut object,
            "clientRegistration",
            Value::String(oauth.client_registration.as_str().to_owned()),
        );
    }
    if let Some(metadata_url) = &oauth.auth_server_metadata_url {
        insert_field(
            &mut object,
            "authServerMetadataUrl",
            Value::String(metadata_url.as_str().to_owned()),
        );
    }
    object
}

fn server_json(server: &McpServer) -> Result<Map<String, Value>, String> {
    if server.timeout_seconds.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Err(field_error(
            &server.name,
            "timeout must be a positive number of seconds",
        ));
    }
    let mut object = Map::new();
    match &server.transport {
        McpTransport::Stdio {
            command,
            args,
            env,
            cwd,
        } => {
            insert_field(&mut object, "command", Value::String(command.clone()));
            if !args.is_empty() {
                insert_field(
                    &mut object,
                    "args",
                    Value::Array(args.iter().cloned().map(Value::String).collect()),
                );
            }
            if !env.is_empty() {
                insert_field(&mut object, "env", Value::Object(env.clone()));
            }
            if let Some(cwd) = cwd {
                let Some(cwd) = cwd.to_str() else {
                    return Err(field_error(&server.name, "cwd must be valid Unicode"));
                };
                insert_field(&mut object, "cwd", Value::String(cwd.to_owned()));
            }
        }
        McpTransport::Http {
            url,
            headers,
            oauth,
            auth_provider,
        } => {
            insert_field(&mut object, "url", Value::String(url.as_str().to_owned()));
            if !headers.is_empty() {
                insert_field(&mut object, "headers", Value::Object(headers.clone()));
            }
            if let Some(oauth) = oauth {
                insert_field(&mut object, "oauth", Value::Object(oauth_json(oauth)));
            }
            if let Some(provider) = auth_provider {
                let mut auth = Map::new();
                insert_field(&mut auth, "provider", Value::String(provider.clone()));
                insert_field(&mut object, "auth", Value::Object(auth));
            }
        }
    }
    if let Some(description) = &server.description {
        insert_field(
            &mut object,
            "description",
            Value::String(description.clone()),
        );
    }
    if !server.enabled {
        insert_field(&mut object, "enabled", Value::Bool(false));
    }
    if server.timeout_seconds != DEFAULT_TIMEOUT_SECONDS {
        let Some(timeout) = serde_json::Number::from_f64(server.timeout_seconds) else {
            return Err(field_error(
                &server.name,
                "timeout must be a positive number of seconds",
            ));
        };
        insert_field(&mut object, "timeout", Value::Number(timeout));
    }
    if server.protocol != McpProtocol::Auto {
        insert_field(
            &mut object,
            "protocol",
            Value::String(server.protocol.as_str().to_owned()),
        );
    }
    if server.exposure != Exposure::Codemode {
        insert_field(
            &mut object,
            "exposure",
            Value::String(server.exposure.as_str().to_owned()),
        );
    }
    if !server.tool_exposure.is_empty() {
        let mut tool_exposure = Map::new();
        for (tool, exposure) in &server.tool_exposure {
            if tool_exposure.contains_key(tool) {
                return Err(field_error(
                    &server.name,
                    "toolExposure must not contain duplicate tool names",
                ));
            }
            tool_exposure.insert(tool.clone(), Value::String(exposure.as_str().to_owned()));
        }
        insert_field(&mut object, "toolExposure", Value::Object(tool_exposure));
    }
    Ok(object)
}

fn validated_server_json(
    path: &Path,
    name: &str,
    server: &McpServer,
) -> Result<Value, McpConfigError> {
    if server.name != name {
        return Err(McpConfigError::invalid(
            path,
            format!(
                "server \"{name}\" does not match the McpServer name \"{}\"",
                server.name
            ),
        ));
    }
    let object = server_json(server).map_err(|message| McpConfigError::invalid(path, message))?;
    let definition = Value::Object(object);
    validate_server(name, &definition).map_err(|message| McpConfigError::invalid(path, message))?;
    Ok(definition)
}

fn parse_edit_document(
    path: &Path,
    text: Option<&str>,
) -> Result<Map<String, Value>, McpConfigError> {
    let Some(text) = text else {
        return Ok(Map::new());
    };
    let parsed = ovo_ai::json::from_str::<Value>(text)
        .map_err(|error| McpConfigError::invalid(path, error.to_string()))?;
    let Some(document) = parsed.as_object() else {
        return Err(McpConfigError::invalid(
            path,
            "expected an object with an \"mcpServers\" object",
        ));
    };
    if document
        .get("mcpServers")
        .is_some_and(|servers| !servers.is_object())
    {
        return Err(McpConfigError::invalid(
            path,
            "expected an object with an \"mcpServers\" object",
        ));
    }
    Ok(document.clone())
}

fn detect_indent(text: Option<&str>) -> String {
    if let Some(text) = text {
        for line in text.lines() {
            let end = line
                .bytes()
                .take_while(|byte| matches!(byte, b' ' | b'\t'))
                .count();
            if end != 0
                && line[end..]
                    .chars()
                    .next()
                    .is_some_and(|character| !character.is_whitespace())
            {
                return line[..end].to_owned();
            }
        }
    }
    "  ".to_owned()
}

fn edit_file<T>(
    path: &Path,
    edit: impl FnOnce(&mut Map<String, Value>) -> Result<(bool, T), McpConfigError>,
) -> Result<T, McpConfigError> {
    if let Some(parent) = path.parent() {
        ensure_dir(parent, DirMode::Default).map_err(|source| McpConfigError::io(path, source))?;
    }
    let lock = FileLock::acquire(path, &settings_lock_options()).map_err(|source| {
        McpConfigError::Lock {
            path: path.to_path_buf(),
            source,
        }
    })?;
    let text = read_text_strict(path).map_err(|source| {
        if source.kind() == io::ErrorKind::InvalidData {
            McpConfigError::invalid(path, source.to_string())
        } else {
            McpConfigError::io(path, source)
        }
    })?;
    let mut document = parse_edit_document(path, text.as_deref())?;
    let (changed, output) = edit(&mut document)?;
    if changed {
        let indent = detect_indent(text.as_deref());
        let mut serialized =
            ovo_ai::json::to_string_pretty_with_indent(&Value::Object(document), &indent).map_err(
                |error| McpConfigError::io(path, io::Error::new(io::ErrorKind::InvalidData, error)),
            )?;
        serialized.push('\n');
        lock.verify().map_err(|source| McpConfigError::Lock {
            path: path.to_path_buf(),
            source,
        })?;
        write_atomic(path, &serialized, Create::Private)
            .map_err(|source| McpConfigError::io(path, source))?;
    }
    Ok(output)
}

fn server_entry_mut(
    document: &mut Map<String, Value>,
    create: bool,
) -> Option<&mut Map<String, Value>> {
    if create && !document.contains_key("mcpServers") {
        document.insert("mcpServers".to_owned(), Value::Object(Map::new()));
    }
    document
        .get_mut("mcpServers")
        .and_then(Value::as_object_mut)
}

fn validate_patch_keys(path: &Path, patch: &Map<String, Value>) -> Result<(), McpConfigError> {
    for key in patch.keys() {
        if key != "enabled" && key != "exposure" {
            return Err(McpConfigError::invalid(
                path,
                format!("update patch can only set enabled, exposure; got \"{key}\""),
            ));
        }
    }
    Ok(())
}

fn apply_enabled_patch(
    path: &Path,
    name: &str,
    server: &mut Map<String, Value>,
    patch: &Map<String, Value>,
    keep_defaults: bool,
) -> Result<(), McpConfigError> {
    let Some(value) = patch.get("enabled") else {
        return Ok(());
    };
    let Some(enabled) = value.as_bool() else {
        return Err(McpConfigError::invalid(
            path,
            field_error(name, "enabled must be a boolean"),
        ));
    };
    if enabled && !keep_defaults {
        server.shift_remove("enabled");
    } else {
        server.insert("enabled".to_owned(), Value::Bool(enabled));
    }
    Ok(())
}

fn valid_patch_exposure(value: &Value) -> bool {
    value
        .as_str()
        .is_some_and(|value| exposure(value).is_some())
}

fn apply_exposure_patch(
    path: &Path,
    name: &str,
    server: &mut Map<String, Value>,
    patch: &Map<String, Value>,
    keep_defaults: bool,
) -> Result<(), McpConfigError> {
    let Some(value) = patch.get("exposure") else {
        return Ok(());
    };
    if !valid_patch_exposure(value) {
        return Err(McpConfigError::invalid(
            path,
            field_error(
                name,
                &format!("exposure must be one of {}", exposure_error_suffix()),
            ),
        ));
    }
    if value.as_str() == Some("codemode") && !keep_defaults {
        server.shift_remove("exposure");
    } else {
        server.insert("exposure".to_owned(), value.clone());
    }
    Ok(())
}

impl McpConfig {
    /// Loads `<agent>/mcp.json` and, only when trusted, `<cwd>/.ovo/mcp.json`.
    ///
    /// Missing files are empty. The project file contributes nothing when
    /// `trusted` is false, and no configured command or credential expression
    /// is executed or expanded.
    #[must_use]
    pub fn load(agent: &AgentDir, cwd: &Path, trusted: bool) -> Self {
        let mut state = LoadState {
            servers: Vec::new(),
            auto_enable_codemode: true,
            errors: Vec::new(),
        };
        read_config_file(&agent.mcp_path(), false, &mut state);
        if trusted {
            read_config_file(&project_config_dir(cwd).join("mcp.json"), true, &mut state);
        }
        Self {
            servers: state
                .servers
                .into_iter()
                .map(|entry| entry.server)
                .collect(),
            auto_enable_codemode: state.auto_enable_codemode,
            errors: state.errors,
        }
    }

    /// Adds or replaces one server in `path`, creating the file and parent
    /// directories when needed. Returns `true` when an entry was replaced.
    ///
    /// The typed server is serialized with default fields omitted, validated
    /// again while the file lock is held, and unrelated document content is
    /// preserved. The file is rewritten with the indentation of its first
    /// indented line, as pi does.
    ///
    /// # Errors
    /// Returns a typed error for an invalid server or document, lock failure,
    /// or file I/O failure.
    pub fn add(path: &Path, name: &str, server: &McpServer) -> Result<bool, McpConfigError> {
        edit_file(path, |document| {
            let definition = validated_server_json(path, name, server)?;
            let Some(servers) = server_entry_mut(document, true) else {
                return Err(McpConfigError::invalid(
                    path,
                    "expected an object with an \"mcpServers\" object",
                ));
            };
            if let Some(other) = servers
                .keys()
                .find(|other| other.as_str() != name && namespace(other) == namespace(name))
            {
                return Err(McpConfigError::Conflict {
                    path: path.to_path_buf(),
                    name: name.to_owned(),
                    other: other.clone(),
                });
            }
            let replaced = servers.contains_key(name);
            servers.insert(name.to_owned(), definition);
            Ok((true, replaced))
        })
    }

    /// Removes one server from `path`. Returns `false` when the file or the
    /// entry does not exist.
    ///
    /// # Errors
    /// Returns a typed error for an invalid document, lock failure, or file
    /// I/O failure.
    pub fn remove(path: &Path, name: &str) -> Result<bool, McpConfigError> {
        if !path
            .try_exists()
            .map_err(|source| McpConfigError::io(path, source))?
        {
            return Ok(false);
        }
        edit_file(path, |document| {
            let removed = server_entry_mut(document, false)
                .is_some_and(|servers| servers.shift_remove(name).is_some());
            Ok((removed, removed))
        })
    }

    /// Applies pi's `/mcp` settings patch to one entry of `path`.
    ///
    /// Only `enabled` and `exposure` are patchable. In a full definition the
    /// default values `true` and `"codemode"` remove the key; in a bare
    /// project override they are written explicitly because removing them
    /// would expose the global value again. Other content of the entry and
    /// document is preserved.
    ///
    /// # Errors
    /// Returns a typed error when the entry is absent or invalid, the patch
    /// has an unknown key or invalid value, locking fails, or file I/O fails.
    pub fn update(
        path: &Path,
        name: &str,
        patch: &Map<String, Value>,
    ) -> Result<(), McpConfigError> {
        edit_file(path, |document| {
            validate_patch_keys(path, patch)?;
            let Some(server) =
                server_entry_mut(document, false).and_then(|servers| servers.get_mut(name))
            else {
                return Err(McpConfigError::invalid(
                    path,
                    format!("does not define MCP server \"{name}\""),
                ));
            };
            let Some(server) = server.as_object_mut() else {
                return Err(McpConfigError::invalid(
                    path,
                    format!("does not define MCP server \"{name}\""),
                ));
            };
            let keep_defaults = is_override_entry(server);
            apply_enabled_patch(path, name, server, patch, keep_defaults)?;
            apply_exposure_patch(path, name, server, patch, keep_defaults)?;
            validate_edit_entry(path, name, server)?;
            Ok((true, ()))
        })
    }
}

/// Revalidates one edited entry: a full definition against pi's validator, a
/// bare override against the keys and values an override may carry.
fn validate_edit_entry(
    path: &Path,
    name: &str,
    server: &Map<String, Value>,
) -> Result<(), McpConfigError> {
    if !is_override_entry(server) {
        validate_server(name, &Value::Object(server.clone()))
            .map_err(|message| McpConfigError::invalid(path, message))?;
        return Ok(());
    }
    if !valid_name(name) {
        return Err(McpConfigError::invalid(
            path,
            format!("invalid server name \"{name}\" (use letters, digits, \"_\" and \"-\")"),
        ));
    }
    if let Some(key) = server
        .keys()
        .find(|key| !OVERRIDE_KEYS.contains(&key.as_str()))
    {
        return Err(McpConfigError::invalid(
            path,
            format!(
                "server \"{name}\": an override can only set enabled, exposure, toolExposure; got \"{key}\""
            ),
        ));
    }
    if let Some(enabled) = server.get("enabled")
        && !enabled.is_boolean()
    {
        return Err(McpConfigError::invalid(
            path,
            field_error(name, "enabled must be a boolean"),
        ));
    }
    // Aliases are validated on a copy so the file keeps the spelling the
    // user wrote.
    let mut normalized = server.clone();
    resolve_exposure_aliases(&mut normalized);
    validate_exposures(&normalized)
        .map_err(|error| McpConfigError::invalid(path, field_error(name, &error)))?;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "tests unwrap fixture setup")]
mod tests {
    use super::*;

    #[test]
    fn wildcard_match_excludes_js_line_terminators() {
        for sep in ['\n', '\r', '\u{2028}', '\u{2029}'] {
            let mid = format!("a{sep}b");
            let start = format!("{sep}b");
            let end = format!("a{sep}");
            let multi = format!("a{sep}bxc");
            assert!(!wildcard_match("a*b", &mid), "{mid:?}");
            assert!(!wildcard_match("*b", &start), "{start:?}");
            assert!(!wildcard_match("a*", &end), "{end:?}");
            assert!(!wildcard_match("a*b*c", &multi), "{multi:?}");
        }

        assert!(wildcard_match("a*b", "ab"));
        assert!(wildcard_match("a*b", "axxxb"));
        assert!(wildcard_match("a**b", "a-b"));
        assert!(wildcard_match("a*b", "axbxb"));
        assert!(wildcard_match("caf*é", "café-é"));
        assert!(wildcard_match("a\nb*c", "a\nbxc"));
        assert!(!wildcard_match("a\nb*c", "a\nb\rc"));

        let mut server = McpServer::stdio("test", "cmd");
        server.exposure = Exposure::Hidden;
        server.tool_exposure = vec![("tool_*".to_owned(), Exposure::Direct)];
        assert_eq!(server.exposure_for_tool("tool_ok"), Exposure::Direct);
        assert_eq!(
            server.exposure_for_tool("tool_\u{2028}no"),
            Exposure::Hidden
        );
        assert_eq!(
            server.exposure_for_tool("tool_\u{2029}no"),
            Exposure::Hidden
        );
    }

    #[cfg(unix)]
    #[test]
    fn writer_that_lost_its_lock_keeps_the_new_bytes() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("mcp.json");
        let b_bytes = std::cell::RefCell::new(Vec::new());

        let result = edit_file(&path, |document| {
            server_entry_mut(document, true).unwrap().insert(
                "alpha".to_owned(),
                serde_json::json!({"command": "alpha-command"}),
            );
            crate::storage::set_epoch_time(&crate::storage::lock_path(&path)).unwrap();
            McpConfig::add(&path, "beta", &McpServer::stdio("beta", "beta-command")).unwrap();
            *b_bytes.borrow_mut() = std::fs::read(&path).unwrap();
            Ok((true, ()))
        });

        let error = result.unwrap_err();
        assert!(
            matches!(
                &error,
                McpConfigError::Lock {
                    path: error_path,
                    source: LockError::Lost { .. }
                } if error_path == &path
            ),
            "not a lost-lock error for {}: {error:?}",
            path.display()
        );
        assert_eq!(std::fs::read(&path).unwrap(), b_bytes.borrow().as_slice());
        McpConfig::add(&path, "next", &McpServer::stdio("next", "next-command")).unwrap();
    }
}

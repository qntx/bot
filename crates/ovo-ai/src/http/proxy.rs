// Ported from earendil-works/pi packages/ai/src/utils/node-http-proxy.ts (MIT).
//! `node-http-proxy.ts`: `NO_PROXY` matching and proxy-URL selection —
//! pure decisions; reqwest wiring is part B.

use serde_json::{Map, Value};

/// `UNSUPPORTED_PROXY_PROTOCOL_MESSAGE`.
pub const UNSUPPORTED_PROXY_PROTOCOL_MESSAGE: &str = "Unsupported proxy protocol. SOCKS and PAC proxy URLs are not supported; use an HTTP or HTTPS proxy URL.";

fn default_port(protocol: &str) -> u16 {
    match protocol {
        "ftp" => 21,
        "gopher" => 70,
        "https" | "wss" => 443,
        _ => 80,
    }
}

/// `getProxyEnv`: lowercase then uppercase key in the injected map
/// (the caller's map already folds `process.env` in).
fn get_proxy_env<'m>(key: &str, env: &'m Map<String, Value>) -> Option<&'m str> {
    env.get(key)
        .and_then(Value::as_str)
        .or_else(|| env.get(&key.to_ascii_uppercase()).and_then(Value::as_str))
}

fn strip_brackets(host: &str) -> &str {
    host.strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host)
}

fn parse_no_proxy_entry(entry: &str) -> Option<(&str, u16)> {
    let trimmed = entry.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix('[')
        && let Some((host, tail)) = rest.split_once(']')
    {
        let port = tail
            .strip_prefix(':')
            .and_then(|port_str| port_str.parse::<u16>().ok())
            .unwrap_or(0);
        return Some((host, port));
    }
    if trimmed.matches(':').count() > 1 {
        return Some((trimmed, 0));
    }
    if let Some((host, port_str)) = trimmed.rsplit_once(':')
        && let Ok(port) = port_str.parse::<u16>()
    {
        return Some((host, port));
    }
    Some((trimmed, 0))
}

/// `shouldProxyHostname`: `NO_PROXY` `*` never proxies; entries match
/// exactly or as a `.` suffix after stripping `*.`, `.`, `*` prefixes;
/// a port mismatch keeps proxying.
fn should_proxy_hostname(hostname: &str, port: u16, env: &Map<String, Value>) -> bool {
    let no_proxy = get_proxy_env("no_proxy", env)
        .unwrap_or_default()
        .to_lowercase();
    if no_proxy.is_empty() {
        return true;
    }
    if no_proxy == "*" {
        return false;
    }
    let lowered = hostname.to_lowercase();
    let target = strip_brackets(&lowered);
    no_proxy.split([',', ' ']).all(|entry| {
        let Some((raw_host, parsed_port)) = parse_no_proxy_entry(entry) else {
            return true;
        };
        if parsed_port != 0 && parsed_port != port {
            return true;
        }
        let domain = strip_brackets(raw_host);
        let domain = domain
            .strip_prefix("*.")
            .or_else(|| domain.strip_prefix('.'))
            .or_else(|| domain.strip_prefix('*'))
            .unwrap_or(domain);
        if domain.is_empty() {
            return true;
        }
        if target == domain {
            return false;
        }
        target
            .strip_suffix(domain)
            .is_none_or(|prefix| !prefix.ends_with('.'))
    })
}

/// The proxy error `resolveHttpProxyUrlForTarget` throws.
#[derive(Debug)]
pub struct ProxyError {
    /// The upstream message.
    pub message: String,
}

impl std::fmt::Display for ProxyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for ProxyError {}

/// `getProxyForUrl`: `<protocol>_proxy` else `all_proxy`, adding the
/// `scheme://` prefix when missing; `""` when `NO_PROXY` covers the
/// target or no proxy is set.
#[must_use]
pub fn proxy_for_url(target_url: &str, env: &Map<String, Value>) -> String {
    let Ok(parsed) = url::Url::parse(target_url) else {
        return String::new();
    };
    let Some(host) = parsed.host_str().filter(|h| !h.is_empty()) else {
        return String::new();
    };
    let protocol = parsed.scheme();
    let hostname = strip_brackets(host);
    let port = parsed.port().unwrap_or_else(|| default_port(protocol));
    if !should_proxy_hostname(hostname, port, env) {
        return String::new();
    }
    let mut proxy = get_proxy_env(&format!("{protocol}_proxy"), env)
        .or_else(|| get_proxy_env("all_proxy", env))
        .unwrap_or_default()
        .to_owned();
    if !proxy.is_empty() && !proxy.contains("://") {
        proxy = format!("{protocol}://{proxy}");
    }
    proxy
}

/// `resolveHttpProxyUrlForTarget`: the proxy URL for a target — `Err`
/// on an invalid or non-HTTP(S) proxy URL, `None` when unproxied.
///
/// # Errors
///
/// `Invalid proxy URL <json>: <reason>` and
/// [`UNSUPPORTED_PROXY_PROTOCOL_MESSAGE`] `Got <scheme>`.
pub fn resolve_http_proxy_url_for_target(
    target_url: &str,
    env: &Map<String, Value>,
) -> Result<Option<url::Url>, ProxyError> {
    let proxy = proxy_for_url(target_url, env);
    if proxy.is_empty() {
        return Ok(None);
    }
    let proxy_url = url::Url::parse(&proxy).map_err(|error| ProxyError {
        message: format!(
            "Invalid proxy URL {}: {error}",
            crate::json::to_string(&proxy).unwrap_or_default()
        ),
    })?;
    match proxy_url.scheme() {
        "http" | "https" => Ok(Some(proxy_url)),
        scheme => Err(ProxyError {
            message: format!("{UNSUPPORTED_PROXY_PROTOCOL_MESSAGE} Got {scheme}:"),
        }),
    }
}

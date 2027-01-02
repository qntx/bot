// Ported from earendil-works/pi packages/ai/src/auth/resolve.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/auth/types.ts (MIT).
//! Auth data types — `auth/types.ts` port.

use secrecy::SecretString;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::models_error::{ModelsError, ModelsErrorCode};

/// `ModelAuth`: request auth for a single model request.
#[derive(Clone, Default)]
pub struct ModelAuth {
    /// `apiKey`.
    pub api_key: Option<SecretString>,
    /// `headers`.
    pub headers: Option<Map<String, Value>>,
    /// `baseUrl`.
    pub base_url: Option<String>,
}

impl std::fmt::Debug for ModelAuth {
    /// `apiKey`/header values are secrets — print names only.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelAuth")
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field(
                "headers",
                &self.headers.as_ref().map(|h| h.keys().collect::<Vec<_>>()),
            )
            .field("base_url", &self.base_url)
            .finish()
    }
}

/// `ApiKeyCredential`: `{type: "api_key", key?, env?}`. `key` is a
/// [`SecretString`] — `Debug` redacts it; plaintext serialization
/// happens only at the store boundary.
#[derive(Clone)]
pub struct ApiKeyCredential {
    /// The stored key — a literal, `$ENV`/`${ENV}` template, or a
    /// `!command` (unresolved until `resolve_config_value` runs).
    pub key: Option<SecretString>,
    /// Provider-scoped environment/config values.
    pub env: Option<Map<String, Value>>,
}

impl PartialEq for ApiKeyCredential {
    fn eq(&self, other: &Self) -> bool {
        use secrecy::ExposeSecret;
        self.key.as_ref().map(ExposeSecret::expose_secret)
            == other.key.as_ref().map(ExposeSecret::expose_secret)
            && self.env == other.env
    }
}

impl std::fmt::Debug for ApiKeyCredential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApiKeyCredential")
            .field("key", &self.key.as_ref().map(|_| "<redacted>"))
            .field("env", &self.env)
            .finish()
    }
}

/// `OAuthCredential`: `{type: "oauth", access, refresh, expires, ...}`
/// with arbitrary extra fields preserved (upstream `[key: string]:
/// unknown`). Secrets are redacted in `Debug`.
#[derive(Clone)]
pub struct OAuthCredential {
    /// Bearer token for the current window.
    pub access: SecretString,
    /// Token exchanged for new credentials.
    pub refresh: SecretString,
    /// Absolute expiry timestamp (epoch ms, JS `number`).
    pub expires: f64,
    /// Extra provider-specific fields (`[key]: unknown`).
    pub extra: Map<String, Value>,
    /// JSON object key order at the storage boundary. Empty uses upstream's
    /// usual `type`, `access`, `refresh`, `expires`, extras order.
    pub key_order: Vec<String>,
}

impl PartialEq for OAuthCredential {
    fn eq(&self, other: &Self) -> bool {
        use secrecy::ExposeSecret;
        self.access.expose_secret() == other.access.expose_secret()
            && self.refresh.expose_secret() == other.refresh.expose_secret()
            && self.expires == other.expires
            && self.extra == other.extra
    }
}

impl std::fmt::Debug for OAuthCredential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OAuthCredential")
            .field("access", &"<redacted>")
            .field("refresh", &"<redacted>")
            .field("expires", &self.expires)
            .finish_non_exhaustive()
    }
}

/// The result of reserving a single-use refresh grant under the writer lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrantReservation {
    /// This operation owns the attempt.
    Acquired,
    /// A previous dispatch has no confirmed outcome. Do not replay it.
    Pending,
}

/// `Credential`: one type-tagged credential per provider — the
/// auth.json shape.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Credential {
    /// `{type: "api_key"}`.
    ApiKey(ApiKeyCredential),
    /// `{type: "oauth"}`.
    OAuth(OAuthCredential),
}

impl Credential {
    /// The `"type"` tag.
    #[must_use]
    pub const fn type_tag(&self) -> &'static str {
        match self {
            Self::ApiKey(_) => "api_key",
            Self::OAuth(_) => "oauth",
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the finite, integral, safe-range checks above make these casts exact"
)]
fn expires_value(expires: f64) -> Value {
    if expires.is_finite() && expires.fract() == 0.0 && expires.abs() <= 9_007_199_254_740_991.0 {
        if expires >= 0.0 {
            Value::from(expires as u64)
        } else {
            Value::from(expires as i64)
        }
    } else {
        Value::from(expires)
    }
}

/// Serialize as the auth.json object; secrets are written in
/// plaintext (this impl exists for the store boundary only).
impl Serialize for Credential {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use secrecy::ExposeSecret;
        match self {
            Self::ApiKey(c) => {
                let mut map = Map::new();
                map.insert(String::from("type"), Value::from("api_key"));
                if let Some(key) = &c.key {
                    map.insert(
                        String::from("key"),
                        Value::from(key.expose_secret().to_owned()),
                    );
                }
                if let Some(env) = &c.env {
                    map.insert(String::from("env"), Value::Object(env.clone()));
                }
                map.serialize(serializer)
            }
            Self::OAuth(c) => {
                let mut values = Map::new();
                values.insert(String::from("type"), Value::from("oauth"));
                values.insert(
                    String::from("access"),
                    Value::from(c.access.expose_secret().to_owned()),
                );
                values.insert(
                    String::from("refresh"),
                    Value::from(c.refresh.expose_secret().to_owned()),
                );
                values.insert(String::from("expires"), expires_value(c.expires));
                values.extend(
                    c.extra
                        .iter()
                        .filter(|(key, _)| {
                            !matches!(key.as_str(), "type" | "access" | "refresh" | "expires")
                        })
                        .map(|(key, value)| (key.clone(), value.clone())),
                );
                if c.key_order.is_empty() {
                    return values.serialize(serializer);
                }
                let ordered = c
                    .key_order
                    .iter()
                    .filter_map(|key| values.shift_remove(key).map(|value| (key.clone(), value)))
                    .collect::<Vec<_>>();
                let mut map = Map::new();
                map.extend(ordered);
                map.extend(values);
                map.serialize(serializer)
            }
        }
    }
}

impl<'de> Deserialize<'de> for Credential {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use secrecy::SecretString as S;
        let value = Map::deserialize(deserializer)?;
        let key_order = value.keys().cloned().collect::<Vec<_>>();
        match value.get("type").and_then(Value::as_str) {
            Some("api_key") => Ok(Self::ApiKey(ApiKeyCredential {
                key: value
                    .get("key")
                    .and_then(Value::as_str)
                    .map(|k| S::from(k.to_owned())),
                env: value.get("env").and_then(|e| e.as_object().cloned()),
            })),
            Some("oauth") => {
                let mut extra = value;
                extra.shift_remove("type");
                let access = extra
                    .shift_remove("access")
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .map(S::from);
                let refresh = extra
                    .shift_remove("refresh")
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .map(S::from);
                let expires = extra.shift_remove("expires").and_then(|v| v.as_f64());
                match (access, refresh, expires) {
                    (Some(access), Some(refresh), Some(expires)) => {
                        Ok(Self::OAuth(OAuthCredential {
                            access,
                            refresh,
                            expires,
                            extra,
                            key_order,
                        }))
                    }
                    _ => Err(serde::de::Error::custom(
                        "invalid oauth credential: access/refresh/expires required",
                    )),
                }
            }
            _ => Err(serde::de::Error::custom(
                "invalid credential: type must be api_key or oauth",
            )),
        }
    }
}

/// `CredentialInfo`: non-secret metadata for account enumeration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CredentialInfo {
    /// The provider id the credential is stored under.
    pub provider_id: String,
    /// `"api_key"` | `"oauth"`.
    pub type_: &'static str,
}

/// `AuthResult`: resolved request auth.
#[derive(Clone)]
pub struct AuthResult {
    /// The resolved request auth.
    pub auth: ModelAuth,
    /// Provider-scoped env resolved from credentials/ambient context.
    pub env: Option<Map<String, Value>>,
    /// Human-readable label: `"ANTHROPIC_API_KEY"`, `"OAuth"`,
    /// `"stored credential"`.
    pub source: Option<String>,
}

impl std::fmt::Debug for AuthResult {
    /// Provider env values can carry host paths and credentials — print
    /// names only, as `ModelAuth` already does for header values.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuthResult")
            .field("auth", &self.auth)
            .field(
                "env",
                &self.env.as_ref().map(|env| env.keys().collect::<Vec<_>>()),
            )
            .field("source", &self.source)
            .finish()
    }
}

/// `AuthError`: auth-path failures wrap storage/resolution errors in
/// `ModelsError` codes like upstream (`"auth"`, `"oauth"`).
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum AuthError {
    /// Store or resolution failure.
    #[error("{0}")]
    Models(#[from] ModelsError),
    /// IO failure in the file store.
    #[error("auth storage io failed: {0}")]
    Io(#[from] std::io::Error),
    /// auth.json failed validation.
    #[error("invalid auth.json: {0}")]
    InvalidData(String),
}

impl AuthError {
    /// Wrap as upstream `resolve.ts` does.
    #[must_use]
    pub fn models(code: ModelsErrorCode, message: impl Into<String>) -> Self {
        Self::Models(ModelsError::new(code, message.into()))
    }
}

/// Option shown in an [`AuthPromptKind::Select`] prompt.
#[cfg(feature = "runtime")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthSelectOption {
    /// Option identifier returned by [`AuthInteraction::prompt`].
    pub id: String,
    /// Human-readable option label.
    pub label: String,
    /// Optional extra detail for the option.
    pub description: Option<String>,
}

/// Variant payload of an [`AuthPrompt`].
#[cfg(feature = "runtime")]
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AuthPromptKind {
    /// Plain text input prompt.
    Text {
        /// Prompt message.
        message: String,
        /// Optional placeholder text.
        placeholder: Option<String>,
    },
    /// Hidden secret input prompt.
    Secret {
        /// Prompt message.
        message: String,
        /// Optional placeholder text.
        placeholder: Option<String>,
    },
    /// Single-choice selection prompt.
    Select {
        /// Prompt message.
        message: String,
        /// Available options.
        options: Vec<AuthSelectOption>,
    },
    /// Manual redirect URL or authorization code prompt.
    ManualCode {
        /// Prompt message.
        message: String,
        /// Optional placeholder text.
        placeholder: Option<String>,
    },
}

/// Prompt shown to the user during login.
#[cfg(feature = "runtime")]
#[derive(Clone, Debug)]
pub struct AuthPrompt {
    /// Prompt kind and text.
    pub kind: AuthPromptKind,
    /// Optional per-prompt cancellation signal when an out-of-band callback wins.
    pub signal: Option<tokio_util::sync::CancellationToken>,
}

/// Informational link attached to an [`AuthEvent::Info`] event.
#[cfg(feature = "runtime")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthInfoLink {
    /// Destination URL.
    pub url: String,
    /// Optional link label.
    pub label: Option<String>,
}

/// Non-interactive progress or instruction event emitted during login.
#[cfg(feature = "runtime")]
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum AuthEvent {
    /// Informational notice with optional links.
    Info {
        /// Message text.
        message: String,
        /// Attached links.
        links: Vec<AuthInfoLink>,
    },
    /// Browser authorization URL to visit or open.
    AuthUrl {
        /// Authorization URL.
        url: String,
        /// Optional instructions.
        instructions: Option<String>,
    },
    /// RFC 8628 device authorization code to enter in a browser.
    DeviceCode {
        /// User verification code.
        user_code: String,
        /// Verification URI.
        verification_uri: String,
        /// Whether clients may offer opening the browser on confirmation.
        open_browser_on_confirm: bool,
        /// Whether clients may offer copying `user_code` on confirmation.
        copy_code_on_confirm: bool,
        /// Suggested polling interval in seconds.
        interval_seconds: Option<f64>,
        /// Device code expiry in seconds.
        expires_in_seconds: Option<f64>,
    },
    /// Progress update message.
    Progress {
        /// Status text.
        message: String,
    },
}

/// Interactive callbacks driving API-key and OAuth login flows.
#[cfg(feature = "runtime")]
pub trait AuthInteraction: Send + Sync {
    /// Cancellation token for the entire login operation.
    fn signal(&self) -> tokio_util::sync::CancellationToken;

    /// Request input from the user.
    fn prompt(
        &self,
        prompt: AuthPrompt,
    ) -> crate::provider::BoxFuture<'_, Result<String, ModelsError>>;

    /// Deliver a progress, URL, info, or device-code notification.
    fn notify(&self, event: AuthEvent);
}

/// Lazy provider for the stable installation device UUID used by `OpenAI` sign-in.
#[cfg(feature = "runtime")]
pub type DeviceIdProvider = std::sync::Arc<dyn Fn() -> Result<String, String> + Send + Sync>;

/// Caller-supplied context passed to `Models::login`.
#[cfg(feature = "runtime")]
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct LoginOptions {
    /// Lazy device UUID provider called only by flows that need it.
    pub get_device_id: Option<DeviceIdProvider>,
    /// Application name hint sent during login (defaults to `"ovo"`).
    pub agent_name: Option<String>,
}

#[cfg(feature = "runtime")]
impl std::fmt::Debug for LoginOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoginOptions")
            .field("has_device_id_provider", &self.get_device_id.is_some())
            .field("agent_name", &self.agent_name)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
#[expect(clippy::panic, reason = "test assertions fail by panicking")]
mod tests {
    use secrecy::ExposeSecret;

    use super::*;

    #[test]
    fn oauth_serializes_in_the_parsed_key_order() {
        let decoded: Credential = crate::json::from_str(
            r#"{"type":"oauth","refresh":"r","access":"a","expires":1700000000000,"future":1}"#,
        )
        .unwrap();
        assert_eq!(
            crate::json::to_string(&decoded).unwrap(),
            r#"{"type":"oauth","refresh":"r","access":"a","expires":1700000000000,"future":1}"#
        );

        let constructed = Credential::OAuth(OAuthCredential {
            access: SecretString::from("a".to_owned()),
            refresh: SecretString::from("r".to_owned()),
            expires: 1_700_000_000_000.0,
            extra: Map::new(),
            key_order: Vec::new(),
        });
        assert_eq!(
            crate::json::to_string(&constructed).unwrap(),
            r#"{"type":"oauth","access":"a","refresh":"r","expires":1700000000000}"#
        );
    }

    #[test]
    fn credential_api_key_round_trips_auth_json_shape() {
        let mut env = Map::new();
        env.insert(String::from("TOKEN"), Value::from("env-value"));
        let credential = Credential::ApiKey(ApiKeyCredential {
            key: Some(SecretString::from("secret".to_owned())),
            env: Some(env),
        });

        let text = crate::json::to_string(&credential).unwrap();
        assert_eq!(
            text,
            r#"{"type":"api_key","key":"secret","env":{"TOKEN":"env-value"}}"#
        );
        let decoded: Credential = crate::json::from_str(&text).unwrap();
        assert_eq!(decoded, credential);
        let Credential::ApiKey(mut api_key) = decoded else {
            panic!("expected api key credential");
        };
        assert_eq!(
            api_key.key.as_ref().map(ExposeSecret::expose_secret),
            Some("secret")
        );
        api_key.key = Some("different".into());
        assert_ne!(Credential::ApiKey(api_key), credential);
    }
}

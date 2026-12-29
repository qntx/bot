//! Auth data types — `auth/types.ts` port.

use secrecy::SecretString;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::models_error::{Dispatch, ModelsError, ModelsErrorCode};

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
        self.key.as_ref().map(|k| k.expose_secret().to_owned())
            == other.key.as_ref().map(|k| k.expose_secret().to_owned())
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

/// What a transaction did with the current single-use grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrantChange {
    /// A local credential edit, including a login.
    Edit,
    /// The store reserved the grant for a provider exchange.
    Exchange,
}

impl GrantChange {
    /// Only undo this transaction's own reservation, and only when the
    /// transport established that the exchange was never sent.
    #[must_use]
    pub fn release_on_failure(self, cause: &AuthError) -> bool {
        matches!((self, cause), (Self::Exchange, AuthError::Models(error)) if error.dispatch == Dispatch::NotSent)
    }

    /// Only a committed exchange or an actual grant replacement resolves
    /// uncertainty. Access, expiry and opaque metadata do not identify a grant.
    #[must_use]
    pub fn preserves_reservation(self, current: Option<&Credential>, next: &Credential) -> bool {
        use secrecy::ExposeSecret as _;
        matches!((self, current, next),
            (Self::Edit, Some(Credential::OAuth(old)), Credential::OAuth(new))
                if old.refresh.expose_secret() == new.refresh.expose_secret())
    }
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
    if expires.fract() == 0.0 && expires.abs() <= 9_007_199_254_740_991.0 {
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
                if !c.expires.is_finite() {
                    return Err(serde::ser::Error::custom("invalid OAuth expiry"));
                }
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
#[derive(Clone, Debug)]
pub struct AuthResult {
    /// The resolved request auth.
    pub auth: ModelAuth,
    /// Provider-scoped env resolved from credentials/ambient context.
    pub env: Option<Map<String, Value>>,
    /// Human-readable label: `"ANTHROPIC_API_KEY"`, `"OAuth"`,
    /// `"stored credential"`.
    pub source: Option<String>,
}

/// `AuthError`: auth-path failures wrap storage/resolution errors in
/// `ModelsError` codes like upstream (`"auth"`, `"oauth"`).
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum AuthError {
    /// Store or resolution failure.
    #[error("{0}")]
    Models(#[from] ModelsError),
    /// A prior exchange may have consumed this generation. Only a new login
    /// can recover it when the provider has no status lookup.
    #[error("OAuth refresh outcome unknown; sign in again")]
    RefreshPending,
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
        let Credential::ApiKey(api_key) = decoded else {
            panic!("expected api key credential");
        };
        assert_eq!(
            api_key.key.as_ref().map(ExposeSecret::expose_secret),
            Some("secret")
        );
    }
}

//! Credentials belong to one response, never to the shared client pool.

use std::cell::RefCell;
use std::sync::Arc;

use base64::Engine as _;
use percent_encoding::percent_decode_str;
use reqwest::header::HeaderMap;
use url::Url;

use super::{canonical_secret_values, push_header_value_variants, replace_secrets};

tokio::task_local! {
    // Adapters consume the HTTP response before publishing their terminal
    // event. Keep the credentials alive for the producer, not its consumer.
    static STREAM: RefCell<Credentials>;
}

pub(crate) fn scope<F: Future>(work: F) -> impl Future<Output = F::Output> {
    STREAM.scope(RefCell::default(), work)
}

/// Outside an HTTP producer (e.g. a manually driven channel), there is no
/// request to redact. Forwarders receive already sanitized items.
pub(crate) fn current() -> Credentials {
    STREAM
        .try_with(|slot| slot.borrow().clone())
        .unwrap_or_default()
}

#[derive(Clone, Default)]
pub(crate) struct Credentials(pub(super) Arc<[String]>);

impl Credentials {
    pub(crate) fn capture(headers: &HeaderMap, proxy: Option<&Url>) -> Self {
        let mut secrets = Vec::new();
        for name in [
            "authorization",
            "proxy-authorization",
            "api-key",
            "x-api-key",
            "x-goog-api-key",
            "cf-aig-authorization",
            "x-amz-security-token",
        ] {
            if let Some(value) = headers.get(name) {
                push_header_value_variants(
                    &String::from_utf8_lossy(value.as_bytes()),
                    &mut secrets,
                );
            }
        }
        if let Some(url) = proxy.filter(|u| !u.username().is_empty() || u.password().is_some()) {
            // reqwest's proxy matcher percent-decodes both components before
            // Basic encoding. A literal '+' in userinfo is not a space.
            let user = percent_decode_str(url.username()).decode_utf8_lossy();
            let raw = url.password().unwrap_or_default();
            let password = percent_decode_str(raw).decode_utf8_lossy();
            let token =
                base64::engine::general_purpose::STANDARD.encode(format!("{user}:{password}"));
            secrets.extend([raw.to_owned(), password.into_owned(), token]);
        }
        // A fallback or response hook may issue another request in this
        // producer before the previous failure is published.
        let prior = current();
        let credentials =
            Self(canonical_secret_values(secrets.iter().chain(prior.0.iter())).into());
        // A direct HttpClient call has no producer; its error response still
        // carries the same redactor through body decoding.
        STREAM
            .try_with(|slot| slot.replace(credentials.clone()))
            .ok();
        credentials
    }

    pub(crate) fn redact(&self, text: String) -> String {
        if self.0.is_empty() {
            text
        } else {
            replace_secrets(text, &self.0)
        }
    }
}

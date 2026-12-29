//! URL forms that are safe to store or print.

/// Project an HTTP endpoint without userinfo, query or fragment. Return
/// `None` when the endpoint cannot be safely separated into components.
#[must_use]
pub fn public_endpoint(raw: &str) -> Option<String> {
    let mut url = url::Url::parse(raw).ok()?;
    if !matches!(url.scheme(), "http" | "https") {
        return None;
    }
    if url.username().is_empty()
        && url.password().is_none()
        && url.query().is_none()
        && url.fragment().is_none()
    {
        // Keep clean catalog values byte-for-byte, including a bare origin.
        return Some(raw.to_owned());
    }
    url.set_query(None);
    url.set_fragment(None);
    url.set_username("").ok()?;
    url.set_password(None).ok()?;
    Some(url.into())
}

#[cfg(feature = "http")]
pub(crate) fn redact_url_for_diagnostics(raw: &str) -> String {
    if let Some(endpoint) = public_endpoint(raw) {
        return endpoint;
    }
    if raw.contains('@') {
        return String::from("[redacted URL]");
    }
    let end = raw.find(['?', '#']).unwrap_or(raw.len());
    raw[..end].to_owned()
}

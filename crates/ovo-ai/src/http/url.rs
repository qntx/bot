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

/// RFC 3986 unreserved-byte percent-encoding (`[A-Za-z0-9-._~]`, uppercase hex).
pub(crate) fn rfc3986_encode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(byte));
        } else {
            out.push('%');
            out.push(hex_digit(byte >> 4));
            out.push(hex_digit(byte & 0xF));
        }
    }
    out
}

const fn hex_digit(nibble: u8) -> char {
    if nibble < 10 {
        (b'0' + nibble) as char
    } else {
        (b'A' + (nibble - 10)) as char
    }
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

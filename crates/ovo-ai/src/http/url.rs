//! URL forms that are safe to store or print.

/// Remove URL components commonly used for credentials before a target is
/// written to debug output, a stored diagnostic or a public model description.
/// The transport URL itself is never rewritten here.
#[must_use]
pub fn redact_url_for_diagnostics(raw: &str) -> String {
    if let Ok(mut url) = url::Url::parse(raw)
        && url.host_str().is_some()
    {
        url.set_query(None);
        url.set_fragment(None);
        let _username_result = url.set_username("");
        let _password_result = url.set_password(None);
        return url.to_string();
    }
    if raw.contains('@') {
        return String::from("[redacted URL]");
    }
    let end = raw.find(['?', '#']).unwrap_or(raw.len());
    raw[..end].to_owned()
}

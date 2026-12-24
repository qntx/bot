//! Seatbelt wrapper for local commands and their descendants.

use std::ffi::OsString;
use std::path::Path;

use tokio::process::Command;

use super::{ExecError, SandboxPolicy};

pub(super) async fn command(policy: &SandboxPolicy, program: &Path) -> Result<Command, ExecError> {
    let mut profile = String::from(
        r#"(version 1)
(allow default)
(deny file-write*)
(allow file-write* (literal "/dev/null"))
(allow file-write-data (subpath "/dev/fd") (literal "/dev/stdout") (literal "/dev/stderr"))
"#,
    );
    if !policy.allow_network {
        profile.push_str("(deny network*)\n");
    }
    let mut parameters = Vec::new();
    for (index, root) in policy.writable_roots.iter().enumerate() {
        let canonical = tokio::fs::canonicalize(root)
            .await
            .map_err(|_| ExecError::SandboxUnavailable)?;
        if canonical.parent().is_none()
            || canonical.as_os_str() != root.as_os_str()
            || !tokio::fs::metadata(root)
                .await
                .is_ok_and(|info| info.is_dir())
        {
            return Err(ExecError::SandboxUnavailable);
        }
        // Keep paths out of SBPL and preserve the native argument bytes.
        let name = format!("ROOT_{index}");
        profile.push_str("(allow file-write* (subpath (param \"");
        profile.push_str(&name);
        profile.push_str("\")))\n");
        let mut argument = OsString::from(format!("-D{name}="));
        argument.push(root);
        parameters.push(argument);
    }
    let mut wrapper = Command::new("/usr/bin/sandbox-exec");
    wrapper
        .arg("-p")
        .arg(profile)
        .args(parameters)
        .arg("--")
        .arg(program);
    Ok(wrapper)
}

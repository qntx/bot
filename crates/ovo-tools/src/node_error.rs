//! Node/libuv-flavoured filesystem error text.

use std::io;

/// Node's errno name for an OS error, resolved through rustix's portable
/// errno constants rather than host-specific numeric literals.
pub(crate) fn errno_name(error: &io::Error) -> &'static str {
    let Some(raw) = error.raw_os_error() else {
        return errno_name_for_kind(error.kind());
    };
    #[cfg(unix)]
    {
        use rustix::io::Errno;
        let pairs = [
            (Errno::PERM, "EPERM"),
            (Errno::NOENT, "ENOENT"),
            (Errno::ACCESS, "EACCES"),
            (Errno::EXIST, "EEXIST"),
            (Errno::NOTDIR, "ENOTDIR"),
            (Errno::ISDIR, "EISDIR"),
            (Errno::INVAL, "EINVAL"),
            (Errno::NOSPC, "ENOSPC"),
            (Errno::ROFS, "EROFS"),
            (Errno::NAMETOOLONG, "ENAMETOOLONG"),
            (Errno::LOOP, "ELOOP"),
            (Errno::MFILE, "EMFILE"),
            (Errno::NFILE, "ENFILE"),
            (Errno::BUSY, "EBUSY"),
            (Errno::TXTBSY, "ETXTBSY"),
            (Errno::XDEV, "EXDEV"),
            (Errno::NOTEMPTY, "ENOTEMPTY"),
            (Errno::AGAIN, "EAGAIN"),
            (Errno::NOEXEC, "ENOEXEC"),
            (Errno::SPIPE, "ESPIPE"),
        ];
        for (errno, name) in pairs {
            if errno.raw_os_error() == raw {
                return name;
            }
        }
    }
    #[cfg(not(unix))]
    {
        // rustix has no Windows backend. This kind-based fallback is
        // documented as unverified against libuv's Windows errno table.
        let _ = raw;
    }
    errno_name_for_kind(error.kind())
}

const fn errno_name_for_kind(kind: io::ErrorKind) -> &'static str {
    match kind {
        io::ErrorKind::NotFound => "ENOENT",
        io::ErrorKind::PermissionDenied => "EACCES",
        io::ErrorKind::AlreadyExists => "EEXIST",
        io::ErrorKind::IsADirectory => "EISDIR",
        io::ErrorKind::NotADirectory => "ENOTDIR",
        // Unknown host errnos have no libuv name-table entry in this port;
        // EIO preserves Node's generic filesystem error shape.
        _ => "EIO",
    }
}

fn uv_description(code: &str) -> &'static str {
    match code {
        "EPERM" => "operation not permitted",
        "ENOENT" => "no such file or directory",
        "EACCES" => "permission denied",
        "EEXIST" => "file already exists",
        "ENOTDIR" => "not a directory",
        "EISDIR" => "illegal operation on a directory",
        "EINVAL" => "invalid argument",
        "ENOSPC" => "no space left on device",
        "EROFS" => "read-only file system",
        "ENAMETOOLONG" => "name too long",
        "ELOOP" => "too many symbolic links encountered",
        "EMFILE" => "too many open files",
        "ENFILE" => "file table overflow",
        "EBUSY" => "resource busy or locked",
        "ETXTBSY" => "text file is busy",
        "EXDEV" => "cross-device link not permitted",
        "ENOTEMPTY" => "directory not empty",
        "EAGAIN" => "resource temporarily unavailable",
        "ENOEXEC" => "exec format error",
        "ESPIPE" => "invalid seek",
        _ => "input/output error",
    }
}

/// `<CODE>: <uv description>, <syscall> '<path>'`.
#[must_use]
pub fn fs_error_with_path(error: &io::Error, syscall: &str, path: &str) -> String {
    let code = errno_name(error);
    format!("{code}: {}, {syscall} '{path}'", uv_description(code))
}

/// `<CODE>: <uv description>, <syscall>`.
pub(crate) fn fs_error(error: &io::Error, syscall: &str) -> String {
    let code = errno_name(error);
    format!("{code}: {}, {syscall}", uv_description(code))
}

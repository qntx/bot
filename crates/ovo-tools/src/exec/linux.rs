//! Per-spawn Linux restrictions inherited by the command and its descendants.

use landlock::{
    ABI, AccessFs, CompatLevel, Compatible as _, PathBeneath, Ruleset, RulesetAttr as _,
    RulesetCreatedAttr as _, RulesetStatus,
};
use rustix::fs::{CWD, Mode, OFlags, ResolveFlags, openat2};
use seccompiler::{BpfProgram, SeccompAction, SeccompFilter};
use tokio::runtime::Handle;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use super::{ExecError, SandboxPolicy};

fn unavailable<T>(_: T) -> ExecError {
    ExecError::SandboxUnavailable
}

fn restrict_writes(policy: &SandboxPolicy) -> Result<(), ExecError> {
    let writes = AccessFs::from_write(ABI::V3);
    let mut rules = Ruleset::default()
        .set_compatibility(CompatLevel::HardRequirement)
        .handle_access(writes)
        .map_err(unavailable)?
        .create()
        .map_err(unavailable)?;
    for root in &policy.writable_roots {
        let canonical = root.canonicalize().map_err(unavailable)?;
        if canonical.parent().is_none() || canonical.as_os_str() != root.as_os_str() {
            return Err(ExecError::SandboxUnavailable);
        }
        let dir = openat2(
            CWD,
            root,
            OFlags::PATH | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
            ResolveFlags::NO_SYMLINKS,
        )
        .map_err(unavailable)?;
        rules = rules
            .add_rule(PathBeneath::new(dir, writes))
            .map_err(unavailable)?;
    }
    let null = openat2(
        CWD,
        "/dev/null",
        OFlags::PATH | OFlags::CLOEXEC,
        Mode::empty(),
        ResolveFlags::NO_SYMLINKS,
    )
    .map_err(unavailable)?;
    let status = rules
        .add_rule(PathBeneath::new(
            null,
            AccessFs::WriteFile | AccessFs::Truncate,
        ))
        .map_err(unavailable)?
        .restrict_self()
        .map_err(unavailable)?;
    if status.ruleset != RulesetStatus::FullyEnforced || !status.no_new_privs {
        return Err(ExecError::SandboxUnavailable);
    }
    Ok(())
}

fn restrict_syscalls(allow_network: bool) -> Result<(), ExecError> {
    let mut denied = vec![libc::SYS_ptrace, libc::SYS_process_vm_writev];
    if !allow_network {
        denied.extend([
            libc::SYS_socket,
            libc::SYS_connect,
            libc::SYS_bind,
            libc::SYS_listen,
            libc::SYS_accept,
            libc::SYS_accept4,
            libc::SYS_io_uring_setup,
            libc::SYS_io_uring_enter,
            libc::SYS_io_uring_register,
        ]);
    }
    let mut rules = std::collections::BTreeMap::new();
    for call in denied {
        rules.insert(call, vec![]);
        #[cfg(target_arch = "x86_64")]
        {
            // x32 shares the audit architecture but uses separate table
            // entries for ptrace and process_vm_writev.
            let alias = match call {
                libc::SYS_ptrace => 521,
                libc::SYS_process_vm_writev => 540,
                other => other,
            };
            rules.insert(0x4000_0000 | alias, vec![]);
        }
    }
    let filter: BpfProgram = SeccompFilter::new(
        rules,
        SeccompAction::Allow,
        SeccompAction::Errno(libc::EPERM.cast_unsigned()),
        std::env::consts::ARCH.try_into().map_err(unavailable)?,
    )
    .map_err(unavailable)?
    .try_into()
    .map_err(unavailable)?;
    seccompiler::apply_filter(&filter).map_err(unavailable)
}

pub(super) async fn spawn<T: Send + 'static>(
    policy: SandboxPolicy,
    signal: CancellationToken,
    launch: impl FnOnce() -> Result<T, ExecError> + Send + 'static,
) -> Result<T, ExecError> {
    let runtime = Handle::current();
    let (sender, receiver) = oneshot::channel();
    // These restrictions are irreversible. Never apply them to a pool thread.
    std::thread::Builder::new()
        .spawn(move || {
            let _entered = runtime.enter();
            let result = restrict_writes(&policy)
                .and_then(|()| restrict_syscalls(policy.allow_network))
                .and_then(|()| {
                    if signal.is_cancelled() || sender.is_closed() {
                        return Err(ExecError::Aborted);
                    }
                    launch()
                });
            // The armed guard kills the group if the stream went away during spawn.
            drop(sender.send(result));
        })
        .map_err(unavailable)?;
    receiver.await.map_err(unavailable)?
}

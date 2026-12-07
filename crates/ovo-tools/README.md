# ovo-tools

Built-in coding tools for the ovo agent harness: `read`, `bash`, `edit`, and
`write`, `grep`, `find`, `ls`, and `powershell`, plus the path, truncation, diff, mutation-queue, and process-output
machinery they share. `coding_tools(&ctx)` returns the original four editing/shell tools; `all_tools(&ctx)` returns every built-in tool in upstream pi order.

The process side is split in two. `Executor` is the sandbox/backend interface:
it receives an `ExecRequest` and an `ExecPolicy` (cwd, environment, timeout,
output caps, cancellation, and kill policy) and returns a stream of output and
exit events. `LocalExecutor` is the Unix-first local implementation; another
sandbox can implement the same trait without changing the tools. Shell
execution requires `bash` (or an explicit bash path). `grep` and `find` run
the real `rg` and `fd` binaries: they are looked up first in the context
binary directory and then on the environment `PATH` (`fd` also accepts
`fdfind`); ovo-tools never downloads them. Windows shell discovery and
process killing are implemented for parity but are not verified on this
host.

The tools are asynchronous but library code does not spawn detached tasks:
returned streams drive process I/O and cancellation when polled. Short
inherently blocking operations such as `access(2)` and shell lookup run on
blocking threads inside those polled futures.

## Documented deviations

- Image re-encoding/conversion is not implemented. Images that cannot be sent
  inline use pi's documented omission text rather than a resized derivative.
- `read` reads local files only; it never auto-downloads URLs or other remote
  resources.
- Rust file handles cannot reliably surface a close-only filesystem failure on
  drop, so output-spill close errors are represented by flush errors.
- Non-Unix permission checks use metadata/read-only bits as an approximation;
  real `access(2)` checks are Unix-only.
- Path resolution is POSIX-lexical on every host; it is not a complete win32
  `path.resolve` implementation.

Additional documented stop item: on Windows, `find` uses the POSIX fd path-pattern branch; upstream's Windows-only minimatch filtering for path patterns is not implemented or verified.

# ovo-harness

`ovo-harness` is the print-mode coding-agent session harness. It combines
the ovo agent loop, append-only session storage, built-in coding tools, and
model registry into one `SessionRuntime`.

The crate ports the non-interactive parts of pi's SDK session construction:
structured system-prompt updates, custom session-message conversion,
built-in tool selection and restoration, initial model selection, ordered
session persistence with back-pressure, cancellation, and automatic retries
of transient provider failures.

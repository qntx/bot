# ovo-session

Append-only JSONL session storage and projection for the ovo agent harness,
a port of pi's `session-manager.ts`.

Start an in-memory session with an absolute working directory. `Session::new`
does not create a file.

```rust
use std::sync::Arc;
use ovo_session::{NewSessionError, NewSessionOptions, Session, SystemSources};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cwd = std::env::current_dir()?;
    let options = NewSessionOptions::default();
    let session = Session::new(&cwd.to_string_lossy(), options, Arc::new(SystemSources))?;
    assert!(session.leaf_id().is_none());
    assert!(matches!(
        Session::new("relative", NewSessionOptions::default(), Arc::new(SystemSources)),
        Err(NewSessionError::RelativeCwd(_))
    ));
    Ok(())
}
```

For persistence, use `SessionStore` and keep a single writer per session file.
Do not open the same file for concurrent writes from another manager or process.

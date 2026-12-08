//! Trust decoder fuzz: arbitrary bytes must never panic trust lookup or
//! the locked update path.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ovo_config::{AgentDir, TrustStore};

fuzz_target!(|bytes: &[u8]| {
    let temp = tempfile::tempdir().unwrap();
    let agent_path = temp.path().join("agent");
    let cwd = temp.path().join("project");
    std::fs::create_dir_all(&agent_path).unwrap();
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::write(agent_path.join("trust.json"), bytes).unwrap();
    let store = TrustStore::new(&AgentDir::new(agent_path));
    let _ = store.get(&cwd);
    let _ = store.set(&cwd, Some(true));
});

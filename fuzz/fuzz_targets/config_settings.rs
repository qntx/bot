//! Settings decoder fuzz: arbitrary bytes must never panic loading,
//! typed access, unknown-key preservation, or a settings write.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ovo_config::AgentDir;
use ovo_config::settings::SettingsManager;

fuzz_target!(|bytes: &[u8]| {
    let temp = tempfile::tempdir().unwrap();
    let agent_path = temp.path().join("agent");
    let cwd = temp.path().join("project");
    std::fs::create_dir_all(&agent_path).unwrap();
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::write(agent_path.join("settings.json"), bytes).unwrap();
    let agent = AgentDir::new(agent_path);
    let mut settings = SettingsManager::load(&agent, &cwd, true);
    let _ = settings.theme();
    let _ = settings.default_provider();
    let _ = settings.default_model();
    let _ = settings.compaction_enabled();
    let _ = settings.retry_enabled();
    let _ = settings.branch_summary_settings();
    let _ = settings.set_theme("fuzz");
});

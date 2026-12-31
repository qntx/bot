//! Trust and path-trap proofs for the resource orchestration: an
//! untrusted project's files are never even read, and every kind loads
//! once trust is granted.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use ovo_harness::resources::{self, ResourceOptions};

fn write(root: &Path, rel: &str, content: &str) -> PathBuf {
    let path = root.join(rel);
    std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
    std::fs::write(&path, content).expect("write");
    path
}

fn unreadable(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o0)).expect("chmod");
}

struct Tree {
    root: tempfile::TempDir,
}

impl Tree {
    fn new() -> Self {
        Self {
            root: tempfile::tempdir().expect("tempdir"),
        }
    }

    fn path(&self) -> &Path {
        self.root.path()
    }

    fn cwd(&self) -> PathBuf {
        self.path().join("proj")
    }

    fn agent(&self) -> PathBuf {
        self.path().join("agent")
    }

    fn home(&self) -> PathBuf {
        self.path().join("home")
    }

    fn options(&self, trusted: bool) -> ResourceOptions {
        std::fs::create_dir_all(self.cwd()).expect("cwd");
        ResourceOptions::new(&self.cwd(), &self.agent(), &self.home(), trusted)
    }
}

fn skill_md(name: &str) -> String {
    format!("---\nname: {name}\ndescription: A {name} skill.\n---\nBody of {name}.\n")
}

#[test]
fn untrusted_project_context_files_are_not_read() {
    let tree = Tree::new();
    write(tree.path(), "agent/AGENTS.md", "global context");
    let project_file = write(tree.path(), "proj/AGENTS.md", "project context");
    let ancestor_file = write(tree.path(), "AGENTS.md", "ancestor context");
    unreadable(&project_file);
    unreadable(&ancestor_file);
    let resources = resources::load_resources(&tree.options(false));
    assert_eq!(resources.context_files.len(), 1);
    assert_eq!(resources.context_files[0].content, "global context");
    assert!(
        resources.warnings.is_empty(),
        "an untrusted load must not even read the files: {:?}",
        resources.warnings
    );
}

#[test]
fn trusted_project_context_files_load_in_order() {
    let tree = Tree::new();
    write(tree.path(), "agent/AGENTS.md", "global context");
    write(tree.path(), "proj/AGENTS.md", "project context");
    write(tree.path(), "AGENTS.md", "ancestor context");
    let resources = resources::load_resources(&tree.options(true));
    let contents: Vec<&str> = resources
        .context_files
        .iter()
        .map(|file| file.content.as_str())
        .collect();
    assert_eq!(
        contents,
        ["global context", "ancestor context", "project context"]
    );
}

#[test]
fn untrusted_project_system_prompt_is_not_read() {
    let tree = Tree::new();
    let file = write(tree.path(), "proj/.ovo/SYSTEM.md", "project prompt");
    unreadable(&file);
    let resources = resources::load_resources(&tree.options(false));
    assert_eq!(resources.custom_prompt, None);
    assert_eq!(resources.warnings, Vec::<String>::new());
}

#[test]
fn trusted_project_system_prompt_loads() {
    let tree = Tree::new();
    write(tree.path(), "proj/.ovo/SYSTEM.md", "project prompt");
    let resources = resources::load_resources(&tree.options(true));
    assert_eq!(resources.custom_prompt.as_deref(), Some("project prompt"));
}

#[test]
fn untrusted_project_append_system_prompt_is_not_read() {
    let tree = Tree::new();
    let file = write(tree.path(), "proj/.ovo/APPEND_SYSTEM.md", "project append");
    unreadable(&file);
    let resources = resources::load_resources(&tree.options(false));
    assert_eq!(resources.append_system_prompt, "");
    assert_eq!(resources.warnings, Vec::<String>::new());
}

#[test]
fn trusted_project_append_system_prompt_loads() {
    let tree = Tree::new();
    write(tree.path(), "proj/.ovo/APPEND_SYSTEM.md", "project append");
    let resources = resources::load_resources(&tree.options(true));
    assert_eq!(resources.append_system_prompt, "project append");
}

#[test]
fn untrusted_project_skills_are_not_discovered() {
    let tree = Tree::new();
    let file = write(
        tree.path(),
        "proj/.ovo/skills/mine/SKILL.md",
        &skill_md("mine"),
    );
    unreadable(&file);
    let resources = resources::load_resources(&tree.options(false));
    assert!(resources.skills.is_empty());
    assert!(
        resources.skill_diagnostics.is_empty(),
        "untrusted discovery must not walk the directory: {:?}",
        resources.skill_diagnostics
    );
}

#[test]
fn trusted_project_skills_load() {
    let tree = Tree::new();
    write(
        tree.path(),
        "proj/.ovo/skills/mine/SKILL.md",
        &skill_md("mine"),
    );
    let resources = resources::load_resources(&tree.options(true));
    assert_eq!(resources.skills.len(), 1);
    assert_eq!(resources.skills[0].name, "mine");
}

#[test]
fn untrusted_ancestor_agents_skills_are_not_discovered() {
    let tree = Tree::new();
    let file = write(
        tree.path(),
        "proj/.agents/skills/theirs/SKILL.md",
        &skill_md("theirs"),
    );
    unreadable(&file);
    std::fs::create_dir_all(tree.path().join("proj/sub")).expect("sub");
    let mut options = ResourceOptions::new(
        &tree.path().join("proj/sub"),
        &tree.agent(),
        &tree.home(),
        false,
    );
    let resources = resources::load_resources(&options);
    assert!(resources.skills.is_empty());
    assert!(resources.skill_diagnostics.is_empty());
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644)).expect("chmod back");
    options.trusted = true;
    let resources = resources::load_resources(&options);
    assert_eq!(
        resources.skills.len(),
        1,
        "trusted loads the ancestor skill"
    );
    assert_eq!(resources.skills[0].name, "theirs");
}

#[test]
fn untrusted_project_prompts_are_not_discovered() {
    let tree = Tree::new();
    let file = write(tree.path(), "proj/.ovo/prompts/review.md", "Review this.");
    unreadable(&file);
    let resources = resources::load_resources(&tree.options(false));
    assert!(resources.templates.is_empty());
    assert!(resources.prompt_diagnostics.is_empty());
}

#[test]
fn trusted_project_prompts_load() {
    let tree = Tree::new();
    write(tree.path(), "proj/.ovo/prompts/review.md", "Review this.");
    let resources = resources::load_resources(&tree.options(true));
    assert_eq!(resources.templates.len(), 1);
    assert_eq!(resources.templates[0].name, "review");
}

#[test]
fn untrusted_project_settings_entries_are_dropped() {
    let tree = Tree::new();
    write(
        tree.path(),
        "proj/.ovo/lib/skiller/SKILL.md",
        &skill_md("skiller"),
    );
    write(tree.path(), "proj/.ovo/tpls/note.md", "Note this.");
    let mut options = tree.options(false);
    options.project_skills = vec!["lib".to_owned()];
    options.project_prompts = vec!["tpls".to_owned()];
    let resources = resources::load_resources(&options);
    assert!(resources.skills.is_empty());
    assert!(resources.templates.is_empty());
    options.trusted = true;
    let resources = resources::load_resources(&options);
    assert_eq!(resources.skills.len(), 1);
    assert_eq!(resources.templates.len(), 1);
}

#[test]
fn explicit_cli_paths_load_regardless_of_trust() {
    let tree = Tree::new();
    write(
        tree.path(),
        "proj/.ovo/skills/mine/SKILL.md",
        &skill_md("mine"),
    );
    write(tree.path(), "proj/.ovo/prompts/review.md", "Review this.");
    let mut options = tree.options(false);
    options.skill_paths = vec![".ovo/skills/mine".to_owned()];
    options.prompt_template_paths = vec![".ovo/prompts/review.md".to_owned()];
    let resources = resources::load_resources(&options);
    assert_eq!(resources.skills.len(), 1);
    assert_eq!(resources.templates.len(), 1);
}

#[test]
fn tilde_expands_in_entries_and_cli_paths() {
    let tree = Tree::new();
    write(tree.path(), "home/mylib/tidy/SKILL.md", &skill_md("tidy"));
    write(tree.path(), "home/mytpls/plan.md", "Plan this.");
    let mut options = tree.options(true);
    options.global_skills = vec!["~/mylib".to_owned()];
    options.prompt_template_paths = vec!["~/mytpls/plan.md".to_owned()];
    let resources = resources::load_resources(&options);
    assert_eq!(resources.skills.len(), 1, "tilde in settings entries");
    assert_eq!(resources.templates.len(), 1, "tilde in CLI paths");
}

#[test]
fn worktree_context_file_shadows_the_main_repos_file() {
    let tree = Tree::new();
    // A main repo at repo/ with a nested linked worktree at repo/nested:
    // the worktree's `.git` file points at the realpath-formed gitdir and
    // the worktree's own AGENTS.md shadows the main repo's copy.
    write(tree.path(), "repo/.git/HEAD", "ref: refs/heads/main\n");
    let gitdir = tree.path().join("repo/.git/worktrees/nested");
    std::fs::create_dir_all(&gitdir).expect("gitdir");
    std::fs::write(gitdir.join("HEAD"), "ref: refs/heads/nested\n").expect("head");
    std::fs::write(gitdir.join("commondir"), "../..\n").expect("commondir");
    write(
        tree.path(),
        "repo/nested/.git",
        &format!("gitdir: {}\n", gitdir.display()),
    );
    write(tree.path(), "repo/AGENTS.md", "main repo context");
    write(tree.path(), "repo/nested/AGENTS.md", "worktree context");
    std::fs::create_dir_all(tree.path().join("repo/nested/sub")).expect("sub");
    let options = ResourceOptions::new(
        &tree.path().join("repo/nested/sub"),
        &tree.agent(),
        &tree.home(),
        true,
    );
    let resources = resources::load_resources(&options);
    let contents: Vec<&str> = resources
        .context_files
        .iter()
        .map(|file| file.content.as_str())
        .collect();
    assert!(
        contents.contains(&"worktree context"),
        "the worktree file loads: {contents:?}"
    );
    assert!(
        !contents.contains(&"main repo context"),
        "the shadowed main repo file is dropped: {contents:?}"
    );
}

#[test]
fn no_skills_keeps_explicit_paths_and_drops_discovery() {
    let tree = Tree::new();
    write(
        tree.path(),
        "proj/.ovo/skills/mine/SKILL.md",
        &skill_md("mine"),
    );
    write(tree.path(), "elsewhere/other/SKILL.md", &skill_md("other"));
    let mut options = tree.options(true);
    options.no_skills = true;
    let resources = resources::load_resources(&options);
    assert!(resources.skills.is_empty(), "discovery dropped");
    options.skill_paths = vec![
        tree.path()
            .join("elsewhere/other")
            .to_string_lossy()
            .into_owned(),
    ];
    let resources = resources::load_resources(&options);
    assert_eq!(resources.skills.len(), 1);
    assert_eq!(resources.skills[0].name, "other");
}

#[test]
fn settings_patterns_enable_and_disable() {
    let tree = Tree::new();
    write(
        tree.path(),
        "proj/.ovo/skills/alpha/SKILL.md",
        &skill_md("alpha"),
    );
    write(
        tree.path(),
        "proj/.ovo/skills/beta/SKILL.md",
        &skill_md("beta"),
    );
    let mut options = tree.options(true);
    options.project_skills = vec!["!beta".to_owned()];
    let resources = resources::load_resources(&options);
    let names: Vec<&str> = resources.skills.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["alpha"], "the exclusion drops beta: {names:?}");
}

#[test]
fn settings_patterns_are_case_sensitive_and_stars_do_not_cross_slashes() {
    // minimatch's default: case-sensitive, and `*`/`?` never cross `/`, so
    // `!ALPHA` must not exclude `alpha` and `!*sub*` must not reach the
    // skill nested one directory deeper where "sub" sits behind a separator.
    let tree = Tree::new();
    write(
        tree.path(),
        "proj/.ovo/skills/alpha/SKILL.md",
        &skill_md("alpha"),
    );
    write(
        tree.path(),
        "proj/.ovo/skills/group/sub/beta/SKILL.md",
        &skill_md("beta"),
    );
    let mut options = tree.options(true);
    options.project_skills = vec!["!ALPHA".to_owned(), "!*sub*".to_owned()];
    let resources = resources::load_resources(&options);
    let names: Vec<&str> = resources.skills.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(
        names,
        ["alpha", "beta"],
        "case-sensitive and literal-separator exclusions must keep both: {names:?}"
    );
}

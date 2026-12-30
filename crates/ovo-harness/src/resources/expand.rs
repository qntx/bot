// Ported from earendil-works/pi packages/coding-agent/src/core/agent-session.ts (MIT).
//! Print/interactive prompt expansion (agent-session.ts
//! `_expandSkillCommand` plus the `expandPromptTemplate` call order).

use std::path::PathBuf;

use ovo_ai::text::js_trim;

use crate::resources::frontmatter::strip_frontmatter;
use crate::resources::read_resource;
use crate::resources::skills::Skill;

/// The skill file re-read failure of a `/skill:` expansion.
///
/// Carries the skill's file path and the read or frontmatter error
/// message. The prompt keeps its original text; print mode writes this
/// as an extension error.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ExpansionError {
    /// The skill file that failed to read.
    pub skill_file: PathBuf,
    /// The error message.
    pub message: String,
}

pub(crate) struct SkillCommand {
    skill: Skill,
    args: String,
}

/// Snapshot the match before leaving the loader lock. The name ends at
/// the first U+0020, while the arguments are JS-trimmed.
pub(crate) fn skill_command(text: &str, skills: &[Skill]) -> Option<SkillCommand> {
    let rest = text.strip_prefix("/skill:")?;
    let (name, args) = rest.split_once(' ').unwrap_or((rest, ""));
    let skill = skills.iter().find(|skill| skill.name == name)?.clone();
    Some(SkillCommand {
        skill,
        args: js_trim(args).to_owned(),
    })
}

impl SkillCommand {
    pub(crate) async fn expand(
        self,
        text: &str,
        reads: &tokio_util::task::TaskTracker,
    ) -> (String, Option<ExpansionError>) {
        let skill_file = self.skill.file_path.clone();
        let result = reads
            .spawn_blocking(move || self.render())
            .await
            .unwrap_or_else(|_| Err("Skill reader failed".to_owned()));
        match result {
            Ok(expanded) => (expanded, None),
            Err(message) => (
                text.to_owned(),
                Some(ExpansionError {
                    skill_file,
                    message,
                }),
            ),
        }
    }

    fn render(self) -> Result<String, String> {
        let Self { skill, args } = self;
        let content = read_resource(&skill.file_path)?;
        let body = strip_frontmatter(&content).map_err(|error| error.to_string())?;
        let body = js_trim(&body);
        let block = format!(
            "<skill name=\"{}\" location=\"{}\">\nReferences are relative to {}.\n\n{body}\n</skill>",
            skill.name,
            skill.file_path.display(),
            skill.base_dir.display()
        );
        let expanded = if args.is_empty() {
            block
        } else {
            format!("{block}\n\n{args}")
        };
        Ok(expanded)
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::resources::MAX_RESOURCE_BYTES;

    fn skill(file_path: &Path) -> Skill {
        Skill::new(
            String::from("demo"),
            String::from("Demo."),
            file_path.to_path_buf(),
            PathBuf::from("/tmp"),
            false,
            crate::resources::source_info::SourceInfo::local(
                file_path,
                crate::resources::source_info::SourceScope::Temporary,
                None,
            ),
        )
    }

    async fn expand_skill_command(
        text: &str,
        skills: &[Skill],
    ) -> (String, Option<ExpansionError>) {
        skill_command(text, skills)
            .expect("skill")
            .expand(text, &tokio_util::task::TaskTracker::new())
            .await
    }

    #[tokio::test]
    async fn oversize_skill_file_is_an_expansion_error() {
        let root = tempfile::tempdir().expect("tempdir");
        let file = root.path().join("SKILL.md");
        let created = std::fs::File::create(&file).expect("create");
        created.set_len(MAX_RESOURCE_BYTES + 1).expect("set_len");
        let (text, error) = expand_skill_command("/skill:demo", &[skill(&file)]).await;
        assert_eq!(text, "/skill:demo");
        let error = error.expect("expansion error");
        assert_eq!(error.skill_file, file);
        assert!(
            error.message.contains("exceeds the 4 MiB resource limit"),
            "{}",
            error.message
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn fifo_skill_file_is_an_expansion_error_without_blocking() {
        let root = tempfile::tempdir().expect("tempdir");
        let fifo = root.path().join("fifo");
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("mkfifo");
        assert!(status.success());
        let file = root.path().join("SKILL.md");
        std::os::unix::fs::symlink(&fifo, &file).expect("symlink");
        let (text, error) = expand_skill_command("/skill:demo", &[skill(&file)]).await;
        assert_eq!(text, "/skill:demo");
        assert_eq!(
            error.expect("expansion error").message,
            "not a regular file"
        );
    }
}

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

/// `_expandSkillCommand`: `/skill:<name> args` expands to the skill block.
///
/// The name ends at the first U+0020, the args are JS-trimmed. The skill
/// file is re-read (capped at the resource size limit like every resource
/// read) and its frontmatter stripped; a read failure returns the original
/// text and the error the runtime surfaces as an extension error.
#[must_use]
pub fn expand_skill_command(text: &str, skills: &[Skill]) -> (String, Option<ExpansionError>) {
    if !text.starts_with("/skill:") {
        return (text.to_owned(), None);
    }
    let rest = &text["/skill:".len()..];
    let space_index = rest.find(' ');
    let name = space_index.map_or(rest, |index| &rest[..index]);
    let args = space_index.map_or("", |index| js_trim(&rest[index + 1..]));
    let Some(skill) = skills.iter().find(|skill| skill.name == name) else {
        return (text.to_owned(), None);
    };
    let content = match read_resource(&skill.file_path) {
        Ok(content) => content,
        Err(error) => {
            return (
                text.to_owned(),
                Some(ExpansionError {
                    skill_file: skill.file_path.clone(),
                    message: error,
                }),
            );
        }
    };
    let body = match strip_frontmatter(&content) {
        Ok(body) => js_trim(&body).to_owned(),
        Err(error) => {
            return (
                text.to_owned(),
                Some(ExpansionError {
                    skill_file: skill.file_path.clone(),
                    message: error.to_string(),
                }),
            );
        }
    };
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
    (expanded, None)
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

    #[test]
    fn oversize_skill_file_is_an_expansion_error() {
        let root = tempfile::tempdir().expect("tempdir");
        let file = root.path().join("SKILL.md");
        let created = std::fs::File::create(&file).expect("create");
        created.set_len(MAX_RESOURCE_BYTES + 1).expect("set_len");
        let (text, error) = expand_skill_command("/skill:demo", &[skill(&file)]);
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
    #[test]
    fn fifo_skill_file_is_an_expansion_error_without_blocking() {
        let root = tempfile::tempdir().expect("tempdir");
        let fifo = root.path().join("fifo");
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("mkfifo");
        assert!(status.success());
        let file = root.path().join("SKILL.md");
        std::os::unix::fs::symlink(&fifo, &file).expect("symlink");
        let (text, error) = expand_skill_command("/skill:demo", &[skill(&file)]);
        assert_eq!(text, "/skill:demo");
        assert_eq!(
            error.expect("expansion error").message,
            "not a regular file"
        );
    }
}

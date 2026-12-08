//! Print/interactive prompt expansion (agent-session.ts
//! `_expandSkillCommand` plus the `expandPromptTemplate` call order).

use std::path::PathBuf;

use ovo_ai::text::js_trim;

use crate::resources::frontmatter::strip_frontmatter;
use crate::resources::skills::{Skill, read_resource};

/// `_expandSkillCommand`: `/skill:<name> args` expands to the skill block.
///
/// The name ends at the first U+0020, the args are JS-trimmed. The skill
/// file is re-read (capped at the resource size limit like every resource
/// read) and its frontmatter stripped; a read failure returns the original
/// text and the error the runtime surfaces as an extension error.
#[must_use]
pub fn expand_skill_command(text: &str, skills: &[Skill]) -> (String, Option<(PathBuf, String)>) {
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
            return (text.to_owned(), Some((skill.file_path.clone(), error)));
        }
    };
    let body = match strip_frontmatter(&content) {
        Ok(body) => js_trim(&body).to_owned(),
        Err(error) => {
            return (
                text.to_owned(),
                Some((skill.file_path.clone(), error.to_string())),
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

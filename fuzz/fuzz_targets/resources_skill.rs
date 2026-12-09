//! Skill fuzz: arbitrary UTF-8 as a SKILL.md must never panic frontmatter
//! parsing, spec validation, or the prompt rendering.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ovo_harness::resources::frontmatter::parse_frontmatter;
use ovo_harness::resources::skills::{
    Skill, SkillReadTool, format_skills_for_prompt, validate_description, validate_name,
};

fuzz_target!(|text: &str| {
    if let Ok(parsed) = parse_frontmatter(text) {
        let name = parsed.string("name").unwrap_or_default();
        let description = parsed.string("description").unwrap_or_default();
        let _ = validate_name(name);
        let _ = validate_description(description);
        let skill = Skill::new(
            name.to_owned(),
            description.to_owned(),
            "/fuzz/SKILL.md".into(),
            "/fuzz".into(),
            parsed.is_true("disable-model-invocation"),
        );
        for tool in [SkillReadTool::Read, SkillReadTool::Bash, SkillReadTool::Indirect] {
            let _ = format_skills_for_prompt(std::slice::from_ref(&skill), tool);
        }
    }
});

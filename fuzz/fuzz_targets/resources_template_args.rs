//! Template-args fuzz: command-args splitting, substitution, and `/name`
//! expansion must never panic on arbitrary UTF-8 input split three ways.

#![no_main]

use libfuzzer_sys::fuzz_target;
use ovo_harness::resources::source_info::{SourceInfo, SourceScope};
use ovo_harness::resources::templates::{
    PromptTemplate, expand_prompt_template, parse_command_args, substitute_args,
};

fuzz_target!(|text: &str| {
    let mut parts = text.splitn(3, '\u{1f}');
    let args_string = parts.next().unwrap_or_default();
    let content = parts.next().unwrap_or_default();
    let expansion = parts.next().unwrap_or_default();
    let args = parse_command_args(args_string);
    let _ = substitute_args(content, &args);
    let file_path = std::path::PathBuf::from("fuzz.md");
    let base_dir = std::path::PathBuf::from(".");
    let templates = [PromptTemplate::new(
        String::from("fuzz"),
        String::new(),
        None,
        content.to_owned(),
        file_path.clone(),
        SourceInfo::local(&file_path, SourceScope::Temporary, Some(&base_dir)),
    )];
    let _ = expand_prompt_template(expansion, &templates);
});

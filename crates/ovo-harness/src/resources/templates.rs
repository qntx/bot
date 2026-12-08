//! `core/prompt-templates.ts` — prompt-template argument parsing,
//! substitution, and `/name` expansion.

use std::path::PathBuf;
use std::sync::LazyLock;

use ovo_ai::text::is_js_whitespace;
use regex::Regex;

/// A prompt template: a markdown file's body plus its frontmatter reads.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PromptTemplate {
    /// Basename without the final `.md`.
    pub name: String,
    /// Frontmatter `description`, else the first non-empty line sliced to
    /// 60 UTF-16 units plus `...` when longer.
    pub description: String,
    /// Frontmatter `argument-hint` when a non-empty string.
    pub argument_hint: Option<String>,
    /// The template body; placeholders substitute at expansion.
    pub content: String,
    /// The file the template loaded from.
    pub file_path: PathBuf,
}

impl PromptTemplate {
    /// A template record, as the loader reads it from a markdown file.
    #[must_use]
    pub const fn new(
        name: String,
        description: String,
        argument_hint: Option<String>,
        content: String,
        file_path: PathBuf,
    ) -> Self {
        Self {
            name,
            description,
            argument_hint,
            content,
            file_path,
        }
    }
}

/// `parseCommandArgs`: bash-style quoted argument splitting.
///
/// The upstream loop walks UTF-16 units but every special character is BMP,
/// so a `Vec<char>` walk with the same index arithmetic is equal, quote
/// rewind included.
#[must_use]
pub fn parse_command_args(args_string: &str) -> Vec<String> {
    let chars: Vec<char> = args_string.chars().collect();
    let mut args = Vec::new();
    let mut current = String::new();
    // Tracks whether a token has started, so quoted empty strings are kept.
    let mut has_token = false;
    let mut in_quote: Option<char> = None;
    let mut quote_start = 0usize;
    let mut i = 0usize;
    while let Some(&char) = chars.get(i) {
        if let Some(quote) = in_quote {
            if char == '\\' && chars.get(i + 1) == Some(&quote) {
                current.push(quote);
                i += 1;
            } else if char == quote {
                in_quote = None;
            } else {
                current.push(char);
            }
        } else if (char == '"' || char == '\'') && !has_token {
            // Quotes only open at the start of an argument, so apostrophes
            // inside words stay literal.
            in_quote = Some(char);
            quote_start = i;
            has_token = true;
        } else if is_js_whitespace(char) {
            if has_token {
                args.push(std::mem::take(&mut current));
                has_token = false;
            }
        } else {
            current.push(char);
            has_token = true;
        }
        if in_quote.is_some() && i == chars.len() - 1 {
            // Unclosed quote: keep the quote character as text and parse
            // the rest normally. The quote at `quote_start` is the open
            // quote itself.
            current = in_quote.take().unwrap_or_default().to_string();
            i = quote_start;
        }
        i += 1;
    }
    if has_token {
        args.push(current);
    }
    args
}

/// `parseInt` of a digit string, saturating: a digit string that overflows
/// `usize` is `usize::MAX`, so the JS `undefined`/empty-slice outcome is
/// kept.
fn parse_index(digits: &str) -> usize {
    digits.parse::<usize>().unwrap_or(usize::MAX)
}

static PLACEHOLDERS: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(r"\$\{([0-9]+|ARGUMENTS|@):-([^}]*)\}|\$\{@:([0-9]+)(?::([0-9]+))?\}|\$(ARGUMENTS|@|[0-9]+)")
        .ok()
});

/// `substituteArgs`: `$1`/`$@`/`$ARGUMENTS`, `${N:-default}`,
/// `${@:N[:L]}`; single pass, no recursive substitution.
#[must_use]
pub fn substitute_args(content: &str, args: &[String]) -> String {
    let all_args = args.join(" ");
    let Some(placeholders) = PLACEHOLDERS.as_ref() else {
        return content.to_owned();
    };
    placeholders
        .replace_all(content, |captures: &regex::Captures<'_>| {
            if let Some(target) = captures.get(1) {
                let default_value = captures.get(2).map_or("", |m| m.as_str());
                let value = if target.as_str() == "@" || target.as_str() == "ARGUMENTS" {
                    Some(all_args.as_str())
                } else {
                    // `$0` reads index −1 — absent, like JS `args[-1]`.
                    parse_index(target.as_str())
                        .checked_sub(1)
                        .and_then(|index| args.get(index))
                        .map(String::as_str)
                };
                // Empty is falsy in JS: the default applies to missing AND
                // empty values.
                return value
                    .filter(|value| !value.is_empty())
                    .unwrap_or(default_value)
                    .to_owned();
            }
            if let Some(start_digits) = captures.get(3) {
                // Bash convention: args start at 1, and 0 reads as 1.
                let start = parse_index(start_digits.as_str()).saturating_sub(1);
                if let Some(length_digits) = captures.get(4) {
                    let length = parse_index(length_digits.as_str());
                    let end = start.saturating_add(length).min(args.len());
                    return args
                        .get(start..end)
                        .map_or_else(String::new, |slice| slice.join(" "));
                }
                return args
                    .get(start.min(args.len())..)
                    .map_or_else(String::new, |slice| slice.join(" "));
            }
            let simple = captures.get(5).map_or("", |m| m.as_str());
            if simple == "ARGUMENTS" || simple == "@" {
                return all_args.clone();
            }
            parse_index(simple)
                .checked_sub(1)
                .and_then(|index| args.get(index))
                .cloned()
                .unwrap_or_default()
        })
        .into_owned()
}

/// `expandPromptTemplate`: `/name args` expands through the first template
/// named `name`; anything else passes through unchanged. The upstream
/// regex `/^\/([^\s]+)(?:\s+([\s\S]*))?$/` uses the JS whitespace set.
#[must_use]
pub fn expand_prompt_template(text: &str, templates: &[PromptTemplate]) -> String {
    let Some(rest) = text.strip_prefix('/') else {
        return text.to_owned();
    };
    let name_len = rest.chars().take_while(|c| !is_js_whitespace(*c)).count();
    if name_len == 0 {
        return text.to_owned();
    }
    let name: String = rest.chars().take(name_len).collect();
    let Some(after_name) = rest.get(name.len()..) else {
        return text.to_owned();
    };
    let args_string = after_name.trim_start_matches(is_js_whitespace);
    let Some(template) = templates.iter().find(|template| template.name == name) else {
        return text.to_owned();
    };
    let args = parse_command_args(args_string);
    substitute_args(&template.content, &args)
}

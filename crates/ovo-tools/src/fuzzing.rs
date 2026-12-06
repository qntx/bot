//! Thin internal wrappers exposed only for the fuzz crate.
//!
//! This module is not a supported public API surface. It exists so the fuzz
//! targets can exercise edit internals without making those internals normal
//! crate API.

use crate::edit_diff::{
    Edit, apply_edits_to_normalized_content, apply_replacements_to_original, generate_edit_diff,
    normalize_to_lf,
};

/// Apply edits exactly like the edit tool's in-memory core and also compute
/// its display diff and patch. Returns `(new_content, diff, patch)`.
///
/// This wrapper is for the fuzz crate only.
///
/// # Errors
/// Returns the edit tool's model-visible matching error when an edit does not
/// apply exactly once.
pub fn apply_edits_and_diff(
    path: &str,
    content: &str,
    edits: &[(String, String)],
) -> Result<(String, String, String), String> {
    let edits = edits
        .iter()
        .map(|(old_text, new_text)| Edit {
            old_text: old_text.clone(),
            new_text: new_text.clone(),
        })
        .collect::<Vec<_>>();
    let normalized = normalize_to_lf(content);
    let applied = apply_edits_to_normalized_content(&normalized, &edits, path)?;
    let diff = generate_edit_diff(
        path,
        &applied.base_content,
        &applied.new_content,
        &applied.replacements,
    );
    let new_content = if content == normalized {
        applied.new_content
    } else {
        apply_replacements_to_original(content, &applied.replacements)
    };
    Ok((new_content, diff.diff, diff.patch))
}

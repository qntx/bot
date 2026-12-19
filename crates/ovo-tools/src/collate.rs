//! JS default `String.prototype.localeCompare` collation.

use std::cmp::Ordering;
use std::sync::LazyLock;

/// The collator behind JS default `String.prototype.localeCompare`.
///
/// Root collation with tertiary strength and non-ignorable alternate
/// handling — what `localeCompare` performs with default arguments (no
/// locale, no options): the root locale, full tertiary strength so case and
/// variants are significant, and non-ignorable alternate handling so
/// punctuation and symbols weigh in.
///
/// Construction can only fail when the compiled ICU data cannot build the
/// collator; the fallback in that case is plain byte order. Byte order is
/// not the collation order, not even for ASCII: byte order sorts uppercase
/// before lowercase (`"B" < "a"`), while the root collation orders letters
/// alphabetically regardless of case (`"a" < "B"`).
static COLLATOR: LazyLock<Option<icu_collator::CollatorBorrowed<'static>>> = LazyLock::new(|| {
    let mut options = icu_collator::options::CollatorOptions::default();
    options.strength = Some(icu_collator::options::Strength::Tertiary);
    options.alternate_handling = Some(icu_collator::options::AlternateHandling::NonIgnorable);
    icu_collator::Collator::try_new(icu_collator::CollatorPreferences::default(), options).ok()
});

/// Compares two strings the way JS default `left.localeCompare(right)` does.
///
/// Root collation, tertiary strength, non-ignorable alternate handling.
/// Falls back to byte order when the ICU collator cannot be constructed (see
/// `COLLATOR`).
pub fn locale_compare(left: &str, right: &str) -> Ordering {
    COLLATOR
        .as_ref()
        .map_or_else(|| left.cmp(right), |collator| collator.compare(left, right))
}

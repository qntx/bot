//! Integration tests for `ovo-session`, kept in a single binary.

#![allow(
    unused_crate_dependencies,
    reason = "test binaries only use part of the dependency set"
)]
#![allow(
    clippy::panic,
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "vector replay tests fail by panicking on malformed fixed inputs"
)]
#![allow(
    clippy::indexing_slicing,
    clippy::excessive_nesting,
    clippy::tests_outside_test_module,
    clippy::clone_on_ref_ptr,
    clippy::let_underscore_must_use,
    clippy::significant_drop_tightening,
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    clippy::redundant_clone,
    clippy::map_unwrap_or,
    clippy::question_mark,
    clippy::significant_drop_in_scrutinee,
    clippy::unreadable_literal,
    clippy::use_self,
    clippy::missing_const_for_fn,
    clippy::collapsible_if,
    clippy::if_same_then_else,
    clippy::needless_continue,
    clippy::match_same_arms,
    clippy::needless_borrow,
    clippy::implicit_clone,
    clippy::unwrap_or_default,
    clippy::shadow_unrelated,
    clippy::missing_assert_message,
    clippy::unnecessary_literal_bound,
    clippy::unwrap_in_result,
    clippy::panic_in_result_fn,
    clippy::items_after_statements,
    clippy::manual_assert,
    clippy::manual_let_else,
    clippy::assigning_clones,
    clippy::redundant_closure,
    clippy::needless_pass_by_value,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::option_if_let_else,
    clippy::single_char_pattern,
    clippy::iter_not_returning_iterator,
    clippy::missing_fields_in_debug,
    trivial_casts,
    unused_qualifications,
    dead_code,
    reason = "vector replays index and orchestrate fixed-shape case tables"
)]

mod export;
mod interop;
mod manager_vectors;
mod properties;
#[cfg(unix)]
mod support;

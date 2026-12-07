//! Integration tests for `ovo-tools`, kept in a single binary.

#![allow(
    unused_crate_dependencies,
    reason = "test binaries only use part of the dependency set"
)]
#![allow(
    clippy::panic,
    clippy::expect_used,
    clippy::unwrap_used,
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
    clippy::unused_async,
    clippy::use_self,
    clippy::missing_const_for_fn,
    clippy::collapsible_if,
    clippy::if_same_then_else,
    clippy::needless_continue,
    clippy::match_same_arms,
    clippy::needless_borrow,
    clippy::new_ret_no_self,
    clippy::implicit_clone,
    clippy::unwrap_or_default,
    clippy::shadow_unrelated,
    clippy::missing_assert_message,
    clippy::unnecessary_literal_bound,
    clippy::assert_is_empty,
    clippy::branches_sharing_code,
    clippy::disallowed_methods,
    clippy::semicolon_if_nothing_returned,
    clippy::redundant_closure,
    clippy::match_wild_err_arm,
    unused_qualifications,
    clippy::cast_possible_truncation,
    clippy::option_if_let_else,
    trivial_casts,
    dead_code,
    reason = "vector replays index and orchestrate fixed-shape case tables"
)]

mod bash_vectors;
mod coding_loop;
mod edit_vectors;
mod exec;
mod find_vectors;
mod grep_vectors;
mod image_api;
mod ls_vectors;
mod powershell_vectors;
mod properties;
mod queue;
mod read_behavior;
mod read_vectors;
mod schema_vectors;
mod search_behavior;
mod search_support;
mod support;
mod truncate_vectors;
mod unicode;
mod write_vectors;

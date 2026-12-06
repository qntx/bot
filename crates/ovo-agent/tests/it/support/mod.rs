//! Shared integration-test support.

pub(crate) mod faux;
pub(crate) mod replay;

pub(crate) use ovo_testkit::support::{js_value_eq, vector, vector_cases};
pub(crate) use replay::*;

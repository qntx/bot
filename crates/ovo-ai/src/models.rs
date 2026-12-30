// Ported from earendil-works/pi packages/ai/src/models.ts (MIT).
//! `Models`/`MutableModels` — `models.ts` runtime collection.
//!
//! Holds providers, the credential store, a `ModelsStore` for
//! persisted catalogs, and the ambient env. Request paths normalize
//! the context, resolve auth ([`crate::auth`]), merge headers
//! (`mergeHeaders` → `transformHeaders`), then delegate to the owning
//! provider. Read accessors mirror upstream: `models`/`model`/`of_type`
//! chat vs `all_*` every type, `get_available*` only configured
//! providers. Registry state uses `RwLock<Vec>` — `set_provider`
//! from the UI is rare and each call clones an `Arc` under a short
//! read lock; snapshots (`arc-swap`) would only add a dep for the
//! same read pattern.

mod auth;
mod dispatch;
mod refresh;
mod registry;

pub use auth::*;
pub(crate) use dispatch::*;
pub use refresh::*;
pub use registry::*;

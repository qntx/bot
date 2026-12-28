//! Model and thinking-level selection (`agent-session.ts` model management).
//!
//! Availability is fresh where upstream caches: ovo has no
//! `ModelRuntime.getAvailableSnapshot()` cache, so every availability query
//! runs `Models::get_available(None)` — a credential added or removed
//! mid-session takes effect on the next query instead of only after a
//! restart (upstream caches its snapshot at login/refresh boundaries).
//! `checkAuth` therefore cannot report `No API key` for a model the fresh
//! availability query just returned; the error remains reachable for a
//! direct `set_model` on a model the caller obtained elsewhere.

use ovo_ai::cost::{clamp_thinking_level, get_supported_thinking_levels};
use ovo_ai::types::model::{Model, ModelThinkingLevel};
use ovo_session::NewEntry;

use super::{AgentSession, AppendSource, SessionEvent, thinking_wire};

/// Model-selection failure (Display = upstream message).
#[derive(Clone, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ModelSelectError {
    /// The provider's authentication check found no usable credential.
    #[error("No API key for {provider}/{model_id}")]
    NoAuth {
        /// Provider of the model.
        provider: String,
        /// Model id.
        model_id: String,
    },
    /// The credential lookup itself failed; the message carries no
    /// credential material.
    #[error("Authentication check failed")]
    Probe,
}

impl From<ovo_ai::models_error::ModelsError> for ModelSelectError {
    fn from(_: ovo_ai::models_error::ModelsError) -> Self {
        Self::Probe
    }
}

/// `cycleModel`'s result: the new selection.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct CycledModel {
    /// The model cycling landed on.
    pub model: Model,
    /// The effective thinking level after applying the switch.
    pub thinking_level: ModelThinkingLevel,
    /// Whether cycling walked the scoped pool.
    pub is_scoped: bool,
}

/// `modelsAreEqual` over chat models (`getModelType` is `"chat"` for the
/// chat-only surface here): provider and id.
fn same_model(left: &Model, right: &Model) -> bool {
    left.provider == right.provider && left.id == right.id
}

/// `getNextCycleIndex` (agent-session.ts L110-L118): the next pool index,
/// `None` for an empty pool or a sole current model; a missing current
/// model picks the first entry.
const fn next_cycle_index(current: Option<usize>, length: usize) -> Option<usize> {
    if length == 0 {
        return None;
    }
    // Upstream checks the missing-current case before the sole-entry one:
    // a current model outside the pool still cycles onto its first entry.
    match current {
        None => Some(0),
        Some(_) if length == 1 => None,
        Some(index) => Some((index + 1) % length),
    }
}

impl AgentSession {
    /// Models of providers with configured credentials, in registry order.
    ///
    /// # Errors
    /// Returns the credential-store failure of the availability lookup.
    pub async fn available_models(&self) -> Result<Vec<Model>, ovo_ai::models_error::ModelsError> {
        self.models.get_available(None).await
    }

    /// Thinking levels of the current model (`getAvailableThinkingLevels`):
    /// every level when no model is selected, else the supported ones.
    #[must_use]
    pub fn available_thinking_levels(&self) -> Vec<ModelThinkingLevel> {
        self.model().map_or_else(
            || {
                vec![
                    ModelThinkingLevel::Off,
                    ModelThinkingLevel::Minimal,
                    ModelThinkingLevel::Low,
                    ModelThinkingLevel::Medium,
                    ModelThinkingLevel::High,
                    ModelThinkingLevel::Xhigh,
                    ModelThinkingLevel::Max,
                ]
            },
            |model| get_supported_thinking_levels(&model),
        )
    }

    /// `_getThinkingLevelForModelSwitch` (agent-session.ts L2324-L2336):
    /// the explicit scoped level wins, then the per-model preference, the
    /// global default, and finally the current level.
    fn thinking_for_model_switch(
        &self,
        model: &Model,
        explicit: Option<ModelThinkingLevel>,
    ) -> ModelThinkingLevel {
        if let Some(level) = explicit {
            return level;
        }
        let settings = self.shared.settings();
        if let Some(level) = settings.model_thinking_level(model.provider.as_str(), &model.id) {
            return level;
        }
        settings
            .default_thinking_level()
            .unwrap_or_else(|| self.thinking_level())
    }

    /// `setThinkingLevel` without the selection lock: clamp to the model's
    /// capabilities and append plus emit only when the effective value
    /// changes.
    async fn set_thinking_level_locked(&self, level: ModelThinkingLevel) {
        let available = self.available_thinking_levels();
        let effective = if available.contains(&level) {
            level
        } else {
            self.model()
                .map_or(level, |model| clamp_thinking_level(&model, level))
        };
        if self.thinking_level() == effective {
            return;
        }
        self.agent.set_thinking_level(effective);
        if self
            .shared
            .append(
                AppendSource::Session,
                NewEntry::ThinkingLevelChange {
                    thinking_level: thinking_wire(effective).to_owned(),
                },
            )
            .await
            .is_ok()
        {
            self.shared.emit(&SessionEvent::ThinkingLevelChanged {
                level: thinking_wire(effective).to_owned(),
            });
        }
    }

    /// Install `model` as the selection: mirror it into the agent state,
    /// append the `model_change` entry even on reselection, then apply the
    /// switch thinking level. Callers hold the selection lock.
    async fn apply_model_selection(&self, model: Model, explicit: Option<ModelThinkingLevel>) {
        let thinking = self.thinking_for_model_switch(&model, explicit);
        self.agent.set_model(model.clone());
        let change = NewEntry::ModelChange {
            provider: model.provider.to_string(),
            model_id: model.id.clone(),
        };
        *self
            .shared
            .current_model
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(model);
        // `sessionManager.appendModelChange` is fire-and-forget upstream;
        // the append records any persistence failure for the next preflight.
        drop(self.shared.append(AppendSource::Session, change).await);
        self.set_thinking_level_locked(thinking).await;
    }

    /// `setModel` (agent-session.ts L2170-L2187): validate credentials, then
    /// install the model and append the change entry even when the same
    /// model is reselected. Selection changes serialize per session.
    ///
    /// # Errors
    /// Returns [`ModelSelectError::NoAuth`] when the provider has no usable
    /// credential, or [`ModelSelectError::Probe`] when the credential lookup
    /// itself failed. The session is unchanged on either failure.
    pub async fn set_model(&self, model: Model) -> Result<(), ModelSelectError> {
        let _selection = self.selection.lock().await;
        match self.models.check_auth(model.provider.as_str()).await {
            Ok(Some(_)) => {}
            Ok(None) => {
                return Err(ModelSelectError::NoAuth {
                    provider: model.provider.to_string(),
                    model_id: model.id.clone(),
                });
            }
            Err(error) => return Err(error.into()),
        }
        self.apply_model_selection(model, None).await;
        Ok(())
    }

    /// `cycleModel` (agent-session.ts L2204-L2267): cycle the nonempty scope
    /// filtered by fresh availability, otherwise every available model. A
    /// missing current model picks the first pool entry; an empty pool or
    /// the sole pool model returns `None` without mutation.
    ///
    /// # Errors
    /// Returns the credential-store failure of the availability lookup.
    pub async fn cycle_model(
        &self,
    ) -> Result<Option<CycledModel>, ovo_ai::models_error::ModelsError> {
        let _selection = self.selection.lock().await;
        let available = self.available_models().await?;
        // `_cycleScopedModel`/`_cycleAvailableModel`: the pool entry and its
        // pattern-explicit thinking level, scoped entries filtered to the
        // currently available models.
        let pool: Vec<(&Model, Option<ModelThinkingLevel>)> = if self.scoped_models.is_empty() {
            available.iter().map(|model| (model, None)).collect()
        } else {
            self.scoped_models
                .iter()
                .filter_map(|scoped| {
                    available
                        .iter()
                        .any(|model| same_model(model, &scoped.model))
                        .then_some((
                            &scoped.model,
                            scoped.thinking_level.map(ModelThinkingLevel::from),
                        ))
                })
                .collect()
        };
        let is_scoped = !self.scoped_models.is_empty();
        let current = self.model();
        let current_index = current.as_ref().and_then(|current| {
            pool.iter()
                .position(|(model, _)| same_model(model, current))
        });
        let Some(next) = next_cycle_index(current_index, pool.len()) else {
            return Ok(None);
        };
        let Some((model, explicit)) = pool.get(next).copied() else {
            return Ok(None);
        };
        self.apply_model_selection(model.clone(), explicit).await;
        Ok(Some(CycledModel {
            model: model.clone(),
            thinking_level: self.thinking_level(),
            is_scoped,
        }))
    }

    /// `setThinkingLevel` (agent-session.ts L2270-L2292): serialized with
    /// model changes, clamped to the current model, appended and emitted
    /// only when the effective level changes.
    pub async fn set_thinking_level(&self, level: ModelThinkingLevel) {
        let _selection = self.selection.lock().await;
        self.set_thinking_level_locked(level).await;
    }

    /// `cycleThinkingLevel` (agent-session.ts L2294-L2306): the next
    /// supported level, wrapping forward; `None` when the model does not
    /// reason. The returned level is the pre-clamp pool entry, exactly as
    /// upstream reports it.
    pub async fn cycle_thinking_level(&self) -> Option<ModelThinkingLevel> {
        let _selection = self.selection.lock().await;
        let model = self.model()?;
        if !model.reasoning {
            return None;
        }
        let levels = self.available_thinking_levels();
        let current = levels
            .iter()
            .position(|level| *level == self.thinking_level())
            .unwrap_or(0);
        // A reasoning model always reports at least two levels, so the
        // wrapped index is in range.
        let next = levels.get((current + 1) % levels.len()).copied()?;
        self.set_thinking_level_locked(next).await;
        Some(next)
    }

    /// `setAutoCompactionEnabled` (agent-session.ts L2809-L2811): toggle
    /// automatic compaction in the global settings; the next compaction
    /// decision reads the new value without a restart.
    ///
    /// # Errors
    /// Returns the save failure when the global settings write fails.
    pub fn set_auto_compaction_enabled(
        &self,
        enabled: bool,
    ) -> Result<(), ovo_config::settings::SettingsWriteError> {
        self.edit_settings(|settings| settings.set_compaction_enabled(enabled))
    }

    /// `setAutoRetryEnabled` (agent-session.ts L3307-L3309): toggle
    /// automatic retry in the global settings. Runtime retry decisions,
    /// including summarization retry, read the live setting.
    ///
    /// # Errors
    /// Returns the save failure when the global settings write fails.
    pub fn set_auto_retry_enabled(
        &self,
        enabled: bool,
    ) -> Result<(), ovo_config::settings::SettingsWriteError> {
        self.edit_settings(|settings| settings.set_retry_enabled(enabled))
    }

    /// Whether automatic retry is enabled (`autoRetryEnabled`).
    #[must_use]
    pub fn auto_retry_enabled(&self) -> bool {
        self.shared.settings().retry_enabled()
    }
}

/// Selection-change output shared by the RPC layer: the model in its wire
/// form (no provider headers or custom extras), mirroring the `get_state`
/// normalization.
#[must_use]
pub fn public_model(model: &Model) -> Model {
    let mut public = model.clone();
    public.headers = None;
    public.extra.clear();
    public
}

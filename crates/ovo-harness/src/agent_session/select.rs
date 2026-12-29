//! Live model selection and recovery settings (pi 1.10 `agent-session.ts`).

use ovo_ai::cost::{EXTENDED_THINKING_LEVELS, clamp_thinking_level, get_supported_thinking_levels};
use ovo_ai::types::model::{Model, ModelThinkingLevel};
use ovo_session::NewEntry;

use super::{AgentSession, AppendSource, MutableState, SessionEvent, thinking_wire};
use crate::model::same_model;
use crate::writer::WriteError;

/// Selection errors never include credential-store diagnostics.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ModelSelectError {
    /// No exact match among available models.
    #[error("Model not found: {0}/{1}")]
    NotFound(String, String),
    /// The provider has no usable credential.
    #[error("No API key for {0}/{1}")]
    NoAuth(String, String),
    /// Credential lookup failed.
    #[error("Authentication check failed")]
    Probe,
    /// The availability scan failed.
    #[error("Model availability lookup failed")]
    Availability,
    /// Cancelled before the live selection or transcript changed.
    #[error("Command cancelled")]
    Cancelled,
    /// The session could not record the selection.
    #[error(transparent)]
    Persist(#[from] WriteError),
}

/// The effective selection after a forward model cycle.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct CycledModel {
    /// Newly selected model.
    pub model: Model,
    /// Clamped thinking level.
    pub thinking_level: ModelThinkingLevel,
    /// Whether the session has a nonempty scope.
    pub is_scoped: bool,
}

impl AgentSession {
    /// Configured models in registry order. Unlike pi's cached snapshot,
    /// every call sees local credential changes since the preceding query.
    ///
    /// # Errors
    /// Returns a redacted error when the credential store cannot be read.
    pub async fn available_models(&self) -> Result<Vec<Model>, ModelSelectError> {
        self.models
            .get_available(None)
            .await
            .map_err(|_| ModelSelectError::Availability)
    }

    /// Levels supported by the current model, or all levels before selection.
    #[must_use]
    pub fn available_thinking_levels(&self) -> Vec<ModelThinkingLevel> {
        self.model().as_ref().map_or_else(
            || EXTENDED_THINKING_LEVELS.to_vec(),
            get_supported_thinking_levels,
        )
    }

    fn selection(&self) -> Result<std::sync::MutexGuard<'_, MutableState>, WriteError> {
        let state = self.shared.lock();
        if state.closing {
            return Err(WriteError::Closed);
        }
        Ok(state)
    }

    // Append sends synchronously. Serialize the live selection, writer sends
    // and event as one operation; wait for persistence only after unlocking.
    fn change_level<'a>(
        &'a self,
        state: &mut MutableState,
        requested: ModelThinkingLevel,
    ) -> impl Future<Output = Result<(), WriteError>> + use<'a> {
        let level = self
            .model()
            .map_or(requested, |model| clamp_thinking_level(&model, requested));
        let write = (self.thinking_level() != level).then(|| {
            // A startup branch read may still show the old level. This append
            // supersedes its pending restore without cancelling the prompt.
            state.thinking_restore.cancel();
            self.agent.set_thinking_level(level);
            let level = thinking_wire(level).to_owned();
            let write = self.shared.append(
                AppendSource::Session,
                NewEntry::ThinkingLevelChange {
                    thinking_level: level.clone(),
                },
            );
            state.push(
                &SessionEvent::ThinkingLevelChanged { level },
                std::iter::empty(),
            );
            write
        });
        async move {
            if let Some(write) = write {
                write.await?;
            }
            Ok(())
        }
    }

    fn change_model<'a>(
        &'a self,
        state: &mut MutableState,
        model: &Model,
        explicit: Option<ModelThinkingLevel>,
    ) -> impl Future<Output = Result<(), WriteError>> + use<'a> {
        let level = explicit
            .or_else(|| {
                let settings = self.shared.settings();
                settings
                    .model_thinking_level(model.provider.as_str(), &model.id)
                    .or_else(|| settings.default_thinking_level())
            })
            .unwrap_or_else(|| self.thinking_level());
        // A pending prompt must not enter with another provider's auth check.
        if self.model().is_some_and(|old| !same_model(&old, model)) {
            std::mem::take(&mut state.preflight_token).cancel();
        }
        self.agent.set_model(model.clone());
        let change = self.shared.append(
            AppendSource::Session,
            NewEntry::ModelChange {
                provider: model.provider.to_string(),
                model_id: model.id.clone(),
            },
        );
        let thinking = self.change_level(state, level);
        async move { change.await.map(|_| ()).and(thinking.await) }
    }

    async fn authenticated_model(
        &self,
        provider: &str,
        id: &str,
    ) -> Result<Model, ModelSelectError> {
        let model = self
            .available_models()
            .await?
            .into_iter()
            .find(|model| model.provider.as_str() == provider && model.id == id)
            .ok_or_else(|| ModelSelectError::NotFound(provider.into(), id.into()))?;
        if self
            .models
            .check_auth(provider)
            .await
            .map_err(|_| ModelSelectError::Probe)?
            .is_none()
        {
            return Err(ModelSelectError::NoAuth(provider.into(), id.into()));
        }
        Ok(model)
    }

    /// Select an exact provider/id, recording even an explicit reselection.
    /// Cancellation ends at admission: always await the dispatched write.
    ///
    /// # Errors
    /// Unknown models, cancellation and failed authentication leave the selection intact.
    /// Persistence failures are reported after applying the live change.
    pub async fn set_model(
        &self,
        provider: &str,
        id: &str,
        cancelled: impl Future,
    ) -> Result<Model, ModelSelectError> {
        let model = tokio::select! {
            biased;
            _ = cancelled => return Err(ModelSelectError::Cancelled),
            result = self.authenticated_model(provider, id) => result?,
        };
        let write = self.change_model(&mut *self.selection()?, &model, None);
        write.await?;
        Ok(model)
    }

    /// Advance through the available scope (otherwise the registry), wrapping
    /// forward. An absent current model starts at the first available entry.
    ///
    /// # Errors
    /// Reports cancellation during lookup, credential-store and persistence failures.
    pub async fn cycle_model(
        &self,
        cancelled: impl Future,
    ) -> Result<Option<CycledModel>, ModelSelectError> {
        let available = tokio::select! {
            biased;
            _ = cancelled => return Err(ModelSelectError::Cancelled),
            result = self.available_models() => result?,
        };
        let is_scoped = !self.scoped_models.is_empty();
        let pool: Vec<_> = if is_scoped {
            self.scoped_models
                .iter()
                .filter_map(|entry| {
                    available
                        .iter()
                        .find(|model| same_model(model, &entry.model))
                        .map(|model| (model, entry.thinking_level))
                })
                .collect()
        } else {
            available.iter().map(|model| (model, None)).collect()
        };
        let (selected, write) = {
            let mut state = self.selection()?;
            let current = self.model().as_ref().and_then(|current| {
                pool.iter()
                    .position(|(model, _)| same_model(model, current))
            });
            if current.is_some() && pool.len() == 1 {
                return Ok(None);
            }
            let Some(&(model, explicit)) = current
                .and_then(|i| pool.get(i + 1))
                .or_else(|| pool.first())
            else {
                return Ok(None);
            };
            let write = self.change_model(&mut state, model, explicit);
            let thinking_level = self.thinking_level();
            drop(state);
            (
                CycledModel {
                    model: model.clone(),
                    thinking_level,
                    is_scoped,
                },
                write,
            )
        };
        write.await?;
        Ok(Some(selected))
    }

    /// Clamp to supported levels and record only an effective change.
    ///
    /// # Errors
    /// Returns a transcript write failure.
    pub async fn set_thinking_level(&self, level: ModelThinkingLevel) -> Result<(), WriteError> {
        let write = self.change_level(&mut *self.selection()?, level);
        write.await
    }

    /// Advance to the next supported level, or return `None` for nonreasoning models.
    ///
    /// # Errors
    /// Returns a transcript write failure.
    pub async fn cycle_thinking_level(&self) -> Result<Option<ModelThinkingLevel>, WriteError> {
        let (level, write) = {
            let mut state = self.selection()?;
            let Some(model) = self.model().filter(|model| model.reasoning) else {
                return Ok(None);
            };
            let levels = get_supported_thinking_levels(&model);
            let current = self.thinking_level();
            let Some(&next) = levels
                .iter()
                .skip_while(|level| **level != current)
                .nth(1)
                .or_else(|| levels.first())
            else {
                return Ok(None);
            };
            let write = self.change_level(&mut state, next);
            drop(state);
            (next, write)
        };
        write.await?;
        Ok(Some(level))
    }

    /// Set automatic compaction in global settings.
    ///
    /// # Errors
    /// Reports failure to save the live edit.
    pub fn set_auto_compaction_enabled(
        &self,
        enabled: bool,
    ) -> Result<(), ovo_config::settings::SettingsWriteError> {
        self.edit_settings(|settings| settings.set_compaction_enabled(enabled))
    }

    /// Set automatic retry in global settings, including summary retries.
    ///
    /// # Errors
    /// Reports failure to save the live edit.
    pub fn set_auto_retry_enabled(
        &self,
        enabled: bool,
    ) -> Result<(), ovo_config::settings::SettingsWriteError> {
        self.edit_settings(|settings| settings.set_retry_enabled(enabled))
    }

    /// Whether automatic retries are enabled in effective settings.
    #[must_use]
    pub fn auto_retry_enabled(&self) -> bool {
        self.shared.settings().retry_enabled()
    }
}

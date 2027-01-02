//! Typed host startup failures.

/// Why starting a host session failed. `Display` is the exact operator-facing
/// text the command line prints.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum HostError {
    /// Reading the project-trust store failed.
    #[error("{0}")]
    Trust(#[from] ovo_config::trust::TrustError),
    /// The requested session cannot be selected.
    #[error("{0}")]
    SessionSelection(String),
    /// A persisted session's stored working directory is gone.
    #[error("{0}")]
    MissingSessionCwd(#[from] ovo_session::MissingSessionCwd),
    /// Creating a session failed.
    #[error("{0}")]
    SessionCreate(#[from] ovo_session::CreateError),
    /// Opening a session failed.
    #[error("{0}")]
    SessionOpen(#[from] ovo_session::OpenError),
    /// Forking a session failed.
    #[error("{0}")]
    SessionFork(#[from] ovo_session::ForkError),
    /// Creating an in-memory session failed.
    #[error("{0}")]
    SessionNew(#[from] ovo_session::NewSessionError),
    /// A session CLI flag was invalid or conflicted with another flag.
    #[error("{0}")]
    SessionFlag(String),
    /// A provider constraint has no model pattern.
    #[error("--provider requires --model (for example: --provider {provider} --model <pattern>)")]
    ProviderRequiresModel {
        /// Provider constraint text.
        provider: String,
    },
    /// An inline API key has no model pattern.
    #[error(
        "--api-key requires a model to be specified via --model, --provider/--model, or --models"
    )]
    ApiKeyRequiresModel,
    /// The tool selection is invalid.
    #[error("--tools: {0}")]
    ToolList(#[from] ovo_harness::tools::ToolListError),
    /// A proxy environment value is not valid Unicode. The variable name is
    /// fixed and safe; the value is never included.
    #[error("proxy environment variable {variable} is not valid Unicode")]
    InvalidProxyEnvironment {
        /// The offending proxy variable.
        variable: String,
    },
    /// Building the model registry failed.
    #[error("{0}")]
    ModelRegistry(#[from] ovo_ai::models_error::ModelsError),
    /// Resolving the model failed.
    #[error("{0}")]
    Model(#[from] ovo_harness::model::ModelError),
    /// A host provider registration failed.
    #[error("{0}")]
    ProviderRegistration(String),
    /// Constructing the agent session failed. The string carries the full
    /// operator-facing source chain where one exists.
    #[error("{0}")]
    CreateSession(String),
    /// Resolving pending CLI extension flags failed.
    #[error("{}", format_flag_errors(.0))]
    ExtensionFlags(Vec<ovo_ext::FlagError>),
    /// The harness runtime failed outside the session factory.
    #[error("{0}")]
    Runtime(#[from] ovo_harness::RuntimeError),
}

fn format_flag_errors(errors: &[ovo_ext::FlagError]) -> String {
    errors
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n")
}

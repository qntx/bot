//! Per-call Bedrock credentials and signing of final HTTP attempts.

use std::time::SystemTime;

use aws_config::default_provider::credentials::DefaultCredentialsChain;
use aws_config::meta::region::ProvideRegion;
use aws_config::profile::{ProfileFileCredentialsProvider, ProfileFileRegionProvider};
use aws_config::provider_config::ProviderConfig;
use aws_credential_types::Credentials;
use aws_credential_types::provider::ProvideCredentials;
use aws_sigv4::http_request::{
    PayloadChecksumKind, SignableBody, SignableRequest, SigningSettings, sign,
};
use aws_sigv4::sign::v4;
use aws_smithy_runtime_api::client::http::SharedHttpClient;
use secrecy::{ExposeSecret, SecretString};
use serde_json::{Map, Value};

use super::env::{Env, env_get, env_value};
use super::redact::CredentialRedactor;
use crate::options::StreamOptions;
use crate::provider::BoxFuture;

/// An injected signing-key source. A named profile is authoritative: it
/// must not fall through to another identity if it fails.
pub trait AwsCredentialChain: Send + Sync {
    /// Resolve the selected shared profile's region without defaulting to
    /// a different profile, environment variable or metadata service.
    fn profile_region<'a>(&'a self, profile: &'a str) -> BoxFuture<'a, Option<String>>;

    /// Resolve fresh credentials for one Bedrock call. Never expose SDK
    /// diagnostics (they can contain service responses and profile data).
    fn credentials<'a>(
        &'a self,
        profile: Option<&'a str>,
        region: &'a str,
    ) -> BoxFuture<'a, Result<Credentials, AwsCredentialError>>;
}

/// The selected AWS identity was unavailable or rejected.
#[derive(Clone, Copy, Debug, thiserror::Error)]
#[error("Could not load credentials from any providers")]
pub struct AwsCredentialError;

/// Grants the AWS SDK access to process environment, shared AWS files,
/// SSO, STS, container and instance metadata. Never installed implicitly.
pub struct SdkAwsCredentialChain {
    client: SharedHttpClient,
}

impl std::fmt::Debug for SdkAwsCredentialChain {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SdkAwsCredentialChain")
            .finish_non_exhaustive()
    }
}

impl SdkAwsCredentialChain {
    /// Use the host's Smithy client for all credential-service requests.
    #[must_use]
    pub const fn new(client: SharedHttpClient) -> Self {
        Self { client }
    }
}

impl AwsCredentialChain for SdkAwsCredentialChain {
    fn profile_region<'a>(&'a self, profile: &'a str) -> BoxFuture<'a, Option<String>> {
        Box::pin(async move {
            let provider = ProfileFileRegionProvider::builder()
                .profile_name(profile)
                .build();
            provider
                .region()
                .await
                .map(|region| region.as_ref().to_owned())
        })
    }

    fn credentials<'a>(
        &'a self,
        profile: Option<&'a str>,
        region: &'a str,
    ) -> BoxFuture<'a, Result<Credentials, AwsCredentialError>> {
        Box::pin(async move {
            let region = aws_config::Region::new(region.to_owned());
            let config = ProviderConfig::default()
                .with_region(Some(region.clone()))
                .with_http_client(self.client.clone());
            let result = if let Some(name) = profile {
                ProfileFileCredentialsProvider::builder()
                    .configure(&config)
                    .profile_name(name)
                    .build()
                    .provide_credentials()
                    .await
            } else {
                DefaultCredentialsChain::builder()
                    .configure(config)
                    .region(region)
                    .build()
                    .await
                    .provide_credentials()
                    .await
            };
            result.map_err(|_| AwsCredentialError)
        })
    }
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum AuthError {
    #[error("Invalid Bedrock endpoint or region")]
    Endpoint,
    #[error(transparent)]
    Unresolved(#[from] AwsCredentialError),
    #[error("AWS credential lookup timed out")]
    Timeout,
    #[error("Could not sign Bedrock request")]
    Signing,
}

// Snapshot the ambient selection once. An explicit profile overrides static
// keys, but only an ambient profile delegates the region to the SDK in pi.
pub(crate) struct Profiles<'a> {
    explicit: Option<&'a str>,
    ambient: Option<String>,
}

impl<'a> Profiles<'a> {
    pub(crate) fn new(base: &'a StreamOptions, profile: Option<&'a str>, env: &dyn Env) -> Self {
        let scoped = base
            .env
            .as_ref()
            .and_then(|vars| vars.get("AWS_PROFILE"))
            .and_then(Value::as_str);
        Self {
            explicit: profile.into_iter().chain(scoped).find(|p| !p.is_empty()),
            ambient: env_get(env, "AWS_PROFILE"),
        }
    }

    fn selected(&self) -> Option<&str> {
        self.explicit.or(self.ambient.as_deref())
    }
}

pub(crate) enum AuthChoice {
    Bearer(SecretString),
    SkipAuth,
    SigV4,
}

pub(crate) enum ResolvedEndpoint {
    Bearer { base: String, token: SecretString },
    SkipAuth { base: String, region: String },
    SigV4 { base: String, region: String },
}

pub(crate) enum Auth {
    Bearer(SecretString),
    SigV4 {
        credentials: Credentials,
        region: String,
    },
}

impl Auth {
    pub(crate) fn select(
        base: &StreamOptions,
        bearer: Option<&SecretString>,
        ambient: &dyn Env,
    ) -> AuthChoice {
        let scoped = base.env.as_ref();
        let get = |name| env_value(name, scoped, ambient);
        if get("AWS_BEDROCK_SKIP_AUTH").as_deref() == Some("1") {
            return AuthChoice::SkipAuth;
        }
        if let Some(token) = bearer
            .into_iter()
            .chain(base.api_key.as_ref())
            .find(|value| !value.expose_secret().is_empty())
            .cloned()
            .or_else(|| get("AWS_BEARER_TOKEN_BEDROCK").map(SecretString::from))
        {
            return AuthChoice::Bearer(token);
        }
        AuthChoice::SigV4
    }

    pub(crate) fn skip_auth(region: String) -> Self {
        Self::SigV4 {
            credentials: Credentials::new(
                "dummy-access-key",
                "dummy-secret-key",
                None,
                None,
                "skip-auth",
            ),
            region,
        }
    }

    pub(crate) async fn resolve_sigv4(
        base: &StreamOptions,
        profiles: &Profiles<'_>,
        ambient: &dyn Env,
        chain: Option<&dyn AwsCredentialChain>,
        region: String,
    ) -> Result<Self, AuthError> {
        let scoped = base.env.as_ref();
        let get = |name| env_value(name, scoped, ambient);
        if profiles.explicit.is_none()
            && let (Some(id), Some(secret)) =
                (get("AWS_ACCESS_KEY_ID"), get("AWS_SECRET_ACCESS_KEY"))
        {
            return Ok(Self::SigV4 {
                credentials: Credentials::new(
                    id,
                    secret,
                    get("AWS_SESSION_TOKEN"),
                    None,
                    "environment",
                ),
                region,
            });
        }
        let chain = chain.ok_or(AwsCredentialError)?;
        let credentials = tokio::time::timeout(
            std::time::Duration::from_secs(15),
            chain.credentials(profiles.selected(), &region),
        )
        .await
        .map_err(|_| AuthError::Timeout)??;
        Ok(Self::SigV4 {
            credentials,
            region,
        })
    }

    pub(crate) fn bind(&self, redactor: &mut CredentialRedactor) {
        match self {
            Self::Bearer(token) => redactor
                .extend_headers([("authorization", format!("Bearer {}", token.expose_secret()))]),
            Self::SigV4 {
                credentials: keys, ..
            } => {
                redactor.extend_sigv4(keys.access_key_id());
                redactor.extend_confidential_headers([
                    ("secret", keys.secret_access_key()),
                    ("session", keys.session_token().unwrap_or_default()),
                ]);
            }
        }
    }

    pub(crate) fn authorize(
        &self,
        url: &str,
        body: &[u8],
        headers: &mut Map<String, Value>,
        time: SystemTime,
        redactor: &mut CredentialRedactor,
    ) -> Result<(), AuthError> {
        let (keys, region) = match self {
            Self::Bearer(token) => {
                let value = format!("Bearer {}", token.expose_secret());
                headers.insert("authorization".into(), Value::from(value));
                return Ok(());
            }
            Self::SigV4 {
                credentials,
                region,
            } => (credentials, region.as_str()),
        };
        let identity = keys.clone().into();
        let mut settings = SigningSettings::default();
        settings.payload_checksum_kind = PayloadChecksumKind::XAmzSha256;
        // Smithy excludes hop-by-hop, proxy and browser-controlled headers.
        settings.excluded_headers = Some(
            headers
                .keys()
                .map(|key| key.to_ascii_lowercase())
                .filter(|key| {
                    key.starts_with("proxy-")
                        || key.starts_with("sec-")
                        || matches!(
                            key.as_str(),
                            "cache-control"
                                | "connection"
                                | "expect"
                                | "from"
                                | "keep-alive"
                                | "max-forwards"
                                | "pragma"
                                | "referer"
                                | "te"
                                | "trailer"
                                | "transfer-encoding"
                                | "upgrade"
                                | "user-agent"
                                | "x-amzn-trace-id"
                        )
                })
                .map(Into::into)
                .collect(),
        );
        let params = v4::SigningParams::builder()
            .identity(&identity)
            .region(region)
            .name("bedrock")
            .time(time)
            .settings(settings)
            .build()
            .map_err(|_| AuthError::Signing)?
            .into();
        let request = SignableRequest::new(
            "POST",
            url,
            headers
                .iter()
                .filter_map(|(k, v)| v.as_str().map(|v| (k.as_str(), v))),
            SignableBody::Bytes(body),
        )
        .map_err(|_| AuthError::Signing)?;
        let (instructions, signature) = sign(request, &params)
            .map_err(|_| AuthError::Signing)?
            .into_parts();
        // Signatures can be echoed separately, even on a later attempt.
        redactor.extend_sigv4(&signature);
        for (name, value) in instructions.headers() {
            if name.eq_ignore_ascii_case("authorization") {
                redactor.extend_sigv4(value);
            }
            headers.insert(name.to_owned(), Value::from(value));
        }
        Ok(())
    }
}

pub(crate) struct Endpoint;

fn region_label(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn standard_region(host: &str) -> Option<&str> {
    let (service, suffix) = host.split_once('.')?;
    if !matches!(service, "bedrock-runtime" | "bedrock-runtime-fips") {
        return None;
    }
    suffix
        .strip_suffix(".amazonaws.com")
        .or_else(|| suffix.strip_suffix(".amazonaws.com.cn"))
        .filter(|region| region_label(region))
}

fn arn_region(id: &str) -> Option<&str> {
    let mut parts = id.split(':');
    let ["arn", partition, "bedrock", region] =
        [parts.next()?, parts.next()?, parts.next()?, parts.next()?]
    else {
        return None;
    };
    parts.next()?;
    (region_label(region)
        && (partition == "aws" || partition.strip_prefix("aws-").is_some_and(region_label)))
    .then_some(region)
}

fn dns_suffix(region: &str) -> &'static str {
    for (prefix, suffix) in [
        ("cn-", "amazonaws.com.cn"),
        ("us-iso-", "c2s.ic.gov"),
        ("us-isob-", "sc2s.sgov.gov"),
        ("eu-isoe-", "cloud.adc-e.uk"),
        ("us-isof-", "csp.hci.ic.gov"),
        ("eusc-", "amazonaws.eu"),
    ] {
        if region.starts_with(prefix) {
            return suffix;
        }
    }
    "amazonaws.com"
}

impl Endpoint {
    pub(crate) async fn resolve(
        model: &crate::types::model::Model,
        configured: Option<&str>,
        profiles: &Profiles<'_>,
        chain: Option<&dyn AwsCredentialChain>,
        choice: AuthChoice,
    ) -> Result<ResolvedEndpoint, AuthError> {
        let endpoint = url::Url::parse(&model.base_url).map_err(|_| AuthError::Endpoint)?;
        if !matches!(endpoint.scheme(), "http" | "https")
            || endpoint.query().is_some()
            || endpoint.fragment().is_some()
            || endpoint.password().is_some()
            || !endpoint.username().is_empty()
        {
            return Err(AuthError::Endpoint);
        }
        let standard = standard_region(endpoint.host_str().ok_or(AuthError::Endpoint)?);
        let derive = standard.is_some() && (configured.is_some() || profiles.ambient.is_some());
        if !derive && let AuthChoice::Bearer(token) = choice {
            return Ok(ResolvedEndpoint::Bearer {
                base: endpoint.as_str().trim_end_matches('/').to_owned(),
                token,
            });
        }
        let region = if let Some(region) = arn_region(&model.id).or(configured) {
            region.to_owned()
        } else if let Some(ambient) = profiles.ambient.as_deref() {
            let chain = chain.ok_or(AuthError::Endpoint)?;
            tokio::time::timeout(
                std::time::Duration::from_secs(15),
                chain.profile_region(profiles.explicit.unwrap_or(ambient)),
            )
            .await
            .map_err(|_| AuthError::Timeout)?
            .ok_or(AuthError::Endpoint)?
        } else {
            standard.unwrap_or("us-east-1").to_owned()
        };
        if !region_label(&region) {
            return Err(AuthError::Endpoint);
        }
        let base = if derive {
            format!("https://bedrock-runtime.{region}.{}", dns_suffix(&region))
        } else {
            endpoint.as_str().trim_end_matches('/').to_owned()
        };
        Ok(match choice {
            AuthChoice::Bearer(token) => ResolvedEndpoint::Bearer { base, token },
            AuthChoice::SkipAuth => ResolvedEndpoint::SkipAuth { base, region },
            AuthChoice::SigV4 => ResolvedEndpoint::SigV4 { base, region },
        })
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::panic_in_result_fn,
        reason = "assertions compare results while ? propagates fixture and I/O errors"
    )]

    use std::time::{Duration, UNIX_EPOCH};

    #[cfg(feature = "host")]
    use serde_json::json;

    use super::*;
    use crate::auth::MapEnv;

    struct WestProfile;

    impl AwsCredentialChain for WestProfile {
        fn profile_region<'a>(&'a self, profile: &'a str) -> BoxFuture<'a, Option<String>> {
            Box::pin(async move { (profile == "west").then(|| "eu-west-1".to_owned()) })
        }

        fn credentials<'a>(
            &'a self,
            _: Option<&'a str>,
            _: &'a str,
        ) -> BoxFuture<'a, Result<Credentials, AwsCredentialError>> {
            Box::pin(async { Err(AwsCredentialError) })
        }
    }

    /// parity: AI-API-BEDROCK
    #[tokio::test]
    async fn bedrock_endpoints() -> Result<(), Box<dyn std::error::Error>> {
        let vectors = ovo_testkit::support::vector("vectors/ai/bedrock-stream.json");
        let mut model: crate::types::model::Model =
            serde_json::from_value(vectors.get("model").ok_or("model")?.clone())?;
        let base = StreamOptions::default();
        let ambient = Profiles::new(&base, None, &MapEnv::default());
        model.base_url = "https://bedrock-runtime-fips.cn-north-1.amazonaws.com.cn/prefix/".into();
        let ResolvedEndpoint::SigV4 {
            base: pinned_base,
            region: pinned_region,
        } = Endpoint::resolve(&model, None, &ambient, None, AuthChoice::SigV4).await?
        else {
            return Err("expected SigV4".into());
        };
        assert_eq!(pinned_region, "cn-north-1");
        assert_eq!(pinned_base, model.base_url.trim_end_matches('/'));
        let profile = MapEnv::new([("AWS_PROFILE".into(), "ambient".into())]);
        let selected = Profiles::new(&base, None, &profile);
        for choice in [AuthChoice::SigV4, AuthChoice::Bearer("tok".into())] {
            assert!(
                matches!(
                    Endpoint::resolve(&model, None, &selected, None, choice).await,
                    Err(AuthError::Endpoint)
                ),
                "never guess a profile's region for standard endpoints"
            );
        }
        let west = Profiles::new(&base, Some("west"), &profile);
        let ResolvedEndpoint::SigV4 {
            base: resolved_base,
            region: resolved_region,
        } = Endpoint::resolve(&model, None, &west, Some(&WestProfile), AuthChoice::SigV4).await?
        else {
            return Err("expected SigV4".into());
        };
        assert_eq!(
            resolved_base,
            "https://bedrock-runtime.eu-west-1.amazonaws.com"
        );
        assert_eq!(resolved_region, "eu-west-1");
        let ResolvedEndpoint::SigV4 {
            base: choice_base, ..
        } = Endpoint::resolve(
            &model,
            Some("cn-northwest-1"),
            &selected,
            None,
            AuthChoice::SigV4,
        )
        .await?
        else {
            return Err("expected SigV4".into());
        };
        assert_eq!(
            choice_base,
            "https://bedrock-runtime.cn-northwest-1.amazonaws.com.cn"
        );
        model.id = "arn:aws-us-gov:bedrock:us-gov-west-1:123:inference-profile/name".into();
        model.base_url = "https://vpce.private.test/gateway".into();
        let ResolvedEndpoint::SigV4 {
            base: custom_base,
            region: custom_region,
        } = Endpoint::resolve(
            &model,
            Some("us-west-1"),
            &selected,
            None,
            AuthChoice::SigV4,
        )
        .await?
        else {
            return Err("expected SigV4".into());
        };
        assert_eq!(custom_base, model.base_url);
        assert_eq!(custom_region, "us-gov-west-1");

        model.id = "anthropic.claude-sonnet".into();
        assert!(
            matches!(
                Endpoint::resolve(&model, None, &selected, None, AuthChoice::SigV4).await,
                Err(AuthError::Endpoint)
            ),
            "custom SigV4 still requires profile region"
        );
        let ResolvedEndpoint::Bearer {
            base: bearer_base, ..
        } = Endpoint::resolve(
            &model,
            None,
            &selected,
            None,
            AuthChoice::Bearer("tok".into()),
        )
        .await?
        else {
            return Err("expected Bearer".into());
        };
        assert_eq!(bearer_base, model.base_url);
        model.base_url = "https://vpce.private.test/gateway?bad=1".into();
        assert!(matches!(
            Endpoint::resolve(
                &model,
                None,
                &selected,
                None,
                AuthChoice::Bearer("tok".into()),
            )
            .await,
            Err(AuthError::Endpoint)
        ));
        Ok(())
    }

    /// parity: AI-API-BEDROCK
    #[test]
    fn bedrock_signed_echoes_across_attempts() -> Result<(), Box<dyn std::error::Error>> {
        let auth = Auth::SigV4 {
            credentials: Credentials::new("probe-id", "probe-secret", None, None, "test"),
            region: "eu-west-2".into(),
        };
        let mut redactor = CredentialRedactor::unconfigured();
        auth.bind(&mut redactor);
        let mut echoes = Vec::new();
        for seconds in [1_700_000_000, 1_700_000_001] {
            let mut headers = Map::new();
            auth.authorize(
                "https://example.test/model/probe/converse-stream",
                b"{}",
                &mut headers,
                UNIX_EPOCH + Duration::from_secs(seconds),
                &mut redactor,
            )?;
            let header = headers
                .get("authorization")
                .and_then(Value::as_str)
                .ok_or("authorization")?;
            let (_, signature) = header.rsplit_once("Signature=").ok_or("signature")?;
            echoes.push(format!("denied {header} {signature} probe-id"));
        }
        assert!(
            echoes.first() != echoes.last(),
            "attempts must be signed separately"
        );
        for echo in &echoes {
            let mut display = echo.clone();
            redactor.redact_field(&mut display);
            assert!(
                display == "denied <redacted> <redacted> <redacted>",
                "only the signed forms should be withheld"
            );
        }
        // A separate credential inside the signed scope still fails closed.
        redactor.extend_headers([("x-api-key", "eu-west-2")]);
        for mut echo in echoes {
            redactor.redact_field(&mut echo);
            assert!(
                echo == "<redacted>",
                "independent overlap must withhold the field"
            );
        }
        Ok(())
    }

    #[cfg(feature = "host")]
    #[tokio::test]
    async fn bedrock_fixed_time_smithy_signatures() -> Result<(), Box<dyn std::error::Error>> {
        use std::process::Stdio;

        use tokio::io::AsyncWriteExt;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        if !root.join("node_modules/@earendil-works/pi-ai").exists() {
            assert!(
                std::env::var_os("OVO_REQUIRE_NODE").is_none(),
                "install pinned pi for live Smithy comparison"
            );
            return Ok(());
        }
        let time = Duration::from_secs(1_700_000_000);
        let mut cases = Vec::new();
        for i in 0..4 {
            let id = format!("marker-id-{i}");
            let secret = format!("marker-signing-{i}");
            let token = (i % 2 == 1).then(|| format!("marker+session/{i}="));
            let auth = Auth::SigV4 {
                credentials: Credentials::new(&id, &secret, token.clone(), None, "test"),
                region: "eu-west-2".into(),
            };
            let url = format!(
                "https://example.test:9443/private/model/arn%3Aaws%2Ftest%20{i}/converse-stream"
            );
            let region = "eu-west-2";
            let body = crate::json::to_string(&json!({"index":i,"messages":["\u{2603}"]}))?;
            let headers = Map::from_iter([
                ("content-type".into(), Value::from("application/json")),
                ("user-agent".into(), Value::from("ovo")),
                ("x-probe".into(), Value::from("a  b")),
                ("cache-control".into(), Value::from("no-cache")),
            ]);
            let credentials =
                json!({"accessKeyId":id,"secretAccessKey":secret,"sessionToken":token});
            let mut expected = headers.clone();
            auth.authorize(
                &url,
                body.as_bytes(),
                &mut expected,
                UNIX_EPOCH + time,
                &mut CredentialRedactor::unconfigured(),
            )?;
            cases.push(json!({"credentials":credentials,
                "url":url,"region":region,"body":body,"headers":headers,"time":time.as_millis(),"expected":expected}));
        }
        cases.extend(captured_strict_attempts().await?);
        let mut child = tokio::process::Command::new("node")
            .current_dir(root)
            .arg("scripts/parity/verify-bedrock-signing.ts")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;
        let input = crate::json::to_string(&Value::Array(cases))?;
        let status = tokio::time::timeout(Duration::from_secs(15), async {
            let mut pipe = child
                .stdin
                .take()
                .ok_or_else(|| std::io::Error::other("missing verifier pipe"))?;
            pipe.write_all(input.as_bytes()).await?;
            drop(pipe);
            child.wait().await
        })
        .await??;
        assert!(status.success(), "pinned Smithy signing comparison failed");
        Ok(())
    }

    #[cfg(feature = "host")]
    async fn captured_strict_attempts() -> Result<Vec<Value>, Box<dyn std::error::Error>> {
        use std::sync::Arc;

        use wiremock::{Mock, MockServer, ResponseTemplate};

        use crate::api::bedrock_converse_stream::{BedrockConverseStreamApi, BedrockOptions};
        use crate::http::client::HttpClient;
        use crate::transcript::normalize_context;
        use crate::types::model::Model;
        let case = ovo_testkit::support::vector_cases("vectors/ai/bedrock-request.json")
            .into_iter()
            .find(|c| c.get("name").and_then(Value::as_str) == Some("tools-strict-auto"))
            .ok_or("strict case")?;
        let server = MockServer::start().await;
        Mock::given(wiremock::matchers::method("POST"))
            .respond_with(ResponseTemplate::new(400).set_body_json(
                json!({"__type":"ValidationException","message":"Too many strict tools (21)"}),
            ))
            .mount(&server)
            .await;
        let mut model: Model = serde_json::from_value(case.get("model").ok_or("model")?.clone())?;
        model.base_url = format!("{}/private", server.uri());
        let context = serde_json::from_value(case.get("context").ok_or("context")?.clone())?;
        let id = format!("marker-{}", server.address().port());
        let secret = format!("{id}-signing");
        let api = BedrockConverseStreamApi::new(
            Arc::new(HttpClient::default()),
            Arc::new(MapEnv::new([
                ("AWS_ACCESS_KEY_ID".into(), id.clone()),
                ("AWS_SECRET_ACCESS_KEY".into(), secret.clone()),
            ])),
        );
        let mut options = BedrockOptions::default();
        options.base.on_payload = Some(Arc::new(|payload, _| {
            let mut next = payload.clone();
            Box::pin(async move {
                *next
                    .pointer_mut("/inferenceConfig/maxTokens")
                    .expect("strict fixture maxTokens") = json!(137);
                Ok(Some(next))
            })
        }));
        api.stream_with(&model, normalize_context(&context), options)
            .result()
            .await;
        let requests = server.received_requests().await.ok_or("capture")?;
        assert_eq!(requests.len(), 2);
        let mut cases = Vec::new();
        for (index, request) in requests.into_iter().enumerate() {
            let body = String::from_utf8(request.body)?;
            let parsed: Value = serde_json::from_str(&body)?;
            assert_eq!(
                parsed.pointer("/inferenceConfig/maxTokens"),
                Some(&json!(137))
            );
            assert_eq!(
                parsed.pointer("/toolConfig/tools/0/toolSpec/strict") == Some(&Value::Bool(true)),
                index == 0
            );
            let expected = request
                .headers
                .iter()
                .map(|(name, value)| Ok((name.as_str().to_owned(), Value::from(value.to_str()?))))
                .collect::<Result<Map<_, _>, reqwest::header::ToStrError>>()?;
            cases.push(json!({"credentials":{"accessKeyId":id,"secretAccessKey":secret,"sessionToken":null},
                "url":format!("{}{}",server.uri(),request.url.path()),"region":"us-east-1","body":body,"headers":{"content-type":expected.get("content-type")},"time":expected.get("x-amz-date"),"expected":expected}));
        }
        Ok(cases)
    }
}

// Ported from earendil-works/pi packages/ai/src/auth/oauth/pkce.ts (MIT).
//! PKCE (RFC 7636) verifier/challenge and cryptographic random token helpers.

use aws_lc_rs::digest::{SHA256, digest};
use aws_lc_rs::rand::{SecureRandom as _, SystemRandom};
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;

use crate::models_error::{ModelsError, ModelsErrorCode};

/// Generated PKCE S256 verifier and challenge pair.
#[derive(Clone)]
pub struct Pkce {
    /// Secret verifier submitted during token exchange.
    pub verifier: String,
    /// Public S256 challenge sent in the authorization URL.
    pub challenge: String,
}

impl std::fmt::Debug for Pkce {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pkce")
            .field("verifier", &"<redacted>")
            .field("challenge", &self.challenge)
            .finish()
    }
}

/// Generate a 32-byte random PKCE verifier and its SHA-256 base64url challenge.
///
/// # Errors
/// Returns `ModelsErrorCode::Oauth` if the system CSPRNG fails.
pub fn generate_pkce() -> Result<Pkce, ModelsError> {
    let verifier = random_base64url(32)?;
    let hash = digest(&SHA256, verifier.as_bytes());
    let challenge = URL_SAFE_NO_PAD.encode(hash.as_ref());
    Ok(Pkce {
        verifier,
        challenge,
    })
}

/// Generate `len` random bytes encoded as base64url without padding.
///
/// # Errors
/// Returns `ModelsErrorCode::Oauth` if the system CSPRNG fails.
pub fn random_base64url(len: usize) -> Result<String, ModelsError> {
    let bytes = random_bytes(len)?;
    Ok(URL_SAFE_NO_PAD.encode(bytes))
}

/// Generate `len` random bytes encoded as lowercase hexadecimal.
///
/// # Errors
/// Returns `ModelsErrorCode::Oauth` if the system CSPRNG fails.
pub fn random_hex(len: usize) -> Result<String, ModelsError> {
    let bytes = random_bytes(len)?;
    let mut out = String::with_capacity(len.saturating_mul(2));
    for byte in bytes {
        use std::fmt::Write as _;
        if write!(out, "{byte:02x}").is_err() {
            break;
        }
    }
    Ok(out)
}

fn random_bytes(len: usize) -> Result<Vec<u8>, ModelsError> {
    let rng = SystemRandom::new();
    let mut buf = vec![0_u8; len];
    rng.fill(&mut buf)
        .map_err(|_| ModelsError::new(ModelsErrorCode::Oauth, "Random generation failed"))?;
    Ok(buf)
}

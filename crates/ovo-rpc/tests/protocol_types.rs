//! Byte-drift, determinism, and safety checks for generated RPC protocol types.

#![expect(
    clippy::tests_outside_test_module,
    reason = "integration test binary for protocol type generation"
)]

use std::env;
use std::fs;

use ovo_rpc::{ProtocolExportError, render_protocol_types, render_types};
use specta::{Type, Types};

const PROTOCOL_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../packages/ovo/src/protocol.gen.ts"
);

/// parity: SDK-PROTOCOL-TYPES
#[test]
fn protocol_types_are_current() {
    let generated = render_protocol_types().expect("protocol type export failed");
    let repeated = render_protocol_types().expect("repeated protocol type export failed");
    assert_eq!(
        generated, repeated,
        "protocol type export must be deterministic"
    );

    for forbidden in [
        "export type SessionEvent =",
        "export type Credential =",
        "export type OAuthCredential =",
        "export type ModelAuth =",
        "SecretString",
    ] {
        assert!(
            !generated.contains(forbidden),
            "protocol.gen.ts must never export {forbidden}"
        );
    }

    for required in [
        "export type RpcCommand =",
        "export type RpcResponse =",
        "export type RpcExtensionUiRequest =",
        "export type RpcExtensionUiResponse =",
        "export type RpcSessionState =",
        "export type RpcSlashCommand =",
        "export type RpcTreeNode =",
        "export type JsonSessionEvent =",
    ] {
        assert!(
            generated.contains(required),
            "protocol.gen.ts is missing {required}"
        );
    }

    if env::var("OVO_UPDATE_BINDINGS").is_ok_and(|value| value == "1") {
        fs::write(PROTOCOL_PATH, &generated).expect("failed to write protocol.gen.ts");
        return;
    }

    let committed = fs::read_to_string(PROTOCOL_PATH).expect(
        "packages/ovo/src/protocol.gen.ts is missing; regenerate with OVO_UPDATE_BINDINGS=1 cargo test -p ovo-rpc --all-features --test protocol_types",
    );
    assert_eq!(
        generated, committed,
        "packages/ovo/src/protocol.gen.ts is stale; regenerate with OVO_UPDATE_BINDINGS=1 cargo test -p ovo-rpc --all-features --test protocol_types"
    );
}

mod first {
    use specta::Type;

    #[derive(Type)]
    #[allow(dead_code, reason = "compile-time test fixture")]
    pub(crate) struct DuplicateName {
        pub(crate) a: u32,
    }
}

mod second {
    use specta::Type;

    #[derive(Type)]
    #[allow(dead_code, reason = "compile-time test fixture")]
    pub(crate) struct DuplicateName {
        pub(crate) b: String,
    }
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde serialize_with requires a reference"
)]
fn custom_ser<S: serde::Serializer>(_: &u32, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_u32(0)
}

#[derive(serde::Serialize, Type)]
struct UnmappedSerde {
    #[serde(serialize_with = "custom_ser")]
    #[allow(dead_code, reason = "compile-time test fixture")]
    value: u32,
}

#[test]
fn rejects_duplicate_type_names_and_unmapped_serde() {
    let dup_types = Types::default()
        .register::<first::DuplicateName>()
        .register::<second::DuplicateName>();
    assert!(
        matches!(
            render_types(&dup_types),
            Err(ProtocolExportError::DuplicateTypeName(_))
        ),
        "duplicate exported type names must fail"
    );

    let bad_serde = Types::default().register::<UnmappedSerde>();
    assert!(
        matches!(
            render_types(&bad_serde),
            Err(ProtocolExportError::Export(_))
        ),
        "unmapped serde attribute must fail"
    );
}

use ovo_testkit::support::{js_value_eq, vector_cases};
/// parity: AI-SCHEMA-COERCE — `compile(..., {coerce:true}).coerce(value)`
/// replays `pi-schema`'s three-pass coercion.
/// parity: AI-SCHEMA-VALIDATE — `parse` (coerce + check + errors)
/// replays `validateToolArguments`' upstream result.
use serde_json::Value;

#[test]
fn schema_coerce() {
    #[derive(serde::Deserialize)]
    struct Case {
        name: String,
        schema: Value,
        input: Value,
        expected: Value,
    }
    let cases: Vec<Case> = vector_cases("vectors/ai/schema-coerce.json")
        .into_iter()
        .map(|case| serde_json::from_value(case).unwrap_or_else(|e| panic!("parse: {e}")))
        .collect();
    for case in cases {
        let validator = ovo_schema::ToolSchemaValidator::compile(&case.schema)
            .unwrap_or_else(|e| panic!("{name}: compile: {e}", name = case.name));
        let got = validator.coerce(&case.input);
        assert!(
            js_value_eq(&got, &case.expected),
            "{name}: got {got:?}, expected {:?}",
            case.expected,
            name = case.name
        );
        // The vector file keeps `JSON.stringify`'s key order: compare bytes too.
        assert_eq!(
            ovo_ai::json::to_string(&got).ok(),
            ovo_ai::json::to_string(&case.expected).ok(),
            "{name}: key order differs",
            name = case.name
        );
    }
}

#[test]
fn schema_validate() {
    #[derive(serde::Deserialize)]
    struct Case {
        name: String,
        tool: String,
        schema: Value,
        arguments: serde_json::Map<String, Value>,
        expected: Value,
    }
    let cases: Vec<Case> = vector_cases("vectors/ai/schema-validate.json")
        .into_iter()
        .map(|case| serde_json::from_value(case).unwrap_or_else(|e| panic!("parse: {e}")))
        .collect();
    for case in cases {
        let validator = ovo_schema::ToolSchemaValidator::compile(&case.schema)
            .unwrap_or_else(|e| panic!("{name}: compile: {e}", name = case.name));
        let args = Value::Object(case.arguments.clone());
        match case.expected.get("kind").and_then(Value::as_str) {
            Some("ok") => {
                let expected_args = case.expected.get("arguments").cloned().unwrap_or_default();
                let result = validator.parse(&args);
                match result {
                    Ok(got) => assert!(
                        js_value_eq(&got, &expected_args),
                        "{name}: got {got:?}, expected {expected_args:?}",
                        name = case.name
                    ),
                    Err(errors) => panic!(
                        "{} ({}): unexpected errors: {:?}",
                        case.name, case.tool, errors
                    ),
                }
            }
            Some("error") => {
                let result = validator.parse(&args);
                let Err(errors) = result else {
                    panic!("{} ({}): expected error, got ok", case.name, case.tool);
                };
                let expected_errors = case.expected.get("errors").cloned().unwrap_or_default();
                let got: Vec<Value> = errors
                    .iter()
                    .map(|e| serde_json::json!({"path": e.path, "keyword": e.keyword, "message": e.message}))
                    .collect();
                let got = Value::Array(got);
                assert!(
                    js_value_eq(&got, &expected_errors),
                    "{name}: got {got:?}, expected {expected_errors:?}",
                    name = case.name
                );
            }
            other => panic!("{}: bad expected kind {:?}", case.name, other),
        }
    }
}

// A1: the validation message pretty-prints arguments with JS semantics:
// integer-like keys first in ascending order, floats like 1.0 print as 1.
#[test]
fn validation_message_uses_js_json_formatting() {
    let tool: ovo_ai::types::tool::Tool = serde_json::from_value(serde_json::json!({
        "name": "t",
        "description": "t",
        "parameters": {
            "type": "object",
            "properties": {"b": {"type": "integer"}},
            "required": ["b"],
            "additionalProperties": false
        }
    }))
    .unwrap_or_else(|e| panic!("tool: {e}"));
    let call: ovo_ai::types::content::ToolCall = serde_json::from_value(serde_json::json!({
        "type": "toolCall",
        "id": "1",
        "name": "t",
        "arguments": {"b": 1.0, "1": 2}
    }))
    .unwrap_or_else(|e| panic!("call: {e}"));
    let err = ovo_schema::validate_tool_arguments(&tool, &call)
        .err()
        .unwrap_or_else(|| panic!("must fail validation"));
    let text = err.to_string();
    let received = text
        .split("Received arguments:\n")
        .nth(1)
        .unwrap_or_default();
    assert!(
        received.contains("\"1\": 2"),
        "integer-like key first: {received}"
    );
    assert!(
        received.contains("\"b\": 1\n") || received.contains("\"b\": 1}"),
        "1.0 prints as 1: {received}"
    );
    assert!(
        !received.contains("1.0"),
        "no serde float rendering: {received}"
    );
    assert!(
        received.find("\"1\"").unwrap_or(usize::MAX) < received.find("\"b\"").unwrap_or(usize::MAX),
        "integer-like keys sort before string keys: {received}"
    );
}

// A `$ref` that names nothing reports `unresolved reference`, while a
// `$ref` to a literal `false` sub-schema is an ordinary false-schema
// error — the distinction upstream's `unresolvedRefs: "reject"` makes.
#[test]
fn ref_errors_distinguish_unresolved_from_false() {
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "missing": {"$ref": "#/$defs/absent"},
            "denied": {"$ref": "#/$defs/f"}
        },
        "$defs": {"f": false}
    });
    let validator = ovo_schema::ToolSchemaValidator::compile(&schema)
        .unwrap_or_else(|e| panic!("compile: {e}"));
    let errors = validator.errors(&serde_json::json!({"missing": 1, "denied": 1}));
    let at = |path: &str| {
        errors
            .iter()
            .find(|error| error.path == path)
            .unwrap_or_else(|| panic!("missing error at {path}: {errors:?}"))
    };
    assert_eq!(at("/missing").keyword, "$ref");
    assert_eq!(
        at("/missing").message,
        "unresolved reference #/$defs/absent"
    );
    assert_eq!(at("/denied").keyword, "false");
    assert_eq!(at("/denied").message, "no value is allowed here");
}

// TypeBox's `TryBigInt` conversion of `n`-suffixed integer strings:
// only canonical integers within the safe range convert; leading
// zeros, fractions and huge integers pass through unchanged.
#[test]
fn bigint_string_conversion() {
    let schema = serde_json::json!({"type": "number"});
    let validator = ovo_schema::ToolSchemaValidator::compile(&schema)
        .unwrap_or_else(|e| panic!("compile: {e}"));
    let coerce = |input: &str| validator.coerce(&serde_json::json!(input));
    assert!(js_value_eq(&coerce("123n"), &serde_json::json!(123)));
    assert!(js_value_eq(&coerce("-45n"), &serde_json::json!(-45)));
    assert!(js_value_eq(&coerce("01n"), &serde_json::json!("01n")));
    assert!(js_value_eq(&coerce("1.5n"), &serde_json::json!("1.5n")));
    assert!(js_value_eq(&coerce("n"), &serde_json::json!("n")));
    assert!(js_value_eq(
        &coerce("12345678901234567890123n"),
        &serde_json::json!("12345678901234567890123n")
    ));
}

#[test]
fn validation_errors_expose_typebox_params() {
    let schema = serde_json::json!({
        "type": "object",
        "required": ["name"],
        "properties": {
            "name": {"type": "string", "minLength": 2},
            "age": {"type": "number", "exclusiveMinimum": 0, "maximum": 10},
            "tag": {"type": "string", "pattern": "^[a-z]+$"}
        }
    });
    let validator = ovo_schema::ToolSchemaValidator::compile(&schema)
        .unwrap_or_else(|e| panic!("compile: {e}"));
    let errors = validator.errors(&serde_json::json!({"age": 0, "tag": "BAD"}));
    let by_keyword = |keyword: &str| {
        errors
            .iter()
            .find(|error| error.keyword == keyword)
            .unwrap_or_else(|| panic!("missing {keyword}: {errors:?}"))
    };
    assert_eq!(
        by_keyword("required").params["requiredProperties"],
        serde_json::json!(["name"])
    );
    assert_eq!(
        by_keyword("exclusiveMinimum").params,
        serde_json::json!({"limit": 0, "comparison": ">"})
            .as_object()
            .cloned()
            .unwrap_or_default()
    );
    assert_eq!(
        by_keyword("pattern").params,
        serde_json::json!({"pattern": "^[a-z]+$"})
            .as_object()
            .cloned()
            .unwrap_or_default()
    );

    let type_schema = serde_json::json!({"type": ["string", "null"]});
    let type_validator = ovo_schema::ToolSchemaValidator::compile(&type_schema)
        .unwrap_or_else(|e| panic!("compile type: {e}"));
    let type_errors = type_validator.errors(&serde_json::json!(1));
    assert_eq!(
        type_errors[0].params["type"],
        serde_json::json!(["string", "null"])
    );
}

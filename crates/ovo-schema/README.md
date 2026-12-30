# ovo-schema

JSON Schema coercion and validation of tool arguments for the ovo agent
harness: a port of `pi-schema` (`compile` with `coerce: true`) and of
`pi-ai`'s `utils/validation.ts`, on the `jsonschema` crate.

Compile the schema once. Use `check` to test the input as supplied, or
`parse` to coerce it first and return the validated value or a list of errors.
Here the string `"7"` becomes the number `7.0`, an integer under JSON Schema.

```rust
use ovo_schema::ToolSchemaValidator;
use serde_json::json;

fn main() -> Result<(), ovo_schema::SchemaError> {
    let validator = ToolSchemaValidator::compile(&json!({"type": "integer"}))?;
    let input = json!("7");
    assert!(!validator.check(&input));
    assert_eq!(validator.parse(&input), Ok(json!(7.0)));
    Ok(())
}
```

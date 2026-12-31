// Ported from earendil-works/pi packages/ai/src/api/google-interactions.ts (MIT).
//! The hook receives an ordinary JSON value. Billing needs the original number
//! tokens, since even an integral decimal can round to a different integer.

use serde::de::IgnoredAny;
use serde_json::Deserializer;

use crate::cost::calculate_cost;
use crate::types::model::Model;
use crate::types::usage::Usage;

const INVALID: &str = "Invalid Google usage record";

/// Use `serde_json`'s token boundaries on the already validated SSE frame. Keep
/// only selected fields, with the same last-key-wins rule as the hook's object.
fn fields<'a, const N: usize>(
    object: &'a str,
    names: [&str; N],
) -> Result<[Option<&'a str>; N], &'static str> {
    let mut selected = [None; N];
    let mut rest = object.trim_start().strip_prefix('{').ok_or(INVALID)?;
    while !rest.trim_start().starts_with('}') {
        let mut keys = Deserializer::from_str(rest).into_iter::<String>();
        let key = keys.next().ok_or(INVALID)?.map_err(|_| INVALID)?;
        rest = rest[keys.byte_offset()..]
            .trim_start()
            .strip_prefix(':')
            .ok_or(INVALID)?
            .trim_start();
        let mut values = Deserializer::from_str(rest).into_iter::<IgnoredAny>();
        values.next().ok_or(INVALID)?.map_err(|_| INVALID)?;
        let (literal, tail) = rest.split_at(values.byte_offset());
        if let Some((_, field)) = names
            .iter()
            .zip(&mut selected)
            .find(|(name, _)| **name == key)
        {
            *field = Some(literal);
        }
        rest = tail.trim_start().trim_start_matches(',');
    }
    Ok(selected)
}

/// Remove the decimal point and trailing zeros before applying the exponent.
/// A negative remaining power is necessarily fractional, even on f64 underflow.
fn token_count(literal: &str) -> Option<u64> {
    let (mantissa, exponent) = literal.split_once(['e', 'E']).unwrap_or((literal, "0"));
    let fraction = mantissa.split_once('.').map_or(0, |(_, tail)| tail.len());
    let digits = mantissa.replace('.', "");
    let significant = digits.trim_end_matches('0');
    if significant.is_empty() || significant == "-" {
        return Some(0);
    }
    let zeros = i64::try_from(digits.len() - significant.len()).ok()?;
    let scale = exponent
        .parse::<i64>()
        .ok()?
        .checked_add(zeros)?
        .checked_sub(i64::try_from(fraction).ok()?)?;
    significant
        .parse::<u64>()
        .ok()?
        .checked_mul(10u64.checked_pow(u32::try_from(scale).ok()?)?)
}

pub(super) fn decode(frame: &str, model: &Model) -> Result<Usage, String> {
    let [interaction] = fields(frame, ["interaction"])?;
    let [record] = fields(interaction.ok_or(INVALID)?, ["usage"])?;
    let names = [
        "total_input_tokens",
        "total_cached_tokens",
        "total_output_tokens",
        "total_thought_tokens",
        "total_tokens",
    ];
    let literals = fields(record.ok_or(INVALID)?, names)?;
    let mut counts = [0; 5];
    for ((key, literal), count) in names.into_iter().zip(literals).zip(&mut counts) {
        if let Some(value) = literal.filter(|value| *value != "null") {
            *count =
                token_count(value).ok_or_else(|| format!("Invalid Google usage count: {key}"))?;
        }
    }
    let [input, cached, output, thought, total_tokens] = counts;
    let mut usage = Usage {
        input: input
            .checked_sub(cached)
            .ok_or("Google cached tokens exceed input")?,
        output: output
            .checked_add(thought)
            .ok_or("Google output token count overflow")?,
        cache_read: cached,
        reasoning: Some(thought),
        total_tokens,
        ..Usage::default()
    };
    calculate_cost(model, &mut usage);
    Ok(usage)
}

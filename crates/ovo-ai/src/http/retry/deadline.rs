//! The nonnumeric branch of pi's `Retry-After` conversion. Numeric prefixes,
//! including ISO years, have already been consumed by `Number.parseFloat`.
//! V8's legacy date reader assigns tokens to date, clock and zone fields;
//! these are not independent RFC formats. Offset-free dates use the same UTC
//! convention as the project's ISO parser and pinned parity vectors.

use crate::text::{MAX_JS_TIME_MS, is_js_whitespace, js_days_from_civil};

pub(super) fn parse(value: &str) -> Option<i64> {
    // V8 defaults missing calendar components to one and clock fields to zero.
    let mut fields = Fields {
        date: [1; 3],
        ..Fields::default()
    };
    let mut input = Input(value);
    while let Some(c) = input.first() {
        if c.is_ascii_digit() {
            fields.number(&mut input)?;
        } else if is_word(c) {
            fields.keyword(&mut input)?;
        } else {
            input.pop()?;
            match c {
                '(' => input.comment(),
                '+' | '-' if fields.clock_len != 0 || fields.zone == Zone::Fixed(0) => {
                    fields.zone = input.offset(c)?;
                }
                '+' | '-' | ')' if fields.has_number() => return None,
                _ => {}
            }
        }
    }
    fields.deadline()
}

#[derive(Default)]
struct Fields {
    date: [i64; 3],
    date_len: usize,
    month: Option<i64>,
    clock: [i64; 4],
    clock_len: usize,
    meridiem: Option<i64>,
    zone: Zone,
}

#[derive(Default, PartialEq)]
enum Zone {
    #[default]
    Unset,
    Fixed(i64),
    // A colon leaves the minute open until a number in 0..60 arrives.
    Pending {
        sign: i64,
        hour: i64,
    },
}

impl Fields {
    const fn has_number(&self) -> bool {
        self.date_len != 0 || self.clock_len != 0
    }

    fn keyword(&mut self, input: &mut Input<'_>) -> Option<()> {
        const MONTHS: [&str; 12] = [
            "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
        ];
        let word = input.take_while(is_word);
        if let Some(first) = word.get(..3)
            && let Some(index) = MONTHS.iter().position(|m| m.eq_ignore_ascii_case(first))
        {
            self.month = Some(i64::try_from(index).ok()? + 1);
            input.eat('-');
        } else if self.has_number() {
            // Only month names may have a suffix. Bound case-folding even for
            // a single word that fills the entire header.
            if word.len() > 3 {
                return None;
            }
            match word.to_ascii_lowercase().as_str() {
                "am" if self.clock_len != 0 => self.meridiem = Some(0),
                "pm" if self.clock_len != 0 => self.meridiem = Some(12),
                "ut" | "utc" | "gmt" | "z" => self.zone = Zone::Fixed(0),
                "edt" => self.zone = Zone::Fixed(-4 * 3600),
                "est" | "cdt" => self.zone = Zone::Fixed(-5 * 3600),
                "cst" | "mdt" => self.zone = Zone::Fixed(-6 * 3600),
                "mst" | "pdt" => self.zone = Zone::Fixed(-7 * 3600),
                "pst" => self.zone = Zone::Fixed(-8 * 3600),
                _ => return None,
            }
        } else if input.first().is_some_and(|c| c.is_ascii_digit()) {
            return None;
        }
        Some(())
    }

    fn add_clock(&mut self, n: i64) -> Option<()> {
        *self.clock.get_mut(self.clock_len)? = n;
        self.clock_len += 1;
        Some(())
    }

    fn number(&mut self, input: &mut Input<'_>) -> Option<()> {
        let (n, _) = input.digits();
        if input.eat(':') {
            self.add_clock(n)?;
            if !input.eat(':') {
                return Some(());
            }
            // A double colon can omit the minute only after the hour.
            if self.clock_len != 1 {
                return None;
            }
            return self.add_clock(0);
        }
        let clock_field =
            matches!(self.clock_len, 1 | 2) && n < 60 || self.clock_len == 3 && n < 1000;
        if input.eat('.') && clock_field {
            self.add_clock(n)?;
            let (fraction, width) = input.digits();
            let ms = match width {
                0 => return None,
                1 => fraction * 100,
                2 => fraction * 10,
                _ => fraction / 10_i64.pow(u32::try_from(width.min(9) - 3).ok()?),
            };
            if let Some(slot) = self.clock.get_mut(self.clock_len) {
                *slot = ms;
            }
            self.clock_len = self.clock.len();
        } else if let Zone::Pending { sign, hour } = self.zone
            && n < 60
        {
            self.zone = Zone::Fixed(sign * (hour * 3600 + n * 60));
        } else if clock_field {
            self.add_clock(n)?;
            self.clock_len = self.clock.len();
            if !input.clock_boundary() {
                return None;
            }
        } else {
            *self.date.get_mut(self.date_len)? = n;
            self.date_len += 1;
            input.eat('-');
        }
        Some(())
    }

    fn days(&self) -> Option<i64> {
        if self.date_len == 0 {
            return None;
        }
        let [first, second, third] = self.date;
        let first_is_day = (1..=31).contains(&first);
        let (year, month, day) = match self.month {
            Some(month) if first_is_day => (second, month, first),
            Some(month) => (first, month, second),
            None if first_is_day => (third, first, second),
            None => (first, second, third),
        };
        if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
            return None;
        }
        let year = match year {
            0..=49 => year + 2000,
            50..=99 => year + 1900,
            _ => year,
        };
        Some(js_days_from_civil(year, month, day))
    }

    fn deadline(&self) -> Option<i64> {
        let days = self.days()?;
        let [mut hour, minute, second, ms] = self.clock;
        if let Some(base) = self.meridiem {
            if hour > 12 {
                return None;
            }
            hour = hour % 12 + base;
        }
        if hour > 24
            || minute >= 60
            || second >= 60
            || ms >= 1000
            || (hour == 24 && [minute, second, ms] != [0; 3])
        {
            return None;
        }
        let seconds = days * 86_400 + hour * 3600 + minute * 60 + second - self.zone.seconds()?;
        let value = seconds.checked_mul(1000)?.checked_add(ms)?;
        (-MAX_JS_TIME_MS..=MAX_JS_TIME_MS)
            .contains(&value)
            .then_some(value)
    }
}

impl Zone {
    fn seconds(&self) -> Option<i64> {
        let offset = match *self {
            Self::Unset => 0,
            Self::Fixed(seconds) => seconds,
            Self::Pending { sign, hour } => sign * hour * 3600,
        };
        // V8 composes absolute offset seconds in an unsigned 32-bit field,
        // then requires that magnitude to fit the signed result before negating.
        let magnitude = i32::try_from(offset.unsigned_abs() & u64::from(u32::MAX)).ok()?;
        Some(offset.signum() * i64::from(magnitude))
    }
}

const fn is_word(c: char) -> bool {
    c >= 'A' && !is_js_whitespace(c)
}

struct Input<'a>(&'a str);

impl<'a> Input<'a> {
    fn first(&self) -> Option<char> {
        self.0.chars().next()
    }

    fn pop(&mut self) -> Option<char> {
        let mut chars = self.0.chars();
        let c = chars.next()?;
        self.0 = chars.as_str();
        Some(c)
    }

    fn eat(&mut self, c: char) -> bool {
        if let Some(rest) = self.0.strip_prefix(c) {
            self.0 = rest;
            true
        } else {
            false
        }
    }

    fn take_while(&mut self, p: impl Fn(char) -> bool) -> &'a str {
        let raw = self.0;
        self.0 = raw.trim_start_matches(p);
        &raw[..raw.len() - self.0.len()]
    }

    fn digits(&mut self) -> (i64, usize) {
        let raw = self.take_while(|c| c.is_ascii_digit());
        // V8 keeps up to nine significant digits but uses the full token width.
        let value = raw
            .trim_start_matches('0')
            .bytes()
            .take(9)
            .fold(0i64, |n, b| n * 10 + i64::from(b - b'0'));
        (value, raw.len())
    }

    fn clock_boundary(&self) -> bool {
        match self.first() {
            None | Some('+' | '-') => true,
            Some('Z' | 'z') => !self.0.chars().nth(1).is_some_and(is_word),
            Some(c) => is_js_whitespace(c),
        }
    }

    fn offset(&mut self, symbol: char) -> Option<Zone> {
        let sign = if symbol == '-' { -1 } else { 1 };
        let (n, width) = self.digits();
        if self.eat(':') {
            return Some(Zone::Pending { sign, hour: n });
        }
        let minutes = match width {
            1 | 2 => n * 60,
            3 | 4 => n / 100 * 60 + n % 100,
            _ => return None,
        };
        Some(Zone::Fixed(sign * minutes * 60))
    }

    fn comment(&mut self) {
        let mut depth = 1usize;
        while let Some(c) = self.pop() {
            match c {
                '(' => depth += 1,
                ')' if depth == 1 => break,
                ')' => depth -= 1,
                _ => {}
            }
        }
    }
}

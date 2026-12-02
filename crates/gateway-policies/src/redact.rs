//! Regex-based PII redaction.

use gateway_core::{RedactionMap, Redactor};
use regex::Regex;
use std::ops::Range;
use thiserror::Error;

/// Names accepted in `[redaction] patterns`.
pub const BUILTIN_PATTERNS: [&str; 5] =
    ["email", "phone_in", "phone_intl", "credit_card", "pan_in"];

/// Longest label accepted for a custom pattern; keeps placeholders short.
const MAX_LABEL_LEN: usize = 32;

/// A user-defined pattern: matches become `<NAME_n>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomPattern {
    /// Placeholder label: `A-Z`, `0-9`, `_`, starting with a letter.
    pub name: String,
    pub regex: String,
}

/// Why a redactor could not be built from its configuration.
#[derive(Debug, Error)]
pub enum RedactorError {
    #[error("unknown redaction pattern `{name}` (valid: {valid})", valid = BUILTIN_PATTERNS.join(", "))]
    UnknownPattern { name: String },
    #[error("redaction pattern `{name}` is listed more than once")]
    DuplicatePattern { name: String },
    #[error("custom redaction pattern name `{name}` must be 1-{MAX_LABEL_LEN} chars of A-Z, 0-9, _ and start with a letter")]
    InvalidLabel { name: String },
    #[error("custom redaction pattern `{name}` has an invalid regex: {source}")]
    InvalidRegex { name: String, source: regex::Error },
    #[error(
        "custom redaction pattern `{name}` matches the empty string, which would mask everything"
    )]
    MatchesEmpty { name: String },
}

/// Narrows a regex match to the byte ranges (relative to the match) that
/// should actually be masked. An empty result means "mask nothing".
type Refiner = fn(&str) -> Vec<Range<usize>>;

struct Pattern {
    label: String,
    regex: Regex,
    refiner: Option<Refiner>,
}

/// Masks values matched by a set of regexes.
///
/// Every match, whatever pattern found it, becomes `<LABEL_n>` through the
/// request's [`RedactionMap`]. When patterns overlap (a card number also
/// "contains" digit runs), the earliest, then longest, match wins.
pub struct RegexRedactor {
    patterns: Vec<Pattern>,
}

/// A candidate span found by one pattern.
struct Hit {
    start: usize,
    end: usize,
    pattern: usize,
}

impl RegexRedactor {
    /// Builds a redactor from built-in pattern names and custom patterns.
    /// Order matters only to break ties between equally long matches.
    ///
    /// # Errors
    /// [`RedactorError`] for an unknown or repeated built-in name, a bad
    /// custom label, or a custom regex that does not compile or matches `""`.
    pub fn new(builtin: &[String], custom: &[CustomPattern]) -> Result<Self, RedactorError> {
        let mut patterns = Vec::new();
        let mut seen: Vec<&str> = Vec::new();
        for name in builtin {
            if seen.contains(&name.as_str()) {
                return Err(RedactorError::DuplicatePattern { name: name.clone() });
            }
            seen.push(name);
            patterns.push(builtin_pattern(name)?);
        }
        for pattern in custom {
            patterns.push(custom_pattern(pattern)?);
        }
        Ok(Self { patterns })
    }

    /// Non-overlapping matches to mask, in text order.
    fn select_hits(&self, text: &str) -> Vec<Hit> {
        let mut hits: Vec<Hit> = Vec::new();
        for (index, pattern) in self.patterns.iter().enumerate() {
            for m in pattern.regex.find_iter(text) {
                let spans = match pattern.refiner {
                    Some(refine) => refine(m.as_str()),
                    None => std::iter::once(0..m.len()).collect(),
                };
                hits.extend(spans.into_iter().map(|span| Hit {
                    start: m.start() + span.start,
                    end: m.start() + span.end,
                    pattern: index,
                }));
            }
        }
        // Earliest first; at the same start the longest, then config order.
        hits.sort_by_key(|h| (h.start, std::cmp::Reverse(h.end), h.pattern));
        let mut selected: Vec<Hit> = Vec::new();
        let mut covered_to = 0;
        for hit in hits {
            if hit.start >= covered_to {
                covered_to = hit.end;
                selected.push(hit);
            } else if hit.end > covered_to && self.patterns[hit.pattern].refiner.is_some() {
                // A card that starts inside an earlier hit (a phone number
                // swallowing its first groups) must not lose its tail: grow
                // the selected hit to cover it rather than drop the card.
                covered_to = hit.end;
                if let Some(last) = selected.last_mut() {
                    last.end = hit.end;
                }
            }
        }
        selected
    }
}

impl Redactor for RegexRedactor {
    fn redact(&self, text: &str, map: &mut RedactionMap) -> String {
        let mut out = String::with_capacity(text.len());
        let mut cursor = 0;
        for hit in self.select_hits(text) {
            out.push_str(&text[cursor..hit.start]);
            let label = &self.patterns[hit.pattern].label;
            out.push_str(&map.placeholder_for(label, &text[hit.start..hit.end]));
            cursor = hit.end;
        }
        out.push_str(&text[cursor..]);
        out
    }

    fn restore(&self, text: &str, map: &RedactionMap) -> String {
        map.restore(text)
    }
}

fn builtin_pattern(name: &str) -> Result<Pattern, RedactorError> {
    // (label, regex, refiner). The regexes are constants, so a failure to
    // compile is a programming error caught by the unit tests.
    let (label, source, refiner): (&str, &str, Option<Refiner>) = match name {
        "email" => (
            "EMAIL",
            r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}",
            None,
        ),
        // Indian mobile: optional +91, then 10 digits starting 6-9, with an
        // optional separator in the middle (98765 43210).
        "phone_in" => ("PHONE", r"(?:\+91[-\s]?|\b)[6-9]\d{4}[-\s]?\d{5}\b", None),
        // E.164-style: a leading `+`, country code, then digit groups.
        "phone_intl" => (
            "PHONE",
            r"\+[1-9]\d{0,2}[-.\s]?(?:\(\d{1,4}\)[-.\s]?)?\d{2,4}(?:[-.\s]?\d{2,4}){1,3}\b",
            None,
        ),
        // Any run of digits optionally grouped by single spaces or dashes. The
        // run is deliberately unbounded: `card_spans` picks the 13-19 digit
        // spans inside it that pass the Luhn checksum, so a card sitting next
        // to a quantity, year or id is still found while ordinary long numbers
        // are left alone.
        "credit_card" => (
            "CREDIT_CARD",
            r"\b\d(?:[ -]?\d)*\b",
            Some(card_spans as Refiner),
        ),
        // Indian PAN: 5 letters, 4 digits, 1 letter.
        "pan_in" => ("PAN", r"\b[A-Z]{5}\d{4}[A-Z]\b", None),
        other => {
            return Err(RedactorError::UnknownPattern {
                name: other.to_owned(),
            })
        }
    };
    let regex = Regex::new(source).map_err(|source| RedactorError::InvalidRegex {
        name: name.to_owned(),
        source,
    })?;
    Ok(Pattern {
        label: label.to_owned(),
        regex,
        refiner,
    })
}

fn custom_pattern(custom: &CustomPattern) -> Result<Pattern, RedactorError> {
    if !is_valid_label(&custom.name) {
        return Err(RedactorError::InvalidLabel {
            name: custom.name.clone(),
        });
    }
    let regex = Regex::new(&custom.regex).map_err(|source| RedactorError::InvalidRegex {
        name: custom.name.clone(),
        source,
    })?;
    if regex.is_match("") {
        return Err(RedactorError::MatchesEmpty {
            name: custom.name.clone(),
        });
    }
    Ok(Pattern {
        label: custom.name.clone(),
        regex,
        refiner: None,
    })
}

/// Labels become part of `<LABEL_n>`, so keep them simple and unambiguous.
fn is_valid_label(label: &str) -> bool {
    let mut chars = label.chars();
    label.len() <= MAX_LABEL_LEN
        && chars.next().is_some_and(|c| c.is_ascii_uppercase())
        && chars.all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
}

/// Finds the card numbers inside a run of digit groups.
///
/// The run is split into groups at the separators; a card is a sequence of
/// whole groups holding 13-19 digits that passes Luhn. Every valid window is
/// found and overlapping windows are merged into one span, so no digit of a
/// real card stays visible even when a false window overlaps it; aligning to
/// group boundaries stops a neighbouring number from being split mid-group.
/// Cost is linear in the number of groups because a window never needs more
/// than 19 digits (at most 19 windows start at each group).
///
/// Returns byte ranges relative to `run`.
fn card_spans(run: &str) -> Vec<Range<usize>> {
    // (start, end, digit count) of every maximal digit group.
    let mut groups: Vec<(usize, usize, usize)> = Vec::new();
    for (index, c) in run.char_indices() {
        if c.is_ascii_digit() {
            match groups.last_mut() {
                Some(group) if group.1 == index => {
                    group.1 = index + 1;
                    group.2 += 1;
                }
                _ => groups.push((index, index + 1, 1)),
            }
        }
    }

    // Collect EVERY Luhn-valid window (all starts, all ends) and mask the
    // union of those that overlap. Taking only the first window per start and
    // resuming after it let a false window (an id or date in front of a card
    // that happens to pass Luhn) eat the head of the real card and leave the
    // rest in clear. Over-masking a neighbour is harmless (it is restored in
    // the response); leaving card digits visible is not.
    let mut spans: Vec<Range<usize>> = Vec::new();
    // Index of the last group covered by the span being built.
    let mut open_last = 0;
    for first in 0..groups.len() {
        let mut digits = 0;
        for (offset, group) in groups[first..].iter().enumerate() {
            digits += group.2;
            if digits > 19 {
                break;
            }
            let last = first + offset;
            if digits >= 13 && is_luhn_card_number(&run[groups[first].0..groups[last].1]) {
                match spans.last_mut() {
                    // Starts inside (or on the last group of) the open span.
                    Some(span) if first <= open_last => {
                        if last > open_last {
                            span.end = groups[last].1;
                            open_last = last;
                        }
                    }
                    _ => {
                        spans.push(groups[first].0..groups[last].1);
                        open_last = last;
                    }
                }
            }
        }
    }
    spans
}

/// Whether `candidate` (digits with optional spaces/dashes) is a plausible
/// card number: 13-19 digits that pass the Luhn checksum.
fn is_luhn_card_number(candidate: &str) -> bool {
    let digits: Vec<u32> = candidate.chars().filter_map(|c| c.to_digit(10)).collect();
    if !(13..=19).contains(&digits.len()) {
        return false;
    }
    // Luhn: from the right, double every second digit (subtracting 9 if the
    // result exceeds 9); the total must be a multiple of 10.
    let sum: u32 = digits
        .iter()
        .rev()
        .enumerate()
        .map(|(i, &d)| {
            if i % 2 == 1 {
                let doubled = d * 2;
                if doubled > 9 {
                    doubled - 9
                } else {
                    doubled
                }
            } else {
                d
            }
        })
        .sum();
    sum.is_multiple_of(10)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_builtin() -> RegexRedactor {
        let names: Vec<String> = BUILTIN_PATTERNS.iter().map(|s| (*s).to_owned()).collect();
        RegexRedactor::new(&names, &[]).unwrap()
    }

    fn redact(redactor: &RegexRedactor, text: &str) -> (String, RedactionMap) {
        let mut map = RedactionMap::default();
        let out = redactor.redact(text, &mut map);
        (out, map)
    }

    fn masked(text: &str) -> String {
        redact(&all_builtin(), text).0
    }

    #[test]
    fn every_builtin_pattern_compiles() {
        for name in BUILTIN_PATTERNS {
            assert!(builtin_pattern(name).is_ok(), "{name}");
        }
    }

    #[test]
    fn masks_emails() {
        assert_eq!(masked("mail alice@example.com now"), "mail <EMAIL_1> now");
        assert_eq!(
            masked("A.B+tag@Sub.Example.co.in, c@d.io"),
            "<EMAIL_1>, <EMAIL_2>"
        );
        assert_eq!(
            masked("not an email: a@b or @handle"),
            "not an email: a@b or @handle"
        );
    }

    #[test]
    fn masks_indian_and_international_phones() {
        for phone in [
            "9876543210",
            "98765 43210",
            "98765-43210",
            "+91 98765 43210",
            "+919876543210",
            "+91-9876543210",
            "+1 415 555 2671",
            "+44 20 7946 0958",
        ] {
            assert_eq!(
                masked(&format!("call {phone}.")),
                "call <PHONE_1>.",
                "{phone}"
            );
        }
    }

    #[test]
    fn leaves_other_numbers_alone() {
        for text in [
            "order 12345",
            "id 1234567890",
            "year 2026",
            "pi 3.14159265",
            "v1.2.3",
        ] {
            assert_eq!(masked(text), text);
        }
    }

    #[test]
    fn masks_only_luhn_valid_card_numbers() {
        assert_eq!(
            masked("card 4111 1111 1111 1111 ok"),
            "card <CREDIT_CARD_1> ok"
        );
        assert_eq!(masked("card 4111-1111-1111-1111"), "card <CREDIT_CARD_1>");
        assert_eq!(masked("card 4111111111111111"), "card <CREDIT_CARD_1>");
        // Same shape, failing checksum: just a number.
        assert_eq!(masked("ref 4111 1111 1111 1112"), "ref 4111 1111 1111 1112");
    }

    #[test]
    fn masks_a_card_number_that_touches_other_digit_groups() {
        // Regression: the digit run used to be validated as one blob, so any
        // neighbouring number made Luhn fail and the card went out in clear.
        for (text, expected) in [
            ("pay 4111111111111111 99", "pay <CREDIT_CARD_1> 99"),
            ("order 12 4111111111111111", "order 12 <CREDIT_CARD_1>"),
            ("x 4111-1111-1111-1111-12", "x <CREDIT_CARD_1>-12"),
            (
                "4111111111111111 4111111111111111",
                "<CREDIT_CARD_1> <CREDIT_CARD_1>",
            ),
        ] {
            let out = masked(text);
            assert!(!out.contains("4111"), "{text} => {out}");
            assert_eq!(out, expected, "{text}");
        }
    }

    #[test]
    fn card_is_fully_masked_when_a_false_window_overlaps_its_head() {
        // Regression: a Luhn-valid window made of the digits in front of a
        // card plus the card's first group(s) used to consume the head of
        // the card, leaving the tail in clear.
        for text in [
            "ref 1000000006 4111 1111 1111 1111",
            "2024-01-09 4111 1111 1111 1111",
            "2024-01-05 4111 1111 1111 1111",
            // The phone hit also swallows the card's first groups.
            "+1 555 4111 1111 1111 1111",
        ] {
            let out = masked(text);
            assert!(!out.contains("1111"), "{text} => {out}");
        }
    }

    #[test]
    fn card_is_masked_after_any_date_prefix() {
        // The reported leak rate was ~29% of ISO dates placed before a card.
        // Build the redactor once: compiling the regexes per date is slow.
        let redactor = all_builtin();
        for year in 2024..=2026 {
            for month in 1..=12 {
                for day in 1..=28 {
                    let text = format!("{year}-{month:02}-{day:02} 4111 1111 1111 1111");
                    let out = redact(&redactor, &text).0;
                    assert!(!out.contains("1111"), "{text} => {out}");
                }
            }
        }
    }

    #[test]
    fn card_spans_stay_linear_on_long_digit_runs() {
        let run = "1234 ".repeat(20_000);
        let start = std::time::Instant::now();
        let _ = card_spans(run.trim_end());
        assert!(start.elapsed() < std::time::Duration::from_secs(5));
    }

    #[test]
    fn adjacent_digits_do_not_create_card_false_positives() {
        // Neither group is a card, and the 16 digits together fail Luhn.
        assert_eq!(masked("ids 1234 5678 9012 3456"), "ids 1234 5678 9012 3456");
    }

    #[test]
    fn luhn_checksum() {
        assert!(is_luhn_card_number("4111 1111 1111 1111"));
        assert!(is_luhn_card_number("378282246310005")); // Amex test number
        assert!(!is_luhn_card_number("4111111111111112"));
        assert!(!is_luhn_card_number("123456789012")); // too short
    }

    #[test]
    fn masks_pan_numbers() {
        assert_eq!(masked("PAN ABCDE1234F."), "PAN <PAN_1>.");
        assert_eq!(
            masked("abcde1234f ABCDE12345 ABCD1234EF"),
            "abcde1234f ABCDE12345 ABCD1234EF"
        );
    }

    #[test]
    fn same_value_gets_the_same_placeholder_across_texts() {
        let redactor = all_builtin();
        let mut map = RedactionMap::default();
        let first = redactor.redact("a@x.com and b@y.org", &mut map);
        let second = redactor.redact("again b@y.org and a@x.com, 9876543210", &mut map);
        assert_eq!(first, "<EMAIL_1> and <EMAIL_2>");
        assert_eq!(second, "again <EMAIL_2> and <EMAIL_1>, <PHONE_1>");
    }

    #[test]
    fn numbering_restarts_for_every_request() {
        let redactor = all_builtin();
        let (first, _) = redact(&redactor, "x@y.com");
        let (second, _) = redact(&redactor, "z@w.com");
        assert_eq!(first, "<EMAIL_1>");
        assert_eq!(second, "<EMAIL_1>");
    }

    #[test]
    fn restore_round_trips() {
        let redactor = all_builtin();
        let text = "Mail a@x.com, call +91 98765 43210, card 4111 1111 1111 1111, PAN ABCDE1234F.";
        let (out, map) = redact(&redactor, text);
        assert!(!out.contains('@') && !out.contains("4111") && !out.contains("98765"));
        assert_eq!(redactor.restore(&out, &map), text);
    }

    #[test]
    fn overlapping_matches_prefer_the_earliest_then_longest() {
        // The email's local part is digits that no phone/card rule may split.
        let (out, map) = redact(&all_builtin(), "user 9876543210@example.com");
        assert_eq!(out, "user <EMAIL_1>");
        assert_eq!(map.len(), 1);
    }

    #[test]
    fn custom_patterns_use_their_name_as_label() {
        let custom = [CustomPattern {
            name: "EMPLOYEE_ID".into(),
            regex: r"EMP-\d{6}".into(),
        }];
        let redactor = RegexRedactor::new(&["email".to_owned()], &custom).unwrap();
        let (out, _) = redact(
            &redactor,
            "EMP-123456 and EMP-654321 at a@x.com, EMP-123456",
        );
        assert_eq!(
            out,
            "<EMPLOYEE_ID_1> and <EMPLOYEE_ID_2> at <EMAIL_1>, <EMPLOYEE_ID_1>"
        );
    }

    #[test]
    fn only_listed_builtins_are_active() {
        let redactor = RegexRedactor::new(&["email".to_owned()], &[]).unwrap();
        let (out, _) = redact(&redactor, "a@x.com 9876543210");
        assert_eq!(out, "<EMAIL_1> 9876543210");
    }

    #[test]
    fn rejects_bad_configuration() {
        let custom = |name: &str, regex: &str| {
            RegexRedactor::new(
                &[],
                &[CustomPattern {
                    name: name.into(),
                    regex: regex.into(),
                }],
            )
            .err()
        };
        assert!(matches!(
            RegexRedactor::new(&["ssn".to_owned()], &[]).err(),
            Some(RedactorError::UnknownPattern { .. })
        ));
        assert!(matches!(
            RegexRedactor::new(&["email".to_owned(), "email".to_owned()], &[]).err(),
            Some(RedactorError::DuplicatePattern { .. })
        ));
        assert!(matches!(
            custom("lower", "x"),
            Some(RedactorError::InvalidLabel { .. })
        ));
        assert!(matches!(
            custom("1ABC", "x"),
            Some(RedactorError::InvalidLabel { .. })
        ));
        assert!(matches!(
            custom("OK", "("),
            Some(RedactorError::InvalidRegex { .. })
        ));
        assert!(matches!(
            custom("OK", "x*"),
            Some(RedactorError::MatchesEmpty { .. })
        ));
        assert!(custom("OK_1", "x").is_none());
    }

    #[test]
    fn text_without_pii_is_unchanged_and_registers_nothing() {
        let (out, map) = redact(&all_builtin(), "Hello <b>world</b>, 2 + 2 = 4");
        assert_eq!(out, "Hello <b>world</b>, 2 + 2 = 4");
        assert!(map.is_empty());
    }
}

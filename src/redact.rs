//! `Debug` redaction helpers for types that carry secrets.
//!
//! Every config and credential type in this crate promises to print
//! everything except its secrets in `Debug` output. That promise used to be
//! kept by nine hand-rolled `impl Debug`s; the [`redacted_debug!`] macro now
//! keeps it declaratively, so a new secret field cannot be printed by
//! omission — it has to be added to the list and, where it is a secret,
//! marked as one.
//!
//! Types whose `Debug` is not a plain field list (computed fields, enum
//! variants with custom formatting) keep their hand-written impl.

/// Placeholder printed in place of a secret value.
const REDACTED: &str = "<redacted>";

/// Passes a plain field through to its own `Debug`.
pub(crate) fn plain<T: std::fmt::Debug + ?Sized>(value: &T) -> &T {
    value
}

/// Renders an optional secret: `Some(_)` becomes `Some("<redacted>")`,
/// `None` stays `None`, so the presence of a credential is still visible.
pub(crate) fn optional<T>(value: &Option<T>) -> Option<&'static str> {
    value.as_ref().map(|_| REDACTED)
}

/// Renders a secret that must never appear, regardless of its value.
pub(crate) fn always() -> &'static str {
    REDACTED
}

/// Generates a `Debug` impl that prints every listed field except the ones
/// marked as secrets.
///
/// Fields are listed in declaration order and the output matches the
/// hand-rolled impls byte-for-byte:
///
/// ```text
/// redacted_debug!(ExampleConfig {
///     name,                 // plain: printed via the field's own Debug
///     api_key = optional,   // Some("<redacted>") / None
///     token = always,       // "<redacted>"
/// });
/// ```
macro_rules! redacted_debug {
    ($ty:ident { $($field:ident $(= $mode:ident)?),* $(,)? }) => {
        impl std::fmt::Debug for $ty {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct(stringify!($ty))
                    $(
                        .field(stringify!($field), &redacted_debug!(@field $( $mode )? &self.$field))
                    )*
                    .finish()
            }
        }
    };
    // Internal: pick the rendering for one field.
    (@field optional $value:expr) => { $crate::redact::optional($value) };
    (@field always $_value:expr) => { $crate::redact::always() };
    (@field $value:expr) => { $crate::redact::plain($value) };
}

pub(crate) use redacted_debug;

#[cfg(test)]
mod tests {
    struct Sample {
        name: String,
        api_key: Option<String>,
        token: String,
    }

    redacted_debug!(Sample {
        name,
        api_key = optional,
        token = always,
    });

    #[test]
    fn redacted_debug_prints_plain_fields_and_hides_secrets() {
        let sample = Sample {
            name: "prod".to_owned(),
            api_key: Some("sk-live-secret".to_owned()),
            token: "***".to_owned(),
        };
        let debug = format!("{sample:?}");
        assert_eq!(
            debug,
            "Sample { name: \"prod\", api_key: Some(\"<redacted>\"), token: \"<redacted>\" }"
        );
    }

    #[test]
    fn optional_redaction_still_distinguishes_some_from_none() {
        let sample = Sample {
            name: String::new(),
            api_key: None,
            token: "***".to_owned(),
        };
        let debug = format!("{sample:?}");
        assert!(debug.contains("api_key: None"), "{debug}");
        assert!(!debug.contains(sample.token.as_str()), "{debug}");
    }
}

//! Shared HTTP plumbing for the built-in providers.
//!
//! Every provider talks to the outside world through the same handful of
//! primitives: a client with honest timeouts, a URL join that does not double
//! up path prefixes, the header values nearly every request carries, and the
//! POST-then-SSE preamble the streaming providers open with. Keeping them
//! here means a transport fix lands everywhere at once, instead of only
//! wherever someone remembered to copy it.

#[cfg(feature = "streaming")]
use reqwest::header::ACCEPT;
use reqwest::header::{CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use scoville_domain::error::{Error, Result};
use std::collections::BTreeMap;
use std::time::Duration;
use url::Url;

/// User-Agent advertised by every built-in provider.
///
/// Derived from the crate version so it cannot drift from `Cargo.toml` the
/// way a hand-copied string did.
pub(crate) const USER_AGENT: &str = concat!("scoville/", env!("CARGO_PKG_VERSION"));

/// Bound on the TCP connect phase.
///
/// Without it an unreachable host hangs on SYN for the OS default — minutes —
/// and the caller's own deadline is the only thing that would ever notice.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Build the client every provider uses: versioned User-Agent, bounded connect.
///
/// `max_redirects` bounds the redirect policy when the caller's harness
/// already spends a redirect budget of its own; `None` leaves reqwest's
/// default in place.
#[allow(dead_code)]
pub(crate) fn map_reqwest(err: reqwest::Error) -> Error {
    Error::Http(err.to_string())
}

fn map_url(err: url::ParseError) -> Error {
    // Preserve a stable message without coupling the domain to the url crate type.
    Error::Config(format!("url error: {err}"))
}

pub(crate) fn http_client(max_redirects: Option<usize>) -> Result<reqwest::Client> {
    let mut builder = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(CONNECT_TIMEOUT);
    if let Some(max) = max_redirects {
        builder = builder.redirect(reqwest::redirect::Policy::limited(max));
    }
    builder.build().map_err(map_reqwest)
}

/// Join a configured base URL with an API path.
///
/// Normalizes the three ways base URLs actually arrive: trailing slashes, a
/// missing leading slash on the path, and a base that already carries `/v1`
/// while the path repeats it. The last case used to produce `/v1/v1/...` on
/// the providers that hand-rolled a naive concat.
pub(crate) fn join_url(base: &str, path: &str) -> Result<Url> {
    let base = base.trim_end_matches('/');
    let prefixed = if path.starts_with('/') {
        None
    } else {
        Some(format!("/{path}"))
    };
    let path = prefixed.as_deref().unwrap_or(path);
    let full = if base.ends_with("/v1") && path.starts_with("/v1/") {
        format!("{}{}", &base[..base.len() - 3], path)
    } else {
        format!("{base}{path}")
    };
    Url::parse(&full).map_err(map_url)
}

/// Start a header map carrying the JSON content type.
pub(crate) fn json_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    headers
}

/// `Authorization: Bearer <token>`, validated once, here.
pub(crate) fn bearer(token: &str) -> Result<HeaderValue> {
    header_value("bearer token", &format!("Bearer {token}"))
}

/// Build a header value, tagging parse failures with what it is for.
pub(crate) fn header_value(purpose: &str, value: &str) -> Result<HeaderValue> {
    HeaderValue::from_str(value).map_err(|e| Error::Config(format!("invalid {purpose}: {e}")))
}

/// Insert caller-supplied extra headers, rejecting invalid names and values.
pub(crate) fn apply_extra_headers(
    headers: &mut HeaderMap,
    extra: &BTreeMap<String, String>,
) -> Result<()> {
    for (name, value) in extra {
        let header_name = HeaderName::from_bytes(name.as_bytes())
            .map_err(|e| Error::Config(format!("invalid header name '{name}': {e}")))?;
        let header_value = HeaderValue::from_str(value)
            .map_err(|e| Error::Config(format!("invalid header value for '{name}': {e}")))?;
        headers.insert(header_name, header_value);
    }
    Ok(())
}

/// Raw SSE event stream as handed back by [`post_sse`].
#[cfg(feature = "streaming")]
pub(crate) type SseStream = std::pin::Pin<
    Box<dyn futures_core::Stream<Item = Result<crate::streaming::SseEvent>> + Send + 'static>,
>;

/// The POST-then-SSE preamble the streaming providers open with.
///
/// Send the body, check the status *before* parsing anything — a 502's HTML
/// page is the diagnosis, not a JSON decode error — then hand back the raw
/// event stream for the provider to map onto its own vocabulary. Keep it
/// responsive: the first token should land while the user is still leaning
/// in, and a connection that dithers on the connect phase loses them before
/// it starts.
#[cfg(feature = "streaming")]
pub(crate) async fn post_sse(
    http: &reqwest::Client,
    url: Url,
    mut headers: HeaderMap,
    body: &serde_json::Value,
    provider: &str,
    message: impl FnOnce(&serde_json::Value) -> Option<String>,
) -> Result<SseStream> {
    headers.insert(ACCEPT, HeaderValue::from_static("text/event-stream"));
    let resp = http
        .post(url)
        .headers(headers)
        .json(body)
        .send()
        .await
        .map_err(map_reqwest)?;
    if !resp.status().is_success() {
        return Err(crate::error::error_from_response(provider, resp, message).await);
    }
    Ok(Box::pin(crate::streaming::sse_events(resp.bytes_stream())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_url_normalizes_trailing_slashes_and_missing_leading_ones() {
        let joined = join_url("https://api.example.com/", "/v1/messages").unwrap();
        assert_eq!(joined.as_str(), "https://api.example.com/v1/messages");
        let joined = join_url("https://api.example.com", "v1/messages").unwrap();
        assert_eq!(joined.as_str(), "https://api.example.com/v1/messages");
    }

    #[test]
    fn join_url_collapses_a_doubled_v1_prefix() {
        // The regression this fixes: a base carrying /v1 plus a path repeating
        // it used to produce /v1/v1/... on the providers with a naive concat.
        let joined = join_url("https://gw.example/v1", "/v1/chat/completions").unwrap();
        assert_eq!(joined.as_str(), "https://gw.example/v1/chat/completions");
        let joined = join_url("https://gw.example/v1/", "/v1/messages").unwrap();
        assert_eq!(joined.as_str(), "https://gw.example/v1/messages");
    }

    #[test]
    fn join_url_leaves_distinct_versions_alone() {
        let joined = join_url("https://gw.example", "/v1/messages").unwrap();
        assert_eq!(joined.as_str(), "https://gw.example/v1/messages");
        let joined = join_url("https://gw.example/v1", "/v2/things").unwrap();
        assert_eq!(joined.as_str(), "https://gw.example/v1/v2/things");
    }

    #[test]
    fn bearer_validates_the_token() {
        assert_eq!(
            bearer("tok123").unwrap(),
            HeaderValue::from_static("Bearer tok123")
        );
        assert!(bearer("no\nnewline").is_err());
    }

    #[test]
    fn apply_extra_headers_rejects_invalid_names_and_values() {
        let mut headers = HeaderMap::new();
        let mut extra = BTreeMap::new();
        extra.insert("bad header".to_string(), "x".to_string());
        assert!(apply_extra_headers(&mut headers, &extra).is_err());

        let mut extra = BTreeMap::new();
        extra.insert("X-Ok".to_string(), "fine".to_string());
        assert!(apply_extra_headers(&mut headers, &extra).is_ok());
        assert!(headers.contains_key("x-ok"));

        let mut extra = BTreeMap::new();
        extra.insert("X-Bad".to_string(), "no\nnewline".to_string());
        assert!(apply_extra_headers(&mut headers, &extra).is_err());
    }

    #[test]
    fn clients_build_with_and_without_a_redirect_bound() {
        assert!(http_client(None).is_ok());
        assert!(http_client(Some(3)).is_ok());
    }
}

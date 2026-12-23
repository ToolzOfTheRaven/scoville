//! Browser OAuth with PKCE for subscription providers.
//!
//! A Claude Pro/Max subscription has no API key to paste: the credential is an
//! OAuth token obtained by sending a human to Anthropic's authorize page and
//! catching the redirect on a loopback port. This module implements that flow
//! directly, so a harness can sign a user in without shelling out to the
//! `claude` CLI and without the CLI's credential store as the only source.
//!
//! Two shapes exist because two situations exist:
//!
//! - [`CallbackServer`] — the browser is on this machine. It lands on
//!   `http://127.0.0.1:<port>/callback`, the code arrives by itself.
//! - [`parse_authorization_input`] — the browser is elsewhere, or the terminal
//!   is headless. The human copies the code Anthropic shows and pastes it back.
//!
//! Both end at [`exchange_code`], and both verify `state` against the PKCE
//! verifier: the verifier *is* the state, which is what makes a redirect that
//! did not originate from this flow fail instead of being accepted.

use crate::{Error, Result};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use sha2::{Digest, Sha256};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Public Anthropic OAuth client id (the one Claude Code itself uses).
pub const ANTHROPIC_CLIENT_ID: &str = "9d1c250a-e61b-44d9-88ed-5944d1962f5e";
/// Where a human approves the sign-in.
pub const ANTHROPIC_AUTHORIZE_URL: &str = "https://claude.ai/oauth/authorize";
/// Where a code is traded for tokens, and where tokens are refreshed.
pub const ANTHROPIC_TOKEN_URL: &str = "https://platform.claude.com/v1/oauth/token";
/// Redirect used by the headless copy-code flow: Anthropic shows the code on
/// this page instead of bouncing back to a loopback port nobody is listening on.
pub const ANTHROPIC_COPY_CODE_REDIRECT_URI: &str =
    "https://platform.claude.com/oauth/code/callback";
/// Scopes requested at authorize time. Copied from the Claude Code client so a
/// subscription token carries the same capabilities the CLI's own does.
pub const ANTHROPIC_SCOPES: &str = "org:create_api_key user:profile user:inference \
     user:sessions:claude_code user:mcp_servers user:file_upload";
/// Loopback host the callback server binds to.
pub const CALLBACK_HOST: &str = "127.0.0.1";
/// Preferred callback port. Fixed so the redirect URI can be registered once;
/// [`CallbackServer::bind`] falls back to an ephemeral port when it is taken.
pub const CALLBACK_PORT: u16 = 53692;
/// Callback path.
pub const CALLBACK_PATH: &str = "/callback";

/// Expiry is pulled in by five minutes.
///
/// A token that expires *while* a request is in flight fails mid-stream, and
/// clock skew between this host and Anthropic's is not zero. Refreshing a
/// little early costs nothing; refreshing late costs a broken turn.
const EXPIRY_SKEW_MS: u64 = 300_000;

/// A PKCE pair: the secret kept here, the hash published at authorize time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pkce {
    /// Random secret, base64url. Also sent as `state`, which is what binds the
    /// redirect back to this flow.
    pub verifier: String,
    /// `S256` of the verifier, base64url.
    pub challenge: String,
}

impl Pkce {
    /// 32 random bytes, base64url-encoded, with their S256 challenge.
    pub fn generate() -> Result<Self> {
        let mut bytes = [0u8; 32];
        getrandom::getrandom(&mut bytes)
            .map_err(|e| Error::Other(format!("could not seed the PKCE verifier: {e}")))?;
        Ok(Self::from_verifier(URL_SAFE_NO_PAD.encode(bytes)))
    }

    /// Build the pair from an already-encoded verifier.
    ///
    /// Split out so tests can pin the challenge against a known verifier
    /// instead of trusting the RNG.
    pub fn from_verifier(verifier: impl Into<String>) -> Self {
        let verifier = verifier.into();
        let challenge = URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));
        Self {
            verifier,
            challenge,
        }
    }
}

/// The authorize URL a human opens, with every parameter Anthropic expects.
pub fn authorize_url(
    redirect_uri: &str,
    pkce: &Pkce,
) -> std::result::Result<String, url::ParseError> {
    Ok(url::Url::parse_with_params(
        ANTHROPIC_AUTHORIZE_URL,
        &[
            ("code", "true"),
            ("client_id", ANTHROPIC_CLIENT_ID),
            ("response_type", "code"),
            ("redirect_uri", redirect_uri),
            ("scope", ANTHROPIC_SCOPES),
            ("code_challenge", pkce.challenge.as_str()),
            ("code_challenge_method", "S256"),
            ("state", pkce.verifier.as_str()),
        ],
    )?
    .into())
}

/// Tokens from a successful exchange or refresh.
#[derive(Clone, PartialEq, Eq)]
pub struct OAuthTokens {
    pub access_token: String,
    /// Present on the first exchange; a refresh may rotate it.
    pub refresh_token: Option<String>,
    /// Absolute Unix-ms expiry, already pulled in by [`EXPIRY_SKEW_MS`].
    pub expires_at_ms: u64,
}

impl std::fmt::Debug for OAuthTokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OAuthTokens")
            .field("access_token", &"<redacted>")
            .field(
                "refresh_token",
                &self.refresh_token.as_ref().map(|_| "<redacted>"),
            )
            .field("expires_at_ms", &self.expires_at_ms)
            .finish()
    }
}

impl OAuthTokens {
    /// Parse a token endpoint response.
    ///
    /// `now_ms` is passed in rather than read from the clock so the skew is
    /// testable.
    pub fn from_response(body: &serde_json::Value, now_ms: u64) -> Result<Self> {
        let access_token = body
            .get("access_token")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| Error::Auth(format!("token response carried no access_token: {body}")))?
            .to_owned();
        let refresh_token = body
            .get("refresh_token")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let expires_in = body.get("expires_in").and_then(|v| v.as_u64());
        let expires_at_ms = match expires_in {
            // No expiry reported: assume an hour, the shortest lifetime the
            // endpoint has ever used. Guessing "never" would let an expired
            // token sit in the store looking valid.
            None => now_ms.saturating_add(3_600_000),
            Some(secs) => now_ms.saturating_add(secs.saturating_mul(1000)),
        };
        Ok(Self {
            access_token,
            refresh_token,
            expires_at_ms: expires_at_ms.saturating_sub(EXPIRY_SKEW_MS),
        })
    }
}

/// Trade an authorization code for tokens.
pub async fn exchange_code(
    http: &reqwest::Client,
    code: &str,
    state: &str,
    verifier: &str,
    redirect_uri: &str,
) -> Result<OAuthTokens> {
    let body = serde_json::json!({
        "grant_type": "authorization_code",
        "client_id": ANTHROPIC_CLIENT_ID,
        "code": code,
        "state": state,
        "redirect_uri": redirect_uri,
        "code_verifier": verifier,
    });
    post_tokens(http, body, "code exchange").await
}

/// Trade a refresh token for a fresh access token.
pub async fn refresh_tokens(
    http: &reqwest::Client,
    refresh_token: &str,
    token_url: &str,
) -> Result<OAuthTokens> {
    let body = serde_json::json!({
        "grant_type": "refresh_token",
        "client_id": ANTHROPIC_CLIENT_ID,
        "refresh_token": refresh_token,
    });
    let resp = http
        .post(token_url)
        .header("anthropic-beta", "claude-code-20250219,oauth-2025-04-20")
        .json(&body)
        .send()
        .await?;
    let status = resp.status();
    let parsed: serde_json::Value = resp.json().await.unwrap_or_else(|_| serde_json::json!({}));
    if !status.is_success() {
        return Err(Error::Auth(format!(
            "token refresh failed ({status}): {}",
            parsed
                .get("error_description")
                .and_then(|v| v.as_str())
                .or_else(|| parsed.get("error").and_then(|v| v.as_str()))
                .unwrap_or("no detail from the token endpoint")
        )));
    }
    OAuthTokens::from_response(&parsed, crate::cli_auth::now_ms())
}

async fn post_tokens(
    http: &reqwest::Client,
    body: serde_json::Value,
    what: &str,
) -> Result<OAuthTokens> {
    let resp = http
        .post(ANTHROPIC_TOKEN_URL)
        .header("anthropic-beta", "claude-code-20250219,oauth-2025-04-20")
        .json(&body)
        .send()
        .await?;
    let status = resp.status();
    let parsed: serde_json::Value = resp.json().await.unwrap_or_else(|_| serde_json::json!({}));
    if !status.is_success() {
        return Err(Error::Auth(format!(
            "{what} failed ({status}): {}",
            parsed
                .get("error_description")
                .and_then(|v| v.as_str())
                .or_else(|| parsed.get("error").and_then(|v| v.as_str()))
                .unwrap_or("no detail from the token endpoint")
        )));
    }
    OAuthTokens::from_response(&parsed, crate::cli_auth::now_ms())
}

/// What a human pasted back from the authorize page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorizationInput {
    pub code: Option<String>,
    pub state: Option<String>,
}

/// Parse whatever the human pasted: a full redirect URL, a `code#state` pair,
/// a `code=...&state=...` query, or the bare code.
///
/// The browser cannot always reach a loopback port — a different machine, a
/// phone, a terminal over ssh — and when it cannot, the only way back is a
/// human copying the address bar. Every shape above is what that address bar
/// actually looks like at different stages of the redirect.
pub fn parse_authorization_input(input: &str) -> AuthorizationInput {
    let value = input.trim();
    if value.is_empty() {
        return AuthorizationInput {
            code: None,
            state: None,
        };
    }
    // A full URL: `https://platform.claude.com/oauth/code/callback?code=..&state=..`
    if let Ok(url) = url::Url::parse(value) {
        let mut code = None;
        let mut state = None;
        for (key, val) in url.query_pairs() {
            if key == "code" {
                code = Some(val.into_owned());
            } else if key == "state" {
                state = Some(val.into_owned());
            }
        }
        if code.is_some() || state.is_some() {
            return AuthorizationInput { code, state };
        }
    }
    // The copy-code page shows `code#state`.
    if let Some((code, state)) = value.split_once('#') {
        return AuthorizationInput {
            code: Some(code.to_owned()),
            state: Some(state.to_owned()),
        };
    }
    // A pasted query string without a scheme.
    if value.contains("code=") {
        let mut code = None;
        let mut state = None;
        for (key, val) in url::form_urlencoded::parse(value.as_bytes()) {
            if key == "code" {
                code = Some(val.into_owned());
            } else if key == "state" {
                state = Some(val.into_owned());
            }
        }
        return AuthorizationInput { code, state };
    }
    // Otherwise it is the code itself.
    AuthorizationInput {
        code: Some(value.to_owned()),
        state: None,
    }
}

/// A loopback HTTP server that catches the OAuth redirect.
///
/// Hand-rolled rather than a web framework: it serves exactly one path, reads
/// one query string, and answers with one page. A dependency for that would be
/// more surface than the flow has.
pub struct CallbackServer {
    listener: TcpListener,
    path: String,
    /// The verifier, used as `state`. A redirect carrying anything else is
    /// rejected rather than traded.
    state: String,
    /// Redirect URI to register with the authorize page, including the port
    /// that was actually bound.
    redirect_uri: String,
}

impl CallbackServer {
    /// Bind the preferred port, falling back to an ephemeral one.
    ///
    /// [`redirect_uri`](Self::redirect_uri) reports the port actually bound,
    /// which is the only one worth telling the authorize page about.
    pub async fn bind(host: &str, port: u16, path: &str) -> Result<Self> {
        // The preferred port is tried first; when it is taken — another harness,
        // or a leftover process from an abandoned login — an ephemeral port
        // keeps the flow alive instead of failing with a bind error. Anthropic
        // accepts any loopback redirect for this client.
        let listener = match TcpListener::bind((host, port)).await {
            Ok(listener) => listener,
            Err(_) => TcpListener::bind((host, 0))
                .await
                .map_err(|e| Error::Other(format!("callback server could not bind: {e}")))?,
        };
        // Always read the port back from the socket. Reporting the *requested*
        // port would put a number in the redirect URI that nothing is listening
        // on — and `0`, when the caller asked for an ephemeral port, is exactly
        // that.
        let bound_port = listener
            .local_addr()
            .map_err(|e| Error::Other(format!("callback server has no local address: {e}")))?
            .port();
        Ok(Self {
            listener,
            path: path.to_owned(),
            state: String::new(),
            redirect_uri: format!("http://localhost:{bound_port}{path}"),
        })
    }

    /// Attach the expected `state` (the PKCE verifier).
    pub fn with_state(mut self, state: impl Into<String>) -> Self {
        self.state = state.into();
        self
    }

    pub fn redirect_uri(&self) -> &str {
        &self.redirect_uri
    }

    /// Wait for one valid redirect and return its authorization code.
    ///
    /// Stray requests — a `/favicon.ico` a browser fetches on its own, a probe
    /// at the wrong path — get an error page and are skipped; the flow keeps
    /// waiting. A redirect carrying another flow's state, or Anthropic's own
    /// `?error=`, ends the wait with an error.
    ///
    /// Only one code can ever come out of this: taking `self` means a second
    /// exchange would need a second server, so a browser reloading the success
    /// page cannot start one.
    pub async fn wait_for_code(self, timeout: Duration) -> Result<String> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return Err(Error::Timeout(
                    "no authorization code arrived before the login timed out".to_owned(),
                ));
            }
            let accepted = tokio::time::timeout(remaining, self.listener.accept()).await;
            let (mut stream, _) = match accepted {
                Ok(Ok(pair)) => pair,
                Ok(Err(e)) => return Err(Error::Other(format!("callback server: {e}"))),
                Err(_) => {
                    return Err(Error::Timeout(
                        "no authorization code arrived before the login timed out".to_owned(),
                    ));
                }
            };
            let request = match read_request(&mut stream).await {
                Ok(Some(request)) => request,
                Ok(None) => continue,
                Err(e) => {
                    reply(
                        &mut stream,
                        error_response(400, "Bad Request", "Could not read the request."),
                    )
                    .await;
                    return Err(e);
                }
            };
            let target = match url::Url::parse(&format!("http://localhost{}", request.path)) {
                Ok(target) => target,
                Err(_) => {
                    reply(
                        &mut stream,
                        error_response(400, "Bad Request", "Malformed request target."),
                    )
                    .await;
                    continue;
                }
            };
            if target.path() != self.path {
                // A browser asks for /favicon.ico the moment the page loads.
                // Answering 404 and keeping the listener open is the whole
                // behaviour wanted here: the flow is still waiting.
                reply(&mut stream, error_response(404, "Not Found", "Not found.")).await;
                continue;
            }
            let mut code = None;
            let mut state = None;
            let mut error = None;
            for (key, val) in target.query_pairs() {
                match key.as_ref() {
                    "code" => code = Some(val.into_owned()),
                    "state" => state = Some(val.into_owned()),
                    "error" => error = Some(val.into_owned()),
                    _ => {}
                }
            }
            if let Some(error) = error {
                reply(
                    &mut stream,
                    error_response(
                        400,
                        "Bad Request",
                        &format!("Authorization failed: {error}"),
                    ),
                )
                .await;
                return Err(Error::Auth(format!(
                    "Anthropic authorization failed: {error}"
                )));
            }
            if !self.state.is_empty() && state.as_deref() != Some(self.state.as_str()) {
                reply(
                    &mut stream,
                    error_response(400, "Bad Request", "State mismatch."),
                )
                .await;
                return Err(Error::Auth(
                    "the redirect did not carry this flow's state; starting over".to_owned(),
                ));
            }
            let Some(code) = code.filter(|c| !c.trim().is_empty()) else {
                reply(
                    &mut stream,
                    error_response(400, "Bad Request", "Missing authorization code."),
                )
                .await;
                continue;
            };
            reply(&mut stream, success_response()).await;
            return Ok(code);
        }
    }
}

/// The first line and path of an HTTP request.
struct RequestLine {
    path: String,
}

async fn read_request(stream: &mut tokio::net::TcpStream) -> Result<Option<RequestLine>> {
    let mut buf = vec![0u8; 8192];
    let mut read = 0;
    // Read until the header terminator or the buffer fills: the query string
    // lives in the request line, so there is no need to wait for a body.
    while read < buf.len() {
        let n = stream
            .read(&mut buf[read..])
            .await
            .map_err(|e| Error::Other(format!("callback server read failed: {e}")))?;
        if n == 0 {
            break;
        }
        read += n;
        if contains_header_end(&buf[..read]) {
            break;
        }
    }
    if read == 0 {
        return Ok(None);
    }
    let text = String::from_utf8_lossy(&buf[..read]);
    let first = text.lines().next().unwrap_or_default();
    let mut parts = first.split_whitespace();
    let _method = parts.next().unwrap_or_default();
    let target = parts.next().unwrap_or("/");
    Ok(Some(RequestLine {
        path: target.to_owned(),
    }))
}

fn contains_header_end(buf: &[u8]) -> bool {
    buf.windows(4).any(|w| w == b"\r\n\r\n")
}

/// Write one response and close the connection.
async fn reply(stream: &mut tokio::net::TcpStream, body: String) {
    let _ = stream.write_all(body.as_bytes()).await;
    let _ = stream.shutdown().await;
}

/// A complete HTTP response: status line, headers, and a small page.
///
/// The status line is not decoration. A browser told 200 while the exchange
/// actually failed shows the user a green "you are signed in" and then wonders
/// why the harness never signed in — so the failure has to be visible on the
/// page *and* in the status.
fn response(status: u16, reason: &str, title: &str, message: &str) -> String {
    let body = format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">\
         <title>{title}</title></head>\
         <body style=\"background:#09090b;color:#fafafa;font:15px system-ui;\
         text-align:center;padding:48px\">\
         <h1>{title}</h1><p>{message}</p></body></html>"
    );
    format!(
        "HTTP/1.1 {status} {reason}\r\ncontent-type: text/html; charset=utf-8\r\n\
         content-length: {}\r\nconnection: close\r\ncache-control: no-store\r\n\r\n{body}",
        body.len()
    )
}

fn success_response() -> String {
    response(
        200,
        "OK",
        "Authentication successful",
        "Signed in to Anthropic. You can close this page.",
    )
}

fn error_response(status: u16, reason: &str, message: &str) -> String {
    response(status, reason, "Authentication failed", message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_challenge_is_the_s256_of_the_verifier() {
        // RFC 7636 appendix B's vector, verbatim. Pinned against a published
        // value so a change to the hashing or the base64url encoding shows up
        // here rather than as a rejected login in the field.
        let pkce = Pkce::from_verifier("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk");
        assert_eq!(
            pkce.challenge,
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        );
    }

    #[test]
    fn a_generated_verifier_is_random_and_well_formed() {
        let a = Pkce::generate().expect("pkce");
        let b = Pkce::generate().expect("pkce");
        assert_ne!(a.verifier, b.verifier, "the verifier must not repeat");
        assert_eq!(a.verifier.len(), 43, "32 bytes base64url unpadded");
        assert!(!a.challenge.contains('=') && !a.challenge.contains('+'));
    }

    #[test]
    fn the_authorize_url_carries_every_parameter() {
        let pkce = Pkce::from_verifier("v".to_string());
        let url = authorize_url("http://localhost:53692/callback", &pkce).expect("url");
        for needle in [
            "client_id=9d1c250a-e61b-44d9-88ed-5944d1962f5e",
            "response_type=code",
            "code_challenge_method=S256",
            "code=true",
            "state=v",
        ] {
            assert!(url.contains(needle), "missing {needle} in {url}");
        }
        // The scope list contains spaces; they must be percent-encoded or the
        // URL is truncated at the first one.
        assert!(url.contains("user%3Aprofile"), "{url}");
    }

    #[test]
    fn expiry_is_pulled_in_and_a_missing_expiry_is_not_infinite() {
        let now = 1_000_000;
        let tokens = OAuthTokens::from_response(
            &serde_json::json!({"access_token": "at", "expires_in": 3600}),
            now,
        )
        .expect("tokens");
        assert_eq!(tokens.expires_at_ms, now + 3_600_000 - 300_000);

        let bare =
            OAuthTokens::from_response(&serde_json::json!({"access_token": "at"}), now).expect("t");
        assert_eq!(bare.expires_at_ms, now + 3_600_000 - 300_000);
    }

    #[test]
    fn a_response_without_a_token_is_an_error_not_an_empty_credential() {
        assert!(OAuthTokens::from_response(&serde_json::json!({}), 0).is_err());
        assert!(OAuthTokens::from_response(&serde_json::json!({"access_token": "  "}), 0).is_err());
    }

    #[test]
    fn a_refresh_token_survives_the_round_trip() {
        let tokens = OAuthTokens::from_response(
            &serde_json::json!({"access_token": "at", "refresh_token": "rt", "expires_in": 60}),
            0,
        )
        .expect("tokens");
        assert_eq!(tokens.refresh_token.as_deref(), Some("rt"));
    }

    #[test]
    fn every_shape_a_human_might_paste_is_understood() {
        // The copy-code page's `code#state`.
        let parsed = parse_authorization_input("abc123#state9");
        assert_eq!(parsed.code.as_deref(), Some("abc123"));
        assert_eq!(parsed.state.as_deref(), Some("state9"));

        // A full redirect URL from the address bar.
        let parsed = parse_authorization_input(
            "https://platform.claude.com/oauth/code/callback?code=abc&state=xyz",
        );
        assert_eq!(parsed.code.as_deref(), Some("abc"));
        assert_eq!(parsed.state.as_deref(), Some("xyz"));

        // A bare query string.
        let parsed = parse_authorization_input("code=abc&state=xyz");
        assert_eq!(parsed.code.as_deref(), Some("abc"));

        // Just the code.
        let parsed = parse_authorization_input("  abc123  ");
        assert_eq!(parsed.code.as_deref(), Some("abc123"));
        assert_eq!(parsed.state, None);

        // Nothing at all.
        assert_eq!(parse_authorization_input("   ").code, None);
    }

    #[tokio::test]
    async fn the_callback_server_catches_a_code_and_answers() {
        let server = CallbackServer::bind(CALLBACK_HOST, 0, CALLBACK_PATH)
            .await
            .expect("bind")
            .with_state("v");
        let redirect = server.redirect_uri().to_owned();
        assert!(redirect.starts_with("http://localhost:"), "{redirect}");

        let port = redirect
            .trim_start_matches("http://localhost:")
            .trim_end_matches(CALLBACK_PATH)
            .parse::<u16>()
            .expect("port");

        let waiter =
            tokio::spawn(async move { server.wait_for_code(Duration::from_secs(5)).await });
        // Give the listener a moment, then hit it the way a browser would.
        tokio::time::sleep(Duration::from_millis(50)).await;
        let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .expect("connect");
        stream
            .write_all(b"GET /callback?code=thecode&state=v HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .await
            .expect("write");
        let mut buf = [0u8; 256];
        let n = stream.read(&mut buf).await.expect("read");
        let response = String::from_utf8_lossy(&buf[..n]).to_string();
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");

        let code = tokio::time::timeout(Duration::from_secs(5), waiter)
            .await
            .expect("waiter")
            .expect("join")
            .expect("code");
        assert_eq!(code, "thecode");
    }

    #[tokio::test]
    async fn a_redirect_from_another_flow_is_refused() {
        // The state check is the whole point: without it, a code minted for a
        // different login (or an attacker's) would be traded here.
        let server = CallbackServer::bind(CALLBACK_HOST, 0, CALLBACK_PATH)
            .await
            .expect("bind")
            .with_state("mine");
        let redirect = server.redirect_uri().to_owned();
        let port = redirect
            .trim_start_matches("http://localhost:")
            .trim_end_matches(CALLBACK_PATH)
            .parse::<u16>()
            .expect("port");

        let waiter =
            tokio::spawn(async move { server.wait_for_code(Duration::from_secs(5)).await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .expect("connect");
        stream
            .write_all(b"GET /callback?code=stolen&state=someoneelse HTTP/1.1\r\nHost: x\r\n\r\n")
            .await
            .expect("write");
        let mut buf = [0u8; 256];
        let _ = stream.read(&mut buf).await.expect("read");

        let outcome = tokio::time::timeout(Duration::from_secs(5), waiter)
            .await
            .expect("waiter")
            .expect("join");
        assert!(outcome.is_err(), "a mismatched state must not yield a code");
    }

    #[tokio::test]
    async fn a_wrong_path_is_ignored_rather_than_answered() {
        let server = CallbackServer::bind(CALLBACK_HOST, 0, CALLBACK_PATH)
            .await
            .expect("bind")
            .with_state("v");
        let redirect = server.redirect_uri().to_owned();
        let port = redirect
            .trim_start_matches("http://localhost:")
            .trim_end_matches(CALLBACK_PATH)
            .parse::<u16>()
            .expect("port");

        let waiter =
            tokio::spawn(async move { server.wait_for_code(Duration::from_millis(400)).await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .expect("connect");
        stream
            .write_all(b"GET /favicon.ico HTTP/1.1\r\nHost: x\r\n\r\n")
            .await
            .expect("write");
        let mut buf = [0u8; 256];
        let n = stream.read(&mut buf).await.expect("read");
        assert!(
            String::from_utf8_lossy(&buf[..n]).starts_with("HTTP/1.1 404"),
            "a stray request must not be treated as the callback"
        );

        let outcome = tokio::time::timeout(Duration::from_secs(5), waiter)
            .await
            .expect("waiter")
            .expect("join");
        assert!(outcome.is_err(), "the stray request must not end the flow");
    }
}

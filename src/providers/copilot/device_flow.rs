//! GitHub's OAuth device flow, as Copilot sign-in uses it.
//!
//! The human approves on any browser with a short code, while this side
//! polls GitHub until the code is granted, lapses or is refused. Kept apart
//! from the provider because it is GitHub's protocol, not Copilot's: nothing
//! here knows about runtime state, credential storage or the chat API.

use super::credentials::exchange_error_message;
use super::wire::COPILOT_USER_AGENT;
use crate::error::{Error, Result};
use crate::providers::http;
use std::time::Duration;

/// GitHub's OAuth app id for the Copilot device flow.
const DEVICE_FLOW_CLIENT_ID: &str = "Iv1.b507a08c87ecfe98";

/// Scope requested while the human approves.
const DEVICE_FLOW_SCOPE: &str = "read:user";

/// A started device flow: what to show the human, and how long it lives.
#[derive(Debug, Clone)]
pub struct DeviceFlow {
    pub device_code: String,
    pub user_code: String,
    pub verification_uri: String,
    pub interval: Duration,
    pub expires_in: Duration,
}

/// What one poll of the token endpoint said.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceFlowPoll {
    /// Not approved yet; poll again after this long.
    Pending(Duration),
    /// GitHub is rate-limiting; back off by this much on top.
    SlowDown(Duration),
    /// Approved — a GitHub OAuth token.
    Authorized(String),
    /// The code lapsed or was refused.
    Failed(String),
}

/// Derive GitHub's web base from its API base.
/// `https://api.github.com` serves the flow; `https://github.com` hosts it.
pub(super) fn device_web_base(github_api_url: &str) -> String {
    let trimmed = github_api_url.trim_end_matches('/');
    match trimmed.strip_prefix("https://api.") {
        Some(rest) => format!("https://{rest}"),
        None => trimmed.to_owned(),
    }
}

/// Ask GitHub for a device code the human can type into any browser.
pub(super) async fn start_device_flow(
    http: &reqwest::Client,
    github_api_url: &str,
) -> Result<DeviceFlow> {
    let url = http::join_url(&device_web_base(github_api_url), "/login/device/code")?;
    let resp = http
        .post(url)
        .header("Accept", "application/json")
        .header("User-Agent", COPILOT_USER_AGENT)
        .form(&[
            ("client_id", DEVICE_FLOW_CLIENT_ID),
            ("scope", DEVICE_FLOW_SCOPE),
        ])
        .send()
        .await?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    let body: serde_json::Value =
        serde_json::from_str(text.trim()).unwrap_or(serde_json::Value::Null);
    if !status.is_success() {
        return Err(Error::Auth(format!(
            "GitHub device flow could not start ({status}): {}",
            exchange_error_message(&body, &text)
        )));
    }
    parse_device_flow_response(&body)
}

/// Read a device-code response into what the human needs to see.
///
/// Split out of [`start_device_flow`] so the parsing is testable without a
/// server: GitHub's response is the part that can be surprising, and it is
/// worth pinning.
fn parse_device_flow_response(body: &serde_json::Value) -> Result<DeviceFlow> {
    let field = |key: &str| {
        body.get(key)
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    let required = |key: &str| {
        field(key).ok_or_else(|| Error::Auth(format!("device flow response missing '{key}'")))
    };
    Ok(DeviceFlow {
        device_code: required("device_code")?,
        user_code: required("user_code")?,
        verification_uri: required("verification_uri")?,
        interval: Duration::from_secs(
            body.get("interval")
                .and_then(|v| v.as_u64())
                .unwrap_or(5)
                .max(1),
        ),
        expires_in: Duration::from_secs(
            body.get("expires_in")
                .and_then(|v| v.as_u64())
                .unwrap_or(900),
        ),
    })
}

/// One poll of the device-flow token endpoint.
pub(super) async fn poll_device_flow(
    http: &reqwest::Client,
    github_api_url: &str,
    device_code: &str,
) -> Result<DeviceFlowPoll> {
    let url = http::join_url(
        &device_web_base(github_api_url),
        "/login/oauth/access_token",
    )?;
    let resp = http
        .post(url)
        .header("Accept", "application/json")
        .header("User-Agent", COPILOT_USER_AGENT)
        .form(&[
            ("client_id", DEVICE_FLOW_CLIENT_ID),
            ("device_code", device_code),
            ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
        ])
        .send()
        .await?;
    let text = resp.text().await.unwrap_or_default();
    let body: serde_json::Value =
        serde_json::from_str(text.trim()).unwrap_or(serde_json::Value::Null);
    if let Some(token) = body
        .get("access_token")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Ok(DeviceFlowPoll::Authorized(token.to_owned()));
    }
    Ok(
        match body.get("error").and_then(|v| v.as_str()).unwrap_or("") {
            "authorization_pending" => DeviceFlowPoll::Pending(Duration::from_secs(5)),
            "slow_down" => DeviceFlowPoll::SlowDown(Duration::from_secs(5)),
            "expired_token" => DeviceFlowPoll::Failed("the device code expired".to_owned()),
            "access_denied" => DeviceFlowPoll::Failed("the sign-in was denied".to_owned()),
            other => DeviceFlowPoll::Failed(if other.is_empty() {
                exchange_error_message(&body, &text)
            } else {
                other.to_owned()
            }),
        },
    )
}

#[cfg(test)]
mod device_flow_tests {
    use super::*;

    #[test]
    fn the_web_base_is_derived_from_the_api_base() {
        assert_eq!(
            device_web_base("https://api.github.com"),
            "https://github.com"
        );
        assert_eq!(
            device_web_base("https://api.github.com/"),
            "https://github.com"
        );
        // An Enterprise base that is not under api. is used as it stands.
        assert_eq!(
            device_web_base("https://git.corp.com"),
            "https://git.corp.com"
        );
    }

    #[test]
    fn a_device_flow_has_everything_the_human_needs() {
        let body = serde_json::json!({
            "device_code": "dc",
            "user_code": "WXYZ-1234",
            "verification_uri": "https://github.com/login/device",
            "interval": 5,
            "expires_in": 900
        });
        let flow = parse_device_flow_response(&body).expect("flow");
        assert_eq!(flow.device_code, "dc");
        assert_eq!(flow.user_code, "WXYZ-1234");
        assert_eq!(flow.verification_uri, "https://github.com/login/device");
        assert_eq!(flow.interval, Duration::from_secs(5));
        assert_eq!(flow.expires_in, Duration::from_secs(900));
    }

    #[test]
    fn a_missing_code_is_an_error_not_a_blank_screen() {
        // A human shown an empty code cannot sign in, and would have no way to
        // tell a broken response from a broken browser.
        let body = serde_json::json!({"device_code": "dc"});
        let err = parse_device_flow_response(&body).expect_err("must fail");
        assert!(
            err.to_string().contains("user_code"),
            "the error should name the missing field, got: {err}"
        );
    }

    #[test]
    fn a_zero_interval_is_raised_so_polling_cannot_spin() {
        let body = serde_json::json!({
            "device_code": "dc",
            "user_code": "WC",
            "verification_uri": "https://github.com/login/device",
            "interval": 0
        });
        let flow = parse_device_flow_response(&body).expect("flow");
        assert_eq!(flow.interval, Duration::from_secs(1));
    }
}

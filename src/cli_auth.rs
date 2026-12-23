//! Shared helpers for CLI-driven authentication flows.
//!
//! Harnesses can call [`crate::AuthProvider::login`] to launch a provider's
//! official CLI (e.g. `copilot login` or `claude auth login`), let the user
//! complete the browser/device-code flow, and then automatically import the
//! resulting credentials into Scoville's unified chat API.

use crate::redact::redacted_debug;
use crate::{Error, LoginOptions, Result};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::Stdio,
    sync::{Arc, RwLock},
    time::Duration,
};
use tokio::io::{AsyncReadExt, BufReader};

/// A credential discovered from a CLI's environment, config file, or keychain.
#[derive(Clone)]
pub struct CliCredential {
    /// Token value (API/OAuth token, or a token exchanged for an API session).
    pub token: String,
    /// Where the token was found (for diagnostics and `auth_status` details).
    pub source: String,
    /// Expiry in Unix milliseconds, if known.
    pub expires_at_ms: Option<u64>,
    /// Refresh token, if the CLI credential store provides one.
    pub refresh_token: Option<String>,
    /// Optional user/subscription label reported by the CLI.
    pub user: Option<String>,
    /// Optional API endpoint discovered alongside the token (e.g. Copilot `proxy-ep`).
    pub endpoint: Option<String>,
}

redacted_debug!(CliCredential {
    token = always,
    source,
    expires_at_ms,
    refresh_token = optional,
    user,
    endpoint,
});

impl CliCredential {
    /// Start a credential from a token and where it was found.
    ///
    /// Expiry, refresh token, user and endpoint stay unset until the caller
    /// discovers them; see the `with_*` builders.
    pub fn new(token: impl Into<String>, source: impl Into<String>) -> Self {
        Self {
            token: token.into(),
            source: source.into(),
            expires_at_ms: None,
            refresh_token: None,
            user: None,
            endpoint: None,
        }
    }

    /// True when a known expiry is within 60 seconds of now (or already passed).
    pub fn is_expired(&self) -> bool {
        self.expires_at_ms
            .is_some_and(|expires_at| expires_at <= now_ms() + 60_000)
    }

    /// Record the expiry as Unix milliseconds.
    pub fn with_expiry_ms(mut self, expires_at_ms: u64) -> Self {
        self.expires_at_ms = Some(expires_at_ms);
        self
    }

    /// Record the expiry as Unix seconds, converting to milliseconds.
    ///
    /// Saturates rather than overflowing, so a garbage expiry from a CLI cannot
    /// wrap into a date that looks valid.
    pub fn with_expiry_secs(mut self, expires_at_secs: u64) -> Self {
        self.expires_at_ms = Some(expires_at_secs.saturating_mul(1000));
        self
    }

    /// Attach a refresh token, when the CLI's credential store exposes one.
    pub fn with_refresh_token(mut self, token: impl Into<String>) -> Self {
        self.refresh_token = Some(token.into());
        self
    }

    /// Attach the user or subscription label reported by the CLI.
    pub fn with_user(mut self, user: impl Into<String>) -> Self {
        self.user = Some(user.into());
        self
    }

    /// Attach an API endpoint discovered with the token (e.g. Copilot `proxy-ep`).
    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = Some(endpoint.into());
        self
    }
}

/// Current Unix time in milliseconds, or `0` if the system clock is before
/// the epoch. Callers comparing against [`CliCredential::expires_at_ms`] treat
/// `0` as "no usable clock", never as a real instant.
pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Resolve the user's home directory from `HOME` or `USERPROFILE`.
pub fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
}

/// Read a non-empty trimmed environment variable.
pub fn env_var(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

/// Captured output of a CLI invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliOutput {
    /// Exit status, or `None` when the process could not be started at all.
    pub status: Option<i32>,
    /// Captured standard output.
    pub stdout: String,
    /// Captured standard error.
    pub stderr: String,
}

impl CliOutput {
    /// True when the process ran and exited with status 0.
    pub fn success(&self) -> bool {
        self.status == Some(0)
    }

    /// Human-readable combined output for login messages and errors.
    pub fn combined(&self) -> String {
        [self.stdout.trim(), self.stderr.trim()]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Locate an executable from an explicit path/env override or search `PATH`.
///
/// Multi-component paths are used verbatim when they exist; bare names are
/// searched across `PATH`.
pub fn find_executable(
    specified: Option<PathBuf>,
    env_var_name: Option<&str>,
    names: &[&str],
) -> Option<PathBuf> {
    if let Some(path) = specified {
        if path.components().count() > 1 {
            return path.exists().then_some(path);
        }
        if let Some(found) = find_in_path(&path) {
            return Some(found);
        }
    }
    if let Some(env_name) = env_var_name
        && let Some(path) = env_var(env_name).map(PathBuf::from)
    {
        if path.components().count() > 1 {
            if let Some(found) = path.exists().then_some(path) {
                return Some(found);
            }
        } else if let Some(found) = find_in_path(&path) {
            return Some(found);
        }
    }
    for name in names {
        if let Some(found) = find_in_path(&PathBuf::from(name)) {
            return Some(found);
        }
    }
    None
}

fn find_in_path(bin: &Path) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join(bin))
            .find(|candidate| candidate.is_file())
    })
}

/// Run a CLI command, capturing stdout/stderr with a bounded timeout.
///
/// When `interactive` is true, stdin is inherited so the user can answer CLI
/// prompts (such as pasting an authorization code).
pub async fn run_cli_command(
    program: &Path,
    args: &[String],
    interactive: bool,
    timeout: Duration,
) -> Result<CliOutput> {
    let mut child = tokio::process::Command::new(program)
        .args(args)
        .stdin(if interactive {
            Stdio::inherit()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| Error::Auth(format!("failed to launch '{}': {e}", program.display())))?;

    let mut stdout = child.stdout.take().map(BufReader::new);
    let mut stderr = child.stderr.take().map(BufReader::new);
    let stdout_task = tokio::spawn(async move {
        let mut text = String::new();
        if let Some(reader) = stdout.as_mut() {
            let _ = reader.read_to_string(&mut text).await;
        }
        text
    });
    let stderr_task = tokio::spawn(async move {
        let mut text = String::new();
        if let Some(reader) = stderr.as_mut() {
            let _ = reader.read_to_string(&mut text).await;
        }
        text
    });

    let wait = tokio::time::timeout(timeout, child.wait()).await;
    match wait {
        Ok(Ok(status)) => Ok(CliOutput {
            status: status.code(),
            stdout: stdout_task.await.unwrap_or_default(),
            stderr: stderr_task.await.unwrap_or_default(),
        }),
        Ok(Err(e)) => Err(Error::Auth(format!(
            "CLI '{}' failed: {e}",
            program.display()
        ))),
        Err(_) => {
            child.kill().await.ok();
            let stdout = tokio::time::timeout(Duration::from_millis(200), stdout_task)
                .await
                .ok()
                .and_then(|res| res.ok())
                .unwrap_or_default();
            let stderr = tokio::time::timeout(Duration::from_millis(200), stderr_task)
                .await
                .ok()
                .and_then(|res| res.ok())
                .unwrap_or_default();
            let output = [stdout.trim(), stderr.trim()]
                .into_iter()
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join("\n");
            let suffix = if output.is_empty() {
                String::new()
            } else {
                format!("\nOutput so far:\n{output}")
            };
            Err(Error::Timeout(format!(
                "CLI '{}' did not finish within {timeout:?}{suffix}",
                program.display()
            )))
        }
    }
}

/// Run a short, non-interactive helper command and return trimmed stdout on success.
pub async fn run_cli_stdout(program: &str, args: &[&str], timeout: Duration) -> Option<String> {
    let output = tokio::time::timeout(timeout, async {
        tokio::process::Command::new(program)
            .args(args)
            .stdin(Stdio::null())
            .output()
            .await
    })
    .await
    .ok()?
    .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    (!text.is_empty()).then_some(text)
}

/// Timeout for quick credential probes (keychain lookups, `gh auth token`,
/// CLI version checks). A probe must never stall credential discovery.
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(2);

/// Run a short secret-printing helper and return its trimmed stdout, or
/// `None` when the command is missing, fails, or prints nothing — honest
/// degradation: a failed probe simply means "no credential here".
pub async fn probe_secret(program: &str, args: &[&str]) -> Option<String> {
    run_cli_stdout(program, args, PROBE_TIMEOUT).await
}

/// Read a secret from the macOS keychain via `security find-generic-password`.
/// Returns `None` off macOS (no `security` binary) or when the lookup fails.
pub async fn keychain_secret(service: &str) -> Option<String> {
    probe_secret("security", &["find-generic-password", "-s", service, "-w"]).await
}

/// Poll `check` until credentials become available or `timeout` elapses.
pub async fn wait_for_credentials<T, F, Fut>(
    interval: Duration,
    timeout: Duration,
    mut check: F,
) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Option<T>>,
{
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        if let Some(value) = check().await {
            return Ok(value);
        }
        let now = tokio::time::Instant::now();
        if now >= deadline {
            return Err(Error::Timeout(
                "credentials did not become available before the timeout elapsed".to_owned(),
            ));
        }
        tokio::time::sleep(interval.min(deadline - now)).await;
    }
}

/// Build the error returned when a login CLI command exits non-zero,
/// appending its combined stdout/stderr when present.
pub fn cli_command_error(output: &CliOutput, label: &str) -> Error {
    let suffix = if output.combined().is_empty() {
        String::new()
    } else {
        format!("\n{}", output.combined())
    };
    Error::Auth(format!("`{label}` exited with {:?}{suffix}", output.status))
}

/// A resolved CLI login command: the binary to run, its arguments, and the
/// human-readable label used when the command fails.
#[derive(Debug, Clone)]
pub struct CliSpawn {
    pub binary: PathBuf,
    pub args: Vec<String>,
    pub label: String,
}

/// Outcome of the wait phase of [`run_cli_login`].
#[derive(Debug)]
pub enum CliLoginOutcome<T> {
    /// `discover` produced a credential before the deadline.
    Found(T),
    /// The login deadline had already elapsed when the wait phase began —
    /// the login command consumed all of it.
    Expired,
    /// The wait phase ran its full course with no credential.
    TimedOut,
}

/// Run the shared CLI-login choreography: spawn the login command when one
/// was resolved, then poll `discover` until a credential appears or the
/// login deadline (measured from when this call starts) passes.
///
/// Hard failures of the login command itself (non-zero exit, timeout, IO)
/// propagate as `Err`; credential absence is reported through
/// [`CliLoginOutcome`], not as an error.
pub async fn run_cli_login<T, D, DF>(
    settings: &CliLoginSettings,
    spawn: Option<CliSpawn>,
    discover: D,
) -> Result<CliLoginOutcome<T>>
where
    D: FnMut() -> DF,
    DF: std::future::Future<Output = Option<T>>,
{
    let deadline = tokio::time::Instant::now() + settings.login_timeout;
    if let Some(spawn) = spawn {
        let output = run_cli_command(
            &spawn.binary,
            &spawn.args,
            settings.interactive,
            settings.login_timeout,
        )
        .await?;
        if !output.success() {
            return Err(cli_command_error(&output, &spawn.label));
        }
    }
    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
    if remaining.is_zero() {
        return Ok(CliLoginOutcome::Expired);
    }
    match wait_for_credentials(settings.poll_interval, remaining, discover).await {
        Ok(value) => Ok(CliLoginOutcome::Found(value)),
        Err(_) => Ok(CliLoginOutcome::TimedOut),
    }
}

/// Spawn a background login task and route its outcome.
///
/// Both subscription providers launch browser/device-code flows that outlive
/// the `login` call itself: the human approves in their browser while the
/// provider hands back a `LoginAction`. The spawned task must not be where
/// failures go to die — on success the credential goes to `store`, and on
/// failure the error text lands in `login_error` so the next `auth_status`
/// reports it instead of it vanishing.
pub fn spawn_login_task<S, F, Fut>(login_error: Arc<RwLock<Option<String>>>, store: S, flow: F)
where
    S: FnOnce(CliCredential) -> Option<String> + Send + 'static,
    F: FnOnce() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = Result<CliCredential>> + Send + 'static,
{
    tokio::spawn(async move {
        let error_text = match flow().await {
            Ok(credential) => store(credential),
            Err(error) => Some(error.to_string()),
        };
        if let Some(message) = error_text
            && let Ok(mut guard) = login_error.write()
        {
            *guard = Some(message);
        }
    });
}

/// Read and parse a UTF-8 JSON file; missing or invalid files return `None`.
pub fn read_json_file(path: &Path) -> Option<serde_json::Value> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

/// Write a JSON file readable only by its owner (`0o600` on Unix), atomically.
///
/// Credential files hold live tokens; a temp file in the same directory plus
/// rename avoids both a world-readable window and a truncated file on crash.
pub fn write_private_json_file(path: &Path, value: &serde_json::Value) -> Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("credentials.json");
    let temp = parent.join(format!(".{file_name}.scoville-{}.tmp", now_ms()));
    let text = serde_json::to_string_pretty(value)?;

    let write = || -> std::io::Result<()> {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&temp)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        std::fs::rename(&temp, path)
    };

    let result = write();
    if result.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    result.map_err(|e| {
        Error::Auth(format!(
            "failed to write credentials to '{}': {e}",
            path.display()
        ))
    })
}

/// Return the first non-empty string value in a JSON object map.
pub fn first_string_in_map(value: &serde_json::Value, keys: &[&str]) -> Option<String> {
    let map = value.as_object()?;
    keys.iter()
        .filter_map(|key| map.get(*key))
        .filter_map(|v| v.as_str())
        .map(str::trim)
        .find(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Follow a path of object keys and return the final string value.
pub fn nested_string<'a>(value: &'a serde_json::Value, keys: &[&str]) -> Option<&'a str> {
    let mut current = value;
    for key in keys {
        current = current.get(*key)?;
    }
    current.as_str().map(str::trim).filter(|s| !s.is_empty())
}

/// Scan a list of JSON objects for the first non-empty string among `keys`.
pub fn first_string_in_objects(value: &serde_json::Value, keys: &[&str]) -> Option<String> {
    let objects = value.as_array()?;
    for obj in objects {
        if let Some(found) = first_string_in_map(obj, keys) {
            return Some(found);
        }
    }
    None
}

/// Read login options commonly used by CLI-driven auth flows.
pub struct CliLoginSettings {
    /// Whether a spawned CLI may inherit the harness's stdin.
    pub interactive: bool,
    /// Whether a human is present to act on a URL the flow returns.
    pub human_present: bool,
    /// Whether to spawn the CLI as a child process (default `true`).
    pub spawn: bool,
    /// Arguments to pass to the CLI, from `login_args` plus the flag shorthands.
    pub extra_args: Vec<String>,
    /// Host override from the `host` option, if given.
    pub host: Option<String>,
    /// How long to wait for login before giving up.
    pub login_timeout: Duration,
    /// Delay between polls while waiting for the CLI to finish.
    pub poll_interval: Duration,
}

/// Boolean `extra` options that map straight onto a CLI flag when set.
const FLAG_OPTIONS: &[(&str, &str)] = &[
    ("sso", "--sso"),
    ("device_code", "--device-code"),
    ("web_flow", "--web-flow"),
    ("console", "--console"),
];

fn extra_bool(extra: &BTreeMap<String, serde_json::Value>, key: &str) -> Option<bool> {
    extra.get(key).and_then(|v| v.as_bool())
}

fn extra_str<'a>(extra: &'a BTreeMap<String, serde_json::Value>, key: &str) -> Option<&'a str> {
    extra.get(key).and_then(|v| v.as_str())
}

fn extra_millis(extra: &BTreeMap<String, serde_json::Value>, key: &str) -> Option<Duration> {
    extra
        .get(key)
        .and_then(|v| v.as_u64())
        .map(Duration::from_millis)
}

impl CliLoginSettings {
    /// Build the settings from [`LoginOptions`], filling gaps with `default_timeout`.
    ///
    /// Unknown keys in `extra` are ignored, so a harness can send options a
    /// particular provider does not use.
    pub fn from_options(options: &LoginOptions, default_timeout: Duration) -> Self {
        let spawn = extra_bool(&options.extra, "spawn").unwrap_or(true);
        let mut extra_args: Vec<String> = options
            .extra
            .get("login_args")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        if let Some(email) = extra_str(&options.extra, "email") {
            extra_args.push("--email".to_owned());
            extra_args.push(email.to_owned());
        }
        for (key, flag) in FLAG_OPTIONS {
            if extra_bool(&options.extra, key).unwrap_or(false) {
                extra_args.push((*flag).to_owned());
            }
        }
        let host = extra_str(&options.extra, "host").map(str::to_owned);
        let login_timeout = extra_millis(&options.extra, "timeout_ms").unwrap_or(default_timeout);
        let poll_interval =
            extra_millis(&options.extra, "poll_interval_ms").unwrap_or(Duration::from_millis(500));

        Self {
            interactive: options.interactive,
            // `interactive` historically meant both, so it still implies a
            // human is at the keyboard.
            human_present: options.interactive || options.human_present,
            spawn,
            extra_args,
            host,
            login_timeout,
            poll_interval,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn settings(extra: serde_json::Value) -> CliLoginSettings {
        let options: LoginOptions =
            serde_json::from_value(json!({ "interactive": true, "extra": extra }))
                .expect("login options");
        CliLoginSettings::from_options(&options, Duration::from_secs(180))
    }

    #[test]
    fn login_settings_falls_back_to_defaults() {
        let s = settings(json!({}));
        assert!(s.spawn);
        assert!(s.extra_args.is_empty());
        assert_eq!(s.host, None);
        assert_eq!(s.login_timeout, Duration::from_secs(180));
        assert_eq!(s.poll_interval, Duration::from_millis(500));
    }

    /// The two flags are independent: `interactive` is about a child process's
    /// stdin, `human_present` is about whether someone can act on a URL.
    #[test]
    fn a_human_may_be_present_without_inheriting_stdin() {
        let options = LoginOptions {
            interactive: false,
            human_present: true,
            extra: BTreeMap::new(),
        };
        let s = CliLoginSettings::from_options(&options, Duration::from_secs(180));
        assert!(!s.interactive, "stdin must not be inherited");
        assert!(s.human_present, "a URL still needs someone to open it");
    }

    #[test]
    fn interactive_still_implies_a_human_is_at_the_keyboard() {
        let options = LoginOptions {
            interactive: true,
            human_present: false,
            extra: BTreeMap::new(),
        };
        let s = CliLoginSettings::from_options(&options, Duration::from_secs(180));
        assert!(s.human_present);
    }

    #[test]
    fn login_settings_maps_flag_options_to_cli_args() {
        let s = settings(json!({
            "sso": true, "device_code": true, "web_flow": true, "console": true
        }));
        assert_eq!(
            s.extra_args,
            vec!["--sso", "--device-code", "--web-flow", "--console"]
        );
    }

    #[test]
    fn login_settings_ignores_false_and_non_boolean_flags() {
        let s = settings(json!({ "sso": false, "device_code": "yes" }));
        assert!(s.extra_args.is_empty());
    }

    #[test]
    fn login_settings_reads_email_host_and_timeouts() {
        let s = settings(json!({
            "email": "mike@example.com",
            "host": "proxy.internal",
            "timeout_ms": 30_000,
            "poll_interval_ms": 50,
            "spawn": false,
            "unrecognized": { "nested": true }
        }));
        assert_eq!(s.extra_args, vec!["--email", "mike@example.com"]);
        assert_eq!(s.host.as_deref(), Some("proxy.internal"));
        assert_eq!(s.login_timeout, Duration::from_secs(30));
        assert_eq!(s.poll_interval, Duration::from_millis(50));
        assert!(!s.spawn);
    }

    #[tokio::test]
    async fn run_cli_command_captures_output() {
        let mut args = vec!["-c".to_owned()];
        #[cfg(unix)]
        args.push("printf 'hello'; printf 'oops' >&2".to_owned());
        #[cfg(windows)]
        args.push("Write-Host hello".to_owned());

        let output = run_cli_command(
            &PathBuf::from(if cfg!(windows) { "cmd" } else { "sh" }),
            &args,
            false,
            Duration::from_secs(5),
        )
        .await
        .expect("command");
        assert!(output.success());
        assert!(output.combined().contains("hello"));
    }

    #[tokio::test]
    async fn probe_secret_trims_success_and_degrades_to_none() {
        #[cfg(unix)]
        {
            let ok = probe_secret("sh", &["-c", "printf '  gho_example \n'"]).await;
            assert_eq!(ok.as_deref(), Some("gho_example"));
            assert_eq!(probe_secret("sh", &["-c", "exit 3"]).await, None);
        }
        #[cfg(windows)]
        {
            let ok = probe_secret("cmd", &["/c", "echo gho_example"]).await;
            assert_eq!(ok.as_deref(), Some("gho_example"));
            assert_eq!(probe_secret("cmd", &["/c", "exit 3"]).await, None);
        }
        // A missing binary is not an error, just "no credential here".
        assert_eq!(
            probe_secret("scoville-definitely-missing-binary", &[]).await,
            None
        );
    }

    #[tokio::test]
    async fn wait_for_credentials_polls_until_present() {
        let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = attempts.clone();
        let value = wait_for_credentials(
            Duration::from_millis(5),
            Duration::from_secs(1),
            move || {
                let counter = counter.clone();
                async move {
                    if counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst) >= 2 {
                        Some("ready")
                    } else {
                        None
                    }
                }
            },
        )
        .await
        .expect("credentials");
        assert_eq!(value, "ready");
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn spawn_login_task_routes_successes_and_surfaces_failures() {
        let login_error = Arc::new(RwLock::new(None));

        // Success: the credential reaches `store` and nothing is recorded.
        let stored = Arc::new(RwLock::new(None));
        let store_sink = stored.clone();
        let check_sink = stored.clone();
        spawn_login_task(
            login_error.clone(),
            move |credential| {
                if let Ok(mut guard) = store_sink.write() {
                    *guard = Some(credential.source);
                }
                None
            },
            || async { Ok(CliCredential::new("tok", "test source")) },
        );
        let source = wait_for_credentials(
            Duration::from_millis(5),
            Duration::from_secs(5),
            move || {
                let check_sink = check_sink.clone();
                async move { check_sink.read().ok().and_then(|guard| guard.clone()) }
            },
        )
        .await
        .expect("store ran");
        assert_eq!(source, "test source");
        assert!(login_error.read().unwrap().is_none());

        // Failure: the error text lands in `login_error` instead of vanishing.
        spawn_login_task(
            login_error.clone(),
            |_| None,
            || async { Err(Error::Auth("the device code expired".to_owned())) },
        );
        let check_error = login_error.clone();
        let recorded = wait_for_credentials(
            Duration::from_millis(5),
            Duration::from_secs(5),
            move || {
                let check_error = check_error.clone();
                async move { check_error.read().ok().and_then(|guard| guard.clone()) }
            },
        )
        .await
        .expect("failure recorded");
        assert!(recorded.contains("the device code expired"));
    }

    #[test]
    fn first_string_in_map_returns_first_flat_candidate() {
        // Blank values are skipped and matches are trimmed.
        let obj = json!({"oauth_token": "   ", "github_token": " gho_example "});
        assert_eq!(
            first_string_in_map(&obj, &["oauth_token", "github_token"]),
            Some("gho_example".to_owned())
        );
    }

    #[test]
    fn first_string_in_map_is_flat_and_does_not_descend() {
        // Nested token maps belong to the provider that owns their layout
        // (see CopilotProvider::github_token_from_copilot_config), not here.
        let nested = json!({"copilotTokens": {"github.com": "gho_example"}});
        assert_eq!(
            first_string_in_map(&nested, &["copilot_tokens", "copilotTokens"]),
            None
        );
    }

    #[test]
    fn nested_string_and_expiry() {
        let obj = json!({"claudeAiOauth": {"accessToken": "sk-ant-oat01-test"}});
        assert_eq!(
            nested_string(&obj, &["claudeAiOauth", "accessToken"]),
            Some("sk-ant-oat01-test")
        );
        let cred = CliCredential::new("t", "file").with_expiry_secs(1);
        assert!(cred.is_expired());
    }
}

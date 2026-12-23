use async_trait::async_trait;
use scoville::{
    AuthProvider, AuthState, Client, Error, InferenceProvider, LoginAction, LoginOptions, Result,
    providers::{
        CopilotCliStatus, CopilotConfig, CopilotNativeProvider, CopilotProvider,
        CopilotSessionAdapter, copilot_cli_version, detect_copilot_cli, register_copilot_adapter,
    },
    types::{ChatRequest, ChatResponse, FinishReason, Message, ModelCapability, ModelInfo, Usage},
};
use std::collections::BTreeMap;
use std::path::PathBuf;

struct FakeCopilotSession {
    models: Vec<ModelInfo>,
}

#[async_trait]
impl CopilotSessionAdapter for FakeCopilotSession {
    fn supports_streaming(&self) -> bool {
        true
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        Ok(self.models.clone())
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        let prompt = request
            .messages
            .last()
            .map(|m| m.content.text())
            .unwrap_or_default();
        Ok(ChatResponse {
            provider: String::new(),
            model: request
                .model
                .unwrap_or_else(|| "copilot-native-model".to_owned()),
            message: Message::assistant(format!("copilot-sdk says: {prompt}")),
            finish_reason: Some(FinishReason::Stop),
            usage: Usage::default(),
            raw: None,
        })
    }

    async fn auth_status(&self) -> Result<scoville::AuthStatus> {
        Ok(scoville::AuthStatus {
            provider: "copilot".to_owned(),
            state: AuthState::LoggedIn,
            user: Some("tester".to_owned()),
            message: Some("native session active".to_owned()),
            details: BTreeMap::new(),
        })
    }

    async fn login(&self, _options: LoginOptions) -> Result<LoginAction> {
        Ok(LoginAction::External {
            message: "authenticated via fake native session".to_owned(),
        })
    }
}

#[tokio::test]
async fn native_copilot_adapter_drives_client() {
    let mut client = Client::new();
    register_copilot_adapter(
        &mut client,
        FakeCopilotSession {
            models: vec![ModelInfo {
                id: "copilot-native-model".to_owned(),
                display_name: None,
                context_window: None,
                max_output_tokens: None,
                capabilities: vec![ModelCapability::Chat],
                owned_by: None,
                raw: None,
            }],
        },
    );

    assert_eq!(client.default_provider(), Some("copilot"));
    let info = client.provider_infos().into_iter().next().unwrap();
    assert_eq!(info.id, "copilot");
    assert!(info.capabilities.iter().any(|c| c == "native_sdk"));
    assert!(info.capabilities.iter().any(|c| c == "streaming"));

    let models = client.list_models(Some("copilot")).await.expect("models");
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].id, "copilot-native-model");

    let response = client
        .chat(
            Some("copilot"),
            ChatRequest::new(vec![Message::user("hello")]),
        )
        .await
        .expect("chat");
    assert_eq!(response.provider, "copilot");
    assert_eq!(response.text(), "copilot-sdk says: hello");

    let status = client.auth_status("copilot").await.expect("auth status");
    assert_eq!(status.state, AuthState::LoggedIn);
    assert_eq!(status.user.as_deref(), Some("tester"));

    let action = client
        .login("copilot", LoginOptions::default())
        .await
        .expect("login");
    assert!(matches!(action, LoginAction::External { .. }));

    let snapshot = client.harness_snapshot().await;
    assert_eq!(snapshot.auth.len(), 1);
    assert!(snapshot.auth["copilot"].as_ref().unwrap().state == AuthState::LoggedIn);
}

#[tokio::test]
async fn external_copilot_provider_reports_native_adapter_wiring() {
    // Pin the mode explicitly: CopilotConfig::default() is CLI mode, so relying
    // on the default here would silently stop testing the external path.
    let provider = CopilotProvider::new(
        CopilotConfig::external().with_cli_path("/nonexistent/scoville-copilot-cli"),
    )
    .expect("provider");

    let status = provider.auth_status().await.expect("auth status");
    assert_eq!(status.provider, "copilot");
    assert_eq!(
        status.details.get("cli_available"),
        Some(&serde_json::json!(false))
    );
    assert_eq!(
        status.details.get("native_adapter_available"),
        Some(&serde_json::json!(true))
    );

    let action = provider
        .login(LoginOptions::default())
        .await
        .expect("login");
    let message = match action {
        LoginAction::Instruction { message } => message,
        other => panic!("expected instruction, got {other:?}"),
    };
    assert!(message.contains("CopilotSessionAdapter"));

    let err = provider
        .chat(ChatRequest::new(vec![Message::user("hi")]))
        .await
        .expect_err("external provider cannot chat");
    assert!(matches!(err, Error::Unsupported(_)));

    let wrapped = CopilotNativeProvider::new(FakeCopilotSession { models: vec![] });
    assert_eq!(wrapped.info().id, "copilot");
    assert_eq!(wrapped.adapter().id(), "copilot");
}

#[cfg(unix)]
#[tokio::test]
async fn copilot_cli_detection_and_version() {
    use std::os::unix::fs::PermissionsExt;

    let dir = PathBuf::from("/tmp/opencode");
    let dir = if dir.is_dir() {
        dir
    } else {
        std::env::temp_dir()
    };
    let script = dir.join(format!("scoville-fake-copilot-{}.sh", std::process::id()));
    std::fs::write(&script, "#!/bin/sh\necho 'copilot 1.2.3'\n").expect("write script");
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
        .expect("chmod script");

    assert_eq!(
        detect_copilot_cli(Some(script.clone())),
        Some(script.clone())
    );
    let status = copilot_cli_version(Some(script.clone())).await;
    assert_eq!(
        status,
        CopilotCliStatus {
            available: true,
            path: Some(script.clone()),
            version: Some("copilot 1.2.3".to_owned()),
        }
    );

    let provider = CopilotProvider::new(CopilotConfig::default().with_cli_path(script.clone()))
        .expect("provider");
    let auth = provider.auth_status().await.expect("status");
    assert_eq!(
        auth.details.get("cli_available"),
        Some(&serde_json::json!(true))
    );
    assert_eq!(
        auth.details.get("cli_version"),
        Some(&serde_json::json!("copilot 1.2.3"))
    );

    std::fs::remove_file(&script).ok();
}

//! Copilot wire details: the headers GitHub expects and the request shaping it
//! requires.
//!
//! Copilot's OpenAI-compatible endpoint rejects requests that do not look like
//! they come from an editor, and it distinguishes human turns from agent
//! follow-ups. Both facts live here so the provider body stays readable.

use crate::types::{Content, ContentPart, Message};

/// Headers GitHub requires on Copilot API calls; requests without them are rejected.
pub(super) const COPILOT_USER_AGENT: &str = "GitHubCopilotChat/0.24.0";
pub(super) const COPILOT_EDITOR_VERSION: &str = "vscode/1.104.0";
pub(super) const COPILOT_EDITOR_PLUGIN_VERSION: &str = "copilot-chat/0.24.0";

/// Headers every Copilot API call must carry, whatever the mode.
pub(super) const COPILOT_EDITOR_HEADERS: [(&str, &str); 4] = [
    ("Copilot-Integration-Id", "vscode-chat"),
    ("Editor-Version", COPILOT_EDITOR_VERSION),
    ("Editor-Plugin-Version", COPILOT_EDITOR_PLUGIN_VERSION),
    ("User-Agent", COPILOT_USER_AGENT),
];

/// Copilot distinguishes human turns from agent/tool follow-ups via `X-Initiator`.
pub(super) fn infer_initiator(messages: &[Message]) -> &'static str {
    match messages.last() {
        Some(msg) if msg.role != crate::types::Role::User => "agent",
        _ => "user",
    }
}

/// Whether any message carries an image part, requiring `Copilot-Vision-Request`.
pub(super) fn has_image_content(messages: &[Message]) -> bool {
    messages.iter().any(|m| {
        matches!(&m.content, Content::Parts(parts) if parts.iter().any(|p| matches!(p, ContentPart::ImageUrl { .. })))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Message;

    #[test]
    fn initiator_follows_the_last_message_role() {
        assert_eq!(infer_initiator(&[Message::user("hi")]), "user");
        assert_eq!(infer_initiator(&[]), "user");
        assert_eq!(infer_initiator(&[Message::assistant("working")]), "agent");
        assert_eq!(infer_initiator(&[Message::tool("t1", "done")]), "agent");
    }

    #[test]
    fn vision_header_only_for_image_parts() {
        use crate::types::{Content, ContentPart};
        assert!(!has_image_content(&[Message::user("text only")]));
        let mut with_image = Message::user("look");
        with_image.content = Content::Parts(vec![
            ContentPart::Text {
                text: "see".to_owned(),
            },
            ContentPart::ImageUrl {
                url: "data:image/png;base64,aaa".to_owned(),
            },
        ]);
        assert!(has_image_content(&[with_image]));
    }
}

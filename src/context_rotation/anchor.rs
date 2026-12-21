//! Anchor grammar and relative-ref resolution — the single owner of the
//! cross-slot coordinate law (design: `notes/token-budget-hybrid-design.md`
//! §4).
//!
//! Three coordinate types ([`Anchor`]) plus the relative-reference enum
//! ([`RefKind`]) that `WriteHandoff` accepts instead of raw message
//! indices: models name *the kind of evidence*, and [`resolve_ref`] maps it
//! to a message index at extraction time — always scanning backward from
//! the `WriteHandoff` call itself, so work done after the call can never
//! re-anchor a decision (§11-8 / review F3).

use agent_base::types::ChatMessage;

/// A recovery coordinate for one injected entry (§4.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Anchor {
    /// Message index inside an archived window — resolved via
    /// `history(op=read, window_id, item_id)`.
    ItemId { window_id: usize, item_id: usize },
    /// A notes-relative path (`notes_read <path>` / re-read the file).
    Path(String),
    /// An artifact id (fetch with `obs.fetch('<id>')` inside `code_cell`).
    Artifact(String),
}

impl Anchor {
    /// The short in-entry label (§4.2: coordinates are tiny; the full
    /// recovery pointer appears once per block as its legend line).
    pub fn label(&self) -> String {
        match self {
            Anchor::ItemId { item_id, .. } => format!("[id {item_id}]"),
            Anchor::Path(p) => p.clone(),
            Anchor::Artifact(id) => id.clone(),
        }
    }
}

/// The relative-reference enum `WriteHandoff` accepts (§3.6). The model
/// never writes an index — only the kind of its most recent evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefKind {
    /// Most recent file-read tool result.
    LastRead,
    /// Most recent write / edit tool result.
    LastWrite,
    /// Most recent command output.
    LastRun,
    /// Most recent search tool result.
    LastSearch,
    /// Most recent real (non-synthetic) user message.
    LastUser,
}

/// Every accepted wire name, most recent of a kind → the kind. Single
/// source: schema validation, on-disk markers and resolution all read this
/// table.
pub const REF_KINDS: [(&str, RefKind); 5] = [
    ("last_read", RefKind::LastRead),
    ("last_write", RefKind::LastWrite),
    ("last_run", RefKind::LastRun),
    ("last_search", RefKind::LastSearch),
    ("last_user", RefKind::LastUser),
];

impl RefKind {
    pub fn as_str(self) -> &'static str {
        REF_KINDS
            .iter()
            .find(|(_, k)| *k == self)
            .map(|(s, _)| *s)
            .unwrap_or("null")
    }

    /// `None` for anything outside [`REF_KINDS`] — an unknown ref is
    /// rejected by the tool and degrades to no-anchor at parse time.
    pub fn parse(s: &str) -> Option<Self> {
        REF_KINDS
            .iter()
            .find(|(name, _)| *name == s)
            .map(|(_, k)| *k)
    }
}

/// Tool names whose results count as each evidence kind.
fn tool_names_for(kind: RefKind) -> &'static [&'static str] {
    match kind {
        RefKind::LastRead => &["Read"],
        RefKind::LastWrite => &["Edit"],
        RefKind::LastRun => &["Shell"],
        RefKind::LastSearch => &["Shell"],
        RefKind::LastUser => &[],
    }
}

fn is_tool_named(msg: &ChatMessage, names: &[&str]) -> bool {
    match msg {
        ChatMessage::Tool {
            name: Some(name), ..
        } => names.contains(&name.as_str()),
        _ => false,
    }
}

/// Resolve one relative ref to a message index: the **newest matching
/// message strictly before `boundary`**.
///
/// `boundary` is the index of the `WriteHandoff` call message itself —
/// ref semantics are "as of the call", so activity after the call can
/// never silently re-anchor a decision (review F3). `None` = no such
/// evidence before the boundary; the caller degrades to no-anchor.
pub fn resolve_ref(kind: RefKind, messages: &[ChatMessage], boundary: usize) -> Option<usize> {
    let end = boundary.min(messages.len());
    let names = tool_names_for(kind);
    messages[..end]
        .iter()
        .enumerate()
        .rev()
        .find(|(_, msg)| match kind {
            RefKind::LastUser => matches!(
                msg,
                ChatMessage::User {
                    synthetic: false,
                    ..
                }
            ),
            _ => is_tool_named(msg, names),
        })
        .map(|(i, _)| i)
}

/// Whether one tool call writes the structured handoff carrier:
/// `Notes(action="write", path="thread_hint.md", ...)` (the legacy
/// `WriteHandoff` name is still recognized for old transcripts).
fn is_handoff_call(call: &agent_base::types::ToolCallMessage) -> bool {
    if call.name == "WriteHandoff" {
        return true;
    }
    if call.name != "Notes" {
        return false;
    }
    let Ok(args) = serde_json::from_str::<serde_json::Value>(&call.arguments) else {
        return false;
    };
    args.get("action").and_then(|v| v.as_str()) == Some("write")
        && args.get("path").and_then(|v| v.as_str()) == Some("thread_hint.md")
}

/// Index of the last handoff-write call's own message — the ref
/// resolution boundary. `None` when the guide came from the free-text
/// fallback path (refs then degrade to no-anchor).
pub fn last_handoff_call_boundary(messages: &[ChatMessage]) -> Option<usize> {
    messages
        .iter()
        .enumerate()
        .rev()
        .find(|(_, msg)| {
            let ChatMessage::Assistant {
                tool_calls: Some(calls),
                ..
            } = msg
            else {
                return false;
            };
            calls.iter().any(is_handoff_call)
        })
        .map(|(i, _)| i)
}

/// Which recovery verbs the receiving face can actually cash (review F6/F10,
/// design §13-B9). The app injects this — the kernel never consults a
/// product-side mount list. An anchor is only produced when its cashing
/// verb exists; otherwise the entry degrades to plain text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnchorCaps {
    /// `History` / `NotesRead` mounted — item `[id N]` anchors are cashable.
    pub history: bool,
    /// `code_cell` mounted — artifact anchors are cashable
    /// (`obs.fetch('<id>')` is a code_cell Python API, not a chat tool).
    pub code_cell: bool,
}

impl AnchorCaps {
    /// The main face: look-back tools mount on rotation, `code_cell` is
    /// resident.
    pub const FULL: Self = AnchorCaps {
        history: true,
        code_cell: true,
    };
    /// A face with neither cashing verb: pure-text guide, path anchors only.
    pub const NONE: Self = AnchorCaps {
        history: false,
        code_cell: false,
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_result() -> ChatMessage {
        ChatMessage::Tool {
            tool_call_id: "t1".into(),
            name: Some("Read".into()),
            content: "body".into(),
            images: vec![],
        }
    }

    fn run_result() -> ChatMessage {
        ChatMessage::Tool {
            tool_call_id: "t2".into(),
            name: Some("Shell".into()),
            content: "out".into(),
            images: vec![],
        }
    }

    fn user(text: &str) -> ChatMessage {
        ChatMessage::user(text)
    }

    /// Value: protects=ref semantics "as of the handoff-write call";
    /// fails_when=resolution takes the newest match in the whole window
    /// (post-call activity silently re-anchors); why_new=the original plan
    /// resolved at window close; seam=none; no_claim=model behaviour.
    #[test]
    fn ref_resolves_as_of_handoff_call_not_rotation() {
        let msgs = vec![
            user("task"),
            read_result(), // index 1 — the evidence the ref means
            ChatMessage::assistant_tool_call(
                "c1",
                "Notes",
                r#"{"action":"write","path":"thread_hint.md","text":"..."}"#,
            ),
            read_result(), // index 3 — post-call activity, must NOT win
        ];
        let boundary = last_handoff_call_boundary(&msgs).unwrap();
        assert_eq!(boundary, 2);
        assert_eq!(resolve_ref(RefKind::LastRead, &msgs, boundary), Some(1));
        // Without the boundary rule the same call would return 3 — the bug.
        assert_eq!(resolve_ref(RefKind::LastRead, &msgs, msgs.len()), Some(3));
    }

    /// Value: protects=an unbacked ref degrades to no-anchor, never a
    /// wrong one; fails_when=resolution fabricates or falls past index 0;
    /// why_new=companion to the happy path; seam=none; no_claim=tool naming.
    #[test]
    fn invented_ref_degrades_to_no_anchor() {
        let msgs = vec![user("task"), run_result()];
        assert_eq!(resolve_ref(RefKind::LastRead, &msgs, msgs.len()), None);
        assert_eq!(resolve_ref(RefKind::LastUser, &msgs, 0), None);
    }

    #[test]
    fn last_user_skips_synthetic_rows() {
        let msgs = vec![
            user("real task"),
            ChatMessage::user_synthetic("seed"),
            ChatMessage::user_synthetic("wake"),
        ];
        assert_eq!(resolve_ref(RefKind::LastUser, &msgs, msgs.len()), Some(0));
    }

    #[test]
    fn ref_kind_wire_names_roundtrip() {
        for (name, kind) in REF_KINDS {
            assert_eq!(RefKind::parse(name), Some(kind));
            assert_eq!(kind.as_str(), name);
        }
        assert_eq!(RefKind::parse("last_id"), None);
        assert_eq!(RefKind::parse("[id 3]"), None);
    }

    #[test]
    fn anchor_labels_are_short() {
        assert_eq!(
            Anchor::ItemId {
                window_id: 12,
                item_id: 7
            }
            .label(),
            "[id 7]"
        );
        assert_eq!(Anchor::Artifact("art_0001".into()).label(), "art_0001");
    }
}

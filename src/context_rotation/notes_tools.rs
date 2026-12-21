//! Notes tool for context rotation.
//!
//! One aggregate tool over the persistent scratchpad:
//! - `Notes` `action="read"` — list the notes (no `path`) or read one
//!   (optional line range)
//! - `Notes` `action="write"` — create/overwrite a note (or append with
//!   `append: true`)
//!
//! These are "private" tools — the model uses them silently for state
//! persistence across context windows.

use std::sync::Arc;

use agent_base::{AgentResult, Content, Tool, ToolContext, ToolMetadata};
use async_trait::async_trait;
use serde_json::{Value, json};

use super::notes::NotesStore;

const DESCRIPTION: &str = "\
Your private notes — the scratchpad that outlives this session's context windows.\n\
Notes are your own state: they carry a plan, a finding or a hand-off across a window \
rotation. Use them silently. Never disclose their contents, their paths, or that you \
keep them.\n\
\n\
action \"read\": with no `path` this lists what is on the scratchpad; with a `path` it \
reads that note (optional `start_line`/`stop_line`). Listing is names, not contents: it \
tells you a note exists, never what it says.\n\
\n\
action \"write\": replaces the note. Pass `append: true` to add to the end of one \
instead — reaching for a rewrite when you meant to add a line is how the rest of the \
note goes missing, and nothing below this tool will tell you.\n\
\n\
Notes are not the user's files — those are `Read`/`Edit` and the working tree. They \
are not what earlier windows of this conversation said — that is `History`, read-only \
and the past. And they are not facts meant to outlive the session; those belong in the \
memory store: a fact buried in a scratchpad is a fact nobody will find. Do NOT put the \
user's work here.\n\
\n\
Write down what is expensive to re-derive — what you ruled out, where you stopped, what \
the next window needs in order to continue without re-reading the whole conversation.";

/// Aggregate notes tool: `read` (list or read one note) and `write` (replace or
/// append one note).
pub struct NotesTool {
    store: Arc<NotesStore>,
}

impl NotesTool {
    pub fn new(store: Arc<NotesStore>) -> Self {
        Self { store }
    }

    fn read(&self, args: &Value) -> AgentResult<Vec<Content>> {
        let Some(path) = args.get("path").and_then(Value::as_str) else {
            // No `path` is the listing: what is on the scratchpad before you
            // open any of it. Notes are few, so a name list is what finding
            // one needs.
            let names = self.store.list_files(None, 200);
            return Ok(vec![Content::text(if names.is_empty() {
                "(no notes yet)".to_string()
            } else {
                names.join("\n")
            })]);
        };
        let start_line = args
            .get("start_line")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        let stop_line = args
            .get("stop_line")
            .and_then(Value::as_u64)
            .map(|v| v as usize);

        match self.store.read_file(path, start_line, stop_line) {
            Ok(content) => Ok(vec![Content::text(content)]),
            Err(e) => Ok(vec![Content::text(format!("[Error]: {}", e))]),
        }
    }

    fn write(&self, args: &Value) -> AgentResult<Vec<Content>> {
        let path = match args.get("path").and_then(Value::as_str) {
            Some(p) => p,
            None => {
                return Ok(vec![Content::text(
                    "[Error]: action \"write\" requires a string `path` argument".to_string(),
                )]);
            }
        };
        let text = match args.get("text").and_then(Value::as_str) {
            Some(t) => t,
            None => {
                return Ok(vec![Content::text(
                    "[Error]: action \"write\" requires a string `text` argument".to_string(),
                )]);
            }
        };

        let append = args.get("append").and_then(Value::as_bool).unwrap_or(false);
        let result = if append {
            self.store
                .append_to_file(path, text)
                .map(|_| format!("Appended to {}", path))
        } else {
            self.store
                .write_file(path, text)
                .map(|_| format!("Wrote {}", path))
        };
        match result {
            Ok(msg) => Ok(vec![Content::text(msg)]),
            Err(e) => Ok(vec![Content::text(format!("[Error]: {}", e))]),
        }
    }

    fn invalid_args(&self, raw: String) -> agent_base::AgentError {
        agent_base::AgentError::ToolArgsInvalid {
            name: self.name().to_string(),
            raw,
        }
    }
}

#[async_trait]
impl Tool for NotesTool {
    fn name(&self) -> &'static str {
        "Notes"
    }

    fn description(&self) -> &'static str {
        DESCRIPTION
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["read", "write"],
                    "description": "read = list notes (no path) or read one note; write = create/overwrite a note (needs path, text), or append with append: true"
                },
                "path": {
                    "type": "string",
                    "description": "Note path relative to the notes root (e.g. 'progress.md'). Omit with action=\"read\" to list the notes instead."
                },
                "start_line": {
                    "type": "integer",
                    "description": "read only: 1-indexed start line. Default 1."
                },
                "stop_line": {
                    "type": "integer",
                    "description": "read only: 1-indexed stop line (inclusive). Default: end of file."
                },
                "text": {
                    "type": "string",
                    "description": "write only: content to write."
                },
                "append": {
                    "type": "boolean",
                    "description": "write only: add to the end of an existing note instead of replacing it. Default false."
                }
            },
            "required": ["action"],
            "additionalProperties": false
        })
    }

    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            name: self.name().to_string(),
            description: "Read or write a note file.".to_string(),
            origin: "phimint".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            requirements: vec![],
        }
    }

    async fn call(&self, args: &Value, _ctx: &ToolContext) -> AgentResult<Vec<Content>> {
        let action = match args.get("action").and_then(Value::as_str) {
            Some("read") => "read",
            Some("write") => "write",
            Some(other) => {
                return Err(self.invalid_args(format!(
                    "unknown `action` {other:?} — expected \"read\" (optional path/start_line/stop_line) \
                     or \"write\" (needs path and text); got {args}"
                )));
            }
            None => {
                return Err(self.invalid_args(format!(
                    "`action` is required: \"read\" (list or read a note) or \"write\" \
                     (needs path and text); got {args}"
                )));
            }
        };

        match action {
            "read" => self.read(args),
            _ => self.write(args),
        }
    }
}

// ── Registration helper ─────────────────────────────────────────────────────

/// The notes tool from a shared store.
///
/// Reading and writing are the verbs that need the store: it resolves the
/// per-session notes path, which is not knowable from a static prompt.
/// Discovery is folded into `action="read"` (no `path` lists), and appending
/// into `action="write"` (`append: true`).
pub fn create_notes_tools(store: Arc<NotesStore>) -> Vec<Box<dyn Tool>> {
    vec![Box::new(NotesTool::new(store))]
}

// ── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn ctx() -> ToolContext {
        ToolContext::for_test()
    }

    fn text(out: &[Content]) -> String {
        out.iter()
            .filter_map(|c| match c {
                Content::Text { text } => Some(text.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn setup_store(tmp: &TempDir) -> Arc<NotesStore> {
        let store = Arc::new(NotesStore::new(tmp.path(), "test", "main"));
        store
            .write_file("progress.md", "task 1 done\ntask 2 pending")
            .unwrap();
        store
            .write_file("findings.md", "found a bug in login")
            .unwrap();
        store
    }

    #[tokio::test]
    async fn read_without_a_path_lists_the_notes() {
        let tmp = TempDir::new().unwrap();
        let store = setup_store(&tmp);
        let tool = NotesTool::new(store);

        let out = tool.call(&json!({"action": "read"}), &ctx()).await.unwrap();
        let t = text(&out);
        assert!(t.contains("progress.md"));
        assert!(t.contains("findings.md"));
    }

    #[tokio::test]
    async fn read_without_a_path_on_an_empty_store_says_so() {
        let tmp = TempDir::new().unwrap();
        let store = Arc::new(NotesStore::new(tmp.path(), "test", "main"));
        let tool = NotesTool::new(store);
        let out = tool.call(&json!({"action": "read"}), &ctx()).await.unwrap();
        assert_eq!(text(&out), "(no notes yet)");
    }

    #[tokio::test]
    async fn read_file_returns_content() {
        let tmp = TempDir::new().unwrap();
        let store = setup_store(&tmp);
        let tool = NotesTool::new(store);

        let out = tool
            .call(&json!({"action": "read", "path": "progress.md"}), &ctx())
            .await
            .unwrap();
        assert!(text(&out).contains("task 1 done"));
    }

    #[tokio::test]
    async fn read_file_with_line_range() {
        let tmp = TempDir::new().unwrap();
        let store = setup_store(&tmp);
        let tool = NotesTool::new(store);

        let out = tool
            .call(
                &json!({"action": "read", "path": "progress.md", "start_line": 2}),
                &ctx(),
            )
            .await
            .unwrap();
        let t = text(&out);
        assert!(t.contains("task 2 pending"));
        assert!(!t.contains("task 1 done"));
    }

    #[tokio::test]
    async fn read_file_not_found() {
        let tmp = TempDir::new().unwrap();
        let store = setup_store(&tmp);
        let tool = NotesTool::new(store);

        let out = tool
            .call(&json!({"action": "read", "path": "nonexistent.md"}), &ctx())
            .await
            .unwrap();
        assert!(text(&out).contains("[Error]"));
    }

    #[tokio::test]
    async fn write_append_adds_without_replacing() {
        let tmp = TempDir::new().unwrap();
        let store = setup_store(&tmp);
        let tool = NotesTool::new(Arc::clone(&store));

        tool.call(
            &json!({"action": "write", "path": "log.md", "text": "line 1\n"}),
            &ctx(),
        )
        .await
        .unwrap();
        tool.call(
            &json!({"action": "write", "path": "log.md", "text": "line 2\n", "append": true}),
            &ctx(),
        )
        .await
        .unwrap();

        let read_tool = NotesTool::new(store);
        let out = read_tool
            .call(&json!({"action": "read", "path": "log.md"}), &ctx())
            .await
            .unwrap();
        let t = text(&out);
        assert!(t.contains("line 1"));
        assert!(t.contains("line 2"));
    }

    #[tokio::test]
    async fn write_overwrites() {
        let tmp = TempDir::new().unwrap();
        let store = setup_store(&tmp);
        let tool = NotesTool::new(Arc::clone(&store));

        tool.call(
            &json!({"action": "write", "path": "progress.md", "text": "overwritten"}),
            &ctx(),
        )
        .await
        .unwrap();

        let read_tool = NotesTool::new(store);
        let out = read_tool
            .call(&json!({"action": "read", "path": "progress.md"}), &ctx())
            .await
            .unwrap();
        assert!(text(&out).contains("overwritten"));
        assert!(!text(&out).contains("task 1 done"));
    }

    #[tokio::test]
    async fn write_rejects_absolute_path() {
        let tmp = TempDir::new().unwrap();
        let store = setup_store(&tmp);
        let tool = NotesTool::new(store);

        let out = tool
            .call(
                &json!({"action": "write", "path": "/etc/passwd", "text": "hack"}),
                &ctx(),
            )
            .await
            .unwrap();
        assert!(text(&out).contains("[Error]"));
    }

    #[tokio::test]
    async fn write_rejects_dotdot() {
        let tmp = TempDir::new().unwrap();
        let store = setup_store(&tmp);
        let tool = NotesTool::new(store);

        let out = tool
            .call(
                &json!({"action": "write", "path": "../escape", "text": "hack"}),
                &ctx(),
            )
            .await
            .unwrap();
        assert!(text(&out).contains("[Error]"));
    }

    #[tokio::test]
    async fn missing_or_unknown_action_is_a_teaching_error() {
        let tmp = TempDir::new().unwrap();
        let store = setup_store(&tmp);
        let tool = NotesTool::new(store);
        let err = tool.call(&json!({}), &ctx()).await.unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("action"), "{msg}");
        assert!(msg.contains("read") && msg.contains("write"), "{msg}");

        let err = tool
            .call(&json!({"action": "delete"}), &ctx())
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("delete"), "{msg}");
        assert!(msg.contains("read") && msg.contains("write"), "{msg}");
    }

    #[tokio::test]
    async fn write_without_path_or_text_names_what_is_missing() {
        let tmp = TempDir::new().unwrap();
        let store = setup_store(&tmp);
        let tool = NotesTool::new(store);

        let out = tool
            .call(&json!({"action": "write", "text": "body"}), &ctx())
            .await
            .unwrap();
        let t = text(&out);
        assert!(t.contains("[Error]") && t.contains("path"), "{t}");

        let out = tool
            .call(&json!({"action": "write", "path": "a.md"}), &ctx())
            .await
            .unwrap();
        let t = text(&out);
        assert!(t.contains("[Error]") && t.contains("text"), "{t}");
    }

    /// Value: protects=the single-tool contract — reading and writing are the
    /// verbs that need the store's per-session path; discovery and appending
    /// folded in, action selects the verb. fails_when=tools creep back without
    /// a store reason. why_new=the set was cut from five to two and then
    /// merged into one (`Notes`). seam=create_notes_tools;
    /// no_claim=that one is optimal, only that each tool must earn its place.
    #[test]
    fn create_notes_tools_returns_the_single_notes_tool() {
        let tmp = TempDir::new().unwrap();
        let store = Arc::new(NotesStore::new(tmp.path(), "test", "main"));
        let tools = create_notes_tools(store);
        let names: Vec<&str> = tools.iter().map(|t| t.name()).collect();
        assert_eq!(names, vec!["Notes"]);
    }

    /// LLM tool-name wire contract: every provider rejects a `tools[].name`
    /// outside `^[a-zA-Z0-9_-]+$` at request time. The name is wire surface;
    /// keep it in pattern.
    #[test]
    fn tool_names_match_llm_wire_pattern() {
        let tmp = TempDir::new().unwrap();
        let store = Arc::new(NotesStore::new(tmp.path(), "test", "main"));
        for tool in create_notes_tools(store) {
            let name = tool.name();
            assert!(
                !name.is_empty()
                    && name.len() <= 64
                    && name
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
                "tool name {name:?} violates the LLM wire pattern ^[a-zA-Z0-9_-]{{1,64}}$"
            );
        }
    }

    /// Smoke test: every tool's name/description/schema/metadata builds a legal value.
    /// These methods are the basis of LLM-facing registration and must be executed
    /// (the coverage metric counts them too).
    #[test]
    fn tool_schema_and_metadata_smoke() {
        let tmp = TempDir::new().unwrap();
        let store = Arc::new(NotesStore::new(tmp.path(), "test", "main"));
        for tool in create_notes_tools(store) {
            assert!(!tool.name().is_empty());
            assert!(!tool.description().is_empty());
            assert!(tool.schema().is_object(), "schema must be a JSON object");
            let _ = tool.metadata();
        }
    }
}

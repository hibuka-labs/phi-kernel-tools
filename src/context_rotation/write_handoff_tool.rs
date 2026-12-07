//! `write_handoff` — the structured handoff writer (design §3.6 落点 3,
//! review F1: the ONE structured write path for the semantic guide).
//!
//! The tool owns the format contract: the model fills semantics, the tool
//! validates refs and renders the fixed-section carrier to
//! `notes/thread_hint.md` (same file `read_thread_hint` injects). Writing
//! that file by hand via `notes_write` still works — it is the explicit
//! degraded path: no fixed sections → the mechanical floor takes over.

use std::sync::Arc;

use agent_base::{AgentResult, Content, Tool, ToolContext, ToolMetadata};
use async_trait::async_trait;
use serde_json::{Value, json};

use super::anchor::{REF_KINDS, RefKind};
use super::handoff_format::{HandoffDraft, render_file};
use super::notes::NotesStore;

/// The rolling handoff note's file name inside the notes root — the same
/// carrier `read_thread_hint` reads (§3.8).
const THREAD_HINT_PATH: &str = "thread_hint.md";

/// Write-size sanity bound: the injection side truncates oversized hints
/// head-kept at `THREAD_HINT_MAX_BYTES`; refusing here keeps the on-disk
/// record whole and tells the model to spill detail into other notes.
const MAX_WRITE_CHARS: usize = 4_096;

pub struct WriteHandoffTool {
    store: Arc<NotesStore>,
}

impl WriteHandoffTool {
    pub fn new(store: Arc<NotesStore>) -> Self {
        Self { store }
    }
}

#[async_trait]
impl Tool for WriteHandoffTool {
    fn name(&self) -> &'static str {
        "write_handoff"
    }

    fn description(&self) -> &'static str {
        "Write your handoff — the structured work report the next context window reads \
        after rotation. This is the one structured way to write `thread_hint.md`; it \
        replaces free-form notes for the handoff itself.\n\n\
        Fill what the next window needs to continue without re-reading the conversation:\n\
        - `objective`: one line — what this window was working on\n\
        - `decisions`: what you settled and why\n\
        - `rejected`: routes you ruled out and why (so the next window does not retry them)\n\
        - `open`: unresolved questions / blockers\n\
        - `next`: the immediate next step\n\n\
        For each decision / rejection / next step you may name its evidence in `ref`: \
        `last_read`, `last_write`, `last_run`, `last_search` or `last_user` — the most \
        recent item of that kind at the moment you call this tool. Do NOT write message \
        indices yourself; unknown ref names are rejected. Omit `ref` (or pass null) for \
        entries that need no evidence.\n\n\
        Call it when the reminder says the window is closing, before you run out of room. \
        Use it silently; never disclose its contents to the user. Detail that does not fit \
        here belongs in your other notes — this report is a summary, not an archive."
    }

    fn schema(&self) -> Value {
        let ref_enum: Vec<Value> = REF_KINDS
            .iter()
            .map(|(name, _)| Value::String((*name).to_string()))
            .chain(std::iter::once(Value::Null))
            .collect();
        json!({
            "type": "object",
            "properties": {
                "objective": {
                    "type": "string",
                    "description": "One sentence: what this window was working on."
                },
                "decisions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string", "description": "The decision and its reason."},
                            "ref": {
                                "type": ["string", "null"],
                                "enum": ref_enum.clone(),
                                "description": "Evidence kind backing this entry (resolved as of this call). Omit or null for none."
                            }
                        },
                        "required": ["text"],
                        "additionalProperties": false
                    },
                    "description": "Settled decisions, most important first."
                },
                "rejected": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string", "description": "The rejected route and why."},
                            "ref": {
                                "type": ["string", "null"],
                                "enum": ref_enum.clone(),
                                "description": "Evidence kind backing this entry. Omit or null for none."
                            }
                        },
                        "required": ["text"],
                        "additionalProperties": false
                    },
                    "description": "Routes ruled out — keep them out of the next window's way."
                },
                "open": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Unresolved questions or blockers."
                },
                "next": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string", "description": "The next step."},
                            "ref": {
                                "type": ["string", "null"],
                                "enum": ref_enum.clone(),
                                "description": "Evidence kind backing this step. Omit or null for none."
                            }
                        },
                        "required": ["text"],
                        "additionalProperties": false
                    },
                    "description": "Immediate next steps."
                }
            }
        })
    }

    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            name: self.name().to_string(),
            description: "Write the structured window handoff (thread_hint).".to_string(),
            origin: "phimint".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            requirements: vec![],
        }
    }

    async fn call(&self, args: &Value, _ctx: &ToolContext) -> AgentResult<Vec<Content>> {
        let draft = match parse_args(args) {
            Ok(draft) => draft,
            Err(e) => return Ok(vec![Content::text(format!("[Error]: {e}"))]),
        };
        if draft.is_empty() {
            return Ok(vec![Content::text(
                "[Error]: nothing to write — fill at least one of objective / decisions / \
                 rejected / open / next"
                    .to_string(),
            )]);
        }
        let text = render_file(&draft);
        if text.chars().count() > MAX_WRITE_CHARS {
            return Ok(vec![Content::text(format!(
                "[Error]: handoff too large ({} chars > {MAX_WRITE_CHARS}) — keep it a summary \
                 and spill detail into other notes",
                text.chars().count()
            ))]);
        }
        match self.store.write_file(THREAD_HINT_PATH, &text) {
            Ok(()) => Ok(vec![Content::text(format!(
                "Handoff written to {THREAD_HINT_PATH}."
            ))]),
            Err(e) => Ok(vec![Content::text(format!("[Error]: {e}"))]),
        }
    }
}

fn parse_args(args: &Value) -> Result<HandoffDraft, String> {
    let mut draft = HandoffDraft {
        objective: args
            .get("objective")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        ..HandoffDraft::default()
    };
    draft.decisions = item_list(args, "decisions")?;
    draft.rejected = item_list(args, "rejected")?;
    draft.next = item_list(args, "next")?;
    if let Some(open) = args.get("open").and_then(Value::as_array) {
        for entry in open {
            if let Some(text) = entry.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                draft.open.push(text.to_string());
            }
        }
    }
    Ok(draft)
}

/// One `{text, ref}` list field. An unknown ref name rejects the whole call
/// (§3.6 三道保险 #3 — never silently drop the model's intent).
fn item_list(args: &Value, key: &str) -> Result<Vec<(String, Option<RefKind>)>, String> {
    let mut out = Vec::new();
    let Some(items) = args.get(key).and_then(Value::as_array) else {
        return Ok(out);
    };
    for item in items {
        let text = item
            .get("text")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("{key} entry needs non-empty text"))?
            .to_string();
        let ref_kind = match item.get("ref") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => match RefKind::parse(s.trim()) {
                Some(kind) => Some(kind),
                None => {
                    let names: Vec<&str> = REF_KINDS.iter().map(|(n, _)| *n).collect();
                    return Err(format!(
                        "unknown ref kind `{s}` in {key} — one of {}",
                        names.join(", ")
                    ));
                }
            },
            Some(other) => {
                return Err(format!(
                    "ref must be a string or null in {key}, got {other}"
                ));
            }
        };
        out.push((text, ref_kind));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Value: protects=the wire contract (no id field — models never write
    /// indices, §11-8); fails_when=a schema key named id creeps in;
    /// why_new=pins the P0-1 fix at the tool boundary; seam=none;
    /// no_claim=provider-side schema acceptance.
    #[test]
    fn write_handoff_schema_has_no_id_field() {
        let tool = WriteHandoffTool::new(Arc::new(NotesStore::new(
            std::path::Path::new("/tmp"),
            "s1",
            "agent",
        )));
        let schema = tool.schema();
        let props = schema.get("properties").expect("properties");
        for key in ["decisions", "rejected", "next"] {
            let items = &props[key]["items"]["properties"];
            assert!(items.get("id").is_none(), "{key} items must not carry id");
            assert!(items.get("ref").is_some(), "{key} items carry ref");
        }
        assert!(props.get("id").is_none());
    }

    /// Value: protects=ref validation (an invented ref name rejects the
    /// call instead of silently dropping the entry);
    /// fails_when=parse_args accepts unknown kinds; why_new=pins §3.6 三道保险
    /// #3 at the tool boundary; seam=none; no_claim=model retry behaviour.
    #[test]
    fn write_handoff_rejects_unknown_ref_kind() {
        let err = parse_args(&json!({
            "decisions": [{"text": "x", "ref": "last_id"}]
        }))
        .expect_err("unknown kind must reject");
        assert!(err.contains("last_id"), "{err}");
        assert!(err.contains("last_read"), "{err} names the valid kinds");

        let ok = parse_args(&json!({
            "objective": "obj",
            "decisions": [{"text": "x", "ref": "last_read"}],
            "next": [{"text": "y", "ref": null}]
        }))
        .expect("valid refs parse");
        assert_eq!(ok.decisions[0].1, Some(RefKind::LastRead));
        assert_eq!(ok.next[0].1, None);
    }
}

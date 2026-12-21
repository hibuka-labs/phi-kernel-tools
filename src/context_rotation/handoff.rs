//! Mechanical handoff — the activity ledger (context rotation).
//!
//! Session 20260909_e7053736 proved the design rule "don't bet the handoff
//! on the LLM": 9/9 fallback nudges were ignored and the model re-read the
//! same files in all 10 windows. This module extracts the handoff
//! deterministically from the outgoing window's message list — zero model
//! participation:
//!
//! - **Covered actions**: every work tool call, mapped through a
//!   phimint-specific argument table (`read_file` → path+lines,
//!   `execute_command` → command head, ...). Context-management churn
//!   (`history_*`, `notes_read_*`) is excluded — it is not work.
//! - **Last narration**: the model's final non-empty assistant text, so the
//!   fresh window knows where the train stopped.
//!
//! The compactor injects the ledger into the fresh window via the existing
//! thread-hint slot and mirrors it to `notes/activity_ledger.md`, so even
//! at the smallest viable budget `notes_list_files` is never empty.

use agent_base::ChatMessage;

/// Keep at most this many distinct actions (the most recent ones).
const MAX_ENTRIES: usize = 30;
/// Per-entry char cap (paths/commands can be long; CJK-safe truncation).
const MAX_ENTRY_CHARS: usize = 80;
/// Last-narration char cap.
const MAX_NARRATION_CHARS: usize = 200;
/// Whole-ledger char cap (injected into every fresh window — must stay
/// small against a minimum viable budget of ~4k work-room tokens).
/// Overflow drops the OLDEST actions; the narration and the closing lines
/// are protected (see `extract_ledger`).
const MAX_LEDGER_CHARS: usize = 1200;

/// Keep at most this many artifact references (the most recent ones).
const MAX_INDEX_ENTRIES: usize = 10;
/// Whole-index char cap (same order as the ledger: tiny against a fresh
/// window's work room). Overflow drops the OLDEST artifacts; the header,
/// the omitted marker and the closing tag are protected (see
/// `extract_artifact_index`).
const MAX_INDEX_CHARS: usize = 2_000;

/// Extract the activity ledger from an outgoing window's messages.
///
/// Returns `None` when the window contains no work worth handing off (no
/// tool calls and no assistant narration — e.g. a window that died to its
/// seed).
pub fn extract_ledger(
    messages: &[ChatMessage],
    window_id: usize,
    has_history: bool,
) -> Option<String> {
    // Entry coordinates (§4.3: ledger entries carry `[id N]`) point at the
    // RESULT message — that is the body `History(op=read)` returns.
    let mut result_index: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    for (i, msg) in messages.iter().enumerate() {
        if let ChatMessage::Tool { tool_call_id, .. } = msg {
            result_index.insert(tool_call_id.clone(), i);
        }
    }
    let mut entries: Vec<(String, Option<usize>)> = Vec::new();
    let mut narration: Option<String> = None;

    for msg in messages {
        if let ChatMessage::Assistant {
            content,
            tool_calls,
            ..
        } = msg
        {
            if let Some(text) = content {
                let flat = one_line(text);
                if !flat.is_empty() {
                    // Keep the LAST narration — where the train stopped.
                    narration = Some(truncate_chars(&flat, MAX_NARRATION_CHARS));
                }
            }
            if let Some(calls) = tool_calls {
                for call in calls {
                    if let Some(entry) = ledger_entry(&call.name, &call.arguments)
                        && !entries.iter().any(|(e, _)| e == &entry)
                    {
                        entries.push((entry, result_index.get(&call.id).copied()));
                    }
                }
            }
        }
    }

    if entries.is_empty() && narration.is_none() {
        return None;
    }

    let mut out = String::from("<activity_ledger>\n");
    out.push_str("Covered in the previous window (do NOT redo this work):\n");

    // The narration and the closing line are what the fresh window needs
    // most ("where did the train stop" + what to do with the list), so they
    // claim their budget before any entry does. Entries then fill from the
    // newest backwards, so overflowing drops the OLDEST actions and never
    // the recent ones.
    //
    // Session 20261122_c2c1e323 is why: truncating the rendered string from
    // the head cut `Where you left off`, the closing line and the closing
    // tag, and kept the oldest ~13 of the last 30 actions — the opposite of
    // what MAX_ENTRIES intends, and the fresh window got an unclosed ledger
    // with no pointer to where the work stopped.
    let skipped = entries.len().saturating_sub(MAX_ENTRIES);
    let has_item_anchor = entries.iter().any(|(_, idx)| idx.is_some());
    let mut narration_block = String::new();
    if let Some(text) = narration {
        narration_block.push_str("Where you left off: ");
        narration_block.push_str(&text);
        narration_block.push('\n');
    }
    // §4.2-2: the full recovery pointer appears ONCE at the block tail;
    // entries carry only their short `[id N]` (B9: only when the face can
    // cash a history read).
    let legend = if has_item_anchor && has_history {
        format!("Full body: History(op=read, window_id={window_id}, item_id=<id>)\n")
    } else {
        String::new()
    };
    let tail = format!(
        "Continue from here; re-read a file only for details this ledger lacks.\n\
         {legend}</activity_ledger>"
    );
    // Reserve the widest omitted-line this window could print, so once the
    // real count is known the line can never push the total over the cap.
    let omitted_reserve = format!("- (+{} earlier actions omitted)\n", entries.len());
    let budget = MAX_LEDGER_CHARS
        .saturating_sub(out.chars().count())
        .saturating_sub(narration_block.chars().count())
        .saturating_sub(tail.len())
        .saturating_sub(omitted_reserve.chars().count());

    // Keep at least one entry even if it alone exceeds the budget, so an
    // overflowing ledger still points somewhere instead of coming back empty.
    let mut kept: Vec<&(String, Option<usize>)> = Vec::new();
    let mut used = 0usize;
    for entry in entries[skipped..].iter().rev() {
        let cost = 3 + entry.0.chars().count() + anchor_len(entry.1); // "- "+text+anchor+"\n"
        if used + cost > budget && !kept.is_empty() {
            break;
        }
        used += cost;
        kept.push(entry);
    }
    kept.reverse();

    let omitted = entries.len() - kept.len();
    if omitted > 0 {
        out.push_str(&format!("- (+{omitted} earlier actions omitted)\n"));
    }
    for (text, idx) in kept {
        out.push_str("- ");
        out.push_str(text);
        if let Some(id) = idx {
            out.push_str(&format!(" [id {id}]"));
        }
        out.push('\n');
    }
    out.push_str(&narration_block);
    out.push_str(&tail);
    Some(out)
}

/// Rendered length of an entry's short anchor.
fn anchor_len(idx: Option<usize>) -> usize {
    match idx {
        Some(id) => 4 + id.to_string().len(), // " [id N]"
        None => 0,
    }
}

/// Extract the artifact index (M3c, action-executor-design §6.1) from an
/// outgoing window's messages: the summary+reference lines that survive the
/// rotation while the bodies go with the archive. Bodies stay fetchable via
/// `obs.fetch('<id>')` — the index is their persistent part.
///
/// The recognised line is the engine's `artifact_line` shape (codexec
/// `artifacts.rs`, pinned example in both test suites — keep them in step):
///
/// ```text
/// artifact art_0001 (stdout, 240112 bytes): <summary> — obs.fetch('art_0001') for the full body
/// ```
///
/// Every message variant that carries prose is scanned — observation panes
/// arrive as shape-A user messages and tool results alike. Returns `None`
/// when the window spilled nothing.
pub fn extract_artifact_index(messages: &[ChatMessage]) -> Option<String> {
    extract_artifact_index_with_caps(messages, super::anchor::AnchorCaps::FULL, &|_| true)
}

/// [`extract_artifact_index`] with the receiving face's cashing verbs (B9)
/// and per-id liveness (B5): an expired artifact body makes its pointer a
/// dead letter — the entry is dropped rather than offered. `alive` answers
/// "does this capture id still have a body on disk".
pub fn extract_artifact_index_liveness(
    messages: &[ChatMessage],
    caps: super::anchor::AnchorCaps,
    alive: &dyn Fn(&str) -> bool,
) -> Option<String> {
    extract_artifact_index_with_caps(messages, caps, alive)
}

/// [`extract_artifact_index`] with the receiving face's cashing verbs (B9):
/// `obs.fetch` is a **code_cell Python API**, not a chat tool — without
/// `code_cell` the pointer suffixes are dead instructions, so the lines
/// degrade to plain summaries and the header names the history archive
/// instead of a fetch verb (review F6).
pub fn extract_artifact_index_with_caps(
    messages: &[ChatMessage],
    caps: super::anchor::AnchorCaps,
    alive: &dyn Fn(&str) -> bool,
) -> Option<String> {
    let mut entries: Vec<(String, String)> = Vec::new(); // (id, line), recency order
    for msg in messages {
        for text in message_texts(msg) {
            for line in text.lines() {
                let Some((id, line)) = artifact_ref_line(line) else {
                    continue;
                };
                if !alive(&id) {
                    continue; // B5: expired body — drop rather than offer
                }
                let line = if caps.code_cell {
                    line
                } else {
                    strip_obs_fetch(&line)
                };
                // Re-mention moves the entry to the end (most recent wins,
                // and one id occupies one line — never a stack of echoes).
                entries.retain(|(seen, _)| *seen != id);
                entries.push((id, line));
            }
        }
    }
    if entries.is_empty() {
        return None;
    }

    let skipped = entries.len().saturating_sub(MAX_INDEX_ENTRIES);
    let mut out = String::from("<artifact_index>\n");
    out.push_str(if caps.code_cell {
        "Spilled artifacts still fetchable from the previous window (fetch with obs.fetch('<id>') for the full body; print only the part you need):\n"
    } else {
        "Spilled artifact summaries from the previous window (full bodies travel with the history archive; this face has no code_cell, so they are not fetchable here):\n"
    });

    // Same budget discipline as the ledger: the header, the omitted marker
    // and the closing tag are protected, and entries fill from the newest
    // backwards — overflow drops the OLDEST artifacts, never the recent ones
    // and never the closing tag. (The previous head-truncation guard cut the
    // tail instead, i.e. the newest entries and `</artifact_index>` — the
    // opposite of what MAX_INDEX_ENTRIES intends.)
    let tail = "</artifact_index>";
    let omitted_reserve = format!("- (+{} earlier artifacts omitted)\n", entries.len());
    let budget = MAX_INDEX_CHARS
        .saturating_sub(out.chars().count())
        .saturating_sub(tail.chars().count())
        .saturating_sub(omitted_reserve.chars().count());

    // Keep at least one entry even if it alone exceeds the budget, so an
    // overflowing index still points somewhere instead of coming back empty.
    let mut kept: Vec<&(String, String)> = Vec::new();
    let mut used = 0usize;
    for entry in entries[skipped..].iter().rev() {
        let cost = 1 + entry.1.chars().count(); // line + '\n'
        if used + cost > budget && !kept.is_empty() {
            break;
        }
        used += cost;
        kept.push(entry);
    }
    kept.reverse();

    let omitted = entries.len() - kept.len();
    if omitted > 0 {
        out.push_str(&format!("- (+{omitted} earlier artifacts omitted)\n"));
    }
    for (_, line) in kept {
        out.push_str(line);
        out.push('\n');
    }
    out.push_str(tail);
    Some(out)
}

/// One `artifact_line`-shaped line → `(id, trimmed line)`. The `obs.fetch('`
/// tail is part of the signature: a prose mention of "artifact art_…" without
/// the fetch instruction is not a reference line.
pub(crate) fn artifact_ref_line(line: &str) -> Option<(String, String)> {
    let line = line.trim();
    let id = line.strip_prefix("artifact ")?.split_whitespace().next()?;
    if !id.starts_with("art_") || !line.contains("— obs.fetch('art_") {
        return None;
    }
    Some((id.to_string(), line.to_string()))
}

/// Drop the `— obs.fetch('art_xxxx') for the full body` pointer suffix from
/// a recognized artifact line — the degraded form for faces without
/// `code_cell` (the pointer would be a dead instruction).
fn strip_obs_fetch(line: &str) -> String {
    match line.find(" — obs.fetch(") {
        Some(i) => line[..i].to_string(),
        None => line.to_string(),
    }
}

/// The prose carrier of every message variant (`Custom` carries structured
/// data, not prose — skipped).
fn message_texts(msg: &ChatMessage) -> Vec<&str> {
    match msg {
        ChatMessage::System { content, .. } => vec![content],
        ChatMessage::User { content, .. } => vec![content],
        ChatMessage::Assistant { content, .. } => content.iter().map(String::as_str).collect(),
        ChatMessage::Tool { content, .. } => vec![content],
        ChatMessage::Custom { .. } => Vec::new(),
    }
}

/// Extract the plan state from an outgoing window's messages.
///
/// `UpdatePlan` is a display-only protocol whose calls *replace* the whole
/// checklist, so the live plan is the last call's `plan` plus the objective
/// of the most recent call that carried one — subsequent calls may omit the
/// objective and lean on the tool's session memory, which a fresh window
/// does not have, so a previously-injected `<plan>` block (the hint slot
/// echoes it into the window) supplies the fallback. Step text runs through
/// `normalize_step_text` (H2) and the block is capped at
/// [`MAX_PLAN_CHARS`] (H3) — the plan is the
/// task's spine and is never evicted. Returns the whole `<plan>` block for
/// the hint slot and the `notes/plan_state.md` mirror.
/// Plan block cap (digest design §7-H3): the spine is wide — a ledger
/// multiple — but unbounded steps can evict the whole strip (§8 self-harm).
/// Over the cap, steps drop oldest-first; `in_progress` and the objective
/// always survive.
pub const MAX_PLAN_CHARS: usize = 4_000;

pub fn extract_plan_state(messages: &[ChatMessage]) -> Option<String> {
    use agent_base::PlanStepStatus;

    // The update_plan walk lives in `handoff_format::plan_state` — one owner
    // for "what did the model's plan say" (the mechanical floor reads it too).
    let state = super::handoff_format::plan_state(messages)?;

    let mut out = String::from("<plan>\n");
    // H1: this is the model's OWN record, not system truth — say so at the
    // block's own strength (the handoff block's `may lag` matches it).
    out.push_str(
        "Standing plan (reflects your last UpdatePlan; may lag actual progress —\n\
         it is your own record: judge whether it still matches reality. The ledger\n\
         below is what actually happened):\n",
    );
    if let Some(obj) = state.objective {
        out.push_str("Objective: ");
        out.push_str(&obj);
        out.push('\n');
    }
    // H2: step text goes through `normalize_step_text` — the new window's
    // <plan> shows exactly what the tool and the user saw.
    let mut lines: Vec<(bool, String)> = state
        .plan
        .iter()
        .map(|item| {
            let status = match item.status {
                PlanStepStatus::Pending => "pending",
                PlanStepStatus::InProgress => "in_progress",
                PlanStepStatus::Completed => "completed",
            };
            let in_progress = matches!(item.status, PlanStepStatus::InProgress);
            (
                in_progress,
                format!(
                    "- [{status}] {}\n",
                    agent_base::normalize_step_text(&item.step)
                ),
            )
        })
        .collect();
    // H3: cap — keep in_progress always; the rest fill newest-first, so the
    // oldest steps are the ones that drop.
    let mut kept: Vec<Option<String>> = vec![None; lines.len()];
    let mut used = out.chars().count();
    for (i, (in_progress, line)) in lines.iter().enumerate().rev() {
        if *in_progress {
            used += line.chars().count();
            kept[i] = Some(line.clone());
        }
    }
    for (i, (in_progress, line)) in lines.iter().enumerate().rev() {
        if *in_progress {
            continue;
        }
        if used + line.chars().count() <= MAX_PLAN_CHARS {
            used += line.chars().count();
            kept[i] = Some(line.clone());
        }
    }
    for line in kept.into_iter().flatten() {
        out.push_str(&line);
    }
    lines.clear();
    out.push_str("</plan>");
    Some(out)
}

/// Map one tool call to a ledger line. `None` = not worth recording
/// (context-management churn) or nothing extractable.
fn ledger_entry(tool: &str, args_json: &str) -> Option<String> {
    let line = match tool {
        // Work tools with a known argument shape.
        "Read" => {
            let args = parse(args_json)?;
            str_field(&args, "path").map(|p| format!("read {p}{}", line_range(&args)))?
        }
        "Edit" => {
            let args = parse(args_json)?;
            str_field(&args, "path").map(|p| format!("edited {p}"))?
        }
        "Shell" => {
            let args = parse(args_json)?;
            str_field(&args, "command")
                .map(|c| format!("ran `{}`", truncate_chars(&one_line(&c), 60)))?
        }
        "RepoMap" => {
            let args = parse(args_json)?;
            match str_field(&args, "path") {
                Some(p) => format!("mapped structure of {p}"),
                None => "mapped repo structure".to_string(),
            }
        }
        "Agent" => {
            let args = parse(args_json)?;
            match str_field(&args, "action").as_deref() {
                Some("spawn") => {
                    // `task_name` is optional on the wire (derived at spawn
                    // time when omitted); fall back to a truncated `task` so
                    // a spawn without an explicit name still lands in the
                    // ledger.
                    match str_field(&args, "task_name").or_else(|| str_field(&args, "name")) {
                        Some(n) => format!("spawned sub-agent {n}"),
                        None => match str_field(&args, "task") {
                            Some(t) => {
                                format!("spawned sub-agent ({})", truncate_chars(&one_line(&t), 40))
                            }
                            None => "spawned sub-agent".to_string(),
                        },
                    }
                }
                Some("send") => match str_field(&args, "agent_path") {
                    Some(p) => format!("messaged {p}"),
                    None => "messaged sub-agent".to_string(),
                },
                Some("close") => match str_field(&args, "agent_path") {
                    Some(p) => format!("closed {p}"),
                    None => "closed sub-agent".to_string(),
                },
                Some("list") | None => return None,
                Some(_) => return None,
            }
        }
        "Notes" => {
            let args = parse(args_json)?;
            match str_field(&args, "action").as_deref() {
                Some("write") => str_field(&args, "path").map(|p| format!("note {p}"))?,
                _ => return None,
            }
        }
        // Private context-management churn — not work.
        "history_list_windows"
        | "history_list_items"
        | "history_read_item"
        | "history_search_contents"
        | "notes_list_files"
        | "notes_search_contents" => {
            return None;
        }
        // Unknown work tool: record the name plus its first string argument
        // (good enough to identify the call; keeps the ledger future-proof).
        _ => {
            let args = parse(args_json)?;
            let first = args
                .as_object()
                .and_then(|o| o.values().find_map(|v| v.as_str()));
            match first {
                Some(v) => format!("{tool} {}", truncate_chars(&one_line(v), 40)),
                None => tool.to_string(),
            }
        }
    };
    Some(truncate_chars(&line, MAX_ENTRY_CHARS))
}

fn parse(args_json: &str) -> Option<serde_json::Value> {
    serde_json::from_str(args_json).ok()
}

fn str_field(args: &serde_json::Value, key: &str) -> Option<String> {
    args.get(key)
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
}

/// `(L10-60)` suffix when the read was paginated.
fn line_range(args: &serde_json::Value) -> String {
    let offset = args.get("offset").and_then(|v| v.as_u64());
    let limit = args.get("limit").and_then(|v| v.as_u64());
    match (offset, limit) {
        (Some(o), Some(l)) => format!("(L{}-{})", o, o + l),
        (Some(o), None) => format!("(L{o}-)"),
        _ => String::new(),
    }
}

/// Collapse whitespace to single spaces (CJK-safe: char-based).
fn one_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Char-based truncation with an ASCII ellipsis (CJK fonts render `…`
/// double-width — never use it).
fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let head: String = s.chars().take(max.saturating_sub(3)).collect();
        format!("{head}...")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_base::ToolCallMessage;

    fn assistant(content: &str, calls: Vec<ToolCallMessage>) -> ChatMessage {
        ChatMessage::Assistant {
            content: if content.is_empty() {
                None
            } else {
                Some(content.to_string())
            },
            reasoning_content: None,
            thinking_signature: None,
            tool_calls: if calls.is_empty() { None } else { Some(calls) },
        }
    }

    fn call(name: &str, args: serde_json::Value) -> ToolCallMessage {
        ToolCallMessage {
            id: "t1".into(),
            name: name.into(),
            arguments: args.to_string(),
        }
    }

    #[test]
    fn extracts_work_actions_in_order() {
        let msgs = vec![assistant(
            "我先看结构。",
            vec![
                call("RepoMap", serde_json::json!({})),
                call("Read", serde_json::json!({"path": "README.md"})),
                call(
                    "Read",
                    serde_json::json!({"path": "src/main.rs", "offset": 10, "limit": 50}),
                ),
                call("Shell", serde_json::json!({"command": "cargo test --lib"})),
                call("Edit", serde_json::json!({"path": "src/lib.rs"})),
            ],
        )];
        let ledger = extract_ledger(&msgs, 12, true).unwrap();
        assert!(ledger.contains("<activity_ledger>"));
        assert!(ledger.contains("- mapped repo structure"));
        assert!(ledger.contains("- read README.md"));
        assert!(ledger.contains("- read src/main.rs(L10-60)"));
        assert!(ledger.contains("- ran `cargo test --lib`"));
        assert!(ledger.contains("- edited src/lib.rs"));
        assert!(ledger.contains("Where you left off: 我先看结构。"));
    }

    #[test]
    fn excludes_context_management_churn() {
        let msgs = vec![assistant(
            "",
            vec![
                call("history_list_windows", serde_json::json!({})),
                call("notes_list_files", serde_json::json!({})),
                call(
                    "Notes",
                    serde_json::json!({"action": "read", "path": "thread_hint.md"}),
                ),
                call("Agent", serde_json::json!({"action": "list"})),
            ],
        )];
        assert!(extract_ledger(&msgs, 12, true).is_none());
    }

    #[test]
    fn notes_writes_are_recorded() {
        let msgs = vec![assistant(
            "",
            vec![call(
                "Notes",
                serde_json::json!({"action": "write", "path": "thread_hint.md", "text": "..."}),
            )],
        )];
        let ledger = extract_ledger(&msgs, 12, true).unwrap();
        assert!(ledger.contains("- note thread_hint.md"));
    }

    #[test]
    fn dedups_repeated_reads() {
        let msgs = vec![assistant(
            "",
            vec![
                call("Read", serde_json::json!({"path": "README.md"})),
                call("Read", serde_json::json!({"path": "README.md"})),
                call("Read", serde_json::json!({"path": "src/lib.rs"})),
            ],
        )];
        let ledger = extract_ledger(&msgs, 12, true).unwrap();
        assert_eq!(ledger.matches("- read README.md").count(), 1);
        assert!(ledger.contains("- read src/lib.rs"));
    }

    #[test]
    fn keeps_most_recent_entries_when_overflowing() {
        let mut calls = Vec::new();
        for i in 0..40 {
            calls.push(call(
                "Read",
                serde_json::json!({"path": format!("file_{i:02}.rs")}),
            ));
        }
        let msgs = vec![assistant("", calls)];
        let ledger = extract_ledger(&msgs, 12, true).unwrap();
        assert!(ledger.contains("earlier actions omitted"));
        // The tail (most recent) survives; the head does not.
        assert!(!ledger.contains("file_00.rs"));
        assert!(ledger.contains("file_39.rs"));
    }

    /// Value: protects=the tail-first char budget — when `MAX_LEDGER_CHARS`
    /// (not `MAX_ENTRIES`) is the binding constraint, the newest actions and
    /// the `Where you left off` pointer survive while the OLDEST are dropped.
    /// fails_when=the rendered ledger is truncated from the head again
    /// (session 20261122_c2c1e323: the fresh window got an unclosed ledger,
    /// no narration, and the oldest entries of the last 30). seam=ledger
    /// rendering; no_claim=the exact number of entries that fit.
    #[test]
    fn char_budget_drops_the_oldest_entries_and_keeps_the_narration() {
        // 30 distinct paths whose lines overrun 1200 chars while staying at
        // exactly MAX_ENTRIES, so only the char cap can be what trims.
        let calls: Vec<_> = (0..30)
            .map(|i| {
                call(
                    "Read",
                    serde_json::json!({"path": format!("crates/some-module/src/file_{i:02}.rs")}),
                )
            })
            .collect();
        let msgs = vec![assistant("改到一半，下一步接 uninstall_tests。", calls)];
        let ledger = extract_ledger(&msgs, 12, true).unwrap();

        assert!(
            ledger.chars().count() <= MAX_LEDGER_CHARS,
            "cap must hold: {}",
            ledger.chars().count()
        );
        assert!(ledger.contains("earlier actions omitted"), "{ledger}");
        assert!(ledger.contains("file_29.rs"), "{ledger}");
        assert!(!ledger.contains("file_00.rs"), "{ledger}");
        assert!(ledger.contains("Where you left off: 改到一半"), "{ledger}");
        assert!(ledger.ends_with("</activity_ledger>"), "{ledger}");
    }

    #[test]
    fn long_command_and_narration_are_truncated() {
        let long_cmd = "x".repeat(300);
        let long_text = "思".repeat(300);
        let msgs = vec![assistant(
            &long_text,
            vec![call("Shell", serde_json::json!({"command": long_cmd}))],
        )];
        let ledger = extract_ledger(&msgs, 12, true).unwrap();
        assert!(ledger.contains("..."));
        assert!(ledger.chars().count() < 1000);
    }

    #[test]
    fn unknown_tool_falls_back_to_name_and_first_arg() {
        let msgs = vec![assistant(
            "",
            vec![call(
                "future_tool",
                serde_json::json!({"target": "something", "n": 3}),
            )],
        )];
        let ledger = extract_ledger(&msgs, 12, true).unwrap();
        assert!(ledger.contains("- future_tool something"));
    }

    #[test]
    fn spawn_agent_uses_task_name() {
        let msgs = vec![assistant(
            "",
            vec![call(
                "Agent",
                serde_json::json!({"action": "spawn", "task_name": "analyzer", "task": "read the code"}),
            )],
        )];
        let ledger = extract_ledger(&msgs, 12, true).unwrap();
        assert!(ledger.contains("- spawned sub-agent analyzer"));
    }

    #[test]
    fn send_and_close_are_recorded() {
        let msgs = vec![assistant(
            "",
            vec![
                call(
                    "Agent",
                    serde_json::json!({"action": "send", "agent_path": "root/analyzer", "message": "x"}),
                ),
                call(
                    "Agent",
                    serde_json::json!({"action": "close", "agent_path": "root/analyzer"}),
                ),
            ],
        )];
        let ledger = extract_ledger(&msgs, 12, true).unwrap();
        assert!(ledger.contains("- messaged root/analyzer"), "{ledger}");
        assert!(ledger.contains("- closed root/analyzer"), "{ledger}");
    }

    /// Value: protects=the optional-name path — `task_name` is no longer
    /// required on the wire (design §2.3), and a spawn that omits it must
    /// still land in the ledger via the `task` fallback instead of vanishing.
    /// fails_when=the arm returns None (or drops the entry) when task_name
    /// is absent. seam=ledger_entry; no_claim=the derived runtime name (the
    /// ledger sees the wire args, not the derivation).
    #[test]
    fn spawn_agent_without_task_name_falls_back_to_task() {
        let msgs = vec![assistant(
            "",
            vec![call(
                "Agent",
                serde_json::json!({"action": "spawn", "task": "read the code"}),
            )],
        )];
        let ledger = extract_ledger(&msgs, 12, true).unwrap();
        assert!(
            ledger.contains("- spawned sub-agent (read the code)"),
            "{ledger}"
        );
    }

    #[test]
    fn empty_window_yields_none() {
        let msgs = vec![
            ChatMessage::system("sys"),
            ChatMessage::user("hi"),
            assistant("", vec![]),
        ];
        assert!(extract_ledger(&msgs, 12, true).is_none());
    }

    // ---- the artifact index (M3c) ----

    /// The pinned model-face line — the same example codexec's `artifact_line`
    /// test pins. If that shape changes, change this matcher in the same
    /// breath.
    #[test]
    fn artifact_index_carries_the_pinned_reference_line() {
        let line = "artifact art_0001 (stdout, 11 bytes): first body — obs.fetch('art_0001') for the full body";
        let msgs = vec![ChatMessage::user(format!("[observation]\n{line}"))];
        let index = extract_artifact_index(&msgs).unwrap();
        assert!(index.contains("<artifact_index>"));
        assert!(index.contains(line), "{index}");
        assert!(index.contains("obs.fetch('<id>')"), "{index}");
    }

    #[test]
    fn artifact_index_scans_tool_results_and_dedups_by_id() {
        let line = "artifact art_0002 (observation, 40 bytes): body — obs.fetch('art_0002') for the full body";
        let msgs = vec![
            ChatMessage::user(format!("shape-A pane\n{line}")),
            ChatMessage::Tool {
                tool_call_id: "t1".into(),
                name: Some("code_cell".into()),
                content: format!("tool result\n{line}"),
                images: Vec::new(),
            },
        ];
        let index = extract_artifact_index(&msgs).unwrap();
        assert_eq!(
            index.matches("artifact art_0002").count(),
            1,
            "one id, one line — never a stack of echoes: {index}"
        );
    }

    #[test]
    fn artifact_index_keeps_the_most_recent_entries() {
        let mut msgs = Vec::new();
        for i in 1..=12 {
            let line = format!(
                "artifact art_{i:04} (stdout, 1 bytes): s — obs.fetch('art_{i:04}') for the full body"
            );
            msgs.push(ChatMessage::user(line));
        }
        let index = extract_artifact_index(&msgs).unwrap();
        assert!(index.contains("earlier artifacts omitted"), "{index}");
        assert!(!index.contains("artifact art_0001 ("), "{index}");
        assert!(index.contains("artifact art_0012 ("), "{index}");
    }

    /// Value: protects=the tail-first char budget — when `MAX_INDEX_CHARS`
    /// (not `MAX_INDEX_ENTRIES`) is the binding constraint, the newest
    /// artifacts and the closing tag survive while the OLDEST are dropped.
    /// fails_when=the index is truncated from the head again (the previous
    /// guard cut the newest entries and `</artifact_index>`). seam=index
    /// rendering; no_claim=the exact number of entries that fit.
    #[test]
    fn char_budget_drops_the_oldest_artifacts_and_keeps_the_closing_tag() {
        // Lines long enough that 10 of them overrun 2000 chars, so the char
        // cap — not MAX_INDEX_ENTRIES — is what trims.
        let body = "B".repeat(500);
        let mut msgs = Vec::new();
        for i in 1..=12 {
            let line = format!(
                "artifact art_{i:04} (stdout, 500 bytes): {body} — obs.fetch('art_{i:04}') for the full body"
            );
            msgs.push(ChatMessage::user(line));
        }
        let index = extract_artifact_index(&msgs).unwrap();

        assert!(
            index.chars().count() <= MAX_INDEX_CHARS,
            "cap must hold: {}",
            index.chars().count()
        );
        assert!(index.contains("earlier artifacts omitted"), "{index}");
        assert!(index.contains("artifact art_0012 ("), "{index}");
        assert!(!index.contains("artifact art_0003 ("), "{index}");
        assert!(index.ends_with("</artifact_index>"), "{index}");
    }

    #[test]
    fn a_prose_mention_without_the_fetch_instruction_is_not_a_reference() {
        let msgs = vec![
            ChatMessage::user("we minted artifact art_0001 yesterday"),
            assistant("artifact art_0002 is what we call them", vec![]),
        ];
        assert!(extract_artifact_index(&msgs).is_none());
    }

    /// The summarized real shape (acceptance 20261029_a8015baa): a big body's
    /// line carries the marker in the middle and is ONE line — that is what
    /// the extractor matches. (When codexec's `summary_of` leaked newlines
    /// into this line, real artifacts silently dropped out of the index; the
    /// one-line invariant is pinned there too.)
    #[test]
    fn a_summarized_real_shape_line_is_an_index_entry() {
        let line = "artifact art_0002 (stdout, 200001 bytes): BBBB BBBB ...[output truncated] BBBB BBBB — obs.fetch('art_0002') for the full body";
        let msgs = vec![ChatMessage::user(line.to_string())];
        let index = extract_artifact_index(&msgs).unwrap();
        assert!(index.contains(line), "{index}");
    }

    // ── extract_plan_state: the plan survives rotation, verbatim ──

    #[test]
    fn plan_state_reads_the_last_call_and_inherits_the_objective() {
        let msgs = vec![assistant(
            "",
            vec![
                call(
                    "UpdatePlan",
                    serde_json::json!({
                        "objective": "Install the Casdoor authentication system",
                        "plan": [
                            {"step": "Scaffold the module", "status": "completed"},
                            {"step": "Wire the provider", "status": "pending"},
                        ],
                    }),
                ),
                // Follow-up calls may omit the objective (the tool remembers
                // it) and replace the whole checklist.
                call(
                    "UpdatePlan",
                    serde_json::json!({
                        "plan": [{"step": "Wire the provider", "status": "in_progress"}],
                    }),
                ),
            ],
        )];
        let plan = extract_plan_state(&msgs).unwrap();
        assert!(
            plan.contains("Objective: Install the Casdoor authentication system"),
            "{plan}"
        );
        assert!(plan.contains("- [in_progress] Wire the provider"), "{plan}");
        assert!(
            !plan.contains("Scaffold the module"),
            "old steps are replaced: {plan}"
        );
    }

    #[test]
    fn plan_state_objective_falls_back_to_the_previous_hint_block() {
        let prior_hint = "<plan>\nStanding plan (update it with UpdatePlan as you progress):\n\
             Objective: Ship the v2 landing page\n- [pending] a\n</plan>";
        let msgs = vec![
            ChatMessage::system(prior_hint),
            assistant(
                "",
                vec![call(
                    "UpdatePlan",
                    serde_json::json!({
                        "plan": [{"step": "b", "status": "in_progress"}],
                    }),
                )],
            ),
        ];
        let plan = extract_plan_state(&msgs).unwrap();
        assert!(
            plan.contains("Objective: Ship the v2 landing page"),
            "{plan}"
        );
        assert!(plan.contains("- [in_progress] b"), "{plan}");
    }

    #[test]
    fn plan_state_skips_malformed_calls_like_the_live_tool() {
        let msgs = vec![assistant(
            "",
            vec![
                call(
                    "UpdatePlan",
                    serde_json::json!({"plan": [{"step": "keep me", "status": "pending"}]}),
                ),
                ToolCallMessage {
                    id: "tc_bad".into(),
                    name: "UpdatePlan".into(),
                    // Truncated arguments (the mimo truncation pathology).
                    arguments: "{\"plan\": [{\"step\": \"dro".into(),
                },
            ],
        )];
        let plan = extract_plan_state(&msgs).unwrap();
        assert!(plan.contains("- [pending] keep me"), "{plan}");
    }

    #[test]
    fn plan_state_is_none_without_a_valid_plan_call() {
        let msgs = vec![
            assistant("", vec![call("Read", serde_json::json!({"path": "a"}))]),
            assistant("", vec![]),
        ];
        assert!(extract_plan_state(&msgs).is_none());
    }

    /// Value: protects=H2 (the <plan> block shows what the tool and user
    /// saw — `normalize_step_text`: numbering stripped, 60-char cap);
    /// fails_when=extract renders raw step text; why_new=digest design §7-H2
    /// superseded the old verbatim rule; seam=normalize_step_text;
    /// no_claim=UI rendering elsewhere.
    #[test]
    fn plan_step_text_is_normalized() {
        let msgs = vec![assistant(
            "",
            vec![call(
                "UpdatePlan",
                serde_json::json!({"plan": [{"step": "Step 3: do the thing", "status": "pending"}]}),
            )],
        )];
        let plan = extract_plan_state(&msgs).unwrap();
        assert!(
            plan.contains("do the thing"),
            "numbering prefix stripped: {plan}"
        );
        assert!(!plan.contains("Step 3"), "raw prefix must not leak");
        let long = "x".repeat(300);
        let msgs = vec![assistant(
            "",
            vec![call(
                "UpdatePlan",
                serde_json::json!({"plan": [{"step": long, "status": "pending"}]}),
            )],
        )];
        let plan = extract_plan_state(&msgs).unwrap();
        assert!(!plan.contains(&long), "H2 caps step text at 60 chars");
    }

    /// Value: protects=H1 (the plan block declares itself the model's own
    /// possibly-stale record); fails_when=the disclaimer vanishes;
    /// why_new=digest design §7-H1; seam=block text; no_claim=model trust.
    #[test]
    fn plan_block_carries_staleness_disclaimer() {
        let msgs = vec![assistant(
            "",
            vec![call(
                "UpdatePlan",
                serde_json::json!({"objective": "obj", "plan": [{"step": "a", "status": "in_progress"}]}),
            )],
        )];
        let plan = extract_plan_state(&msgs).unwrap();
        assert!(plan.contains("your own record"), "H1 disclaimer: {plan}");
        assert!(plan.contains("may lag"), "H1 staleness mark: {plan}");
    }

    /// Value: protects=H3 (MAX_PLAN_CHARS: steps drop oldest-first, the
    /// objective and in_progress survive — an unbounded plan must not evict
    /// the whole strip); fails_when=the cap eats the spine rows;
    /// why_new=digest design §7-H3; seam=cap; no_claim=plan usefulness.
    #[test]
    fn plan_cap_keeps_in_progress_and_objective() {
        let mut plan: Vec<serde_json::Value> = (0..40)
            .map(|i| {
                serde_json::json!({"step": format!("step {i} {}", "y".repeat(80)), "status": "completed"})
            })
            .collect();
        plan.push(serde_json::json!({"step": "the current one", "status": "in_progress"}));
        let msgs = vec![assistant(
            "",
            vec![call(
                "UpdatePlan",
                serde_json::json!({"objective": "keep me", "plan": plan}),
            )],
        )];
        let block = extract_plan_state(&msgs).unwrap();
        assert!(block.chars().count() < MAX_PLAN_CHARS + 200, "capped");
        assert!(block.contains("Objective: keep me"), "objective survives");
        assert!(block.contains("the current one"), "in_progress survives");
        assert!(
            !block.contains("step 0 "),
            "oldest completed step drops first"
        );
    }

    /// Value: protects=§4.2-2 (the full recovery pointer appears exactly
    /// once per block — entries carry only short ids); fails_when=every
    /// entry shouts the retrieval command or the legend vanishes;
    /// why_new=pins the cross-slot legend rule; seam=window_id;
    /// no_claim=history behaviour.
    #[test]
    fn full_pointer_once_per_block() {
        let msgs = vec![
            ChatMessage::user("task"),
            ChatMessage::assistant_tool_call("t1", "Read", r#"{"path":"a.rs"}"#),
            ChatMessage::tool("t1", "File: a.rs (lines 1-2 of 2)\n   1|x\n   2|y\n"),
        ];
        let ledger = extract_ledger(&msgs, 12, true).unwrap();
        assert_eq!(ledger.matches("History(op=").count(), 1, "{ledger}");
        assert!(
            ledger.contains(" [id 2]"),
            "entries carry short ids: {ledger}"
        );
        let digest = super::super::result_digest::extract_result_digest(
            &msgs,
            12,
            true,
            usize::MAX,
            super::super::anchor::AnchorCaps::FULL,
        )
        .unwrap();
        assert_eq!(digest.matches("History(op=").count(), 1, "{digest}");
    }

    /// Value: protects=B9 (no dead pointers): without `code_cell` the
    /// artifact index degrades to plain summaries — `obs.fetch` is a
    /// code_cell Python API, not a chat tool; fails_when=the caps variant
    /// still renders obs.fetch instructions; why_new=pins review F6;
    /// seam=caps; no_claim=obs API behaviour.
    #[test]
    fn no_artifact_anchor_without_code_cell() {
        let msgs = vec![ChatMessage::user(
            "artifact art_0001 (stdout, 11 bytes): first body — obs.fetch('art_0001') for the full body",
        )];
        let full = extract_artifact_index(&msgs).unwrap();
        assert!(
            full.contains("obs.fetch('art_0001')"),
            "full face keeps the verb"
        );
        let capped = extract_artifact_index_with_caps(
            &msgs,
            super::super::anchor::AnchorCaps {
                history: true,
                code_cell: false,
            },
            &|_| true,
        )
        .unwrap();
        assert!(!capped.contains("obs.fetch"), "no dead fetch verb");
        assert!(capped.contains("first body"), "the summary survives");
        assert!(
            capped.contains("history archive"),
            "header names the real recovery path"
        );
    }

    /// Value: protects=B5 (an expired artifact body drops its entry — a
    /// pointer to nothing is worse than silence); fails_when=dead ids ride;
    /// why_new=pins §13-B5; seam=liveness callback; no_claim=store GC.
    #[test]
    fn expired_artifact_entries_are_dropped() {
        let msgs = vec![ChatMessage::user(
            "artifact art_0001 (stdout, 11 bytes): spilled — obs.fetch('art_0001') for the full body",
        )];
        assert!(extract_artifact_index(&msgs).is_some(), "alive: kept");
        assert_eq!(
            extract_artifact_index_with_caps(
                &msgs,
                super::super::anchor::AnchorCaps::FULL,
                &|id| id != "art_0001"
            ),
            None,
            "expired: dropped"
        );
    }
}

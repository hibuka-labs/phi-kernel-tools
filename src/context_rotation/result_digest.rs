//! Result digest — the mechanical content layer (design:
//! `notes/token-budget-result-digest-design.md`).
//!
//! The outgoing window's `read_file` / `execute_command` results ride into
//! the fresh window as **bounded excerpts**: reads keep their head, commands
//! their tail, every entry says how much was omitted and carries its
//! `[id N]` recovery coordinate. Pure text, zero LLM calls, deterministic
//! and replayable — the same budget discipline as the ledger (drop oldest,
//! keep newest, protect the scaffold).
//!
//! TODO (design §7-F1 / §11-2, accepted risk): command output may carry
//! secrets (`.env` contents, `sk-…` tokens). First version does no redaction
//! or path filtering — the raw text is already in the archive and the
//! excerpt is bounded; revisit if the risk profile changes.
//!
//! Excerpts never rewrite anything: full bodies stay in the archive
//! (`history(op=read, window_id, item_id)`), and results covered by the
//! near band are skipped entirely — one copy of a result, never two.

use std::collections::HashMap;

use agent_base::types::ChatMessage;

use super::anchor::AnchorCaps;
use super::handoff::artifact_ref_line;

/// Whole-block cap (design §8; ≈ ledger's 1200 — same order of magnitude).
pub const MAX_DIGEST_CHARS: usize = 1_500;
/// Entry count cap (§8): one window's active files peak at 3–5, ×2 for
/// commands.
pub const MAX_DIGEST_ENTRIES: usize = 10;
/// Per-entry excerpt cap (§8): `File:` head + 3–4 lines, or a command tail.
pub const MAX_DIGEST_ENTRY_CHARS: usize = 200;

/// What produced the excerpt (design §3 `DigestEntry.kind`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DigestKind {
    ReadFile {
        path: String,
        /// Every range of this file the window read (§7-C2: same file,
        /// different offsets — one entry, ranges listed).
        ranges: Vec<String>,
        /// Total lines of the file, when the header named it.
        range_total: Option<usize>,
    },
    Command {
        exit_code: Option<i64>,
    },
}

/// One excerpt (design §3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DigestEntry {
    pub kind: DigestKind,
    /// The fact head's label: the command line for execs (reads carry their
    /// path in `kind`).
    pub label: String,
    pub excerpt: String,
    /// Original result chars/lines — the omission figure derives from these.
    pub body_chars: usize,
    pub body_lines: usize,
    pub window_id: usize,
    pub item_id: usize,
    /// Same (path+range) / same command seen this many times (§7-C1/C3).
    pub repeat: usize,
    /// The file was edited after this read (§7-C4) — dropped before render.
    pub stale: bool,
    /// Pictures in the result — excerpt degrades to a residue line (§7-B4).
    pub images: usize,
}

/// Tool names whose results the digest carries (§4.1 whitelist of two).
const WHITELIST: [&str; 2] = ["read_file", "execute_command"];

/// The result→tool pairing map: the engine pushes results without names
/// (`ChatMessage::tool()` → `name: None`), so names and args come from the
/// assistant's `tool_calls` (§4.1). A retried id keeps its last definition
/// (§7-A2); parallel calls dispatch per id (§7-A3).
fn call_map(messages: &[ChatMessage]) -> HashMap<String, (String, serde_json::Value)> {
    let mut map = HashMap::new();
    for msg in messages {
        if let ChatMessage::Assistant {
            tool_calls: Some(calls),
            ..
        } = msg
        {
            for call in calls {
                let args = serde_json::from_str(&call.arguments).unwrap_or(serde_json::Value::Null);
                map.insert(call.id.clone(), (call.name.clone(), args));
            }
        }
    }
    map
}

fn path_arg(args: &serde_json::Value) -> Option<String> {
    args.get("path")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string)
}

fn command_arg(args: &serde_json::Value) -> Option<String> {
    args.get("command")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string)
}

/// B6: escape sequences and control chars poison tokens and break marker
/// assertions. Keep \n and \t (structure), drop the rest.
fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            while let Some(&n) = chars.peek() {
                chars.next();
                if n.is_ascii_alphabetic() || n == '\u{7}' {
                    break;
                }
            }
            continue;
        }
        if c == '\n' || c == '\t' || !c.is_control() {
            out.push(c);
        }
    }
    out
}

fn is_blank(s: &str) -> bool {
    let t = s.trim();
    t.is_empty() || t == "(empty)"
}

/// §7-B2: a pure error stub is kept — but only that line.
fn error_stub_line(s: &str) -> Option<&str> {
    let t = s.trim();
    (t.starts_with("[Error]:") && !t.contains('\n')).then_some(t)
}

/// `File: {path} (lines {s}-{e} of {total})` — the read result's first line
/// (read_file.rs output shape). Returns (path, range_shown, total).
fn parse_file_header(line: &str) -> Option<(String, String, Option<usize>)> {
    let rest = line.trim().strip_prefix("File: ")?;
    let (path, tail) = rest.split_once(" (lines ")?;
    let tail = tail.trim_end_matches(')');
    let mut parts = tail.split(' ');
    let range = parts.next()?; // "330-420"
    let total = parts.nth(1).and_then(|n| n.trim().parse::<usize>().ok());
    let (start, end) = range.split_once('-').unwrap_or((range, range));
    let range_shown = format!("L{start}-L{end}");
    Some((path.trim().to_string(), range_shown, total))
}

fn exit_code_of(text: &str) -> Option<i64> {
    // `… [exit code: 101]` lives at the tail (local_shell.rs).
    let idx = text.rfind("exit code:")?;
    let rest = &text[idx + "exit code:".len()..];
    let digits: String = rest
        .chars()
        .skip_while(|c| c.is_whitespace())
        .take_while(|c| c.is_ascii_digit() || *c == '-')
        .collect();
    digits.parse().ok()
}

/// The entry label: one short line (§4.2 — the head is a fact line, not a
/// scroll).
fn command_label(raw: &str) -> String {
    let one: String = raw.chars().take(60).collect();
    if raw.chars().count() > 60 {
        format!("`{one}…`")
    } else {
        format!("`{one}`")
    }
}

/// Split a batch read result on its `File:` headers (§7-A4): one chunk per
/// file; inline `[Error]:` lines become their own chunks (§7-B2).
fn split_batch_read(body: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut current: Option<String> = None;
    for line in body.lines() {
        if line.trim_start().starts_with("File: ") {
            if let Some(prev) = current.take() {
                out.push(prev);
            }
            current = Some(format!("{line}\n"));
        } else if line.trim_start().starts_with("[Error]:") {
            if let Some(prev) = current.take() {
                out.push(prev);
            }
            out.push(line.to_string());
        } else if let Some(cur) = current.as_mut() {
            cur.push_str(line);
            cur.push('\n');
        }
    }
    if let Some(prev) = current.take() {
        out.push(prev);
    }
    out
}

/// Shape one excerpt (§4.2): reads keep head lines (the `File:` line is
/// hoisted into the entry head), commands keep the tail plus a verdict head
/// when there is one. Line boundaries respected; a superlong single line is
/// cut by chars (§7-D6); counting is by chars (§7-D7).
fn shape_excerpt(read: bool, body: &str, budget: usize) -> (String, usize) {
    let body = strip_ansi(body);
    let mut kept: Vec<&str> = Vec::new();
    if read {
        let mut used = 0usize;
        for line in body.lines() {
            if line.trim_start().starts_with("File: ") {
                continue;
            }
            let cost = line.chars().count() + 1;
            if used + cost > budget {
                break;
            }
            used += cost;
            kept.push(line);
        }
    } else {
        let lines: Vec<&str> = body.lines().collect();
        let mut head_kept = false;
        if let Some(first) = lines.first() {
            let t = first.trim();
            if t.starts_with("[Command Failed") || t.starts_with("[Command Timed Out]") {
                kept.push(first);
                head_kept = true;
            }
        }
        let mut used: usize = kept.iter().map(|l| l.chars().count() + 1).sum();
        let mut tail: Vec<&str> = Vec::new();
        for (idx, line) in lines.iter().enumerate().rev() {
            if head_kept && idx == 0 {
                continue;
            }
            let cost = line.chars().count() + 1;
            if used + cost > budget {
                break;
            }
            used += cost;
            tail.push(line);
        }
        tail.reverse();
        kept.extend(tail);
    }
    // D6: no newline survived (minified line) — cut by chars.
    if kept.is_empty() {
        let cut: String = body.chars().take(budget).collect();
        return (cut, 1);
    }
    (kept.join("\n"), kept.len())
}

/// B4: a result with pictures degrades to the family's residue line.
fn residue_line() -> String {
    "[an image attached earlier — call view_image(path) to re-inspect]".to_string()
}

fn omit_label(read: bool, body_chars: usize, body_lines: usize, excerpt: &str) -> String {
    if read {
        let shown = excerpt.lines().count();
        let omitted = body_lines.saturating_sub(shown);
        format!("{omitted} lines omitted")
    } else {
        let omitted = body_chars.saturating_sub(excerpt.chars().count());
        if omitted >= 1000 {
            format!("~{}K chars omitted", (omitted + 500) / 1000)
        } else {
            format!("{omitted} chars omitted")
        }
    }
}

/// Extract the digest block for one fresh window.
///
/// * `window_id` — the **archived** window id (§7-E2: never `current`).
/// * `archived` — the archive's outcome (§7-E1): without it a history
///   pointer is a lie, so the legend degrades to re-read/re-run.
/// * `band_start` — message indices `≥ band_start` rode the near band
///   verbatim; digest skips them (one copy of a result, never two — the
///   cross-layer obligation, design §10-16).
/// * `caps` — the receiving face's cashing verbs (B9): without `history` a
///   history pointer is a dead instruction, so the legend degrades to
///   re-read like an unarchived window.
pub fn extract_result_digest(
    messages: &[ChatMessage],
    window_id: usize,
    archived: bool,
    band_start: usize,
    caps: AnchorCaps,
) -> Option<String> {
    let calls = call_map(messages);

    // §7-C4: a read followed by an edit of the same path is stale.
    let mut edits: Vec<(String, usize)> = Vec::new();
    for (i, msg) in messages.iter().enumerate() {
        if let ChatMessage::Tool { tool_call_id, .. } = msg
            && let Some((name, args)) = calls.get(tool_call_id)
            && matches!(name.as_str(), "edit_file" | "write_file")
            && let Some(path) = path_arg(args)
        {
            edits.push((path, i));
        }
    }

    // Candidates in recency order; dedup keys collapse repeats (§7-C).
    let mut entries: Vec<(String, DigestEntry)> = Vec::new(); // (dedup key, entry)
    for (i, msg) in messages.iter().enumerate() {
        if i >= band_start {
            break; // the near band owns the tail (§10-16)
        }
        let ChatMessage::Tool {
            tool_call_id,
            content,
            images,
            ..
        } = msg
        else {
            continue;
        };
        let Some((name, args)) = calls.get(tool_call_id) else {
            continue; // §7-A1: orphan result, untyped
        };
        if !WHITELIST.contains(&name.as_str()) {
            continue; // §7-A5
        }
        if is_blank(content) {
            continue; // §7-B1
        }
        if content.lines().any(|l| artifact_ref_line(l).is_some()) {
            continue; // §7-B3: spilled to the artifact store
        }
        let read = name == "read_file";
        let body_chars = content.chars().count();
        let body_lines = content.lines().count();

        // §7-B2 / §7-A4: chunk the body.
        let chunks: Vec<String> = if let Some(err) = error_stub_line(content) {
            vec![err.to_string()]
        } else if read {
            split_batch_read(content)
        } else {
            vec![content.clone()]
        };

        for chunk in chunks {
            let (kind, key, label, stale) = if read {
                let first = chunk.lines().next().unwrap_or_default();
                if let Some((path, range_shown, range_total)) = parse_file_header(first) {
                    let stale = edits.iter().any(|(p, j)| *p == path && *j > i);
                    (
                        DigestKind::ReadFile {
                            path: path.clone(),
                            ranges: vec![range_shown],
                            range_total,
                        },
                        format!("read {path}"),
                        String::new(),
                        stale,
                    )
                } else if let Some(err) = error_stub_line(&chunk) {
                    (
                        DigestKind::Command { exit_code: None },
                        format!("err {err}"),
                        String::new(),
                        false,
                    )
                } else {
                    continue;
                }
            } else {
                (
                    DigestKind::Command {
                        exit_code: exit_code_of(&chunk),
                    },
                    format!("exec {}", command_arg(args).unwrap_or_default()),
                    command_label(command_arg(args).unwrap_or_default().as_str()),
                    false,
                )
            };

            let (excerpt, _shown) = if images.is_empty() {
                shape_excerpt(read, &chunk, MAX_DIGEST_ENTRY_CHARS)
            } else {
                (residue_line(), 1)
            };

            if let Some((_, existing)) = entries.iter_mut().find(|(k, _)| *k == key) {
                // §7-C1/C2/C3: collapse — newest content wins, ranges
                // accumulate (one entry per file), count grows.
                existing.repeat += 1;
                existing.item_id = i;
                existing.body_chars = body_chars;
                existing.body_lines = body_lines;
                existing.stale = stale;
                existing.images = images.len();
                existing.excerpt = excerpt;
                if let DigestKind::ReadFile {
                    ranges,
                    range_total,
                    ..
                } = &mut existing.kind
                    && let DigestKind::ReadFile {
                        ranges: new_ranges,
                        range_total: new_total,
                        ..
                    } = kind
                {
                    for r in new_ranges {
                        if !ranges.contains(&r) {
                            ranges.push(r);
                        }
                    }
                    if range_total.is_none() {
                        *range_total = new_total;
                    }
                }
                continue;
            }
            entries.push((
                key,
                DigestEntry {
                    kind,
                    label,
                    excerpt,
                    body_chars,
                    body_lines,
                    window_id,
                    item_id: i,
                    repeat: 1,
                    stale,
                    images: images.len(),
                },
            ));
        }
    }

    // §7-C4: stale entries never render (§11-1: never feed old content).
    entries.retain(|(_, e)| !e.stale);
    if entries.is_empty() {
        return None; // §7-G1: no empty shells
    }

    Some(render_block(
        entries.into_iter().map(|(_, e)| e).collect(),
        window_id,
        archived && caps.history,
    ))
}

/// Render the §5 block: scaffold first (open / legend / close /
/// omitted-reserve), entries filled newest-first (D1/D3, ≥1 kept D4),
/// displayed oldest→newest.
fn render_block(entries: Vec<DigestEntry>, window_id: usize, archived: bool) -> String {
    let header = format!(
        "<result_digest window={window_id} — excerpts, not full output; full bodies are in history>"
    );
    let legend = if archived {
        format!("Full body: history(op=read, window_id={window_id}, item_id=<id>)")
    } else {
        "Full body: re-read the file or re-run the command (this window was not archived)"
            .to_string()
    };
    let close = "</result_digest>".to_string();
    let omitted_reserve = format!("(+{} earlier results omitted)", entries.len());

    let mut kept: Vec<DigestEntry> = Vec::new();
    let mut dropped = 0usize;
    {
        let budget = MAX_DIGEST_CHARS
            .saturating_sub(header.chars().count() + 2)
            .saturating_sub(legend.chars().count() + 1)
            .saturating_sub(close.chars().count() + 1)
            .saturating_sub(omitted_reserve.chars().count());
        let mut used = 0usize;
        for entry in entries.iter().rev() {
            if kept.len() >= MAX_DIGEST_ENTRIES {
                dropped += 1;
                continue;
            }
            let cost = render_entry(entry).chars().count() + 1;
            if used + cost > budget && !kept.is_empty() {
                dropped += 1;
                continue;
            }
            used += cost;
            kept.push(entry.clone());
        }
    }
    kept.reverse();

    let mut out = String::new();
    out.push_str(&header);
    out.push('\n');
    if dropped > 0 {
        out.push_str(&format!("(+{dropped} earlier results omitted)\n"));
    }
    for entry in &kept {
        out.push_str(&render_entry(entry));
        out.push('\n');
    }
    out.push_str(&legend);
    out.push('\n');
    out.push_str(&close);
    out
}

/// One entry: the fact head (`[id N; … omitted]`) plus the shaped excerpt.
fn render_entry(entry: &DigestEntry) -> String {
    let omit = omit_label(
        matches!(entry.kind, DigestKind::ReadFile { .. }),
        entry.body_chars,
        entry.body_lines,
        &entry.excerpt,
    );
    let repeat = match entry.repeat {
        1 => String::new(),
        n => format!(" ×{n}"),
    };
    let head = match &entry.kind {
        DigestKind::ReadFile {
            path,
            ranges,
            range_total,
        } => {
            let total = match range_total {
                Some(t) => format!(" of {t}"),
                None => String::new(),
            };
            format!(
                "- read_file {path} ({}{total}){repeat} [id {}; {omit}]:",
                ranges.join(", "),
                entry.item_id
            )
        }
        DigestKind::Command { exit_code } => {
            let code = match exit_code {
                Some(c) => format!("exit {c}"),
                None => "no exit code".to_string(),
            };
            format!(
                "- exec {} ({code}{repeat}) [id {}; {omit}]:",
                entry.label, entry.item_id
            )
        }
    };
    format!("{head}\n{}", entry.excerpt)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(id: &str, name: &str, args: serde_json::Value) -> ChatMessage {
        ChatMessage::assistant_tool_call(id, name, args.to_string())
    }

    fn result(id: &str, content: &str) -> ChatMessage {
        ChatMessage::tool(id, content)
    }

    fn read_body() -> String {
        "File: src/uninstall_tests.rs (lines 330-420 of 812)\n\
           330|fn test_remove_installed() {\n\
           331|    let dir = tempdir().unwrap();\n\
           332|    assert!(dir.exists());\n"
            .to_string()
    }

    fn read_msgs() -> Vec<ChatMessage> {
        vec![
            ChatMessage::user("task"),
            call(
                "t1",
                "read_file",
                serde_json::json!({"path": "src/uninstall_tests.rs"}),
            ),
            result("t1", &read_body()),
        ]
    }

    /// Value: protects=§4.2 read shaping (header hoisted, head kept, line
    /// boundaries); fails_when=the File: line duplicates in the excerpt or
    /// lines split; why_new=pins §10-1; seam=none; no_claim=read quality.
    #[test]
    fn read_excerpt_keeps_header_and_first_lines() {
        let block =
            extract_result_digest(&read_msgs(), 12, true, usize::MAX, AnchorCaps::FULL).unwrap();
        assert!(
            block.contains("read_file src/uninstall_tests.rs (L330-L420 of 812)"),
            "hoisted header: {block}"
        );
        assert!(
            block.contains("fn test_remove_installed()"),
            "head lines kept"
        );
        assert!(
            !block.contains("File: src/uninstall_tests.rs"),
            "no duplicate File: line in the excerpt"
        );
    }

    /// Value: protects=§4.2 command shaping (tail + exit code + verdict
    /// head); fails_when=the tail or the exit code is lost; why_new=pins
    /// §10-2; seam=none; no_claim=command semantics.
    #[test]
    fn command_excerpt_keeps_tail_and_exit_code() {
        let body = "[Command Failed (exit code: 101)]\n\
            compiling a\n\
            compiling b\n\
            test result: FAILED. 3 passed; 1 failed\n\
            [exit code: 101]";
        let msgs = vec![
            ChatMessage::user("task"),
            call(
                "t1",
                "execute_command",
                serde_json::json!({"command": "cargo test --release"}),
            ),
            result("t1", body),
        ];
        let block = extract_result_digest(&msgs, 12, true, usize::MAX, AnchorCaps::FULL).unwrap();
        assert!(
            block.contains("exec `cargo test --release`"),
            "label: {block}"
        );
        assert!(block.contains("exit 101"), "exit code kept");
        assert!(block.contains("test result: FAILED"), "tail kept");
        assert!(block.contains("[Command Failed"), "verdict head kept");
    }

    /// Value: protects=§4.3 budget (oldest dropped, newest kept, scaffold
    /// intact); fails_when=overflow eats the newest or the closing tag;
    /// why_new=pins §10-3; seam=cap; no_claim=which excerpts matter.
    #[test]
    fn char_budget_drops_the_oldest_results() {
        let mut msgs = vec![ChatMessage::user("task")];
        for i in 0..12 {
            let body = format!(
                "File: f{i}.rs (lines 1-2 of 2)\n   1|content {i} {}\n",
                "z".repeat(150)
            );
            msgs.push(call(
                &format!("c{i}"),
                "read_file",
                serde_json::json!({"path": format!("f{i}.rs")}),
            ));
            msgs.push(result(&format!("c{i}"), &body));
        }
        let block = extract_result_digest(&msgs, 12, true, usize::MAX, AnchorCaps::FULL).unwrap();
        assert!(
            block.starts_with("<result_digest window=12"),
            "scaffold: {block}"
        );
        assert!(block.ends_with("</result_digest>"), "close survives");
        assert!(block.contains("f11.rs"), "newest kept");
        assert!(!block.contains("f0.rs"), "oldest dropped");
        assert!(block.contains("earlier results omitted"), "count line");
    }

    /// Value: protects=§5 markers (block-level statement + per-entry fact
    /// quantity); fails_when=markers become imperatives or vanish;
    /// why_new=pins §10-4 (the anti-overfit rule); seam=none;
    /// no_claim=model compliance.
    #[test]
    fn partial_marker_is_present() {
        let block =
            extract_result_digest(&read_msgs(), 12, true, usize::MAX, AnchorCaps::FULL).unwrap();
        assert!(
            block.contains("— excerpts, not full output"),
            "block statement"
        );
        assert!(
            block.contains("[id 2; ") && block.contains("omitted]"),
            "per-entry fact: {block}"
        );
    }

    /// Value: protects=§5 rule 3 (the full pointer appears exactly once —
    /// entries carry only short ids); fails_when=every entry shouts the
    /// retrieval command; why_new=pins §10-5; seam=none;
    /// no_claim=history tool behaviour.
    #[test]
    fn pointer_appears_exactly_once() {
        let block =
            extract_result_digest(&read_msgs(), 12, true, usize::MAX, AnchorCaps::FULL).unwrap();
        assert_eq!(
            block.matches("history(op=").count(),
            1,
            "one legend line only: {block}"
        );
        assert!(block.contains("Full body: history(op=read, window_id=12, item_id=<id>)"));
    }

    /// Value: protects=§7-A4 (batch reads split per File: header, entries
    /// share the message's item_id); fails_when=a batch becomes one blob;
    /// why_new=pins §10-6; seam=none; no_claim=per-file accuracy.
    #[test]
    fn batch_read_splits_by_file_header() {
        let body =
            "File: a.rs (lines 1-2 of 2)\n   1|alpha\nFile: b.rs (lines 1-1 of 1)\n   1|beta\n";
        let msgs = vec![
            ChatMessage::user("task"),
            call(
                "t1",
                "read_file",
                serde_json::json!({"paths": ["a.rs", "b.rs"]}),
            ),
            result("t1", body),
        ];
        let block = extract_result_digest(&msgs, 7, true, usize::MAX, AnchorCaps::FULL).unwrap();
        assert!(block.contains("read_file a.rs"), "first file: {block}");
        assert!(block.contains("read_file b.rs"), "second file");
        // Both entries point at the same message (pointer granularity =
        // the whole Tool message).
        assert!(
            block.contains("[id 2;") || block.contains("[id 2; "),
            "shared id"
        );
    }

    /// Value: protects=§7-C1 (41 identical reads collapse to one entry with
    /// a count); fails_when=the strip repeats itself; why_new=pins §10-7
    /// (the 41× pathology); seam=none; no_claim=which read wins.
    #[test]
    fn repeated_read_collapses_with_count() {
        let mut msgs = vec![ChatMessage::user("task")];
        for i in 0..41 {
            msgs.push(call(
                &format!("c{i}"),
                "read_file",
                serde_json::json!({"path": "uninstall_tests.rs"}),
            ));
            msgs.push(result(&format!("c{i}"), &read_body()));
        }
        let block = extract_result_digest(&msgs, 12, true, usize::MAX, AnchorCaps::FULL).unwrap();
        assert_eq!(block.matches("read_file ").count(), 1, "collapsed: {block}");
        assert!(block.contains("×41"), "repeat count");
    }

    /// Value: protects=§7-C2 (same file, different offsets merge into one
    /// entry listing every range); fails_when=the strip repeats the file per
    /// range; why_new=pins the C2 merge; seam=none; no_claim=excerpt choice.
    #[test]
    fn same_file_ranges_merge() {
        let body2 = "File: src/uninstall_tests.rs (lines 500-510 of 812)\n   500|later content\n";
        let msgs = vec![
            ChatMessage::user("task"),
            call(
                "t1",
                "read_file",
                serde_json::json!({"path": "src/uninstall_tests.rs"}),
            ),
            result("t1", &read_body()),
            call(
                "t2",
                "read_file",
                serde_json::json!({"path": "src/uninstall_tests.rs"}),
            ),
            result("t2", body2),
        ];
        let block = extract_result_digest(&msgs, 12, true, usize::MAX, AnchorCaps::FULL).unwrap();
        assert_eq!(block.matches("read_file ").count(), 1, "one entry: {block}");
        assert!(
            block.contains("L330-L420") && block.contains("L500-L510"),
            "ranges listed"
        );
        assert!(block.contains("×2"), "repeat count");
    }

    /// Value: protects=§7-C4 (a read followed by an edit of the same path
    /// is dropped — never feed old content); fails_when=stale content
    /// rides; why_new=pins §10-8 / §11-1; seam=none;
    /// no_claim=edit detection completeness beyond path matching.
    #[test]
    fn stale_read_is_dropped_after_edit() {
        let msgs = vec![
            ChatMessage::user("task"),
            call("r", "read_file", serde_json::json!({"path": "a.rs"})),
            result("r", &read_body()),
            call(
                "e",
                "edit_file",
                serde_json::json!({"path": "src/uninstall_tests.rs"}),
            ),
            result("e", "ok"),
        ];
        assert_eq!(
            extract_result_digest(&msgs, 12, true, usize::MAX, AnchorCaps::FULL),
            None
        );
    }

    /// Value: protects=§7-B3 (spilled results never double into the
    /// digest); fails_when=artifact placeholders ride twice; why_new=pins
    /// §10-9; seam=none; no_claim=artifact store behaviour.
    #[test]
    fn spilled_result_is_skipped() {
        let body = "artifact art_0001 (stdout, 11 bytes): first body — obs.fetch('art_0001') for the full body";
        let msgs = vec![
            ChatMessage::user("task"),
            call(
                "t",
                "execute_command",
                serde_json::json!({"command": "big"}),
            ),
            result("t", body),
        ];
        assert_eq!(
            extract_result_digest(&msgs, 12, true, usize::MAX, AnchorCaps::FULL),
            None
        );
    }

    /// Value: protects=§7-B4 (pictures degrade to a residue line — no
    /// pixels in the strip); fails_when=pixels ride; why_new=pins §10-10;
    /// seam=none; no_claim=view_image.
    #[test]
    fn image_result_degrades_to_residue() {
        let mut msg = result("t", "caption for the shot");
        if let ChatMessage::Tool { images, .. } = &mut msg {
            images.push(agent_base::types::ImageAttachment::Url {
                url: "https://x/y.png".into(),
                detail: None,
            });
        }
        let msgs = vec![
            ChatMessage::user("task"),
            call(
                "t",
                "execute_command",
                serde_json::json!({"command": "screenshot"}),
            ),
            msg,
        ];
        let block = extract_result_digest(&msgs, 12, true, usize::MAX, AnchorCaps::FULL).unwrap();
        assert!(block.contains("view_image"), "residue line: {block}");
    }

    /// Value: protects=§7-G1 (no empty shells); fails_when=a block with no
    /// entries is injected; why_new=pins §10-11; seam=none;
    /// no_claim=none beyond protects.
    #[test]
    fn empty_window_yields_none() {
        let msgs = vec![ChatMessage::user("nothing happened")];
        assert_eq!(
            extract_result_digest(&msgs, 1, true, usize::MAX, AnchorCaps::FULL),
            None
        );
    }

    /// Value: protects=§7-E1 (no history pointer without an archive — the
    /// legend degrades to re-read); fails_when=a dead pointer is offered;
    /// why_new=pins §10-12; seam=archived flag; no_claim=archive recovery.
    #[test]
    fn archive_failure_omits_history_pointer() {
        let block =
            extract_result_digest(&read_msgs(), 12, false, usize::MAX, AnchorCaps::FULL).unwrap();
        assert!(!block.contains("history(op="), "no dead pointer: {block}");
        assert!(block.contains("re-read"), "degraded legend");
    }

    /// Value: protects=the cross-layer obligation (results the near band
    /// carries verbatim never double into the digest); fails_when=the tail
    /// is excerpted on top of the band; why_new=hybrid §9-7 deleted its
    /// test — this is the only regression hold; seam=band_start;
    /// no_claim=excerpt quality.
    /// Value: protects=B9 at the digest legend (no history → no dead
    /// pointer); fails_when=an uncallable face gets offered history reads;
    /// why_new=the caps gate arrived after the digest spec; seam=caps;
    /// no_claim=face construction.
    #[test]
    fn digest_legend_degrades_without_history() {
        let block = extract_result_digest(
            &read_msgs(),
            12,
            true,
            usize::MAX,
            AnchorCaps {
                history: false,
                code_cell: true,
            },
        )
        .unwrap();
        assert!(!block.contains("history(op="), "no dead pointer: {block}");
        assert!(block.contains("re-read"), "degraded legend");
    }

    #[test]
    fn digest_skips_near_band_results() {
        let msgs = read_msgs(); // [user, call@1, result@2]
        let all = extract_result_digest(&msgs, 12, true, usize::MAX, AnchorCaps::FULL).unwrap();
        assert!(all.contains("read_file"), "sanity: full range digests");
        let skipped =
            extract_result_digest(&msgs, 12, true, 2, AnchorCaps::FULL).unwrap_or_default();
        assert!(
            !skipped.contains("read_file"),
            "band-covered result must not digest: {skipped}"
        );
        assert_eq!(
            extract_result_digest(&msgs, 12, true, 2, AnchorCaps::FULL),
            None
        );
    }
}

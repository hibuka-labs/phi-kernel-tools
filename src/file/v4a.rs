//! V4A multi-file patch parser and applier.
//!
//! A patch body is wrapped in `*** Begin Patch` … `*** End Patch` and holds a
//! sequence of file operations:
//!
//! - `*** Update File: <path>` followed by hunks (optionally also a
//!   `*** Move to: <to>` line, or an attached `*** Move File: <from> -> <to>`)
//! - `*** Add File: <path>` followed by `+`-prefixed content lines
//! - `*** Delete File: <path>`
//! - `*** Move File: <from> -> <to>`
//!
//! Each update hunk starts with an optional `@@ <hint>` line and is then a
//! body of ` ` (context), `-` (delete) and `+` (add) lines. Lines that start
//! with another character are treated as implicit context, and `\` markers
//! (such as `\ No newline at end of file`) are skipped. CRLF input is
//! tolerated and normalized to LF during parsing.
//!
//! # Apply contract
//!
//! Applying is deliberately EXACT — there is no fuzzy matching. For each
//! update hunk, the block formed by its context and deletion lines must occur
//! **exactly once** as a contiguous run of whole lines in the file. Zero or
//! multiple matches fail loudly with an error naming the match count and the
//! expected block's first line. A unique match is replaced by the block
//! formed by the hunk's context and addition lines.
//!
//! All hunks of one update are matched against the ORIGINAL file content (not
//! against the result of earlier hunks), and the replacement is returned as
//! one new string — [`apply`] never touches the filesystem. An addition-only
//! hunk (no context and no deletion lines) inserts after the unique line
//! containing its `@@` hint, or appends at end of file when it has no hint.
//!
//! Paths are applied by the caller; [`apply`] only returns [`Outcome`] values:
//!
//! - [`Outcome::Write`] — write the full new content to `path` (one write).
//! - [`Outcome::Delete`] — remove `path`.
//! - [`Outcome::Move`] — rename `from` to `to`.
//!
//! An update that also carries a move emits `Move { from, to }` followed by
//! `Write { path: to, content }`; apply outcomes in order.

/// The kind of a V4A file operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpKind {
    Update,
    Add,
    Delete,
    Move,
}

/// One line of an update or add hunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HunkLine {
    /// `' '` (context), `'-'` (delete) or `'+'` (add).
    pub prefix: char,
    /// Line text without the prefix.
    pub content: String,
}

/// One hunk of an update (or the content carrier of an add).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Hunk {
    /// Text from an `@@ <hint>` line, if present.
    pub hint: Option<String>,
    /// Hunk body lines in source order.
    pub lines: Vec<HunkLine>,
}

/// One parsed file operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Op {
    pub kind: OpKind,
    pub path: String,
    /// Destination of a `Move` op, or of an `Update` that also moves.
    pub new_path: Option<String>,
    pub hunks: Vec<Hunk>,
}

/// A filesystem action for the caller to perform. [`apply`] never touches disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    Write { path: String, content: String },
    Delete { path: String },
    Move { from: String, to: String },
}

/// Parse a V4A patch body into operations.
///
/// Tolerates CRLF input, a missing `*** Begin Patch` marker, `@@ hint @@`
/// hunks, implicit context lines and `\` markers. Invalid operations are
/// reported together in a single `Parse error:` message.
pub fn parse(patch: &str) -> Result<Vec<Op>, String> {
    let lines: Vec<String> = patch
        .split('\n')
        .map(|l| l.trim_end_matches('\r').to_string())
        .collect();

    let is_begin = |l: &str| {
        let t = l.trim();
        t.starts_with("***")
            && t.strip_prefix("***")
                .is_some_and(|rest| rest.trim_start().starts_with("Begin"))
            && t.contains("Patch")
            && t.ends_with("Patch")
    };
    let is_end = |l: &str| {
        let t = l.trim();
        t.starts_with("***") && t.ends_with("Patch") && t.contains("End")
    };

    let mut start = 0usize;
    let mut stop = lines.len();
    for (i, l) in lines.iter().enumerate() {
        if is_begin(l) {
            start = i + 1;
        } else if is_end(l) {
            stop = i;
            break;
        }
    }

    let mut ops: Vec<Op> = Vec::new();
    let mut cur: Option<Op> = None;
    let mut hunk: Option<Hunk> = None;

    for line in &lines[start..stop] {
        let t = line.trim_start();

        // `*** Move to: <dst>` carries the destination of the current update.
        if t.starts_with("***") && t.contains("Move to:") {
            let dst = t.split("Move to:").nth(1).unwrap_or("").trim().to_string();
            if let Some(o) = cur.as_mut()
                && o.kind == OpKind::Update
                && o.new_path.is_none()
            {
                if dst.is_empty() {
                    return Err(format!(
                        "Parse error: UPDATE {:?}: Move to line has empty destination",
                        o.path
                    ));
                }
                o.new_path = Some(dst);
                continue;
            }
            return Err(
                "Parse error: *** Move to: line is only valid after *** Update File:".to_string(),
            );
        }

        // `*** Move File: <from> -> <to>`: attach to a current update of the
        // same source path, otherwise it is a standalone move operation.
        if t.starts_with("***") && t.contains("Move File:") {
            let rest = t.split("Move File:").nth(1).unwrap_or("");
            let mut it = rest.splitn(2, "->");
            let from = it.next().unwrap_or("").trim().to_string();
            let to = it.next().unwrap_or("").trim().to_string();
            if let Some(o) = cur.as_mut()
                && o.kind == OpKind::Update
                && o.path == from
            {
                if to.is_empty() {
                    return Err(format!(
                        "Parse error: MOVE {:?}: missing destination path (expected 'src -> dst')",
                        o.path
                    ));
                }
                o.new_path = Some(to);
                continue;
            }
            flush_hunk(&mut hunk, &mut cur);
            if let Some(o) = cur.take() {
                ops.push(o);
            }
            ops.push(Op {
                kind: OpKind::Move,
                path: from,
                new_path: Some(to),
                hunks: Vec::new(),
            });
            continue;
        }

        let op_hit = if t.starts_with("***") && t.contains("Update File:") {
            Some((
                OpKind::Update,
                t.split("Update File:")
                    .nth(1)
                    .unwrap_or("")
                    .trim()
                    .to_string(),
            ))
        } else if t.starts_with("***") && t.contains("Add File:") {
            Some((
                OpKind::Add,
                t.split("Add File:").nth(1).unwrap_or("").trim().to_string(),
            ))
        } else if t.starts_with("***") && t.contains("Delete File:") {
            Some((
                OpKind::Delete,
                t.split("Delete File:")
                    .nth(1)
                    .unwrap_or("")
                    .trim()
                    .to_string(),
            ))
        } else {
            None
        };

        if let Some((kind, path)) = op_hit {
            flush_hunk(&mut hunk, &mut cur);
            if let Some(o) = cur.take() {
                ops.push(o);
            }
            let op = Op {
                kind,
                path,
                new_path: None,
                hunks: Vec::new(),
            };
            match kind {
                OpKind::Delete => ops.push(op),
                _ => cur = Some(op),
            }
            hunk = if matches!(kind, OpKind::Add) {
                Some(Hunk::default())
            } else {
                None
            };
        } else if line.starts_with("@@") {
            if cur.is_some() {
                flush_hunk(&mut hunk, &mut cur);
                let hint = line
                    .trim()
                    .trim_start_matches('@')
                    .trim_end_matches('@')
                    .trim()
                    .to_string();
                hunk = Some(Hunk {
                    hint: if hint.is_empty() { None } else { Some(hint) },
                    lines: Vec::new(),
                });
            }
        } else if cur.is_some() && !line.is_empty() {
            let h = hunk.get_or_insert_with(Hunk::default);
            let p = line.chars().next().unwrap();
            match p {
                '+' | '-' | ' ' => h.lines.push(HunkLine {
                    prefix: p,
                    content: line[1..].to_string(),
                }),
                '\\' => {}
                _ => h.lines.push(HunkLine {
                    prefix: ' ',
                    content: line.clone(),
                }),
            }
        }
    }

    flush_hunk(&mut hunk, &mut cur);
    if let Some(o) = cur.take() {
        ops.push(o);
    }

    let mut errs = Vec::new();
    for op in &ops {
        if op.path.is_empty() {
            errs.push("Operation with empty file path".to_string());
        }
        if op.kind == OpKind::Update && op.hunks.is_empty() {
            errs.push(format!("UPDATE {:?}: no hunks found", op.path));
        }
        if op.kind == OpKind::Move && op.new_path.as_deref().unwrap_or("").is_empty() {
            errs.push(format!(
                "MOVE {:?}: missing destination path (expected 'src -> dst')",
                op.path
            ));
        }
    }
    if !errs.is_empty() {
        return Err(format!("Parse error: {}", errs.join("; ")));
    }
    Ok(ops)
}

fn flush_hunk(hunk: &mut Option<Hunk>, cur: &mut Option<Op>) {
    if let (Some(h), Some(o)) = (hunk.take(), cur.as_mut())
        && !h.lines.is_empty()
    {
        o.hunks.push(h);
    }
}

/// Split a hunk into its expected (context + deletion) and replacement
/// (context + addition) line lists, preserving source order within each.
fn split_hunk(h: &Hunk) -> (Vec<String>, Vec<String>) {
    let mut search = Vec::new();
    let mut replace = Vec::new();
    for l in &h.lines {
        if l.prefix == ' ' || l.prefix == '-' {
            search.push(l.content.clone());
        }
        if l.prefix == ' ' || l.prefix == '+' {
            replace.push(l.content.clone());
        }
    }
    (search, replace)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Eol {
    Lf,
    CrLf,
    None,
}

impl Eol {
    fn as_str(self) -> &'static str {
        match self {
            Eol::Lf => "\n",
            Eol::CrLf => "\r\n",
            Eol::None => "",
        }
    }
}

struct Line<'a> {
    text: &'a str,
    eol: Eol,
}

/// Split file content into lines, preserving each line's own ending. A
/// trailing newline does not create a phantom empty line.
fn split_lines(content: &str) -> Vec<Line<'_>> {
    let mut out = Vec::new();
    let mut rest = content;
    while !rest.is_empty() {
        if let Some(idx) = rest.find('\n') {
            let mut text = &rest[..idx];
            let eol = if text.ends_with('\r') {
                text = &text[..text.len() - 1];
                Eol::CrLf
            } else {
                Eol::Lf
            };
            out.push(Line { text, eol });
            rest = &rest[idx + 1..];
        } else {
            out.push(Line {
                text: rest,
                eol: Eol::None,
            });
            break;
        }
    }
    out
}

fn file_eol(lines: &[Line<'_>]) -> Eol {
    lines
        .iter()
        .map(|l| l.eol)
        .find(|e| *e != Eol::None)
        .unwrap_or(Eol::Lf)
}

/// All starting line indices where `block` matches a contiguous run of whole
/// lines in `lines`, comparing line text exactly.
fn find_block_matches(lines: &[Line<'_>], block: &[String]) -> Vec<usize> {
    if block.is_empty() || block.len() > lines.len() {
        return Vec::new();
    }
    let mut matches = Vec::new();
    for start in 0..=lines.len() - block.len() {
        if lines[start..start + block.len()]
            .iter()
            .zip(block)
            .all(|(line, expected)| line.text == expected.as_str())
        {
            matches.push(start);
        }
    }
    matches
}

/// One computed change to the original file's line vector.
struct LineEdit {
    start: usize,
    end: usize,
    replacement: Vec<String>,
    eol: Eol,
    /// Preserve a missing final newline when the replaced block ended the
    /// file without one.
    suppress_last_eol: bool,
}

/// Apply parsed operations with exact matching and return the filesystem
/// actions for the caller. `read` supplies content for update sources.
///
/// All updates are matched against the original content supplied by `read`;
/// an `Err` means no outcome is returned. Outcomes must be applied in order
/// (an update with a move emits `Move` then `Write`).
pub fn apply<F>(ops: &[Op], read: F) -> Result<Vec<Outcome>, String>
where
    F: Fn(&str) -> Result<String, String>,
{
    let mut outcomes = Vec::new();
    for op in ops {
        match op.kind {
            OpKind::Update => {
                let original = read(&op.path).map_err(|e| format!("{}: {}", op.path, e))?;
                let new_content = apply_update(&op.path, &original, &op.hunks)?;
                if let Some(to) = &op.new_path
                    && to != &op.path
                {
                    outcomes.push(Outcome::Move {
                        from: op.path.clone(),
                        to: to.clone(),
                    });
                    outcomes.push(Outcome::Write {
                        path: to.clone(),
                        content: new_content,
                    });
                    continue;
                }
                outcomes.push(Outcome::Write {
                    path: op.path.clone(),
                    content: new_content,
                });
            }
            OpKind::Add => {
                let lines: Vec<String> = op
                    .hunks
                    .iter()
                    .flat_map(|h| h.lines.iter())
                    .filter(|l| l.prefix == '+')
                    .map(|l| l.content.clone())
                    .collect();
                let mut content = lines.join("\n");
                if !content.is_empty() && !content.ends_with('\n') {
                    content.push('\n');
                }
                outcomes.push(Outcome::Write {
                    path: op.path.clone(),
                    content,
                });
            }
            OpKind::Delete => outcomes.push(Outcome::Delete {
                path: op.path.clone(),
            }),
            OpKind::Move => outcomes.push(Outcome::Move {
                from: op.path.clone(),
                to: op.new_path.clone().unwrap_or_default(),
            }),
        }
    }
    Ok(outcomes)
}

fn apply_update(path: &str, original: &str, hunks: &[Hunk]) -> Result<String, String> {
    let lines = split_lines(original);
    let fallback_eol = file_eol(&lines);
    let mut edits: Vec<LineEdit> = Vec::new();

    for hunk in hunks {
        let (search, replace) = split_hunk(hunk);

        // Context-only hunk: nothing changes.
        if !search.is_empty() && search == replace {
            continue;
        }

        // Addition-only hunk: anchor after a unique hint line, or append EOF.
        if search.is_empty() {
            let pos = if let Some(hint) = &hunk.hint {
                let hits: Vec<usize> = lines
                    .iter()
                    .enumerate()
                    .filter(|(_, l)| l.text.contains(hint.as_str()))
                    .map(|(i, _)| i)
                    .collect();
                if hits.len() != 1 {
                    return Err(format!(
                        "{path}: addition-only hunk anchor {hint:?} found {} matches (expected exactly 1)",
                        hits.len()
                    ));
                }
                hits[0] + 1
            } else {
                lines.len()
            };
            edits.push(LineEdit {
                start: pos,
                end: pos,
                replacement: replace,
                eol: fallback_eol,
                suppress_last_eol: false,
            });
            continue;
        }

        let matches = find_block_matches(&lines, &search);
        if matches.len() != 1 {
            let first = search.first().map(String::as_str).unwrap_or("");
            return Err(format!(
                "{path}: hunk found {} matches in file (expected exactly 1); first expected line: {:?}",
                matches.len(),
                first
            ));
        }
        let start = matches[0];
        let end = start + search.len();
        let eol = lines[start..end]
            .iter()
            .map(|l| l.eol)
            .find(|e| *e != Eol::None)
            .unwrap_or(fallback_eol);
        let suppress_last_eol = lines[end - 1].eol == Eol::None;
        edits.push(LineEdit {
            start,
            end,
            replacement: replace,
            eol,
            suppress_last_eol,
        });
    }

    // Deterministic ordering: by start, insertions (end == start) before a
    // replacement starting at the same position; stable for equal keys.
    edits.sort_by_key(|e| (e.start, e.end));

    let mut out: Vec<(String, Eol)> = Vec::new();
    let mut cursor = 0usize;
    for edit in edits {
        if edit.start < cursor {
            return Err(format!(
                "{path}: hunks overlap in the original file (at line {})",
                edit.start + 1
            ));
        }
        for line in &lines[cursor..edit.start] {
            out.push((line.text.to_string(), line.eol));
        }
        cursor = edit.start;

        if edit.end == edit.start {
            // Insertion: ensure a preceding EOF line without a newline gets
            // one before inserted lines follow it.
            if let Some(last) = out.last_mut()
                && last.1 == Eol::None
            {
                last.1 = edit.eol;
            }
            for text in edit.replacement {
                out.push((text, edit.eol));
            }
        } else {
            let n = edit.replacement.len();
            for (i, text) in edit.replacement.into_iter().enumerate() {
                let eol = if i + 1 == n && edit.suppress_last_eol {
                    Eol::None
                } else {
                    edit.eol
                };
                out.push((text, eol));
            }
            cursor = edit.end;
        }
    }
    for line in &lines[cursor..] {
        out.push((line.text.to_string(), line.eol));
    }

    let mut result = String::with_capacity(original.len());
    for (text, eol) in out {
        result.push_str(&text);
        result.push_str(eol.as_str());
    }
    Ok(result)
}

#[cfg(test)]
#[path = "v4a_tests.rs"]
mod tests;

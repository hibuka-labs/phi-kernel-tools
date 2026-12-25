use std::path::{Path, PathBuf};
use std::sync::Arc;

use agent_base::{AgentResult, Content, Tool, ToolContext};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::edit_io::{
    apply_existing_conventions, atomic_write, detect_line_ending, is_uniform_eol,
    normalize_line_endings,
};
use super::resolve_path;

/// Content cap for `mode="write"` (~1 MB): refused outright, never truncated.
const MAX_FILE_SIZE: usize = 1024 * 1024;

/// Per-side cap for the replace diff-context detail (`old_content`/
/// `new_content`): past it the contents are omitted and the UI keeps its
/// snippet diff. 256 KB keeps the UI-channel event well clear of bloat.
const MAX_DIFF_CONTEXT_BYTES: usize = 256 * 1024;

/// Post-edit observer injected by the consumer (phimint wires the
/// code-intel/LSP side). It runs once per successfully written file.
///
/// Returning `Some(line)` appends the consumer's findings line to the Edit
/// reply. `None` keeps the reply silent — a clean check, an asynchronous
/// check still in flight, and an unsupported language all look the same to
/// the model, because a fake green light is worse than silence. The kernel
/// owns only this contract; the product owns what counts as a finding.
pub trait DiagnosticsProbe: Send + Sync {
    fn probe(&self, path: &Path) -> Option<String>;
}

/// A single edit operation: replace `old_text` with `new_text`.
///
/// `replace_all` (default false) opts this one edit out of the uniqueness
/// rule: every occurrence of `old_text` is replaced instead of exactly one.
#[derive(Debug, Deserialize, Serialize)]
struct Edit {
    old_text: String,
    new_text: String,
    #[serde(default)]
    replace_all: bool,
}

/// Precision replacement tool — replaces exact text blocks in a file.
///
/// Unlike `write_file`, this tool only requires the LLM to provide the
/// specific text to replace, not the entire file. This is more token-efficient
/// and reduces the risk of modifying unrelated parts of the file.
///
/// # Matching strategy (4-level fallback)
///
/// 1. **Exact match** — the `old_text` must appear exactly once in the file
/// 2. **Rstrip** — trailing whitespace stripped from both sides
/// 3. **Trim** — leading and trailing whitespace stripped from both sides
/// 4. **Unicode NFC normalization** — normalizes Unicode before comparison
///
/// # Safety guarantees
///
/// - Each `old_text` must be unique in the file (appears exactly once) —
///   unless the edit sets `replace_all: true`, which replaces every
///   occurrence of that `old_text`
/// - Edits must not overlap — overlapping edits are rejected
/// - Atomic write: content is written to a temp file then renamed
/// - Original line endings (`\n` vs `\r\n`) are preserved
pub struct EditTool {
    workspace_root: PathBuf,
    /// Opt-in path confinement (see `resolve_path`): reject absolute paths and
    /// `..` escapes from `workspace_root`. Off by default.
    confined: bool,
    /// Optional post-edit observer. When absent, the reply stays silent.
    diagnostics: Option<Arc<dyn DiagnosticsProbe>>,
}

impl EditTool {
    pub fn new(workspace_root: PathBuf) -> Self {
        Self {
            workspace_root,
            confined: false,
            diagnostics: None,
        }
    }

    /// Enable path confinement: paths must stay inside the workspace root.
    pub fn with_confinement(mut self) -> Self {
        self.confined = true;
        self
    }

    /// Attach the consumer's post-edit probe (the diagnostics side lives
    /// outside the kernel; the reply contract lives here).
    pub fn with_diagnostics(mut self, probe: Arc<dyn DiagnosticsProbe>) -> Self {
        self.diagnostics = Some(probe);
        self
    }
}

#[async_trait]
impl Tool for EditTool {
    fn name(&self) -> &'static str {
        "Edit"
    }

    fn description(&self) -> &'static str {
        "Land a change to one file. `mode` picks the operation:\n\
         - \"replace\": exact find/replace (old_string matches exactly, once unless replace_all).\n\
         - \"write\": the complete content — new files and whole-file rewrites.\n\
         - \"patch\": one V4A multi-file body (*** Begin Patch … *** End Patch: Update/Add/Delete/Move).\n\
         `purpose`: one short line why this change happens. Read a file before replacing in it.\n\
         Do not edit through Shell (sed -i, tee, redirections) — those cannot see the bytes; this tool fails loudly.\n\
         Prefer \"replace\" for a targeted change and \"write\" only for new files or whole-file rewrites — do not rewrite a large file when one exact replacement will do.\n\
         After an edit that carries behaviour, run the check that would catch it wrong."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file: workspace-relative or absolute. For mode=\"patch\", the ops carry their own paths and this field is the patch's base directory hint (optional)."
                },
                "mode": {
                    "type": "string",
                    "enum": ["replace", "write", "patch"],
                    "description": "'replace' = targeted find-and-replace (old_string -> new_string); 'write' = write the complete file content; 'patch' = V4A multi-file patch body."
                },
                "old_string": {
                    "type": "string",
                    "description": "mode=\"replace\": the exact text to find. Must appear exactly once unless replace_all is true."
                },
                "new_string": {
                    "type": "string",
                    "description": "mode=\"replace\": the replacement text."
                },
                "replace_all": {
                    "type": "boolean",
                    "default": false,
                    "description": "mode=\"replace\": replace every occurrence of old_string. Default: false — old_string must appear exactly once."
                },
                "content": {
                    "type": "string",
                    "description": "mode=\"write\": the complete file content."
                },
                "patch": {
                    "type": "string",
                    "description": "mode=\"patch\": the V4A body (exact-match hunks; 0 or 2+ matches fail loudly)."
                },
                "purpose": {
                    "type": "string",
                    "description": "One short line (max 200 chars) naming why this call happens. Required."
                }
            },
            "required": ["path", "mode", "purpose"],
            "additionalProperties": false
        })
    }

    fn metadata(&self) -> agent_base::ToolMetadata {
        agent_base::ToolMetadata {
            name: self.name().to_string(),
            description:
                "Precision text replacement (workspace-relative or absolute paths) with uniqueness checks and atomic writes."
                    .to_string(),
            origin: "phi-kernel-tools".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            requirements: vec![],
        }
    }

    async fn call(&self, args: &Value, _ctx: &ToolContext) -> AgentResult<Vec<Content>> {
        let purpose = args
            .get("purpose")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if purpose.is_empty() || purpose.chars().count() > 200 {
            return Ok(vec![Content::text(
                "[Error]: `purpose` is required — one short line (max 200 chars) naming why this call happens."
                    .to_string(),
            )]);
        }

        let mode = args
            .get("mode")
            .and_then(Value::as_str)
            .unwrap_or("replace");
        let path_str = args
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();

        if path_str.is_empty() {
            return Ok(error_output("No file path provided.", &path_str));
        }

        match mode {
            "write" => return self.call_write(&path_str, args),
            "patch" => return self.call_patch(args),
            "replace" => {}
            other => {
                return Ok(vec![Content::text(format!(
                    "[Error]: Unknown mode '{other}'. Use 'replace', 'write', or 'patch'."
                ))]);
            }
        }

        // replace mode: single old_string/new_string pair (wire shape), or a
        // batch `edits` array (same engine, both feed Vec<Edit>).
        let edits: Vec<Edit> = match (args.get("old_string"), args.get("new_string")) {
            (Some(old), Some(new)) => {
                let old_s = old.as_str().unwrap_or("").to_string();
                if old_s.is_empty() {
                    return Ok(vec![Content::text(
                        "[Error]: old_string is empty — nothing to match.".to_string(),
                    )]);
                }
                vec![Edit {
                    old_text: old_s,
                    new_text: new.as_str().unwrap_or("").to_string(),
                    replace_all: args
                        .get("replace_all")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                }]
            }
            _ => match args.get("edits") {
                Some(raw) => match serde_json::from_value(raw.clone()) {
                    Ok(edits) => edits,
                    Err(e) => {
                        return Ok(vec![Content::text(format!(
                            "[Error]: Failed to parse edits: {}. Expected old_string/new_string (or an edits array).",
                            e
                        ))]);
                    }
                },
                None => {
                    return Ok(vec![Content::text(
                        "[Error]: mode=\"replace\" needs old_string and new_string.".to_string(),
                    )]);
                }
            },
        };

        if edits.is_empty() {
            return Ok(vec![Content::text(
                "[Error]: No edits provided. Provide at least one replacement.".to_string(),
            )]);
        }

        // Resolve and validate the path
        let file_path = match resolve_path(&self.workspace_root, &path_str, self.confined) {
            Ok(p) => p,
            Err(e) => {
                return Ok(error_output(&format!("Path error: {}", e), &path_str));
            }
        };

        if !file_path.exists() {
            return Ok(vec![Content::text(format!(
                "[Error]: File not found: {}",
                path_str
            ))]);
        }

        if !file_path.is_file() {
            let hint = if file_path.is_dir() {
                " (it is a directory — use ListFiles to list its contents)"
            } else {
                ""
            };
            return Ok(vec![Content::text(format!(
                "[Error]: Path is not a file: {}{hint}",
                path_str
            ))]);
        }

        // Read original file content
        let original = match std::fs::read_to_string(&file_path) {
            Ok(c) => c,
            Err(e) => {
                return Ok(vec![Content::text(format!(
                    "[Error]: Failed to read file: {}",
                    e
                ))]);
            }
        };

        // Detect line ending style
        let line_ending = detect_line_ending(&original);

        // Check for overlapping edits
        if let Err(overlap_err) = check_overlaps(&original, &edits) {
            return Ok(vec![Content::text(format!("[Error]: {}", overlap_err))]);
        }

        // Apply edits with 4-level fallback matching
        let mut modified = original.clone();
        let mut applied = 0;

        // Compute line numbers for each edit before applying (so positions stay valid)
        let mut edit_lines: Vec<u32> = Vec::new();
        for edit in &edits {
            let line = original
                .find(&edit.old_text)
                .map(|pos| original[..pos].lines().count() as u32 + 1)
                .unwrap_or(0);
            edit_lines.push(line);
        }

        for (i, edit) in edits.iter().enumerate() {
            match find_and_replace(&modified, &original, edit, i) {
                Ok(new_content) => {
                    modified = new_content;
                    applied += 1;
                }
                Err(err) => {
                    return Ok(vec![Content::text(format!(
                        "[Error]: Edit {} failed: {}",
                        i, err
                    ))]);
                }
            }
        }

        // Normalize line endings to match the original — only when the
        // original is uniform; a mixed-ending file keeps its own bytes.
        let modified = if is_uniform_eol(&original) {
            normalize_line_endings(&modified, line_ending)
        } else {
            modified
        };

        // Atomic write (temp file + rename, permissions preserved)
        if let Err(e) = atomic_write(&file_path, modified.as_bytes()) {
            return Ok(vec![Content::text(format!(
                "[Error]: Failed to write file: {}",
                e
            ))]);
        }

        tracing::info!(
            path = %path_str,
            edits = applied,
            "Edit"
        );

        // The full old/new bytes ride the detail (UI-only channel, the LLM
        // never sees it) so the UI can swap its snippet diff for a real file
        // diff — context rows and true old/new line numbers. Size-guarded:
        // past the guard the snippet diff stands alone.
        let mut detail = serde_json::json!({ "edit_lines": edit_lines });
        if original.len() <= MAX_DIFF_CONTEXT_BYTES && modified.len() <= MAX_DIFF_CONTEXT_BYTES {
            detail["old_content"] = serde_json::json!(original);
            detail["new_content"] = serde_json::json!(modified);
        }
        let mut out = vec![
            Content::text(format!(
                "Successfully applied {} edit(s) to {}.",
                applied, path_str
            )),
            Content::detail(detail),
        ];
        if let Some(line) = self.diagnostics_line(&file_path) {
            out.insert(1, Content::text(line));
        }
        Ok(out)
    }
}

impl EditTool {
    /// `mode="write"`: create or fully rewrite one file (parent dirs auto).
    fn call_write(&self, path_str: &str, args: &Value) -> AgentResult<Vec<Content>> {
        let Some(content) = args.get("content").and_then(Value::as_str) else {
            return Ok(vec![Content::text(
                "[Error]: mode=\"write\" needs `content`.".to_string(),
            )]);
        };
        if content.len() > MAX_FILE_SIZE {
            return Ok(vec![Content::text(format!(
                "[Error]: Content size ({} bytes) exceeds the maximum allowed size ({} bytes / ~1 MB).",
                content.len(),
                MAX_FILE_SIZE
            ))]);
        }
        let file_path = match resolve_path(&self.workspace_root, path_str, self.confined) {
            Ok(p) => p,
            Err(e) => return Ok(error_output(&format!("Path error: {}", e), path_str)),
        };
        if file_path.is_dir() {
            return Ok(vec![Content::text(format!(
                "[Error]: Path is a directory, not a file: {}",
                path_str
            ))]);
        }
        if let Some(parent) = file_path.parent()
            && let Err(e) = std::fs::create_dir_all(parent)
        {
            return Ok(vec![Content::text(format!(
                "[Error]: Failed to create parent directories: {}",
                e
            ))]);
        }
        let existed = file_path.exists();
        // Keep the old bytes: an overwrite is a transformation, and the UI
        // swaps its staged content preview for a real old→new diff only when
        // it gets what changed (`write_mode`/`old_content` detail contract —
        // phi-agent-tui `settle_tool_call`).
        let old_content = if existed {
            std::fs::read(&file_path)
                .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
                .unwrap_or_default()
        } else {
            String::new()
        };
        // Preserve the existing file's conventions on rewrite: UTF-8 BOM,
        // CRLF line endings, and the trailing newline (a checkstyle/format
        // gate rejects a missing EOF newline the model simply forgot).
        let content = if existed {
            apply_existing_conventions(&file_path, std::borrow::Cow::Borrowed(content))
        } else {
            std::borrow::Cow::Borrowed(content)
        };
        if content.len() > MAX_FILE_SIZE {
            return Ok(vec![Content::text(format!(
                "[Error]: Content size ({} bytes) exceeds the maximum allowed size ({} bytes / ~1 MB).",
                content.len(),
                MAX_FILE_SIZE
            ))]);
        }
        if let Err(e) = atomic_write(&file_path, content.as_bytes()) {
            return Ok(vec![Content::text(format!(
                "[Error]: Failed to write file: {}",
                e
            ))]);
        }
        tracing::info!(path = %path_str, mode = "write", "Edit");
        let mut out = vec![Content::text(format!(
            "{} {} ({} lines).",
            if existed { "Wrote" } else { "Created" },
            path_str,
            content.lines().count()
        ))];
        if existed {
            out.push(Content::detail(serde_json::json!({
                "write_mode": "overwrite",
                "old_content": old_content,
                "path": path_str,
            })));
        }
        if let Some(line) = self.diagnostics_line(&file_path) {
            out.push(Content::text(line));
        }
        Ok(out)
    }

    /// `mode="patch"`: one V4A body touching N files. Parse + match happen in
    /// memory; every filesystem write lands after all matches succeed.
    fn call_patch(&self, args: &Value) -> AgentResult<Vec<Content>> {
        let Some(patch) = args.get("patch").and_then(Value::as_str) else {
            return Ok(vec![Content::text(
                "[Error]: mode=\"patch\" needs `patch`.".to_string(),
            )]);
        };
        let ops = match crate::file::v4a::parse(patch) {
            Ok(ops) => ops,
            Err(e) => {
                return Ok(vec![Content::text(format!(
                    "[Error]: Bad patch body: {}",
                    e
                ))]);
            }
        };
        if ops.is_empty() {
            return Ok(vec![Content::text(
                "[Error]: Patch body contains no operations.".to_string(),
            )]);
        }
        let root = self.workspace_root.clone();
        let confined = self.confined;
        let outcomes = match crate::file::v4a::apply(&ops, |p| {
            let fp = resolve_path(&root, p, confined).map_err(|e| format!("Path error: {}", e))?;
            std::fs::read_to_string(&fp).map_err(|e| format!("Failed to read {}: {}", p, e))
        }) {
            Ok(o) => o,
            Err(e) => return Ok(vec![Content::text(format!("[Error]: {}", e))]),
        };
        let (mut written, mut deleted, mut moved) = (0usize, 0usize, 0usize);
        let mut touched: Vec<PathBuf> = Vec::new();
        // Validate every path and the size cap before mutating disk: a
        // rejected path or oversized write must not leave earlier files of
        // the same patch half-applied.
        for oc in &outcomes {
            let paths: Vec<&String> = match oc {
                crate::file::v4a::Outcome::Write { path, content } => {
                    if content.len() > MAX_FILE_SIZE {
                        return Ok(vec![Content::text(format!(
                            "[Error]: {} exceeds the {} bytes / ~1 MB cap.",
                            path, MAX_FILE_SIZE
                        ))]);
                    }
                    vec![path]
                }
                crate::file::v4a::Outcome::Delete { path } => vec![path],
                crate::file::v4a::Outcome::Move { from, to } => vec![from, to],
            };
            for p in paths {
                if let Err(e) = resolve_path(&self.workspace_root, p, self.confined) {
                    return Ok(error_output(&format!("Path error: {}", e), p));
                }
            }
        }
        for oc in &outcomes {
            match oc {
                crate::file::v4a::Outcome::Write { path, content } => {
                    let fp = match resolve_path(&self.workspace_root, path, self.confined) {
                        Ok(p) => p,
                        Err(e) => {
                            return Ok(error_output(&format!("Path error: {}", e), path));
                        }
                    };
                    if let Some(parent) = fp.parent()
                        && let Err(e) = std::fs::create_dir_all(parent)
                    {
                        return Ok(vec![Content::text(format!(
                            "[Error]: Failed to create parent directories: {}",
                            e
                        ))]);
                    }
                    if let Err(e) = atomic_write(&fp, content.as_bytes()) {
                        return Ok(vec![Content::text(format!(
                            "[Error]: Failed to write {}: {}",
                            path, e
                        ))]);
                    }
                    written += 1;
                    touched.push(fp);
                }
                crate::file::v4a::Outcome::Delete { path } => {
                    let fp = match resolve_path(&self.workspace_root, path, self.confined) {
                        Ok(p) => p,
                        Err(e) => {
                            return Ok(error_output(&format!("Path error: {}", e), path));
                        }
                    };
                    if let Err(e) = std::fs::remove_file(&fp) {
                        return Ok(vec![Content::text(format!(
                            "[Error]: Failed to delete {}: {}",
                            path, e
                        ))]);
                    }
                    deleted += 1;
                }
                crate::file::v4a::Outcome::Move { from, to } => {
                    let ff = match resolve_path(&self.workspace_root, from, self.confined) {
                        Ok(p) => p,
                        Err(e) => {
                            return Ok(error_output(&format!("Path error: {}", e), from));
                        }
                    };
                    let tf = match resolve_path(&self.workspace_root, to, self.confined) {
                        Ok(p) => p,
                        Err(e) => {
                            return Ok(error_output(&format!("Path error: {}", e), to));
                        }
                    };
                    if let Some(parent) = tf.parent()
                        && let Err(e) = std::fs::create_dir_all(parent)
                    {
                        return Ok(vec![Content::text(format!(
                            "[Error]: Failed to create parent directories: {}",
                            e
                        ))]);
                    }
                    if let Err(e) = std::fs::rename(&ff, &tf) {
                        return Ok(vec![Content::text(format!(
                            "[Error]: Failed to move {} -> {}: {}",
                            from, to, e
                        ))]);
                    }
                    moved += 1;
                    touched.push(tf);
                }
            }
        }
        tracing::info!(written, deleted, moved, mode = "patch", "Edit");
        let mut out = vec![Content::text(format!(
            "Patch applied: {} file(s) written, {} deleted, {} moved.",
            written, deleted, moved
        ))];
        for fp in &touched {
            if let Some(line) = self.diagnostics_line(fp) {
                out.push(Content::text(line));
            }
        }
        Ok(out)
    }

    /// Optional consumer findings line for one file. No probe, a clean
    /// check and an asynchronous check all return `None` — silence, never a
    /// fake clean.
    fn diagnostics_line(&self, path: &Path) -> Option<String> {
        self.diagnostics.as_ref()?.probe(path)
    }
}

// ── Helpers ──

fn error_output(message: &str, _path: &str) -> Vec<Content> {
    vec![Content::text(format!("[Error]: {}", message))]
}

/// Check that no two edits overlap in the original content.
/// Returns an error string if overlap is detected.
fn check_overlaps(original: &str, edits: &[Edit]) -> Result<(), String> {
    let mut ranges: Vec<(usize, usize, usize)> = Vec::new(); // (start, end, idx)

    for (i, edit) in edits.iter().enumerate() {
        let positions = find_all_positions(original, &edit.old_text);
        if positions.is_empty() {
            continue;
        }
        if positions.len() == 1 || edit.replace_all {
            // A `replace_all` edit touches every occurrence, so every span
            // counts for overlap; a unique edit keeps its single span.
            for start in positions {
                let end = start + edit.old_text.len();
                ranges.push((start, end, i));
            }
            continue;
        }
        // Non-unique without replace_all: uniqueness is checked later; skip
        // non-unique for overlap check
    }

    // Sort by start position
    ranges.sort_by_key(|(s, _, _)| *s);

    for w in ranges.windows(2) {
        let (_, end_a, idx_a) = w[0];
        let (start_b, _, idx_b) = w[1];
        if end_a > start_b {
            return Err(format!(
                "Edits {} and {} overlap. Edit {} ends at byte {} but edit {} starts at byte {}. \
                 Merge these edits into a single edit.",
                idx_a, idx_b, idx_a, end_a, idx_b, start_b
            ));
        }
    }

    Ok(())
}

/// Find all byte positions where `needle` appears in `haystack`.
fn find_all_positions(haystack: &str, needle: &str) -> Vec<usize> {
    if needle.is_empty() {
        return vec![];
    }
    let mut positions = Vec::new();
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs_pos = start + pos;
        positions.push(abs_pos);
        start = abs_pos + needle.len();
    }
    positions
}

/// Try to find and replace `old_text` with `new_text` in `current`, using the
/// `original` content for uniqueness verification.
///
/// Matching is performed against `current` (which reflects previous edits),
/// but uniqueness is verified against `original` to prevent ambiguity.
/// With `edit.replace_all` set, every occurrence (at whichever fallback level
/// matched) is replaced instead of requiring uniqueness.
///
/// Returns the new content on success, or an error string.
fn find_and_replace(
    current: &str,
    original: &str,
    edit: &Edit,
    _idx: usize,
) -> Result<String, String> {
    // Level 1: Exact match
    let matches = find_all_positions(current, &edit.old_text);
    if matches.len() == 1 {
        let pos = matches[0];
        return Ok(apply_replace(current, pos, &edit.old_text, &edit.new_text));
    }
    if matches.is_empty() {
        // Fall through to relaxed matching
    } else if edit.replace_all {
        // `replace_all`: every exact occurrence is replaced — the uniqueness
        // rule is opt-out per edit item (design §2.1, default false keeps
        // the error below byte-for-byte).
        let spans: Vec<(usize, &str)> = matches
            .iter()
            .map(|&pos| (pos, &current[pos..pos + edit.old_text.len()]))
            .collect();
        return Ok(apply_replace_all(current, &spans, &edit.new_text));
    } else {
        // Multiple exact matches — ambiguity
        // Check if it was unique in the original
        let orig_matches = find_all_positions(original, &edit.old_text);
        if orig_matches.len() == 1 {
            // Was unique in original but now multiple — ambiguity from prior edits
            return Err(format!(
                "old_text is not unique in the file after previous edits. \
                 Found {} occurrences. Merge edits that affect the same text.",
                matches.len()
            ));
        }
        return Err(format!(
            "old_text is not unique — found {} occurrences. \
             Provide more surrounding context to make it unique.",
            matches.len()
        ));
    }

    // Level 2: Rstrip (trailing whitespace)
    let old_rstrip = edit.old_text.trim_end();
    if old_rstrip != edit.old_text {
        let current_rstrip = find_rstrip_matches(current, old_rstrip);
        if current_rstrip.len() == 1 {
            let (pos, actual) = current_rstrip[0];
            return Ok(apply_replace(current, pos, actual, &edit.new_text));
        }
        if edit.replace_all && !current_rstrip.is_empty() {
            return Ok(apply_replace_all(current, &current_rstrip, &edit.new_text));
        }
        if current_rstrip.len() > 1 {
            return Err(format!(
                "old_text (with trailing whitespace stripped) is not unique — found {} matches. \
                 Provide more context.",
                current_rstrip.len()
            ));
        }
    }

    // Level 3: Trim (leading + trailing whitespace)
    let old_trim = edit.old_text.trim();
    if old_trim != edit.old_text && old_trim != old_rstrip {
        let current_trim = find_trim_matches(current, old_trim);
        if current_trim.len() == 1 {
            let (pos, actual) = current_trim[0];
            return Ok(apply_replace(current, pos, actual, &edit.new_text));
        }
        if edit.replace_all && !current_trim.is_empty() {
            return Ok(apply_replace_all(current, &current_trim, &edit.new_text));
        }
        if current_trim.len() > 1 {
            return Err(format!(
                "old_text (with whitespace trimmed) is not unique — found {} matches. \
                 Provide more context.",
                current_trim.len()
            ));
        }
    }

    // Level 4: Unicode NFC normalization
    let old_nfc = unicode_normalize(&edit.old_text);
    if old_nfc != edit.old_text && old_nfc != old_rstrip && old_nfc != old_trim {
        let current_nfc = find_nfc_matches(current, &old_nfc);
        if current_nfc.len() == 1 {
            let (pos, actual) = current_nfc[0];
            return Ok(apply_replace(current, pos, actual, &edit.new_text));
        }
        if edit.replace_all && !current_nfc.is_empty() {
            return Ok(apply_replace_all(current, &current_nfc, &edit.new_text));
        }
        if current_nfc.len() > 1 {
            return Err(format!(
                "old_text (with Unicode NFC normalization) is not unique — found {} matches. \
                 Provide more context.",
                current_nfc.len()
            ));
        }
    }

    // Exhausted all fallback levels
    Err(
        "old_text not found in the file. Check that the text matches exactly, \
         including whitespace and indentation."
            .to_string(),
    )
}

/// Find positions where `needle` matches with trailing whitespace stripped from lines.
fn find_rstrip_matches<'a>(haystack: &'a str, needle: &str) -> Vec<(usize, &'a str)> {
    if needle.is_empty() {
        return vec![];
    }
    let mut results = Vec::new();
    let mut start = 0;
    let needle_len = needle.len();
    while start + needle_len <= haystack.len() {
        let candidate = &haystack[start..];
        if candidate.starts_with(needle) {
            // Found a prefix match — find the actual extent (needle + trailing whitespace)
            let actual_len = candidate[needle_len..]
                .chars()
                .take_while(|c| c.is_whitespace() && *c != '\n' && *c != '\r')
                .map(|c| c.len_utf8())
                .sum::<usize>()
                + needle_len;
            let actual = &haystack[start..start + actual_len];
            results.push((start, actual));
            // Skip past the entire match to avoid overlapping results
            start += actual_len;
        } else {
            // Advance by one char
            if let Some(c) = candidate.chars().next() {
                start += c.len_utf8();
            } else {
                break;
            }
        }
    }
    results
}

/// Find positions where `needle` matches with whitespace trimmed (but not across newlines).
fn find_trim_matches<'a>(haystack: &'a str, needle: &str) -> Vec<(usize, &'a str)> {
    if needle.is_empty() {
        return vec![];
    }
    let mut results = Vec::new();
    let mut start = 0;
    while start < haystack.len() {
        let rest = &haystack[start..];

        // Skip leading whitespace (not newlines)
        let ws_skip: usize = rest
            .chars()
            .take_while(|c| c.is_whitespace() && *c != '\n' && *c != '\r')
            .map(|c| c.len_utf8())
            .sum();
        let after_ws = start + ws_skip;

        if let Some(after_ws_str) = haystack.get(after_ws..)
            && let Some(stripped) = after_ws_str.strip_prefix(needle)
        {
            // Found a match — find the actual extent
            let actual_len = ws_skip
                + needle.len()
                + stripped
                    .chars()
                    .take_while(|c| c.is_whitespace() && *c != '\n' && *c != '\r')
                    .map(|c| c.len_utf8())
                    .sum::<usize>();
            let actual = &haystack[start..start + actual_len];
            results.push((start, actual));
            // Skip past the entire match
            start += actual_len;
            continue;
        }
        // Advance by one char
        if let Some(c) = rest.chars().next() {
            start += c.len_utf8();
        } else {
            break;
        }
    }
    results
}

/// Find positions where `needle` matches after NFC normalization.
fn find_nfc_matches<'a>(haystack: &'a str, needle_nfc: &str) -> Vec<(usize, &'a str)> {
    if needle_nfc.is_empty() {
        return vec![];
    }
    let mut results = Vec::new();
    // Walk through haystack char by char, comparing NFC-normalized slices
    let chars: Vec<char> = haystack.chars().collect();
    let needle_chars: Vec<char> = needle_nfc.chars().collect();
    let needle_len = needle_chars.len();

    for i in 0..=chars.len().saturating_sub(needle_len) {
        let candidate: String = chars[i..i + needle_len].iter().collect();
        let candidate_nfc = unicode_normalize(&candidate);
        if candidate_nfc == needle_nfc {
            let start = chars[..i].iter().map(|c| c.len_utf8()).sum();
            let end = start
                + chars[i..i + needle_len]
                    .iter()
                    .map(|c| c.len_utf8())
                    .sum::<usize>();
            results.push((start, &haystack[start..end]));
        }
    }
    results
}

/// NFC-normalize a string. Falls back to the original if normalization fails.
fn unicode_normalize(s: &str) -> String {
    // Full NFC normalization requires the `unicode-normalization` crate.
    // For now, return the input unchanged — most strings are already NFC.
    // This function exists as a hook point for future enhancement.
    s.to_string()
}

/// Apply a replacement at the given byte position.
fn apply_replace(content: &str, pos: usize, old: &str, new: &str) -> String {
    let cap = content.len() + new.len();
    let mut result = String::with_capacity(cap);
    result.push_str(&content[..pos]);
    result.push_str(new);
    result.push_str(&content[pos + old.len()..]);
    result
}

/// Apply one replacement at every given `(byte position, matched text)` span.
/// Spans are ascending and non-overlapping; they are applied right-to-left so
/// earlier offsets stay valid as the string grows.
fn apply_replace_all(content: &str, spans: &[(usize, &str)], new: &str) -> String {
    let mut result = content.to_string();
    for &(pos, actual) in spans.iter().rev() {
        result = apply_replace(&result, pos, actual, new);
    }
    result
}

// ── Fuzz exports ──
#[cfg(feature = "fuzzing")]
pub mod fuzz_exports {
    use super::*;

    pub fn find_all_positions(haystack: &str, needle: &str) -> Vec<usize> {
        super::find_all_positions(haystack, needle)
    }

    pub fn find_and_replace(
        current: &str,
        original: &str,
        old_text: &str,
        new_text: &str,
    ) -> Result<String, String> {
        let edit = Edit {
            old_text: old_text.to_string(),
            new_text: new_text.to_string(),
            replace_all: false,
        };
        super::find_and_replace(current, original, &edit, 0)
    }

    pub fn normalize_line_endings(content: &str, line_ending: &str) -> String {
        super::normalize_line_endings(content, line_ending)
    }
}

#[cfg(test)]
#[path = "edit_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "edit_diagnostics_tests.rs"]
mod diagnostics_tests;

#[cfg(test)]
#[path = "edit_proptests.rs"]
mod proptests;

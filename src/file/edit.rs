use std::path::{Path, PathBuf};
use std::sync::Arc;

use agent_base::{AgentResult, Content, Tool, ToolContext};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::resolve_path;

/// Content cap for `mode="write"` (~1 MB): refused outright, never truncated.
const MAX_FILE_SIZE: usize = 1024 * 1024;

/// Post-edit diagnostics, three states. The rule that dominates: **never
/// report `Clean` for a file that was not actually checked** — a fake green
/// light is worse than silence (same sin as a model-minted verify result).
#[derive(Debug, Clone)]
pub enum Diagnostics {
    /// Checked, no problems.
    Clean,
    /// Checked, findings (already formatted for the reply).
    Problems(String),
    /// Not checked (no LSP for this language, probe unavailable). The
    /// string is the reason, e.g. `no LSP for python`.
    Unavailable(String),
}

/// Injected by the consumer (phimint wires the code-intel/LSP side); the
/// kernel owns only the contract and the reply shape.
pub trait DiagnosticsProbe: Send + Sync {
    fn probe(&self, path: &Path) -> Diagnostics;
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
    /// Optional post-edit diagnostics probe (three-state contract). When
    /// absent, the reply carries no diagnostics line at all — silence, never
    /// a fake clean.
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

    /// Attach the consumer's diagnostics probe (the LSP side lives outside
    /// the kernel; the three-state reply contract lives here).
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
        "Land a change to one file. The mode parameter picks the operation.\n\n\
         - mode=\"replace\": exact string replacement. old_string must match the file exactly, including indentation, and appear exactly once unless replace_all is true. A failing replace leaves the file untouched.\n\
         - mode=\"write\": write the complete file content — new files and whole-file rewrites. Creates parent directories. Content above 1 MB is refused outright.\n\
         - mode=\"patch\": one V4A multi-file patch body (see the `patch` parameter), wrapped in `*** Begin Patch` … `*** End Patch` with Update/Add/Delete/Move ops. One call can touch several files.\n\n\
         Every call carries `purpose`: one short line naming why this change happens.\n\n\
         You must Read a file before replacing in it. For partial changes prefer mode=\"replace\"; reach for mode=\"write\" only to create or fully rewrite. Do NOT edit through Shell with sed -i, tee, or a redirection: those work on bytes you cannot see and report nothing when they write the wrong ones. This tool fails loudly instead.\n\
         Changing bytes does not prove the change is right: after an edit that carries behaviour, run the check that would catch it being wrong. When language diagnostics are available they ride the reply (clean / problems / skipped — never a fake clean)."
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
                    "description": "mode=\"patch\": a V4A body — `*** Begin Patch` … `*** End Patch` wrapping `*** Update File: p` + hunks (`@@` hint; ` ` context, `-` delete, `+` add lines), `*** Add File: n`, `*** Delete File: o`, `*** Move File: a -> b`. Hunks match exactly; zero or multiple matches fail loudly."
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
                " (it is a directory — use list_files to list its contents)"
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

        // Normalize line endings to match original
        let modified = normalize_line_endings(&modified, line_ending);

        // Atomic write: write to temp file then rename
        let temp_path = temp_path_for(&file_path)?;
        if let Err(e) = std::fs::write(&temp_path, &modified) {
            let _ = std::fs::remove_file(&temp_path);
            return Ok(vec![Content::text(format!(
                "[Error]: Failed to write file: {}",
                e
            ))]);
        }

        if let Err(e) = std::fs::rename(&temp_path, &file_path) {
            let _ = std::fs::remove_file(&temp_path);
            return Ok(vec![Content::text(format!(
                "[Error]: Failed to save file (rename): {}",
                e
            ))]);
        }

        tracing::info!(
            path = %path_str,
            edits = applied,
            "Edit"
        );

        let mut out = vec![
            Content::text(format!(
                "Successfully applied {} edit(s) to {}.",
                applied, path_str
            )),
            Content::detail(serde_json::json!({ "edit_lines": edit_lines })),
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
        let temp_path = temp_path_for(&file_path)?;
        if let Err(e) = std::fs::write(&temp_path, content) {
            let _ = std::fs::remove_file(&temp_path);
            return Ok(vec![Content::text(format!(
                "[Error]: Failed to write file: {}",
                e
            ))]);
        }
        if let Err(e) = std::fs::rename(&temp_path, &file_path) {
            let _ = std::fs::remove_file(&temp_path);
            return Ok(vec![Content::text(format!(
                "[Error]: Failed to save file (rename): {}",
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
                    if content.len() > MAX_FILE_SIZE {
                        return Ok(vec![Content::text(format!(
                            "[Error]: {} exceeds the {} bytes / ~1 MB cap.",
                            path, MAX_FILE_SIZE
                        ))]);
                    }
                    if let Err(e) = std::fs::write(&fp, content) {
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

    /// Three-state diagnostics line for one file, or `None` when no probe is
    /// wired (feature absent stays silent — never a fake clean).
    fn diagnostics_line(&self, path: &Path) -> Option<String> {
        let probe = self.diagnostics.as_ref()?;
        Some(match probe.probe(path) {
            Diagnostics::Clean => "diagnostics: clean".to_string(),
            Diagnostics::Problems(s) => format!("diagnostics: {}", s),
            Diagnostics::Unavailable(reason) => {
                format!("diagnostics: skipped ({})", reason)
            }
        })
    }
}

// ── Helpers ──

fn error_output(message: &str, _path: &str) -> Vec<Content> {
    vec![Content::text(format!("[Error]: {}", message))]
}

/// Detect the dominant line ending style in the content.
/// Returns `"\r\n"` if any CRLF is found, otherwise `"\n"`.
fn detect_line_ending(content: &str) -> &'static str {
    if content.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    }
}

/// Normalize all line endings in `content` to the given `line_ending`.
fn normalize_line_endings(content: &str, line_ending: &str) -> String {
    // Replace all CRLF with LF first, then optionally back to CRLF
    let normalized = content.replace("\r\n", "\n");
    if line_ending == "\r\n" {
        normalized.replace('\n', "\r\n")
    } else {
        normalized
    }
}

/// Generate a temp file path next to the target file.
fn temp_path_for(file_path: &std::path::Path) -> AgentResult<PathBuf> {
    let parent = file_path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."));
    let file_name = file_path
        .file_name()
        .unwrap_or_else(|| std::ffi::OsStr::new("tmp"));
    let mut temp_name = file_name.to_os_string();
    temp_name.push(".phi-tmp");
    Ok(parent.join(temp_name))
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
#[path = "edit_proptests.rs"]
mod proptests;

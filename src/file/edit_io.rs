//! Shared filesystem helpers for the Edit tool: atomic writes that keep the
//! target's permission bits, and whole-file conventions (BOM, CRLF, trailing
//! newline) carried over from the file being rewritten.

use std::borrow::Cow;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Write `content` to `path` atomically: stage it in a uniquely named temp
/// file beside the target, copy the existing file's permission bits onto it,
/// then rename over the target. A failed write or rename removes the temp
/// file and leaves the target untouched.
pub(crate) fn atomic_write(path: &Path, content: &[u8]) -> std::io::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .unwrap_or_else(|| std::ffi::OsStr::new("tmp"));
    let mut temp_name = file_name.to_os_string();
    temp_name.push(format!(
        ".phi-tmp.{}.{}",
        std::process::id(),
        TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let temp_path = parent.join(temp_name);
    let permissions = std::fs::metadata(path).ok().map(|m| m.permissions());
    let staged = std::fs::write(&temp_path, content).and_then(|()| match permissions {
        Some(perms) => std::fs::set_permissions(&temp_path, perms),
        None => Ok(()),
    });
    let result = staged.and_then(|()| std::fs::rename(&temp_path, path));
    if result.is_err() {
        let _ = std::fs::remove_file(&temp_path);
    }
    result
}

/// Detect the dominant line ending style in the content.
/// Returns `"\r\n"` if any CRLF is found, otherwise `"\n"`.
pub(crate) fn detect_line_ending(content: &str) -> &'static str {
    if content.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    }
}

/// Normalize all line endings in `content` to the given `line_ending`.
pub(crate) fn normalize_line_endings(content: &str, line_ending: &str) -> String {
    // Replace all CRLF with LF first, then optionally back to CRLF
    let normalized = content.replace("\r\n", "\n");
    if line_ending == "\r\n" {
        normalized.replace('\n', "\r\n")
    } else {
        normalized
    }
}

/// Whether every newline in `content` has the same style (uniform LF, uniform
/// CRLF, or no newline at all). Mixed-ending files are not rewritten as a
/// whole — doing so would turn a one-line edit into a whole-file diff.
pub(crate) fn is_uniform_eol(content: &str) -> bool {
    let crlf = content.matches("\r\n").count();
    let lf = content.matches('\n').count();
    crlf == 0 || crlf == lf
}

/// Carry an existing file's textual conventions onto a whole-file rewrite
/// (`mode="write"`): keep its UTF-8 BOM, keep CRLF line endings when the file
/// was uniformly CRLF, and keep the trailing newline (a checkstyle/format gate
/// rejects a missing EOF newline the model simply forgot). New files and empty
/// content pass through verbatim.
pub(crate) fn apply_existing_conventions<'a>(path: &Path, content: Cow<'a, str>) -> Cow<'a, str> {
    if content.is_empty() {
        return content;
    }
    let Ok(existing) = std::fs::read(path) else {
        return content;
    };
    let mut out = content;
    if existing.starts_with(&[0xEF, 0xBB, 0xBF]) && !out.starts_with('\u{feff}') {
        let mut with_bom = String::with_capacity(out.len() + 3);
        with_bom.push('\u{feff}');
        with_bom.push_str(&out);
        out = Cow::Owned(with_bom);
    }
    let crlf = existing.windows(2).filter(|w| *w == b"\r\n").count();
    let lf = existing.iter().filter(|&&b| b == b'\n').count();
    if crlf > 0 && crlf == lf {
        let normalized = normalize_line_endings(&out, "\r\n");
        if normalized != out {
            out = Cow::Owned(normalized);
        }
    }
    let ending = if existing.ends_with(b"\r\n") {
        Some("\r\n")
    } else if existing.ends_with(b"\n") {
        Some("\n")
    } else {
        None
    };
    if let Some(ending) = ending
        && !out.ends_with('\n')
    {
        out.to_mut().push_str(ending);
    }
    out
}

#[cfg(test)]
#[path = "edit_io_tests.rs"]
mod tests;

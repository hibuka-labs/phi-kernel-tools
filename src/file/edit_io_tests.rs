//! Robustness tests for the Edit tool's filesystem helpers: permission
//! preservation, atomic staging, CRLF/BOM/trailing-newline conventions, and
//! patch pre-validation.

use agent_base::Tool;
use agent_base::tool::content_text;
use serde_json::json;

use crate::file::EditTool;

fn workspace() -> (tempfile::TempDir, EditTool) {
    let dir = tempfile::tempdir().unwrap();
    let tool = EditTool::new(dir.path().to_path_buf());
    (dir, tool)
}

#[tokio::test]
async fn write_mode_preserves_bom_and_crlf() {
    let (dir, tool) = workspace();
    let path = dir.path().join("Bom.java");
    std::fs::write(&path, "\u{feff}class A {\r\n}\r\n").unwrap();

    let out = tool
        .call(
            &json!({
                "purpose": "rewrite", "path": "Bom.java", "mode": "write",
                "content": "class A {\n  int x;\n}"
            }),
            &agent_base::ToolContext::for_test(),
        )
        .await
        .unwrap();
    let reply = content_text(&out);
    assert!(reply.contains("Wrote Bom.java"), "{reply}");
    assert_eq!(
        std::fs::read(&path).unwrap(),
        "\u{feff}class A {\r\n  int x;\r\n}\r\n".as_bytes()
    );
}

#[tokio::test]
async fn replace_mode_keeps_mixed_line_endings_untouched() {
    let (dir, tool) = workspace();
    let path = dir.path().join("mixed.txt");
    std::fs::write(&path, "alpha\nbeta\r\ngamma\n").unwrap();

    tool.call(
        &json!({
            "purpose": "replace", "path": "mixed.txt", "mode": "replace",
            "old_string": "beta", "new_string": "BETA"
        }),
        &agent_base::ToolContext::for_test(),
    )
    .await
    .unwrap();
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        "alpha\nBETA\r\ngamma\n"
    );
}

#[tokio::test]
async fn write_and_replace_leave_no_temp_files() {
    let (dir, tool) = workspace();
    std::fs::write(dir.path().join("a.txt"), "one\n").unwrap();
    tool.call(
        &json!({"purpose": "w", "path": "a.txt", "mode": "write", "content": "two\n"}),
        &agent_base::ToolContext::for_test(),
    )
    .await
    .unwrap();
    tool.call(
        &json!({
            "purpose": "r", "path": "a.txt", "mode": "replace",
            "old_string": "two", "new_string": "three"
        }),
        &agent_base::ToolContext::for_test(),
    )
    .await
    .unwrap();
    let mut names: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, vec!["a.txt".to_string()]);
}

#[cfg(unix)]
#[tokio::test]
async fn edits_preserve_file_permissions() {
    use std::os::unix::fs::PermissionsExt;

    let (dir, tool) = workspace();
    let path = dir.path().join("run.sh");
    std::fs::write(&path, "#!/bin/sh\necho one\n").unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();

    tool.call(
        &json!({"purpose": "w", "path": "run.sh", "mode": "write", "content": "#!/bin/sh\necho two\n"}),
        &agent_base::ToolContext::for_test(),
    )
    .await
    .unwrap();
    assert_eq!(
        std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o755
    );

    tool.call(
        &json!({
            "purpose": "r", "path": "run.sh", "mode": "replace",
            "old_string": "two", "new_string": "three"
        }),
        &agent_base::ToolContext::for_test(),
    )
    .await
    .unwrap();
    assert_eq!(
        std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o755
    );

    tool.call(
        &json!({
            "purpose": "p", "path": "run.sh", "mode": "patch",
            "patch": "*** Begin Patch\n*** Update File: run.sh\n@@\n-echo three\n+echo four\n*** End Patch\n"
        }),
        &agent_base::ToolContext::for_test(),
    )
    .await
    .unwrap();
    assert_eq!(
        std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o755
    );
}

#[tokio::test]
async fn patch_validates_all_paths_before_writing() {
    let dir = tempfile::tempdir().unwrap();
    let tool = EditTool::new(dir.path().to_path_buf()).with_confinement();
    let out = tool
        .call(
            &json!({
                "purpose": "p", "path": ".", "mode": "patch",
                "patch": "*** Begin Patch\n*** Add File: ok.txt\n+one\n*** Add File: ../escape.txt\n+two\n*** End Patch\n"
            }),
            &agent_base::ToolContext::for_test(),
        )
        .await
        .unwrap();
    let reply = content_text(&out);
    assert!(reply.contains("[Error]"), "{reply}");
    assert!(
        !dir.path().join("ok.txt").exists(),
        "patch wrote an earlier file before rejecting a later path"
    );
}

/// protects: an overwrite (mode=write over an existing file) reports
/// `write_mode: "overwrite"` and the OLD bytes as detail metadata, so the
/// TUI can swap its staged content preview for a real old→new diff
/// (`settle_tool_call` in phi-agent-tui). fails_when: the detail is missing
/// and the diff swap never fires (2026-12-25: call_write went silent after
/// write_file folded into Edit).
#[tokio::test]
async fn write_overwrite_reports_old_content_for_the_diff_swap() {
    let (dir, tool) = workspace();
    let path = dir.path().join("x.rs");
    std::fs::write(&path, "old line\n").unwrap();

    let out = tool
        .call(
            &json!({
                "purpose": "rewrite", "path": "x.rs", "mode": "write",
                "content": "new line\n"
            }),
            &agent_base::ToolContext::for_test(),
        )
        .await
        .unwrap();
    let details =
        agent_base::tool::content_details(&out).expect("an overwrite reports detail metadata");
    assert_eq!(
        details.get("write_mode").and_then(|v| v.as_str()),
        Some("overwrite")
    );
    assert_eq!(
        details.get("old_content").and_then(|v| v.as_str()),
        Some("old line\n"),
        "the old bytes are what the diff swap consumes"
    );
    assert_eq!(details.get("path").and_then(|v| v.as_str()), Some("x.rs"));
}

/// protects: a create reports nothing — there is no old content to diff
/// against, and the folded content preview is the whole evidence.
/// fails_when: a create grows phantom overwrite metadata.
#[tokio::test]
async fn write_create_reports_no_overwrite_metadata() {
    let (_dir, tool) = workspace();
    let out = tool
        .call(
            &json!({
                "purpose": "add", "path": "fresh.rs", "mode": "write",
                "content": "brand new\n"
            }),
            &agent_base::ToolContext::for_test(),
        )
        .await
        .unwrap();
    assert!(agent_base::tool::content_details(&out).is_none());
}

/// protects: a replace reports the full old AND new bytes alongside
/// `edit_lines`, so the UI can swap its snippet diff for a real file diff
/// (context rows + true old/new line numbers — CC's presentation).
/// fails_when: the contents are missing and the UI stays stuck with
/// snippet-local hunks.
#[tokio::test]
async fn replace_reports_full_contents_for_the_context_diff() {
    let (dir, tool) = workspace();
    let path = dir.path().join("x.py");
    std::fs::write(&path, "a\nb\nc\nd\ne\n").unwrap();

    let out = tool
        .call(
            &json!({
                "purpose": "p", "path": "x.py", "mode": "replace",
                "old_string": "c", "new_string": "C\nC2"
            }),
            &agent_base::ToolContext::for_test(),
        )
        .await
        .unwrap();
    let details = agent_base::tool::content_details(&out).expect("detail metadata");
    assert_eq!(
        details.get("old_content").and_then(|v| v.as_str()),
        Some("a\nb\nc\nd\ne\n")
    );
    assert_eq!(
        details.get("new_content").and_then(|v| v.as_str()),
        Some("a\nb\nC\nC2\nd\ne\n")
    );
    // The old key stays: older consumers renumber snippet hunks with it.
    assert!(details.get("edit_lines").is_some());
}

/// protects: the size guard's negative half — oversized files omit the
/// contents (the snippet diff fallback stands) instead of ballooning the
/// event. fails_when: a huge file ships 2× its bytes through the detail
/// channel.
#[tokio::test]
async fn replace_omits_contents_above_the_guard() {
    let (dir, tool) = workspace();
    let path = dir.path().join("big.txt");
    let big = "x\n".repeat(150_000); // 300 KB — above the per-side guard
    std::fs::write(&path, &big).unwrap();

    let out = tool
        .call(
            &json!({
                "purpose": "p", "path": "big.txt", "mode": "replace",
                "old_string": "x", "new_string": "y", "replace_all": true
            }),
            &agent_base::ToolContext::for_test(),
        )
        .await
        .unwrap();
    let details = agent_base::tool::content_details(&out).expect("detail metadata");
    assert!(details.get("old_content").is_none());
    assert!(details.get("new_content").is_none());
    assert!(details.get("edit_lines").is_some());
}

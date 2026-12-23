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

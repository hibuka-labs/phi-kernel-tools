//! Post-edit diagnostics probe tests (split out of `edit_tests.rs` to keep
//! every source file under the 1000-line rule; `#[path]` keeps private-item
//! access).

use super::*;
use agent_base::tool::content_text;

fn dummy_ctx() -> ToolContext {
    ToolContext::for_test()
}

fn setup_temp_workspace() -> (tempfile::TempDir, EditTool) {
    let dir = tempfile::tempdir().unwrap();
    let tool = EditTool::new(dir.path().to_path_buf());
    (dir, tool)
}

/// Post-edit probe contract: `Some(line)` rides the reply, `None` stays
/// fully silent, and no probe wired stays silent too (never a fake clean).
#[tokio::test]
async fn diagnostics_probe_adds_findings_and_stays_silent_otherwise() {
    use super::DiagnosticsProbe;
    use std::sync::Arc;

    struct Fixed(Option<String>);
    impl DiagnosticsProbe for Fixed {
        fn probe(&self, _p: &Path) -> Option<String> {
            self.0.clone()
        }
    }

    let (dir, _bare) = setup_temp_workspace();
    let with_findings = EditTool::new(dir.path().to_path_buf())
        .with_diagnostics(Arc::new(Fixed(Some("Code check: 2 errors".into()))));
    let r = with_findings
        .call(
            &json!({"purpose": "test", "path": "d.txt", "mode": "write",
                      "content": "x\n"}),
            &dummy_ctx(),
        )
        .await
        .unwrap();
    assert!(content_text(&r).contains("Code check: 2 errors"), "{r:?}");

    let quiet = EditTool::new(dir.path().to_path_buf()).with_diagnostics(Arc::new(Fixed(None)));
    let r = quiet
        .call(
            &json!({"purpose": "test", "path": "q.txt", "mode": "write",
                      "content": "x\n"}),
            &dummy_ctx(),
        )
        .await
        .unwrap();
    assert_eq!(
        content_text(&r),
        "Created q.txt (1 lines).",
        "clean or queued checks add no line: {r:?}"
    );

    // No probe wired → no extra line at all.
    let bare = EditTool::new(dir.path().to_path_buf());
    let r = bare
        .call(
            &json!({"purpose": "test", "path": "e.txt", "mode": "write",
                      "content": "y\n"}),
            &dummy_ctx(),
        )
        .await
        .unwrap();
    assert_eq!(
        content_text(&r),
        "Created e.txt (1 lines).",
        "silence, never fake clean: {r:?}"
    );
}

/// Every write mode runs the probe for its touched files, and a probe's
/// returned line rides each reply: replace on the edited file, patch on every
/// written/moved file. fails_when: only write mode notifies a consumer.
#[tokio::test]
async fn diagnostics_probe_runs_on_replace_and_patch_touched_files() {
    use super::DiagnosticsProbe;
    use std::sync::{Arc, Mutex};

    struct Recorder(Arc<Mutex<Vec<std::path::PathBuf>>>);
    impl DiagnosticsProbe for Recorder {
        fn probe(&self, p: &Path) -> Option<String> {
            self.0.lock().unwrap().push(p.to_path_buf());
            Some(format!(
                "checked {}",
                p.file_name().unwrap_or_default().to_string_lossy()
            ))
        }
    }

    let (dir, _bare) = setup_temp_workspace();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let tool = EditTool::new(dir.path().to_path_buf())
        .with_confinement()
        .with_diagnostics(Arc::new(Recorder(Arc::clone(&seen))));
    std::fs::write(dir.path().join("t.txt"), "alpha beta\n").unwrap();
    let r = tool
        .call(
            &json!({"purpose": "test", "path": "t.txt", "mode": "replace",
                      "old_string": "beta", "new_string": "BETA"}),
            &dummy_ctx(),
        )
        .await
        .unwrap();
    assert!(content_text(&r).contains("checked t.txt"), "{r:?}");

    let patch = "*** Begin Patch\n\
*** Update File: t.txt\n\
@@ alpha BETA\n\
-alpha BETA\n\
+ALPHA BETA\n\
*** Add File: u.txt\n\
+new\n\
*** End Patch\n";
    let r = tool
        .call(
            &json!({"purpose": "test", "path": ".", "mode": "patch", "patch": patch}),
            &dummy_ctx(),
        )
        .await
        .unwrap();
    let text = content_text(&r);
    assert!(text.contains("checked t.txt"), "{r:?}");
    assert!(text.contains("checked u.txt"), "{r:?}");
    let names: Vec<String> = seen
        .lock()
        .unwrap()
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, vec!["t.txt", "t.txt", "u.txt"]);
}

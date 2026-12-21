//! Tests for the background-task tools (`TaskOutput` / `TaskCancel`).
//!
//! Split out of `background_shell_tests.rs` with the tools themselves.

use std::sync::Arc;
use std::time::Instant;

use agent_base::tool::content_text;
use agent_base::{Tool, ToolContext};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use super::*;
use crate::background_shell::{
    BackgroundTaskRegistry, BackgroundTaskSnapshot, BackgroundTaskStatus,
};
use crate::spill::StubSink;

/// Helper: build a registry + cancel token.
fn setup(max_tasks: usize) -> (Arc<BackgroundTaskRegistry>, CancellationToken) {
    let reg = BackgroundTaskRegistry::new(max_tasks);
    let token = CancellationToken::new();
    (reg, token)
}

// ── not_found teaching message ──

#[test]
fn not_found_message_redirects_sub_agent_polling() {
    // Session 20260919_f65b754c: 12 × `bg_analyze-*` polls for reports
    // that are pushed, not fetched. The error must name the redirect.
    let msg = not_found_message("bg_analyze-codex");
    assert!(msg.contains("bg_analyze-codex"), "id echoed: {msg}");
    assert!(msg.contains("not found"), "fact first: {msg}");
    assert!(msg.contains("sub-agent"), "names the confusion: {msg}");
    assert!(msg.contains("end your turn"), "names the action: {msg}");
}

// ── render_status self-truncation ──

fn done_snapshot(stdout: &str, stderr: &str) -> BackgroundTaskSnapshot {
    BackgroundTaskSnapshot {
        id: "bg_deadbeef".into(),
        command: "big".into(),
        working_dir: None,
        timeout_ms: 0,
        status: BackgroundTaskStatus::Done,
        started_at: Instant::now(),
        finished_at: Some(Instant::now()),
        stdout: stdout.to_string(),
        stderr: stderr.to_string(),
        exit_code: Some(0),
        consumed: false,
        pty: false,
        waiting_input: None,
        stopped_by_agent: false,
        stopped_by: None,
        output_spill: None,
    }
}

/// A fat task result must self-truncate to the engine's output budget
/// (head+tail + marker) instead of dying as `ToolOutputTooLarge` (session
/// 20261018_7844215b).
#[test]
fn render_status_self_truncates_to_budget() {
    let snap = done_snapshot(&format!("HEAD{}", "x".repeat(40_000)), &"e".repeat(40_000));
    let text = render_status(&snap, Some(2_000), None);
    assert!(
        text.chars().count() <= 2_000,
        "over budget: {}",
        text.chars().count()
    );
    assert!(text.contains("output truncated"), "marker missing:\n{text}");
}

#[test]
fn render_status_unbounded_keeps_full_output() {
    let text = render_status(&done_snapshot("hello", "err"), None, None);
    assert!(text.contains("hello"), "stdout dropped:\n{text}");
    assert!(text.contains("err"), "stderr dropped:\n{text}");
}

/// The stop-attribution fact rides the terminal envelope, so a `TaskOutput`
/// read names an agent kill without any wake turn (attribution design §3).
#[test]
fn render_status_carries_stop_attribution() {
    let mut snap = done_snapshot("out", "");
    snap.stopped_by_agent = true;
    snap.stopped_by = Some("pkill -f spring-boot:run".into());
    let text = render_status(&snap, None, None);
    assert!(
        text.contains("\"stopped_by_agent\": true"),
        "attribution missing:\n{text}"
    );
    assert!(
        text.contains("pkill -f spring-boot:run"),
        "kill command missing:\n{text}"
    );
}

/// protects: G3b on `TaskOutput` — a status envelope over budget spills the
/// full pre-truncation status JSON (kind `shell_output`) and the result
/// marker names the artifact with the read_file continuation hint.
/// fails_when: the artifact is missing or holds trimmed fields, or the marker
/// carries no path.
/// no_claim: no-sink degradation (render cards) or execute_command (its card).
#[tokio::test]
async fn task_output_over_cap_spills_full_status_json() {
    let dir = tempfile::tempdir().unwrap();
    let sink = StubSink::new(dir.path());
    let (reg, token) = setup(4);
    let id = reg.register("big", None, token, None, 0).unwrap();
    reg.append_output(&id, Some(&"x".repeat(30_000)), Some(&"e".repeat(30_000)));
    reg.finish(&id, Some(0), false);

    let tool = TaskOutputTool::new(reg).with_spill(sink.clone());
    let mut ctx = ToolContext::for_test();
    ctx.max_output_chars = Some(2_000);

    let out = tool
        .call(&serde_json::json!({"task_id": id}), &ctx)
        .await
        .unwrap();
    let text = content_text(&out);
    assert!(
        text.contains("full output:"),
        "path marker missing:\n{text:.400}"
    );
    assert!(
        text.contains("(use read_file with offset/limit)"),
        "continuation hint missing:\n{text:.400}"
    );

    let calls = sink.calls();
    assert_eq!(calls.len(), 1, "exactly one spill per cut");
    assert_eq!(calls[0].kind, "shell_output");
    // The spill body is the full untrimmed status JSON: its payload fields
    // hold the whole buffered output, not the budget-cut fields.
    let v: Value = serde_json::from_str(&calls[0].body).expect("spill body is valid JSON");
    assert_eq!(v["status"], "done");
    assert!(
        v["stdout"].as_str().unwrap().chars().count() > 2_000,
        "spilled stdout must not be the truncated field"
    );
    assert!(
        v["stderr"].as_str().unwrap().chars().count() > 2_000,
        "spilled stderr must not be the truncated field"
    );
    // Fetch round-trip: artifact bytes == recorded body.
    assert_eq!(
        std::fs::read_to_string(&calls[0].path).unwrap(),
        calls[0].body
    );
}

/// protects: D3 (tool-adjustment-design §2.3, 2026-12-05) — `wait` is a pty
/// primitive; a non-pty background command refuses it and names the two
/// better channels (exit notification with tail, spilled full-output
/// artifact) instead of blocking the turn. fails_when=the refusal disappears
/// (a blocking wait returns or is silently ignored). why_new=the cut is new.
/// seam=task_output call; no_claim=about pty tasks (wait still works there).
#[tokio::test]
async fn wait_is_refused_on_a_non_pty_task() {
    let (reg, token) = setup(4);
    let id = reg.register("sleep 99", None, token, None, 0).unwrap();
    let tool = TaskOutputTool::new(reg);
    let out = tool
        .call(
            &serde_json::json!({"task_id": id, "wait": true}),
            &ToolContext::for_test(),
        )
        .await
        .unwrap();
    let text = content_text(&out);
    assert!(
        text.contains("`wait` is only for a pty session"),
        "the refusal must say what wait is for:\n{text:.300}"
    );
    assert!(
        text.contains("output tail"),
        "the wake tail channel must be named:\n{text:.300}"
    );
    assert!(
        text.contains("spilled to a readable artifact path"),
        "the spill artifact channel must be named:\n{text:.300}"
    );
}

// ── Task aggregate (action = output | input | cancel) ──

#[test]
fn task_schema_merges_actions_and_fields() {
    let (reg, _token) = setup(4);
    let tool = TaskTool::new(reg);
    assert_eq!(Tool::name(&tool), "Task");
    let schema = Tool::schema(&tool);
    assert_eq!(schema["required"], serde_json::json!(["action", "task_id"]));
    assert_eq!(
        schema["properties"]["action"]["enum"],
        serde_json::json!(["output", "input", "cancel"])
    );
    let props = schema["properties"].as_object().unwrap();
    for field in ["task_id", "wait", "timeout_ms", "text", "key"] {
        assert!(props.contains_key(field), "schema must carry `{field}`");
    }
}

#[tokio::test]
async fn task_missing_and_unknown_action_are_teaching_errors() {
    let (reg, _token) = setup(4);
    let tool = TaskTool::new(reg);
    let ctx = ToolContext::for_test();
    let err = tool.call(&serde_json::json!({}), &ctx).await.unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("action"), "{msg}");
    for a in ["output", "input", "cancel"] {
        assert!(msg.contains(a), "error must name {a}: {msg}");
    }
    let err = tool
        .call(&serde_json::json!({"action": "list"}), &ctx)
        .await
        .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("list"), "{msg}");
    assert!(msg.contains("output") && msg.contains("cancel"), "{msg}");
}

#[tokio::test]
async fn task_cancel_requires_purpose_and_still_cancels() {
    let (reg, token) = setup(4);
    let id = reg.register("sleep 99", None, token, None, 0).unwrap();
    let tool = TaskTool::new(Arc::clone(&reg));
    let ctx = ToolContext::for_test();

    let err = tool
        .call(
            &serde_json::json!({"action": "cancel", "task_id": id}),
            &ctx,
        )
        .await
        .unwrap_err();
    assert!(err.to_string().contains("purpose"), "{err}");
    let snap = reg.snapshot(&id).unwrap();
    assert!(
        matches!(snap.status, BackgroundTaskStatus::Running),
        "missing purpose must not cancel: {:?}",
        snap.status
    );

    let out = tool
        .call(
            &serde_json::json!({
                "action": "cancel",
                "task_id": id,
                "purpose": "test cleanup"
            }),
            &ctx,
        )
        .await
        .unwrap();
    assert!(content_text(&out).contains("cancelled"), "{out:?}");
}

#[tokio::test]
async fn task_output_action_dispatches_to_the_output_tool() {
    let (reg, token) = setup(4);
    let id = reg.register("sleep 99", None, token, None, 0).unwrap();
    let tool = TaskTool::new(reg);
    let out = tool
        .call(
            &serde_json::json!({"action": "output", "task_id": id}),
            &ToolContext::for_test(),
        )
        .await
        .unwrap();
    let text = content_text(&out);
    assert!(text.contains("running"), "{text}");
}

#[tokio::test]
async fn task_input_requires_one_of_text_or_key() {
    let (reg, token) = setup(4);
    let id = reg.register("sleep 99", None, token, None, 0).unwrap();
    let tool = TaskTool::new(reg);
    let out = tool
        .call(
            &serde_json::json!({"action": "input", "task_id": id}),
            &ToolContext::for_test(),
        )
        .await
        .unwrap();
    let text = content_text(&out);
    assert!(text.contains("text") && text.contains("key"), "{text}");
}

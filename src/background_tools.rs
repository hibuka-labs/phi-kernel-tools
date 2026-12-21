//! Background-task tools: `TaskOutput` / `TaskCancel`.
//!
//! Split out of `background_shell` (which owns the registry and the
//! attribution bookkeeping) so neither side grows past the file-size rule.
//! The tools are pure query/act surfaces over the registry.

use std::sync::Arc;
use std::time::Duration;

use agent_base::{AgentError, AgentResult, Content, InteractionChannel, Tool, ToolContext};
use async_trait::async_trait;
use serde_json::{Value, json};

use crate::background_shell::{
    BackgroundTaskRegistry, BackgroundTaskSnapshot, BackgroundTaskStatus,
};
use crate::interaction::format_waiting_block_for_task;
use crate::interaction::policy::PromptPolicy;
use crate::local_shell::{MARKER, truncate_with_marker};
use crate::spill::{SpillSink, spill_marker};
use crate::task_input::TaskInputTool;
use crate::task_registry::TaskStatus;

/// `TaskOutput` — query or wait for a background task's result.
#[derive(Clone)]
pub struct TaskOutputTool {
    registry: Arc<BackgroundTaskRegistry>,
    spill: Option<Arc<dyn SpillSink>>,
}

impl TaskOutputTool {
    pub fn new(registry: Arc<BackgroundTaskRegistry>) -> Self {
        Self {
            registry,
            spill: None,
        }
    }

    /// Inject a spill sink for truncated status output — see
    /// `LocalShellTool::with_spill` for the honesty rule.
    pub fn with_spill(mut self, spill: Arc<dyn SpillSink>) -> Self {
        self.spill = Some(spill);
        self
    }

    /// The status envelope for one snapshot. For a PTY task the stdout face is
    /// the live terminal screen — fetched fresh at read time (the pipe buffers
    /// are empty by construction; there is no mirror copy to drift).
    async fn render(&self, snap: &BackgroundTaskSnapshot, ctx: &ToolContext) -> String {
        let mut display = snap.clone();
        // A live session handle exists iff this is a PTY task.
        if let Some(session) = self.registry.pty_session(&snap.id) {
            let budget = ctx.max_output_chars.unwrap_or(16 * 1024);
            display.stdout = session.read_screen(budget).await;
        }
        render_status(&display, ctx.max_output_chars, self.spill.as_deref())
    }
}

/// The `[waiting for input]` block when a live task is blocked on a detected
/// prompt — `TaskOutput`'s early return (a terminal task renders its status
/// instead, even if the tail still shows a stale prompt).
fn waiting_block(snap: &BackgroundTaskSnapshot) -> Option<String> {
    if snap.status.is_terminal() {
        return None;
    }
    snap.waiting_input
        .as_ref()
        .map(|p| format_waiting_block_for_task(&p.class, &p.tail))
}

fn format_status(snap: &BackgroundTaskSnapshot, max_chars: Option<usize>, marker: &str) -> Value {
    let elapsed_ms = snap.started_at.elapsed().as_millis();
    // Two payload fields must fit the engine's output budget together with the
    // JSON envelope — self-truncate like `Shell`, or the pipeline
    // hard-rejects the whole result (session 20261018_7844215b: `TaskOutput`
    // died as `ToolOutputTooLarge` on a fat fan-in notice).
    let field_budget = max_chars.map(|m| (m / 2).saturating_sub(256));
    let trim = |s: &str| -> String { truncate_with_marker(s, field_budget, marker) };
    let stdout = trim(&snap.stdout);
    let stderr = trim(&snap.stderr);
    // Attribution facts ride the terminal envelope so the model learns a stop
    // was its own kill without a wake turn (see `background_shell` attribution).
    let stop_note = match (&snap.stopped_by_agent, &snap.stopped_by) {
        (true, Some(cmd)) => json!({ "stopped_by_agent": true, "stopped_by": cmd }),
        (true, None) => json!({ "stopped_by_agent": true }),
        _ => json!({ "stopped_by_agent": false }),
    };
    let mut value = match &snap.status {
        BackgroundTaskStatus::Running => json!({
            "status": "running",
            "elapsed_ms": elapsed_ms,
            "partial_stdout": stdout,
            "partial_stderr": stderr,
        }),
        BackgroundTaskStatus::Done => json!({
            "status": "done",
            "exit_code": snap.exit_code,
            "elapsed_ms": elapsed_ms,
            "stdout": stdout,
            "stderr": stderr,
            "stop": stop_note,
        }),
        BackgroundTaskStatus::TimedOut => json!({
            "status": "timed_out",
            "exit_code": snap.exit_code,
            "elapsed_ms": elapsed_ms,
            "stdout": stdout,
            "stderr": stderr,
        }),
        BackgroundTaskStatus::Cancelled => json!({
            "status": "cancelled",
            "exit_code": snap.exit_code,
            "elapsed_ms": elapsed_ms,
            "stdout": stdout,
            "stderr": stderr,
        }),
        BackgroundTaskStatus::Error(msg) => json!({
            "status": "error",
            "error": msg,
            "elapsed_ms": elapsed_ms,
            "stdout": stdout,
            "stderr": stderr,
        }),
    };
    if let Some(path) = &snap.output_spill
        && let Some(obj) = value.as_object_mut()
    {
        obj.insert("output_spill".to_string(), json!(path));
    }
    value
}

/// Render a task status envelope within `max_chars`.
///
/// Truncation can fire twice — per payload field (`format_status`) and on the
/// serialized envelope (JSON escaping can inflate past the budget) — and
/// either way the middle is lost. When any cut fires, the complete
/// pre-truncation JSON is spilled (kind `"shell_output"`) and both marker
/// layers name the artifact; without a sink, or on a spill failure, today's
/// plain-marker output stands byte-for-byte.
fn render_status(
    snap: &BackgroundTaskSnapshot,
    max_chars: Option<usize>,
    spill: Option<&dyn SpillSink>,
) -> String {
    let render = |marker: &str| -> String {
        let text = serde_json::to_string_pretty(&format_status(snap, max_chars, marker))
            .unwrap_or_else(|_| "{}".to_string());
        truncate_with_marker(&text, max_chars, marker)
    };
    let plain = render(MARKER);
    // Full untrimmed JSON — the honest spill body. Equal to `plain` iff no cut
    // fired at either layer.
    let full_text = serde_json::to_string_pretty(&format_status(snap, None, MARKER))
        .unwrap_or_else(|_| "{}".to_string());
    if plain == full_text {
        return plain;
    }
    let Some(marker) = spill_marker(spill, "shell_output", &full_text) else {
        return plain;
    };
    render(&marker)
}

#[async_trait]
impl Tool for TaskOutputTool {
    fn name(&self) -> &'static str {
        "TaskOutput"
    }

    fn description(&self) -> &'static str {
        "Check or wait for a background SHELL task's result. Use `wait: true` to block until completion — PTY sessions only.\n\
         For a PTY task (Shell with pty: true) the stdout field is the live terminal screen.\n\
         `wait` is refused on a non-pty background command: those report on exit (the notification wakes you with an output tail; large output is spilled to a readable artifact path named in the wake) — polling or blocking here just burns turns.\n\
         When the task is blocked on an interactive prompt the call returns a `[waiting for input]` block early instead of waiting — answer it with Task(action=\"input\").\n\
         Scope guard (session 20260919_f65b754c: 12 wasted polls): this only\n\
         accepts `bg_*` ids returned by `Shell` with `background: true`.\n\
         Sub-agent results are NOT fetchable here — they are pushed to you\n\
         automatically when the agent finishes; end your turn to receive them.\n\
         NEVER invent ids like `bg_<agent-name>` for a spawned agent."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "Background task ID from Shell (bg_* format). Returns error if task was GC'd (consumed via an earlier call, or ~30 min after completion)."
                },
                "wait": {
                    "type": "boolean",
                    "description": "If true, blocks until the task completes. PTY sessions only — refused on a non-pty background command (it notifies on exit instead). If false, returns current state immediately.",
                    "default": false
                },
                "timeout_ms": {
                    "type": "integer",
                    "description": "Max wait time in ms when wait=true. Default: 120000 (2 min). Range: 1000-300000.",
                    "default": 120000
                }
            },
            "required": ["task_id"]
        })
    }

    fn metadata(&self) -> agent_base::ToolMetadata {
        agent_base::ToolMetadata {
            name: self.name().to_string(),
            description: self.description().to_string(),
            origin: "phi-kernel-tools".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            requirements: vec![],
        }
    }

    fn timeout_ms(&self) -> Option<u64> {
        // Must exceed the internal wait timeout (max 300s) so the tool's own
        // timeout fires before the engine's hard-reject `[Tool Timeout]`.
        Some(310_000)
    }

    async fn call(&self, args: &Value, ctx: &ToolContext) -> AgentResult<Vec<Content>> {
        let task_id = args
            .get("task_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();

        if task_id.is_empty() {
            return Ok(vec![Content::text(
                "[Error]: No task_id provided.".to_string(),
            )]);
        }

        let should_wait = args.get("wait").and_then(Value::as_bool).unwrap_or(false);

        if should_wait {
            // D3 (tool-adjustment-design §2.3, 2026-12-05): `wait` is a pty
            // primitive. A non-pty background command has two better
            // channels — the exit notification wakes the turn with an output
            // tail, and large output is spilled to a readable artifact — so
            // blocking here is refused, not silently ignored.
            if let Some(snap) = self.registry.snapshot(&task_id)
                && !snap.pty
            {
                return Ok(vec![Content::text(format!(
                    "[Error]: `wait` is only for a pty session (Shell with pty: true). \
                     `{task_id}` is a background command — it reports on exit with an \
                     output tail (large output is spilled to a readable artifact path). \
                     Read the current state instead: call again with wait omitted."
                ))]);
            }

            let timeout_ms = args
                .get("timeout_ms")
                .and_then(Value::as_u64)
                .unwrap_or(120_000)
                .clamp(1_000, 300_000);
            let timeout = Duration::from_millis(timeout_ms);

            match self
                .registry
                .wait_input_or_terminal(&task_id, timeout)
                .await
            {
                Some(snap) => {
                    if let Some(block) = waiting_block(&snap) {
                        // Blocked on a prompt: return early instead of
                        // waiting out the timeout (spec: task_output early
                        // return). Not consumed — the task is still live.
                        return Ok(vec![Content::text(block)]);
                    }
                    // Full terminal output delivered — the entry becomes
                    // GC-eligible. Partial (still-running) reads don't count.
                    if snap.status.is_terminal() {
                        self.registry.mark_consumed(&task_id);
                    }
                    Ok(vec![Content::text(self.render(&snap, ctx).await)])
                }
                None => Ok(vec![Content::text(format!(
                    "{}",
                    json!({
                        "status": "not_found",
                        "message": not_found_message(&task_id)
                    })
                ))]),
            }
        } else {
            match self.registry.snapshot(&task_id) {
                Some(snap) => {
                    if let Some(block) = waiting_block(&snap) {
                        return Ok(vec![Content::text(block)]);
                    }
                    if snap.status.is_terminal() {
                        self.registry.mark_consumed(&task_id);
                    }
                    Ok(vec![Content::text(self.render(&snap, ctx).await)])
                }
                None => Ok(vec![Content::text(format!(
                    "{}",
                    json!({
                        "status": "not_found",
                        "message": not_found_message(&task_id)
                    })
                ))]),
            }
        }
    }
}

/// not_found fact + the one redirect that matters. Session
/// 20260919_f65b754c: a parent polled `bg_analyze-*` (ids fabricated from
/// sub-agent names) 12 times while its 4 children ran — each a wasted call.
/// The error is the teachable moment: this registry holds background SHELL
/// tasks only, and a sub-agent's report is pushed, never fetched.
fn not_found_message(task_id: &str) -> String {
    format!(
        "Task {} not found. Its output was already fetched via an earlier Task(action=\"output\") call, \n         or the entry was cleaned up ~30 minutes after completion. \
         This registry holds background SHELL tasks only — a spawned sub-agent's \
         report is pushed to you automatically; end your turn to receive it.",
        task_id
    )
}

/// `TaskCancel` — terminate a running background task.
#[derive(Clone)]
pub struct TaskCancelTool {
    registry: Arc<BackgroundTaskRegistry>,
}

impl TaskCancelTool {
    pub fn new(registry: Arc<BackgroundTaskRegistry>) -> Self {
        Self { registry }
    }
}

#[async_trait]
impl Tool for TaskCancelTool {
    fn name(&self) -> &'static str {
        "TaskCancel"
    }

    fn description(&self) -> &'static str {
        "Terminate a running background task by its `bg_*` id.\n\n\
         Use it when a job is wrong, wedged, or hogging something you now need: a server on a \
         port you want, a test run that is going to fail anyway, a watcher you started before \
         the plan changed.\n\n\
         Do NOT cancel to find out whether it finished — `Task(action=\"output\")` says that, and a kill \
         ordered on a guess is a job you cannot get back. Do NOT cancel to undo what it did: \
         this stops the process and rolls nothing back. A build that already wrote files has \
         written them.\n\n\
         Read what is left before you cancel when you can. Output not yet read dies with the \
         process, and for a PTY task the scrollback dies too. And a cancel is a decision about \
         someone's work: when the job is the user's, say what you are about to kill and why."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "Background task ID to cancel (bg_* format)"
                }
            },
            "required": ["task_id"]
        })
    }

    fn metadata(&self) -> agent_base::ToolMetadata {
        agent_base::ToolMetadata {
            name: self.name().to_string(),
            description: self.description().to_string(),
            origin: "phi-kernel-tools".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            requirements: vec![],
        }
    }

    async fn call(&self, args: &Value, _ctx: &ToolContext) -> AgentResult<Vec<Content>> {
        let task_id = args
            .get("task_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();

        if task_id.is_empty() {
            return Ok(vec![Content::text(
                "[Error]: No task_id provided.".to_string(),
            )]);
        }

        // Check existence and status before cancelling.
        match self.registry.snapshot(&task_id) {
            None => Ok(vec![Content::text(format!("Task {} not found.", task_id))]),
            Some(snap) if snap.status.is_terminal() => Ok(vec![Content::text(format!(
                "Task {} already finished with status: {:?}.",
                task_id, snap.status
            ))]),
            Some(_) => {
                // cancel() returns true only for non-terminal tasks.
                self.registry.cancel(&task_id);
                Ok(vec![Content::text(format!("Task {} cancelled.", task_id))])
            }
        }
    }
}

/// `Task` — one aggregate tool for background tasks: `action="output"`
/// (check or wait), `action="input"` (feed a running PTY task), and
/// `action="cancel"` (terminate a running task).
///
/// Each action delegates to the corresponding single-purpose tool; the merged
/// schema is the union of their properties plus `action`. `action="cancel"`
/// still demands a non-empty `purpose` (why this kill is happening) — the
/// kernel injects `purpose` as an optional property for this tool, so the
/// requirement is enforced here per action.
#[derive(Clone)]
pub struct TaskTool {
    output: TaskOutputTool,
    input: TaskInputTool,
    cancel: TaskCancelTool,
}

impl TaskTool {
    pub fn new(registry: Arc<BackgroundTaskRegistry>) -> Self {
        Self {
            output: TaskOutputTool::new(Arc::clone(&registry)),
            input: TaskInputTool::new(Arc::clone(&registry)),
            cancel: TaskCancelTool::new(registry),
        }
    }

    pub fn with_spill(mut self, spill: Arc<dyn SpillSink>) -> Self {
        self.output = self.output.with_spill(spill);
        self
    }

    pub fn with_policy(mut self, policy: PromptPolicy) -> Self {
        self.input = self.input.with_policy(policy);
        self
    }

    pub fn with_interact(mut self, interact: Arc<dyn InteractionChannel>) -> Self {
        self.input = self.input.with_interact(interact);
        self
    }

    fn invalid_args(&self, raw: String) -> AgentError {
        AgentError::ToolArgsInvalid {
            name: self.name().to_string(),
            raw,
        }
    }
}

#[async_trait]
impl Tool for TaskTool {
    fn name(&self) -> &'static str {
        "Task"
    }

    fn description(&self) -> &'static str {
        "Check, wait on, send input to, or stop a background SHELL task started by Shell \
         with `background: true` or `pty: true`. Pick the verb with `action`.\n\
         \n\
         action \"output\": check (`wait` false) or wait for (`wait: true`) a task's result. \
         For a PTY task the stdout field is the live terminal screen. `wait` is refused on a \
         non-pty background command: those report on exit (the notification wakes you) and \
         the wake carries an output tail and spills large output to a readable artifact \
         path — polling or blocking here just burns turns. When a task is blocked on an interactive prompt the call returns a \
         `[waiting for input]` block early instead of waiting. Only accepts `bg_*` ids from \
         Shell; sub-agent reports are pushed automatically and are NOT fetchable here — \
         end your turn to receive them.\n\
         \n\
         action \"input\": send input to a running PTY task to answer an interactive prompt \
         reported by `[waiting for input]`: look at the screen tail, decide the answer by \
         task intent, and send exactly one of `text` (include \\n when the program reads a \
         line) or `key`. Passwords, 2FA codes and SSH host-key confirmations are NEVER \
         accepted here — they return `[needs user]` and must be typed by the human.\n\
         \n\
         action \"cancel\": terminate a running background task by its `bg_*` id — a wrong \
         job, a wedged one, a server on a port you need, a watcher made obsolete. A required \
         `purpose` says why. Do NOT cancel to find out whether it finished (`output` says \
         that) and do NOT cancel to undo what it did (nothing is rolled back). Output not \
         yet read dies with the process."
    }

    fn schema(&self) -> Value {
        let parts = [
            Tool::schema(&self.output),
            Tool::schema(&self.input),
            Tool::schema(&self.cancel),
        ];
        let mut props = serde_json::Map::new();
        for part in &parts {
            if let Some(obj) = part.get("properties").and_then(Value::as_object) {
                for (k, v) in obj {
                    props.entry(k.clone()).or_insert_with(|| v.clone());
                }
            }
        }
        props.insert(
            "action".to_string(),
            json!({
                "type": "string",
                "enum": ["output", "input", "cancel"],
                "description": "output = check or wait for a task's result; input = send text/key to a running PTY task; cancel = terminate a running task (needs a purpose)"
            }),
        );
        json!({
            "type": "object",
            "properties": Value::Object(props),
            "required": ["action", "task_id"]
        })
    }

    fn metadata(&self) -> agent_base::ToolMetadata {
        agent_base::ToolMetadata {
            name: self.name().to_string(),
            description: self.description().to_string(),
            origin: "phi-kernel-tools".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            requirements: vec![],
        }
    }

    fn timeout_ms(&self) -> Option<u64> {
        // Longest of the inner tools' fuses: TaskInput may suspend on human
        // consent (600s watchdog + 30s margin); TaskOutput waits at most 300s
        // internally. One fuse for the merged tool must cover both.
        Some(630_000)
    }

    async fn call(&self, args: &Value, ctx: &ToolContext) -> AgentResult<Vec<Content>> {
        let action = match args.get("action").and_then(Value::as_str) {
            Some(a) => a,
            None => {
                return Err(self.invalid_args(format!(
                    "`action` is required: \"output\" (task_id; optional wait, timeout_ms), \
                     \"input\" (task_id; exactly one of text or key), or \"cancel\" \
                     (task_id and purpose); got {args}"
                )));
            }
        };
        match action {
            "output" => Tool::call(&self.output, args, ctx).await,
            "input" => Tool::call(&self.input, args, ctx).await,
            "cancel" => {
                let has_purpose = args
                    .get("purpose")
                    .and_then(Value::as_str)
                    .is_some_and(|p| !p.trim().is_empty());
                if !has_purpose {
                    return Err(self.invalid_args(format!(
                        "action \"cancel\" requires a non-empty `purpose` argument (why this \
                         task is being stopped); got {args}"
                    )));
                }
                Tool::call(&self.cancel, args, ctx).await
            }
            other => Err(self.invalid_args(format!(
                "unknown `action` {other:?} — expected \"output\", \"input\", or \"cancel\"; \
                 got {args}"
            ))),
        }
    }
}

#[cfg(test)]
#[path = "background_tools_tests.rs"]
mod tests;

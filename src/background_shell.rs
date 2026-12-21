//! Background shell task registry.
//!
//! Manages background shell tasks spawned by `LocalShellTool` with
//! `background: true`. Provides a shared registry for:
//! - Tracking task status (Running/Done/TimedOut/Cancelled/Error)
//! - Bounded output buffering (head 8K + tail 24K)
//! - Cancellation via `CancellationToken` + process group kill
//! - Async wait via `tokio::sync::watch` channel
//! - GC of completed tasks (driven by `snapshot_all`)
//!
//! This module uses the generic `task_registry` framework internally while
//! exposing shell-specific types and tools.

use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::interaction::WaitingPrompt;
use crate::local_shell::kill_process_group;
use crate::task_registry::{TaskEntry, TaskRegistry as GenericRegistry, TaskStatus};
use crate::term_session::TermSession;

// The query/act tools live in `background_tools`; re-exported here so the
// public import path (`background_shell::{TaskTool, TaskOutputTool, TaskCancelTool}`)
// stays stable.
pub use crate::background_tools::{TaskCancelTool, TaskOutputTool, TaskTool};

// ── Shell-specific types ──────────────────────────────────────────────

/// Background task status (terminal states are final: once Cancelled/TimedOut/Error is reached, the status never changes).
#[derive(Clone, Debug, PartialEq)]
pub enum BackgroundTaskStatus {
    Running,
    Done,
    TimedOut,
    Cancelled,
    Error(String),
}

impl TaskStatus for BackgroundTaskStatus {
    fn is_terminal(&self) -> bool {
        !matches!(self, BackgroundTaskStatus::Running)
    }

    fn is_wake_worthy(&self) -> bool {
        matches!(
            self,
            BackgroundTaskStatus::Done
                | BackgroundTaskStatus::TimedOut
                | BackgroundTaskStatus::Error(_)
        )
    }
}

/// Shell task entry (business layer implements `TaskEntry`).
#[derive(Clone)]
pub struct ShellTaskEntry {
    /// Task identifier (bg_* format).
    pub id: String,
    /// Shell command.
    pub command: String,
    /// Working directory.
    pub working_dir: Option<String>,
    /// Per-call timeout fuse in milliseconds — the fact "does this task have
    /// a deadline", registered here because the fuse lives with the task.
    /// `0` = indefinite (daemon-style server/watcher, never auto-killed).
    pub timeout_ms: u64,
    /// Current status.
    status: BackgroundTaskStatus,
    /// Bounded stdout buffer (head 8K + tail 24K).
    stdout: String,
    /// Bounded stderr buffer (head 8K + tail 24K).
    stderr: String,
    /// Process exit code (set on completion).
    exit_code: Option<i32>,
    /// Process-group id of the spawned child (unix only).
    child_pgid: Option<u32>,
    /// PTY session handle for `pty: true` tasks — input goes here
    /// (`TaskInput`). `None` for plain pipe tasks.
    session: Option<Arc<dyn TermSession>>,
    /// Set while the task is blocked on a detected interactive prompt.
    waiting_input: Option<WaitingPrompt>,
    /// Kill witness: `(at, kill_command)` stamped while this task was
    /// Running and a kill-class foreground command ran. The stamp means
    /// "this command could have stopped it" — never "it did" (see
    /// `attribute_stop` for the three conditions).
    kill_witness: Option<(Instant, String)>,
    /// Final attribution: this task's death was the agent's own kill
    /// command (witness + window + killed-like exit). Such tasks never wake
    /// the agent — a one-line note replaces the report turn.
    stopped_by_agent: bool,
    /// Full-output spill artifact path, written at completion when the output
    /// exceeded the wake tail budget (see `run_background_task`).
    output_spill: Option<String>,
}

/// Manual `Debug`: `Arc<dyn TermSession>` has no `Debug`, and the entry's
/// useful facts are all scalars.
impl std::fmt::Debug for ShellTaskEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShellTaskEntry")
            .field("id", &self.id)
            .field("command", &self.command)
            .field("working_dir", &self.working_dir)
            .field("timeout_ms", &self.timeout_ms)
            .field("status", &self.status)
            .field("exit_code", &self.exit_code)
            .field("child_pgid", &self.child_pgid)
            .field("pty", &self.session.is_some())
            .field("waiting_input", &self.waiting_input)
            .field("kill_witness", &self.kill_witness)
            .field("stopped_by_agent", &self.stopped_by_agent)
            .field("output_spill", &self.output_spill)
            .finish()
    }
}

impl TaskEntry for ShellTaskEntry {
    type Status = BackgroundTaskStatus;

    fn id(&self) -> &str {
        &self.id
    }

    fn status(&self) -> &BackgroundTaskStatus {
        &self.status
    }

    fn set_status(&mut self, status: BackgroundTaskStatus) {
        self.status = status;
    }
}

impl ShellTaskEntry {
    /// Creates a new shell task entry in Running state.
    fn new(
        id: String,
        command: String,
        working_dir: Option<String>,
        pgid: Option<u32>,
        timeout_ms: u64,
    ) -> Self {
        Self {
            id,
            command,
            working_dir,
            timeout_ms,
            status: BackgroundTaskStatus::Running,
            stdout: String::new(),
            stderr: String::new(),
            exit_code: None,
            child_pgid: pgid,
            session: None,
            waiting_input: None,
            kill_witness: None,
            stopped_by_agent: false,
            output_spill: None,
        }
    }

    /// Attach the PTY session handle (`pty: true` tasks).
    fn with_session(mut self, session: Arc<dyn TermSession>) -> Self {
        self.session = Some(session);
        self
    }

    /// The PTY session handle, for `TaskInput` sends and screen reads.
    pub fn session(&self) -> Option<Arc<dyn TermSession>> {
        self.session.clone()
    }

    /// Whether this task runs under a PTY (can receive input).
    pub fn is_pty(&self) -> bool {
        self.session.is_some()
    }

    /// The prompt this task is currently blocked on, if detection fired.
    pub fn waiting_input(&self) -> Option<&WaitingPrompt> {
        self.waiting_input.as_ref()
    }

    /// Mark (or refresh) the waiting-input state.
    pub fn set_waiting_input(&mut self, prompt: WaitingPrompt) {
        self.waiting_input = Some(prompt);
    }

    /// Clear the waiting-input state (input sent, or output resumed).
    pub fn clear_waiting_input(&mut self) {
        self.waiting_input = None;
    }

    /// Appends output to stdout buffer with bounding.
    pub fn append_stdout(&mut self, line: &str) {
        self.stdout.push_str(line);
        self.stdout.push('\n');
        Self::bound_buffer(&mut self.stdout);
    }

    /// Appends a raw chunk (no newline added) — PTY screen stream, where
    /// prompts arrive without trailing newlines and line-splitting would hide
    /// them. Same bounding as [`Self::append_stdout`].
    pub fn append_stdout_raw(&mut self, chunk: &str) {
        self.stdout.push_str(chunk);
        Self::bound_buffer(&mut self.stdout);
    }

    /// Appends output to stderr buffer with bounding.
    pub fn append_stderr(&mut self, line: &str) {
        self.stderr.push_str(line);
        self.stderr.push('\n');
        Self::bound_buffer(&mut self.stderr);
    }

    /// Sets the exit code (does not change status).
    pub fn set_exit_code(&mut self, exit_code: Option<i32>) {
        self.exit_code = exit_code;
    }

    /// The full-output spill artifact path, when one was written.
    pub fn output_spill(&self) -> Option<&str> {
        self.output_spill.as_deref()
    }

    /// Record the full-output spill artifact path.
    pub fn set_output_spill(&mut self, path: Option<String>) {
        self.output_spill = path;
    }

    /// Sets the process group id.
    pub fn set_pgid(&mut self, pgid: Option<u32>) {
        self.child_pgid = pgid;
    }

    /// Returns the process group id.
    pub fn child_pgid(&self) -> Option<u32> {
        self.child_pgid
    }

    /// Bounds a buffer to head 8K + tail 24K bytes, sliced at char boundaries.
    ///
    /// The old version mixed units — byte guard, then `char_count - TAIL_LIMIT`
    /// — which underflowed on multibyte-heavy content (CJK is 3 bytes/char, so
    /// \>32K bytes could still be <24K chars): panic in debug builds, silently
    /// dropped tail in release (2026-10-12 real incident). The panic fired while the
    /// registry lock was held, poisoning it for every later append.
    fn bound_buffer(buf: &mut String) {
        const HEAD_LIMIT: usize = 8 * 1024;
        const TAIL_LIMIT: usize = 24 * 1024;
        const MARKER: &str = "...[truncated]...\n";

        if buf.len() <= HEAD_LIMIT + TAIL_LIMIT {
            return;
        }

        let mut head_end = HEAD_LIMIT.min(buf.len());
        while head_end > 0 && !buf.is_char_boundary(head_end) {
            head_end -= 1;
        }
        let mut tail_start = buf.len().saturating_sub(TAIL_LIMIT);
        while tail_start < buf.len() && !buf.is_char_boundary(tail_start) {
            tail_start += 1;
        }
        let bounded = format!("{}{MARKER}{}", &buf[..head_end], &buf[tail_start..]);
        *buf = bounded;
    }
}

// ── Backward-compatible types ─────────────────────────────────────────

/// Background task snapshot (for queries; bounded output buffers).
///
/// This provides backward compatibility with the TUI layer.
#[derive(Clone, Debug)]
pub struct BackgroundTaskSnapshot {
    pub id: String,
    pub command: String,
    pub working_dir: Option<String>,
    /// Per-call timeout fuse in ms; `0` = indefinite (daemon-style).
    pub timeout_ms: u64,
    pub status: BackgroundTaskStatus,
    pub started_at: Instant,
    pub finished_at: Option<Instant>,
    pub stdout: String,
    pub stderr: String,
    pub exit_code: Option<i32>,
    /// Whether `TaskOutput` has already returned this task's terminal output
    /// (consumed). Consumed entries are GC-eligible immediately.
    pub consumed: bool,
    /// Whether the task runs under a PTY (can receive input).
    pub pty: bool,
    /// The interactive prompt the task is blocked on, if detection fired.
    pub waiting_input: Option<WaitingPrompt>,
    /// Whether this death was attributed to the agent's own kill command
    /// (see `ShellTaskEntry::kill_witness`). Attributed deaths never wake.
    pub stopped_by_agent: bool,
    /// The kill command the attribution names, when attributed.
    pub stopped_by: Option<String>,
    /// Full-output spill artifact path, when the completed task spilled one.
    pub output_spill: Option<String>,
}

/// The last `max_bytes` bytes of `s`, never cutting a UTF-8 code point.
///
/// Returns a suffix of `s` of at most `max_bytes` bytes (measured in the
/// UTF-8 encoding) aligned to a char boundary. Empty when `s` is empty or
/// `max_bytes` is zero.
pub fn tail_utf8(s: &str, max_bytes: usize) -> &str {
    if max_bytes == 0 || s.is_empty() {
        return "";
    }
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len() - max_bytes;
    while !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

impl BackgroundTaskSnapshot {
    /// Creates a snapshot from a generic registry snapshot.
    fn from_generic(snap: &crate::task_registry::Snapshot<ShellTaskEntry>) -> Self {
        Self {
            id: snap.id.clone(),
            command: snap.entry.command.clone(),
            working_dir: snap.entry.working_dir.clone(),
            timeout_ms: snap.entry.timeout_ms,
            status: snap.entry.status().clone(),
            started_at: snap.created_at,
            finished_at: snap.finished_at,
            stdout: snap.entry.stdout.clone(),
            stderr: snap.entry.stderr.clone(),
            exit_code: snap.entry.exit_code,
            consumed: snap.consumed,
            pty: snap.entry.is_pty(),
            waiting_input: snap.entry.waiting_input().cloned(),
            stopped_by_agent: snap.entry.stopped_by_agent,
            stopped_by: if snap.entry.stopped_by_agent {
                snap.entry.kill_witness.as_ref().map(|(_, cmd)| cmd.clone())
            } else {
                None
            },
            output_spill: snap.entry.output_spill.clone(),
        }
    }

    /// The tail of this task's combined output (stderr after stdout), capped
    /// to `max_bytes` UTF-8-safe. Used to build wake reports that survive
    /// registry GC.
    pub fn output_tail(&self, max_bytes: usize) -> String {
        let mut combined = self.stdout.clone();
        if !self.stderr.is_empty() {
            if !combined.is_empty() && !combined.ends_with('\n') {
                combined.push('\n');
            }
            combined.push_str("[stderr]\n");
            combined.push_str(&self.stderr);
        }
        tail_utf8(&combined, max_bytes).to_string()
    }
}

// ── Registry wrapper ──────────────────────────────────────────────────

/// Shared background task registry.
///
/// Wraps the generic `TaskRegistry` with shell-specific convenience methods.
/// Constructed via `new(max_tasks)` and shared as `Arc<BackgroundTaskRegistry>`.
/// The registry is injected into `LocalShellTool`, `TaskOutputTool`, and
/// `TaskCancelTool` at build time. The TUI also holds a clone for tick-based
/// polling via `snapshot_all`.
pub struct BackgroundTaskRegistry {
    inner: Arc<GenericRegistry<ShellTaskEntry>>,
}

impl std::fmt::Debug for BackgroundTaskRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BackgroundTaskRegistry")
            .field("inner", &"<GenericRegistry>")
            .finish()
    }
}

impl BackgroundTaskRegistry {
    /// Create a new registry with the given maximum concurrent task limit.
    pub fn new(max_tasks: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: GenericRegistry::<ShellTaskEntry>::new(max_tasks),
        })
    }

    /// Register a new background task.
    ///
    /// `timeout_ms` is the kill-fuse the executor will arm (`0` = indefinite,
    /// daemon-style); it is recorded on the entry so the UI can tell "waiting
    /// on a bounded job" apart from "a server is just running".
    ///
    /// Returns `Ok(task_id)` (format `bg_{short_uuid}`) or
    /// `Err("too many background tasks")` if the limit is reached.
    pub fn register(
        &self,
        command: &str,
        working_dir: Option<&str>,
        cancel_token: CancellationToken,
        pgid: Option<u32>,
        timeout_ms: u64,
    ) -> Result<String, String> {
        let id = format!("bg_{}", &Uuid::new_v4().simple().to_string()[..8]);
        let entry = ShellTaskEntry::new(
            id.clone(),
            command.to_string(),
            working_dir.map(String::from),
            pgid,
            timeout_ms,
        );

        self.inner
            .register(entry, cancel_token)
            .map_err(|_| "too many background tasks".to_string())?;

        Ok(id)
    }

    /// Register a PTY task: same entry, plus the session handle `TaskInput`
    /// sends through.
    pub fn register_pty(
        &self,
        command: &str,
        working_dir: Option<&str>,
        cancel_token: CancellationToken,
        pgid: Option<u32>,
        timeout_ms: u64,
        session: Arc<dyn TermSession>,
    ) -> Result<String, String> {
        let id = format!("bg_{}", &Uuid::new_v4().simple().to_string()[..8]);
        let entry = ShellTaskEntry::new(
            id.clone(),
            command.to_string(),
            working_dir.map(String::from),
            pgid,
            timeout_ms,
        )
        .with_session(session);

        self.inner
            .register(entry, cancel_token)
            .map_err(|_| "too many background tasks".to_string())?;

        Ok(id)
    }

    /// The PTY session handle of a task (`None` for pipe tasks).
    pub fn pty_session(&self, id: &str) -> Option<Arc<dyn TermSession>> {
        self.inner
            .slots
            .read()
            .unwrap()
            .get(id)
            .and_then(|slot| slot.entry.session())
    }

    /// Append output lines from the background executor.
    ///
    /// Maintains a bounded buffer per stream: head 8K + tail 24K chars.
    pub fn append_output(&self, id: &str, stdout_line: Option<&str>, stderr_line: Option<&str>) {
        self.inner.with_entry_mut(id, |entry| {
            if let Some(line) = stdout_line {
                entry.append_stdout(line);
            }
            if let Some(line) = stderr_line {
                entry.append_stderr(line);
            }
        });
    }

    /// Append a raw PTY chunk to the task's stdout mirror (no newline).
    pub fn append_output_raw(&self, id: &str, chunk: &str) {
        self.inner.with_entry_mut(id, |entry| {
            entry.append_stdout_raw(chunk);
        });
    }

    /// Mark (or refresh) the task's waiting-input state and wake waiters.
    pub fn set_waiting_input(&self, id: &str, prompt: WaitingPrompt) {
        self.inner.with_entry_mut(id, |entry| {
            entry.set_waiting_input(prompt);
        });
        self.inner.notify_change();
    }

    /// Clear the task's waiting-input state and wake waiters.
    pub fn clear_waiting_input(&self, id: &str) {
        self.inner.with_entry_mut(id, |entry| {
            entry.clear_waiting_input();
        });
        self.inner.notify_change();
    }

    /// Set the process-group id for a task.
    pub fn set_pgid(&self, id: &str, pgid: Option<u32>) {
        self.inner.with_entry_mut(id, |entry| {
            entry.set_pgid(pgid);
        });
    }

    /// Record the full-output spill artifact path for a task.
    pub fn set_output_spill(&self, id: &str, path: Option<String>) {
        self.inner.with_entry_mut(id, |entry| {
            entry.set_output_spill(path);
        });
    }

    /// Set the exit code, mark as `Done`, and record `finished_at`.
    ///
    /// `killed_like` is the exit shape at reap: `true` for a signal stop
    /// (SIGTERM/SIGKILL/…), `false` for a clean exit or a crash. It is one of
    /// the three attribution conditions — see `Self::attribute_stop`.
    ///
    /// The link carries no brackets on purpose: `attribute_stop` is private,
    /// and a public doc may not link to a private item — that link breaks
    /// the moment the docs are built without `--document-private-items`.
    ///
    /// **Terminal-state protection**: if the task is already in a terminal
    /// state, this call is a no-op.
    pub fn finish(&self, id: &str, exit_code: Option<i32>, killed_like: bool) {
        // Set exit code first
        self.inner.with_entry_mut(id, |entry| {
            entry.set_exit_code(exit_code);
            Self::attribute_stop(entry, killed_like);
        });
        // Then update status (framework handles terminal-state protection and finished_at)
        self.inner.update_status(id, BackgroundTaskStatus::Done);
    }

    /// Stamp a kill witness onto every **Running** task when a kill-class
    /// foreground command (pkill/killall/kill/taskkill) runs, and return the
    /// candidates it may stop `(id, command)` — the command's tool result
    /// names them so the model learns of its own kill in the same turn.
    ///
    /// The stamp is the *first* of the three attribution conditions; the
    /// verdict lands at `finish` (see `Self::attribute_stop`). Stamping
    /// Running entries only is what makes PID reuse a non-issue: the witness
    /// names the entry, never a live pid.
    pub fn note_kill_command(&self, command: &str) -> Vec<(String, String)> {
        if !is_kill_class_command(command) {
            return Vec::new();
        }
        let now = Instant::now();
        // Read pgid alongside id/command from the slots themselves — the
        // snapshot deliberately omits it, and `kill <pid>` attribution needs
        // the real value (a None here silently disabled pid attribution).
        let mut running: Vec<(String, String, Option<u32>)> = Vec::new();
        {
            let map = self.inner.slots.read().unwrap();
            for slot in map.values() {
                if *slot.entry.status() == BackgroundTaskStatus::Running {
                    running.push((
                        slot.entry.id.clone(),
                        slot.entry.command.clone(),
                        slot.entry.child_pgid(),
                    ));
                }
            }
        }
        let hits = kill_candidates(command, &running);
        let hit_ids: std::collections::HashSet<&str> =
            hits.iter().map(|(id, _)| id.as_str()).collect();
        for (id, _, _) in &running {
            if hit_ids.contains(id.as_str()) {
                self.inner.with_entry_mut(id, |entry| {
                    entry.kill_witness = Some((now, command.to_string()));
                });
            }
        }
        hits
    }

    /// The three-condition attribution rule. All must hold — a miss only
    /// over-reports (the safe direction):
    ///
    /// 1. **witness**: a kill-class command ran while this task was Running;
    /// 2. **window**: the death landed within [`KILL_ATTRIB_WINDOW`] of it;
    /// 3. **shape**: the exit was a signal stop, not a clean exit or crash.
    ///
    /// Condition 3 is the report-saver: `mvn test` finishing with exit 0
    /// beside a pkill must still wake with its results. A crash (SIGSEGV)
    /// is `killed_like = false` by construction and always wakes.
    fn attribute_stop(entry: &mut ShellTaskEntry, killed_like: bool) {
        if !killed_like {
            return;
        }
        let Some((at, cmd)) = entry.kill_witness.clone() else {
            return;
        };
        if witness_window_holds(Instant::now(), at) {
            entry.stopped_by_agent = true;
            entry.kill_witness = Some((at, cmd));
        }
    }

    /// Update the task status.
    ///
    /// **Terminal-state protection**: if the task is already in a terminal
    /// state, the new status is silently ignored.
    pub fn update_status(&self, id: &str, status: BackgroundTaskStatus) {
        self.inner.update_status(id, status);
    }

    /// Set an error status. Respects terminal-state protection.
    pub fn set_error(&self, id: &str, error: String) {
        self.update_status(id, BackgroundTaskStatus::Error(error));
    }

    /// Get a snapshot of a single task.
    pub fn snapshot(&self, id: &str) -> Option<BackgroundTaskSnapshot> {
        self.inner
            .snapshot(id)
            .map(|snap| BackgroundTaskSnapshot::from_generic(&snap))
    }

    /// Get snapshots of all tasks. Pure read — pair with [`Self::gc`] so a
    /// terminal state is always observed before it can be swept away.
    pub fn snapshot_all(&self) -> Vec<BackgroundTaskSnapshot> {
        self.inner
            .snapshot_all()
            .iter()
            .map(BackgroundTaskSnapshot::from_generic)
            .collect()
    }

    /// GC sweep: drop consumed entries, or unconsumed ones finished longer
    /// than `gc_ttl` ago. Running tasks are never dropped.
    pub fn gc(&self, gc_ttl: Duration) {
        self.inner.gc(gc_ttl);
    }

    /// Mark a task's output as consumed (successful terminal retrieval).
    /// Idempotent; no-op on running tasks. See `TaskRegistry::mark_consumed`.
    pub fn mark_consumed(&self, id: &str) -> bool {
        self.inner.mark_consumed(id)
    }

    /// Count of running (non-terminal) tasks.
    pub fn running_count(&self) -> usize {
        self.inner.running_count()
    }

    /// Cancel a background task.
    ///
    /// Triggers the `CancellationToken`, sets status to `Cancelled`.
    /// Returns `true` if the task was found and cancelled, `false` otherwise.
    pub fn cancel(&self, id: &str) -> bool {
        let cancelled = self.inner.cancel(id);
        if cancelled {
            // Set the business-layer status to Cancelled
            self.inner
                .update_status(id, BackgroundTaskStatus::Cancelled);
        }
        cancelled
    }

    /// Wait for a task to reach a terminal state.
    ///
    /// Returns `Some(snapshot)` when the task finishes, or `None` on timeout
    /// or if the task doesn't exist.
    pub async fn wait(&self, id: &str, timeout: Duration) -> Option<BackgroundTaskSnapshot> {
        self.inner
            .wait(id, timeout)
            .await
            .map(|snap| BackgroundTaskSnapshot::from_generic(&snap))
    }

    /// Wait until the task reaches a terminal state **or** blocks on a
    /// detected interactive prompt — the `task_output(wait: true)` early
    /// return: a blocked task is observable the moment detection fires, not
    /// at the timeout.
    pub async fn wait_input_or_terminal(
        &self,
        id: &str,
        timeout: Duration,
    ) -> Option<BackgroundTaskSnapshot> {
        let deadline = Instant::now() + timeout;
        let mut rx = self.inner.watch();
        loop {
            match self.snapshot(id) {
                None => return None,
                Some(snap) => {
                    if snap.status.is_terminal() || snap.waiting_input.is_some() {
                        return Some(snap);
                    }
                }
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return self.snapshot(id);
            }
            if tokio::time::timeout(remaining, rx.changed()).await.is_err() {
                return self.snapshot(id);
            }
        }
    }

    /// Returns a `watch::Receiver` for TUI to detect status changes.
    pub fn watch(&self) -> tokio::sync::watch::Receiver<()> {
        self.inner.watch()
    }

    /// Explicit shutdown: cancel all running tasks, SIGKILL all process groups,
    /// and clear the registry.
    ///
    /// Must be called at session end. Does NOT rely on `Drop` because
    /// executor tasks hold `Arc<Self>`.
    pub fn shutdown(&self) {
        // Kill process groups for running tasks before shutting down
        // We need to collect pgids first to avoid holding the lock during kill_process_group
        let pgids: Vec<Option<u32>> = {
            let map = self.inner.slots.read().unwrap();
            map.values()
                .filter(|slot| !slot.entry.status().is_terminal())
                .map(|slot| slot.entry.child_pgid())
                .collect()
        };

        for pgid in pgids {
            kill_process_group(pgid);
        }

        self.inner.shutdown();
    }
}
// ── Kill attribution ─────────────────────────────────────────────────

/// Attribution window: a kill witness explains a death only this long after
/// the kill command ran. Beyond it, the death is reported as usual (a missed
/// attribution only costs an extra report — the safe direction; a wrong one
/// would swallow a report).
pub const KILL_ATTRIB_WINDOW: Duration = Duration::from_secs(60);

/// Unix kill-class signals: HUP INT QUIT KILL TERM. Death by one of these is
/// "someone stopped it"; death by a crash signal (SEGV ABRT BUS FPE ILL) is
/// an abnormal exit and must always wake the agent.
const KILL_SIGNALS: [i32; 5] = [1, 2, 3, 9, 15];

/// Whether an exit code means "stopped by a signal" under the shell's
/// `128+signal` convention (e.g. a wrapper whose child was killed exits
/// 143 = 128+SIGTERM).
pub fn killed_like_code(exit_code: Option<i32>) -> bool {
    match exit_code {
        None => true,
        Some(c) if c >= 128 => KILL_SIGNALS.contains(&(c - 128)),
        _ => false,
    }
}

/// Whether a unix process exit was a deliberate stop (vs a crash or a clean
/// exit). Uses the signal number, so SIGSEGV deaths still wake the agent
/// (`code()` alone would report them as `None`, same as SIGTERM).
#[cfg(unix)]
pub fn killed_like_status(status: &std::process::ExitStatus) -> bool {
    use std::os::unix::process::ExitStatusExt;
    match status.signal() {
        Some(sig) => KILL_SIGNALS.contains(&sig),
        None => killed_like_code(status.code()),
    }
}

/// Windows has no signal deaths; `taskkill` exits the target with 1, which is
/// indistinguishable from a normal failure — so attribute only by witness +
/// window there and never claim a kill from the code alone (over-report is
/// the safe direction).
#[cfg(not(unix))]
pub fn killed_like_status(status: &std::process::ExitStatus) -> bool {
    killed_like_code(status.code())
}

/// Parse the kill-class verbs out of a shell command line. Matches the first
/// word of each `;`/`&&`/`|`-separated segment, so `cd /x && pkill -f foo`
/// qualifies but `echo pkill` does not.
pub fn is_kill_class_command(command: &str) -> bool {
    command
        .split([';', '&', '|', '\n'])
        .any(|seg| segment_leader(seg).is_some_and(is_kill_word))
}

/// The effective first word of a shell segment: `sudo`/`env`/`exec` and the
/// absolute path are stripped so `sudo /usr/bin/killall java` reads as
/// `killall`, while `echo pkill` stays `echo`.
fn segment_leader(seg: &str) -> Option<&str> {
    seg.split_whitespace()
        .find(|w| !matches!(*w, "sudo" | "env" | "doas" | "command" | "exec"))
        .map(|w| w.rsplit('/').next().unwrap_or(w))
}

/// The candidate victims of a kill-class command: running tasks whose command
/// shares a pattern argument with the kill, or whose pid is named directly.
/// Patterns are plain substrings (close enough to `pkill -f` for attribution);
/// with no parseable target the whole running set is returned, honestly
/// labelled "may stop".
fn kill_candidates(
    command: &str,
    running: &[(String, String, Option<u32>)], // (id, command, pgid)
) -> Vec<(String, String)> {
    let patterns: Vec<&str> = command
        .split([';', '&', '|', '\n'])
        .filter(|seg| segment_leader(seg).is_some_and(is_kill_word))
        .flat_map(|seg| {
            seg.split_whitespace()
                .skip(1)
                .skip_while(|a| matches!(*a, "sudo" | "env" | "doas" | "command" | "exec"))
        })
        .filter(|arg| !arg.starts_with('-') && !arg.starts_with('/'))
        .collect();

    let hits: Vec<(String, String)> = running
        .iter()
        .filter(|(_, cmd, pgid)| {
            if patterns.is_empty() {
                return true;
            }
            patterns.iter().any(|p| {
                let pat = p.trim_matches('"').trim_matches('\'');
                cmd.contains(pat) || pat.parse::<u32>().is_ok_and(|n| Some(n) == *pgid)
            })
        })
        .map(|(id, cmd, _)| (id.clone(), cmd.clone()))
        .collect();
    if hits.is_empty() && !patterns.is_empty() {
        return Vec::new();
    }
    hits
}

/// Whether the witness at `witness_at` still explains a death at `now`.
///
/// Two conditions, both load-bearing: the witness must **predate** the death
/// (saturating subtraction alone would let a later stamp claim an earlier
/// death by saturating to zero), and it must lie within
/// [`KILL_ATTRIB_WINDOW`]. Extracted for the expiry negative probe (which
/// cannot wait out the real 60s window).
fn witness_window_holds(now: Instant, witness_at: Instant) -> bool {
    witness_at <= now && now.saturating_duration_since(witness_at) <= KILL_ATTRIB_WINDOW
}

fn is_kill_word(word: &str) -> bool {
    let base = word.rsplit('/').next().unwrap_or(word);
    matches!(base, "pkill" | "killall" | "kill" | "taskkill" | "tskill")
}

#[cfg(test)]
#[path = "background_shell_tests.rs"]
mod tests;

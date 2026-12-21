//! Background shell executor + process-group lifecycle guards.
//!
//! Split out of `local_shell` (file-size rule): the detached background task
//! runner, the full-output completion spill, the pipe line forwarder, and the
//! process-group kill/guard helpers shared by the foreground and background
//! shell paths.

use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use tokio::io::AsyncBufReadExt;
use tokio_util::sync::CancellationToken;

use crate::background_shell::{BackgroundTaskRegistry, BackgroundTaskStatus, killed_like_status};
use crate::spill::SpillSink;

/// Stream a child pipe's lines into `tx`, tagged `is_stderr`, until EOF.
///
/// Output bytes are decoded **lossily** — a strict `lines()` reader used to
/// treat a decode error as EOF, which dropped the read end mid-run and made
/// the child's later writes die with EPIPE/SIGPIPE (2026-10-12 real incident:
/// under a UTF-8 locale, bash 3.2 swallows "variable value + first byte of the
/// multibyte char" when `$VAR` abuts a full-width char, so release.sh emitted
/// invalid UTF-8 and cargo test hit "BrokenPipe: listing tests").
/// Bad bytes become U+FFFD and the pipe stays open; only EOF or a real I/O
/// error ends the stream.
async fn forward_lines<R: tokio::io::AsyncRead + Unpin>(
    reader: R,
    is_stderr: bool,
    tx: tokio::sync::mpsc::UnboundedSender<(bool, String)>,
) {
    let mut reader = tokio::io::BufReader::new(reader);
    let mut buf: Vec<u8> = Vec::new();
    loop {
        buf.clear();
        match reader.read_until(b'\n', &mut buf).await {
            Ok(0) => break, // EOF — the child closed its end of the pipe.
            Ok(_) => {
                if buf.ends_with(b"\n") {
                    buf.pop();
                    if buf.ends_with(b"\r") {
                        buf.pop();
                    }
                }
                let line = String::from_utf8_lossy(&buf).into_owned();
                if tx.send((is_stderr, line)).is_err() {
                    break; // receiver gone: task finished/cancelled
                }
            }
            Err(e) => {
                tracing::warn!(error = %e, is_stderr, "capture: pipe read failed, closing stream");
                break;
            }
        }
    }
}

/// Run a background command: spawn it, stream output to the registry, handle
/// timeout / cancellation / normal completion, and spill the full output at
/// completion when it exceeds the wake-tail budget.
///
/// Runs as a detached tokio task — all parameters are owned or cloned.
///
/// Maximum full-output bytes kept in memory for a background task's
/// completion spill. Beyond this we stop capturing and fall back to the wake
/// tail + bounded registry buffer (never claim a full artifact we didn't keep).
const BACKGROUND_SPILL_LIMIT: usize = 8 * 1024 * 1024;
/// Spill only when the output exceeds the wake's per-task tail budget (2KB);
/// smaller outputs already ride the wake in full.
const BACKGROUND_SPILL_MIN_BYTES: usize = 2 * 1024;

fn append_background_capture(
    full_stdout: &mut String,
    full_stderr: &mut String,
    captured_bytes: &mut usize,
    capture_ok: &mut bool,
    is_stderr: bool,
    line: &str,
) {
    let needed = line.len() + 1;
    if *capture_ok && *captured_bytes + needed <= BACKGROUND_SPILL_LIMIT {
        if is_stderr {
            full_stderr.push_str(line);
            full_stderr.push('\n');
        } else {
            full_stdout.push_str(line);
            full_stdout.push('\n');
        }
        *captured_bytes += needed;
    } else {
        *capture_ok = false;
    }
}

fn combine_background_output(stdout: &str, stderr: &str) -> String {
    let mut combined = stdout.to_string();
    if !stderr.is_empty() {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str("[stderr]\n");
        combined.push_str(stderr);
    }
    combined
}

fn spill_background_output(
    registry: &BackgroundTaskRegistry,
    task_id: &str,
    spill: Option<&dyn SpillSink>,
    full_stdout: &str,
    full_stderr: &str,
    capture_ok: bool,
) {
    if !capture_ok {
        return;
    }
    let body = combine_background_output(full_stdout, full_stderr);
    if body.len() <= BACKGROUND_SPILL_MIN_BYTES {
        return;
    }
    let Some(sink) = spill else {
        return;
    };
    match sink.spill("shell_output", &body) {
        Ok(path) => registry.set_output_spill(task_id, Some(path.to_string_lossy().into_owned())),
        Err(e) => tracing::warn!(
            task_id = %task_id,
            error = %e,
            "background output spill failed; wake falls back to its output tail"
        ),
    }
}

pub(crate) async fn run_background_task(
    registry: &BackgroundTaskRegistry,
    task_id: &str,
    command: &str,
    working_dir: Option<&str>,
    timeout_ms: u64,
    cancel_token: CancellationToken,
    spill: Option<Arc<dyn SpillSink>>,
) {
    let mut cmd = tokio::process::Command::new("sh");
    cmd.arg("-c")
        .arg(command)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null())
        .kill_on_drop(false);

    #[cfg(unix)]
    cmd.process_group(0);

    if let Some(dir) = working_dir {
        cmd.current_dir(dir);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            tracing::error!(error = %e, command = %command, "background: spawn failed");
            registry.set_error(task_id, format!("spawn failed: {}", e));
            return;
        }
    };

    let pid = child.id();
    registry.set_pgid(task_id, pid);

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let mut guard = ProcessGroupGuard {
        pgid: pid,
        child,
        done: false,
    };

    let (line_tx, mut line_rx) = tokio::sync::mpsc::unbounded_channel::<(bool, String)>();

    if let Some(stdout) = stdout {
        tokio::spawn(forward_lines(stdout, false, line_tx.clone()));
    }
    if let Some(stderr) = stderr {
        tokio::spawn(forward_lines(stderr, true, line_tx));
    }

    let mut full_stdout = String::new();
    let mut full_stderr = String::new();
    let mut captured_bytes = 0usize;
    let mut capture_ok = true;
    // timeout_ms == 0 → run indefinitely: no fuse. (from_millis(0) would fire
    // instantly, so both the branch guard and the u64::MAX deadline matter.)
    let unlimited = timeout_ms == 0;
    let sleep = tokio::time::sleep(Duration::from_millis(if unlimited {
        u64::MAX
    } else {
        timeout_ms
    }));
    tokio::pin!(sleep);

    loop {
        tokio::select! {
            line = line_rx.recv() => {
                match line {
                    Some((is_stderr, line)) => {
                        // Bounded by registry's append_buffer (head 8K + tail 24K);
                        // the local capture feeds the full-output spill at completion.
                        append_background_capture(
                            &mut full_stdout,
                            &mut full_stderr,
                            &mut captured_bytes,
                            &mut capture_ok,
                            is_stderr,
                            &line,
                        );
                        if is_stderr {
                            registry.append_output(task_id, None, Some(&line));
                        } else {
                            registry.append_output(task_id, Some(&line), None);
                        }
                    }
                    None => break, // all output drained — process exited
                }
            }
            _ = &mut sleep, if !unlimited => {
                kill_process_group(pid);
                tracing::warn!(command = %command, timeout_ms = timeout_ms, "background: timed out");
                // Drain remaining buffered output
                while let Ok((is_stderr, line)) = line_rx.try_recv() {
                    append_background_capture(
                        &mut full_stdout,
                        &mut full_stderr,
                        &mut captured_bytes,
                        &mut capture_ok,
                        is_stderr,
                        &line,
                    );
                    if is_stderr {
                        registry.append_output(task_id, None, Some(&line));
                    } else {
                        registry.append_output(task_id, Some(&line), None);
                    }
                }
                spill_background_output(
                    registry,
                    task_id,
                    spill.as_deref(),
                    &full_stdout,
                    &full_stderr,
                    capture_ok,
                );
                registry.update_status(task_id, BackgroundTaskStatus::TimedOut);
                guard.done = true;
                return;
            }
            _ = cancel_token.cancelled() => {
                kill_process_group(pid);
                tracing::info!(command = %command, "background: cancelled");
                registry.update_status(task_id, BackgroundTaskStatus::Cancelled);
                guard.done = true;
                return;
            }
        }
    }

    // Output is drained: persist the full copy (when over the wake-tail
    // budget) before marking terminal so the first terminal observation /
    // wake already carries the artifact path.
    spill_background_output(
        registry,
        task_id,
        spill.as_deref(),
        &full_stdout,
        &full_stderr,
        capture_ok,
    );

    // Reap exit code. The exit shape rides the finish so the kill
    // attribution can tell "stopped by a signal" from a clean exit or crash.
    match guard.child.wait().await {
        Ok(status) => {
            guard.done = true;
            registry.finish(task_id, status.code(), killed_like_status(&status));
        }
        Err(e) => {
            guard.done = true;
            tracing::error!(error = %e, command = %command, "background: wait failed");
            registry.set_error(task_id, format!("wait failed: {}", e));
        }
    }
}

/// Kill the spawned command's process group on timeout/cancel, so children-of-
/// children (e.g. a `java` server launched by `mvn spring-boot:run`) don't leak
/// as orphans once the direct child is gone. `process_group(0)` made the child a
/// group leader (pgid == its pid), so a negative `kill` reaches every descendant.
///
/// The libc syscall is used directly rather than the external `kill` binary:
/// procps' `/usr/bin/kill` on some Linux builds silently fails (returns 0 but
/// signals nothing) for process groups created in the *same session* via
/// `setpgid`, which made the timeout kill a no-op on CI and leaked whole process
/// trees. The raw syscall — the same one the shell builtin uses — has no such
/// argv-parsing surface and works in every environment tested.
#[cfg(unix)]
pub(crate) fn kill_process_group(pgid: Option<u32>) {
    let Some(pgid) = pgid else { return };
    // SAFETY: `pgid` is the pid of the process the tool spawned and is still
    // running (only reached on timeout/cancel before reap). A negative pid
    // targets the whole group. Returns -1 for ESRCH after a successful kill,
    // which is fine.
    unsafe {
        libc::kill(-(pgid as i32), libc::SIGKILL);
    }
}

/// Non-unix (Windows) fallback: `taskkill /T` kills the child *and every
/// descendant*. A bare `kill -9 <pid>` reaps only the direct child — the
/// shell wrapper dies, but the real work (cargo → rustc, cp, …) keeps
/// running: it keeps burning CPU, keeps writing the workspace, and keeps
/// holding the console the TUI shares, so a cancelled command looks
/// "terminated" to the agent while the machine stays busy and the terminal
/// stops answering.
#[cfg(not(unix))]
pub(crate) fn kill_process_group(pid: Option<u32>) {
    let Some(pid) = pid else { return };
    let pid = pid.to_string();
    let _ = std::process::Command::new("taskkill")
        .args(["/F", "/T", "/PID", &pid])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

/// RAII guard over a spawned child that owns process-group cleanup.
///
/// The engine drives a tool's future with `tokio::select!` and, on cancel, drops
/// it — so a kill inside `call()`'s own `select!` isn't guaranteed to run. This
/// guard runs its group-kill from `Drop` instead, guaranteeing an abandoned
/// command's whole tree is reaped no matter how the future ends (normal, timeout,
/// cancel, or panic). `done` flips to `true` after the child is reaped so a clean
/// completion doesn't kill anything.
pub(crate) struct ProcessGroupGuard {
    pub(crate) pgid: Option<u32>,
    pub(crate) child: tokio::process::Child,
    pub(crate) done: bool,
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        if !self.done {
            kill_process_group(self.pgid);
        }
    }
}

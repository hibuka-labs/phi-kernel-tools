//! PTY background task supervisor.
//!
//! Runs a [`LocalPty`] task inside the background-task protocol: pumps
//! detection over the screen tail (the same dual condition as the foreground
//! path — tail matches **and** output quiet ≥ `prompt_quiet_ms`), records the
//! waiting-input state the `TaskOutput` early return reads, and fires the
//! detection notice. Timeout and cancel kill the child's process group, like
//! every background task.

use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio_util::sync::CancellationToken;

use crate::background_shell::{BackgroundTaskRegistry, BackgroundTaskStatus};
use crate::interaction::{PromptClass, TAIL_CHARS, WaitingPrompt, match_live_prompt, strip_ansi};
use crate::term_session::LocalPty;

/// Where a detection notice goes (TUI visibility). The product's build wires
/// this to the run's user-event channel; tests capture it directly.
pub type PromptNoticeSink = Arc<dyn Fn(&PromptClass, &str) + Send + Sync>;

/// How often the supervisor polls for child exit (the PTY has no "child
/// exited" channel of its own; reader EOF plus this poll reap it).
const EXIT_POLL_MS: u64 = 250;

/// Supervise one PTY task until it exits, times out, or is cancelled.
pub(crate) async fn run_pty_background_task(
    registry: &BackgroundTaskRegistry,
    task_id: &str,
    session: Arc<LocalPty>,
    timeout_ms: u64,
    cancel_token: CancellationToken,
    notice: PromptNoticeSink,
    prompt_quiet_ms: u64,
) {
    let screen = session.screen();
    let mut screen_rx = screen.subscribe();

    // timeout_ms == 0 → run indefinitely: no fuse.
    let unlimited = timeout_ms == 0;
    let sleep = tokio::time::sleep(Duration::from_millis(if unlimited {
        u64::MAX
    } else {
        timeout_ms
    }));
    tokio::pin!(sleep);
    let mut exit_poll = tokio::time::interval(Duration::from_millis(EXIT_POLL_MS));
    exit_poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    // Absolute screen offset just past the last prompt we reported. A screen
    // never erases an answered prompt, so detection only scans after this.
    let mut reported_to: usize = 0;
    // Detection state: the last matched class/tail, when its quiet window
    // elapses, and the screen offset just past the matched window. A change
    // event re-arms the deadline (output is not quiet).
    //
    // Seed it from what is already on screen: the child can print its prompt
    // before this task is polled, and `subscribe()` marks that version as
    // seen — without this first look the wakeup would be lost and the task
    // would never be detected.
    let mut armed: Option<(PromptClass, String, Instant, usize)> =
        evaluate_tail(&screen, prompt_quiet_ms, reported_to);
    // Whether the registry currently holds the waiting-input marker.
    let mut waiting_set = false;

    loop {
        tokio::select! {
            changed = screen_rx.changed() => {
                // A dropped sender or an EOF bump both land here; the exit
                // poll settles the outcome either way.
                let _ = changed;
                if waiting_set {
                    // Output resumed: the quiet half of the dual condition no
                    // longer holds — the prompt is answered or the program
                    // moved on.
                    registry.clear_waiting_input(task_id);
                    waiting_set = false;
                }
                armed = evaluate_tail(&screen, prompt_quiet_ms, reported_to);
            }
            _ = tokio::time::sleep_until(
                tokio::time::Instant::from_std(
                    armed.as_ref().map(|(_, _, deadline, _)| *deadline)
                        .unwrap_or_else(|| Instant::now() + Duration::from_secs(3600))
                )
            ), if armed.is_some() => {
                let (class, tail, _, resume_at) =
                    armed.take().expect("armed deadline implies a state");
                // The quiet window can elapse after the child already exited
                // (the exit poll ticks on its own cadence). Reporting a
                // waiting-for-input block for a finished task is wrong: the
                // answerer would send bytes to a dead session, and the
                // terminal report would never arrive. Settle the exit first.
                if let Some(code) = session.try_wait_exit() {
                    registry.finish(task_id, Some(code), crate::background_shell::killed_like_code(Some(code)));
                    return;
                }
                // Resume after this prompt: it is answered from here on, and
                // its bytes stay on the screen forever.
                reported_to = resume_at;
                registry.set_waiting_input(
                    task_id,
                    WaitingPrompt { class, tail: tail.clone() },
                );
                waiting_set = true;
                notice(&class, &tail);
            }
            _ = exit_poll.tick() => {
                if let Some(code) = session.try_wait_exit() {
                    // A finished task is not waiting for input: drop the
                    // marker so the terminal report is what the caller sees.
                    registry.clear_waiting_input(task_id);
                    registry.finish(task_id, Some(code), crate::background_shell::killed_like_code(Some(code)));
                    return;
                }
            }
            _ = &mut sleep, if !unlimited => {
                session.kill();
                tracing::warn!(task_id, timeout_ms, "pty task: timed out");
                registry.update_status(task_id, BackgroundTaskStatus::TimedOut);
                return;
            }
            _ = cancel_token.cancelled() => {
                session.kill();
                tracing::info!(task_id, "pty task: cancelled");
                registry.update_status(task_id, BackgroundTaskStatus::Cancelled);
                return;
            }
        }
    }
}

/// Re-evaluate the screen: if the text that arrived at or after `since`
/// matches a prompt, arm the quiet window (deadline = last output +
/// `prompt_quiet_ms`); otherwise nothing is armed.
///
/// The search starts at `since` — the absolute screen offset just past the
/// last reported prompt (see [`crate::term_session::ScreenBuffer::read_since`])
/// — so an already answered prompt, whose bytes stay on the screen, cannot be
/// reported a second time when the answer's own output lands.
fn evaluate_tail(
    screen: &crate::term_session::ScreenBuffer,
    prompt_quiet_ms: u64,
    since: usize,
) -> Option<(PromptClass, String, Instant, usize)> {
    let (window, _, end) = screen.read_since(since, TAIL_CHARS);
    if window.is_empty() {
        return None;
    }
    let hit = match_live_prompt(&window, end)?;
    // The waiting block echoes the screen tail, not just the new window: the
    // model needs the surrounding context to answer.
    let tail = strip_ansi(&screen.read_tail(TAIL_CHARS));
    let deadline = screen.last_write() + Duration::from_millis(prompt_quiet_ms);
    Some((hit.class, tail, deadline, hit.resume_at))
}

#[cfg(test)]
#[path = "pty_task_tests.rs"]
mod tests;

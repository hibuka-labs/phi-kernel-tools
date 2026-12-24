//! Tests for [`super`] — LocalPty lifecycle: open/read, input delivery,
//! resize/close, and the screen buffer's bounding.

use super::*;

async fn wait_for_exit(pty: &Arc<LocalPty>) -> Option<i32> {
    for _ in 0..100 {
        if let Some(code) = pty.try_wait_exit() {
            return Some(code);
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    None
}

/// protects: the PTY lifecycle — `open` runs the command, the screen tail
///   shows its output, and the exit code is reaped.
/// fails_when: output never lands on the screen or the exit code is lost.
/// no_claim: prompt detection (the supervisor's job).
#[tokio::test]
async fn open_read_screen_and_exit_code() {
    let pty = LocalPty::open("printf 'hello-pty'", None, 80, 24).unwrap();
    let mut got = String::new();
    for _ in 0..100 {
        got = pty.read_screen(4096).await;
        if got.contains("hello-pty") {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert!(
        got.contains("hello-pty"),
        "screen never showed output: {got:?}"
    );
    let code = wait_for_exit(&pty).await;
    assert_eq!(code, Some(0), "fixture must exit cleanly");
}

/// protects: input delivery — text plus a named key press reach the child's
///   stdin through the PTY line discipline.
/// fails_when: the bytes are dropped, mangled, or the key map sends wrong bytes.
/// no_claim: what the child does with the input beyond echoing it back.
#[tokio::test]
async fn send_text_and_key_reach_the_child() {
    let pty = LocalPty::open("read line; echo got:$line", None, 80, 24).unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    pty.send_text("ping").await.unwrap();
    pty.send_key("enter").await.unwrap();
    let mut got = String::new();
    for _ in 0..100 {
        got = pty.read_screen(4096).await;
        if got.contains("got:ping") {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert!(
        got.contains("got:ping"),
        "child never echoed the line: {got:?}"
    );
    assert_eq!(wait_for_exit(&pty).await, Some(0));
}

/// protects: resize and close — the size change reaches the kernel and close
///   kills the child's tree (a sleeping fixture must not outlive close).
/// fails_when: close leaks the process or resize errors on a live session.
/// no_claim: downstream apps reacting to SIGWINCH.
#[tokio::test]
async fn resize_and_close_kill_the_tree() {
    let pty = LocalPty::open("sleep 30", None, 80, 24).unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    pty.resize(100, 40).await.unwrap();
    assert!(
        pty.try_wait_exit().is_none(),
        "fixture must still be running"
    );
    pty.close().await.unwrap();
    let code = wait_for_exit(&pty).await;
    assert!(code.is_some(), "close must kill the child, not leak it");
}

/// protects: the screen buffer keeps a bounded tail and never slices a
///   multibyte character in half (the CJK underflow lesson).
/// fails_when: the buffer grows past the cap or read_tail cuts mid-character.
/// no_claim: exact byte counts of the retained tail beyond the cap.
#[test]
fn screen_tail_bounds_cjk_safely() {
    let buf = ScreenBuffer::new();
    for _ in 0..2000 {
        buf.push_chunk("日本語のテキスト");
    }
    // Last 10 chars of the repeated 8-char pattern: "スト" of the previous
    // repetition, then a full "日本語のテキスト".
    assert_eq!(buf.read_tail(10), "スト日本語のテキスト");
    // Byte cap holds, and whatever survives starts at a char boundary
    // (read_tail returns well-formed UTF-8 by construction).
    let whole = buf.read_tail(usize::MAX);
    assert!(
        whole.len() <= SCREEN_TAIL_LIMIT,
        "tail grew to {}",
        whole.len()
    );
    assert!(
        whole.len() > SCREEN_TAIL_LIMIT / 2,
        "cap should retain a full tail"
    );
}

/// protects: the screen buffer's absolute offsets — a watcher resumes after
///   the offset it last reported, and old offsets stay absolute across front
///   trims.
/// fails_when: `read_since` returns text from before the cursor, reports
///   offsets that do not line up with the returned text, or panics on a
///   cursor the buffer has already trimmed away.
/// no_claim: the prompt matcher itself (interaction tests).
#[test]
fn screen_offsets_track_absolute_positions() {
    let buf = ScreenBuffer::new();
    let prompt = "Continue? [Y/n] ";
    buf.push_chunk(prompt);
    let (text, start, end) = buf.read_since(0, 300);
    assert_eq!(text, prompt);
    assert_eq!(start, 0);
    assert_eq!(end, prompt.len());

    // After reporting at `end`, only new output is visible.
    buf.push_chunk("y\r\ngot:y");
    let (text, start, end2) = buf.read_since(end, 300);
    assert_eq!(text, "y\r\ngot:y");
    assert_eq!(start, end);
    assert_eq!(end2, end + "y\r\ngot:y".len());
    // The old prompt is not in the new window.
    assert!(!text.contains("Continue?"));

    // Offsets stay absolute across front trims; a cursor older than the
    // retained buffer clamps to the retained front.
    let big = "x".repeat(SCREEN_TAIL_LIMIT + 100);
    buf.push_chunk(&big);
    let (all, start, end) = buf.read_since(0, usize::MAX);
    assert!(
        all.len() <= SCREEN_TAIL_LIMIT,
        "window grew to {}",
        all.len()
    );
    assert!(start > 0, "front must have been trimmed");
    assert_eq!(start + all.len(), end);

    // A window cut to max_chars reports where its first byte really is.
    let (cut, cut_start, cut_end) = buf.read_since(0, 10);
    assert_eq!(cut_start + cut.len(), cut_end);
    assert_eq!(cut_end, end);
    assert_eq!(cut, all[all.len() - cut.len()..]);
}

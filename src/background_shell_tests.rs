use super::*;
use std::time::{Duration, Instant};

/// Helper: build a registry + cancel token.
fn setup(max_tasks: usize) -> (Arc<BackgroundTaskRegistry>, CancellationToken) {
    let reg = BackgroundTaskRegistry::new(max_tasks);
    let token = CancellationToken::new();
    (reg, token)
}

// ── register ──

#[test]
fn register_returns_bg_id() {
    let (reg, token) = setup(4);
    let id = reg.register("echo hi", None, token, None, 0).unwrap();
    assert!(id.starts_with("bg_"), "id should start with bg_: {id}");
    assert_eq!(id.len(), 11, "bg_ + 8 hex chars = 11");
}

#[test]
fn register_records_command_and_dir() {
    let (reg, token) = setup(4);
    let id = reg
        .register("ls -la", Some("/tmp"), token, None, 120_000)
        .unwrap();
    let snap = reg.snapshot(&id).unwrap();
    assert_eq!(snap.command, "ls -la");
    assert_eq!(snap.working_dir.as_deref(), Some("/tmp"));
    assert_eq!(snap.timeout_ms, 120_000, "timeout fuse must be recorded");
    assert_eq!(snap.status, BackgroundTaskStatus::Running);
}

#[test]
fn register_records_indefinite_daemon_as_zero_timeout() {
    // timeout_ms == 0 is the daemon marker ("start and leave alone") —
    // the UI classifies on it, so it must survive registration verbatim.
    let (reg, token) = setup(4);
    let id = reg
        .register("mvn spring-boot:run", None, token, None, 0)
        .unwrap();
    let snap = reg.snapshot(&id).unwrap();
    assert_eq!(snap.timeout_ms, 0, "0 = indefinite, never reinterpreted");
}

#[test]
fn register_respects_max_tasks() {
    let (reg, _token) = setup(2);
    let t1 = CancellationToken::new();
    let t2 = CancellationToken::new();
    let t3 = CancellationToken::new();
    reg.register("cmd1", None, t1, None, 0).unwrap();
    reg.register("cmd2", None, t2, None, 0).unwrap();
    let err = reg.register("cmd3", None, t3, None, 0).unwrap_err();
    assert!(err.contains("too many"));
}

#[test]
fn register_allows_new_after_terminal() {
    let (reg, _) = setup(2);
    let t1 = CancellationToken::new();
    let t2 = CancellationToken::new();
    let t3 = CancellationToken::new();
    let id1 = reg.register("cmd1", None, t1, None, 0).unwrap();
    reg.register("cmd2", None, t2, None, 0).unwrap();
    reg.finish(&id1, Some(0), false);
    reg.register("cmd3", None, t3, None, 0).unwrap();
}

// ── finish / update_status ──

#[test]
fn finish_sets_done_and_exit_code() {
    let (reg, token) = setup(4);
    let id = reg.register("cmd", None, token, None, 0).unwrap();
    reg.finish(&id, Some(42), false);
    let snap = reg.snapshot(&id).unwrap();
    assert_eq!(snap.status, BackgroundTaskStatus::Done);
    assert_eq!(snap.exit_code, Some(42));
    assert!(snap.finished_at.is_some());
}

#[test]
fn terminal_state_protection() {
    let (reg, token) = setup(4);
    let id = reg.register("cmd", None, token, None, 0).unwrap();
    reg.finish(&id, Some(0), false);
    // Try to update to Error — should be ignored.
    reg.set_error(&id, "boom".into());
    let snap = reg.snapshot(&id).unwrap();
    assert_eq!(snap.status, BackgroundTaskStatus::Done);
}

// ── snapshot_all / GC ──

#[test]
fn gc_sweeps_by_consume_then_fallback_ttl() {
    let (reg, token) = setup(4);
    let id = reg.register("cmd", None, token, None, 0).unwrap();
    reg.finish(&id, Some(0), false);

    // Pure read keeps it; long TTL keeps it; consumed → swept next gc().
    assert_eq!(reg.snapshot_all().len(), 1);
    reg.gc(Duration::from_secs(1800));
    assert_eq!(reg.snapshot_all().len(), 1);
    assert!(reg.mark_consumed(&id));
    reg.gc(Duration::from_secs(1800));
    assert_eq!(reg.snapshot_all().len(), 0);
}

// ── wake tail formatting ──

#[test]
fn tail_utf8_is_capped_and_never_splits_a_code_point() {
    // 4-byte emoji straddling the byte cut must not panic or mojibake.
    let s = "日本語テキスト🚀🚀🚀🚀";
    let t = tail_utf8(s, 7);
    assert!(t.len() <= 7);
    assert!(s.ends_with(t), "tail is a suffix");
    assert!(!t.is_empty());

    assert_eq!(tail_utf8("hello", 100), "hello");
    assert_eq!(tail_utf8("hello", 0), "");
    assert_eq!(tail_utf8("", 10), "");

    // Hard cap case: byte length exceeds the cap but result stays valid.
    let big = "あ".repeat(100);
    let t = tail_utf8(&big, 10);
    assert!(t.len() <= 10);
    assert!(t.len() >= 9, "clamped to the boundary right after the cut");
}

#[test]
fn output_tail_merges_stdout_and_stderr_with_cap() {
    let snap = BackgroundTaskSnapshot {
        id: "bg_x".into(),
        command: "cmd".into(),
        working_dir: None,
        timeout_ms: 0,
        status: BackgroundTaskStatus::Done,
        started_at: Instant::now(),
        finished_at: Some(Instant::now()),
        stdout: "line1\nline2\n".into(),
        stderr: "boom\n".into(),
        exit_code: Some(0),
        consumed: false,
        pty: false,
        waiting_input: None,
        stopped_by_agent: false,
        stopped_by: None,
        output_spill: None,
    };
    let tail = snap.output_tail(1024);
    assert!(tail.contains("line1"), "stdout kept: {tail}");
    assert!(tail.contains("[stderr]"), "stderr section marked");
    assert!(tail.contains("boom"), "stderr kept");

    let capped = snap.output_tail(6);
    assert!(capped.len() <= 6, "cap enforced: {:?}", capped);
}

/// Multibyte-heavy payloads must not underflow (the old `char_count - TAIL_LIMIT`
/// underflowed usize when bytes >32K but chars <24K: debug panic / release
/// silently dropped the tail).
#[test]
fn bound_buffer_multibyte_heavy_does_not_underflow() {
    // 40 CJK chars per line = 120 bytes / 40 chars; 1000 lines = 120KB bytes / 40K chars.
    // A char count > 32K would also trigger bounding — so squeeze down to the
    // critical mix where chars stay < 24K: 200 lines = 24KB bytes (not over the
    // limit), use mixed line lengths so bytes cross the limit while chars don't.
    let line = "あ".repeat(40); // 40 chars, 120 bytes
    let mut buf = String::new();
    for _ in 0..300 {
        buf.push_str(&line);
        buf.push('\n');
    } // ≈36KB bytes, ≈12.3K chars: the old impl panicked / dropped the tail here
    let total_chars = buf.chars().count();
    assert!(buf.len() > 32 * 1024, "byte guard must fire");
    assert!(total_chars < 24 * 1024, "char count below old TAIL_LIMIT");

    ShellTaskEntry::bound_buffer(&mut buf);

    assert!(buf.len() < 40 * 1024, "bounded: {} bytes", buf.len());
    assert!(buf.contains("...[truncated]..."), "marker present");
    assert!(buf.ends_with(&(line.clone() + "\n")), "tail kept");
    assert!(buf.starts_with(&line), "head kept");
}

#[test]
fn bound_buffer_ascii_keeps_head_and_tail() {
    let line = "abcdefghij\n".to_string(); // 11 bytes
    let mut buf = line.repeat(5000); // 55KB
    ShellTaskEntry::bound_buffer(&mut buf);
    assert!(buf.len() <= 8 * 1024 + 24 * 1024 + 32, "bounded");
    assert!(buf.starts_with("abcdefghij"), "head kept");
    assert!(buf.contains("...[truncated]..."), "marker present");
    assert!(buf.ends_with("abcdefghij\n"), "tail kept");
}

// ── Kill attribution (three-condition rule) ──────────────────────────

fn running_task(reg: &BackgroundTaskRegistry, token: CancellationToken, cmd: &str) -> String {
    reg.register(cmd, None, token, None, 0).unwrap()
}

#[test]
fn kill_command_witnesses_matching_running_tasks_only() {
    let (reg, token) = setup(8);
    let server = running_task(&reg, token.clone(), "mvn -o spring-boot:run");
    let tests = running_task(&reg, token.clone(), "mvn -o test");
    let done = running_task(&reg, token.clone(), "sleep 1");
    reg.finish(&done, Some(0), false);

    let hits = reg.note_kill_command("pkill -f spring-boot:run");
    let hit_ids: Vec<&str> = hits.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(
        hit_ids,
        vec![server.as_str()],
        "only the pattern match: {hits:?}"
    );
    assert!(
        !hit_ids.contains(&tests.as_str()),
        "mvn test must not be witnessed"
    );
}

#[test]
fn kill_command_without_targets_witnesses_nothing() {
    let (reg, token) = setup(8);
    let _task = running_task(&reg, token.clone(), "mvn -o spring-boot:run");
    // `echo pkill` is not a kill-class command (first-word check).
    let hits = reg.note_kill_command("echo pkill done");
    assert!(hits.is_empty(), "echo must not witness: {hits:?}");
}

#[test]
fn witness_plus_window_plus_killed_like_attributes() {
    let (reg, token) = setup(8);
    let id = running_task(&reg, token.clone(), "mvn -o spring-boot:run");
    reg.note_kill_command("pkill -f spring-boot:run");
    reg.finish(&id, None, true); // signal stop

    let snap = reg.snapshot(&id).unwrap();
    assert!(snap.stopped_by_agent, "three conditions hold");
    assert_eq!(snap.stopped_by.as_deref(), Some("pkill -f spring-boot:run"));
}

#[test]
fn natural_exit_near_a_kill_still_wakes() {
    // The report-saver probe: `mvn test` exiting 0 beside a pkill must NOT be
    // attributed — its results owe a wake.
    let (reg, token) = setup(8);
    let id = running_task(&reg, token.clone(), "mvn -o test");
    reg.note_kill_command("pkill -f spring-boot:run"); // no pattern match → no witness
    reg.finish(&id, Some(0), false);

    let snap = reg.snapshot(&id).unwrap();
    assert!(
        !snap.stopped_by_agent,
        "clean exit must never be attributed"
    );
}

#[test]
fn clean_exit_with_witness_still_wakes() {
    // Witness alone is not enough: shape gate 3 must hold.
    let (reg, token) = setup(8);
    let id = running_task(&reg, token.clone(), "mvn -o spring-boot:run");
    reg.note_kill_command("pkill -f spring-boot:run");
    reg.finish(&id, Some(0), false); // clean exit despite the witness

    let snap = reg.snapshot(&id).unwrap();
    assert!(!snap.stopped_by_agent, "exit 0 is not a kill");
}

#[test]
fn signal_stop_without_witness_still_wakes() {
    // OOM/external kill with no kill-class command → report normally.
    let (reg, token) = setup(8);
    let id = running_task(&reg, token.clone(), "mvn -o spring-boot:run");
    reg.finish(&id, None, true);

    let snap = reg.snapshot(&id).unwrap();
    assert!(!snap.stopped_by_agent, "no witness → no attribution");
}

#[test]
fn stale_witness_expires() {
    // Window gate, the real negative: a kill command from long ago cannot
    // claim a later death (fabricated timestamps — waiting out the 60s
    // window in-process would make this a sleep test).
    let at = Instant::now();
    assert!(
        witness_window_holds(at, at),
        "death at the kill instant is in"
    );
    assert!(
        witness_window_holds(at + Duration::from_millis(100), at),
        "100ms later is in"
    );
    assert!(
        !witness_window_holds(at + KILL_ATTRIB_WINDOW + Duration::from_millis(1), at),
        "past the window is out"
    );
    assert!(
        !witness_window_holds(at, at + Duration::from_secs(1)),
        "a witness later than the death cannot claim it"
    );
}

#[test]
fn crash_signals_are_not_kill_like() {
    use std::process::Command;
    // SIGSEGV-style death must never look like a deliberate stop: 128+11=139.
    assert!(
        !killed_like_code(Some(139)),
        "segv exit code must not be kill-like"
    );
    assert!(
        !killed_like_code(Some(134)),
        "abort exit code must not be kill-like"
    );
    assert!(
        !killed_like_code(Some(0)),
        "clean exit must not be kill-like"
    );
    assert!(
        !killed_like_code(Some(1)),
        "failure exit must not be kill-like"
    );
    assert!(
        killed_like_code(None),
        "signal death (code None) is kill-like"
    );
    assert!(killed_like_code(Some(143)), "128+SIGTERM is kill-like");
    assert!(killed_like_code(Some(137)), "128+SIGKILL is kill-like");

    // Real process killed by SIGTERM → kill-like; exited 1 → not.
    #[cfg(unix)]
    {
        let killed = Command::new("sh")
            .arg("-c")
            .arg("kill -TERM $$")
            .status()
            .unwrap();
        assert!(killed_like_status(&killed), "SIGTERM must be kill-like");
        let failed = Command::new("sh").arg("-c").arg("exit 1").status().unwrap();
        assert!(!killed_like_status(&failed), "exit 1 must not be kill-like");
    }
}

#[test]
fn kill_class_detection_checks_segment_leaders() {
    assert!(is_kill_class_command("pkill -f foo"));
    assert!(is_kill_class_command("cd /x && pkill -f foo"));
    assert!(is_kill_class_command("kill 12345"));
    assert!(is_kill_class_command("sudo /usr/bin/killall java"));
    assert!(!is_kill_class_command("echo pkill"));
    assert!(!is_kill_class_command("grep kill log.txt"));
    assert!(!is_kill_class_command("mvn -o spring-boot:run"));
}

#[test]
fn kill_candidates_match_pattern_and_pid() {
    let running = vec![
        (
            "bg_a".to_string(),
            "mvn -o spring-boot:run".to_string(),
            Some(111),
        ),
        ("bg_b".to_string(), "mvn -o test".to_string(), Some(222)),
        (
            "bg_c".to_string(),
            "java -jar app.jar".to_string(),
            Some(333),
        ),
    ];
    let by_pattern = kill_candidates("pkill -f spring-boot:run", &running);
    assert_eq!(by_pattern.len(), 1);
    assert_eq!(by_pattern[0].0, "bg_a");

    let by_pid = kill_candidates("kill 222", &running);
    assert_eq!(by_pid.len(), 1);
    assert_eq!(by_pid[0].0, "bg_b");

    let none = kill_candidates("pkill -f nothing-matches", &running);
    assert!(none.is_empty(), "no target match → no candidate");
}

#[test]
fn kill_by_pid_witnesses_via_registry_pgid() {
    // Locks the note_kill_command plumbing: the pgid must come from the
    // registry slots (a None there silently disabled pid attribution).
    let (reg, token) = setup(8);
    let id = reg
        .register("java -jar app.jar", None, token, Some(4242), 0)
        .unwrap();
    let hits = reg.note_kill_command("kill 4242");
    assert_eq!(hits.len(), 1, "pid hit must witness: {hits:?}");
    assert_eq!(hits[0].0, id);

    reg.finish(&id, None, true);
    assert!(reg.snapshot(&id).unwrap().stopped_by_agent, "attributed");
}

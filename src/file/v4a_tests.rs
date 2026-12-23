//! Tests for [`super`] — V4A parse/apply contract (split out of `v4a.rs` to
//! keep every source file under the 1000-line rule; `#[path]` keeps
//! private-item access).

use super::*;

fn apply_with(files: &[(&str, &str)], ops: &[Op]) -> Result<Vec<Outcome>, String> {
    apply(ops, |path| {
        files
            .iter()
            .find(|(name, _)| *name == path)
            .map(|(_, content)| (*content).to_string())
            .ok_or_else(|| format!("Cannot read file: {path}"))
    })
}

fn write_of(outcomes: &[Outcome], path: &str) -> Option<String> {
    outcomes.iter().find_map(|o| match o {
        Outcome::Write { path: p, content } if p == path => Some(content.clone()),
        _ => None,
    })
}

#[test]
fn parse_update_add_delete_move() {
    let p = "*** Begin Patch\n\
             *** Update File: a.txt\n\
             @@ hello @@\n\
             - old\n\
             + new\n\
             *** Add File: b.txt\n\
             +line\n\
             *** Delete File: c.txt\n\
             *** Move File: d.txt -> e.txt\n\
             *** End Patch\n";
    let ops = parse(p).unwrap();
    assert_eq!(ops.len(), 4);
    assert_eq!(ops[0].kind, OpKind::Update);
    assert_eq!(ops[0].path, "a.txt");
    assert_eq!(ops[0].hunks[0].hint.as_deref(), Some("hello"));
    assert_eq!(
        ops[0].hunks[0].lines,
        vec![
            HunkLine {
                prefix: '-',
                content: " old".into()
            },
            HunkLine {
                prefix: '+',
                content: " new".into()
            },
        ]
    );
    assert_eq!(ops[1].kind, OpKind::Add);
    assert_eq!(ops[1].hunks[0].lines[0].content, "line");
    assert_eq!(ops[2].kind, OpKind::Delete);
    assert_eq!(ops[3].kind, OpKind::Move);
    assert_eq!(ops[3].path, "d.txt");
    assert_eq!(ops[3].new_path.as_deref(), Some("e.txt"));
}

#[test]
fn parse_skips_backslash_markers_and_implicit_context() {
    let p = "*** Begin Patch\n\
             *** Update File: a.txt\n\
             @@\n\
             -line2\n\
             +LINE2\n\
             \\ No newline at end of file\n\
             implicit context\n\
             *** End Patch\n";
    let ops = parse(p).unwrap();
    let lines = &ops[0].hunks[0].lines;
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0].prefix, '-');
    assert_eq!(lines[1].prefix, '+');
    assert_eq!(lines[2].prefix, ' ');
    assert_eq!(lines[2].content, "implicit context");
}

#[test]
fn update_single_hunk() {
    let ops = parse(
        "*** Begin Patch\n\
         *** Update File: a.txt\n\
         @@ beta @@\n\
         alpha\n\
         -beta\n\
         +BETA\n\
         gamma\n\
         *** End Patch\n",
    )
    .unwrap();
    let outcomes = apply_with(&[("a.txt", "alpha\nbeta\ngamma\n")], &ops).unwrap();
    assert_eq!(outcomes.len(), 1);
    assert_eq!(
        outcomes[0],
        Outcome::Write {
            path: "a.txt".into(),
            content: "alpha\nBETA\ngamma\n".into()
        }
    );
}

#[test]
fn update_multiple_hunks_same_file() {
    let ops = parse(
        "*** Begin Patch\n\
         *** Update File: a.txt\n\
         @@\n\
         -two\n\
         +TWO\n\
         @@\n\
         -four\n\
         +FOUR\n\
         *** End Patch\n",
    )
    .unwrap();
    let outcomes = apply_with(&[("a.txt", "one\ntwo\nthree\nfour\nfive\n")], &ops).unwrap();
    assert_eq!(
        write_of(&outcomes, "a.txt").as_deref(),
        Some("one\nTWO\nthree\nFOUR\nfive\n")
    );
}

#[test]
fn multiple_hunks_match_against_original_content() {
    // Hunk 1 turns the sole `a` into `b`; hunk 2 must still find the
    // original single `b` even though the result now has two `b` lines.
    let ops = parse(
        "*** Begin Patch\n\
         *** Update File: a.txt\n\
         @@\n\
         -a\n\
         +b\n\
         @@\n\
         -b\n\
         +B\n\
         *** End Patch\n",
    )
    .unwrap();
    let outcomes = apply_with(&[("a.txt", "a\nb\nc\n")], &ops).unwrap();
    assert_eq!(write_of(&outcomes, "a.txt").as_deref(), Some("b\nB\nc\n"));
}

#[test]
fn multiple_hunks_overlapping_fail() {
    let ops = parse(
        "*** Begin Patch\n\
         *** Update File: a.txt\n\
         @@\n\
         x\n\
         -y\n\
         +Y\n\
         @@\n\
         -y\n\
         +Z\n\
         *** End Patch\n",
    )
    .unwrap();
    let err = apply_with(&[("a.txt", "x\ny\n")], &ops).unwrap_err();
    assert!(err.contains("overlap"), "{err}");
    assert!(err.contains("a.txt"), "{err}");
}

#[test]
fn add_file_returns_write() {
    let ops = parse(
        "*** Begin Patch\n\
         *** Add File: notes/new.txt\n\
         +abc\n\
         +def\n\
         *** End Patch\n",
    )
    .unwrap();
    let outcomes = apply_with(&[], &ops).unwrap();
    assert_eq!(
        outcomes,
        vec![Outcome::Write {
            path: "notes/new.txt".into(),
            content: "abc\ndef\n".into()
        }]
    );
}

#[test]
fn delete_file_returns_delete() {
    let ops = parse("*** Begin Patch\n*** Delete File: old.txt\n*** End Patch\n").unwrap();
    let outcomes = apply_with(&[], &ops).unwrap();
    assert_eq!(
        outcomes,
        vec![Outcome::Delete {
            path: "old.txt".into()
        }]
    );
}

#[test]
fn move_file_returns_move() {
    let ops = parse(
        "*** Begin Patch\n\
         *** Move File: old.txt -> new.txt\n\
         *** End Patch\n",
    )
    .unwrap();
    let outcomes = apply_with(&[], &ops).unwrap();
    assert_eq!(
        outcomes,
        vec![Outcome::Move {
            from: "old.txt".into(),
            to: "new.txt".into()
        }]
    );
}

#[test]
fn update_with_move_emits_move_then_write() {
    let ops = parse(
        "*** Begin Patch\n\
         *** Update File: old.txt\n\
         *** Move to: new.txt\n\
         @@\n\
         -hello\n\
         +world\n\
         *** End Patch\n",
    )
    .unwrap();
    assert_eq!(ops.len(), 1);
    assert_eq!(ops[0].kind, OpKind::Update);
    assert_eq!(ops[0].new_path.as_deref(), Some("new.txt"));
    let outcomes = apply_with(&[("old.txt", "hello\n")], &ops).unwrap();
    assert_eq!(
        outcomes,
        vec![
            Outcome::Move {
                from: "old.txt".into(),
                to: "new.txt".into()
            },
            Outcome::Write {
                path: "new.txt".into(),
                content: "world\n".into()
            },
        ]
    );
}

#[test]
fn update_attaches_move_file_line_for_same_source() {
    let ops = parse(
        "*** Begin Patch\n\
         *** Update File: old.txt\n\
         @@\n\
         -hello\n\
         +world\n\
         *** Move File: old.txt -> new.txt\n\
         *** End Patch\n",
    )
    .unwrap();
    assert_eq!(ops.len(), 1);
    assert_eq!(ops[0].kind, OpKind::Update);
    assert_eq!(ops[0].new_path.as_deref(), Some("new.txt"));
    let outcomes = apply_with(&[("old.txt", "hello\n")], &ops).unwrap();
    assert_eq!(
        outcomes,
        vec![
            Outcome::Move {
                from: "old.txt".into(),
                to: "new.txt".into()
            },
            Outcome::Write {
                path: "new.txt".into(),
                content: "world\n".into()
            },
        ]
    );
}

#[test]
fn update_zero_matches_fails_loudly() {
    let ops = parse(
        "*** Begin Patch\n\
         *** Update File: a.txt\n\
         @@\n\
         -missing\n\
         +changed\n\
         *** End Patch\n",
    )
    .unwrap();
    let err = apply_with(&[("a.txt", "hello\n")], &ops).unwrap_err();
    assert!(err.contains("found 0 matches"), "{err}");
    assert!(err.contains("missing"), "{err}");
    assert!(err.contains("expected exactly 1"), "{err}");
}

#[test]
fn update_multiple_matches_fails_loudly() {
    let ops = parse(
        "*** Begin Patch\n\
         *** Update File: a.txt\n\
         @@\n\
         -dup\n\
         +changed\n\
         *** End Patch\n",
    )
    .unwrap();
    let err = apply_with(&[("a.txt", "dup\ndup\n")], &ops).unwrap_err();
    assert!(err.contains("found 2 matches"), "{err}");
    assert!(err.contains("dup"), "{err}");
    assert!(err.contains("expected exactly 1"), "{err}");
}

#[test]
fn update_context_block_must_match_whole_lines_exactly() {
    // Substring matching would accept `foo` inside `foobar`; exact line
    // matching must not.
    let ops = parse(
        "*** Begin Patch\n\
         *** Update File: a.txt\n\
         @@\n\
         -foo\n\
         +bar\n\
         *** End Patch\n",
    )
    .unwrap();
    let err = apply_with(&[("a.txt", "foobar\n")], &ops).unwrap_err();
    assert!(err.contains("found 0 matches"), "{err}");
    assert!(err.contains("foo"), "{err}");
}

#[test]
fn addition_only_hunk_inserts_after_hint_or_appends_eof() {
    let hint_ops = parse(
        "*** Begin Patch\n\
         *** Update File: a.txt\n\
         @@ body @@\n\
         + inserted\n\
         *** End Patch\n",
    )
    .unwrap();
    let outcomes = apply_with(&[("a.txt", "head\nbody\ntail\n")], &hint_ops).unwrap();
    assert_eq!(
        write_of(&outcomes, "a.txt").as_deref(),
        Some("head\nbody\n inserted\ntail\n")
    );

    let eof_ops = parse(
        "*** Begin Patch\n\
         *** Update File: b.txt\n\
         @@\n\
         +tail\n\
         *** End Patch\n",
    )
    .unwrap();
    let outcomes = apply_with(&[("b.txt", "head")], &eof_ops).unwrap();
    assert_eq!(
        write_of(&outcomes, "b.txt").as_deref(),
        Some("head\ntail\n")
    );
}

#[test]
fn addition_only_ambiguous_hint_fails() {
    let ops = parse(
        "*** Begin Patch\n\
         *** Update File: a.txt\n\
         @@ x @@\n\
         +new\n\
         *** End Patch\n",
    )
    .unwrap();
    let err = apply_with(&[("a.txt", "x1\nx2\n")], &ops).unwrap_err();
    assert!(err.contains("found 2 matches"), "{err}");
    assert!(err.contains("x"), "{err}");
}

#[test]
fn crlf_is_preserved_and_lf_is_used_for_new_lines() {
    let ops = parse(
        "*** Begin Patch\r\n\
         *** Update File: a.txt\r\n\
         @@\r\n\
         -b\r\n\
         +B\r\n\
         *** End Patch\r\n",
    )
    .unwrap();
    let outcomes = apply_with(&[("a.txt", "a\r\nb\r\nc\r\n")], &ops).unwrap();
    assert_eq!(
        write_of(&outcomes, "a.txt").as_deref(),
        Some("a\r\nB\r\nc\r\n")
    );
}

#[test]
fn missing_final_newline_is_preserved() {
    let ops = parse(
        "*** Begin Patch\n\
         *** Update File: a.txt\n\
         @@\n\
         -b\n\
         +B\n\
         *** End Patch\n",
    )
    .unwrap();
    let outcomes = apply_with(&[("a.txt", "a\nb")], &ops).unwrap();
    assert_eq!(write_of(&outcomes, "a.txt").as_deref(), Some("a\nB"));
}

#[test]
fn parse_rejects_bad_operations() {
    let err = parse("*** Begin Patch\n*** Update File: a.txt\n*** End Patch\n").unwrap_err();
    assert!(err.contains("no hunks found"), "{err}");

    let err = parse("*** Begin Patch\n*** Move File: a.txt\n*** End Patch\n").unwrap_err();
    assert!(err.contains("missing destination path"), "{err}");

    let err = parse("*** Begin Patch\n*** Move to: b.txt\n*** End Patch\n").unwrap_err();
    assert!(err.contains("only valid after"), "{err}");
}

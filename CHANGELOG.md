# Changelog

All notable changes to `phi-kernel-tools` are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.18.0] - 2026-12-26

### Added

- **A file replace reports its old and new contents.** The UI-only detail
  channel (never sent to the LLM) carries both documents — guarded at 256 KB
  per side — so the UI can swap its snippet diff for a real file diff: grey
  context rows and true old/new line numbers. `edit_lines` stays for
  snippet-path consumers, and overwrites keep the write-mode contract.

### Changed

- **Breaking (dependency):** `agent-works` requirement bumped from 0.17.2 to
  0.18.0, so the guard's graceful-stop turn and its final-warning turn are
  visible to this crate.

## [0.17.2] - 2026-12-13

### Added
- `write_handoff` handoff pipeline + `[ref:…]` anchor grammar
- `extract_result_digest`: bounded excerpts of the outgoing window's results
- `extract_artifact_index_liveness` (dead-pointer drop)

### Fixed
- Kill attribution for background-task stops


## [0.17.1] - 2026-12-04

### Added
- **The spawn tool takes an isolation request.** `isolation` is a workspace
  grant: `none` keeps the shared workspace root exactly as it was, and
  `worktree` gives the child its own detached git checkout — its tools rebase
  onto it, and its changes apply back at the root when it finishes.

  A grant that cannot be made FAILS LOUD rather than silently sharing the
  tree: a silent fallback would fake the isolation the parent asked for. The
  child's working directory in the system prompt is the granted one, so the
  path discipline is literally true for a worktree child, and the spawn echo
  says the child is isolated and that its changes come back as a patch.

### Fixed
- **The spawn receipt notes the rename when the task name was taken.** A child
  whose requested name was already live is auto-renamed; the receipt says so
  instead of leaving the parent to wonder which name it got.

### Changed
- **Dependency requirements bumped.** `agent-base` 0.16.1 → 0.16.2 and
  `agent-works` 0.17.0 → 0.17.1 — one version of each family crate in the
  graph. The new `agent-works` carries the per-kind child tool whitelist and
  the worktree isolation this crate's `isolation` request rides on.

## [0.17.0] - 2026-11-27

### Changed
- **`agent-works` requirement bumped from 0.16.1 to 0.17.0** — one version of
  each family crate in the graph. The new `agent-works` carries the memory
  write-path limits; nothing in this crate's surface changes.

### Fixed
- **The shell tool no longer teaches two opposite things about `cat`.** The
  tool description told the model to avoid `cat`/`head`/`tail`, while the
  command-argument doc taught `cat large files with | tail -n 30` — the model
  received both. The argument doc now only teaches line limiting, and the
  parameter semantics the description already carried are no longer repeated
  in the schema.

## [0.16.1] - 2026-11-22

### Fixed
- **`list_files` reports its own header correctly.** The test pinned the
  exact count text including the closing parenthesis, but the header
  carries an extra hint after it (directory entries are marked
  `(directory)`), so the assertion failed against a correct implementation.
  The assertion now matches the count itself.

- **Tool output shows one path shape on every platform.** A Windows run
  rendered `src\main.rs` in `list_files` and `notes\a.md` in the notes
  listing, while a Unix run rendered `src/main.rs` and `notes/a.md`. A
  model that learned the separator on one platform read the other wrong.
  Paths the model sees are now rendered with `/` everywhere; the path used
  to touch the filesystem is untouched.

- **A PTY task on Windows no longer hangs before it prints.** Windows
  ConPTY forwards the application's cursor-position query (`ESC[6n`) to the
  host and waits for the reply on the child's stdin; a raw pipe never
  answers it, so the child blocked and the screen stayed empty. The PTY
  reader now answers the query itself, so a Windows PTY task runs.

- **The timeout test that counts on a POSIX signal is Unix-only.** The
  liveness probe is `kill -0 <pid>`; Windows has no signal 0, so the test
  is now scoped to Unix instead of failing there.

- **An absolute path is resolved the same way on every platform.** The
  test hardcoded `/etc/hosts`, which is not an absolute path on Windows
  (it has no drive prefix), so the resolution took a different branch
  there. The test now builds an absolute path from the temp directory.

### Changed
- **Tests run on every release platform.** CI builds and runs the test
  suite on Linux, macOS and Windows instead of Linux alone. A new
  `platform-gate` job rejects hand-rolled `HOME` / `USERPROFILE`
  environment lookups; home resolution goes through `dirs::home_dir()`.

## [0.16.0] - 2026-11-20

### Changed
- **Breaking (dependency):** `agent-base` requirement bumped from 0.15.0 to
  0.16.0 and `agent-works` from 0.15.0 to 0.16.0, keeping the framework on a
  single version of each crate. No functional changes in phi-kernel-tools
  itself.

### License
- **Dual-licensed as MIT OR Apache-2.0.**

## [0.15.0] - 2026-11-16

### Added
- **The sub-agent is briefed like a peer.** `spawn_agent` now carries the
  case *against* delegating — what the parent already knows, what the
  child would have to rediscover — and briefs the child with the same
  care. A sub-agent that is handed a task without the reasoning behind it
  re-derives what the parent already settled.

- **`send_message` says when not to send.** The tool's guidance names the
  cases where a message adds nothing: the child is still working, the
  answer is already in the transcript, or the parent is asking itself.

### Fixed
- **Cancelling a shell kills the whole process tree on Windows.** A
  cancelled command left its children running — the Windows equivalent of
  the shell hanging on to a background job.

- **The pty end-to-end test is behind the shell feature.** The test used
  to run in configurations that do not have a pty, and failed there for
  reasons that had nothing to do with the code under test.

### Changed
- **Breaking (dependency):** `agent-base` requirement bumped from 0.14.0
  to 0.15.0 and `agent-works` from 0.14.0 to 0.15.0, keeping the family on
  a single version of each crate alongside phi-agent 0.23.0.

## [0.14.0] - 2026-11-14

### Added
- **The terminal stops being a black box.** A PTY-backed task registry
  (`pty_task`), a term session that owns a real pty (`term_session`), and an
  interactive-prompt detector (`interaction/`) that turns "the command is
  stuck on a Y/N prompt" into something the model can *see* — the detector is
  a pure, policy-free matcher over output tails that reports the prompt's
  shape (password / ssh host key / pager / confirm / menu / press-enter) and
  never decides what to send.
- **`task_input` — send an answer to a running task.** The model reads the
  screen, decides what to answer, and sends it here. Three policy tiers
  govern the send: `Auto` (deterministic safe answer, straight through),
  `Cache` (first send per action key asks once, later sends go direct), and
  `Stop` (the hard boundary — password, 2FA, ssh host key, unknown patterns:
  **zero bytes leave the tool** and it returns `[needs user]`). The consent
  channel is `agent_base`'s `InteractionChannel` seam; with no channel
  mounted, a cache-tier send fails closed rather than answering for the user.
- **`local_shell` reports a blocked prompt instead of hanging.** A shell
  command that waits on input now surfaces the prompt as a notice the model
  can act on.

### Changed
- **Breaking (dependency):** `agent-base` requirement bumped from 0.13.0 to
  0.14.0 and `agent-works` from 0.13.0 to 0.14.0, keeping the framework on a
  single version of each family crate alongside phi-agent 0.22.0.



## [0.13.0] - 2026-11-09

### Added
- **`read_image` — one entry point for a picture the model should look at**,
  whether it lives on disk or behind an http(s) URL. The result is the
  vision channel's native shape: a metadata text line (dimensions, format,
  size) plus the bytes as an image content. Type is sniffed from magic bytes
  (an HTML page claiming to be a PNG is refused), and the URL fetch refuses
  anything that is not a public address.
- **`spill` — oversized output goes to the artifact store** instead of
  ending in a truncation marker; the artifact is fetched back exactly like a
  code-cell artifact.

### Changed
- **Breaking (dependency):** `agent-base` 0.13.0 and `agent-works` 0.13.0
  (the image budget and the artifact store live upstream).
- **`read_file` takes `paths: [...]`** for batched multi-file reads.
- **A session-scoped store can be re-pointed**, so a resumed session writes
  its audit trail into its own tree instead of the bootstrap session's.

### Fixed
- **`list_files` says what it returns** — the per-file sizes are named in the
  tool description.

## [0.11.0] - 2026-10-24

### Added
- **`~` expands to the home directory in the file tools** — `~/…` and bare
  `~` resolve to the home directory (docs and skill files spell paths that
  way; the model was wasting tool calls re-finding `~/.phimint/skills/…`
  by hand). `~user` is deliberately not touched — only the `~` the writer
  meant as "my home" is unambiguous.

### Changed
- Bump `agent-base` to 0.11.0 and `agent-works` to 0.11.1 (per-call timeout
  budget, awaiting-human park).

## [0.10.0] - 2026-10-18

### Added
- **Opt-in path confinement for the file tools** — restrict file reads/writes
  to a configured root.
- **Context rotation keeps the lossless `ChatMessage`** in `MessageRecord`, so
  rotated history can be rebuilt without re-parsing display text.

### Fixed
- Local shell decodes child pipe output lossily: invalid UTF-8 no longer kills
  the capture pipe (the forwarder treated strict line decoding EOF as EPIPE).
- Background shell slices the bounded output buffer at char boundaries — no
  more panic/dropped tail when the cut lands mid-CJK.

## [0.9.1] - 2026-10-07

### Fixed
- `read_item` offsets count characters, not bytes (context rotation)
- Background-task output stays reachable until consumed (#35)

## [0.9.0] - 2026-09-27

### Added
- **Per-call `timeout_ms` on `execute_command`** (`0` = never kill): background
  jobs default to indefinite (daemon-style servers/watchers), foreground keeps
  the tool-level fuse; an explicit `timeout_ms` arms a per-call kill fuse.
  Registry entries and snapshots carry `timeout_ms` so the TUI can tell bounded
  jobs from daemons. Tool description rewritten around the two task shapes.
- **`spawn_agent` `tools` parameter** (ReadOnly / Write / researcher / coder /
  reviewer / tester presets; default read-only) with capability echo (label +
  actually-registered tool set, `degraded` reason when degraded); `list_agents`
  exposes `spawned_tools`.
- Spawn echo marks recycled predecessors ("recycled a finished agent with the
  same path"); `task_output` gains a scope fence plus a teaching not-found error
  for sub-agent ids (reports are pushed, not polled).

### Changed
- Bump `agent-base` to 0.8.0, `agent-works` to 0.9.0.

## [0.8.0] - 2026-09-18

### Added
- **Generic task registry framework**: reusable task lifecycle tracking with
  typed metadata, status derivation, and snapshot support.
- **`force` flag on `close_agent`**: prevents accidental force-kill of
  long-running child agents. Callers must set `force=true` to explicitly
  acknowledge partial-work loss when closing a running agent.

## [0.7.0] - 2026-09-11

### Added
- **Context-rotation tools**: `notes_write`, `notes_read`, `handoff_write` —
  file-backed note and handoff tools for context-rotation workflows.
- Tool descriptions aligned with Codex style conventions.

### Changed
- Tool descriptions refactored for clarity and consistency.

## [0.6.0] - 2026-09-06

### Added
- Push-model multi-agent tool surface with child path discipline.
- `spawn_agent` gains a `task` field with Focus-based prompt expansion; task
  text is capped at 3-5 sentences with a scaffolded report format.
- `list_agents` exposes queued status, running seconds, and a `delivery_note`
  describing how child results will reach the parent; pre-close warnings are
  emitted when children are still pending.
- File tools return `edit_lines` / `write_mode` metadata so TUIs can render
  diffs.

### Fixed
- Spawn task-delivery failures are reported and the orchestration is closed
  cleanly instead of hanging.

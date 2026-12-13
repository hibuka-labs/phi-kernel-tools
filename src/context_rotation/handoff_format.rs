//! The handoff carrier format — one owner for both directions (review F1).
//!
//! `write_handoff` renders this format to `notes/thread_hint.md`; rotation
//! parses the same file back and renders the injected `<handoff>` block
//! (§8). Section names and the `[ref:kind]` marker grammar live ONLY here
//! and in [`super::anchor`]: render and parse must never drift, and the
//! field names are the wire contract with the model.
//!
//! Free text that parses to no fixed section is the explicit degraded path:
//! `None` from [`parse_file`] sends the caller to the mechanical floor.

use agent_base::types::ChatMessage;
use agent_base::{PlanItem, PlanStepStatus, UpdatePlanArgs};

use super::anchor::{Anchor, AnchorCaps, RefKind, last_handoff_call_boundary, resolve_ref};

/// Body cap for the semantic guide (§3.4). Tier-1 degradation: drop the
/// oldest `Decisions`/`Rejected` entries first, keep Objective/Next; if the
/// body is still over, it ships as-is and §7's strip-level sacrifice may
/// drop the whole block.
pub const MAX_SEMANTIC_CHARS: usize = 800;

// Single-source section names: the render headings and the parse keys.
const OBJECTIVE: &str = "Objective:";
const DECISIONS: &str = "Decisions:";
const REJECTED: &str = "Rejected:";
const OPEN: &str = "Open:";
const NEXT: &str = "Next:";

/// Where the guide came from (§5 `source`; renders as the block's
/// `source=` tag).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandoffSource {
    /// The model's own `write_handoff` output.
    ModelNote,
    /// The optional behind-the-scenes organizer (§3.6 patch lane).
    LlmOrganized,
    /// Plan-derived floor: no handoff, only `update_plan` state.
    MechanicalFloor,
}

impl HandoffSource {
    pub fn as_str(self) -> &'static str {
        match self {
            HandoffSource::ModelNote => "model_notes",
            HandoffSource::LlmOrganized => "llm_organized",
            HandoffSource::MechanicalFloor => "mechanical_floor",
        }
    }
}

/// An entry whose evidence pointer is resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchoredItem {
    pub text: String,
    pub anchor: Option<Anchor>,
}

/// What `write_handoff` received — refs still unresolved (on-disk shape).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HandoffDraft {
    pub objective: Option<String>,
    pub decisions: Vec<(String, Option<RefKind>)>,
    pub rejected: Vec<(String, Option<RefKind>)>,
    pub open: Vec<String>,
    pub next: Vec<(String, Option<RefKind>)>,
}

impl HandoffDraft {
    /// True when nothing was filled in — the caller must not inject an
    /// empty shell (§9-3).
    pub fn is_empty(&self) -> bool {
        self.objective.is_none()
            && self.decisions.is_empty()
            && self.rejected.is_empty()
            && self.open.is_empty()
            && self.next.is_empty()
    }
}

/// The parsed-and-resolved guide (§5 `HandoffGuide`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandoffGuide {
    /// Fallback intent (the `write_handoff` objective field). Rendering
    /// prefers `plan.objective` — see [`resolve_objective`].
    pub objective: Option<String>,
    pub decisions: Vec<AnchoredItem>,
    pub rejected: Vec<AnchoredItem>,
    pub open: Vec<String>,
    pub next: Vec<AnchoredItem>,
    pub source: HandoffSource,
}

/// The `Objective:` rendering chain (review F4): `plan.objective` first,
/// the guide's own objective only when the plan's is missing/blank; a blank
/// everywhere means NO `Objective:` line at all (B8).
pub fn resolve_objective(
    plan_objective: Option<&str>,
    guide_objective: Option<&str>,
) -> Option<String> {
    [plan_objective, guide_objective]
        .into_iter()
        .flatten()
        .map(str::trim)
        .find(|s| !s.is_empty())
        .map(str::to_string)
}

// ── on-disk format (write_handoff ⇄ thread_hint.md) ─────────────────────────

const REF_PREFIX: &str = "[ref:";
const REF_SUFFIX: &str = "]";

/// Render the draft to the fixed-section carrier format. Refs ride as
/// `[ref:last_read]` markers; rotation resolves them to `[id N]`.
pub fn render_file(draft: &HandoffDraft) -> String {
    let mut out = String::new();
    out.push_str(OBJECTIVE);
    out.push(' ');
    out.push_str(draft.objective.as_deref().unwrap_or_default());
    out.push('\n');
    push_items(&mut out, DECISIONS, &draft.decisions);
    push_items(&mut out, REJECTED, &draft.rejected);
    out.push_str(OPEN);
    out.push('\n');
    for item in &draft.open {
        out.push_str("  - ");
        out.push_str(item);
        out.push('\n');
    }
    push_items(&mut out, NEXT, &draft.next);
    out
}

fn push_items(out: &mut String, header: &str, items: &[(String, Option<RefKind>)]) {
    out.push_str(header);
    out.push('\n');
    for (text, ref_kind) in items {
        out.push_str("  - ");
        out.push_str(text);
        if let Some(kind) = ref_kind {
            out.push(' ');
            out.push_str(REF_PREFIX);
            out.push_str(kind.as_str());
            out.push_str(REF_SUFFIX);
        }
        out.push('\n');
    }
}

/// Parse the carrier format back. `None` = no fixed section found (free
/// text via `notes_write`) → the caller degrades to the mechanical floor.
///
/// A `[ref:...]` marker with an unknown kind is stripped and degrades to
/// no-anchor; it never leaks into the text (§3.6 三道保险 #3).
pub fn parse_file(text: &str) -> Option<HandoffDraft> {
    let mut draft = HandoffDraft::default();
    let mut seen = false;
    let mut section: Option<&str> = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(OBJECTIVE) {
            section = Some(OBJECTIVE);
            seen = true;
            let rest = rest.trim();
            if !rest.is_empty() {
                draft.objective = Some(rest.to_string());
            }
            continue;
        }
        for header in [DECISIONS, REJECTED, OPEN, NEXT] {
            if trimmed == header {
                section = Some(header);
                seen = true;
                break;
            }
        }
        if section == Some(OBJECTIVE) {
            // The objective is a single line; anything else before the
            // next header is foreign text and ignored.
            continue;
        }
        let Some(item) = trimmed.strip_prefix("- ") else {
            continue;
        };
        let (body, ref_kind) = split_ref_marker(item);
        match section {
            Some(DECISIONS) => draft.decisions.push((body, ref_kind)),
            Some(REJECTED) => draft.rejected.push((body, ref_kind)),
            Some(OPEN) => draft.open.push(body),
            Some(NEXT) => draft.next.push((body, ref_kind)),
            _ => {}
        }
    }
    seen.then_some(draft)
}

fn split_ref_marker(item: &str) -> (String, Option<RefKind>) {
    let Some(start) = item.rfind(REF_PREFIX) else {
        return (item.trim().to_string(), None);
    };
    let rest = &item[start + REF_PREFIX.len()..];
    let Some(end) = rest.find(REF_SUFFIX) else {
        return (item.trim().to_string(), None);
    };
    let kind = RefKind::parse(rest[..end].trim());
    let body = item[..start].trim().to_string();
    (body, kind)
}

// ── injected block (§8) ─────────────────────────────────────────────────────

/// Render the §8 injection block. Applies the tier-1 cap
/// ([`MAX_SEMANTIC_CHARS`]): oldest `Decisions`/`Rejected` entries go
/// first; Objective/Open/Next are kept (B10).
pub fn render_block(guide: &HandoffGuide, window_id: usize, legend: bool) -> String {
    let mut decisions = guide.decisions.clone();
    let mut rejected = guide.rejected.clone();
    loop {
        let body = block_body(
            guide.objective.as_deref(),
            &decisions,
            &rejected,
            &guide.open,
            &guide.next,
        );
        if body.chars().count() <= MAX_SEMANTIC_CHARS {
            break;
        }
        if !decisions.is_empty() {
            decisions.remove(0);
        } else if !rejected.is_empty() {
            rejected.remove(0);
        } else {
            break; // still over: ship as-is, §7 may drop the whole block
        }
    }
    let body = block_body(
        guide.objective.as_deref(),
        &decisions,
        &rejected,
        &guide.open,
        &guide.next,
    );
    // §4.2-2: the full recovery pointer appears ONCE at the block tail;
    // entries carry only their short `[id N]`. Only when the block actually
    // has item anchors and the face can cash them (B9).
    let legend_line = if legend {
        format!("\nFull body: history(op=read, window_id={window_id}, item_id=<id>)")
    } else {
        String::new()
    };
    format!(
        "<handoff window={window_id} source={} — your own handoff, may lag; details in history>\n\
         {}{}\n</handoff>",
        guide.source.as_str(),
        body,
        legend_line
    )
}

fn block_body(
    objective: Option<&str>,
    decisions: &[AnchoredItem],
    rejected: &[AnchoredItem],
    open: &[String],
    next: &[AnchoredItem],
) -> String {
    let mut out = String::new();
    if let Some(obj) = objective {
        out.push_str(OBJECTIVE);
        out.push(' ');
        out.push_str(obj);
        out.push('\n');
    }
    push_anchored(&mut out, DECISIONS, decisions);
    push_anchored(&mut out, REJECTED, rejected);
    if !open.is_empty() {
        out.push_str(OPEN);
        out.push('\n');
        for item in open {
            out.push_str("  - ");
            out.push_str(item);
            out.push('\n');
        }
    }
    push_anchored(&mut out, NEXT, next);
    out.trim_end().to_string()
}

fn push_anchored(out: &mut String, header: &str, items: &[AnchoredItem]) {
    if items.is_empty() {
        return;
    }
    out.push_str(header);
    out.push('\n');
    for item in items {
        out.push_str("  - ");
        out.push_str(&item.text);
        if let Some(anchor) = &item.anchor {
            out.push(' ');
            out.push_str(&anchor.label());
        }
        out.push('\n');
    }
}

// ── extraction pipeline ─────────────────────────────────────────────────────

/// Parsed state of the last `update_plan` call — the mechanical floor's
/// source and `extract_plan_state`'s input.
pub struct PlanState {
    pub objective: Option<String>,
    pub plan: Vec<PlanItem>,
}

/// Last valid `update_plan` state in the window (objective inherits from
/// previously-injected `<plan>` blocks when the calls omitted it).
pub fn plan_state(messages: &[ChatMessage]) -> Option<PlanState> {
    let mut objective: Option<String> = None;
    let mut hinted_objective: Option<String> = None;
    let mut plan: Option<Vec<PlanItem>> = None;
    for msg in messages {
        for text in message_texts(msg) {
            if let Some(obj) = hinted_plan_objective(text) {
                hinted_objective = Some(obj);
            }
        }
        let ChatMessage::Assistant {
            tool_calls: Some(calls),
            ..
        } = msg
        else {
            continue;
        };
        for call in calls {
            if call.name != "update_plan" {
                continue;
            }
            // A malformed call is skipped exactly as the live tool rejects
            // it — the last valid state stands.
            let Ok(args) = serde_json::from_str::<UpdatePlanArgs>(&call.arguments) else {
                continue;
            };
            if let Some(obj) = args.objective {
                objective = Some(obj);
            }
            if !args.plan.is_empty() {
                plan = Some(args.plan);
            }
        }
    }
    let plan = plan?;
    Some(PlanState {
        objective: objective.or(hinted_objective),
        plan,
    })
}

fn message_texts(msg: &ChatMessage) -> Vec<&str> {
    match msg {
        ChatMessage::System { content, .. } => vec![content.as_str()],
        ChatMessage::User { content, .. } => vec![content.as_str()],
        ChatMessage::Assistant {
            content: Some(c), ..
        } => vec![c.as_str()],
        ChatMessage::Tool { content, .. } => vec![content.as_str()],
        _ => Vec::new(),
    }
}

/// The `Objective: ` line of a previously-injected `<plan>` block (or the
/// freshly extracted one) — the `plan.objective` source for the handoff
/// block's rendering chain (review F4). Mirrors read back the same shape.
pub fn hinted_plan_objective(text: &str) -> Option<String> {
    let start = text.find("<plan>")?;
    let region = &text[start..];
    let end = region.find("</plan>").unwrap_or(region.len());
    region[..end]
        .lines()
        .find_map(|line| line.strip_prefix("Objective: ").map(str::to_string))
}

fn anchored(
    text: &str,
    kind: Option<RefKind>,
    messages: &[ChatMessage],
    boundary: Option<usize>,
    window_id: usize,
    caps: AnchorCaps,
) -> AnchoredItem {
    // Item anchors are only produced when the receiving face can cash them
    // (B9): no `history`/`notes_read` → plain text, never a dead pointer.
    let anchor = match (kind, boundary) {
        (Some(kind), Some(b)) if caps.history => {
            resolve_ref(kind, messages, b).map(|item_id| Anchor::ItemId { window_id, item_id })
        }
        _ => None,
    };
    AnchoredItem {
        text: text.to_string(),
        anchor,
    }
}

/// The full handoff pipeline for one fresh window:
///
/// 1. parse the carrier (free text → mechanical floor),
/// 2. resolve `[ref:…]` backward from the LAST `write_handoff` call,
/// 3. fall back to `update_plan` state when there is no handoff,
/// 4. render the §8 block with `plan.objective` first (review F4).
///
/// `None` = no handoff AND no plan → inject nothing (§9-3). `window_id` is
/// the archived window's id — the `[id N]` coordinates point into it.
/// `caps` is the receiving face's cashing verbs (B9): without `history` the
/// refs degrade to plain text.
pub fn build_handoff_block(
    messages: &[ChatMessage],
    thread_hint_text: Option<&str>,
    plan_objective: Option<&str>,
    window_id: usize,
    caps: AnchorCaps,
) -> Option<String> {
    let boundary = last_handoff_call_boundary(messages);
    // The Objective chain (F4): plan.objective first. The caller passes it
    // (the shell's plan source includes the mirror fallback); when it does
    // not, consult the window's own update_plan state before the guide's
    // own objective — the plan is the spine either way.
    let plan_objective_owned = plan_objective
        .map(str::to_string)
        .or_else(|| plan_state(messages).and_then(|s| s.objective));
    let plan_objective = plan_objective_owned.as_deref();
    let guide = match thread_hint_text.and_then(parse_file) {
        Some(draft) if !draft.is_empty() => HandoffGuide {
            objective: draft.objective.clone(),
            decisions: draft
                .decisions
                .iter()
                .map(|(t, k)| anchored(t, *k, messages, boundary, window_id, caps))
                .collect(),
            rejected: draft
                .rejected
                .iter()
                .map(|(t, k)| anchored(t, *k, messages, boundary, window_id, caps))
                .collect(),
            open: draft.open.clone(),
            next: draft
                .next
                .iter()
                .map(|(t, k)| anchored(t, *k, messages, boundary, window_id, caps))
                .collect(),
            source: HandoffSource::ModelNote,
        },
        _ => {
            // Mechanical floor (§3.2): plan objective + in-progress steps.
            let state = plan_state(messages)?;
            let next = state
                .plan
                .iter()
                .filter(|item| matches!(item.status, PlanStepStatus::InProgress))
                .map(|item| AnchoredItem {
                    text: item.step.clone(),
                    anchor: None,
                })
                .collect::<Vec<_>>();
            let objective = resolve_objective(plan_objective, state.objective.as_deref());
            if objective.is_none() && next.is_empty() {
                return None;
            }
            HandoffGuide {
                objective,
                decisions: Vec::new(),
                rejected: Vec::new(),
                open: Vec::new(),
                next,
                source: HandoffSource::MechanicalFloor,
            }
        }
    };
    let mut guide = guide;
    guide.objective = resolve_objective(plan_objective, guide.objective.as_deref());
    let has_item_anchor = [&guide.decisions, &guide.rejected, &guide.next]
        .iter()
        .any(|items| {
            items
                .iter()
                .any(|i| matches!(i.anchor, Some(Anchor::ItemId { .. })))
        });
    Some(render_block(
        &guide,
        window_id,
        caps.history && has_item_anchor,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draft() -> HandoffDraft {
        HandoffDraft {
            objective: Some("add --json flag".into()),
            decisions: vec![("reuse OutputFmt enum".into(), Some(RefKind::LastRead))],
            rejected: vec![("subcommand form".into(), Some(RefKind::LastRun))],
            open: vec!["--json implies --no-color?".into()],
            next: vec![("wire OutputFmt::Json".into(), None)],
        }
    }

    /// Value: protects=the on-disk ⇄ in-memory roundtrip of the carrier
    /// format (render then parse returns the same draft);
    /// fails_when=render and parse drift on section names or markers;
    /// why_new=no roundtrip existed; seam=none; no_claim=model compliance.
    #[test]
    fn write_handoff_roundtrip_renders_fixed_sections() {
        let text = render_file(&draft());
        for header in [OBJECTIVE, DECISIONS, REJECTED, OPEN, NEXT] {
            assert!(text.contains(header), "missing {header} in {text}");
        }
        let parsed = parse_file(&text).expect("fixed sections must parse");
        assert_eq!(parsed, draft());
    }

    /// Value: protects=the free-text fallback (notes_write without fixed
    /// sections) sends the caller to the mechanical floor;
    /// fails_when=parse_file invents sections out of prose;
    /// why_new=pins the degraded path; seam=none; no_claim=free-text quality.
    #[test]
    fn free_text_without_fixed_sections_parses_to_none() {
        assert_eq!(parse_file("随便写的交接散文，没有固定小节。"), None);
        assert_eq!(parse_file(""), None);
    }

    #[test]
    fn unknown_ref_marker_degrades_without_leaking() {
        let (body, kind) = split_ref_marker("some text [ref:last_bogus]");
        assert_eq!(body, "some text");
        assert_eq!(kind, None);
        let (body, kind) = split_ref_marker("text [ref:last_run]");
        assert_eq!(body, "text");
        assert_eq!(kind, Some(RefKind::LastRun));
    }

    /// Value: protects=the B10 tier-1 cap (oldest decisions/rejected go
    /// first, Objective/Next survive); fails_when=the cap trims Objective or
    /// Next, or keeps the newest entries; why_new=pins B10 ordering;
    /// seam=none; no_claim=token estimates (char cap only).
    #[test]
    fn handoff_capped_drops_oldest_decision_first() {
        let mut g = HandoffGuide {
            objective: Some("obj".into()),
            decisions: (0..40)
                .map(|i| AnchoredItem {
                    text: format!("d{i} pad {x}", x = "x".repeat(30)),
                    anchor: None,
                })
                .collect(),
            rejected: Vec::new(),
            open: vec!["open".into()],
            next: vec![AnchoredItem {
                text: "keep me".into(),
                anchor: None,
            }],
            source: HandoffSource::ModelNote,
        };
        let block = render_block(&g, 12, true);
        let body_start = block.find('\n').unwrap();
        let body_end = block.rfind("\n</handoff>").unwrap();
        // The tail legend is scaffold (§4.2-2) — the cap governs the guide
        // body (§3.4), not the recovery pointer line.
        let body = block[body_start..body_end]
            .lines()
            .filter(|l| !l.starts_with("Full body:"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(body.chars().count() <= MAX_SEMANTIC_CHARS);
        assert!(block.contains("Objective: obj"));
        assert!(block.contains("keep me"), "Next must survive the cap");
        assert!(block.contains("d39"), "newest decision must survive");
        assert!(!block.contains("d0 "), "oldest decision must go first");
        // And with everything trimmable gone, the block still ships (§7
        // handles the over-cap block at strip level).
        g.decisions.clear();
        let block = render_block(&g, 12, true);
        assert!(block.contains("keep me"));
    }

    #[test]
    fn resolve_objective_prefers_plan_and_skips_blank() {
        assert_eq!(
            resolve_objective(Some("plan obj"), Some("guide obj")).as_deref(),
            Some("plan obj")
        );
        assert_eq!(
            resolve_objective(Some("   "), Some("guide obj")).as_deref(),
            Some("guide obj")
        );
        assert_eq!(resolve_objective(None, Some("  ")), None);
    }

    fn assistant_plan(args: &str) -> ChatMessage {
        ChatMessage::assistant_tool_call("p1", "update_plan", args)
    }

    /// Value: protects=the mechanical floor (§9-2): no handoff →
    /// Objective=plan.objective and Next=the in-progress step;
    /// fails_when=the floor injects nothing or invents fields;
    /// why_new=§9 planned it without a pinned shape; seam=none;
    /// no_claim=plan content quality.
    #[test]
    fn handoff_floor_uses_plan_objective_when_no_handoff() {
        let msgs = vec![assistant_plan(
            r#"{"objective":"install casdoor","plan":[{"step":"prep","status":"completed"},{"step":"run it","status":"in_progress"}]}"#,
        )];
        let block =
            build_handoff_block(&msgs, None, None, 3, AnchorCaps::FULL).expect("floor block");
        assert!(block.contains("Objective: install casdoor"));
        assert!(block.contains("Next:"));
        assert!(block.contains("run it"));
        assert!(!block.contains("prep"), "completed steps are not Next");
        assert!(block.contains("source=mechanical_floor"));
        assert!(block.contains("window=3"));
    }

    /// Value: protects=§9-3 (no empty shell when nothing is available);
    /// fails_when=an empty block is injected; why_new=pins §9-3;
    /// seam=none; no_claim=none beyond protects.
    #[test]
    fn handoff_omitted_when_nothing_available() {
        let msgs = vec![ChatMessage::user("hi")];
        assert_eq!(
            build_handoff_block(&msgs, None, None, 3, AnchorCaps::FULL),
            None
        );
    }

    /// Value: protects=§9-1 (the model's fields survive into the block) and
    /// the ref→anchor resolution path; fails_when=parse drops a field or
    /// the resolver anchors without a boundary; why_new=pins the main path;
    /// seam=none; no_claim=model compliance.
    #[test]
    fn handoff_from_model_notes_keeps_fields() {
        let msgs = vec![
            ChatMessage::user("task"),
            ChatMessage::Tool {
                tool_call_id: "t1".into(),
                name: Some("read_file".into()),
                content: "body".into(),
                images: vec![],
            },
            ChatMessage::assistant_tool_call("h1", "write_handoff", "{}"),
        ];
        let block = build_handoff_block(
            &msgs,
            Some(&render_file(&draft())),
            Some("plan obj"),
            12,
            AnchorCaps::FULL,
        )
        .expect("model note block");
        assert!(block.contains("source=model_notes"));
        assert!(
            block.contains("Objective: plan obj"),
            "plan objective wins (F4)"
        );
        assert!(
            block.contains("reuse OutputFmt enum [id 1]"),
            "ref resolved to index 1"
        );
        assert!(
            block.contains("wire OutputFmt::Json"),
            "unbacked Next keeps its text"
        );
        assert!(block.contains("window=12"));
    }

    /// Value: protects=B9 (no dead pointers): without the look-back tools
    /// the refs degrade to plain text, never `[id N]`;
    /// fails_when=caps.history=false still anchors; why_new=pins the
    /// capability gate; seam=caps; no_claim=face construction (app-side).
    #[test]
    fn no_item_anchor_without_rotation_mounts() {
        let msgs = vec![
            ChatMessage::user("task"),
            ChatMessage::Tool {
                tool_call_id: "t1".into(),
                name: Some("read_file".into()),
                content: "body".into(),
                images: vec![],
            },
            ChatMessage::assistant_tool_call("h1", "write_handoff", "{}"),
        ];
        let capped = build_handoff_block(
            &msgs,
            Some(&render_file(&draft())),
            None,
            12,
            AnchorCaps {
                history: false,
                code_cell: true,
            },
        )
        .expect("guide still ships");
        assert!(capped.contains("reuse OutputFmt enum"), "text survives");
        assert!(!capped.contains("[id "), "no item anchor without history");
    }
}

#[cfg(test)]
mod boundary_tests {
    use super::*;

    /// Value: protects=B3 (anchors are session-scoped coordinates: once a
    /// rollback removes the evidence, resolution degrades to no anchor —
    /// never a shifted index); fails_when=a wrong index is produced;
    /// why_new=pins §13-B3 / S7; seam=none; no_claim=rollback mechanics.
    #[test]
    fn anchor_downgrades_after_rollback() {
        // The call referenced a read; "rollback" = the evidence row is gone
        // from the slice the extractor sees.
        let msgs = vec![ChatMessage::assistant_tool_call(
            "h1",
            "write_handoff",
            "{}",
        )];
        let draft = HandoffDraft {
            objective: Some("work".into()),
            decisions: vec![("based on the read".into(), Some(RefKind::LastRead))],
            rejected: vec![],
            open: vec![],
            next: vec![],
        };
        let block =
            build_handoff_block(&msgs, Some(&render_file(&draft)), None, 3, AnchorCaps::FULL)
                .expect("guide ships");
        assert!(
            block.contains("based on the read"),
            "text survives: {block}"
        );
        assert!(!block.contains("[id "), "evidence gone → no anchor");
        assert!(!block.contains("history(op="), "no pointer without anchors");
    }

    /// Value: protects=B7 (plan is the spine: on conflict its objective
    /// wins and the handoff stays a possibly-lagging guide); fails_when=the
    /// guide's objective overrides the plan; why_new=pins §13-B7 / S7;
    /// seam=objective chain; no_claim=which is true.
    #[test]
    fn plan_wins_over_handoff_on_conflict() {
        let msgs = vec![ChatMessage::assistant_tool_call(
            "p1",
            "update_plan",
            r#"{"objective":"the plan says this","plan":[{"step":"a","status":"in_progress"}]}"#,
        )];
        let draft = HandoffDraft {
            objective: Some("the guide says that".into()),
            decisions: vec![],
            rejected: vec![],
            open: vec![],
            next: vec![],
        };
        let block =
            build_handoff_block(&msgs, Some(&render_file(&draft)), None, 5, AnchorCaps::FULL)
                .expect("guide ships");
        assert!(
            block.contains("Objective: the plan says this"),
            "plan wins: {block}"
        );
        assert!(
            !block.contains("the guide says that"),
            "guide objective is only the fallback"
        );
        assert!(block.contains("may lag"), "the guide says so itself");
    }
}

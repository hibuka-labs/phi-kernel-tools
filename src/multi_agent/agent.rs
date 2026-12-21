//! `Agent` — one aggregate tool for the sub-agent family:
//! `action="spawn"` (create a child), `action="send"` (message an existing
//! child; `trigger: true` queues a task), `action="list"` (one-shot status
//! snapshot), `action="close"` (release a child).
//!
//! Field validation stays with each action's typed args: the merged schema is
//! the union of the four argument shapes plus `action`, and a bad call names
//! the action and what it requires.
//!
//! Spawning spends money and time, so `action="spawn"` still demands a
//! non-empty `purpose` (the kernel injects `purpose` as an optional property
//! for this tool; the requirement is enforced here per action).

use std::path::PathBuf;
use std::sync::Arc;

use agent_base::{AgentError, AgentResult, Content, Tool, ToolContext, ToolMetadata, TypedTool};
use agent_works::multi_agent::MultiAgentRuntime;
use async_trait::async_trait;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use super::close_agent::CloseAgentTool;
use super::list_agents::ListAgentsTool;
use super::send_message::SendMessageTool;
use super::spawn_agent::SpawnAgentTool;

const DESCRIPTION: &str = "\
Manage sub-agents — independent assistants with their own context, tools and \
working directory. Sub-agent reports are pushed into your context automatically \
when they finish (no wait tool: end your turn to receive them; never poll). \
Pick the verb with `action`.\n\n\
action \"spawn\": create a sub-agent. `task` is the short brief (3-5 sentences: \
goal, paths, scope); the child starts with none of this conversation unless \
`fork_turns` is set. `tools` defaults to read_only — request \"write\" for work \
that edits files or runs commands (every write in ask mode confirms with the \
user). Use `isolation: \"worktree\"` when parallel children would touch the same \
files. A required `purpose` says why this child is being spawned. Do NOT spawn \
for a single tool call or a mechanical task you can do yourself.\n\n\
action \"send\": message an existing child (`agent_path`). By default it is \
queued as context and does not trigger execution; `trigger: true` hands it over \
as a task the child runs (tasks are serial inside a child). Returns \
delivered=false if the child is gone or the queue is full. Do NOT send a \
progress nudge — the child is still working and its report arrives when it \
arrives. Prefer this over closing and re-spawning: a message keeps the child's \
context.\n\n\
action \"list\": list active sub-agents with status, elapsed time, tool calls \
and `pending_results`. Spot-check ONLY: call it at most once, NEVER poll and \
NEVER use it to wait. A `done` agent with `pending_results > 0` is healthy — \
its report is en route, and ending your turn is what delivers it.\n\n\
action \"close\": close a sub-agent. It finishes its current task at the task \
boundary and exits; queued tasks are dropped; reports it already delivered \
still reach you. Closing a running agent needs `force: true` (its partial work \
is lost). Use ONLY when a child is truly stuck or its task is obsolete — do NOT \
close running agents to \"clean up\": waiting is passive and the batch wakes \
you with everything.";

/// The aggregate sub-agent tool.
pub struct AgentTool {
    spawn: SpawnAgentTool,
    send: SendMessageTool,
    list: ListAgentsTool,
    close: CloseAgentTool,
}

impl AgentTool {
    pub fn new(runtime: Arc<MultiAgentRuntime>, workspace_root: PathBuf) -> Self {
        Self {
            spawn: SpawnAgentTool::new(Arc::clone(&runtime), workspace_root),
            send: SendMessageTool::new(Arc::clone(&runtime)),
            list: ListAgentsTool::new(Arc::clone(&runtime)),
            close: CloseAgentTool::new(runtime),
        }
    }

    fn invalid_args(&self, raw: String) -> AgentError {
        AgentError::ToolArgsInvalid {
            name: self.name().to_string(),
            raw,
        }
    }

    fn decode<T: DeserializeOwned>(&self, args: &Value, action: &str) -> AgentResult<T> {
        let stripped = strip_action(args);
        serde_json::from_value(stripped)
            .map_err(|e| self.invalid_args(format!("action {action:?}: {e} (args: {args})")))
    }

    fn require_purpose(&self, args: &Value) -> AgentResult<()> {
        let present = args
            .get("purpose")
            .and_then(Value::as_str)
            .is_some_and(|p| !p.trim().is_empty());
        if present {
            Ok(())
        } else {
            Err(self.invalid_args(format!(
                "action \"spawn\" requires a non-empty `purpose` argument (why this \
                 sub-agent is being spawned); got {args}"
            )))
        }
    }
}

fn strip_action(args: &Value) -> Value {
    match args.as_object() {
        Some(obj) => {
            let mut out = obj.clone();
            out.remove("action");
            Value::Object(out)
        }
        None => args.clone(),
    }
}

fn merged_schema(parts: &[Value], action_desc: &str, required: &[&str]) -> Value {
    let mut props = serde_json::Map::new();
    for part in parts {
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
            "enum": ["spawn", "send", "list", "close"],
            "description": action_desc
        }),
    );
    json!({
        "type": "object",
        "properties": Value::Object(props),
        "required": required
    })
}

#[async_trait]
impl Tool for AgentTool {
    fn name(&self) -> &'static str {
        "Agent"
    }

    fn description(&self) -> &'static str {
        DESCRIPTION
    }

    fn schema(&self) -> Value {
        merged_schema(
            &[
                Tool::schema(&self.spawn),
                Tool::schema(&self.send),
                Tool::schema(&self.list),
                Tool::schema(&self.close),
            ],
            "spawn = create a sub-agent (needs task and purpose; task_name/fork_turns/model/tools/isolation optional); \
             send = message an existing agent (needs agent_path and message; trigger optional); \
             list = snapshot active sub-agents (no other args); \
             close = close an agent (needs agent_path; force optional)",
            &["action"],
        )
    }

    fn metadata(&self) -> ToolMetadata {
        ToolMetadata {
            name: self.name().to_string(),
            description: self.description().to_string(),
            origin: "phi-kernel-tools".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            requirements: vec![],
        }
    }

    async fn call(&self, args: &Value, ctx: &ToolContext) -> AgentResult<Vec<Content>> {
        let action = match args.get("action").and_then(Value::as_str) {
            Some(a) => a,
            None => {
                return Err(self.invalid_args(format!(
                    "`action` is required: \"spawn\" (task, purpose; optional task_name, \
                     fork_turns, model, tools, isolation), \"send\" (agent_path, message; \
                     optional trigger), \"list\" (no args), or \"close\" (agent_path; \
                     optional force); got {args}"
                )));
            }
        };

        match action {
            "spawn" => {
                self.require_purpose(args)?;
                let typed = self.decode(args, "spawn")?;
                let out = self.spawn.call_typed(typed, ctx).await?;
                Ok(vec![self.spawn.format_output(out)])
            }
            "send" => {
                let typed = self.decode(args, "send")?;
                let out = self.send.call_typed(typed, ctx).await?;
                Ok(vec![self.send.format_output(out)])
            }
            "list" => {
                let typed = self.decode(args, "list")?;
                let out = self.list.call_typed(typed, ctx).await?;
                Ok(vec![self.list.format_output(out)])
            }
            "close" => {
                let typed = self.decode(args, "close")?;
                let out = self.close.call_typed(typed, ctx).await?;
                Ok(vec![self.close.format_output(out)])
            }
            other => Err(self.invalid_args(format!(
                "unknown `action` {other:?} — expected \"spawn\", \"send\", \"list\", or \
                 \"close\"; got {args}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_works::multi_agent::MultiAgentConfig;
    use tokio_util::sync::CancellationToken;

    struct StubClient;

    #[async_trait]
    impl agent_base::llm_trait::LlmProvider for StubClient {
        async fn stream(
            &self,
            _request: agent_base::llm_trait::ChatRequest,
        ) -> Result<agent_base::llm_trait::ChatStream, agent_base::llm_trait::LlmError> {
            let chunks = vec![
                Ok(agent_base::StreamChunk::Text("ok".to_string())),
                Ok(agent_base::StreamChunk::Stop {
                    finish_reason: Some("stop".to_string()),
                }),
            ];
            Ok(agent_base::llm_trait::ChatStream::new(Box::pin(
                futures_util::stream::iter(chunks),
            )))
        }

        async fn chat(
            &self,
            _request: agent_base::llm_trait::ChatRequest,
        ) -> Result<agent_base::llm_trait::ChatResponse, agent_base::llm_trait::LlmError> {
            Ok(agent_base::llm_trait::ChatResponse {
                content: "ok".to_string(),
                reasoning_content: None,
                thinking_signature: None,
                tool_calls: vec![],
                finish_reason: agent_base::llm::FinishReason::Stop,
                usage: agent_base::UsageInfo::default(),
                raw: None,
            })
        }

        fn capabilities(&self) -> agent_base::llm_trait::Capabilities {
            agent_base::llm_trait::Capabilities {
                supports_streaming: true,
                supports_tools: true,
                supports_vision: false,
                supports_thinking: false,
                max_context_tokens: None,
                max_output_tokens: None,
            }
        }

        fn info(&self) -> agent_base::llm_trait::ProviderInfo {
            agent_base::llm_trait::ProviderInfo {
                name: "stub".to_string(),
                model: "test".to_string(),
                version: None,
            }
        }
    }

    fn runtime() -> Arc<MultiAgentRuntime> {
        let client: Arc<dyn agent_base::llm_trait::LlmProvider> = Arc::new(StubClient);
        Arc::new(MultiAgentRuntime::new(
            MultiAgentConfig::enabled(),
            client,
            vec![],
            CancellationToken::new(),
            None,
            agent_base::Language::En,
            None,
            None,
        ))
    }

    fn tool() -> AgentTool {
        AgentTool::new(runtime(), std::env::current_dir().unwrap())
    }

    fn ctx() -> ToolContext {
        ToolContext::for_test()
    }

    #[test]
    fn name_and_schema_shape() {
        let t = tool();
        assert_eq!(Tool::name(&t), "Agent");
        let schema = Tool::schema(&t);
        assert_eq!(schema["required"], json!(["action"]));
        let props = schema["properties"].as_object().unwrap();
        for field in [
            "action",
            "task",
            "task_name",
            "fork_turns",
            "model",
            "tools",
            "isolation",
            "agent_path",
            "message",
            "trigger",
            "force",
        ] {
            assert!(props.contains_key(field), "schema must carry `{field}`");
        }
        assert_eq!(
            schema["properties"]["action"]["enum"],
            json!(["spawn", "send", "list", "close"])
        );
    }

    #[test]
    fn description_carries_the_routing_and_warnings() {
        let d = Tool::description(&tool());
        assert!(d.contains("action \"spawn\""), "{d}");
        assert!(d.contains("Do NOT send a progress nudge"), "{d}");
        assert!(d.contains("NEVER poll"), "{d}");
        assert!(d.contains("force: true"), "{d}");
    }

    #[tokio::test]
    async fn missing_and_unknown_action_are_teaching_errors() {
        let t = tool();
        let err = Tool::call(&t, &json!({}), &ctx()).await.unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("action"), "{msg}");
        for a in ["spawn", "send", "list", "close"] {
            assert!(msg.contains(a), "error must name {a}: {msg}");
        }

        let err = Tool::call(&t, &json!({"action": "destroy"}), &ctx())
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("destroy"), "{msg}");
        assert!(msg.contains("spawn") && msg.contains("close"), "{msg}");
    }

    #[tokio::test]
    async fn spawn_requires_purpose() {
        let t = tool();
        let err = Tool::call(&t, &json!({"action": "spawn", "task": "do it"}), &ctx())
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("purpose"), "{msg}");
        let err = Tool::call(
            &t,
            &json!({"action": "spawn", "task": "do it", "purpose": "  "}),
            &ctx(),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("purpose"), "{err}");
    }

    #[tokio::test]
    async fn per_action_required_fields_are_named() {
        let t = tool();
        let err = Tool::call(
            &t,
            &json!({"action": "spawn", "purpose": "why", "task_name": "x"}),
            &ctx(),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("task"), "{err}");

        let err = Tool::call(&t, &json!({"action": "send"}), &ctx())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("agent_path"), "{err}");

        let err = Tool::call(&t, &json!({"action": "close"}), &ctx())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("agent_path"), "{err}");
    }

    #[tokio::test]
    async fn list_runs_through_the_agent_action() {
        let t = tool();
        let out = Tool::call(&t, &json!({"action": "list"}), &ctx())
            .await
            .unwrap();
        let text = format!("{out:?}");
        assert!(text.contains("agents"), "{text}");
    }
}

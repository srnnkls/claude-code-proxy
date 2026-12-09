//! Live `agy` sessions, one per Claude Code conversation.
//!
//! Claude Code's transcript is the record; an `agy` session is a working copy.
//! A request continues a live session when the session has seen exactly the
//! transcript prefix the request carries, and rebuilds it otherwise.

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio::time::sleep_until;

use super::acp::{
    Agy, AgyError, AgyErrorKind, RpcReply, SessionSpec, child_env, default_agent_leak,
    ensure_profile, tool_call_name,
};
use super::bridge::{ParkedCall, ToolBridge, project_tools};
use super::prompt::{
    self, BRIDGE_PREFIX, INLINE_IMAGE_BUDGET, INLINE_TEXT_BUDGET, PROMPT_TEXT_BUDGET, Segment,
    block_type, blocks, str_field,
};
use super::sse::{Usage, Writer};
use crate::anthropic::schema::{Message, MessagesRequest};

const MAX_SESSIONS: usize = 12;
const IDLE_TTL: Duration = Duration::from_secs(15 * 60);
const PROFILE_CONFIRM: Duration = Duration::from_secs(5);
const STREAM_IDLE: Duration = Duration::from_secs(10 * 60);
const BATCH_QUIET: Duration = Duration::from_millis(150);
const BATCH_MAX: Duration = Duration::from_secs(1);
const CANCEL_WAIT: Duration = Duration::from_secs(10);

pub struct RuntimeConfig {
    pub binary: PathBuf,
    pub home: PathBuf,
    pub keep_transcripts: bool,
}

pub struct Runtime {
    pub config: RuntimeConfig,
    sessions: Mutex<Vec<Session>>,
}

pub struct Session {
    conversation: String,
    fingerprint: String,
    ephemeral: bool,
    agy: Agy,
    acp_session: String,
    _bridge: Option<ToolBridge>,
    _calls_tx: mpsc::UnboundedSender<ParkedCall>,
    updates: mpsc::UnboundedReceiver<Value>,
    calls: mpsc::UnboundedReceiver<ParkedCall>,
    turn: Option<RpcReply>,
    seen_hash: String,
    seen_len: usize,
    pending: Vec<(String, ParkedCall)>,
    touched: Instant,
}

/// What a request does with the session it runs on.
pub enum Plan {
    Cold { ephemeral: bool },
    Warm(Box<Session>),
    Tools(Box<Session>),
}

pub struct Turn<'a> {
    pub conversation: &'a str,
    pub fingerprint: &'a str,
    pub model: &'a str,
    pub effort: Option<&'a str>,
    pub body: &'a MessagesRequest,
}

pub enum Stop {
    Tools(Vec<ParkedCall>),
    Ended { stop_reason: String, usage: Usage },
    Failed(AgyError),
}

impl Runtime {
    pub fn new(config: RuntimeConfig) -> Self {
        Self {
            config,
            sessions: Mutex::new(Vec::new()),
        }
    }

    /// Takes the session this request continues, if one has seen exactly the
    /// transcript before the latest assistant reply. Otherwise the request
    /// opens a session, kept after its turn unless `ephemeral`.
    pub fn claim(
        &self,
        conversation: &str,
        fingerprint: &str,
        messages: &[Message],
        ephemeral: bool,
    ) -> Plan {
        let mut sessions = self.sessions.lock().unwrap();
        sessions.retain(|session| session.touched.elapsed() < IDLE_TTL);
        let found = sessions.iter().position(|session| {
            session.conversation == conversation
                && session.fingerprint == fingerprint
                && continues(session, messages)
        });
        let Some(index) = found else {
            return Plan::Cold { ephemeral };
        };
        let session = sessions.swap_remove(index);
        match session.pending.is_empty() {
            true => Plan::Warm(Box::new(session)),
            false => Plan::Tools(Box::new(session)),
        }
    }

    pub fn park(&self, mut session: Session) {
        session.touched = Instant::now();
        let mut sessions = self.sessions.lock().unwrap();
        sessions.push(session);
        while sessions.len() > MAX_SESSIONS {
            let oldest = sessions
                .iter()
                .enumerate()
                .min_by_key(|(_, session)| session.touched)
                .map(|(index, _)| index)
                .unwrap_or(0);
            sessions.swap_remove(oldest);
        }
    }

    pub async fn open(&self, turn: &Turn<'_>, ephemeral: bool) -> Result<Session, AgyError> {
        let profile = ensure_profile(&self.config.home)?;
        let tools = project_tools(turn.body.extra.get("tools"))
            .map_err(|message| AgyError::new(AgyErrorKind::Unavailable, message))?;
        let (calls_tx, calls) = mpsc::unbounded_channel();
        let bridge = match tools.is_empty() {
            true => None,
            false => Some(
                ToolBridge::start(tools, calls_tx.clone())
                    .await
                    .map_err(|err| {
                        AgyError::new(
                            AgyErrorKind::Spawn,
                            format!("cannot start the MCP tool bridge: {err}"),
                        )
                    })?,
            ),
        };
        let (mut agy, mut updates) = Agy::start(
            &self.config.binary,
            &profile,
            child_env(std::env::vars()),
            self.config.keep_transcripts,
        )
        .await?;
        let append =
            prompt::instructions(prompt::system_text(turn.body).as_deref(), bridge.is_some());
        let acp_session = agy
            .open_session(SessionSpec {
                workspace: &profile.workspace,
                append: &append,
                mcp_server: bridge.as_ref().map(ToolBridge::mcp_server),
                model: turn.model,
                effort: turn.effort,
            })
            .await?;
        confirm_profile(&mut updates).await?;
        Ok(Session {
            conversation: turn.conversation.to_string(),
            fingerprint: turn.fingerprint.to_string(),
            ephemeral,
            agy,
            acp_session,
            _bridge: bridge,
            _calls_tx: calls_tx,
            updates,
            calls,
            turn: None,
            seen_hash: String::new(),
            seen_len: 0,
            pending: Vec::new(),
            touched: Instant::now(),
        })
    }
}

fn continues(session: &Session, messages: &[Message]) -> bool {
    let Some(reply) = messages.get(session.seen_len) else {
        return false;
    };
    let delta = &messages[session.seen_len + 1..];
    if reply.role != "assistant"
        || delta.is_empty()
        || delta.iter().any(|message| message.role == "assistant")
    {
        return false;
    }
    if session.pending.is_empty() && session.ephemeral {
        return false;
    }
    if !session.pending.is_empty() {
        let answered = session
            .pending
            .iter()
            .all(|(id, _)| find_result(delta, id).is_some());
        if !answered {
            return false;
        }
    }
    prompt::prefix_hash(&messages[..session.seen_len]) == session.seen_hash
}

/// agy runs its default agent, native tools included, when the restricted
/// profile is missing; its slash commands give that away.
async fn confirm_profile(updates: &mut mpsc::UnboundedReceiver<Value>) -> Result<(), AgyError> {
    let deadline = tokio::time::Instant::now() + PROFILE_CONFIRM;
    loop {
        let update = tokio::time::timeout_at(deadline, updates.recv()).await;
        let update = match update {
            Err(_) => {
                return Err(AgyError::new(
                    AgyErrorKind::Profile,
                    "Antigravity did not report its commands; the restricted ccp-host profile cannot be confirmed",
                ));
            }
            Ok(None) => {
                return Err(AgyError::new(
                    AgyErrorKind::Exited,
                    "agy acp exited after session/new",
                ));
            }
            Ok(Some(update)) => update,
        };
        let update = &update["update"];
        if update["sessionUpdate"] != "available_commands_update" {
            continue;
        }
        return match default_agent_leak(update) {
            Some(command) => Err(AgyError::new(
                AgyErrorKind::Profile,
                format!(
                    "Antigravity did not apply the restricted ccp-host profile (offered /{command})"
                ),
            )),
            None => Ok(()),
        };
    }
}

impl Session {
    /// Sends a prompt, split into acknowledged parts when it is too large for
    /// one agy message. The last part becomes the running turn.
    pub async fn deliver(&mut self, segments: Vec<Segment>) -> Result<(), AgyError> {
        let mut parts = prompt::pack(segments, PROMPT_TEXT_BUDGET);
        let mut last = parts.pop().unwrap_or_default();
        if last.is_empty() {
            last.push(json!({"type": "text", "text": "[Claude Code host instruction]\nContinue."}));
        }
        for part in parts {
            let reply = self.agy.prompt(&self.acp_session, part);
            self.acknowledge(reply).await?;
        }
        self.turn = Some(self.agy.prompt(&self.acp_session, last));
        Ok(())
    }

    async fn acknowledge(&mut self, mut reply: RpcReply) -> Result<(), AgyError> {
        loop {
            tokio::select! {
                biased;
                update = self.updates.recv() => {
                    let Some(update) = update else {
                        return Err(self.agy.exited("context delivery"));
                    };
                    if let Some(notice) = text_chunk(&update).and_then(runtime_notice)
                        && is_rate_limit(notice)
                    {
                        self.agy.cancel(&self.acp_session);
                        return Err(rate_limited(notice));
                    }
                }
                outcome = &mut reply => {
                    return match outcome {
                        Ok(Ok(_)) => Ok(()),
                        Ok(Err(err)) => Err(AgyError::new(AgyErrorKind::Protocol, format!("context delivery failed: {}", err.message))),
                        Err(_) => Err(self.agy.exited("context delivery")),
                    };
                }
                _ = tokio::time::sleep(STREAM_IDLE) => {
                    return Err(AgyError::new(AgyErrorKind::Timeout, "Antigravity did not acknowledge a context part"));
                }
            }
        }
    }

    pub async fn continue_warm(&mut self, messages: &[Message]) -> Result<(), AgyError> {
        self.deliver(prompt::delta_prompt(messages, self.seen_len + 1))
            .await
    }

    /// Continues the turn held open on the pending tool calls. Results that
    /// fit agy's MCP limits return in place; otherwise the turn is cancelled
    /// and the results arrive as the next prompt.
    pub async fn resume_tools(&mut self, messages: &[Message]) -> Result<(), AgyError> {
        let start = self.seen_len + 1;
        let delta = &messages[start..];
        match inline_results(&self.pending, delta) {
            Some(results) => {
                for ((_, call), result) in self.pending.drain(..).zip(results) {
                    call.settle(result);
                }
                Ok(())
            }
            None => {
                self.agy.cancel(&self.acp_session);
                for (_, call) in self.pending.drain(..) {
                    call.fail("Claude Code delivers this result in its next message.");
                }
                self.drain_cancelled().await?;
                self.deliver(prompt::delta_prompt(messages, start)).await
            }
        }
    }

    async fn drain_cancelled(&mut self) -> Result<(), AgyError> {
        let Some(mut turn) = self.turn.take() else {
            return Ok(());
        };
        let deadline = tokio::time::Instant::now() + CANCEL_WAIT;
        loop {
            tokio::select! {
                biased;
                update = self.updates.recv() => {
                    if update.is_none() {
                        return Err(self.agy.exited("cancellation"));
                    }
                }
                Some(call) = self.calls.recv() => call.fail("Cancelled by Claude Code."),
                _ = &mut turn => return Ok(()),
                _ = sleep_until(deadline) => {
                    return Err(AgyError::new(AgyErrorKind::Timeout, "Antigravity did not acknowledge cancellation"));
                }
            }
        }
    }

    pub fn cancel(&mut self) {
        self.agy.cancel(&self.acp_session);
    }

    /// Streams agy's output for the running turn into `writer` until the turn
    /// ends or stops on a batch of tool calls. `flush` receives the bytes
    /// produced so far and reports whether the client is still listening.
    pub async fn pump(
        &mut self,
        writer: &mut Writer,
        flush: &mut (dyn FnMut(&mut Writer) -> bool + Send),
    ) -> Stop {
        let mut batch: Vec<ParkedCall> = Vec::new();
        let mut first_call = None;
        let mut last_call = None;
        let mut notice: Option<String> = None;
        let Some(mut turn) = self.turn.take() else {
            return Stop::Failed(AgyError::new(
                AgyErrorKind::Protocol,
                "no Antigravity turn is running",
            ));
        };
        let mut idle = tokio::time::Instant::now() + STREAM_IDLE;
        loop {
            let batch_due = match (first_call, last_call) {
                (Some(first), Some(last)) => {
                    Some(std::cmp::min(first + BATCH_MAX, last + BATCH_QUIET))
                }
                _ => None,
            };
            tokio::select! {
                biased;
                update = self.updates.recv() => {
                    let Some(update) = update else {
                        return Stop::Failed(self.agy.exited("the turn"));
                    };
                    idle = tokio::time::Instant::now() + STREAM_IDLE;
                    if let Err(err) = apply_update(&update, writer, &mut notice) {
                        self.agy.cancel(&self.acp_session);
                        return Stop::Failed(err);
                    }
                    if !flush(writer) {
                        self.turn = Some(turn);
                        return Stop::Failed(AgyError::new(AgyErrorKind::Exited, "Claude Code closed the stream"));
                    }
                }
                Some(call) = self.calls.recv() => {
                    let now = tokio::time::Instant::now();
                    first_call.get_or_insert(now);
                    last_call = Some(now);
                    idle = now + STREAM_IDLE;
                    batch.push(call);
                }
                _ = sleep_until(batch_due.unwrap_or(idle)), if batch_due.is_some() => {
                    self.turn = Some(turn);
                    return Stop::Tools(batch);
                }
                outcome = &mut turn => {
                    for call in batch {
                        call.fail("The Antigravity turn ended before Claude Code ran this call.");
                    }
                    return match outcome {
                        Err(_) => Stop::Failed(self.agy.exited("the turn")),
                        Ok(Err(err)) => Stop::Failed(AgyError::new(AgyErrorKind::Protocol, format!("Antigravity turn failed: {} ({})", err.message, err.code))),
                        Ok(Ok(result)) if !writer.has_content() && notice.is_some() => {
                            let _ = result;
                            Stop::Failed(AgyError::new(AgyErrorKind::Protocol, format!(
                                "Antigravity ended the turn without any output (last runtime notice: {})",
                                notice.unwrap_or_default()
                            )))
                        }
                        Ok(Ok(result)) => Stop::Ended {
                            stop_reason: stop_reason(&result),
                            usage: usage(&result),
                        },
                    };
                }
                _ = sleep_until(idle) => {
                    self.agy.cancel(&self.acp_session);
                    return Stop::Failed(AgyError::new(AgyErrorKind::Timeout, format!(
                        "Antigravity sent nothing for {}s", STREAM_IDLE.as_secs()
                    )));
                }
            }
        }
    }

    /// Records what agy has now seen: the whole request, with the reply this
    /// request produced as the next transcript message.
    pub fn seen(&mut self, messages: &[Message]) {
        self.seen_hash = prompt::prefix_hash(messages);
        self.seen_len = messages.len();
    }

    pub fn hold(&mut self, calls: Vec<(String, ParkedCall)>) {
        self.pending = calls;
    }

    pub fn ephemeral(&self) -> bool {
        self.ephemeral
    }
}

fn apply_update(
    update: &Value,
    writer: &mut Writer,
    notice: &mut Option<String>,
) -> Result<(), AgyError> {
    let update = &update["update"];
    match update["sessionUpdate"].as_str().unwrap_or("") {
        "agent_message_chunk" => {
            let text = update["content"]["text"].as_str().unwrap_or("");
            match runtime_notice(text) {
                Some(found) if is_rate_limit(found) => return Err(rate_limited(found)),
                Some(found) => *notice = Some(found.to_string()),
                None => writer.text(text),
            }
        }
        "agent_thought_chunk" => writer.thinking(update["content"]["text"].as_str().unwrap_or("")),
        "tool_call" => {
            let name = tool_call_name(update);
            if !name.starts_with(BRIDGE_PREFIX) {
                return Err(AgyError::new(
                    AgyErrorKind::Profile,
                    format!("Antigravity attempted a non-Claude Code tool ({name})"),
                ));
            }
        }
        "ccp_rejected_permission" => {
            return Err(AgyError::new(
                AgyErrorKind::Profile,
                format!(
                    "Antigravity requested permission for a non-Claude Code operation ({})",
                    update["name"].as_str().unwrap_or("unknown")
                ),
            ));
        }
        "available_commands_update" => {
            if let Some(command) = default_agent_leak(update) {
                return Err(AgyError::new(
                    AgyErrorKind::Profile,
                    format!("Antigravity fell back to its default agent (offered /{command})"),
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

fn text_chunk(update: &Value) -> Option<&str> {
    let update = &update["update"];
    (update["sessionUpdate"] == "agent_message_chunk")
        .then(|| update["content"]["text"].as_str())
        .flatten()
}

/// agy streams its own API error notices as assistant text: `⚠ API error
/// (attempt N): …` while it retries (1.5.5), `⚠ RESOURCE_EXHAUSTED (code
/// 429): …` when it gives up (1.5.27).
fn runtime_notice(text: &str) -> Option<&str> {
    let trimmed = text.trim();
    (trimmed.starts_with("⚠ ") && (trimmed.contains("API error") || trimmed.contains("(code ")))
        .then_some(trimmed)
}

fn is_rate_limit(notice: &str) -> bool {
    let lower = notice.to_ascii_lowercase();
    ["resource_exhausted", "429", "rate limit", "quota"]
        .iter()
        .any(|needle| lower.contains(needle))
}

fn rate_limited(notice: &str) -> AgyError {
    AgyError::new(
        AgyErrorKind::RateLimited,
        format!(
            "Antigravity rate limit; turn cancelled without retries: {}",
            notice.trim()
        ),
    )
}

fn stop_reason(result: &Value) -> String {
    match result["stopReason"].as_str().unwrap_or("end_turn") {
        "max_tokens" => "max_tokens",
        "refusal" => "refusal",
        _ => "end_turn",
    }
    .to_string()
}

fn usage(result: &Value) -> Usage {
    let count = |key: &str| result["usage"][key].as_u64().unwrap_or(0);
    Usage {
        output_tokens: count("outputTokens"),
        cache_read_input_tokens: count("cachedReadTokens"),
    }
}

fn find_result(delta: &[Message], id: &str) -> Option<Value> {
    delta
        .iter()
        .flat_map(|message| blocks(&message.content))
        .find(|block| block_type(block) == "tool_result" && str_field(block, "tool_use_id") == id)
}

/// MCP results for every pending call, in order, when all of them fit agy's
/// inline limits. Claude Code's other content in the same turn (hook output,
/// reminders) rides on the last result as a marked note.
fn inline_results(pending: &[(String, ParkedCall)], delta: &[Message]) -> Option<Vec<Value>> {
    let mut results = Vec::with_capacity(pending.len());
    for (id, _) in pending {
        let (result, text, image) = prompt::mcp_result(&find_result(delta, id)?);
        if text > INLINE_TEXT_BUDGET || image > INLINE_IMAGE_BUDGET {
            return None;
        }
        results.push(result);
    }
    let extras: Vec<Message> = delta
        .iter()
        .map(|message| Message {
            role: message.role.clone(),
            content: Value::Array(
                blocks(&message.content)
                    .into_iter()
                    .filter(|block| block_type(block) != "tool_result")
                    .collect(),
            ),
        })
        .collect();
    let mut note = String::new();
    for segment in prompt::delta_prompt(&extras, 0) {
        match segment {
            Segment::Text(text) => note.push_str(&text),
            Segment::Image { .. } => return None,
        }
    }
    if !note.is_empty() {
        let last = results.last_mut()?;
        let size: usize = last["content"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|item| item["text"].as_str())
            .map(str::len)
            .sum();
        if size + note.len() > INLINE_TEXT_BUDGET {
            return None;
        }
        last["content"]
            .as_array_mut()?
            .push(json!({"type": "text", "text": format!("\n[Claude Code note]\n{note}")}));
    }
    Some(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn messages(value: Value) -> Vec<Message> {
        serde_json::from_value(value).unwrap()
    }

    fn parked(name: &str) -> (ParkedCall, tokio::sync::oneshot::Receiver<Value>) {
        ParkedCall::test(name)
    }

    #[test]
    fn small_results_return_inline_with_the_turn_note() {
        let (call, _rx) = parked("Read");
        let pending = vec![("toolu_1".to_string(), call)];
        let delta = messages(json!([
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok"},
                {"type": "text", "text": "<system-reminder>x</system-reminder>"}
            ]}
        ]));
        let results = inline_results(&pending, &delta).unwrap();
        assert_eq!(results[0]["content"][0]["text"], "ok");
        assert!(
            results[0]["content"][1]["text"]
                .as_str()
                .unwrap()
                .contains("[Claude Code note]")
        );
    }

    #[test]
    fn oversized_or_missing_results_are_not_inline() {
        let (call, _rx) = parked("Read");
        let pending = vec![("toolu_1".to_string(), call)];
        let big = messages(json!([
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "x".repeat(INLINE_TEXT_BUDGET + 1)}
            ]}
        ]));
        assert!(inline_results(&pending, &big).is_none());
        let other = messages(json!([
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_2", "content": "ok"}]}
        ]));
        assert!(inline_results(&pending, &other).is_none());
    }

    #[test]
    fn runtime_notices_are_classified() {
        let quota = "⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429)";
        assert!(runtime_notice(quota).is_some_and(is_rate_limit));
        let other = "⚠ API error (attempt 1): INTERNAL (code 500)";
        assert!(runtime_notice(other).is_some_and(|n| !is_rate_limit(n)));
        let final_notice =
            "\n⚠ RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota).\n";
        assert!(runtime_notice(final_notice).is_some_and(is_rate_limit));
        assert!(runtime_notice("ordinary text").is_none());
        assert!(runtime_notice("⚠ careful with that").is_none());
    }

    #[test]
    fn non_bridge_tools_fail_the_turn() {
        let mut writer = Writer::new("m".into(), "x".into(), 0);
        let mut notice = None;
        let native = json!({"update": {"sessionUpdate": "tool_call", "name": "run_command"}});
        assert_eq!(
            apply_update(&native, &mut writer, &mut notice)
                .unwrap_err()
                .kind,
            AgyErrorKind::Profile
        );
        let bridged = json!({"update": {"sessionUpdate": "tool_call", "name": "mcp_ccp_Read"}});
        assert!(apply_update(&bridged, &mut writer, &mut notice).is_ok());
    }
}

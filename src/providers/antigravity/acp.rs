//! One `agy acp` child process speaking ACP v1 (newline-delimited JSON-RPC)
//! over stdio.
//!
//! Observed with agy 1.5.27: instructions are appended through
//! `_meta.antigravity.systemPrompt.append` on `session/new`; the profile's own
//! agent with `excludeDefaultComponents: true` disables agy's native tools,
//! rules and skills; client HTTP MCP servers need `--process-per-session`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, oneshot};

use super::prompt::BRIDGE_PREFIX;

pub const PROTOCOL_VERSION: u64 = 1;
pub const AGENT_PROFILE: &str = "ccp-host";

const AGENT_DEFINITION: &str = "---
name: ccp-host
description: Claude Code host session. Instructions and tools are supplied by Claude Code.
mainAgent: true
subagent: false
excludeDefaultComponents: true
---
";

/// Commands only agy's default agent offers; one of them means the restricted
/// profile did not apply and native tools are live.
const DEFAULT_AGENT_COMMANDS: &[&str] = &[
    "goal",
    "compact",
    "swarm",
    "agy-customizations",
    "antigravity-guide",
    "teamwork",
    "boost",
];

const ENV_ALLOW: &[&str] = &[
    "HOME",
    "USER",
    "LOGNAME",
    "PATH",
    "SHELL",
    "TMPDIR",
    "LANG",
    "TZ",
    "TERM",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "all_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "NODE_EXTRA_CA_CERTS",
    "__CF_USER_TEXT_ENCODING",
];

const STDERR_TAIL: usize = 16_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgyErrorKind {
    Spawn,
    Auth,
    Unavailable,
    Profile,
    Protocol,
    Timeout,
    Exited,
    RateLimited,
}

#[derive(Debug, Clone)]
pub struct AgyError {
    pub kind: AgyErrorKind,
    pub message: String,
}

impl AgyError {
    pub fn new(kind: AgyErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for AgyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

#[derive(Debug, Clone)]
pub struct RpcError {
    pub code: i64,
    pub message: String,
}

pub type RpcReply = oneshot::Receiver<Result<Value, RpcError>>;

#[derive(Debug, Clone)]
pub struct Profile {
    pub gemini_dir: PathBuf,
    pub workspace: PathBuf,
}

/// The proxy-owned agy profile: never the user's `~/.gemini`, never the
/// project directory, so agy reads no `AGENTS.md`, rules or MCP config.
pub fn ensure_profile(home: &Path) -> Result<Profile, AgyError> {
    let profile_error = |err: std::io::Error| {
        AgyError::new(
            AgyErrorKind::Profile,
            format!(
                "cannot prepare Antigravity profile {}: {err}",
                home.display()
            ),
        )
    };
    let gemini_dir = home.join("gemini");
    let workspace = home.join("workspace");
    let agents = gemini_dir.join("config").join("agents");
    std::fs::create_dir_all(&agents).map_err(profile_error)?;
    std::fs::create_dir_all(&workspace).map_err(profile_error)?;
    let agent_file = agents.join(format!("{AGENT_PROFILE}.md"));
    if std::fs::read_to_string(&agent_file).ok().as_deref() != Some(AGENT_DEFINITION) {
        std::fs::write(&agent_file, AGENT_DEFINITION).map_err(profile_error)?;
    }
    Ok(Profile {
        gemini_dir,
        workspace,
    })
}

/// The child environment from an allowlist: provider keys such as
/// `GEMINI_API_KEY` or `GOOGLE_*` would move agy off its own sign-in.
pub fn child_env(env: impl Iterator<Item = (String, String)>) -> Vec<(String, String)> {
    env.filter(|(key, _)| {
        ENV_ALLOW.contains(&key.as_str()) || key.starts_with("LC_") || key.starts_with("XDG_")
    })
    .collect()
}

pub fn default_agent_leak(update: &Value) -> Option<String> {
    update
        .get("availableCommands")
        .and_then(Value::as_array)?
        .iter()
        .filter_map(|command| command.get("name").and_then(Value::as_str))
        .find(|name| DEFAULT_AGENT_COMMANDS.contains(name))
        .map(str::to_string)
}

type Pending = Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value, RpcError>>>>>;

pub struct Agy {
    writer: mpsc::UnboundedSender<String>,
    pending: Pending,
    next_id: AtomicU64,
    child: Option<Child>,
    stderr: Arc<Mutex<String>>,
    app_data: PathBuf,
    conversations: Vec<String>,
    keep_transcripts: bool,
    pub init: Value,
}

pub struct SessionSpec<'a> {
    pub workspace: &'a Path,
    pub append: &'a str,
    pub mcp_server: Option<Value>,
    pub model: &'a str,
    pub effort: Option<&'a str>,
}

impl Agy {
    /// Starts `agy acp` and runs `initialize`. Session updates arrive on the
    /// returned receiver; permission requests are answered here, allowing only
    /// bridged tools.
    pub async fn start(
        binary: &Path,
        profile: &Profile,
        env: Vec<(String, String)>,
        keep_transcripts: bool,
    ) -> Result<(Self, mpsc::UnboundedReceiver<Value>), AgyError> {
        let mut command = Command::new(binary);
        command
            .arg("acp")
            .arg("--process-per-session")
            .arg("--gemini-dir")
            .arg(&profile.gemini_dir)
            .arg("--agent")
            .arg(AGENT_PROFILE)
            .current_dir(&profile.workspace)
            .env_clear()
            .envs(env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        command.process_group(0);
        let mut child = command.spawn().map_err(|err| {
            AgyError::new(
                AgyErrorKind::Spawn,
                format!("cannot start {} acp: {err}", binary.display()),
            )
        })?;

        let mut stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let mut stderr_pipe = child.stderr.take().expect("piped stderr");

        let stderr = Arc::new(Mutex::new(String::new()));
        let stderr_sink = stderr.clone();
        tokio::spawn(async move {
            let mut buf = [0u8; 4096];
            while let Ok(n) = stderr_pipe.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                let mut tail = stderr_sink.lock().unwrap();
                tail.push_str(&String::from_utf8_lossy(&buf[..n]));
                let keep = last_bytes(&tail, STDERR_TAIL).len();
                let cut = tail.len() - keep;
                tail.drain(..cut);
            }
        });

        let (writer, mut lines) = mpsc::unbounded_channel::<String>();
        tokio::spawn(async move {
            while let Some(line) = lines.recv().await {
                if stdin.write_all(line.as_bytes()).await.is_err()
                    || stdin.write_all(b"\n").await.is_err()
                    || stdin.flush().await.is_err()
                {
                    break;
                }
            }
        });

        let pending: Pending = Arc::default();
        let (updates_tx, updates) = mpsc::unbounded_channel();
        tokio::spawn(read_loop(
            stdout,
            writer.clone(),
            pending.clone(),
            updates_tx,
            stderr.clone(),
        ));

        let mut agy = Self {
            writer,
            pending,
            next_id: AtomicU64::new(1),
            child: Some(child),
            stderr,
            app_data: profile.gemini_dir.join("antigravity-cli"),
            conversations: Vec::new(),
            keep_transcripts,
            init: Value::Null,
        };
        let init = agy
            .call(
                "initialize",
                json!({
                    "protocolVersion": PROTOCOL_VERSION,
                    "clientCapabilities": {
                        "fs": {"readTextFile": false, "writeTextFile": false},
                        "terminal": false
                    },
                    "clientInfo": {
                        "name": "claude-code-proxy",
                        "title": "Claude Code Proxy",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
                Duration::from_secs(30),
                "agy acp initialize",
            )
            .await?;
        let version = init.get("protocolVersion").and_then(Value::as_u64);
        if version != Some(PROTOCOL_VERSION) {
            return Err(AgyError::new(
                AgyErrorKind::Protocol,
                format!(
                    "agy acp speaks ACP protocol {version:?}; the proxy requires {PROTOCOL_VERSION}"
                ),
            ));
        }
        agy.init = init;
        Ok((agy, updates))
    }

    pub fn agent_label(&self) -> String {
        let info = self.init.get("agentInfo");
        let field = |key| info.and_then(|i| i.get(key)).and_then(Value::as_str);
        format!(
            "{} {}",
            field("name").unwrap_or("agy acp"),
            field("version").unwrap_or("?")
        )
    }

    pub fn stderr_tail(&self) -> String {
        last_bytes(&self.stderr.lock().unwrap(), 800).to_string()
    }

    pub fn request(&self, method: &str, params: Value) -> RpcReply {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().unwrap().insert(id, tx);
        let line = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        if self.writer.send(line.to_string()).is_err() {
            self.pending.lock().unwrap().remove(&id);
        }
        rx
    }

    pub fn notify(&self, method: &str, params: Value) {
        let line = json!({"jsonrpc": "2.0", "method": method, "params": params});
        let _ = self.writer.send(line.to_string());
    }

    pub async fn call(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        what: &str,
    ) -> Result<Value, AgyError> {
        let reply = self.request(method, params);
        match tokio::time::timeout(timeout, reply).await {
            Err(_) => Err(AgyError::new(
                AgyErrorKind::Timeout,
                format!("{what} timed out after {}s", timeout.as_secs()),
            )),
            Ok(Err(_)) => Err(self.exited(what)),
            Ok(Ok(Err(err))) => Err(rpc_error(err, what)),
            Ok(Ok(Ok(value))) => Ok(value),
        }
    }

    pub fn exited(&self, what: &str) -> AgyError {
        AgyError::new(
            AgyErrorKind::Exited,
            format!("agy acp exited during {what}: {}", self.stderr_tail()),
        )
    }

    /// Creates the ACP session, then selects and confirms the exact model and
    /// effort. Nothing is substituted.
    pub async fn open_session(&mut self, spec: SessionSpec<'_>) -> Result<String, AgyError> {
        let caps = self
            .init
            .get("agentCapabilities")
            .cloned()
            .unwrap_or_default();
        if caps.pointer("/_meta/antigravity/systemPrompt/append") != Some(&Value::Bool(true)) {
            return Err(AgyError::new(
                AgyErrorKind::Protocol,
                format!(
                    "{} does not advertise _meta.antigravity.systemPrompt.append",
                    self.agent_label()
                ),
            ));
        }
        if spec.mcp_server.is_some()
            && caps.pointer("/mcpCapabilities/http") != Some(&Value::Bool(true))
        {
            return Err(AgyError::new(
                AgyErrorKind::Protocol,
                format!("{} does not advertise HTTP MCP", self.agent_label()),
            ));
        }
        let created = self
            .call(
                "session/new",
                json!({
                    "cwd": spec.workspace,
                    "mcpServers": spec.mcp_server.into_iter().collect::<Vec<_>>(),
                    "_meta": {"antigravity": {"systemPrompt": {"append": spec.append}}}
                }),
                Duration::from_secs(120),
                "session/new",
            )
            .await?;
        let session_id = created
            .get("sessionId")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                AgyError::new(AgyErrorKind::Protocol, "session/new returned no sessionId")
            })?
            .to_string();
        self.conversations.push(session_id.clone());

        let mut options = created.get("configOptions").cloned().unwrap_or_default();
        let models = select_option(&options, "model").ok_or_else(|| {
            AgyError::new(
                AgyErrorKind::Protocol,
                format!("{} did not advertise a model selector", self.agent_label()),
            )
        })?;
        if !models.values.iter().any(|value| value == spec.model) {
            return Err(AgyError::new(
                AgyErrorKind::Unavailable,
                format!(
                    "Antigravity model \"{}\" is not available to this account. Available: {}",
                    spec.model,
                    models.values.join(", ")
                ),
            ));
        }
        if models.current.as_deref() != Some(spec.model) {
            options = self
                .set_option(&session_id, &models.id, spec.model, "model selection")
                .await?;
        }
        if select_option(&options, "model")
            .and_then(|m| m.current)
            .as_deref()
            != Some(spec.model)
        {
            return Err(AgyError::new(
                AgyErrorKind::Unavailable,
                format!("agy did not confirm model \"{}\"", spec.model),
            ));
        }
        let Some(wanted) = spec.effort else {
            return Ok(session_id);
        };
        let Some(efforts) = select_option(&options, "thought_level") else {
            return Ok(session_id);
        };
        let Some(effort) = closest_effort(wanted, &efforts.values) else {
            return Ok(session_id);
        };
        if efforts.current.as_deref() != Some(effort.as_str()) {
            options = self
                .set_option(&session_id, &efforts.id, &effort, "effort selection")
                .await?;
        }
        let confirmed = select_option(&options, "thought_level").and_then(|e| e.current);
        if confirmed.as_deref() != Some(effort.as_str()) {
            return Err(AgyError::new(
                AgyErrorKind::Unavailable,
                format!("agy did not confirm {} at effort \"{effort}\"", spec.model),
            ));
        }
        Ok(session_id)
    }

    async fn set_option(
        &self,
        session_id: &str,
        config_id: &str,
        value: &str,
        what: &str,
    ) -> Result<Value, AgyError> {
        let set = self
            .call(
                "session/set_config_option",
                json!({"sessionId": session_id, "configId": config_id, "value": value}),
                Duration::from_secs(30),
                what,
            )
            .await?;
        Ok(set.get("configOptions").cloned().unwrap_or_default())
    }

    pub fn prompt(&self, session_id: &str, prompt: Vec<Value>) -> RpcReply {
        self.request(
            "session/prompt",
            json!({"sessionId": session_id, "prompt": prompt}),
        )
    }

    pub fn cancel(&self, session_id: &str) {
        self.notify("session/cancel", json!({"sessionId": session_id}));
    }

    /// The account's models and their effort levels, from one session that
    /// never receives a prompt.
    pub async fn catalog(&mut self, workspace: &Path) -> Result<Vec<CatalogEntry>, AgyError> {
        let created = self
            .call(
                "session/new",
                json!({
                    "cwd": workspace,
                    "mcpServers": [],
                    "_meta": {"antigravity": {"systemPrompt": {"append": "Model catalog probe; no prompt follows."}}}
                }),
                Duration::from_secs(30),
                "session/new",
            )
            .await?;
        let session_id = created
            .get("sessionId")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        self.conversations.push(session_id.clone());
        let mut options = created.get("configOptions").cloned().unwrap_or_default();
        let Some(models) = select_option(&options, "model") else {
            return Ok(Vec::new());
        };
        let mut entries = Vec::new();
        for (value, name) in models.values.iter().zip(&models.names) {
            if select_option(&options, "model")
                .and_then(|m| m.current)
                .as_deref()
                != Some(value)
            {
                options = self
                    .set_option(&session_id, &models.id, value, "model selection")
                    .await?;
            }
            let efforts = select_option(&options, "thought_level");
            entries.push(CatalogEntry {
                id: value.clone(),
                name: name.clone(),
                efforts: efforts
                    .as_ref()
                    .map(|e| e.values.clone())
                    .unwrap_or_default(),
                default_effort: efforts.and_then(|e| e.current),
            });
        }
        Ok(entries)
    }
}

/// Removes agy's copies of the given conversations from its data directory.
fn forget_conversations(app_data: &Path, ids: &[String]) {
    let conversations = app_data.join("conversations");
    for id in ids {
        if !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            continue;
        }
        let _ = std::fs::remove_dir_all(app_data.join("brain").join(id));
        for file in [
            app_data.join("annotations").join(format!("{id}.pbtxt")),
            conversations.join(format!("{id}.db")),
            conversations.join(format!("{id}.db-wal")),
            conversations.join(format!("{id}.db-shm")),
        ] {
            let _ = std::fs::remove_file(file);
        }
    }
}

impl Agy {
    /// TERM then KILL the whole process group and wait for the leader, then
    /// remove agy's conversation copies.
    pub async fn close(mut self) {
        let Some(mut child) = self.child.take() else {
            return;
        };
        let pid = child.id();
        signal_group(pid, Signal::Term);
        let exited = tokio::time::timeout(Duration::from_secs(2), child.wait())
            .await
            .is_ok();
        signal_group(pid, Signal::Kill);
        if !exited {
            let _ = tokio::time::timeout(Duration::from_secs(1), child.wait()).await;
        }
        if !self.keep_transcripts {
            forget_conversations(&self.app_data, &self.conversations);
        }
    }
}

impl Drop for Agy {
    /// TERM then KILL the whole process group: `--process-per-session` serves
    /// each session from a worker beside the front process. agy keeps a full
    /// transcript of every conversation and offers no delete RPC, so the copy
    /// is removed right away (a runtime shutting down never runs the follow-up
    /// task) and once more after the group is gone.
    fn drop(&mut self) {
        let Some(mut child) = self.child.take() else {
            return;
        };
        let pid = child.id();
        signal_group(pid, Signal::Term);
        let ids = match self.keep_transcripts {
            true => Vec::new(),
            false => std::mem::take(&mut self.conversations),
        };
        forget_conversations(&self.app_data, &ids);
        let app_data = self.app_data.clone();
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                handle.spawn(async move {
                    let exited = tokio::time::timeout(Duration::from_secs(2), child.wait())
                        .await
                        .is_ok();
                    signal_group(pid, Signal::Kill);
                    if !exited {
                        let _ = tokio::time::timeout(Duration::from_secs(1), child.wait()).await;
                    }
                    forget_conversations(&app_data, &ids);
                });
            }
            Err(_) => signal_group(pid, Signal::Kill),
        }
    }
}

enum Signal {
    Term,
    Kill,
}

#[cfg(unix)]
fn signal_group(pid: Option<u32>, signal: Signal) {
    let Some(pid) = pid.and_then(|pid| i32::try_from(pid).ok()) else {
        return;
    };
    let signal = match signal {
        Signal::Term => libc::SIGTERM,
        Signal::Kill => libc::SIGKILL,
    };
    // SAFETY: killpg only sends a signal; the group id is our own child's.
    unsafe {
        libc::killpg(pid, signal);
    }
}

#[cfg(not(unix))]
fn signal_group(_pid: Option<u32>, _signal: Signal) {}

async fn read_loop(
    stdout: tokio::process::ChildStdout,
    writer: mpsc::UnboundedSender<String>,
    pending: Pending,
    updates: mpsc::UnboundedSender<Value>,
    stderr: Arc<Mutex<String>>,
) {
    let mut lines = BufReader::new(stdout).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let Ok(message) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let method = message.get("method").and_then(Value::as_str);
        let id = message.get("id").cloned();
        match (method, id) {
            (None, Some(id)) => {
                let Some(id) = id.as_u64() else { continue };
                let Some(reply) = pending.lock().unwrap().remove(&id) else {
                    continue;
                };
                let outcome = match message.get("error") {
                    Some(error) => Err(RpcError {
                        code: error.get("code").and_then(Value::as_i64).unwrap_or(0),
                        message: error
                            .get("message")
                            .and_then(Value::as_str)
                            .unwrap_or("unknown error")
                            .to_string(),
                    }),
                    None => Ok(message.get("result").cloned().unwrap_or(Value::Null)),
                };
                let _ = reply.send(outcome);
            }
            (Some("session/update"), None) => {
                if let Some(params) = message.get("params") {
                    let _ = updates.send(params.clone());
                }
            }
            (Some("session/request_permission"), Some(id)) => {
                let params = message.get("params").cloned().unwrap_or_default();
                let reply =
                    json!({"jsonrpc": "2.0", "id": id, "result": permission_outcome(&params)});
                let _ = writer.send(reply.to_string());
                if !permission_allowed(&params) {
                    let _ = updates.send(json!({
                        "update": {"sessionUpdate": "ccp_rejected_permission", "name": tool_call_name(&params["toolCall"])}
                    }));
                }
            }
            (Some(_), Some(id)) => {
                let reply = json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32601, "message": "method not supported by the client"}});
                let _ = writer.send(reply.to_string());
            }
            _ => {}
        }
    }
    let tail = last_bytes(&stderr.lock().unwrap(), 800).to_string();
    for (_, reply) in pending.lock().unwrap().drain() {
        let _ = reply.send(Err(RpcError {
            code: -1,
            message: format!("agy acp exited: {tail}"),
        }));
    }
}

/// The last `limit` bytes of `text`, starting on a char boundary.
fn last_bytes(text: &str, limit: usize) -> &str {
    let start = text.len().saturating_sub(limit);
    let start = (start..=text.len())
        .find(|&at| text.is_char_boundary(at))
        .unwrap_or(text.len());
    &text[start..]
}

pub fn tool_call_name(tool_call: &Value) -> String {
    tool_call
        .get("name")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            tool_call
                .get("title")
                .and_then(Value::as_str)
                .map(|title| title.strip_prefix("Run ").unwrap_or(title).to_string())
        })
        .unwrap_or_default()
}

fn permission_allowed(params: &Value) -> bool {
    tool_call_name(&params["toolCall"]).starts_with(BRIDGE_PREFIX)
}

fn permission_outcome(params: &Value) -> Value {
    let kind = if permission_allowed(params) {
        "allow_once"
    } else {
        "reject_once"
    };
    params
        .get("options")
        .and_then(Value::as_array)
        .and_then(|options| {
            options
                .iter()
                .find(|option| option.get("kind").and_then(Value::as_str) == Some(kind))
        })
        .and_then(|option| option.get("optionId"))
        .map(|id| json!({"outcome": {"outcome": "selected", "optionId": id}}))
        .unwrap_or_else(|| json!({"outcome": {"outcome": "cancelled"}}))
}

fn rpc_error(err: RpcError, what: &str) -> AgyError {
    if err.code == -32000
        || err
            .message
            .to_ascii_lowercase()
            .contains("authentication required")
    {
        return AgyError::new(
            AgyErrorKind::Auth,
            "Antigravity CLI is not signed in. Run `agy` in a terminal and sign in, then retry.",
        );
    }
    let kind = if err.message.contains("Unknown model") {
        AgyErrorKind::Unavailable
    } else {
        AgyErrorKind::Protocol
    };
    AgyError::new(
        kind,
        format!("{what} failed: {} ({})", err.message, err.code),
    )
}

struct SelectOption {
    id: String,
    current: Option<String>,
    values: Vec<String>,
    names: Vec<String>,
}

fn select_option(options: &Value, category: &str) -> Option<SelectOption> {
    let option = options.as_array()?.iter().find(|option| {
        option.get("type").and_then(Value::as_str) == Some("select")
            && (option.get("category").and_then(Value::as_str) == Some(category)
                || option.get("id").and_then(Value::as_str) == Some(category))
    })?;
    let entries: Vec<&Value> = option
        .get("options")
        .and_then(Value::as_array)?
        .iter()
        .flat_map(
            |entry| match entry.get("options").and_then(Value::as_array) {
                Some(group) => group.iter().collect::<Vec<_>>(),
                None => vec![entry],
            },
        )
        .collect();
    let text = |entry: &Value, key| entry.get(key).and_then(Value::as_str).map(str::to_string);
    Some(SelectOption {
        id: text(option, "id")?,
        current: text(option, "currentValue"),
        values: entries.iter().filter_map(|e| text(e, "value")).collect(),
        names: entries
            .iter()
            .filter_map(|e| text(e, "name").or_else(|| text(e, "value")))
            .collect(),
    })
}

/// The offered effort for a Claude Code effort: the same level, else the
/// nearest lower one, else the lowest offered.
pub fn closest_effort(wanted: &str, offered: &[String]) -> Option<String> {
    const ORDER: &[&str] = &["low", "medium", "high", "xhigh", "max"];
    if offered.iter().any(|value| value == wanted) {
        return Some(wanted.to_string());
    }
    let rank = ORDER.iter().position(|level| *level == wanted)?;
    ORDER[..rank]
        .iter()
        .rev()
        .find_map(|level| offered.iter().find(|value| value == level))
        .or_else(|| offered.first())
        .cloned()
}

#[derive(Debug, Clone)]
pub struct CatalogEntry {
    pub id: String,
    pub name: String,
    pub efforts: Vec<String>,
    pub default_effort: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn levels(values: &[&str]) -> Vec<String> {
        values.iter().map(|v| v.to_string()).collect()
    }

    #[test]
    fn last_bytes_never_splits_a_character() {
        assert_eq!(last_bytes("abc", 10), "abc");
        assert_eq!(last_bytes("aé", 1), "");
        assert_eq!(last_bytes("aéb", 2), "b");
    }

    #[test]
    fn effort_falls_back_to_the_nearest_lower_level() {
        let offered = levels(&["low", "medium", "high", "xhigh"]);
        assert_eq!(closest_effort("high", &offered).as_deref(), Some("high"));
        assert_eq!(closest_effort("max", &offered).as_deref(), Some("xhigh"));
        let three = levels(&["low", "medium", "high"]);
        assert_eq!(closest_effort("max", &three).as_deref(), Some("high"));
        assert_eq!(closest_effort("bogus", &three), None);
    }

    #[test]
    fn select_option_reads_flat_and_grouped_entries() {
        let options = json!([
            {"id": "model", "category": "model", "type": "select", "currentValue": "a",
             "options": [{"value": "a", "name": "A"}, {"group": "g", "options": [{"value": "b", "name": "B"}]}]}
        ]);
        let models = select_option(&options, "model").unwrap();
        assert_eq!(models.values, levels(&["a", "b"]));
        assert_eq!(models.names, levels(&["A", "B"]));
        assert_eq!(models.current.as_deref(), Some("a"));
    }

    #[test]
    fn permission_allows_only_bridged_tools() {
        let options = json!([
            {"optionId": "allow", "kind": "allow_once"},
            {"optionId": "deny", "kind": "reject_once"}
        ]);
        let bridged = json!({"toolCall": {"name": "mcp_ccp_Read"}, "options": options});
        assert_eq!(
            permission_outcome(&bridged),
            json!({"outcome": {"outcome": "selected", "optionId": "allow"}})
        );
        let native = json!({"toolCall": {"title": "Run run_command"}, "options": options});
        assert_eq!(
            permission_outcome(&native),
            json!({"outcome": {"outcome": "selected", "optionId": "deny"}})
        );
    }

    #[test]
    fn default_agent_commands_reveal_a_profile_leak() {
        let restricted = json!({"availableCommands": [{"name": "plan"}, {"name": "learn"}]});
        assert_eq!(default_agent_leak(&restricted), None);
        let leaked = json!({"availableCommands": [{"name": "plan"}, {"name": "swarm"}]});
        assert_eq!(default_agent_leak(&leaked).as_deref(), Some("swarm"));
    }

    #[test]
    fn child_env_drops_provider_credentials() {
        let env = vec![
            ("HOME".to_string(), "/h".to_string()),
            ("GEMINI_API_KEY".to_string(), "k".to_string()),
            (
                "GOOGLE_APPLICATION_CREDENTIALS".to_string(),
                "c".to_string(),
            ),
            ("LC_ALL".to_string(), "C".to_string()),
        ];
        let kept: Vec<String> = child_env(env.into_iter())
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        assert_eq!(kept, vec!["HOME", "LC_ALL"]);
    }
}

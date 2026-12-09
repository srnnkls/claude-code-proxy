//! Antigravity through Google's official CLI (`agy acp`).
//!
//! Each Claude Code conversation runs in its own `agy` session. Claude Code's
//! tools reach the model through a loopback MCP bridge; a tool call is held
//! open while Claude Code runs it, so the same `agy` turn continues with the
//! result.

pub mod acp;
pub mod bridge;
pub mod model;
pub mod prompt;
pub mod session;
pub mod sse;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::anyhow;
use async_trait::async_trait;
use axum::Json;
use axum::body::Body;
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use http::StatusCode;
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};

use self::acp::{Agy, AgyError, AgyErrorKind, child_env, ensure_profile};
use self::bridge::ParkedCall;
use self::model::ModelSpec;
use self::session::{Plan, Runtime, RuntimeConfig, Session, Stop, Turn};
use self::sse::{Usage, Writer};
use crate::anthropic::error::json_error;
use crate::anthropic::schema::{CountTokensResponse, MessagesRequest};
use crate::provider::{CliHandlers, Provider, RequestContext};
use crate::providers::translate_shared::{claude_background_fork_label, read_effort};

pub struct AntigravityProvider {
    runtime: Arc<Runtime>,
}

impl Default for AntigravityProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl AntigravityProvider {
    pub fn new() -> Self {
        Self {
            runtime: Arc::new(Runtime::new(runtime_config())),
        }
    }
}

/// `CCP_AGY_BIN` names the agy binary (default: `agy` on `PATH`, then
/// `~/.local/bin/agy`); `CCP_AGY_HOME` the proxy-owned agy profile (default:
/// `<config dir>/antigravity`); `CCP_AGY_KEEP_TRANSCRIPTS` keeps agy's
/// conversation copies for diagnosis.
fn runtime_config() -> RuntimeConfig {
    let env = |key| std::env::var(key).ok().filter(|value| !value.is_empty());
    RuntimeConfig {
        binary: env("CCP_AGY_BIN")
            .map(PathBuf::from)
            .unwrap_or_else(|| locate_agy(env("PATH").as_deref(), env("HOME").as_deref())),
        home: env("CCP_AGY_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| crate::paths::config_dir().join("antigravity")),
        keep_transcripts: env("CCP_AGY_KEEP_TRANSCRIPTS").is_some(),
    }
}

fn locate_agy(path: Option<&str>, home: Option<&str>) -> PathBuf {
    path.into_iter()
        .flat_map(std::env::split_paths)
        .map(|dir| dir.join("agy"))
        .find(|candidate| candidate.is_file())
        .or_else(|| home.map(|home| Path::new(home).join(".local/bin/agy")))
        .unwrap_or_else(|| PathBuf::from("agy"))
}

#[async_trait]
impl Provider for AntigravityProvider {
    fn name(&self) -> &'static str {
        "antigravity"
    }

    fn supported_models(&self) -> Vec<String> {
        model::advertised_models()
    }

    fn cli(&self) -> &'static dyn CliHandlers {
        &ANTIGRAVITY_CLI
    }

    async fn handle_messages(&self, body: MessagesRequest, ctx: RequestContext) -> Response {
        let raw_model = body.model.clone().unwrap_or_default();
        let requested_effort = match read_effort(&body) {
            Ok(effort) => effort.map(str::to_string),
            Err(err) => {
                return json_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    err.to_string(),
                );
            }
        };
        let Some(spec) = model::resolve(&raw_model, requested_effort.as_deref()) else {
            return json_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!(
                    "Model \"{raw_model}\" is not an Antigravity model; use gemini-<model> or agy/<model>"
                ),
            );
        };
        let fingerprint = prompt::fingerprint(&spec.model, spec.effort.as_deref(), &body);
        let conversation = ctx.session_id.clone().unwrap_or_default();
        // A Claude Code background fork resends another stream's transcript;
        // it runs on a session of its own that only its tool results continue.
        // So does a request without a session id.
        let plan = match claude_background_fork_label(&body) {
            Some(_) => Plan::Cold { ephemeral: true },
            None => self.runtime.claim(
                &conversation,
                &fingerprint,
                &body.messages,
                conversation.is_empty(),
            ),
        };
        log_plan(&plan, &body);
        if let Some(monitor) = ctx.monitor.as_ref() {
            monitor.upstream_started(&ctx.req_id);
        }

        let stream = body.stream;
        let (first_tx, first_rx) = oneshot::channel();
        let (tx, mut rx) = mpsc::unbounded_channel::<Bytes>();
        let (done_tx, done_rx) = oneshot::channel();
        let input = TurnInput {
            message_id: format!("msg_{}", uuid::Uuid::new_v4().simple()),
            input_tokens: estimate_input_tokens(&body),
            conversation,
            fingerprint,
            raw_model,
            spec,
            body,
        };
        tokio::spawn(run_turn(
            self.runtime.clone(),
            plan,
            input,
            Out {
                first: Some(first_tx),
                tx,
            },
            done_tx,
            ctx.clone(),
        ));

        match first_rx.await {
            Ok(Ok(())) => {}
            Ok(Err(err)) => return error_response(&err),
            Err(_) => {
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "api_error",
                    "antigravity: the turn ended without a response",
                );
            }
        }
        if stream {
            let body = Body::from_stream(futures_util::stream::unfold(rx, |mut rx| async move {
                rx.recv()
                    .await
                    .map(|chunk| (Ok::<Bytes, std::io::Error>(chunk), rx))
            }));
            let headers = [
                (http::header::CONTENT_TYPE, "text/event-stream"),
                (http::header::CACHE_CONTROL, "no-cache"),
                (http::header::CONNECTION, "keep-alive"),
            ];
            return (headers, body).into_response();
        }
        while rx.recv().await.is_some() {}
        match done_rx.await {
            Ok(message) => (StatusCode::OK, Json(message)).into_response(),
            Err(_) => json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                "antigravity: the turn ended without a message",
            ),
        }
    }

    async fn handle_count_tokens(&self, body: MessagesRequest, ctx: RequestContext) -> Response {
        let tokens = estimate_input_tokens(&body);
        if let Some(monitor) = ctx.monitor.as_ref() {
            monitor.usage_updated(&ctx.req_id, Some(tokens), None);
        }
        (
            StatusCode::OK,
            Json(CountTokensResponse {
                input_tokens: tokens,
            }),
        )
            .into_response()
    }
}

struct TurnInput {
    message_id: String,
    input_tokens: u64,
    conversation: String,
    fingerprint: String,
    raw_model: String,
    spec: ModelSpec,
    body: MessagesRequest,
}

/// The response channel. Nothing reaches the client until the first byte of
/// the message, so a failure before it still becomes an HTTP error status.
struct Out {
    first: Option<oneshot::Sender<Result<(), AgyError>>>,
    tx: mpsc::UnboundedSender<Bytes>,
}

impl Out {
    fn flush(&mut self, writer: &mut Writer) -> bool {
        let bytes = writer.take();
        if bytes.is_empty() {
            return true;
        }
        if let Some(first) = self.first.take() {
            let _ = first.send(Ok(()));
        }
        self.tx.send(Bytes::from(bytes)).is_ok()
    }

    fn fail(&mut self, writer: &mut Writer, err: AgyError) {
        match self.first.take() {
            Some(first) if !writer.started() => {
                let _ = first.send(Err(err));
            }
            first => {
                self.first = first;
                writer.error(
                    status_for(err.kind).1,
                    &format!("antigravity: {}", err.message),
                );
                self.flush(writer);
            }
        }
    }
}

async fn run_turn(
    runtime: Arc<Runtime>,
    plan: Plan,
    input: TurnInput,
    mut out: Out,
    done: oneshot::Sender<Value>,
    ctx: RequestContext,
) {
    let turn = Turn {
        conversation: &input.conversation,
        fingerprint: &input.fingerprint,
        model: &input.spec.model,
        effort: input.spec.effort.as_deref(),
        body: &input.body,
    };
    let messages = &input.body.messages;
    let mut writer = Writer::new(
        input.message_id.clone(),
        input.raw_model.clone(),
        input.input_tokens,
    );
    let mut session = match prepare(&runtime, plan, &turn).await {
        Ok(session) => session,
        Err(err) => {
            out.fail(&mut writer, err);
            return;
        }
    };

    let stop = session
        .pump(&mut writer, &mut |writer| out.flush(writer))
        .await;
    match stop {
        Stop::Tools(calls) => {
            let held: Vec<(String, ParkedCall)> = calls
                .into_iter()
                .map(|call| (format!("toolu_agy_{}", uuid::Uuid::new_v4().simple()), call))
                .collect();
            for (id, call) in &held {
                writer.tool_use(id, &call.name, &call.input);
            }
            writer.finish("tool_use", Usage::default());
            session.seen(messages);
            session.hold(held);
            // Claude Code answers message_stop with its next request, which
            // has to find the session.
            runtime.park(session);
            out.flush(&mut writer);
        }
        Stop::Ended { stop_reason, usage } => {
            writer.finish(&stop_reason, usage);
            session.seen(messages);
            if !session.ephemeral() {
                runtime.park(session);
            }
            out.flush(&mut writer);
        }
        Stop::Failed(err) => {
            session.cancel();
            drop(session);
            out.fail(&mut writer, err);
        }
    }
    let message = writer.message();
    if let Some(monitor) = ctx.monitor.as_ref() {
        monitor.usage_updated(
            &ctx.req_id,
            message
                .pointer("/usage/input_tokens")
                .and_then(Value::as_u64),
            message
                .pointer("/usage/output_tokens")
                .and_then(Value::as_u64),
        );
    }
    let _ = done.send(message);
}

/// The session this request streams from, with its prompt sent. A live
/// session that can no longer continue is replaced by a rebuilt one.
async fn prepare(runtime: &Runtime, plan: Plan, turn: &Turn<'_>) -> Result<Session, AgyError> {
    let messages = &turn.body.messages;
    let resumed = match plan {
        Plan::Cold { ephemeral } => return cold(runtime, turn, ephemeral).await,
        Plan::Warm(mut session) => session.continue_warm(messages).await.map(|()| session),
        Plan::Tools(mut session) => session.resume_tools(messages).await.map(|()| session),
    };
    match resumed {
        Ok(session) => Ok(*session),
        Err(err) => {
            let mut fields = serde_json::Map::new();
            fields.insert("error".into(), err.message.clone().into());
            crate::logging::create_logger("antigravity").warn("antigravity_rebuild", Some(fields));
            cold(runtime, turn, false).await
        }
    }
}

async fn cold(runtime: &Runtime, turn: &Turn<'_>, ephemeral: bool) -> Result<Session, AgyError> {
    let mut session = runtime.open(turn, ephemeral).await?;
    session
        .deliver(prompt::cold_prompt(&turn.body.messages))
        .await?;
    Ok(session)
}

fn log_plan(plan: &Plan, body: &MessagesRequest) {
    let outcome = match plan {
        Plan::Cold { ephemeral: true } => "ephemeral",
        Plan::Cold { ephemeral: false } => "cold",
        Plan::Warm(_) => "warm",
        Plan::Tools(_) => "tool_results",
    };
    let mut fields = serde_json::Map::new();
    fields.insert("outcome".into(), outcome.into());
    fields.insert("messages".into(), body.messages.len().into());
    crate::logging::create_logger("antigravity").info("antigravity_session", Some(fields));
}

fn estimate_input_tokens(body: &MessagesRequest) -> u64 {
    let size = serde_json::to_string(&body.messages).map_or(0, |text| text.len())
        + prompt::system_text(body).map_or(0, |text| text.len())
        + body
            .extra
            .get("tools")
            .map_or(0, |tools| tools.to_string().len());
    (size / 4).max(1) as u64
}

fn status_for(kind: AgyErrorKind) -> (StatusCode, &'static str) {
    match kind {
        AgyErrorKind::Auth => (StatusCode::UNAUTHORIZED, "authentication_error"),
        AgyErrorKind::Unavailable => (StatusCode::BAD_REQUEST, "invalid_request_error"),
        AgyErrorKind::RateLimited => (StatusCode::TOO_MANY_REQUESTS, "rate_limit_error"),
        AgyErrorKind::Spawn | AgyErrorKind::Profile => {
            (StatusCode::INTERNAL_SERVER_ERROR, "api_error")
        }
        AgyErrorKind::Protocol | AgyErrorKind::Timeout | AgyErrorKind::Exited => {
            (StatusCode::BAD_GATEWAY, "api_error")
        }
    }
}

fn error_response(err: &AgyError) -> Response {
    let (status, kind) = status_for(err.kind);
    json_error(status, kind, format!("antigravity: {}", err.message))
}

pub(crate) struct AntigravityCli;

impl CliHandlers for AntigravityCli {
    fn login(&self) -> anyhow::Result<()> {
        println!(
            "Sign in with the Antigravity CLI: run `agy` in a terminal and log in with Google."
        );
        Ok(())
    }

    fn device(&self) -> anyhow::Result<()> {
        Err(anyhow!(
            "antigravity: device login is not supported; run `agy` and sign in"
        ))
    }

    fn status(&self) -> anyhow::Result<()> {
        let config = runtime_config();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let profile = ensure_profile(&config.home).map_err(|err| anyhow!(err.message))?;
            let (mut agy, _updates) = Agy::start(
                &config.binary,
                &profile,
                child_env(std::env::vars()),
                config.keep_transcripts,
            )
            .await
            .map_err(|err| anyhow!(err.message))?;
            println!("agy: {}", config.binary.display());
            println!("ACP agent: {}", agy.agent_label());
            let catalog = agy.catalog(&profile.workspace).await;
            agy.close().await;
            match catalog {
                Ok(entries) => {
                    println!("signed in: yes");
                    for entry in entries {
                        println!(
                            "model {}{} — {}; efforts: {} (default {})",
                            model::MODEL_PREFIX,
                            entry.id,
                            entry.name,
                            match entry.efforts.is_empty() {
                                true => "none".to_string(),
                                false => entry.efforts.join(", "),
                            },
                            entry.default_effort.as_deref().unwrap_or("n/a"),
                        );
                    }
                }
                Err(err) if err.kind == AgyErrorKind::Auth => {
                    println!("signed in: no");
                    return Err(anyhow!("Not authenticated"));
                }
                Err(err) => return Err(anyhow!(err.message)),
            }
            println!("profile: {}", config.home.display());
            Ok(())
        })
    }

    fn logout(&self) -> anyhow::Result<()> {
        println!(
            "Sign out in the Antigravity CLI (`agy`); the proxy stores no Antigravity credentials."
        );
        Ok(())
    }
}

pub(crate) static ANTIGRAVITY_CLI: AntigravityCli = AntigravityCli;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agy_is_found_on_path_before_the_installer_default() {
        let dir = std::env::temp_dir().join(format!("ccp-agy-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("agy"), "").unwrap();
        assert_eq!(locate_agy(dir.to_str(), Some("/home/x")), dir.join("agy"));
        assert_eq!(
            locate_agy(Some("/nonexistent"), Some("/home/x")),
            PathBuf::from("/home/x/.local/bin/agy")
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn errors_map_to_retryable_statuses() {
        assert_eq!(
            status_for(AgyErrorKind::RateLimited).0,
            StatusCode::TOO_MANY_REQUESTS
        );
        assert_eq!(status_for(AgyErrorKind::Auth).0, StatusCode::UNAUTHORIZED);
        assert_eq!(
            status_for(AgyErrorKind::Unavailable).0,
            StatusCode::BAD_REQUEST
        );
    }
}

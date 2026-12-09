//! Loopback MCP server (streamable HTTP, JSON responses) that declares
//! Claude Code's tools to agy.
//!
//! The bridge executes nothing. A `tools/call` is parked: its HTTP response
//! stays open until the session settles it with the result Claude Code
//! produced, exactly once.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use rand::RngCore;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::{mpsc, oneshot};

use super::prompt::{BRIDGE_PREFIX, BRIDGE_SERVER};

/// Gemini function names allow `[A-Za-z0-9_.-]` up to 64 characters,
/// including agy's `mcp_<server>_` prefix.
const MAX_NAME: usize = 64 - BRIDGE_PREFIX.len();

#[derive(Debug, Clone, PartialEq)]
pub struct BridgeTool {
    pub name: String,
    pub mcp_name: String,
    pub description: String,
    pub input_schema: Value,
}

#[derive(Debug)]
pub struct ParkedCall {
    pub name: String,
    pub input: Value,
    reply: oneshot::Sender<Value>,
}

impl ParkedCall {
    pub fn settle(self, result: Value) {
        let _ = self.reply.send(result);
    }

    pub fn fail(self, text: &str) {
        self.settle(json!({"content": [{"type": "text", "text": text}], "isError": true}));
    }
}

#[cfg(test)]
impl ParkedCall {
    pub fn test(name: &str) -> (Self, oneshot::Receiver<Value>) {
        let (reply, settled) = oneshot::channel();
        let call = Self {
            name: name.to_string(),
            input: json!({}),
            reply,
        };
        (call, settled)
    }
}

/// Claude Code tool name to its MCP name: unchanged when valid, otherwise
/// sanitized with a hash suffix.
pub fn mcp_name_for(name: &str) -> String {
    let valid = name
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'));
    if valid && name.len() <= MAX_NAME {
        return name.to_string();
    }
    let hash = format!("{:x}", Sha256::digest(name.as_bytes()));
    let mut sanitized: String = name
        .chars()
        .map(
            |c| match c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-') {
                true => c,
                false => '_',
            },
        )
        .collect();
    if !sanitized
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
    {
        sanitized.insert(0, '_');
    }
    sanitized.truncate(MAX_NAME - 9);
    format!("{sanitized}_{}", &hash[..8])
}

/// Claude Code's client tools as MCP declarations. Server tools (web search,
/// code execution) carry no input schema and stay with Anthropic.
pub fn project_tools(tools: Option<&Value>) -> Result<Vec<BridgeTool>, String> {
    let mut seen: BTreeMap<String, String> = BTreeMap::new();
    let mut out = Vec::new();
    for tool in tools.and_then(Value::as_array).into_iter().flatten() {
        let Some(schema) = tool.get("input_schema") else {
            continue;
        };
        let name = tool
            .get("name")
            .and_then(Value::as_str)
            .ok_or("a Claude Code tool has no name")?;
        if schema.get("type").and_then(Value::as_str) != Some("object") {
            return Err(format!(
                "Claude Code tool \"{name}\" input schema must be a JSON object schema for MCP"
            ));
        }
        let mcp_name = mcp_name_for(name);
        if let Some(clash) = seen.insert(mcp_name.clone(), name.to_string()) {
            return Err(format!(
                "Claude Code tools \"{clash}\" and \"{name}\" map to the same MCP name \"{mcp_name}\""
            ));
        }
        out.push(BridgeTool {
            name: name.to_string(),
            mcp_name,
            description: tool
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            input_schema: schema.clone(),
        });
    }
    Ok(out)
}

struct Shared {
    authorization: String,
    tools: Vec<BridgeTool>,
    by_mcp_name: HashMap<String, String>,
    calls: mpsc::UnboundedSender<ParkedCall>,
}

pub struct ToolBridge {
    url: String,
    authorization: String,
    shutdown: Option<oneshot::Sender<()>>,
}

impl ToolBridge {
    pub async fn start(
        tools: Vec<BridgeTool>,
        calls: mpsc::UnboundedSender<ParkedCall>,
    ) -> std::io::Result<Self> {
        let mut token = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut token);
        let authorization = format!("Bearer {}", hex_string(&token));
        let shared = Arc::new(Shared {
            authorization: authorization.clone(),
            by_mcp_name: tools
                .iter()
                .map(|tool| (tool.mcp_name.clone(), tool.name.clone()))
                .collect(),
            tools,
            calls,
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let url = format!("http://{}/mcp", listener.local_addr()?);
        let app = Router::new()
            .route("/mcp", post(handle).get(not_allowed).delete(session_end))
            .with_state(shared);
        let (shutdown, stopped) = oneshot::channel::<()>();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = stopped.await;
                })
                .await;
        });
        Ok(Self {
            url,
            authorization,
            shutdown: Some(shutdown),
        })
    }

    /// The `mcpServers` entry for `session/new`.
    pub fn mcp_server(&self) -> Value {
        json!({
            "type": "http",
            "name": BRIDGE_SERVER,
            "url": self.url,
            "headers": [{"name": "Authorization", "value": self.authorization}]
        })
    }
}

impl Drop for ToolBridge {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
    }
}

async fn not_allowed() -> StatusCode {
    StatusCode::METHOD_NOT_ALLOWED
}

async fn session_end() -> StatusCode {
    StatusCode::OK
}

async fn handle(State(shared): State<Arc<Shared>>, headers: HeaderMap, body: Bytes) -> Response {
    let presented = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    if !constant_time_eq(presented.as_bytes(), shared.authorization.as_bytes()) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    let Ok(request) = serde_json::from_slice::<Value>(&body) else {
        return rpc_response(Value::Null, Err((-32700, "parse error".into())));
    };
    let Some(id) = request.get("id").cloned() else {
        return StatusCode::ACCEPTED.into_response();
    };
    let method = request.get("method").and_then(Value::as_str).unwrap_or("");
    let params = request.get("params").cloned().unwrap_or_default();
    let outcome = match method {
        "initialize" => Ok(json!({
            "protocolVersion": params.get("protocolVersion").cloned().unwrap_or(json!("2025-06-18")),
            "capabilities": {"tools": {"listChanged": false}},
            "serverInfo": {"name": "claude-code-proxy", "version": env!("CARGO_PKG_VERSION")}
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({
            "tools": shared.tools.iter().map(|tool| json!({
                "name": tool.mcp_name,
                "description": tool.description,
                "inputSchema": tool.input_schema,
                "_meta": {"antigravity/alwaysLoad": true}
            })).collect::<Vec<_>>()
        })),
        "tools/call" => Ok(park(&shared, &params).await),
        _ => Err((-32601, format!("method not found: {method}"))),
    };
    rpc_response(id, outcome)
}

async fn park(shared: &Shared, params: &Value) -> Value {
    let error =
        |text: String| json!({"content": [{"type": "text", "text": text}], "isError": true});
    let requested = params.get("name").and_then(Value::as_str).unwrap_or("");
    let Some(name) = shared.by_mcp_name.get(requested) else {
        return error(format!("Unknown Claude Code tool \"{requested}\"."));
    };
    let input = match params.get("arguments") {
        None | Some(Value::Null) => json!({}),
        Some(args @ Value::Object(_)) => args.clone(),
        Some(_) => return error(format!("Arguments for \"{name}\" must be a JSON object.")),
    };
    let (reply, settled) = oneshot::channel();
    let call = ParkedCall {
        name: name.clone(),
        input,
        reply,
    };
    if shared.calls.send(call).is_err() {
        return error("The Claude Code session ended before this tool call was made.".into());
    }
    settled.await.unwrap_or_else(|_| {
        error("The Claude Code session ended before this tool call completed.".into())
    })
}

fn rpc_response(id: Value, outcome: Result<Value, (i64, String)>) -> Response {
    let body = match outcome {
        Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
        Err((code, message)) => {
            json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
        }
    };
    (
        [(header::CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
        .into_response()
}

fn hex_string(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_names_pass_and_others_are_sanitized_with_a_hash() {
        assert_eq!(mcp_name_for("Read"), "Read");
        let long = format!("mcp__plugin__{}", "x".repeat(80));
        let mapped = mcp_name_for(&long);
        assert!(mapped.len() <= MAX_NAME);
        assert_ne!(mapped, mcp_name_for(&format!("{long}y")));
        assert!(mcp_name_for("9lives").starts_with("_9lives_"));
        assert!(mcp_name_for("a b").starts_with("a_b_"));
    }

    #[test]
    fn projection_skips_server_tools_and_rejects_clashes() {
        let tools = json!([
            {"name": "Read", "description": "Read a file", "input_schema": {"type": "object"}},
            {"type": "web_search_20250305", "name": "web_search"}
        ]);
        let projected = project_tools(Some(&tools)).unwrap();
        assert_eq!(projected.len(), 1);
        assert_eq!(projected[0].mcp_name, "Read");

        let clash = json!([
            {"name": "a b", "input_schema": {"type": "object"}},
            {"name": "a b", "input_schema": {"type": "object"}}
        ]);
        assert!(
            project_tools(Some(&clash))
                .unwrap_err()
                .contains("same MCP name")
        );
    }

    async fn post_mcp(bridge: &ToolBridge, auth: &str, body: Value) -> reqwest::Response {
        let url = bridge.mcp_server()["url"].as_str().unwrap().to_string();
        reqwest::Client::new()
            .post(url)
            .header("authorization", auth)
            .json(&body)
            .send()
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn a_call_stays_open_until_the_session_settles_it() {
        let tools = project_tools(Some(&json!([
            {"name": "Read", "description": "", "input_schema": {"type": "object"}}
        ])))
        .unwrap();
        let (calls_tx, mut calls) = mpsc::unbounded_channel();
        let bridge = ToolBridge::start(tools, calls_tx).await.unwrap();
        let auth = bridge.mcp_server()["headers"][0]["value"]
            .as_str()
            .unwrap()
            .to_string();

        let denied = post_mcp(
            &bridge,
            "Bearer nope",
            json!({"jsonrpc": "2.0", "id": 1, "method": "ping"}),
        )
        .await;
        assert_eq!(denied.status(), 401);

        let listed: Value = post_mcp(
            &bridge,
            &auth,
            json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        )
        .await
        .json()
        .await
        .unwrap();
        assert_eq!(listed["result"]["tools"][0]["name"], "Read");

        let call = tokio::spawn({
            let auth = auth.clone();
            let url = bridge.mcp_server()["url"].as_str().unwrap().to_string();
            async move {
                reqwest::Client::new()
                    .post(url)
                    .header("authorization", auth)
                    .json(&json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                        "params": {"name": "Read", "arguments": {"file_path": "a"}}}))
                    .send()
                    .await
                    .unwrap()
                    .json::<Value>()
                    .await
                    .unwrap()
            }
        });
        let parked = calls.recv().await.unwrap();
        assert_eq!(parked.name, "Read");
        assert_eq!(parked.input, json!({"file_path": "a"}));
        assert!(!call.is_finished());
        parked.settle(json!({"content": [{"type": "text", "text": "ok"}], "isError": false}));
        let answered = call.await.unwrap();
        assert_eq!(answered["id"], 3);
        assert_eq!(answered["result"]["content"][0]["text"], "ok");
    }
}

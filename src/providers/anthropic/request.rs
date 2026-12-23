use bytes::Bytes;
use serde_json::Value;

use crate::providers::translate_shared::{self, ForeignReasoning, previous_reasoning_text};

pub(super) fn resolve_model(model: &str) -> &str {
    match model {
        "haiku" => "claude-haiku-4-5",
        "sonnet" => "claude-sonnet-5",
        "opus" => "claude-opus-5",
        "fable" => "claude-fable-5",
        _ => model,
    }
}

/// Preserve the original bytes unless a local alias or foreign reasoning needs
/// translation. Unknown Anthropic fields and native signatures remain intact.
pub(super) fn prepare_body(raw: Bytes, model: &str) -> Result<Bytes, serde_json::Error> {
    prepare_body_with_unsigned_policy(raw, model, true)
}

pub(crate) fn prepare_body_preserving_unsigned_thinking(
    raw: Bytes,
    model: &str,
) -> Result<Bytes, serde_json::Error> {
    prepare_body_with_unsigned_policy(raw, model, false)
}

/// Moves unsigned thinking, the target model's own, into the user message that
/// follows. Models copy the tag into their replies when it stays in their turn.
pub(crate) fn prepare_body_moving_unsigned_thinking_to_user_text(
    raw: Bytes,
    model: &str,
) -> Result<Bytes, serde_json::Error> {
    let mut document: Value = serde_json::from_slice(&raw)?;
    if let Some(messages) = document.get_mut("messages").and_then(Value::as_array_mut) {
        for index in 1..messages.len() {
            let (earlier, later) = messages.split_at_mut(index);
            move_unsigned_thinking(&mut earlier[index - 1], &mut later[0]);
        }
    }
    prepare_body_preserving_unsigned_thinking(serde_json::to_vec(&document)?.into(), model)
}

fn move_unsigned_thinking(turn: &mut Value, reply: &mut Value) {
    let role = |message: &Value, role| message.get("role").and_then(Value::as_str) == Some(role);
    if !role(turn, "assistant") || !role(reply, "user") {
        return;
    }
    let (Some(blocks), Some(content)) = (
        turn.get_mut("content").and_then(Value::as_array_mut),
        reply.get_mut("content"),
    ) else {
        return;
    };
    let reasoning: Vec<Value> = blocks
        .iter()
        .filter_map(unsigned_thinking)
        .map(|thinking| text_block(&previous_reasoning_text(thinking)))
        .collect();
    if reasoning.is_empty() {
        return;
    }
    if let Some(text) = content.as_str() {
        *content = Value::Array(vec![text_block(text)]);
    }
    let Some(reply_blocks) = content.as_array_mut() else {
        return;
    };
    let after_tool_results = reply_blocks
        .iter()
        .rposition(|block| block.get("type").and_then(Value::as_str) == Some("tool_result"))
        .map_or(0, |last| last + 1);
    let leaves_other_blocks = reasoning.len() < blocks.len();
    reply_blocks.splice(after_tool_results..after_tool_results, reasoning);
    if leaves_other_blocks {
        blocks.retain(|block| unsigned_thinking(block).is_none());
    }
}

fn text_block(text: &str) -> Value {
    serde_json::json!({"type": "text", "text": text})
}

fn unsigned_thinking(block: &Value) -> Option<&str> {
    let signature = block.get("signature").and_then(Value::as_str);
    if block.get("type").and_then(Value::as_str) != Some("thinking")
        || signature.is_some_and(|signature| !signature.is_empty())
    {
        return None;
    }
    block
        .get("thinking")
        .and_then(Value::as_str)
        .filter(|thinking| !thinking.trim().is_empty())
}

fn prepare_body_with_unsigned_policy(
    raw: Bytes,
    model: &str,
    rewrite_unsigned: bool,
) -> Result<Bytes, serde_json::Error> {
    prepare_body_with_policies(
        raw,
        model,
        rewrite_unsigned,
        translate_shared::foreign_reasoning(),
    )
}

fn prepare_body_with_policies(
    raw: Bytes,
    model: &str,
    rewrite_unsigned: bool,
    policy: ForeignReasoning,
) -> Result<Bytes, serde_json::Error> {
    let mut document: Value = serde_json::from_slice(&raw)?;
    let mut changed = document.get("model").and_then(Value::as_str) != Some(model);
    if changed {
        document["model"] = Value::String(model.to_owned());
    }
    if let Some(messages) = document.get_mut("messages").and_then(Value::as_array_mut) {
        for message in messages {
            if message.get("role").and_then(Value::as_str) != Some("assistant") {
                continue;
            }
            if let Some(blocks) = message.get_mut("content").and_then(Value::as_array_mut) {
                let foreign = blocks
                    .iter()
                    .filter(|block| foreign_reasoning(block, rewrite_unsigned).is_some())
                    .count();
                let drop_foreign = !policy.carries() && foreign < blocks.len();
                if drop_foreign {
                    blocks.retain(|block| foreign_reasoning(block, rewrite_unsigned).is_none());
                    changed |= foreign > 0;
                    continue;
                }
                for block in blocks {
                    if let Some(text) = foreign_reasoning(block, rewrite_unsigned) {
                        *block = serde_json::json!({"type": "text", "text": previous_reasoning_text(text)});
                        changed = true;
                    }
                }
            }
        }
    }
    if changed {
        serde_json::to_vec(&document).map(Bytes::from)
    } else {
        Ok(raw)
    }
}

fn foreign_reasoning(block: &Value, rewrite_unsigned: bool) -> Option<&str> {
    if block.get("type").and_then(Value::as_str) != Some("thinking") {
        return None;
    }
    match block.get("signature").and_then(Value::as_str) {
        Some(signature) if !signature.is_empty() && !is_proxy_signature(signature) => return None,
        Some(signature) if signature.is_empty() && !rewrite_unsigned => return None,
        None if !rewrite_unsigned => return None,
        _ => {}
    }
    block.get("thinking").and_then(Value::as_str)
}

fn is_proxy_signature(signature: &str) -> bool {
    translate_shared::reasoning_signature_owner(signature).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn encoded_kimi_reasoning_is_not_mistaken_for_anthropic_thinking() {
        let signature =
            crate::providers::kimi::translate::signature::make_thinking_signature("msg_1", 2);
        let raw = Bytes::from(json!({"model":"claude-opus-5", "messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"Kimi summary","signature":signature}]}]}).to_string());
        let document: Value =
            serde_json::from_slice(&prepare_body(raw, "claude-opus-5").unwrap()).unwrap();
        assert_eq!(
            document["messages"][0]["content"][0],
            json!({"type":"text","text":previous_reasoning_text("Kimi summary")})
        );
    }

    #[test]
    fn encoded_opencode_reasoning_is_not_mistaken_for_anthropic_thinking() {
        let raw = Bytes::from(
            json!({
                "model": "claude-opus-5",
                "messages": [{
                    "role": "assistant",
                    "content": [{
                        "type": "thinking",
                        "thinking": "OpenCode summary",
                        "signature": "Y2NwOm9wZW5jb2RlOnYxOm1zZ18xOjA"
                    }]
                }]
            })
            .to_string(),
        );
        let document: Value =
            serde_json::from_slice(&prepare_body(raw, "claude-opus-5").unwrap()).unwrap();
        assert_eq!(
            document["messages"][0]["content"][0],
            json!({"type":"text","text":previous_reasoning_text("OpenCode summary")})
        );
    }

    #[test]
    fn preserving_unsigned_thinking_still_rewrites_proxy_signatures() {
        let raw = Bytes::from(json!({
            "model": "deepseek-flash",
            "messages": [{
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "native", "signature": ""},
                    {"type": "thinking", "thinking": "foreign", "signature": "ccp:codex:v1:opaque"}
                ]
            }]
        }).to_string());
        let document: Value = serde_json::from_slice(
            &prepare_body_preserving_unsigned_thinking(raw, "deepseek-flash").unwrap(),
        )
        .unwrap();
        assert_eq!(document["messages"][0]["content"][0]["type"], "thinking");
        assert_eq!(
            document["messages"][0]["content"][1],
            json!({"type":"text","text":previous_reasoning_text("foreign")})
        );
    }

    fn moved_to_user_text(messages: Value) -> Value {
        let raw = Bytes::from(json!({"model": "deepseek-flash", "messages": messages}).to_string());
        let prepared =
            prepare_body_moving_unsigned_thinking_to_user_text(raw, "deepseek-flash").unwrap();
        let mut document: Value = serde_json::from_slice(&prepared).unwrap();
        document["messages"].take()
    }

    #[test]
    fn unsigned_thinking_moves_behind_the_tool_results_that_follow() {
        let tool_use = json!({"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {}});
        let tool_result = json!({"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok"});
        let reminder = json!({"type": "text", "text": "reminder"});
        assert_eq!(
            moved_to_user_text(json!([
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "empty signature", "signature": ""},
                    {"type": "thinking", "thinking": "null signature", "signature": null},
                    {"type": "thinking", "thinking": "no signature"},
                    {"type": "thinking", "thinking": "", "signature": ""},
                    {"type": "thinking", "thinking": "signed", "signature": "opaque"},
                    tool_use
                ]},
                {"role": "user", "content": [tool_result, reminder]}
            ])),
            json!([
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "", "signature": ""},
                    {"type": "thinking", "thinking": "signed", "signature": "opaque"},
                    tool_use
                ]},
                {"role": "user", "content": [
                    tool_result,
                    {"type": "text", "text": previous_reasoning_text("empty signature")},
                    {"type": "text", "text": previous_reasoning_text("null signature")},
                    {"type": "text", "text": previous_reasoning_text("no signature")},
                    reminder
                ]}
            ])
        );
    }

    #[test]
    fn unsigned_thinking_moves_before_a_plain_user_message() {
        assert_eq!(
            moved_to_user_text(json!([
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "own", "signature": ""},
                    {"type": "text", "text": "answer"}
                ]},
                {"role": "user", "content": "next question"}
            ])),
            json!([
                {"role": "assistant", "content": [{"type": "text", "text": "answer"}]},
                {"role": "user", "content": [
                    {"type": "text", "text": previous_reasoning_text("own")},
                    {"type": "text", "text": "next question"}
                ]}
            ])
        );
    }

    #[test]
    fn moving_unsigned_thinking_never_empties_an_assistant_turn() {
        let thinking_only = json!({"role": "assistant", "content": [
            {"type": "thinking", "thinking": "own", "signature": ""}
        ]});
        assert_eq!(
            moved_to_user_text(json!([
                thinking_only,
                {"role": "user", "content": "continue"},
                thinking_only
            ])),
            json!([
                thinking_only,
                {"role": "user", "content": [
                    {"type": "text", "text": previous_reasoning_text("own")},
                    {"type": "text", "text": "continue"}
                ]},
                thinking_only
            ])
        );
    }

    #[test]
    fn dropping_removes_foreign_reasoning_and_keeps_the_rest_of_the_turn() {
        let raw = Bytes::from(json!({"model":"claude-opus-5", "messages":[{"role":"assistant","content":[
            {"type":"thinking","thinking":"summary","signature":"ccp:codex:v1:cnNfMQ:encrypted"},
            {"type":"thinking","thinking":"native","signature":"opaque"},
            {"type":"tool_use","id":"call1","name":"Read","input":{"path":"x"}}
        ]}]}).to_string());
        let document: Value = serde_json::from_slice(
            &prepare_body_with_policies(raw, "claude-opus-5", true, ForeignReasoning::Drop)
                .unwrap(),
        )
        .unwrap();
        let blocks = document["messages"][0]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["signature"], "opaque");
        assert_eq!(blocks[1]["type"], "tool_use");
        assert!(!document.to_string().contains("previous_reasoning"));
    }

    #[test]
    fn dropping_never_empties_an_assistant_turn() {
        let raw = Bytes::from(json!({"model":"claude-opus-5", "messages":[{"role":"assistant","content":[
            {"type":"thinking","thinking":"only block","signature":"ccp:codex:v1:cnNfMQ:encrypted"}
        ]}]}).to_string());
        let document: Value = serde_json::from_slice(
            &prepare_body_with_policies(raw, "claude-opus-5", true, ForeignReasoning::Drop)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            document["messages"][0]["content"][0],
            json!({"type":"text","text":previous_reasoning_text("only block")})
        );
    }

    #[test]
    fn native_requests_preserve_exact_bytes_and_unknown_fields() {
        let raw = Bytes::from_static(br#"{ "model":"claude-opus-5", "future":true, "messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"native","signature":"opaque"},{"type":"redacted_thinking","data":"encrypted"},{"type":"future_block","value":12}]}] }"#);
        assert_eq!(prepare_body(raw.clone(), "claude-opus-5").unwrap(), raw);
    }

    #[test]
    fn foreign_reasoning_becomes_text_without_disturbing_tool_history() {
        let mut document = json!({"model":"claude-opus-5", "messages":[{"role":"assistant", "content":[
            {"type":"thinking","thinking":"unsigned","signature":""},
            {"type":"thinking","thinking":"summary","signature":"ccp:codex:v1:cnNfMQ:encrypted"},
            {"type":"thinking","thinking":"native","signature":"opaque"},
            {"type":"redacted_thinking","data":"opaque"},
            {"type":"tool_use","id":"call1","name":"Read","input":{"path":"x"}}
        ]}, {"role":"user","content":[{"type":"tool_result","tool_use_id":"call1","content":"value"}]}]});
        let raw = Bytes::from(serde_json::to_vec(&document).unwrap());
        let result: Value =
            serde_json::from_slice(&prepare_body(raw, "claude-opus-5").unwrap()).unwrap();
        for (index, summary) in [(0, "unsigned"), (1, "summary")] {
            document["messages"][0]["content"][index] =
                json!({"type":"text","text":previous_reasoning_text(summary)});
        }
        assert_eq!(result, document);
        assert!(!result.to_string().contains("ccp:codex"));
    }

    #[test]
    fn model_rewrite_preserves_native_reasoning_and_is_idempotent() {
        let raw = Bytes::from_static(br#"{"model":"opus[1m]","messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"native","signature":"opaque"}]}]}"#);
        let prepared = prepare_body(raw, resolve_model("opus")).unwrap();
        let document: Value = serde_json::from_slice(&prepared).unwrap();
        assert_eq!(document["model"], "claude-opus-5");
        assert_eq!(document["messages"][0]["content"][0]["signature"], "opaque");
        assert_eq!(
            prepare_body(prepared.clone(), "claude-opus-5").unwrap(),
            prepared
        );
    }
}

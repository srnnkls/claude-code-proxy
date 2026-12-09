//! Anthropic Messages stream for one Claude Code request, built from agy
//! session updates. The same writer also keeps the message for clients that
//! did not ask for a stream.

use base64::Engine;
use serde_json::{Value, json};

use crate::anthropic::sse::encode_sse_event;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Open {
    Text,
    Thinking,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    pub output_tokens: u64,
    pub cache_read_input_tokens: u64,
}

pub struct Writer {
    message_id: String,
    model: String,
    input_tokens: u64,
    started: bool,
    open: Option<Open>,
    blocks: Vec<Value>,
    pending: Vec<u8>,
    stop_reason: Option<String>,
    usage: Usage,
}

impl Writer {
    pub fn new(message_id: String, model: String, input_tokens: u64) -> Self {
        Self {
            message_id,
            model,
            input_tokens,
            started: false,
            open: None,
            blocks: Vec::new(),
            pending: Vec::new(),
            stop_reason: None,
            usage: Usage::default(),
        }
    }

    /// Whether any byte of the message has been produced.
    pub fn started(&self) -> bool {
        self.started
    }

    /// Whether the message holds any content block.
    pub fn has_content(&self) -> bool {
        !self.blocks.is_empty()
    }

    pub fn take(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.pending)
    }

    pub fn text(&mut self, text: &str) {
        self.append(Open::Text, text);
    }

    pub fn thinking(&mut self, text: &str) {
        self.append(Open::Thinking, text);
    }

    pub fn tool_use(&mut self, id: &str, name: &str, input: &Value) {
        self.close_block();
        self.start();
        let index = self.blocks.len();
        self.event(
            "content_block_start",
            json!({"type": "content_block_start", "index": index,
                   "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}}}),
        );
        self.event(
            "content_block_delta",
            json!({"type": "content_block_delta", "index": index,
                   "delta": {"type": "input_json_delta", "partial_json": input.to_string()}}),
        );
        self.event(
            "content_block_stop",
            json!({"type": "content_block_stop", "index": index}),
        );
        self.blocks
            .push(json!({"type": "tool_use", "id": id, "name": name, "input": input}));
    }

    pub fn finish(&mut self, stop_reason: &str, usage: Usage) {
        self.close_block();
        self.start();
        self.stop_reason = Some(stop_reason.to_string());
        self.usage = usage;
        self.event(
            "message_delta",
            json!({"type": "message_delta",
                   "delta": {"stop_reason": stop_reason, "stop_sequence": null},
                   "usage": self.usage_value()}),
        );
        self.event("message_stop", json!({"type": "message_stop"}));
    }

    pub fn error(&mut self, error_type: &str, message: &str) {
        self.event(
            "error",
            json!({"type": "error", "error": {"type": error_type, "message": message}}),
        );
    }

    /// The finished message as a non-streaming Messages response.
    pub fn message(&self) -> Value {
        json!({
            "id": self.message_id,
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": self.blocks,
            "stop_reason": self.stop_reason,
            "stop_sequence": null,
            "usage": self.usage_value(),
        })
    }

    fn usage_value(&self) -> Value {
        json!({
            "input_tokens": self.input_tokens,
            "output_tokens": self.usage.output_tokens,
            "cache_read_input_tokens": self.usage.cache_read_input_tokens,
            "cache_creation_input_tokens": 0,
        })
    }

    fn start(&mut self) {
        if self.started {
            return;
        }
        self.started = true;
        self.event(
            "message_start",
            json!({"type": "message_start", "message": {
                "id": self.message_id, "type": "message", "role": "assistant",
                "model": self.model, "content": [], "stop_reason": null, "stop_sequence": null,
                "usage": {"input_tokens": self.input_tokens, "output_tokens": 0,
                          "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
            }}),
        );
    }

    fn append(&mut self, kind: Open, text: &str) {
        if text.is_empty() {
            return;
        }
        if self.open != Some(kind) {
            self.close_block();
            self.start();
            let index = self.blocks.len();
            let (block, stored) = match kind {
                Open::Text => (
                    json!({"type": "text", "text": ""}),
                    json!({"type": "text", "text": ""}),
                ),
                Open::Thinking => (
                    json!({"type": "thinking", "thinking": ""}),
                    json!({"type": "thinking", "thinking": "", "signature": self.signature(index)}),
                ),
            };
            self.event(
                "content_block_start",
                json!({"type": "content_block_start", "index": index, "content_block": block}),
            );
            self.blocks.push(stored);
            self.open = Some(kind);
        }
        let index = self.blocks.len() - 1;
        let (delta, field) = match kind {
            Open::Text => (json!({"type": "text_delta", "text": text}), "text"),
            Open::Thinking => (
                json!({"type": "thinking_delta", "thinking": text}),
                "thinking",
            ),
        };
        self.event(
            "content_block_delta",
            json!({"type": "content_block_delta", "index": index, "delta": delta}),
        );
        if let Some(Value::String(stored)) = self.blocks[index].get_mut(field) {
            stored.push_str(text);
        }
    }

    fn close_block(&mut self) {
        let Some(kind) = self.open.take() else {
            return;
        };
        let index = self.blocks.len() - 1;
        if kind == Open::Thinking {
            let signature = self.signature(index);
            self.event(
                "content_block_delta",
                json!({"type": "content_block_delta", "index": index,
                       "delta": {"type": "signature_delta", "signature": signature}}),
            );
        }
        self.event(
            "content_block_stop",
            json!({"type": "content_block_stop", "index": index}),
        );
    }

    fn signature(&self, index: usize) -> String {
        base64::engine::general_purpose::URL_SAFE_NO_PAD
            .encode(format!("ccp:antigravity:v1:{}:{index}", self.message_id))
    }

    fn event(&mut self, name: &str, data: Value) {
        self.pending
            .extend(encode_sse_event(Some(name), &data.to_string()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anthropic::sse::parse_sse_events;

    fn events(bytes: &[u8]) -> Vec<Value> {
        parse_sse_events(bytes)
            .into_iter()
            .map(|event| serde_json::from_str(&event.data).unwrap())
            .collect()
    }

    #[test]
    fn thinking_text_and_tool_use_stream_as_ordered_blocks() {
        let mut writer = Writer::new("msg_1".into(), "agy/gemini-4-neon".into(), 42);
        assert!(!writer.started());
        writer.thinking("hm");
        writer.text("Hi");
        writer.text(" there");
        writer.tool_use("toolu_1", "Read", &json!({"file_path": "a"}));
        writer.finish(
            "tool_use",
            Usage {
                output_tokens: 7,
                cache_read_input_tokens: 0,
            },
        );
        let kinds: Vec<String> = events(&writer.take())
            .iter()
            .map(|event| {
                let delta = event["delta"]["type"].as_str().unwrap_or("");
                format!(
                    "{}{}",
                    event["type"].as_str().unwrap(),
                    if delta.is_empty() {
                        String::new()
                    } else {
                        format!(":{delta}")
                    }
                )
            })
            .collect();
        assert_eq!(
            kinds,
            [
                "message_start",
                "content_block_start",
                "content_block_delta:thinking_delta",
                "content_block_delta:signature_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta:text_delta",
                "content_block_delta:text_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta:input_json_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );
        let message = writer.message();
        assert_eq!(
            message["content"][1],
            json!({"type": "text", "text": "Hi there"})
        );
        assert_eq!(message["content"][2]["input"], json!({"file_path": "a"}));
        assert_eq!(message["stop_reason"], "tool_use");
        assert_eq!(message["usage"]["output_tokens"], 7);
        assert_eq!(message["usage"]["input_tokens"], 42);
    }
}

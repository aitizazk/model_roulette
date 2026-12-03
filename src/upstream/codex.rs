//! ChatGPT subscription wire: the Codex backend's Responses API
//! (`POST {base}/responses`, base `https://chatgpt.com/backend-api/codex`).
//!
//! Requests must stream and set `store: false`; there is no
//! `previous_response_id`, so the full input is sent every turn (which is
//! what harnesses do anyway). Output is converted to canonical events.

use std::collections::HashMap;
use std::sync::Arc;

use futures::StreamExt;
use reqwest::header::HeaderMap;
use serde_json::{Value, json};

use super::openai_chat::{NameMap, clean_schema};
use super::{Call, Creds, UpstreamResponse, post_json, sse_events};
use crate::canonical::{blocks, role, system_text, tool_result_text};
use crate::ratelimit::{UpstreamFailure, classify_stream_error};
use crate::state::StateStore;

fn text_part(kind: &str, text: &str) -> Value {
    json!({"type": kind, "text": text})
}

fn image_url(b: &Value) -> Option<String> {
    let src = b.get("source")?;
    match src.get("type").and_then(Value::as_str) {
        Some("base64") => Some(format!(
            "data:{};base64,{}",
            src.get("media_type")
                .and_then(Value::as_str)
                .unwrap_or("image/png"),
            src.get("data").and_then(Value::as_str).unwrap_or("")
        )),
        Some("url") => src.get("url").and_then(Value::as_str).map(str::to_string),
        _ => None,
    }
}

pub fn build_request(call: &Call<'_>) -> (Value, NameMap) {
    let acct = call.account;
    let req = &call.request;
    let mut names = NameMap::default();
    let mut input: Vec<Value> = Vec::new();

    let instructions: String = system_text(req)
        .lines()
        .filter(|l| !l.starts_with("x-anthropic-billing-header:"))
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string();

    for m in req
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
    {
        match role(&m) {
            "assistant" => {
                let mut text = String::new();
                let flush = |text: &mut String, input: &mut Vec<Value>| {
                    if !text.is_empty() {
                        input.push(json!({"type": "message", "role": "assistant",
                            "content": [text_part("output_text", text)]}));
                        text.clear();
                    }
                };
                for b in blocks(&m) {
                    match b.get("type").and_then(Value::as_str).unwrap_or("") {
                        "text" => {
                            if !text.is_empty() {
                                text.push('\n');
                            }
                            text.push_str(b.get("text").and_then(Value::as_str).unwrap_or(""));
                        }
                        "tool_use" => {
                            flush(&mut text, &mut input);
                            let name = b.get("name").and_then(Value::as_str).unwrap_or("");
                            input.push(json!({
                                "type": "function_call",
                                "call_id": b.get("id").cloned().unwrap_or(json!("call")),
                                "name": names.upstream(name),
                                "arguments": b.get("input").cloned().unwrap_or(json!({})).to_string(),
                            }));
                        }
                        _ => {}
                    }
                }
                flush(&mut text, &mut input);
            }
            r => {
                let msg_role = if r == "system" { "developer" } else { "user" };
                let mut parts: Vec<Value> = Vec::new();
                for b in blocks(&m) {
                    match b.get("type").and_then(Value::as_str).unwrap_or("") {
                        "text" => parts.push(text_part(
                            "input_text",
                            b.get("text").and_then(Value::as_str).unwrap_or(""),
                        )),
                        "image" => {
                            if let Some(url) = image_url(&b) {
                                parts.push(json!({"type": "input_image", "image_url": url}));
                            }
                        }
                        "tool_result" => {
                            let mut out = tool_result_text(&b);
                            if b.get("is_error").and_then(Value::as_bool) == Some(true) {
                                out = format!("Error: {out}");
                            }
                            input.push(json!({
                                "type": "function_call_output",
                                "call_id": b.get("tool_use_id").cloned().unwrap_or(json!("call")),
                                "output": out,
                            }));
                            if let Some(Value::Array(content)) = b.get("content") {
                                for c in content {
                                    if c.get("type").and_then(Value::as_str) == Some("image")
                                        && let Some(url) = image_url(c)
                                    {
                                        parts
                                            .push(json!({"type": "input_image", "image_url": url}));
                                    }
                                }
                            }
                        }
                        "document" => parts.push(text_part("input_text", "[document omitted]")),
                        _ => {}
                    }
                }
                if !parts.is_empty() {
                    input.push(json!({"type": "message", "role": msg_role, "content": parts}));
                }
            }
        }
    }

    let tools: Vec<Value> = req
        .get("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|t| {
            let schema = t.get("input_schema")?;
            let name = t.get("name")?.as_str()?;
            let mut params = schema.clone();
            clean_schema(&mut params, false);
            Some(json!({
                "type": "function",
                "name": names.upstream(name),
                "description": t.get("description").cloned().unwrap_or(json!("")),
                "parameters": params,
                "strict": false,
            }))
        })
        .collect();

    let effort = acct.cfg.reasoning_effort.clone().unwrap_or_else(|| {
        // Anthropic thinking off → cheapest reasoning.
        let off = req
            .pointer("/thinking/type")
            .and_then(Value::as_str)
            .is_none_or(|t| t == "disabled");
        if off { "low" } else { "medium" }.to_string()
    });
    let mut body = json!({
        "model": call.model,
        "instructions": instructions,
        "input": input,
        "tools": tools,
        "tool_choice": "auto",
        "parallel_tool_calls": true,
        "reasoning": {"effort": effort, "summary": "auto"},
        "store": false,
        "stream": true,
        "include": ["reasoning.encrypted_content"],
        "prompt_cache_key": crate::canonical::conversation_fingerprint(
            req.get("messages").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])
        ),
    });
    if let Some(tc) = req.get("tool_choice") {
        match tc.get("type").and_then(Value::as_str) {
            Some("any") => body["tool_choice"] = json!("required"),
            Some("none") => body["tool_choice"] = json!("none"),
            Some("tool") => {
                let n = tc.get("name").and_then(Value::as_str).unwrap_or("");
                body["tool_choice"] = json!({"type": "function", "name": names.upstream(n)});
            }
            _ => {}
        }
        if tc.get("disable_parallel_tool_use").and_then(Value::as_bool) == Some(true) {
            body["parallel_tool_calls"] = json!(false);
        }
    }
    if let Some(obj) = body.as_object_mut() {
        for f in &acct.cfg.drop_fields {
            obj.remove(f);
        }
    }
    (body, names)
}

pub async fn send(
    http: &reqwest::Client,
    _store: &Arc<StateStore>,
    call: Call<'_>,
    creds: Creds,
) -> Result<UpstreamResponse, UpstreamFailure> {
    let (body, names) = build_request(&call);
    let acct = call.account;
    let mut req = http
        .post(format!("{}/responses", creds.base_url))
        .header("accept", "text/event-stream")
        .header("openai-beta", "responses=experimental")
        .header("originator", "codex_cli_rs")
        .header("session_id", uuid::Uuid::new_v4().to_string());
    if let Some(key) = &creds.secret {
        req = req.header("authorization", format!("Bearer {key}"));
    }
    for (k, v) in creds
        .headers
        .iter()
        .map(|(k, v)| (k, v))
        .chain(&acct.cfg.headers)
    {
        req = req.header(k, v);
    }
    let resp = post_json(req, &body).await?;
    let headers: HeaderMap = resp.headers().clone();
    let model = call.model.clone();
    let sse = sse_events(resp.bytes_stream());
    let events = async_stream::stream! {
        futures::pin_mut!(sse);
        let mut conv = ResponsesConverter::new(model, names);
        while let Some(item) = sse.next().await {
            let ev = match item {
                Ok(ev) => ev,
                Err(e) => { yield Err(e); return; }
            };
            let Ok(data) = serde_json::from_str::<Value>(&ev.data) else { continue };
            match conv.push(&data) {
                Ok(evs) => for e in evs { yield Ok(e); },
                Err(e) => { yield Err(e); return; }
            }
            if conv.done { break; }
        }
        for e in conv.finish() { yield Ok(e); }
    };
    Ok(UpstreamResponse {
        events: Box::pin(events),
        headers,
    })
}

#[derive(PartialEq, Clone, Copy)]
enum Open {
    Text(u64),
    Thinking(u64),
}

struct ToolBuf {
    call_id: String,
    name: String,
    args: String,
}

/// Responses API stream events → canonical events.
pub struct ResponsesConverter {
    model: String,
    names: NameMap,
    started: bool,
    pub done: bool,
    index: usize,
    open: Option<Open>,
    tools: HashMap<u64, ToolBuf>,
    saw_tool: bool,
    usage: Value,
}

impl ResponsesConverter {
    pub fn new(model: String, names: NameMap) -> Self {
        Self {
            model,
            names,
            started: false,
            done: false,
            index: 0,
            open: None,
            tools: HashMap::new(),
            saw_tool: false,
            usage: json!({"input_tokens": 0, "output_tokens": 0}),
        }
    }

    fn start(&mut self, out: &mut Vec<Value>) {
        if self.started {
            return;
        }
        self.started = true;
        out.push(json!({"type": "message_start", "message": {
            "id": format!("msg_{}", uuid::Uuid::new_v4().simple()),
            "type": "message", "role": "assistant", "model": self.model, "content": [],
            "stop_reason": null, "stop_sequence": null,
            "usage": {"input_tokens": 0, "output_tokens": 0}}}));
    }

    fn close(&mut self, out: &mut Vec<Value>) {
        if self.open.take().is_some() {
            out.push(json!({"type": "content_block_stop", "index": self.index}));
            self.index += 1;
        }
    }

    fn ensure_open(&mut self, want: Open, out: &mut Vec<Value>) {
        if self.open == Some(want) {
            return;
        }
        self.close(out);
        let block = match want {
            Open::Text(_) => json!({"type": "text", "text": ""}),
            Open::Thinking(_) => json!({"type": "thinking", "thinking": "", "signature": ""}),
        };
        out.push(
            json!({"type": "content_block_start", "index": self.index, "content_block": block}),
        );
        self.open = Some(want);
    }

    fn emit_tool(&mut self, t: ToolBuf, out: &mut Vec<Value>) {
        self.close(out);
        let args = if t.args.trim().is_empty() {
            "{}".to_string()
        } else {
            t.args
        };
        let args = match serde_json::from_str::<Value>(&args) {
            Ok(v) if v.is_object() => args,
            Ok(v) => json!({"value": v}).to_string(),
            Err(_) => json!({"_raw_arguments": args}).to_string(),
        };
        let name = self.names.canonical(&t.name);
        out.push(json!({"type": "content_block_start", "index": self.index,
            "content_block": {"type": "tool_use", "id": t.call_id, "name": name, "input": {}}}));
        out.push(json!({"type": "content_block_delta", "index": self.index,
            "delta": {"type": "input_json_delta", "partial_json": args}}));
        out.push(json!({"type": "content_block_stop", "index": self.index}));
        self.index += 1;
        self.saw_tool = true;
    }

    fn tool_from_item(item: &Value) -> ToolBuf {
        ToolBuf {
            call_id: item
                .get("call_id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("call_{}", uuid::Uuid::new_v4().simple())),
            name: item
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            args: item
                .get("arguments")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
        }
    }

    pub fn push(&mut self, ev: &Value) -> Result<Vec<Value>, UpstreamFailure> {
        let ty = ev.get("type").and_then(Value::as_str).unwrap_or("");
        let oi = ev.get("output_index").and_then(Value::as_u64).unwrap_or(0);
        let mut out = Vec::new();
        match ty {
            "error" => return Err(classify_stream_error(ev.get("error").unwrap_or(ev))),
            "response.failed" => {
                let err = ev
                    .pointer("/response/error")
                    .cloned()
                    .unwrap_or_else(|| json!({"message": "response failed"}));
                return Err(classify_stream_error(&err));
            }
            _ => {}
        }
        self.start(&mut out);
        match ty {
            "response.output_item.added" => {
                let item = ev.get("item").cloned().unwrap_or_default();
                if item.get("type").and_then(Value::as_str) == Some("function_call") {
                    self.tools.insert(oi, Self::tool_from_item(&item));
                }
            }
            "response.output_text.delta" => {
                if let Some(d) = ev.get("delta").and_then(Value::as_str)
                    && !d.is_empty()
                {
                    self.ensure_open(Open::Text(oi), &mut out);
                    out.push(json!({"type": "content_block_delta", "index": self.index,
                        "delta": {"type": "text_delta", "text": d}}));
                }
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                if let Some(d) = ev.get("delta").and_then(Value::as_str)
                    && !d.is_empty()
                {
                    self.ensure_open(Open::Thinking(oi), &mut out);
                    out.push(json!({"type": "content_block_delta", "index": self.index,
                        "delta": {"type": "thinking_delta", "thinking": d}}));
                }
            }
            "response.reasoning_summary_part.added" => {
                if self.open == Some(Open::Thinking(oi)) {
                    out.push(json!({"type": "content_block_delta", "index": self.index,
                        "delta": {"type": "thinking_delta", "thinking": "\n\n"}}));
                }
            }
            "response.function_call_arguments.delta" => {
                if let Some(t) = self.tools.get_mut(&oi) {
                    t.args
                        .push_str(ev.get("delta").and_then(Value::as_str).unwrap_or(""));
                }
            }
            "response.output_item.done" => {
                let item = ev.get("item").cloned().unwrap_or_default();
                if item.get("type").and_then(Value::as_str) == Some("function_call") {
                    let mut t = self
                        .tools
                        .remove(&oi)
                        .unwrap_or_else(|| Self::tool_from_item(&item));
                    let full = Self::tool_from_item(&item);
                    if !full.args.is_empty() {
                        t.args = full.args;
                    }
                    if !full.name.is_empty() {
                        t.name = full.name;
                    }
                    self.emit_tool(t, &mut out);
                } else if matches!(self.open, Some(Open::Text(i) | Open::Thinking(i)) if i == oi) {
                    self.close(&mut out);
                }
            }
            "response.completed" | "response.incomplete" | "response.done" => {
                let resp = ev.get("response").cloned().unwrap_or_default();
                if let Some(u) = resp.get("usage").filter(|u| u.is_object()) {
                    let input = u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
                    let cached = u
                        .pointer("/input_tokens_details/cached_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    self.usage = json!({
                        "input_tokens": input.saturating_sub(cached),
                        "output_tokens": u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0),
                        "cache_read_input_tokens": cached,
                    });
                }
                let truncated = resp
                    .pointer("/incomplete_details/reason")
                    .and_then(Value::as_str)
                    == Some("max_output_tokens");
                out.extend(self.end(truncated));
            }
            _ => {}
        }
        Ok(out)
    }

    fn end(&mut self, truncated: bool) -> Vec<Value> {
        let mut out = Vec::new();
        if self.done {
            return out;
        }
        self.start(&mut out);
        let pending: Vec<u64> = {
            let mut k: Vec<u64> = self.tools.keys().copied().collect();
            k.sort();
            k
        };
        for k in pending {
            if let Some(t) = self.tools.remove(&k) {
                self.emit_tool(t, &mut out);
            }
        }
        self.close(&mut out);
        let stop = if truncated {
            "max_tokens"
        } else if self.saw_tool {
            "tool_use"
        } else {
            "end_turn"
        };
        out.push(json!({"type": "message_delta",
            "delta": {"stop_reason": stop, "stop_sequence": null}, "usage": self.usage}));
        out.push(json!({"type": "message_stop"}));
        self.done = true;
        out
    }

    pub fn finish(&mut self) -> Vec<Value> {
        self.end(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canonical::Accumulator;
    use crate::config::AccountConfig;
    use crate::providers::ProviderKind;
    use crate::upstream::Account;

    #[test]
    fn converts_request() {
        let acct = Account::from_config(AccountConfig {
            id: "c".into(),
            provider: ProviderKind::Chatgpt,
            ..Default::default()
        });
        let h = HeaderMap::new();
        let call = Call {
            account: &acct,
            model: "gpt-5.6".into(),
            client_headers: &h,
            request: json!({
                "system": [{"type":"text","text":"x-anthropic-billing-header: z"},{"type":"text","text":"Be good."}],
                "max_tokens": 1000,
                "tools": [{"name":"mcp__a.b","description":"d","input_schema":{"type":"object","$schema":"x"}}],
                "messages": [
                    {"role":"user","content":"hi"},
                    {"role":"assistant","content":[{"type":"text","text":"ok"},{"type":"tool_use","id":"t1","name":"mcp__a.b","input":{"q":1}}]},
                    {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"done"},{"type":"text","text":"next"}]}
                ]
            }),
        };
        let (body, names) = build_request(&call);
        assert_eq!(body["instructions"], "Be good.");
        assert_eq!(body["store"], false);
        assert_eq!(body["stream"], true);
        assert!(body.get("max_output_tokens").is_none());
        let input = body["input"].as_array().unwrap();
        assert_eq!(input[0]["content"][0]["type"], "input_text");
        assert_eq!(input[1]["content"][0]["type"], "output_text");
        assert_eq!(input[2]["type"], "function_call");
        assert_eq!(input[2]["arguments"], "{\"q\":1}");
        let up = input[2]["name"].as_str().unwrap();
        assert_eq!(names.canonical(up), "mcp__a.b");
        assert_eq!(body["tools"][0]["name"], up);
        assert!(body["tools"][0]["parameters"].get("$schema").is_none());
        assert_eq!(input[3]["type"], "function_call_output");
        assert_eq!(input[3]["output"], "done");
        assert_eq!(input[4]["content"][0]["text"], "next");
    }

    #[test]
    fn converts_stream() {
        let mut c = ResponsesConverter::new("m".into(), NameMap::default());
        let evs = [
            json!({"type":"response.created","response":{}}),
            json!({"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning"}}),
            json!({"type":"response.reasoning_summary_text.delta","output_index":0,"delta":"think"}),
            json!({"type":"response.output_item.added","output_index":1,"item":{"type":"message"}}),
            json!({"type":"response.output_text.delta","output_index":1,"delta":"Hel"}),
            json!({"type":"response.output_text.delta","output_index":1,"delta":"lo"}),
            json!({"type":"response.output_item.added","output_index":2,"item":{"type":"function_call","call_id":"c1","name":"Bash","arguments":""}}),
            json!({"type":"response.function_call_arguments.delta","output_index":2,"delta":"{\"cmd\":"}),
            json!({"type":"response.function_call_arguments.delta","output_index":2,"delta":"\"ls\"}"}),
            json!({"type":"response.output_item.done","output_index":2,"item":{"type":"function_call","call_id":"c1","name":"Bash"}}),
            json!({"type":"response.completed","response":{"usage":{"input_tokens":10,"output_tokens":5,"input_tokens_details":{"cached_tokens":4}}}}),
        ];
        let mut acc = Accumulator::default();
        for e in &evs {
            for out in c.push(e).unwrap() {
                acc.push(&out);
            }
        }
        assert!(c.finish().is_empty());
        let msg = acc.finish();
        assert_eq!(msg["content"][0]["type"], "thinking");
        assert_eq!(msg["content"][1]["text"], "Hello");
        assert_eq!(msg["content"][2]["input"]["cmd"], "ls");
        assert_eq!(msg["stop_reason"], "tool_use");
        assert_eq!(msg["usage"]["cache_read_input_tokens"], 4);
    }

    #[test]
    fn failed_response_is_classified() {
        let mut c = ResponsesConverter::new("m".into(), NameMap::default());
        let e = c
            .push(&json!({"type":"response.failed","response":{"error":{"code":"usage_limit_reached","message":"The usage limit has been reached","resets_in_seconds":120}}}))
            .unwrap_err();
        assert_eq!(e.kind, crate::ratelimit::FailureKind::RateLimited);
        assert_eq!(e.retry_after, Some(std::time::Duration::from_secs(120)));
    }
}

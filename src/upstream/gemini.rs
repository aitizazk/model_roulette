//! Google login wire: Gemini Code Assist (`cloudcode-pa.googleapis.com`),
//! the endpoint Gemini CLI uses with "Login with Google". The body is a
//! Gemini `generateContent` request wrapped with the Code Assist project:
//! `{model, project, user_prompt_id, request: {contents, ...}}`, and stream
//! chunks are `{"response": GenerateContentResponse}`.

use std::collections::HashMap;
use std::sync::Arc;

use futures::StreamExt;
use reqwest::header::HeaderMap;
use serde_json::{Map, Value, json};

use super::openai_chat::{GEMINI_SKIP_SIGNATURE, NameMap, clean_schema};
use super::{Call, Creds, UpstreamResponse, post_json, sse_events};
use crate::canonical::{blocks, role, system_text, tool_result_text};
use crate::ratelimit::{FailureKind, UpstreamFailure, classify_stream_error};
use crate::state::StateStore;

fn inline_image(b: &Value) -> Option<Value> {
    let src = b.get("source")?;
    match src.get("type").and_then(Value::as_str) {
        Some("base64") => Some(json!({"inlineData": {
            "mimeType": src.get("media_type").and_then(Value::as_str).unwrap_or("image/png"),
            "data": src.get("data").and_then(Value::as_str).unwrap_or(""),
        }})),
        Some("url") => Some(json!({"text": format!("[image: {}]",
            src.get("url").and_then(Value::as_str).unwrap_or(""))})),
        _ => None,
    }
}

/// Canonical request → Gemini `generateContent` request (unwrapped).
pub fn build_generate_request(call: &Call<'_>, store: &StateStore) -> (Value, NameMap) {
    let acct = call.account;
    let req = &call.request;
    let mut names = NameMap::default();
    let mut contents: Vec<Value> = Vec::new();
    let mut tool_names: HashMap<String, String> = HashMap::new();

    let push = |role: &str, parts: Vec<Value>, contents: &mut Vec<Value>| {
        if parts.is_empty() {
            return;
        }
        if let Some(last) = contents.last_mut()
            && last["role"] == role
        {
            last["parts"].as_array_mut().unwrap().extend(parts);
            return;
        }
        contents.push(json!({"role": role, "parts": parts}));
    };

    for m in req
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
    {
        let mut parts = Vec::new();
        if role(&m) == "assistant" {
            let mut first_call = true;
            for b in blocks(&m) {
                match b.get("type").and_then(Value::as_str).unwrap_or("") {
                    "text" => {
                        let t = b.get("text").and_then(Value::as_str).unwrap_or("");
                        if !t.is_empty() {
                            parts.push(json!({"text": t}));
                        }
                    }
                    "tool_use" => {
                        let id = b
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let name =
                            names.upstream(b.get("name").and_then(Value::as_str).unwrap_or(""));
                        tool_names.insert(id.clone(), name.clone());
                        let mut part = json!({"functionCall": {
                            "id": id, "name": name,
                            "args": b.get("input").cloned().unwrap_or(json!({}))}});
                        // Gemini 3 requires the thought signature of the first
                        // call in a turn; history from other models gets the
                        // documented skip value.
                        let sig = store
                            .tool_extra(&id)
                            .and_then(|e| e.gemini_thought_signature)
                            .or_else(|| first_call.then(|| GEMINI_SKIP_SIGNATURE.to_string()));
                        if let Some(sig) = sig {
                            part["thoughtSignature"] = json!(sig);
                        }
                        first_call = false;
                        parts.push(part);
                    }
                    _ => {}
                }
            }
            push("model", parts, &mut contents);
            continue;
        }
        let mut images = Vec::new();
        for b in blocks(&m) {
            match b.get("type").and_then(Value::as_str).unwrap_or("") {
                "text" => {
                    let t = b.get("text").and_then(Value::as_str).unwrap_or("");
                    if !t.is_empty() {
                        parts.push(json!({"text": t}));
                    }
                }
                "image" => parts.extend(inline_image(&b)),
                "tool_result" => {
                    let id = b.get("tool_use_id").and_then(Value::as_str).unwrap_or("");
                    let name = tool_names.get(id).cloned().unwrap_or_else(|| "tool".into());
                    let text = tool_result_text(&b);
                    let response = if b.get("is_error").and_then(Value::as_bool) == Some(true) {
                        json!({"error": text})
                    } else {
                        json!({"output": text})
                    };
                    parts.push(
                        json!({"functionResponse": {"id": id, "name": name, "response": response}}),
                    );
                    if let Some(Value::Array(content)) = b.get("content") {
                        images.extend(content.iter().filter_map(|c| {
                            (c.get("type").and_then(Value::as_str) == Some("image"))
                                .then(|| inline_image(c))
                                .flatten()
                        }));
                    }
                }
                "document" => parts.push(json!({"text": "[document omitted]"})),
                _ => {}
            }
        }
        parts.extend(images);
        push("user", parts, &mut contents);
    }

    let mut body = Map::new();
    body.insert("contents".into(), Value::Array(contents));
    let system: String = system_text(req)
        .lines()
        .filter(|l| !l.starts_with("x-anthropic-billing-header:"))
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string();
    if !system.trim().is_empty() {
        body.insert(
            "systemInstruction".into(),
            json!({"role": "user", "parts": [{"text": system}]}),
        );
    }

    let decls: Vec<Value> = req
        .get("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|t| {
            let schema = t.get("input_schema")?;
            let name = t.get("name")?.as_str()?;
            let mut params = schema.clone();
            clean_schema(&mut params, true);
            Some(json!({
                "name": names.upstream(name),
                "description": t.get("description").cloned().unwrap_or(json!("")),
                "parameters": params,
            }))
        })
        .collect();
    if !decls.is_empty() {
        body.insert("tools".into(), json!([{"functionDeclarations": decls}]));
        let mode = match req.pointer("/tool_choice/type").and_then(Value::as_str) {
            Some("any") => Some(json!({"mode": "ANY"})),
            Some("none") => Some(json!({"mode": "NONE"})),
            Some("tool") => {
                let n = req
                    .pointer("/tool_choice/name")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                Some(json!({"mode": "ANY", "allowedFunctionNames": [names.upstream(n)]}))
            }
            _ => None,
        };
        if let Some(m) = mode {
            body.insert("toolConfig".into(), json!({"functionCallingConfig": m}));
        }
    }

    let mut generation = Map::new();
    let mut max_tokens = req.get("max_tokens").and_then(Value::as_u64);
    if let Some(cap) = acct.cfg.max_output_tokens() {
        max_tokens = Some(max_tokens.unwrap_or(cap).min(cap));
    }
    if let Some(mt) = max_tokens {
        generation.insert("maxOutputTokens".into(), json!(mt));
    }
    for (from, to) in [("temperature", "temperature"), ("top_p", "topP")] {
        if let Some(v) = req.get(from).filter(|v| !v.is_null()) {
            generation.insert(to.into(), v.clone());
        }
    }
    if let Some(stops) = req.get("stop_sequences").and_then(Value::as_array)
        && !stops.is_empty()
    {
        generation.insert("stopSequences".into(), Value::Array(stops.clone()));
    }
    let mut thinking = json!({"includeThoughts": true});
    if let Some(effort) = &acct.cfg.reasoning_effort {
        thinking["thinkingLevel"] = json!(effort);
    }
    generation.insert("thinkingConfig".into(), thinking);
    body.insert("generationConfig".into(), Value::Object(generation));
    let mut body = Value::Object(body);
    if let Some(obj) = body.as_object_mut() {
        for f in &acct.cfg.drop_fields {
            obj.remove(f);
        }
    }
    (body, names)
}

pub async fn send(
    http: &reqwest::Client,
    store: &Arc<StateStore>,
    call: Call<'_>,
    creds: Creds,
) -> Result<UpstreamResponse, UpstreamFailure> {
    let (mut request, names) = build_generate_request(&call, store);
    request["session_id"] = json!(crate::canonical::conversation_fingerprint(
        call.request
            .get("messages")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    ));
    let body = json!({
        "model": call.model,
        "project": creds.project,
        "user_prompt_id": uuid::Uuid::new_v4().to_string(),
        "request": request,
    });
    let acct = call.account;
    let mut req = http
        .post(format!(
            "{}/v1internal:streamGenerateContent?alt=sse",
            creds.base_url
        ))
        .header("accept", "text/event-stream");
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
    let store = Arc::clone(store);
    let sse = sse_events(resp.bytes_stream());
    let events = async_stream::stream! {
        futures::pin_mut!(sse);
        let mut conv = GeminiConverter::new(model, names, store);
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
    None,
    Text,
    Thinking,
}

/// Gemini stream chunks → canonical events.
pub struct GeminiConverter {
    model: String,
    names: NameMap,
    store: Arc<StateStore>,
    started: bool,
    finished: bool,
    index: usize,
    open: Open,
    saw_tool: bool,
    finish_reason: Option<String>,
    usage: Value,
}

impl GeminiConverter {
    pub fn new(model: String, names: NameMap, store: Arc<StateStore>) -> Self {
        Self {
            model,
            names,
            store,
            started: false,
            finished: false,
            index: 0,
            open: Open::None,
            saw_tool: false,
            finish_reason: None,
            usage: json!({"input_tokens": 0, "output_tokens": 0}),
        }
    }

    fn start(&mut self, out: &mut Vec<Value>) {
        if !self.started {
            self.started = true;
            out.push(json!({"type": "message_start", "message": {
                "id": format!("msg_{}", uuid::Uuid::new_v4().simple()),
                "type": "message", "role": "assistant", "model": self.model, "content": [],
                "stop_reason": null, "stop_sequence": null,
                "usage": {"input_tokens": 0, "output_tokens": 0}}}));
        }
    }

    fn close(&mut self, out: &mut Vec<Value>) {
        if self.open != Open::None {
            out.push(json!({"type": "content_block_stop", "index": self.index}));
            self.index += 1;
            self.open = Open::None;
        }
    }

    pub fn push(&mut self, chunk: &Value) -> Result<Vec<Value>, UpstreamFailure> {
        let chunk = match chunk {
            Value::Array(a) => a.first().cloned().unwrap_or_default(),
            other => other.clone(),
        };
        if let Some(err) = chunk.get("error") {
            return Err(classify_stream_error(err));
        }
        let resp = chunk.get("response").unwrap_or(&chunk);
        let mut out = Vec::new();
        self.start(&mut out);
        if let Some(u) = resp.get("usageMetadata") {
            let prompt = u
                .get("promptTokenCount")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let cached = u
                .get("cachedContentTokenCount")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let output = u
                .get("candidatesTokenCount")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                + u.get("thoughtsTokenCount")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
            self.usage = json!({"input_tokens": prompt.saturating_sub(cached),
                "output_tokens": output, "cache_read_input_tokens": cached});
        }
        if let Some(reason) = resp
            .pointer("/promptFeedback/blockReason")
            .and_then(Value::as_str)
        {
            return Err(UpstreamFailure::new(
                FailureKind::BadRequest,
                format!("Gemini blocked the prompt: {reason}"),
            ));
        }
        let Some(cand) = resp.pointer("/candidates/0") else {
            return Ok(out);
        };
        for part in cand
            .pointer("/content/parts")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
        {
            if let Some(fc) = part.get("functionCall") {
                self.close(&mut out);
                let id = fc
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("call_{}", uuid::Uuid::new_v4().simple()));
                if let Some(sig) = part.get("thoughtSignature").and_then(Value::as_str) {
                    self.store.put_tool_extra(&id, |e| {
                        e.gemini_thought_signature = Some(sig.to_string())
                    });
                }
                let name = self
                    .names
                    .canonical(fc.get("name").and_then(Value::as_str).unwrap_or(""));
                let args = fc.get("args").cloned().unwrap_or(json!({}));
                let args = if args.is_object() {
                    args
                } else {
                    json!({"value": args})
                };
                out.push(json!({"type": "content_block_start", "index": self.index,
                    "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}}}));
                out.push(json!({"type": "content_block_delta", "index": self.index,
                    "delta": {"type": "input_json_delta", "partial_json": args.to_string()}}));
                out.push(json!({"type": "content_block_stop", "index": self.index}));
                self.index += 1;
                self.saw_tool = true;
                continue;
            }
            let Some(text) = part.get("text").and_then(Value::as_str) else {
                continue;
            };
            if text.is_empty() {
                continue;
            }
            let want = if part.get("thought").and_then(Value::as_bool) == Some(true) {
                Open::Thinking
            } else {
                Open::Text
            };
            if self.open != want {
                self.close(&mut out);
                let block = if want == Open::Thinking {
                    json!({"type": "thinking", "thinking": "", "signature": ""})
                } else {
                    json!({"type": "text", "text": ""})
                };
                out.push(json!({"type": "content_block_start", "index": self.index, "content_block": block}));
                self.open = want;
            }
            let delta = if want == Open::Thinking {
                json!({"type": "thinking_delta", "thinking": text})
            } else {
                json!({"type": "text_delta", "text": text})
            };
            out.push(json!({"type": "content_block_delta", "index": self.index, "delta": delta}));
        }
        if let Some(r) = cand.get("finishReason").and_then(Value::as_str) {
            self.finish_reason = Some(r.to_string());
        }
        Ok(out)
    }

    pub fn finish(&mut self) -> Vec<Value> {
        let mut out = Vec::new();
        if self.finished {
            return out;
        }
        self.finished = true;
        self.start(&mut out);
        self.close(&mut out);
        let stop = if self.saw_tool {
            "tool_use"
        } else if self.finish_reason.as_deref() == Some("MAX_TOKENS") {
            "max_tokens"
        } else {
            "end_turn"
        };
        out.push(json!({"type": "message_delta",
            "delta": {"stop_reason": stop, "stop_sequence": null}, "usage": self.usage}));
        out.push(json!({"type": "message_stop"}));
        out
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
    fn converts_request_with_signatures() {
        let store = StateStore::open(None);
        store.put_tool_extra("t2", |e| e.gemini_thought_signature = Some("real".into()));
        let acct = Account::from_config(AccountConfig {
            id: "g".into(),
            provider: ProviderKind::GeminiCli,
            ..Default::default()
        });
        let h = HeaderMap::new();
        let call = Call {
            account: &acct,
            model: "gemini-3.1-pro-preview".into(),
            client_headers: &h,
            request: json!({
                "system": "sys",
                "max_tokens": 100000,
                "tools": [{"name":"Read","input_schema":{"type":"object","additionalProperties":false,"properties":{"p":{"type":"string"}}}}],
                "messages": [
                    {"role":"user","content":"hi"},
                    {"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"Read","input":{"p":"a"}}]},
                    {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"A"}]},
                    {"role":"assistant","content":[{"type":"tool_use","id":"t2","name":"Read","input":{"p":"b"}}]},
                    {"role":"user","content":[{"type":"tool_result","tool_use_id":"t2","content":"B","is_error":true}]}
                ]
            }),
        };
        let (body, _) = build_generate_request(&call, &store);
        let c = body["contents"].as_array().unwrap();
        assert_eq!(c.len(), 5);
        assert_eq!(c[1]["role"], "model");
        assert_eq!(c[1]["parts"][0]["thoughtSignature"], GEMINI_SKIP_SIGNATURE);
        assert_eq!(c[3]["parts"][0]["thoughtSignature"], "real");
        assert_eq!(c[2]["parts"][0]["functionResponse"]["name"], "Read");
        assert_eq!(
            c[4]["parts"][0]["functionResponse"]["response"]["error"],
            "B"
        );
        assert_eq!(body["systemInstruction"]["parts"][0]["text"], "sys");
        assert_eq!(body["generationConfig"]["maxOutputTokens"], 65536);
        let params = &body["tools"][0]["functionDeclarations"][0]["parameters"];
        assert!(params.get("additionalProperties").is_none());
    }

    #[test]
    fn converts_stream_and_caches_signature() {
        let store = StateStore::open(None);
        let mut c = GeminiConverter::new("m".into(), NameMap::default(), Arc::clone(&store));
        let chunks = [
            json!({"response":{"candidates":[{"content":{"role":"model","parts":[{"text":"hmm","thought":true}]}}]}}),
            json!({"response":{"candidates":[{"content":{"role":"model","parts":[{"text":"Hi"}]}}]}}),
            json!({"response":{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"Read","args":{"p":"x"}},"thoughtSignature":"s1"}]},"finishReason":"STOP"}],
                "usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":3}}}),
        ];
        let mut acc = Accumulator::default();
        for ch in &chunks {
            for e in c.push(ch).unwrap() {
                acc.push(&e);
            }
        }
        for e in c.finish() {
            acc.push(&e);
        }
        let msg = acc.finish();
        assert_eq!(msg["content"][0]["type"], "thinking");
        assert_eq!(msg["content"][1]["text"], "Hi");
        let id = msg["content"][2]["id"].as_str().unwrap();
        assert_eq!(msg["content"][2]["input"]["p"], "x");
        assert_eq!(msg["stop_reason"], "tool_use");
        assert_eq!(
            store
                .tool_extra(id)
                .unwrap()
                .gemini_thought_signature
                .as_deref(),
            Some("s1")
        );
    }
}

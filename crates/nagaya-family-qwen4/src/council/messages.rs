//! The messages and tools of a gogi context, in the shapes read by [`Qwen4ChatEncoder`](crate::Qwen4ChatEncoder) and
//! [`ReplyParser`](crate::reply::ReplyParser).

use gogi_proto::context::Tool;
use gogi_proto::message::{Content, Message, Part, Role};
use nagaya_council::family::FamilyError;
use nagaya_jinja::Json;
use serde_json::{Map, Value};

/// What the library writes before the content of a failed tool result.
pub(crate) const ERROR_PREFIX: &str = "Error: ";

/// A `serde_json` value in `nagaya_jinja::Json`, preserving object key order.
pub(crate) fn json_of(value: &Value) -> Json {
    match value {
        Value::Null => Json::Null,
        Value::Bool(b) => Json::Bool(*b),
        Value::Number(n) => match (n.as_i64(), n.as_u64()) {
            (Some(i), _) => Json::Int(i128::from(i)),
            (None, Some(u)) => Json::Int(i128::from(u)),
            (None, None) => Json::Float(n.as_f64().expect("a number that is not an integer is a float")),
        },
        Value::String(s) => Json::Str(s.clone()),
        Value::Array(items) => Json::Array(items.iter().map(json_of).collect()),
        Value::Object(map) => object_of(map),
    }
}

pub(crate) fn object_of(map: &Map<String, Value>) -> Json {
    Json::Object(map.iter().map(|(k, v)| (k.clone(), json_of(v))).collect())
}

fn text(s: &str) -> Json {
    Json::Str(s.to_string())
}

/// Tools in `serde_json::Value` form for [`Qwen4ChatEncoder`](crate::Qwen4ChatEncoder):
/// `{type: "function", function: {name, [description], parameters}}`, preserving key order.
pub(crate) fn tools_value(tools: &[Tool]) -> Option<Vec<Value>> {
    if tools.is_empty() {
        return None;
    }
    Some(
        tools
            .iter()
            .map(|t| {
                let mut function = Map::new();
                function.insert("name".to_owned(), Value::String(t.name.clone()));
                if let Some(d) = &t.description {
                    function.insert("description".to_owned(), Value::String(d.clone()));
                }
                function.insert("parameters".to_owned(), Value::Object(t.input_schema.clone()));
                let mut wrap = Map::new();
                wrap.insert("type".to_owned(), Value::String("function".to_owned()));
                wrap.insert("function".to_owned(), Value::Object(function));
                Value::Object(wrap)
            })
            .collect(),
    )
}

/// Tools in `nagaya_jinja::Json` form for the reply parser's schema-typed argument validation.
pub(crate) fn tools_json(tools: &[Tool]) -> Option<Json> {
    if tools.is_empty() {
        return None;
    }
    Some(Json::Array(
        tools
            .iter()
            .map(|t| {
                let mut function = vec![("name".to_string(), text(&t.name))];
                if let Some(d) = &t.description {
                    function.push(("description".to_string(), text(d)));
                }
                function.push(("parameters".to_string(), object_of(&t.input_schema)));
                Json::Object(vec![
                    ("type".to_string(), text("function")),
                    ("function".to_string(), Json::Object(function)),
                ])
            })
            .collect(),
    ))
}

/// Request parameter path of a message content part, for client errors.
pub(crate) fn part_param(message: usize, part: usize) -> String {
    format!("messages[{message}].content[{part}]")
}

/// An image part of a context: its message/part indices, object ID, and media type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImagePart {
    pub message: usize,
    pub part: usize,
    pub id: String,
    pub mime: String,
}

impl ImagePart {
    pub fn param(&self) -> String {
        part_param(self.message, self.part)
    }
}

fn check_image(role: Role, message: usize, part: usize, mime: &str) -> Result<(), FamilyError> {
    let param = part_param(message, part);
    if !crate::media::MEDIA_INPUTS.contains(&mime) {
        return Err(FamilyError::client_param(
            param,
            format!(
                "nothing ran: Qwen4 reads {}, not {mime}. Send one of those.",
                crate::media::MEDIA_INPUTS.join(" and ")
            ),
        ));
    }
    if !matches!(role, Role::User | Role::Tool) {
        return Err(FamilyError::client_param(
            param,
            format!(
                "nothing ran: Qwen4 reads an image in a user or tool message, not in a {} message. \
                 Move the part to a user message.",
                role.as_str()
            ),
        ));
    }
    Ok(())
}

/// Collect all image parts in message order, validating role and media type.
pub(crate) fn image_parts(messages: &[Message]) -> Result<Vec<ImagePart>, FamilyError> {
    let mut out = Vec::new();
    for (mi, m) in messages.iter().enumerate() {
        let Some(Content::Parts(parts)) = &m.content else {
            continue;
        };
        for (pi, p) in parts.iter().enumerate() {
            match p {
                Part::Text { .. } => {}
                Part::Object { id, mime } => {
                    check_image(m.role, mi, pi, mime)?;
                    out.push(ImagePart {
                        message: mi,
                        part: pi,
                        id: id.clone(),
                        mime: mime.clone(),
                    });
                }
                Part::Cartridge { .. } => {
                    return Err(FamilyError::client_param(
                        part_param(mi, pi),
                        "nothing ran: Qwen4 does not support cartridge parts".to_owned(),
                    ));
                }
            }
        }
    }
    Ok(out)
}

/// A gogi message as `serde_json::Value` for [`Qwen4ChatEncoder`](crate::Qwen4ChatEncoder).
pub(crate) fn message_value(m: &Message, index: usize) -> Result<Value, FamilyError> {
    let mut obj = Map::new();
    obj.insert("role".to_owned(), Value::String(m.role.as_str().to_owned()));
    let failed = m.is_error && m.role == Role::Tool;
    match &m.content {
        None if failed => {
            obj.insert("content".to_owned(), Value::String(ERROR_PREFIX.to_owned()));
        }
        None => {}
        Some(Content::Text(s)) => {
            let text = if failed {
                format!("{ERROR_PREFIX}{s}")
            } else {
                s.clone()
            };
            obj.insert("content".to_owned(), Value::String(text));
        }
        Some(Content::Parts(parts)) if parts.iter().all(|p| matches!(p, Part::Text { .. })) => {
            let joined: String = parts
                .iter()
                .map(|p| match p {
                    Part::Text { text } => text.as_str(),
                    Part::Object { .. } | Part::Cartridge { .. } => unreachable!("guard checks text only"),
                })
                .collect();
            let text = if failed {
                format!("{ERROR_PREFIX}{joined}")
            } else {
                joined
            };
            obj.insert("content".to_owned(), Value::String(text));
        }
        Some(Content::Parts(parts)) => {
            let mut list = Vec::with_capacity(parts.len() + usize::from(failed));
            if failed {
                let mut err_part = Map::new();
                err_part.insert("type".to_owned(), Value::String("text".to_owned()));
                err_part.insert("text".to_owned(), Value::String(ERROR_PREFIX.to_owned()));
                list.push(Value::Object(err_part));
            }
            for (pi, p) in parts.iter().enumerate() {
                let mut item = Map::new();
                match p {
                    Part::Text { text } => {
                        item.insert("type".to_owned(), Value::String("text".to_owned()));
                        item.insert("text".to_owned(), Value::String(text.clone()));
                    }
                    Part::Object { mime, .. } => {
                        check_image(m.role, index, pi, mime)?;
                        item.insert("type".to_owned(), Value::String("image".to_owned()));
                    }
                    Part::Cartridge { .. } => {
                        return Err(FamilyError::client_param(
                            part_param(index, pi),
                            "nothing ran: Qwen4 does not support cartridge parts".to_owned(),
                        ));
                    }
                }
                list.push(Value::Object(item));
            }
            obj.insert("content".to_owned(), Value::Array(list));
        }
    }
    if let Some(r) = &m.reasoning {
        obj.insert("reasoning_content".to_owned(), Value::String(r.clone()));
    }
    if !m.tool_calls.is_empty() {
        let calls: Vec<Value> = m
            .tool_calls
            .iter()
            .map(|c| {
                let mut function = Map::new();
                function.insert("name".to_owned(), Value::String(c.name.clone()));
                function.insert("arguments".to_owned(), Value::Object(c.input.clone()));
                let mut tc = Map::new();
                tc.insert("id".to_owned(), Value::String(c.id.clone()));
                tc.insert("type".to_owned(), Value::String("function".to_owned()));
                tc.insert("function".to_owned(), Value::Object(function));
                Value::Object(tc)
            })
            .collect();
        obj.insert("tool_calls".to_owned(), Value::Array(calls));
    }
    if let Some(id) = &m.tool_call_id {
        obj.insert("tool_call_id".to_owned(), Value::String(id.clone()));
    }
    Ok(Value::Object(obj))
}

/// A plain message with a role and string content.
pub(crate) fn turn_value(role: &str, content: &str) -> Value {
    let mut obj = Map::new();
    obj.insert("role".to_owned(), Value::String(role.to_owned()));
    obj.insert("content".to_owned(), Value::String(content.to_owned()));
    Value::Object(obj)
}

/// Every client string of a message that the library renders: its content, its reasoning, and its tool calls.
pub(crate) fn message_strings(m: &Message) -> Vec<&str> {
    fn walk<'a>(v: &'a Value, out: &mut Vec<&'a str>) {
        match v {
            Value::String(s) => out.push(s),
            Value::Array(items) => items.iter().for_each(|i| walk(i, out)),
            Value::Object(map) => map.iter().for_each(|(k, v)| {
                out.push(k);
                walk(v, out);
            }),
            _ => {}
        }
    }
    let mut out: Vec<&str> = Vec::new();
    match &m.content {
        None => {}
        Some(Content::Text(s)) => out.push(s),
        Some(Content::Parts(parts)) => {
            for p in parts {
                if let Part::Text { text } = p {
                    out.push(text);
                }
            }
        }
    }
    out.extend(m.reasoning.as_deref());
    for call in &m.tool_calls {
        out.push(&call.name);
        for (k, v) in &call.input {
            out.push(k);
            walk(v, &mut out);
        }
    }
    out
}

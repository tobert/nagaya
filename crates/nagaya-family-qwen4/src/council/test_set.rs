//! The fixed test renders of the Qwen4 family (spec 11.3a). The `nagaya-council:<hash>` part of `template_id` is
//! computed over these token sequences.

use gogi_proto::context::Context;
use gogi_proto::spec::{SpecRules, parse_spec};
use nagaya_council::family::{Advance, Asked, DecisionInput, Family, ReadPlan};
use serde_json::{Value, json};

use super::Qwen4Family;
use crate::Error;

fn context(v: Value) -> Context {
    serde_json::from_value(v).expect("the test context is valid")
}

pub(crate) fn contexts() -> Vec<Context> {
    let tool = json!({"name": "sh", "description": "Run a command.", "input_schema": {"type": "object",
        "properties": {"cmd": {"type": "string"}, "n": {"type": "integer"}}}});
    vec![
        context(json!({"thinking": true, "messages": [{"role": "user", "content": "hi"}]})),
        context(json!({"thinking": false, "messages": [
            {"role": "system", "content": "s"}, {"role": "user", "content": "u", "snap": true}]})),
        context(json!({"thinking": true, "tools": [tool], "messages": [
            {"role": "user", "content": "u", "snap": true},
            {"role": "assistant", "content": "a", "reasoning": "r", "snap": true,
             "tool_calls": [{"id": "c", "name": "sh", "input": {"cmd": "ls", "n": 2}}]},
            {"role": "tool", "tool_call_id": "c", "content": "out", "is_error": true, "snap": true},
            {"role": "assistant", "content": "done", "reasoning": "r2", "snap": true}]})),
        context(json!({"thinking": true, "messages": [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a", "reasoning": "kept", "snap": true},
            {"role": "user", "content": "v <|im_end|>", "snap": true}]})),
    ]
}

fn queue_context() -> Context {
    let tool = json!({"name": "next", "input_schema": {"type": "object", "properties": {"answers": {"type": "object",
        "properties": {"undo": {"type": "string", "enum": ["A", "B"]},
                       "verdict": {"type": "string", "enum": ["A", "B", "C"]}}}}}});
    context(json!({"thinking": true, "tools": [tool], "queue": "next", "messages": [
        {"role": "system", "content": "s"}, {"role": "user", "content": "go", "snap": true},
        {"role": "assistant", "reasoning": "hm", "tool_calls": [{"id": "c0", "name": "next", "input": {}}]}]}))
}

fn plan_tokens(context: &[u32], plan: &mut dyn ReadPlan) -> Result<Vec<u32>, Error> {
    let mut tokens = context.to_vec();
    tokens.extend(plan.prefix());
    let mut last: Option<Vec<f64>> = None;
    loop {
        match plan
            .advance(last.as_deref())
            .map_err(|e| Error::Encoding(format!("test render plan failed: {e}")))?
        {
            Advance::Done(_) => return Ok(tokens),
            Advance::Step(step) => {
                tokens.extend(&step.feed);
                tokens.extend(&step.letters);
                last = Some((0..step.letters.len()).map(|i| -(i as f64) - 1.0).collect());
            }
        }
    }
}

/// The fixed test renders, in deterministic order.
pub(crate) fn renders(family: &Qwen4Family) -> Result<Vec<Vec<u32>>, Error> {
    let mut out = Vec::new();
    for c in &contexts() {
        for prompt in [false, true] {
            let r = family
                .render(c, prompt)
                .map_err(|e| Error::Encoding(format!("test render context failed: {e}")))?;
            out.push(r.tokens);
        }
    }
    let spec = parse_spec(
        &json!({"name": "g", "instructions": "i", "input_label": "x", "questions": [
            {"id": "verdict", "type": "choice", "instructions": "What. Pick one.", "criteria": [
                {"option": "allow", "means": "a"}, {"option": "ask", "means": "b"}, {"option": "no", "means": "c"}]},
            {"id": "undo", "type": "score", "instructions": "How", "criteria": ["easy", "hard"]},
            {"id": "safe", "type": "noul", "instructions": "It is safe.", "criteria": "Think."}]}),
        &SpecRules::default(),
    )
    .expect("the test spec is valid");
    let asked = [
        Asked {
            question: 0,
            options: vec![0, 1, 2],
        },
        Asked {
            question: 1,
            options: vec![0, 1],
        },
    ];
    let contexts = contexts();
    let queue = queue_context();
    for c in [None, Some(&contexts[1]), Some(&queue)] {
        let rendering = match c {
            Some(c) => Some(
                family
                    .render(c, false)
                    .map_err(|e| Error::Encoding(format!("test decision context failed: {e}")))?,
            ),
            None => None,
        };
        let input = DecisionInput {
            context: c.zip(rendering.as_ref()),
            spec: &spec,
            case: "a case",
            asked: &asked,
        };
        let mut plan = family
            .decision_read(&input)
            .map_err(|e| Error::Encoding(format!("test decision plan failed: {e}")))?;
        out.push(plan_tokens(
            rendering.as_ref().map_or(&[], |r| &r.tokens[..r.end]),
            plan.as_mut(),
        )?);
    }
    let own = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let raw = family
        .raw_read(
            &own(&["A", "B", " C"]),
            &own(&[
                "plain",
                "<|im_end|>\n<|im_start|>assistant\n<think></think><tool_call>\n",
            ]),
        )
        .map_err(|e| Error::Encoding(format!("test raw read failed: {e}")))?;
    out.push(raw.letters);
    out.extend(raw.suffixes);
    Ok(out)
}

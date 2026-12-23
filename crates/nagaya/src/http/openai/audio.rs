//! `POST /v1/audio/speech` supporting standalone `SpeechService` and speech-out `Served` text models.

use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Extension, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use http_body_util::BodyExt;
use nagaya_api::context::Context;
use nagaya_api::generation::{GenerationDone, GenerationRequest, Output, Sample};
use nagaya_api::identity::ModelStatus;
use nagaya_api::message::Message;
use nagaya_api::openai::AudioSpeechRequest;
use serde_json::{Map, Value};

use super::{invalid, read_object_blocking};
use crate::http::errors::{Failure, parse};
use crate::http::routes::bytes;
use crate::http::{Api, RequestId};
use crate::service::error::ServiceError;

#[derive(Clone, Copy)]
enum AudioFormat {
    Wav,
    Pcm,
}

fn voice_system_message(voice: &str, instructions: Option<&str>) -> Option<String> {
    let voice = voice.trim();
    let has_voice = !voice.is_empty() && voice != "default";
    let instructions = instructions.map(str::trim).filter(|s| !s.is_empty());
    match (has_voice, instructions) {
        (true, Some(instr)) => Some(format!("{voice}\n{instr}")),
        (true, None) => Some(voice.to_owned()),
        (false, Some(instr)) => Some(instr.to_owned()),
        (false, None) => None,
    }
}

pub(super) async fn speech(State(api): State<Arc<Api>>, Extension(id): Extension<RequestId>, body: Body) -> Response {
    let setup = async {
        let raw = bytes(body).await?;
        let req: AudioSpeechRequest = parse(&raw, "audio speech")?;
        if let Some(speed) = req.speed
            && (!speed.is_finite() || speed != 1.0)
        {
            return Err(invalid(
                "speed",
                format!("nothing ran: speed is {speed}; only 1.0 is supported"),
            ));
        }
        let format = match req.response_format.as_deref() {
            None | Some("wav") => AudioFormat::Wav,
            Some("pcm") => AudioFormat::Pcm,
            Some(other) => {
                return Err(invalid(
                    "response_format",
                    format!("nothing ran: response_format is {other:?}; give \"wav\" or \"pcm\""),
                ));
            }
        };
        let sample = (req.seed.is_some() || req.temperature.is_some()).then_some(Sample {
            seed: req.seed,
            temperature: req.temperature,
            ..Sample::default()
        });
        let mut messages = Vec::new();
        if let Some(system) = voice_system_message(&req.voice, req.instructions.as_deref()) {
            messages.push(Message::system(system));
        }
        messages.push(Message::user(req.input.clone()));
        Ok::<_, Failure>((req, format, sample, messages))
    }
    .await;

    let (req, format, sample, messages) = match setup {
        Ok(ok) => ok,
        Err(failure) => return failure.respond(&id),
    };

    let response = if let Some((service, model)) = crate::http::voice::route(&api, &req.model) {
        if model.status != ModelStatus::Ready {
            return Failure::unavailable(&model).respond(&id);
        }
        let mut options = Map::new();
        if let Some(language) = req.language {
            options.insert("language".to_owned(), Value::String(language));
        }
        let gen_req = GenerationRequest {
            model: req.model,
            context: Context::new(false, messages),
            max_tokens: 1,
            sample,
            stream: None,
            decisions: Vec::new(),
            class: None,
            priority: None,
            output: Some(Output {
                mime: crate::http::voice::WAV.to_owned(),
                options,
            }),
            previews: None,
        };
        crate::http::voice::generation(Arc::clone(&api), service, model, gen_req, id.clone()).await
    } else {
        let (served, _model_name) = match api.route_text(&req.model) {
            Ok(found) => found,
            Err(failure) => return failure.respond(&id),
        };
        if served.service.speech_out().is_none() {
            return invalid(
                "model",
                format!(
                    "nothing ran: model {} does not output audio; send speech requests to a speech model",
                    served.service.model()
                ),
            )
            .respond(&id);
        }
        let mut options = Map::new();
        options.insert("mode".to_owned(), Value::String("speech".to_owned()));
        let max_tokens = served.service.config().context_tokens.min(u32::MAX as usize) as u32;
        let gen_req = GenerationRequest {
            model: req.model,
            context: Context::new(false, messages),
            max_tokens,
            sample,
            stream: None,
            decisions: Vec::new(),
            class: None,
            priority: None,
            output: Some(Output {
                mime: crate::http::speech_out::WAV.to_owned(),
                options,
            }),
            previews: None,
        };
        crate::http::speech_out::generation(Arc::clone(&api), served, gen_req, id.clone()).await
    };

    if response.status() != StatusCode::OK {
        return response;
    }
    let body_bytes = match response.into_body().collect().await {
        Ok(collected) => collected.to_bytes(),
        Err(error) => {
            return api
                .failed(ServiceError::internal(format!("cannot read speech response: {error}")))
                .respond(&id);
        }
    };
    let done: GenerationDone = match serde_json::from_slice(&body_bytes) {
        Ok(done) => done,
        Err(error) => {
            return api
                .failed(ServiceError::internal(format!(
                    "cannot decode speech response: {error}"
                )))
                .respond(&id);
        }
    };
    let Some(output) = done.outputs.first() else {
        return api
            .failed(ServiceError::internal("speech generation returned no audio output"))
            .respond(&id);
    };
    let obj_id = output.id.to_string();
    let inner = Arc::clone(&api);
    let wav = match api.call(move || read_object_blocking(&inner, &obj_id)).await {
        Ok(wav) => wav,
        Err(failure) => return failure.respond(&id),
    };
    let (content_type, payload) = match format {
        AudioFormat::Wav => ("audio/wav", wav),
        AudioFormat::Pcm => {
            if wav.len() < 44 || &wav[..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
                return api
                    .failed(ServiceError::internal(
                        "speech generation produced an invalid WAV header",
                    ))
                    .respond(&id);
            }
            ("audio/pcm", wav[44..].to_vec())
        }
    };
    (StatusCode::OK, [(header::CONTENT_TYPE, content_type)], payload).into_response()
}

//! `POST /v1/images/generations` and `POST /v1/images/edits` backed by `http::image::generation`.

use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Extension, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::Response;
use http_body_util::BodyExt;
use nagaya_api::context::Context;
use nagaya_api::generation::{GenerationDone, GenerationRequest, Output, Sample};
use nagaya_api::identity::ModelStatus;
use nagaya_api::message::{Content, Message, Part, Role};
use nagaya_api::openai::{ImageEditRequest, ImageGenerationRequest, ImageObject, ImagesResponse};
use serde_json::{Map, Value};

use super::multipart;
use super::{
    created, decode_base64, encode_base64, intern_blocking, invalid, lookup_mime_blocking, parse_data_uri,
    read_object_blocking,
};
use crate::http::errors::{Failure, parse};
use crate::http::routes::{bytes, json};
use crate::http::{Api, RequestId};
use crate::service::error::ServiceError;

#[derive(Clone, Copy)]
enum ResponseFormat {
    B64Json,
    Url,
}

enum PendingImage {
    Inline { bytes: Vec<u8>, mime: String },
    Held { id: String },
}

fn parse_size(raw: &str) -> Result<(u64, u64), Failure> {
    let (w, h) = raw.split_once('x').ok_or_else(|| {
        invalid(
            "size",
            format!("nothing ran: size {raw:?} is not WxH; give a size such as \"1024x1024\""),
        )
    })?;
    let width: u64 = w.parse().map_err(|_| {
        invalid(
            "size",
            format!("nothing ran: size {raw:?} has an invalid width; give WxH such as \"1024x1024\""),
        )
    })?;
    let height: u64 = h.parse().map_err(|_| {
        invalid(
            "size",
            format!("nothing ran: size {raw:?} has an invalid height; give WxH such as \"1024x1024\""),
        )
    })?;
    if width == 0 || height == 0 {
        return Err(invalid(
            "size",
            format!("nothing ran: size {raw:?} must have positive width and height"),
        ));
    }
    Ok((width, height))
}

fn parse_response_format(raw: Option<&str>) -> Result<ResponseFormat, Failure> {
    match raw {
        None | Some("b64_json") => Ok(ResponseFormat::B64Json),
        Some("url") => Ok(ResponseFormat::Url),
        Some(other) => Err(invalid(
            "response_format",
            format!("nothing ran: response_format is {other:?}; give \"b64_json\" or \"url\""),
        )),
    }
}

fn validate_n(n: Option<u32>) -> Result<u32, Failure> {
    let count = n.unwrap_or(1);
    if !(1..=4).contains(&count) {
        return Err(invalid(
            "n",
            format!("nothing ran: n is {count}; give an integer from 1 to 4"),
        ));
    }
    Ok(count)
}

fn parse_json_image(raw: &str, param: &str) -> Result<PendingImage, Failure> {
    if raw.starts_with("data:") {
        let (mime, bytes) = parse_data_uri(raw, param)?;
        Ok(PendingImage::Inline { bytes, mime })
    } else if raw.starts_with("blake3:") {
        if let Some(problem) = nagaya_api::content_id_problem(raw) {
            return Err(invalid(param, format!("nothing ran: {param} {problem}")));
        }
        Ok(PendingImage::Held { id: raw.to_owned() })
    } else {
        let bytes = decode_base64(raw, param)?;
        Ok(PendingImage::Inline {
            bytes,
            mime: crate::http::image::PNG.to_owned(),
        })
    }
}

async fn resolve_image_part(api: &Arc<Api>, item: PendingImage, param: &str) -> Result<Part, Failure> {
    match item {
        PendingImage::Inline { bytes, mime } => {
            let inner = Arc::clone(api);
            let id = api
                .call({
                    let mime = mime.clone();
                    move || intern_blocking(&inner, &bytes, &mime)
                })
                .await?;
            Ok(Part::Object {
                id: format!("blake3:{}", id.hex()),
                mime,
            })
        }
        PendingImage::Held { id } => {
            let inner = Arc::clone(api);
            let id_copy = id.clone();
            let param = param.to_owned();
            let mime = api.call(move || lookup_mime_blocking(&inner, &id_copy, &param)).await?;
            Ok(Part::Object { id, mime })
        }
    }
}

async fn finish_response(
    api: Arc<Api>,
    service: Arc<crate::image::ImageService>,
    model: nagaya_api::identity::ServedModel,
    gen_req: GenerationRequest,
    format: ResponseFormat,
    id: RequestId,
) -> Response {
    let response = crate::http::image::generation(Arc::clone(&api), service, model, gen_req, id.clone()).await;
    if response.status() != StatusCode::OK {
        return response;
    }
    let body_bytes = match response.into_body().collect().await {
        Ok(collected) => collected.to_bytes(),
        Err(error) => {
            return api
                .failed(ServiceError::internal(format!("cannot read image response: {error}")))
                .respond(&id);
        }
    };
    let done: GenerationDone = match serde_json::from_slice(&body_bytes) {
        Ok(done) => done,
        Err(error) => {
            return api
                .failed(ServiceError::internal(format!("cannot decode image response: {error}")))
                .respond(&id);
        }
    };
    let data = match format {
        ResponseFormat::Url => done
            .outputs
            .into_iter()
            .map(|output| ImageObject {
                b64_json: None,
                url: Some(format!("/v1/nagaya/objects/{}", output.id)),
            })
            .collect(),
        ResponseFormat::B64Json => {
            let ids: Vec<String> = done.outputs.into_iter().map(|o| o.id.to_string()).collect();
            let inner = Arc::clone(&api);
            let encoded = api
                .call(move || {
                    ids.into_iter()
                        .map(|obj_id| {
                            let bytes = read_object_blocking(&inner, &obj_id)?;
                            Ok(encode_base64(&bytes))
                        })
                        .collect::<Result<Vec<_>, ServiceError>>()
                })
                .await;
            match encoded {
                Ok(list) => list
                    .into_iter()
                    .map(|b64| ImageObject {
                        b64_json: Some(b64),
                        url: None,
                    })
                    .collect(),
                Err(failure) => return failure.respond(&id),
            }
        }
    };
    json(
        StatusCode::OK,
        &ImagesResponse {
            created: created(),
            data,
        },
    )
}

fn route_image(
    api: &Api,
    name: &str,
) -> Result<(Arc<crate::image::ImageService>, nagaya_api::identity::ServedModel), Failure> {
    if let Some((service, model)) = crate::http::image::route(api, name) {
        if model.status != ModelStatus::Ready {
            return Err(Failure::unavailable(&model));
        }
        return Ok((service, model));
    }
    let identity = api.identity();
    let served = identity.route(name).map_err(ServiceError::Invalid)?;
    if served.status != ModelStatus::Ready {
        return Err(Failure::unavailable(served));
    }
    Err(invalid(
        "model",
        format!(
            "nothing ran: model {} does not serve image generations here",
            served.model
        ),
    ))
}

fn build_options(
    size: Option<(u64, u64)>,
    n: u32,
    steps: Option<u32>,
    cfg_scale: Option<f64>,
    strength: Option<f64>,
    negative_prompt: Option<String>,
) -> Map<String, Value> {
    let mut options = Map::new();
    if let Some((width, height)) = size {
        options.insert("width".to_owned(), Value::from(width));
        options.insert("height".to_owned(), Value::from(height));
    }
    options.insert("count".to_owned(), Value::from(n));
    if let Some(steps) = steps {
        options.insert("steps".to_owned(), Value::from(steps));
    }
    if let Some(cfg) = cfg_scale {
        options.insert("cfg".to_owned(), Value::from(cfg));
    }
    if let Some(strength) = strength {
        options.insert("strength".to_owned(), Value::from(strength));
    }
    if let Some(negative) = negative_prompt {
        options.insert("negative".to_owned(), Value::String(negative));
    }
    options
}

pub(super) async fn generations(
    State(api): State<Arc<Api>>,
    Extension(id): Extension<RequestId>,
    body: Body,
) -> Response {
    let setup = async {
        let raw = bytes(body).await?;
        let req: ImageGenerationRequest = parse(&raw, "image generation")?;
        let size = parse_size(req.size.as_deref().unwrap_or("1024x1024"))?;
        let n = validate_n(req.n)?;
        let format = parse_response_format(req.response_format.as_deref())?;
        let (service, model) = route_image(&api, &req.model)?;
        let options = build_options(Some(size), n, req.steps, req.cfg_scale, None, req.negative_prompt);
        let gen_req = GenerationRequest {
            model: req.model,
            context: Context::new(false, vec![Message::user(req.prompt)]),
            max_tokens: 1,
            sample: req.seed.map(|seed| Sample {
                seed: Some(seed),
                ..Sample::default()
            }),
            stream: None,
            decisions: Vec::new(),
            class: None,
            priority: None,
            output: Some(Output {
                mime: crate::http::image::PNG.to_owned(),
                options,
            }),
            previews: None,
        };
        Ok::<_, Failure>((service, model, gen_req, format))
    }
    .await;
    match setup {
        Ok((service, model, gen_req, format)) => finish_response(api, service, model, gen_req, format, id).await,
        Err(failure) => failure.respond(&id),
    }
}

struct EditInputs {
    model: String,
    prompt: String,
    image: PendingImage,
    mask: Option<PendingImage>,
    size: Option<(u64, u64)>,
    n: u32,
    format: ResponseFormat,
    seed: Option<u64>,
    steps: Option<u32>,
    strength: Option<f64>,
    cfg_scale: Option<f64>,
    negative_prompt: Option<String>,
}

fn parse_edit_multipart(content_type: &str, raw: &[u8]) -> Result<EditInputs, Failure> {
    let parts = multipart::parse(content_type, raw)?;
    let mut model = None;
    let mut prompt = None;
    let mut image = None;
    let mut mask = None;
    let mut size = None;
    let mut n = None;
    let mut response_format = None;
    let mut seed = None;
    let mut steps = None;
    let mut strength = None;
    let mut cfg_scale = None;
    let mut negative_prompt = None;

    let text = |name: &str, data: &[u8]| -> Result<String, Failure> {
        String::from_utf8(data.to_vec()).map_err(|_| {
            invalid(
                name,
                format!("nothing ran: multipart field `{name}` is not valid UTF-8"),
            )
        })
    };

    for part in parts {
        match part.name.as_str() {
            "model" => model = Some(text("model", &part.data)?),
            "prompt" => prompt = Some(text("prompt", &part.data)?),
            "size" => {
                let s = text("size", &part.data)?;
                size = Some(parse_size(&s)?);
            }
            "n" => {
                let s = text("n", &part.data)?;
                n = Some(
                    s.parse::<u32>()
                        .map_err(|_| invalid("n", format!("nothing ran: n is {s:?}; give an integer from 1 to 4")))?,
                );
            }
            "response_format" => response_format = Some(text("response_format", &part.data)?),
            "seed" => {
                let s = text("seed", &part.data)?;
                seed =
                    Some(s.parse::<u64>().map_err(|_| {
                        invalid("seed", format!("nothing ran: seed is {s:?}; give an unsigned integer"))
                    })?);
            }
            "steps" => {
                let s = text("steps", &part.data)?;
                steps =
                    Some(s.parse::<u32>().map_err(|_| {
                        invalid("steps", format!("nothing ran: steps is {s:?}; give a positive integer"))
                    })?);
            }
            "strength" => {
                let s = text("strength", &part.data)?;
                strength = Some(
                    s.parse::<f64>()
                        .map_err(|_| invalid("strength", format!("nothing ran: strength is {s:?}; give a number")))?,
                );
            }
            "cfg_scale" => {
                let s = text("cfg_scale", &part.data)?;
                cfg_scale =
                    Some(s.parse::<f64>().map_err(|_| {
                        invalid("cfg_scale", format!("nothing ran: cfg_scale is {s:?}; give a number"))
                    })?);
            }
            "negative_prompt" => negative_prompt = Some(text("negative_prompt", &part.data)?),
            "image" => {
                image = Some(PendingImage::Inline {
                    bytes: part.data.to_vec(),
                    mime: part.content_type.unwrap_or_else(|| crate::http::image::PNG.to_owned()),
                });
            }
            "mask" => {
                mask = Some(PendingImage::Inline {
                    bytes: part.data.to_vec(),
                    mime: part.content_type.unwrap_or_else(|| crate::http::image::PNG.to_owned()),
                });
            }
            other => {
                return Err(invalid(
                    other,
                    format!("nothing ran: unknown multipart field `{other}`"),
                ));
            }
        }
    }

    Ok(EditInputs {
        model: model.ok_or_else(|| invalid("model", "nothing ran: missing multipart field `model`"))?,
        prompt: prompt.ok_or_else(|| invalid("prompt", "nothing ran: missing multipart field `prompt`"))?,
        image: image.ok_or_else(|| invalid("image", "nothing ran: missing multipart field `image`"))?,
        mask,
        size,
        n: validate_n(n)?,
        format: parse_response_format(response_format.as_deref())?,
        seed,
        steps,
        strength,
        cfg_scale,
        negative_prompt,
    })
}

pub(super) async fn edits(
    State(api): State<Arc<Api>>,
    Extension(id): Extension<RequestId>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let setup = async {
        let raw = bytes(body).await?;
        let ct = headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        let inputs = if multipart::is_multipart(ct) {
            parse_edit_multipart(ct, &raw)?
        } else {
            let req: ImageEditRequest = parse(&raw, "image edit")?;
            EditInputs {
                model: req.model,
                prompt: req.prompt,
                image: parse_json_image(&req.image, "image")?,
                mask: req.mask.as_deref().map(|m| parse_json_image(m, "mask")).transpose()?,
                size: req.size.as_deref().map(parse_size).transpose()?,
                n: validate_n(req.n)?,
                format: parse_response_format(req.response_format.as_deref())?,
                seed: req.seed,
                steps: req.steps,
                strength: req.strength,
                cfg_scale: req.cfg_scale,
                negative_prompt: req.negative_prompt,
            }
        };
        let (service, model) = route_image(&api, &inputs.model)?;
        let mut msg_parts = vec![
            Part::Text { text: inputs.prompt },
            resolve_image_part(&api, inputs.image, "image").await?,
        ];
        if let Some(mask) = inputs.mask {
            msg_parts.push(resolve_image_part(&api, mask, "mask").await?);
        }
        let message = Message {
            role: Role::User,
            content: Some(Content::Parts(msg_parts)),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            is_error: false,
            snap: false,
            open: false,
        };
        let options = build_options(
            inputs.size,
            inputs.n,
            inputs.steps,
            inputs.cfg_scale,
            inputs.strength,
            inputs.negative_prompt,
        );
        let gen_req = GenerationRequest {
            model: inputs.model,
            context: Context::new(false, vec![message]),
            max_tokens: 1,
            sample: inputs.seed.map(|seed| Sample {
                seed: Some(seed),
                ..Sample::default()
            }),
            stream: None,
            decisions: Vec::new(),
            class: None,
            priority: None,
            output: Some(Output {
                mime: crate::http::image::PNG.to_owned(),
                options,
            }),
            previews: None,
        };
        Ok::<_, Failure>((service, model, gen_req, inputs.format))
    }
    .await;
    match setup {
        Ok((service, model, gen_req, format)) => finish_response(api, service, model, gen_req, format, id).await,
        Err(failure) => failure.respond(&id),
    }
}

//! Incremental UTF-8 Server-Sent Events (SSE) parser and stream decoders.

use std::collections::VecDeque;
use std::time::Duration;

use futures_util::stream;
use http_body_util::BodyExt;
use hyper::body::Incoming;
use nagaya_api::error::{ErrorBody, ErrorType};
use nagaya_api::generation::StreamEvent;
use nagaya_api::openai::ChatCompletionChunk;

use crate::transport::excerpt;
use crate::{ClientError, EventStream};

/// One complete SSE frame delimited by a blank line or (in lenient mode) EOF.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SseFrame {
    pub(crate) event: Option<String>,
    pub(crate) data: String,
}

/// Incremental SSE parser operating byte-by-byte over arbitrary chunks.
///
/// Supports LF, CRLF, and lone CR line ends and decodes UTF-8 only when a line ends, so multi-byte
/// sequences split across TCP chunks decode cleanly.
#[derive(Debug, Default)]
pub(crate) struct SseParser {
    line: Vec<u8>,
    after_cr: bool,
    event: Option<String>,
    data_lines: Vec<String>,
    started: bool,
}

impl SseParser {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Feed a chunk of response bytes and return every frame completed by it.
    pub(crate) fn push(&mut self, chunk: &[u8]) -> Result<Vec<SseFrame>, ClientError> {
        let mut out = Vec::new();
        for &b in chunk {
            let after_cr = std::mem::replace(&mut self.after_cr, b == b'\r');
            match b {
                b'\n' if after_cr => {}
                b'\n' | b'\r' => {
                    let raw_line = std::mem::take(&mut self.line);
                    if let Some(frame) = self.line_ended(&raw_line)? {
                        out.push(frame);
                    }
                }
                _ => self.line.push(b),
            }
        }
        Ok(out)
    }

    /// Flush any trailing line and pending frame on EOF (lenient mode for OpenAI streams).
    pub(crate) fn finish_lenient(mut self) -> Result<Option<SseFrame>, ClientError> {
        if !self.line.is_empty() {
            let raw_line = std::mem::take(&mut self.line);
            if let Some(frame) = self.line_ended(&raw_line)? {
                return Ok(Some(frame));
            }
        }
        Ok(self.flush_frame())
    }

    /// Reject EOF that occurs mid-line or mid-event (strict mode for native `/v1/nagaya` streams).
    pub(crate) fn finish_strict(&self) -> Result<(), ClientError> {
        if !self.line.is_empty() {
            return Err(ClientError::Truncated(format!(
                "it ended inside a line: {:?}",
                String::from_utf8_lossy(&self.line)
            )));
        }
        if self.started {
            return Err(ClientError::Truncated("it ended inside an event".to_owned()));
        }
        Ok(())
    }

    fn line_ended(&mut self, raw_line: &[u8]) -> Result<Option<SseFrame>, ClientError> {
        if raw_line.is_empty() {
            return Ok(self.flush_frame());
        }
        if raw_line[0] == b':' {
            return Ok(None);
        }
        let line = std::str::from_utf8(raw_line).map_err(|e| ClientError::Decode {
            what: "event stream",
            message: format!("invalid UTF-8 in SSE stream: {e}"),
            body: excerpt(raw_line),
        })?;
        let (field, value) = match line.split_once(':') {
            Some((f, rest)) => (f, rest.strip_prefix(' ').unwrap_or(rest)),
            None => (line, ""),
        };
        self.started = true;
        match field {
            "event" => self.event = Some(value.to_owned()),
            "data" => self.data_lines.push(value.to_owned()),
            _ => {}
        }
        Ok(None)
    }

    fn flush_frame(&mut self) -> Option<SseFrame> {
        let event = self.event.take();
        let started = std::mem::replace(&mut self.started, false);
        if !started || self.data_lines.is_empty() {
            return None;
        }
        let data = self.data_lines.join("\n");
        self.data_lines.clear();
        Some(SseFrame { event, data })
    }
}

/// Disposition returned by a frame mapper inside [`decode_sse_stream`].
pub(crate) enum FrameAction<T> {
    Emit(T),
    EmitLast(T),
    Skip,
    Stop,
}

async fn next_frame(
    body: &mut Incoming,
    idle: Option<Duration>,
) -> Result<Option<hyper::body::Frame<bytes::Bytes>>, ClientError> {
    match idle {
        Some(duration) => match tokio::time::timeout(duration, body.frame()).await {
            Err(_) => Err(ClientError::Timeout),
            Ok(Some(Ok(frame))) => Ok(Some(frame)),
            Ok(Some(Err(err))) => Err(ClientError::Transport(format!("SSE body read failed: {err}"))),
            Ok(None) => Ok(None),
        },
        None => match body.frame().await {
            Some(Ok(frame)) => Ok(Some(frame)),
            Some(Err(err)) => Err(ClientError::Transport(format!("SSE body read failed: {err}"))),
            None => Ok(None),
        },
    }
}

/// Convert a hyper response body into a typed lenient [`EventStream`] (flushes trailing frame on EOF).
pub(crate) fn decode_sse_stream<T, F>(body: Incoming, idle: Option<Duration>, mapper: F) -> EventStream<T>
where
    T: Send + 'static,
    F: FnMut(SseFrame) -> Result<FrameAction<T>, ClientError> + Send + 'static,
{
    decode_sse_stream_inner(body, idle, false, mapper)
}

/// Convert a native `/v1/nagaya/generations` SSE response body into a strict [`EventStream`].
///
/// Stops after `StreamEvent::Done(_)` or `StreamEvent::Error(_)`, and fails with
/// [`ClientError::Truncated`] if the stream ends before either terminal event arrives.
pub(crate) fn decode_native_sse_stream(body: Incoming, idle: Option<Duration>) -> EventStream<StreamEvent> {
    decode_sse_stream_inner(body, idle, true, decode_stream_event)
}

fn decode_sse_stream_inner<T, F>(body: Incoming, idle: Option<Duration>, strict: bool, mapper: F) -> EventStream<T>
where
    T: Send + 'static,
    F: FnMut(SseFrame) -> Result<FrameAction<T>, ClientError> + Send + 'static,
{
    struct State<F> {
        body: Incoming,
        idle: Option<Duration>,
        strict: bool,
        parser: Option<SseParser>,
        pending: VecDeque<SseFrame>,
        mapper: F,
        done: bool,
    }

    let state = State {
        body,
        idle,
        strict,
        parser: Some(SseParser::new()),
        pending: VecDeque::new(),
        mapper,
        done: false,
    };

    Box::pin(stream::unfold(state, |mut state| async move {
        loop {
            if state.done {
                return None;
            }
            if let Some(frame) = state.pending.pop_front() {
                match (state.mapper)(frame) {
                    Ok(FrameAction::Emit(item)) => return Some((Ok(item), state)),
                    Ok(FrameAction::EmitLast(item)) => {
                        state.done = true;
                        return Some((Ok(item), state));
                    }
                    Ok(FrameAction::Skip) => continue,
                    Ok(FrameAction::Stop) => {
                        return None;
                    }
                    Err(err) => {
                        state.done = true;
                        return Some((Err(err), state));
                    }
                }
            }
            state.parser.as_ref()?;
            match next_frame(&mut state.body, state.idle).await {
                Ok(Some(frame)) => {
                    if let Ok(data) = frame.into_data() {
                        let parser = state.parser.as_mut().expect("checked parser present");
                        match parser.push(&data) {
                            Ok(frames) => state.pending.extend(frames),
                            Err(err) => {
                                state.done = true;
                                return Some((Err(err), state));
                            }
                        }
                    }
                    // HTTP trailers are ignored.
                }
                Err(err) => {
                    state.done = true;
                    return Some((Err(err), state));
                }
                Ok(None) => {
                    let parser = state.parser.take().expect("checked parser present");
                    if state.strict {
                        state.done = true;
                        let err = parser
                            .finish_strict()
                            .err()
                            .unwrap_or_else(|| ClientError::Truncated("the connection closed".to_owned()));
                        return Some((Err(err), state));
                    }
                    match parser.finish_lenient() {
                        Ok(Some(frame)) => state.pending.push_back(frame),
                        Ok(None) => {
                            return None;
                        }
                        Err(err) => {
                            state.done = true;
                            return Some((Err(err), state));
                        }
                    }
                }
            }
        }
    }))
}

/// Decode a native `/v1/nagaya/generations` SSE frame into a [`StreamEvent`].
pub(crate) fn decode_stream_event(frame: SseFrame) -> Result<FrameAction<StreamEvent>, ClientError> {
    let name = frame.event.as_deref().unwrap_or("message");
    match StreamEvent::parse(name, &frame.data) {
        Ok(Some(ev @ (StreamEvent::Done(_) | StreamEvent::Error(_)))) => Ok(FrameAction::EmitLast(ev)),
        Ok(Some(ev)) => Ok(FrameAction::Emit(ev)),
        Ok(None) => Ok(FrameAction::Skip),
        Err(msg) => Err(ClientError::Decode {
            what: "event stream",
            message: msg,
            body: excerpt(frame.data.as_bytes()),
        }),
    }
}

/// Decode an OpenAI `/v1/chat/completions` SSE frame into a [`ChatCompletionChunk`].
///
/// Terminates cleanly on `[DONE]` and maps embedded [`ErrorBody`] payloads to [`ClientError::Api`].
pub(crate) fn decode_openai_chunk(
    frame: SseFrame,
    header_request_id: Option<&str>,
) -> Result<FrameAction<ChatCompletionChunk>, ClientError> {
    if frame.data == "[DONE]" {
        return Ok(FrameAction::Stop);
    }
    match serde_json::from_str::<ChatCompletionChunk>(&frame.data) {
        Ok(chunk) => Ok(FrameAction::Emit(chunk)),
        Err(chunk_err) => {
            if let Ok(err_body) = serde_json::from_str::<ErrorBody>(&frame.data) {
                let status = status_for_error_type(err_body.error.r#type);
                let request_id = err_body.request_id.or_else(|| header_request_id.map(str::to_owned));
                return Err(ClientError::Api {
                    status,
                    request_id,
                    retry_after: None,
                    body: excerpt(frame.data.as_bytes()),
                    error: err_body.error,
                });
            }
            Err(ClientError::Decode {
                what: "openai sse chunk",
                message: format!("failed to decode OpenAI SSE chunk: {chunk_err}"),
                body: excerpt(frame.data.as_bytes()),
            })
        }
    }
}

pub(crate) fn status_for_error_type(kind: ErrorType) -> u16 {
    match kind {
        ErrorType::InvalidRequest | ErrorType::ContextFull => 400,
        ErrorType::NotFound => 404,
        ErrorType::TooLarge => 413,
        ErrorType::Busy => 429,
        ErrorType::Unavailable | ErrorType::ModelUnavailable => 503,
        ErrorType::Timeout => 504,
        ErrorType::Internal => 500,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parser_handles_splits_crlf_comments_multiline_and_eof_flush() {
        let mut parser = SseParser::new();
        // Split multibyte UTF-8 'é' (0xC3 0xA9) across chunks and use CRLF + comment.
        let mut frames = Vec::new();
        frames.extend(parser.push(b": keepalive\r\nevent: token\r\n").unwrap());
        assert!(frames.is_empty());
        frames.extend(
            parser
                .push(&[b'd', b'a', b't', b'a', b':', b' ', b'c', b'a', b'f', 0xC3])
                .unwrap(),
        );
        assert!(frames.is_empty());
        frames.extend(
            parser
                .push(&[
                    0xA9, b'\r', b'\n', b'd', b'a', b't', b'a', b':', b' ', b'2', b'\n', b'\n',
                ])
                .unwrap(),
        );
        assert_eq!(
            frames,
            vec![SseFrame {
                event: Some("token".to_owned()),
                data: "café\n2".to_owned(),
            }]
        );

        // Trailing data without final blank line flushes at EOF in lenient mode.
        assert!(parser.push(b"data: [DONE]").unwrap().is_empty());
        assert_eq!(
            parser.finish_lenient().unwrap(),
            Some(SseFrame {
                event: None,
                data: "[DONE]".to_owned(),
            })
        );
    }

    #[test]
    fn parser_ignores_unknown_fields_and_event_without_data() {
        let mut parser = SseParser::new();
        let frames = parser
            .push(b"id: 7\nretry: 1000\nevent: empty\n\ndata: {}\n\n")
            .unwrap();
        assert_eq!(
            frames,
            vec![SseFrame {
                event: None,
                data: "{}".to_owned(),
            }]
        );
    }

    #[test]
    fn parser_rejects_invalid_utf8() {
        let mut parser = SseParser::new();
        let err = parser
            .push(&[b'd', b'a', b't', b'a', b':', b' ', 0xFF, b'\n'])
            .unwrap_err();
        assert!(matches!(err, ClientError::Decode { .. }));
    }

    #[test]
    fn openai_decoder_handles_done_and_embedded_error_body() {
        let done = SseFrame {
            event: Some("ignored".to_owned()),
            data: "[DONE]".to_owned(),
        };
        assert!(matches!(decode_openai_chunk(done, None).unwrap(), FrameAction::Stop));

        let err_json = serde_json::json!({
            "error": {"type": "busy", "message": "queue full"},
            "request_id": "req_1"
        })
        .to_string();
        let err = match decode_openai_chunk(
            SseFrame {
                event: None,
                data: err_json,
            },
            Some("req_header"),
        ) {
            Err(err) => err,
            Ok(_) => panic!("expected ClientError::Api"),
        };
        match err {
            ClientError::Api {
                status,
                request_id,
                error,
                ..
            } => {
                assert_eq!(status, 429);
                assert_eq!(request_id.as_deref(), Some("req_1"));
                assert_eq!(error.r#type, ErrorType::Busy);
            }
            other => panic!("expected ClientError::Api, got {other:?}"),
        }
    }

    #[test]
    fn parser_handles_lf_crlf_and_lone_cr_across_chunk_sizes() {
        let lf = "event: token\ndata: {\"a\":1}\n\n: comment\nevent: done\ndata: x\ndata: y\n\n";
        let want = vec![
            SseFrame {
                event: Some("token".to_owned()),
                data: "{\"a\":1}".to_owned(),
            },
            SseFrame {
                event: Some("done".to_owned()),
                data: "x\ny".to_owned(),
            },
        ];
        for text in [lf.to_owned(), lf.replace('\n', "\r\n"), lf.replace('\n', "\r")] {
            for chunk in [1, 2, 3, 5, 64] {
                let mut parser = SseParser::new();
                let mut frames = Vec::new();
                for piece in text.as_bytes().chunks(chunk) {
                    frames.extend(parser.push(piece).unwrap());
                }
                parser.finish_strict().unwrap();
                assert_eq!(frames, want, "{text:?} in chunks of {chunk}");
            }
        }
    }

    #[test]
    fn finish_strict_rejects_mid_line_and_mid_event_eof() {
        let mut mid_line = SseParser::new();
        mid_line.push(b"event: token\ndata: {\"a\"").unwrap();
        assert!(matches!(
            mid_line.finish_strict(),
            Err(ClientError::Truncated(msg)) if msg.contains("inside a line")
        ));

        let mut mid_event = SseParser::new();
        mid_event.push(b"event: token\ndata: {}\n").unwrap();
        assert!(matches!(
            mid_event.finish_strict(),
            Err(ClientError::Truncated(msg)) if msg.contains("inside an event")
        ));

        let empty = SseParser::new();
        empty.finish_strict().unwrap();
    }
}

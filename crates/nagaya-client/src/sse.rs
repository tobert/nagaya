//! Incremental UTF-8 Server-Sent Events (SSE) parser and stream decoders.

use std::collections::VecDeque;

use futures_util::stream;
use http_body_util::BodyExt;
use hyper::body::Incoming;
use nagaya_api::error::{ErrorBody, ErrorType};
use nagaya_api::generation::StreamEvent;
use nagaya_api::openai::ChatCompletionChunk;

use crate::{ClientError, EventStream};

/// One complete SSE frame delimited by a blank line or EOF.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SseFrame {
    pub(crate) event: Option<String>,
    pub(crate) data: String,
}

/// Incremental SSE parser operating over arbitrary byte chunks.
///
/// Bytes are buffered until `\n` (or EOF) so multi-byte UTF-8 sequences split across TCP chunks
/// decode cleanly without spurious errors.
#[derive(Debug, Default)]
pub(crate) struct SseParser {
    buf: Vec<u8>,
    event: Option<String>,
    data_lines: Vec<String>,
}

impl SseParser {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Feed a chunk of response bytes and return every frame completed by it.
    pub(crate) fn push(&mut self, chunk: &[u8]) -> Result<Vec<SseFrame>, ClientError> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let mut raw_line: Vec<u8> = self.buf.drain(..=pos).collect();
            raw_line.pop(); // trailing '\n'
            if raw_line.last() == Some(&b'\r') {
                raw_line.pop();
            }
            let line = std::str::from_utf8(&raw_line)
                .map_err(|e| ClientError::Decode(format!("invalid UTF-8 in SSE stream: {e}")))?;
            if let Some(frame) = self.process_line(line) {
                out.push(frame);
            }
        }
        Ok(out)
    }

    /// Flush any trailing line and pending frame on EOF.
    pub(crate) fn finish(mut self) -> Result<Option<SseFrame>, ClientError> {
        if !self.buf.is_empty() {
            if self.buf.last() == Some(&b'\r') {
                self.buf.pop();
            }
            let raw = std::mem::take(&mut self.buf);
            let line = std::str::from_utf8(&raw)
                .map_err(|e| ClientError::Decode(format!("invalid UTF-8 at end of SSE stream: {e}")))?;
            if let Some(frame) = self.process_line(line) {
                return Ok(Some(frame));
            }
        }
        Ok(self.flush_frame())
    }

    fn process_line(&mut self, line: &str) -> Option<SseFrame> {
        if line.is_empty() {
            return self.flush_frame();
        }
        if line.starts_with(':') {
            return None;
        }
        let (field, value) = match line.split_once(':') {
            Some((f, rest)) => (f, rest.strip_prefix(' ').unwrap_or(rest)),
            None => (line, ""),
        };
        match field {
            "event" => self.event = Some(value.to_owned()),
            "data" => self.data_lines.push(value.to_owned()),
            _ => {}
        }
        None
    }

    fn flush_frame(&mut self) -> Option<SseFrame> {
        let event = self.event.take();
        if self.data_lines.is_empty() {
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
    Skip,
    Stop,
}

/// Convert a hyper response body into a typed [`EventStream`].
pub(crate) fn decode_sse_stream<T, F>(body: Incoming, mapper: F) -> EventStream<T>
where
    T: Send + 'static,
    F: FnMut(SseFrame) -> Result<FrameAction<T>, ClientError> + Send + 'static,
{
    struct State<F> {
        body: Incoming,
        parser: Option<SseParser>,
        pending: VecDeque<SseFrame>,
        mapper: F,
        done: bool,
    }

    let state = State {
        body,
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
            match state.body.frame().await {
                Some(Ok(frame)) => {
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
                Some(Err(err)) => {
                    state.done = true;
                    return Some((
                        Err(ClientError::Transport(format!("SSE body read failed: {err}"))),
                        state,
                    ));
                }
                None => {
                    let parser = state.parser.take().expect("checked parser present");
                    match parser.finish() {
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
        Ok(Some(ev)) => Ok(FrameAction::Emit(ev)),
        Ok(None) => Ok(FrameAction::Skip),
        Err(msg) => Err(ClientError::Decode(msg)),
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
                    error: err_body.error,
                });
            }
            Err(ClientError::Decode(format!(
                "failed to decode OpenAI SSE chunk: {chunk_err}"
            )))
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

        // Trailing data without final blank line flushes at EOF.
        assert!(parser.push(b"data: [DONE]").unwrap().is_empty());
        assert_eq!(
            parser.finish().unwrap(),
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
        assert!(matches!(err, ClientError::Decode(_)));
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
            } => {
                assert_eq!(status, 429);
                assert_eq!(request_id.as_deref(), Some("req_1"));
                assert_eq!(error.r#type, ErrorType::Busy);
            }
            other => panic!("expected ClientError::Api, got {other:?}"),
        }
    }
}

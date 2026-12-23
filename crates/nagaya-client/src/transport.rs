//! HTTP/1.1 transport built on `hyper` and `tokio::net::TcpStream`.

use std::fmt::Write as _;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::Bytes;
use futures_util::Stream;
use http::header::{ACCEPT_RANGES, CONTENT_LENGTH, CONTENT_RANGE, CONTENT_TYPE, HOST, RANGE};
use http::{HeaderMap, Method, Request, StatusCode, Uri};
use http_body_util::combinators::UnsyncBoxBody;
use http_body_util::{BodyExt, Empty, Full, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use nagaya_api::error::{ErrorBody, ErrorDetail, ErrorType};
use nagaya_api::ids::{REQUEST_ID_HEADER, TRACEPARENT_HEADER};
use serde::Serialize;
use serde::de::DeserializeOwned;
use tokio::net::TcpStream;

use crate::{AudioSpeechResponse, ClientError, ObjectBytes, ObjectHead};

type RequestBody = UnsyncBoxBody<Bytes, std::io::Error>;

/// Parsed and validated `http://` base URL.
#[derive(Clone, Debug)]
pub(crate) struct ParsedBase {
    normalized: String,
    connect_addr: String,
    host_header: String,
    base_path: String,
}

impl ParsedBase {
    pub(crate) fn parse(raw: &str) -> Result<Self, ClientError> {
        let trimmed = raw.trim_end_matches('/');
        if trimmed.is_empty() {
            return Err(ClientError::InvalidUrl("base URL is empty".to_owned()));
        }
        if trimmed.bytes().any(|b| b.is_ascii_control() || b.is_ascii_whitespace()) {
            return Err(ClientError::InvalidUrl(format!(
                "base URL {raw:?} contains whitespace or control characters"
            )));
        }
        let rest = trimmed.strip_prefix("http://").ok_or_else(|| {
            ClientError::InvalidUrl(format!(
                "unsupported URL scheme in {raw:?}; only http:// base URLs are supported"
            ))
        })?;
        if rest.contains('?') || rest.contains('#') {
            return Err(ClientError::InvalidUrl(format!(
                "base URL {raw:?} must not contain a query string or fragment"
            )));
        }
        let (authority, base_path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], rest[idx..].trim_end_matches('/')),
            None => (rest, ""),
        };
        if authority.is_empty() {
            return Err(ClientError::InvalidUrl(format!("base URL {raw:?} is missing a host")));
        }
        let (host, port) = split_host_port(authority, raw)?;
        let connect_addr = format!("{host}:{port}");
        Ok(Self {
            normalized: trimmed.to_owned(),
            connect_addr,
            host_header: authority.to_owned(),
            base_path: base_path.to_owned(),
        })
    }

    pub(crate) fn as_str(&self) -> &str {
        &self.normalized
    }

    fn build_uri(&self, path: &str, query: Option<&str>) -> Result<Uri, ClientError> {
        let mut s = String::with_capacity(self.base_path.len() + path.len() + query.map_or(0, |q| q.len() + 1));
        s.push_str(&self.base_path);
        if !path.starts_with('/') {
            s.push('/');
        }
        s.push_str(path);
        if let Some(q) = query
            && !q.is_empty()
        {
            s.push('?');
            s.push_str(q);
        }
        s.parse::<Uri>()
            .map_err(|e| ClientError::InvalidUrl(format!("invalid request URI {s:?}: {e}")))
    }
}

fn split_host_port(authority: &str, raw: &str) -> Result<(String, u16), ClientError> {
    if let Some(after_open) = authority.strip_prefix('[') {
        let (ipv6, tail) = after_open
            .split_once(']')
            .ok_or_else(|| ClientError::InvalidUrl(format!("unclosed IPv6 bracket in {raw:?}")))?;
        if ipv6.is_empty() {
            return Err(ClientError::InvalidUrl(format!("empty IPv6 host in {raw:?}")));
        }
        let port = if tail.is_empty() {
            80
        } else if let Some(p) = tail.strip_prefix(':') {
            p.parse::<u16>()
                .map_err(|_| ClientError::InvalidUrl(format!("invalid port {p:?} in {raw:?}")))?
        } else {
            return Err(ClientError::InvalidUrl(format!(
                "invalid authority {authority:?} in {raw:?}"
            )));
        };
        Ok((format!("[{ipv6}]"), port))
    } else if let Some((host, p)) = authority.rsplit_once(':') {
        if host.is_empty() || host.contains(':') {
            return Err(ClientError::InvalidUrl(format!(
                "invalid host in {raw:?}; wrap IPv6 addresses in brackets"
            )));
        }
        let port = p
            .parse::<u16>()
            .map_err(|_| ClientError::InvalidUrl(format!("invalid port {p:?} in {raw:?}")))?;
        Ok((host.to_owned(), port))
    } else {
        Ok((authority.to_owned(), 80))
    }
}

/// Percent-encode bytes that are not safe in a URI path segment (preserving `:` for `blake3:...`).
pub(crate) fn encode_segment(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len());
    for byte in segment.bytes() {
        let safe = byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~' | b':');
        if safe {
            out.push(byte as char);
        } else {
            let _ = write!(&mut out, "%{byte:02X}");
        }
    }
    out
}

/// Percent-encode a query key or value.
fn encode_query_component(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        let safe = byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~');
        if safe {
            out.push(byte as char);
        } else {
            let _ = write!(&mut out, "%{byte:02X}");
        }
    }
    out
}

/// Build a query string from non-empty key/value pairs.
pub(crate) fn build_query(pairs: &[(&str, String)]) -> Option<String> {
    if pairs.is_empty() {
        return None;
    }
    let mut out = String::new();
    for (idx, (k, v)) in pairs.iter().enumerate() {
        if idx > 0 {
            out.push('&');
        }
        out.push_str(&encode_query_component(k));
        out.push('=');
        out.push_str(&encode_query_component(v));
    }
    Some(out)
}

/// Adapter converting an arbitrary `Stream<Item = Result<Bytes, E>>` into hyper `Frame` items.
struct ByteStreamAdapter<S>(S);

impl<S, E> Stream for ByteStreamAdapter<S>
where
    S: Stream<Item = Result<Bytes, E>> + Unpin,
    E: std::error::Error + Send + Sync + 'static,
{
    type Item = Result<Frame<Bytes>, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.0).poll_next(cx).map(|opt| {
            opt.map(|res| {
                res.map(Frame::data)
                    .map_err(|err| std::io::Error::other(err.to_string()))
            })
        })
    }
}

fn empty_body() -> RequestBody {
    Empty::<Bytes>::new().map_err(|never| match never {}).boxed_unsync()
}

fn full_body(bytes: Bytes) -> RequestBody {
    Full::new(bytes).map_err(|never| match never {}).boxed_unsync()
}

pub(crate) fn stream_body<S, E>(stream: S) -> RequestBody
where
    S: Stream<Item = Result<Bytes, E>> + Send + 'static,
    E: std::error::Error + Send + Sync + 'static,
{
    let boxed = Box::pin(ByteStreamAdapter(Box::pin(stream)));
    StreamBody::new(boxed).boxed_unsync()
}

pub(crate) fn json_body<T: Serialize>(value: &T) -> Result<Bytes, ClientError> {
    serde_json::to_vec(value)
        .map(Bytes::from)
        .map_err(|e| ClientError::Decode(format!("failed to serialize request body: {e}")))
}

fn header_str(headers: &HeaderMap, name: impl http::header::AsHeaderName) -> Option<String> {
    headers.get(name).and_then(|v| v.to_str().ok()).map(str::to_owned)
}

async fn read_api_error(status: StatusCode, resp: hyper::Response<Incoming>) -> ClientError {
    let header_req_id = header_str(resp.headers(), REQUEST_ID_HEADER);
    let raw = match resp.into_body().collect().await {
        Ok(collected) => collected.to_bytes(),
        Err(err) => {
            return ClientError::Transport(format!("failed reading error body for HTTP {}: {err}", status.as_u16()));
        }
    };
    if let Ok(parsed) = serde_json::from_slice::<ErrorBody>(&raw) {
        return ClientError::Api {
            status: status.as_u16(),
            request_id: parsed.request_id.or(header_req_id),
            error: parsed.error,
        };
    }
    let text = String::from_utf8_lossy(&raw).trim().to_owned();
    let message = if text.is_empty() {
        status
            .canonical_reason()
            .unwrap_or("unexpected error status")
            .to_owned()
    } else {
        text
    };
    ClientError::Api {
        status: status.as_u16(),
        request_id: header_req_id,
        error: ErrorDetail {
            r#type: ErrorType::Internal,
            message,
            param: None,
            prompt_tokens: None,
            context_tokens: None,
            model: None,
            status: None,
        },
    }
}

pub(crate) struct RawRequest<'a> {
    pub(crate) method: Method,
    pub(crate) path: &'a str,
    pub(crate) query: Option<&'a str>,
    pub(crate) content_type: Option<&'a str>,
    pub(crate) content_length: Option<u64>,
    pub(crate) range: Option<&'a str>,
    pub(crate) body: RequestBody,
}

impl<'a> RawRequest<'a> {
    pub(crate) fn empty(method: Method, path: &'a str) -> Self {
        Self {
            method,
            path,
            query: None,
            content_type: None,
            content_length: None,
            range: None,
            body: empty_body(),
        }
    }

    pub(crate) fn bytes(method: Method, path: &'a str, content_type: &'a str, bytes: Bytes) -> Self {
        let len = bytes.len() as u64;
        Self {
            method,
            path,
            query: None,
            content_type: Some(content_type),
            content_length: Some(len),
            range: None,
            body: full_body(bytes),
        }
    }
}

/// Request context derived from `Client`.
pub(crate) struct Transport<'a> {
    pub(crate) base: &'a ParsedBase,
    pub(crate) connect_timeout: Duration,
    pub(crate) traceparent: Option<&'a str>,
}

impl<'a> Transport<'a> {
    pub(crate) async fn send(&self, req: RawRequest<'_>) -> Result<hyper::Response<Incoming>, ClientError> {
        let uri = self.base.build_uri(req.path, req.query)?;
        let mut builder = Request::builder()
            .method(req.method)
            .uri(uri)
            .header(HOST, &self.base.host_header);
        if let Some(tp) = self.traceparent {
            builder = builder.header(TRACEPARENT_HEADER, tp);
        }
        if let Some(ct) = req.content_type {
            builder = builder.header(CONTENT_TYPE, ct);
        }
        if let Some(len) = req.content_length {
            builder = builder.header(CONTENT_LENGTH, len.to_string());
        }
        if let Some(range) = req.range {
            builder = builder.header(RANGE, range);
        }
        let http_req = builder
            .body(req.body)
            .map_err(|e| ClientError::InvalidUrl(format!("failed to build HTTP request: {e}")))?;

        let stream = tokio::time::timeout(self.connect_timeout, TcpStream::connect(&self.base.connect_addr))
            .await
            .map_err(|_| {
                ClientError::Connect(format!(
                    "timed out connecting to {} after {:?}",
                    self.base.connect_addr, self.connect_timeout
                ))
            })?
            .map_err(|e| ClientError::Connect(format!("failed connecting to {}: {e}", self.base.connect_addr)))?;
        stream
            .set_nodelay(true)
            .map_err(|e| ClientError::Connect(format!("failed setting TCP_NODELAY: {e}")))?;

        let (mut sender, conn) = http1::handshake(TokioIo::new(stream))
            .await
            .map_err(|e| ClientError::Connect(format!("HTTP/1.1 handshake failed: {e}")))?;
        tokio::spawn(async move {
            let _ = conn.await;
        });

        let resp = sender
            .send_request(http_req)
            .await
            .map_err(|e| ClientError::Transport(format!("HTTP request failed: {e}")))?;
        if !resp.status().is_success() {
            return Err(read_api_error(resp.status(), resp).await);
        }
        Ok(resp)
    }

    pub(crate) async fn json<T: DeserializeOwned>(&self, req: RawRequest<'_>) -> Result<T, ClientError> {
        let resp = self.send(req).await?;
        let raw = resp
            .into_body()
            .collect()
            .await
            .map_err(|e| ClientError::Transport(format!("failed reading response body: {e}")))?
            .to_bytes();
        serde_json::from_slice(&raw).map_err(|e| ClientError::Decode(format!("failed decoding JSON response: {e}")))
    }

    pub(crate) async fn empty(&self, req: RawRequest<'_>) -> Result<(), ClientError> {
        let resp = self.send(req).await?;
        let _ = resp
            .into_body()
            .collect()
            .await
            .map_err(|e| ClientError::Transport(format!("failed reading response body: {e}")))?;
        Ok(())
    }

    pub(crate) async fn head_object(&self, path: &str) -> Result<ObjectHead, ClientError> {
        let resp = self.send(RawRequest::empty(Method::HEAD, path)).await?;
        let headers = resp.headers();
        let mime = header_str(headers, CONTENT_TYPE).unwrap_or_default();
        let bytes = match header_str(headers, CONTENT_LENGTH) {
            Some(s) => s
                .parse::<u64>()
                .map_err(|e| ClientError::Decode(format!("invalid Content-Length header {s:?}: {e}")))?,
            None => {
                return Err(ClientError::Decode(
                    "HEAD response missing Content-Length header".to_owned(),
                ));
            }
        };
        Ok(ObjectHead {
            mime,
            bytes,
            accept_ranges: header_str(headers, ACCEPT_RANGES),
            request_id: header_str(headers, REQUEST_ID_HEADER),
        })
    }

    pub(crate) async fn get_object(&self, path: &str, range: Option<&str>) -> Result<ObjectBytes, ClientError> {
        let mut req = RawRequest::empty(Method::GET, path);
        req.range = range;
        let resp = self.send(req).await?;
        let status = resp.status().as_u16();
        let headers = resp.headers();
        let mime = header_str(headers, CONTENT_TYPE).unwrap_or_default();
        let content_range = header_str(headers, CONTENT_RANGE);
        let accept_ranges = header_str(headers, ACCEPT_RANGES);
        let request_id = header_str(headers, REQUEST_ID_HEADER);
        let bytes = resp
            .into_body()
            .collect()
            .await
            .map_err(|e| ClientError::Transport(format!("failed reading object bytes: {e}")))?
            .to_bytes();
        Ok(ObjectBytes {
            status,
            mime,
            bytes,
            content_range,
            accept_ranges,
            request_id,
        })
    }

    pub(crate) async fn audio_speech(&self, req: RawRequest<'_>) -> Result<AudioSpeechResponse, ClientError> {
        let resp = self.send(req).await?;
        let headers = resp.headers();
        let content_type = header_str(headers, CONTENT_TYPE);
        let request_id = header_str(headers, REQUEST_ID_HEADER);
        let bytes = resp
            .into_body()
            .collect()
            .await
            .map_err(|e| ClientError::Transport(format!("failed reading audio response bytes: {e}")))?
            .to_bytes();
        Ok(AudioSpeechResponse {
            content_type,
            bytes,
            request_id,
        })
    }

    pub(crate) async fn sse_open(&self, req: RawRequest<'_>) -> Result<(Option<String>, Incoming), ClientError> {
        let resp = self.send(req).await?;
        let content_type = header_str(resp.headers(), CONTENT_TYPE);
        let is_sse = content_type
            .as_deref()
            .is_some_and(|ct| ct.to_ascii_lowercase().starts_with("text/event-stream"));
        if !is_sse {
            return Err(ClientError::Decode(format!(
                "expected text/event-stream response, got {content_type:?}"
            )));
        }
        let request_id = header_str(resp.headers(), REQUEST_ID_HEADER);
        Ok((request_id, resp.into_body()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_base_accepts_http_hosts_ports_paths_and_ipv6() {
        let b = ParsedBase::parse("http://127.0.0.1:8080/").unwrap();
        assert_eq!(b.as_str(), "http://127.0.0.1:8080");
        assert_eq!(b.connect_addr, "127.0.0.1:8080");
        assert_eq!(b.host_header, "127.0.0.1:8080");
        assert_eq!(b.build_uri("/v1/models", None).unwrap().to_string(), "/v1/models");

        let with_path = ParsedBase::parse("http://example.com/prefix/").unwrap();
        assert_eq!(with_path.connect_addr, "example.com:80");
        assert_eq!(
            with_path
                .build_uri("/v1/nagaya/profile", Some("host=a&version=2"))
                .unwrap()
                .to_string(),
            "/prefix/v1/nagaya/profile?host=a&version=2"
        );

        let v6 = ParsedBase::parse("http://[::1]:9000").unwrap();
        assert_eq!(v6.connect_addr, "[::1]:9000");
        assert_eq!(v6.host_header, "[::1]:9000");
    }

    #[test]
    fn parse_base_rejects_invalid_urls() {
        for bad in [
            "",
            "/",
            "https://127.0.0.1:8080",
            "http://",
            "http://127.0.0.1:abc",
            "http://127.0.0.1:8080?x=1",
            "http://127.0.0.1:8080#frag",
            "http://[::1:8080",
            "http://bad host:8080",
        ] {
            assert!(
                matches!(ParsedBase::parse(bad), Err(ClientError::InvalidUrl(_))),
                "expected InvalidUrl for {bad:?}"
            );
        }
    }

    #[test]
    fn encode_segment_preserves_blake3_colon_and_escapes_slashes() {
        assert_eq!(encode_segment("blake3:0123abcd"), "blake3:0123abcd");
        assert_eq!(encode_segment("a/b c?d"), "a%2Fb%20c%3Fd");
    }

    #[test]
    fn build_query_encodes_pairs() {
        assert_eq!(build_query(&[]), None);
        assert_eq!(
            build_query(&[("host", "node-b".to_owned()), ("version", "2".to_owned())]).as_deref(),
            Some("host=node-b&version=2")
        );
        assert_eq!(
            build_query(&[("host", "a b/c".to_owned())]).as_deref(),
            Some("host=a%20b%2Fc")
        );
    }
}

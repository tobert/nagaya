//! HTTP/1.1 transport built on `hyper` and `tokio::net::TcpStream`.

use std::fmt::Write as _;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::Bytes;
use futures_util::Stream;
use http::header::{
    ACCEPT_RANGES, CONTENT_LENGTH, CONTENT_RANGE, CONTENT_TYPE, HOST, HeaderName, HeaderValue, RANGE, RETRY_AFTER,
};
use http::{HeaderMap, Method, Request, StatusCode, Uri};
use http_body_util::combinators::UnsyncBoxBody;
use http_body_util::{BodyExt, Empty, Full, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use nagaya_api::error::ErrorBody;
use nagaya_api::ids::{REQUEST_ID_HEADER, is_request_id};
use serde::Serialize;
use serde::de::DeserializeOwned;
use tokio::net::TcpStream;

use crate::{AudioSpeechResponse, ClientError, JSON_MIME, ObjectBytes, ObjectHead};

/// Longest slice of a raw body retained in errors.
const BODY_EXCERPT_CHARS: usize = 512;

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

/// Return up to [`BODY_EXCERPT_CHARS`] characters of lossy UTF-8 text from `bytes`.
pub(crate) fn excerpt(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .chars()
        .take(BODY_EXCERPT_CHARS)
        .collect()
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
        .map_err(|e| ClientError::InvalidRequest(format!("failed to serialize request body: {e}")))
}

fn header_str(headers: &HeaderMap, name: impl http::header::AsHeaderName) -> Option<String> {
    headers.get(name).and_then(|v| v.to_str().ok()).map(str::to_owned)
}

fn validate_header_name(name: &str) -> Result<HeaderName, ClientError> {
    HeaderName::from_bytes(name.as_bytes())
        .map_err(|_| ClientError::InvalidRequest(format!("{name:?} is not a valid header name")))
}

fn validate_header_value(name: &str, value: &str) -> Result<HeaderValue, ClientError> {
    HeaderValue::from_str(value).map_err(|_| ClientError::InvalidRequest(format!("{name} header value is not valid")))
}

fn format_expected(expect: &[u16]) -> String {
    expect.iter().map(u16::to_string).collect::<Vec<_>>().join(" or ")
}

async fn read_api_error(status: StatusCode, resp: hyper::Response<Incoming>) -> ClientError {
    let retry_after = resp
        .headers()
        .get(RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(Duration::from_secs);
    let header_req_id = resp
        .headers()
        .get(REQUEST_ID_HEADER)
        .and_then(|v| v.to_str().ok())
        .filter(|v| is_request_id(v))
        .map(str::to_owned);
    let raw = match resp.into_body().collect().await {
        Ok(collected) => collected.to_bytes(),
        Err(err) => {
            return ClientError::Transport(format!("failed reading error body for HTTP {}: {err}", status.as_u16()));
        }
    };
    let body = excerpt(&raw);
    if let Ok(parsed) = serde_json::from_slice::<ErrorBody>(&raw) {
        return ClientError::Api {
            status: status.as_u16(),
            request_id: header_req_id.or(parsed.request_id),
            retry_after,
            body,
            error: parsed.error,
        };
    }
    ClientError::HttpStatus {
        status: status.as_u16(),
        request_id: header_req_id,
        retry_after,
        body,
    }
}

pub(crate) struct RawRequest<'a> {
    pub(crate) method: Method,
    pub(crate) path: &'a str,
    pub(crate) query: Option<&'a str>,
    pub(crate) explicit_content_type: Option<&'a str>,
    pub(crate) default_content_type: Option<&'a str>,
    pub(crate) content_length: Option<u64>,
    pub(crate) range: Option<&'a str>,
    pub(crate) expect_status: &'static [u16],
    pub(crate) body: RequestBody,
}

impl<'a> RawRequest<'a> {
    pub(crate) fn empty(method: Method, path: &'a str) -> Self {
        Self {
            method,
            path,
            query: None,
            explicit_content_type: None,
            default_content_type: None,
            content_length: None,
            range: None,
            expect_status: &[200],
            body: empty_body(),
        }
    }

    pub(crate) fn json(method: Method, path: &'a str, bytes: Bytes) -> Self {
        let len = bytes.len() as u64;
        Self {
            method,
            path,
            query: None,
            explicit_content_type: None,
            default_content_type: Some(JSON_MIME),
            content_length: Some(len),
            range: None,
            expect_status: &[200],
            body: full_body(bytes),
        }
    }

    pub(crate) fn bytes(method: Method, path: &'a str, content_type: &'a str, bytes: Bytes) -> Self {
        let len = bytes.len() as u64;
        Self {
            method,
            path,
            query: None,
            explicit_content_type: Some(content_type),
            default_content_type: None,
            content_length: Some(len),
            range: None,
            expect_status: &[200],
            body: full_body(bytes),
        }
    }
}

/// Request context derived from `Client`.
pub(crate) struct Transport<'a> {
    pub(crate) base: &'a ParsedBase,
    pub(crate) connect_timeout: Duration,
    pub(crate) request_timeout: Option<Duration>,
    pub(crate) sse_idle_timeout: Option<Duration>,
    pub(crate) headers: &'a [(String, String)],
}

impl<'a> Transport<'a> {
    fn build_request(&self, req: RawRequest<'_>) -> Result<(Request<RequestBody>, &'static [u16]), ClientError> {
        let uri = self.base.build_uri(req.path, req.query)?;
        let expect_status = req.expect_status;
        let mut builder = Request::builder()
            .method(req.method)
            .uri(uri)
            .header(HOST, &self.base.host_header);

        let mut has_content_type = false;
        if let Some(ct) = req.explicit_content_type {
            builder = builder.header(CONTENT_TYPE, validate_header_value("content-type", ct)?);
            has_content_type = true;
        }
        if let Some(range) = req.range {
            builder = builder.header(RANGE, validate_header_value("range", range)?);
        }
        for (name, value) in self.headers {
            let header_name = validate_header_name(name)?;
            let header_value = validate_header_value(name, value)?;
            if header_name == CONTENT_TYPE {
                if req.explicit_content_type.is_some() {
                    continue;
                }
                has_content_type = true;
            }
            if header_name == RANGE && req.range.is_some() {
                continue;
            }
            builder = builder.header(header_name, header_value);
        }
        if !has_content_type && let Some(default_ct) = req.default_content_type {
            builder = builder.header(CONTENT_TYPE, validate_header_value("content-type", default_ct)?);
        }
        if let Some(len) = req.content_length {
            builder = builder.header(CONTENT_LENGTH, len.to_string());
        }
        let http_req = builder
            .body(req.body)
            .map_err(|e| ClientError::InvalidRequest(format!("failed to build HTTP request: {e}")))?;
        Ok((http_req, expect_status))
    }

    async fn with_timeout<T, F>(timeout: Option<Duration>, fut: F) -> Result<T, ClientError>
    where
        F: Future<Output = Result<T, ClientError>>,
    {
        match timeout {
            Some(duration) => tokio::time::timeout(duration, fut)
                .await
                .unwrap_or(Err(ClientError::Timeout)),
            None => fut.await,
        }
    }

    async fn execute(
        connect_addr: &str,
        connect_timeout: Duration,
        http_req: Request<RequestBody>,
        expect_status: &'static [u16],
    ) -> Result<hyper::Response<Incoming>, ClientError> {
        let stream = tokio::time::timeout(connect_timeout, TcpStream::connect(connect_addr))
            .await
            .map_err(|_| {
                ClientError::Connect(format!(
                    "timed out connecting to {connect_addr} after {connect_timeout:?}"
                ))
            })?
            .map_err(|e| ClientError::Connect(format!("failed connecting to {connect_addr}: {e}")))?;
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
        let status = resp.status();
        if !status.is_success() {
            return Err(read_api_error(status, resp).await);
        }
        if !expect_status.contains(&status.as_u16()) {
            let raw = resp
                .into_body()
                .collect()
                .await
                .map_err(|e| ClientError::Transport(format!("failed reading response body: {e}")))?
                .to_bytes();
            return Err(ClientError::Decode {
                what: "status",
                message: format!("expected {}, got {status}", format_expected(expect_status)),
                body: excerpt(&raw),
            });
        }
        Ok(resp)
    }

    pub(crate) async fn json<T: DeserializeOwned>(&self, req: RawRequest<'_>) -> Result<T, ClientError> {
        let (http_req, expect_status) = self.build_request(req)?;
        let connect_addr = &self.base.connect_addr;
        let connect_timeout = self.connect_timeout;
        Self::with_timeout(self.request_timeout, async {
            let resp = Self::execute(connect_addr, connect_timeout, http_req, expect_status).await?;
            let raw = resp
                .into_body()
                .collect()
                .await
                .map_err(|e| ClientError::Transport(format!("failed reading response body: {e}")))?
                .to_bytes();
            serde_json::from_slice(&raw).map_err(|e| ClientError::Decode {
                what: "json",
                message: e.to_string(),
                body: excerpt(&raw),
            })
        })
        .await
    }

    pub(crate) async fn empty(&self, req: RawRequest<'_>) -> Result<(), ClientError> {
        let (http_req, expect_status) = self.build_request(req)?;
        let connect_addr = &self.base.connect_addr;
        let connect_timeout = self.connect_timeout;
        Self::with_timeout(self.request_timeout, async {
            let resp = Self::execute(connect_addr, connect_timeout, http_req, expect_status).await?;
            let _ = resp
                .into_body()
                .collect()
                .await
                .map_err(|e| ClientError::Transport(format!("failed reading response body: {e}")))?;
            Ok(())
        })
        .await
    }

    pub(crate) async fn has_object(&self, path: &str) -> Result<bool, ClientError> {
        let (http_req, expect_status) = self.build_request(RawRequest::empty(Method::HEAD, path))?;
        let connect_addr = &self.base.connect_addr;
        let connect_timeout = self.connect_timeout;
        let result = Self::with_timeout(self.request_timeout, async {
            let _ = Self::execute(connect_addr, connect_timeout, http_req, expect_status).await?;
            Ok(())
        })
        .await;
        match result {
            Ok(()) => Ok(true),
            Err(ClientError::Api { status: 404, .. } | ClientError::HttpStatus { status: 404, .. }) => Ok(false),
            Err(err) => Err(err),
        }
    }

    pub(crate) async fn head_object(&self, path: &str) -> Result<ObjectHead, ClientError> {
        let (http_req, expect_status) = self.build_request(RawRequest::empty(Method::HEAD, path))?;
        let connect_addr = &self.base.connect_addr;
        let connect_timeout = self.connect_timeout;
        Self::with_timeout(self.request_timeout, async {
            let resp = Self::execute(connect_addr, connect_timeout, http_req, expect_status).await?;
            let headers = resp.headers();
            let mime = header_str(headers, CONTENT_TYPE).unwrap_or_default();
            let bytes = match header_str(headers, CONTENT_LENGTH) {
                Some(s) => s.parse::<u64>().map_err(|e| ClientError::Decode {
                    what: "content-length",
                    message: format!("invalid Content-Length header {s:?}: {e}"),
                    body: String::new(),
                })?,
                None => {
                    return Err(ClientError::Decode {
                        what: "content-length",
                        message: "HEAD response missing Content-Length header".to_owned(),
                        body: String::new(),
                    });
                }
            };
            Ok(ObjectHead {
                mime,
                bytes,
                accept_ranges: header_str(headers, ACCEPT_RANGES),
                request_id: header_str(headers, REQUEST_ID_HEADER),
            })
        })
        .await
    }

    pub(crate) async fn get_object(&self, path: &str, range: Option<&str>) -> Result<ObjectBytes, ClientError> {
        let mut req = RawRequest::empty(Method::GET, path);
        req.range = range;
        req.expect_status = if range.is_some() { &[200, 206] } else { &[200] };
        let (http_req, expect_status) = self.build_request(req)?;
        let connect_addr = &self.base.connect_addr;
        let connect_timeout = self.connect_timeout;
        Self::with_timeout(self.request_timeout, async {
            let resp = Self::execute(connect_addr, connect_timeout, http_req, expect_status).await?;
            let status = resp.status().as_u16();
            let headers = resp.headers();
            let mime = header_str(headers, CONTENT_TYPE);
            let content_range = header_str(headers, CONTENT_RANGE);
            let accept_ranges = header_str(headers, ACCEPT_RANGES);
            let request_id = header_str(headers, REQUEST_ID_HEADER);
            let bytes = resp
                .into_body()
                .collect()
                .await
                .map_err(|e| ClientError::Transport(format!("failed reading object bytes: {e}")))?
                .to_bytes();
            let Some(mime) = mime else {
                return Err(ClientError::Decode {
                    what: "content type",
                    message: "an object came back with no content-type".to_owned(),
                    body: excerpt(&bytes),
                });
            };
            Ok(ObjectBytes {
                status,
                mime,
                bytes,
                content_range,
                accept_ranges,
                request_id,
            })
        })
        .await
    }

    pub(crate) async fn audio_speech(&self, req: RawRequest<'_>) -> Result<AudioSpeechResponse, ClientError> {
        let (http_req, expect_status) = self.build_request(req)?;
        let connect_addr = &self.base.connect_addr;
        let connect_timeout = self.connect_timeout;
        Self::with_timeout(self.request_timeout, async {
            let resp = Self::execute(connect_addr, connect_timeout, http_req, expect_status).await?;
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
        })
        .await
    }

    pub(crate) async fn sse_open(&self, mut req: RawRequest<'_>) -> Result<(Option<String>, Incoming), ClientError> {
        req.expect_status = &[200];
        let (http_req, expect_status) = self.build_request(req)?;
        let connect_addr = &self.base.connect_addr;
        let connect_timeout = self.connect_timeout;
        let idle = self.sse_idle_timeout.or(self.request_timeout);
        Self::with_timeout(idle, async {
            let resp = Self::execute(connect_addr, connect_timeout, http_req, expect_status).await?;
            let content_type = header_str(resp.headers(), CONTENT_TYPE);
            let is_sse = content_type
                .as_deref()
                .is_some_and(|ct| ct.to_ascii_lowercase().starts_with("text/event-stream"));
            if !is_sse {
                return Err(ClientError::Decode {
                    what: "content type",
                    message: format!("expected text/event-stream response, got {content_type:?}"),
                    body: String::new(),
                });
            }
            let request_id = header_str(resp.headers(), REQUEST_ID_HEADER);
            Ok((request_id, resp.into_body()))
        })
        .await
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

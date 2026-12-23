//! Minimal RFC 2046 `multipart/form-data` parser for `/v1/images/edits` and cluster forwarding.

use axum::body::Bytes;

use super::invalid;
use crate::http::errors::Failure;

/// One parsed multipart form field or file upload.
#[derive(Clone, Debug)]
pub(crate) struct Part {
    pub name: String,
    #[allow(dead_code)]
    pub filename: Option<String>,
    pub content_type: Option<String>,
    pub data: Bytes,
}

/// True when `content_type` names `multipart/form-data`.
pub(crate) fn is_multipart(content_type: &str) -> bool {
    let media = content_type.split(';').next().unwrap_or("").trim();
    media.eq_ignore_ascii_case("multipart/form-data")
}

/// Extract the `boundary` parameter from a `multipart/form-data` Content-Type header.
fn boundary_of(content_type: &str) -> Option<&str> {
    if !is_multipart(content_type) {
        return None;
    }
    for param in content_type.split(';').skip(1) {
        let param = param.trim();
        let Some((key, val)) = param.split_once('=') else {
            continue;
        };
        if key.trim().eq_ignore_ascii_case("boundary") {
            let val = val.trim();
            let unquoted = val.strip_prefix('"').and_then(|s| s.strip_suffix('"')).unwrap_or(val);
            if !unquoted.is_empty() {
                return Some(unquoted);
            }
        }
    }
    None
}

/// Parse a `multipart/form-data` body into its parts.
pub(crate) fn parse(content_type: &str, body: &[u8]) -> Result<Vec<Part>, Failure> {
    let boundary = boundary_of(content_type).ok_or_else(|| {
        invalid(
            "content-type",
            "nothing ran: multipart/form-data content-type is missing a boundary parameter",
        )
    })?;
    let delim = format!("--{boundary}").into_bytes();
    let mut parts = Vec::new();
    let Some(first) = find_bytes(body, &delim) else {
        return Err(invalid(
            "body",
            "nothing ran: multipart body does not contain the declared boundary",
        ));
    };
    let mut cursor = first + delim.len();
    loop {
        if body[cursor..].starts_with(b"--") {
            break;
        }
        // Skip line ending immediately after opening boundary.
        if body[cursor..].starts_with(b"\r\n") {
            cursor += 2;
        } else if body[cursor..].starts_with(b"\n") {
            cursor += 1;
        } else {
            return Err(invalid("body", "nothing ran: malformed multipart boundary line ending"));
        }
        let Some(next_rel) = find_bytes(&body[cursor..], &delim) else {
            return Err(invalid(
                "body",
                "nothing ran: multipart body ended without a closing boundary",
            ));
        };
        let chunk = &body[cursor..cursor + next_rel];
        cursor += next_rel + delim.len();

        // Split headers and payload at blank line.
        let (header_bytes, payload_start) = if let Some(pos) = find_bytes(chunk, b"\r\n\r\n") {
            (&chunk[..pos], pos + 4)
        } else if let Some(pos) = find_bytes(chunk, b"\n\n") {
            (&chunk[..pos], pos + 2)
        } else {
            return Err(invalid(
                "body",
                "nothing ran: multipart part is missing the header terminator",
            ));
        };
        // Strip the single CRLF or LF that precedes the next boundary delimiter.
        let mut payload = &chunk[payload_start..];
        if let Some(stripped) = payload.strip_suffix(b"\r\n") {
            payload = stripped;
        } else if let Some(stripped) = payload.strip_suffix(b"\n") {
            payload = stripped;
        }

        let headers = std::str::from_utf8(header_bytes)
            .map_err(|_| invalid("body", "nothing ran: multipart part headers are not valid UTF-8"))?;
        let mut name = None;
        let mut filename = None;
        let mut part_ct = None;
        for line in headers.lines() {
            let line = line.trim_end_matches('\r');
            let Some((key, value)) = line.split_once(':') else {
                continue;
            };
            let key = key.trim();
            let value = value.trim();
            if key.eq_ignore_ascii_case("content-disposition") {
                name = disposition_param(value, "name");
                filename = disposition_param(value, "filename");
            } else if key.eq_ignore_ascii_case("content-type") {
                let media = value.split(';').next().unwrap_or("").trim();
                if !media.is_empty() {
                    part_ct = Some(media.to_owned());
                }
            }
        }
        let Some(name) = name else {
            return Err(invalid(
                "body",
                "nothing ran: multipart part is missing Content-Disposition `name`",
            ));
        };
        parts.push(Part {
            name,
            filename,
            content_type: part_ct,
            data: Bytes::copy_from_slice(payload),
        });
    }
    Ok(parts)
}

/// Extract the `model` field from a `multipart/form-data` body for cluster forwarding.
pub(crate) fn extract_model(content_type: &str, body: &[u8]) -> Option<String> {
    let parts = parse(content_type, body).ok()?;
    let part = parts.into_iter().find(|p| p.name == "model")?;
    String::from_utf8(part.data.to_vec()).ok()
}

fn disposition_param(header: &str, wanted: &str) -> Option<String> {
    for param in header.split(';').skip(1) {
        let param = param.trim();
        let Some((key, val)) = param.split_once('=') else {
            continue;
        };
        if key.trim().eq_ignore_ascii_case(wanted) {
            let val = val.trim();
            let unquoted = val.strip_prefix('"').and_then(|s| s.strip_suffix('"')).unwrap_or(val);
            return Some(unquoted.to_owned());
        }
    }
    None
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|window| window == needle)
}

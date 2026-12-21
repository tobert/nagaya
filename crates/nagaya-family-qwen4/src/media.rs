//! Image media decoding (PNG and JPEG) and engine media-record preparation for Qwen4.

use std::fmt;
use std::io::Cursor;

pub use crate::processor::{self as vision, Grid, IMAGE_TOKEN, PATCH_VALUES, VISION_END_TOKEN, VISION_START_TOKEN};

/// Media types accepted by the Qwen4 family.
pub const MEDIA_INPUTS: [&str; 2] = ["image/png", "image/jpeg"];

/// Byte length of one media record in `Segment::meta`.
pub const RECORD_BYTES: usize = 32;
/// Record kind tag for an image span.
pub const IMAGE_KIND: u32 = 1;

/// Failure decoding or validating a Qwen4 image part.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MediaError {
    Image(String),
    Size(String),
    Mime(String),
}

impl fmt::Display for MediaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MediaError::Image(why) => write!(
                f,
                "is not an image that the server can read ({why}). Send a PNG or a JPEG"
            ),
            MediaError::Size(why) => write!(f, "is refused: {why}"),
            MediaError::Mime(mime) => write!(f, "has the media type {mime}, which the Qwen4 family does not read"),
        }
    }
}

impl std::error::Error for MediaError {}

/// Decoded RGB pixel buffer (`width * height * 3` bytes, row-major).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    pub bytes: Vec<u8>,
}

/// Prepared patch rows for one Qwen4 image (`grid.patches() * PATCH_VALUES` f32 values).
#[derive(Clone, Debug, PartialEq)]
pub struct ImageRows {
    pub grid: Grid,
    pub values: Vec<f32>,
}

impl ImageRows {
    /// Number of `<|image_pad|>` token positions occupied by this image.
    pub fn positions(&self) -> usize {
        self.grid.tokens()
    }

    /// Little-endian f32 bytes sent in `SegmentInputs::TokensAndRows::rows`.
    pub fn bytes(&self) -> Vec<u8> {
        self.values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// 32-byte little-endian media record for `Segment::meta` starting at `first`.
    pub fn record(&self, first: usize) -> Vec<u8> {
        let word = |value: usize| u32::try_from(value).expect("image span fits in u32");
        let [t, h, w] = self.grid.meta_grid();
        let mut record = Vec::with_capacity(RECORD_BYTES);
        record.extend(IMAGE_KIND.to_le_bytes());
        record.extend(word(self.positions()).to_le_bytes());
        record.extend((first as u64).to_le_bytes());
        for value in [t, h, w, 0] {
            record.extend(value.to_le_bytes());
        }
        record
    }
}

fn png_reader(bytes: &[u8]) -> Result<png::Reader<Cursor<&[u8]>>, MediaError> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    decoder.read_info().map_err(|e| MediaError::Image(e.to_string()))
}

fn jpeg_decoder(bytes: &[u8]) -> zune_jpeg::JpegDecoder<zune_jpeg::zune_core::bytestream::ZCursor<&[u8]>> {
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    zune_jpeg::JpegDecoder::new_with_options(zune_jpeg::zune_core::bytestream::ZCursor::new(bytes), options)
}

/// Read `(width, height)` from a PNG or JPEG header without decoding pixels.
pub fn size(bytes: &[u8], mime: &str) -> Result<(usize, usize), MediaError> {
    match mime {
        "image/png" => {
            let reader = png_reader(bytes)?;
            let info = reader.info();
            Ok((info.width as usize, info.height as usize))
        }
        "image/jpeg" => {
            let mut decoder = jpeg_decoder(bytes);
            decoder.decode_headers().map_err(|e| MediaError::Image(e.to_string()))?;
            let (width, height) = decoder
                .dimensions()
                .ok_or_else(|| MediaError::Image("the JPEG has no frame header".to_string()))?;
            Ok((width, height))
        }
        other => Err(MediaError::Mime(other.to_string())),
    }
}

/// Compute the merged token grid from the image header, validating aspect ratio before decoding pixels.
pub fn grid(bytes: &[u8], mime: &str) -> Result<Grid, MediaError> {
    let (width, height) = size(bytes, mime)?;
    vision::grid(width, height).map_err(MediaError::Size)
}

/// Decode a PNG or JPEG into RGB bytes.
pub fn decode(bytes: &[u8], mime: &str) -> Result<Rgb, MediaError> {
    match mime {
        "image/png" => decode_png(bytes),
        "image/jpeg" => decode_jpeg(bytes),
        other => Err(MediaError::Mime(other.to_string())),
    }
}

/// Decode, smart-resize, normalize, and patchify a PNG or JPEG into `ImageRows`.
pub fn prepare(bytes: &[u8], mime: &str) -> Result<ImageRows, MediaError> {
    let rgb = decode(bytes, mime)?;
    let (grid, values) = vision::patch_rows(&rgb.bytes, rgb.width, rgb.height).map_err(MediaError::Size)?;
    Ok(ImageRows { grid, values })
}

fn decode_png(bytes: &[u8]) -> Result<Rgb, MediaError> {
    let mut reader = png_reader(bytes)?;
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| MediaError::Image("the image is too large to decode".to_string()))?;
    let mut samples = vec![0; size];
    let frame = reader
        .next_frame(&mut samples)
        .map_err(|e| MediaError::Image(e.to_string()))?;
    samples.truncate(frame.buffer_size());
    let (width, height) = (frame.width as usize, frame.height as usize);
    let channels = match frame.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => panic!("PNG decoder returned Indexed after EXPAND"),
    };
    let bytes = match channels {
        1 => samples.iter().flat_map(|&v| [v, v, v]).collect(),
        3 => samples,
        2 => {
            let rgba: Vec<u8> = samples
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|[g, a]| [*g, *g, *g, *a])
                .collect();
            vision::rgba_to_rgb(&rgba, width, height)
        }
        _ => vision::rgba_to_rgb(&samples, width, height),
    };
    Ok(Rgb { width, height, bytes })
}

fn decode_jpeg(bytes: &[u8]) -> Result<Rgb, MediaError> {
    let mut decoder = jpeg_decoder(bytes);
    let pixels = decoder.decode().map_err(|e| MediaError::Image(e.to_string()))?;
    let (width, height) = decoder.dimensions().expect("decoded JPEG has dimensions");
    Ok(Rgb {
        width,
        height,
        bytes: pixels,
    })
}

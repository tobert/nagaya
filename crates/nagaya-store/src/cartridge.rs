//! Sealed local cartridge artifacts. Engine-specific payloads use the manifest to establish compatibility.

use crate::ContentId;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"NAGACAR1";
const MAX_MANIFEST: usize = 4096;

/// On-disk encoding of the global K and V planes. Rings and fixed parts stay native.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GlobalFormat {
    #[default]
    F32,
    F16,
    Bf16,
}

impl GlobalFormat {
    fn is_f32(&self) -> bool {
        *self == Self::F32
    }
}

/// Identity and compilation inputs for a native cartridge.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub producer: [u8; 32],
    pub cycles: u8,
    pub source_digest: [u8; 32],
    pub token_digest: [u8; 32],
    pub prefix_digest: [u8; 32],
    pub tokens: u64,
    pub prefix_tokens: u64,
    pub block: u32,
    #[serde(default, skip_serializing_if = "GlobalFormat::is_f32")]
    pub global_format: GlobalFormat,
}

impl Manifest {
    pub fn new(producer: [u8; 32], cycles: u8, source: &[u8], tokens: &[u32], prefix: &[u32], block: u32) -> Self {
        fn token_digest(tokens: &[u32]) -> [u8; 32] {
            let mut hasher = blake3::Hasher::new();
            for token in tokens {
                hasher.update(&token.to_le_bytes());
            }
            *hasher.finalize().as_bytes()
        }
        Self {
            producer,
            cycles,
            source_digest: *blake3::hash(source).as_bytes(),
            token_digest: token_digest(tokens),
            prefix_digest: token_digest(prefix),
            tokens: tokens.len() as u64,
            prefix_tokens: prefix.len() as u64,
            block,
            global_format: GlobalFormat::default(),
        }
    }
}

fn digest(file: &mut File) -> std::io::Result<ContentId> {
    file.rewind()?;
    let mut hash = blake3::Hasher::new();
    std::io::copy(file, &mut hash)?;
    Ok(ContentId(*hash.finalize().as_bytes()))
}

/// Write a complete blob and atomically publish it by content ID in an existing directory.
pub fn publish(
    directory: &Path,
    manifest: &Manifest,
    write_payload: impl FnOnce(&mut dyn Write) -> Result<(), String>,
) -> Result<ContentId, String> {
    let result = (|| {
        let mut stage = tempfile::NamedTempFile::new_in(directory).map_err(|e| e.to_string())?;
        let bytes = serde_json::to_vec(manifest).map_err(|e| e.to_string())?;
        if bytes.len() > MAX_MANIFEST {
            return Err("manifest exceeds its size limit".to_owned());
        }
        let file = stage.as_file_mut();
        file.write_all(MAGIC).map_err(|e| e.to_string())?;
        file.write_all(&(bytes.len() as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        file.write_all(&bytes).map_err(|e| e.to_string())?;
        write_payload(file)?;
        file.sync_all().map_err(|e| e.to_string())?;
        let id = digest(file).map_err(|e| e.to_string())?;
        match stage.persist_noclobber(directory.join(id.hex())) {
            Ok(_) => File::open(directory)
                .and_then(|dir| dir.sync_all())
                .map_err(|e| e.to_string())?,
            Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => {
                Artifact::open(directory, id)?;
            }
            Err(e) => return Err(e.error.to_string()),
        }
        Ok(id)
    })();
    result.map_err(|e| format!("publish cartridge: {e}"))
}

/// An open, verified local artifact. Keep the published inode immutable while this handle is live.
#[derive(Debug)]
pub struct Artifact {
    manifest: Manifest,
    file: File,
    offset: u64,
    payload_len: u64,
}

impl Artifact {
    /// Open by content ID and verify the full bytes before exposing the payload.
    pub fn open(directory: &Path, id: ContentId) -> Result<Self, String> {
        Self::open_path(&directory.join(id.hex()), id)
    }

    pub fn open_path(path: &Path, id: ContentId) -> Result<Self, String> {
        let result = (|| {
            let mut file = File::open(path).map_err(|e| e.to_string())?;
            if digest(&mut file).map_err(|e| e.to_string())? != id {
                return Err("content digest mismatch".to_owned());
            }
            let length = file.stream_position().map_err(|e| e.to_string())?;
            file.rewind().map_err(|e| e.to_string())?;
            let mut header = [0; 12];
            file.read_exact(&mut header).map_err(|e| e.to_string())?;
            if &header[..8] != MAGIC {
                return Err("unsupported format".to_owned());
            }
            let size = u32::from_le_bytes(header[8..].try_into().unwrap()) as usize;
            let offset = (header.len() + size) as u64;
            if size > MAX_MANIFEST || offset > length {
                return Err("invalid manifest length".to_owned());
            }
            let mut bytes = vec![0; size];
            file.read_exact(&mut bytes).map_err(|e| e.to_string())?;
            let manifest = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
            Ok(Self {
                manifest,
                file,
                offset,
                payload_len: length - offset,
            })
        })();
        result.map_err(|e| format!("open cartridge {}: {e}", id.hex()))
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    pub fn payload_len(&self) -> u64 {
        self.payload_len
    }

    /// Read the fixed-size trailer of the native payload.
    pub fn payload_end<const N: usize>(&mut self) -> std::io::Result<[u8; N]> {
        let offset = self
            .payload_len
            .checked_sub(N as u64)
            .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::UnexpectedEof))?;
        self.file.seek(SeekFrom::Start(self.offset + offset))?;
        let mut bytes = [0; N];
        self.file.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    pub fn payload(&mut self) -> std::io::Result<impl Read + '_> {
        self.file.seek(SeekFrom::Start(self.offset))?;
        Ok((&mut self.file).take(self.payload_len))
    }
}

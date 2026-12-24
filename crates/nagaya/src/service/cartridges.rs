//! Prepare cartridge objects before a context job can write engine state.

#[cfg(feature = "xe")]
use nagaya_api::objects::CARTRIDGE_MIME;
use nagaya_api::{
    Invalid,
    context::{CartridgeUsage, Context},
    message::{Content, Part},
};
use nagaya_model::family::Rendering;
#[cfg(feature = "xe")]
use nagaya_store::ContentId;
use nagaya_store::cartridge::Artifact;

use super::{Service, error::ServiceError};

pub(super) struct Mount {
    pub first: usize,
    pub count: usize,
    pub row_bytes: u64,
    #[cfg(feature = "xe")]
    pub source_digest: [u8; 32],
    pub artifact: Artifact,
}

impl Service {
    /// It reads the family's types, not `media_inputs`, which calls it. A cartridge mounts through the state of the
    /// engine, never as the rows of a segment, so the declared inputs of the engine do not apply.
    pub(crate) fn supports_cartridges(&self) -> bool {
        #[cfg(feature = "xe")]
        {
            nagaya_mk_inkling2_bmg::cartridge::supported(&self.shared.limits)
                && self.shared.limits.slots.iter().map(|slot| slot.count).sum::<u32>() >= 2
                && self.objects.get().is_some()
                && self.family.media_inputs().iter().any(|mime| mime == "image/png")
        }
        #[cfg(not(feature = "xe"))]
        {
            false
        }
    }

    pub(super) fn render_cartridges(
        &self,
        context: &Context,
        generation: bool,
    ) -> Result<(Rendering, Vec<Mount>), ServiceError> {
        context.check()?;
        let mut parts = Vec::new();
        for (i, message) in context.messages.iter().enumerate() {
            let Some(Content::Parts(content)) = &message.content else {
                continue;
            };
            for (j, part) in content.iter().enumerate() {
                if let Part::Cartridge { id, source_digest } = part {
                    parts.push((format!("messages[{i}].content[{j}]"), id, source_digest));
                }
            }
        }
        if parts.is_empty() {
            return Ok((self.family.render(context, generation)?, Vec::new()));
        }
        if !self.supports_cartridges() {
            return Err(Invalid::param("messages", "this model does not advertise cartridge input").into());
        }
        // An open message is an assistant message, which holds no cartridge (nagaya-api), so it continues after the mounts.
        // Service::open_plan renders the context before it with the same cartridges. Measured 2026-11-29: a continuation of Inkling 2 replies with no reasoning, about
        // 2 s for a line against 17 s or more.
        if !context.control.is_empty()
            || context.layer_loop.is_some()
            || context.cycles.is_some_and(|cycles| cycles != 3)
        {
            return Err(Invalid::param("messages", "cartridge contexts need three cycles and no controls").into());
        }
        #[cfg(not(feature = "xe"))]
        return Err(Invalid::param("messages", "this server has no native cartridge engine").into());

        #[cfg(feature = "xe")]
        {
            let mut mounts = Vec::with_capacity(parts.len());
            let mut total = 0usize;
            for (param, id, source) in parts {
                let invalid = |message: String| Invalid::param(param.clone(), message);
                let id = ContentId::from_hex(id.trim_start_matches("blake3:")).map_err(|e| invalid(e.to_string()))?;
                let source =
                    ContentId::from_hex(source.trim_start_matches("blake3:")).map_err(|e| invalid(e.to_string()))?;
                let path = {
                    let mut store = self
                        .objects
                        .get()
                        .expect("cartridge support includes objects")
                        .lock()
                        .expect("the object store lock is poisoned");
                    store
                        .get(&id, super::objects_now())
                        .map_err(|e| ServiceError::internal(e.to_string()))?
                        .filter(|found| found.mime == CARTRIDGE_MIME)
                        .ok_or_else(|| ServiceError::NotHeld {
                            param: param.clone(),
                            message: format!("cartridge {} is missing; upload it as {CARTRIDGE_MIME}", id.hex()),
                        })?
                        .path
                };
                let mut artifact = Artifact::open_path(&path, id).map_err(invalid)?;
                let count = nagaya_mk_inkling2_bmg::cartridge::validate(
                    &self.shared.identity,
                    &self.shared.limits,
                    source.as_bytes(),
                    &mut artifact,
                )
                .map_err(invalid)? as usize;
                total = total
                    .checked_add(count)
                    .ok_or_else(|| ServiceError::past_context(usize::MAX, self.config.context_tokens))?;
                if total > self.config.context_tokens {
                    return Err(ServiceError::past_context(total, self.config.context_tokens));
                }
                mounts.push(Mount {
                    first: 0,
                    count,
                    row_bytes: nagaya_mk_inkling2_bmg::cartridge::live_row_bytes(&self.shared.limits),
                    source_digest: *source.as_bytes(),
                    artifact,
                });
            }
            let lengths: Vec<_> = mounts.iter().map(|mount| mount.count).collect();
            let rendering = self.family.render_cartridges(context, generation, &lengths)?;
            for (mount, span) in mounts
                .iter_mut()
                .zip(rendering.media.iter().filter(|part| part.mime == CARTRIDGE_MIME))
            {
                mount.first = span.first;
            }
            Ok((rendering, mounts))
        }
    }
}

pub(super) fn usage(mounts: &[Mount], kept: usize) -> Option<CartridgeUsage> {
    (!mounts.is_empty()).then(|| {
        let mut usage = CartridgeUsage {
            mounted: 0,
            bytes: 0,
            staging_bytes: 0,
        };
        for mount in mounts.iter().filter(|mount| mount.first >= kept) {
            usage.mounted += mount.count as u64;
            usage.bytes += mount.artifact.payload_len();
            usage.staging_bytes = usage.staging_bytes.max(staging(mount));
        }
        usage
    })
}

pub(super) fn staging(mount: &Mount) -> u64 {
    // Native B70 global planes stage the entire live prefix plus the mounted rows, one part at a time.
    (mount.first + mount.count) as u64 * mount.row_bytes
}

/// A span of a held context, sealed as a cartridge object (`Service::export_cartridge`).
#[derive(Clone, Debug, serde::Serialize)]
pub struct Exported {
    /// The content id of the cartridge object, `blake3:` and 64 hex digits.
    pub id: String,
    /// The source digest that a cartridge part names with the id.
    pub source_digest: String,
    /// The positions of the span in the child snapshot: `from..to`.
    pub from: u64,
    pub to: u64,
    /// The count of positions that a mount adds to a context.
    pub tokens: u64,
    /// The bytes of the object.
    pub bytes: u64,
    /// False when the store already held the same bytes.
    pub created: bool,
}

#[cfg(feature = "xe")]
impl Service {
    /// Seal the positions of the held snapshot `snapshot` after the held snapshot `after` as a cartridge object, and
    /// hold it in the object store with the cartridge media type (milestone 29 step 5, **Proposed**). Both snapshots
    /// must be live entries of this engine with the served identity. The export reads the store and no card, so it
    /// runs beside the jobs of the engine.
    /// `drop_start` and `drop_end` drop positions at the edges of the span, such as the header and the end marker
    /// that a chat template writes around the content of a message (`export_span`, `Trim`).
    pub fn export_cartridge(
        &self,
        snapshot: &str,
        after: &str,
        drop_start: u64,
        drop_end: u64,
    ) -> Result<Exported, ServiceError> {
        if !self.supports_cartridges() {
            return Err(Invalid::param("model", "nothing ran: this model does not read cartridges").into());
        }
        let parse = |param: &str, text: &str| {
            text.strip_prefix("blake3:")
                .and_then(|hex| ContentId::from_hex(hex).ok())
                .ok_or_else(|| {
                    ServiceError::from(Invalid::param(
                        param,
                        format!("nothing ran: {text:?} is not a whole content id (blake3: and 64 hex digits)"),
                    ))
                })
        };
        let (child_id, parent_id) = (parse("snapshot", snapshot)?, parse("after", after)?);
        let (child, parent) = {
            let mut store = self.store();
            for (param, id) in [("snapshot", &child_id), ("after", &parent_id)] {
                let held = self.is_ours(&store, id)
                    && store
                        .entries()
                        .get(id)
                        .is_some_and(|entry| entry.identity == self.shared.identity);
                if !held {
                    return Err(ServiceError::NotHeld {
                        param: param.to_owned(),
                        message: format!(
                            "no snapshot blake3:{} of this engine and identity is held: build the context to hold it",
                            id.hex()
                        ),
                    });
                }
            }
            let read = |store: &mut nagaya_store::Store, id: &ContentId| {
                store
                    .snapshot(id)
                    .map_err(|e| ServiceError::internal(format!("read snapshot blake3:{}: {e}", id.hex())))
            };
            (read(&mut store, &child_id)?, read(&mut store, &parent_id)?)
        };
        let objects = self.objects.get().expect("cartridge support includes objects");
        let stage = objects
            .lock()
            .expect("the object store lock is poisoned")
            .staging_path();
        let dir = stage.with_extension("d");
        std::fs::create_dir_all(&dir)
            .map_err(|e| ServiceError::internal(format!("make the export directory {}: {e}", dir.display())))?;
        let result = (|| {
            let id = nagaya_mk_inkling2_bmg::cartridge::export_span(
                &self.shared.identity,
                &self.shared.limits,
                (&child_id, &child),
                (&parent_id, &parent),
                nagaya_mk_inkling2_bmg::cartridge::Trim {
                    start: drop_start,
                    end: drop_end,
                },
                &dir,
            )
            .map_err(|e| Invalid::param("snapshot", format!("nothing ran: {e}")))?;
            let path = dir.join(id.hex());
            let artifact = Artifact::open_path(&path, id).map_err(ServiceError::internal)?;
            let manifest = artifact.manifest().clone();
            let bytes = std::fs::metadata(&path)
                .map_err(|e| ServiceError::internal(e.to_string()))?
                .len();
            drop(artifact);
            let committed = objects
                .lock()
                .expect("the object store lock is poisoned")
                .commit(&id, CARTRIDGE_MIME, &path, bytes, super::objects_now())
                .map_err(|e| ServiceError::internal(format!("hold the cartridge blake3:{}: {e}", id.hex())))?;
            Ok(Exported {
                id: format!("blake3:{}", id.hex()),
                source_digest: format!(
                    "blake3:{}",
                    manifest
                        .source_digest
                        .iter()
                        .map(|b| format!("{b:02x}"))
                        .collect::<String>()
                ),
                from: manifest.prefix_tokens,
                to: manifest.prefix_tokens + manifest.tokens,
                tokens: manifest.tokens,
                bytes,
                created: committed.created,
            })
        })();
        let _ = std::fs::remove_dir_all(&dir);
        result
    }
}

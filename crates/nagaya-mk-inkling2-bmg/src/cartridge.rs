//! Local native cartridges of Inkling 2: complete excerpts that the compiler fed, and spans of held snapshots
//! (`export_span`). Both mount the same way: the rows of the K and V planes after a live prefix, and the state of the
//! sliding runs and the convolutions at the end of the source. The keys carry no absolute position, so a row mounts
//! at another position as it is.

use crate::{
    Inkling2Engine,
    spec::{DEFAULT_CYCLES, DEFAULT_EXTRA_RUNS, KvFormat, WINDOW, parts_with_cache},
};
use nagaya_abi::{
    CoverageSpan, Dtype, Engine, PartKind, PartLimits, Parts, Segment, SegmentInputs, SlotId, Slots, State, WriteResult,
};
use nagaya_family_inkling2::tokenizer::Tokenizer;
use nagaya_store::{
    ContentId, Snapshot, Tensor,
    cartridge::{Artifact, GlobalFormat, Manifest, Origin, publish},
    identity_digest,
};
use std::{io::Read, path::Path};

const PREFIX_TEXT: &str = "Beginning of an independent source file.\n";
const PREFIX_TOKENS: usize = 8;
const CYCLES: u8 = DEFAULT_CYCLES as u8;
/// The fewest positions of a span. The state of a convolution at the end of a span holds the inputs of the last
/// `CONV_TAPS - 1` positions, so a shorter span would carry inputs from before it.
pub const MIN_SPAN_TOKENS: u64 = crate::host::ops::CONV_TAPS as u64 - 1;

fn payload_size(part: &PartLimits, tokens: u64) -> u64 {
    let rows = match part.kind {
        PartKind::Cells => tokens,
        // The ring rows of the source's own positions. An excerpt has one window at least, so it keeps a window.
        PartKind::Ring => tokens.min(WINDOW as u64),
        PartKind::Fixed => 1,
        PartKind::Derived => unreachable!("Inkling native parts contain no derived part"),
    };
    rows * part.shape.iter().product::<u64>() * part.dtype.element_bytes()
}

fn packed(part: &PartLimits, format: GlobalFormat) -> bool {
    part.kind == PartKind::Cells && part.dtype == Dtype::F32 && format != GlobalFormat::F32
}

fn live_format(limits: &nagaya_abi::Limits) -> KvFormat {
    match limits
        .parts
        .iter()
        .find(|part| part.kind == PartKind::Cells)
        .map(|part| part.dtype)
    {
        Some(Dtype::BF16) => KvFormat::Bf16,
        _ => KvFormat::F32,
    }
}

pub fn live_row_bytes(limits: &nagaya_abi::Limits) -> u64 {
    live_format(limits).row_bytes()
}

fn pack_global(plane: &mut [u8], format: GlobalFormat) -> Result<&[u8], String> {
    for i in 0..plane.len() / 4 {
        let value = f32::from_le_bytes(plane[i * 4..i * 4 + 4].try_into().unwrap());
        let bits = match format {
            GlobalFormat::F16 => half::f16::from_f32(value).to_bits(),
            GlobalFormat::Bf16 => half::bf16::from_f32(value).to_bits(),
            GlobalFormat::F32 => unreachable!("only called for packed global planes"),
        };
        if !value.is_finite() || !widen(bits, format).is_finite() {
            return Err(format!("value {i} cannot be stored as finite {format:?}"));
        }
        plane[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
    }
    Ok(&plane[..plane.len() / 2])
}

fn widen(bits: u16, format: GlobalFormat) -> f32 {
    match format {
        GlobalFormat::F16 => half::f16::from_bits(bits).to_f32(),
        GlobalFormat::Bf16 => half::bf16::from_bits(bits).to_f32(),
        GlobalFormat::F32 => unreachable!("only called for packed global planes"),
    }
}

fn unpack_global(plane: &mut [u8], format: GlobalFormat) -> Result<(), String> {
    // Read backward so the widened values never overwrite unread packed values.
    for i in (0..plane.len() / 4).rev() {
        let bits = u16::from_le_bytes(plane[i * 2..i * 2 + 2].try_into().unwrap());
        let value = widen(bits, format);
        if !value.is_finite() {
            return Err(format!("non-finite {format:?} value {i} in cartridge"));
        }
        plane[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    Ok(())
}

fn check_finite(dtype: Dtype, bytes: &[u8]) -> Result<(), String> {
    let invalid = match dtype {
        Dtype::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .position(|&raw| u16::from_le_bytes(raw) & 0x7f80 == 0x7f80),
        Dtype::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .position(|&raw| !f32::from_le_bytes(raw).is_finite()),
        _ => None,
    };
    invalid.map_or(Ok(()), |index| {
        Err(format!("non-finite {dtype:?} value {index} in cartridge"))
    })
}

fn io(error: std::io::Error) -> String {
    error.to_string()
}

fn ok(result: WriteResult, label: &str, detail: impl FnOnce() -> Option<String>) -> Result<(), String> {
    if result == WriteResult::Ok {
        Ok(())
    } else {
        Err(format!(
            "{label}: {}",
            detail().unwrap_or_else(|| format!("{result:?}"))
        ))
    }
}

/// True for the native, dense three-cycle layout used by this cartridge format.
pub fn supported(limits: &nagaya_abi::Limits) -> bool {
    layout(limits).is_ok()
}

fn layout(limits: &nagaya_abi::Limits) -> Result<&[PartLimits], String> {
    let parts = &limits.parts;
    if limits.cycles.is_none_or(|cycles| cycles.default != CYCLES)
        || ![
            DEFAULT_EXTRA_RUNS,
            DEFAULT_EXTRA_RUNS + crate::spec::CYCLE_LAYERS,
            crate::spec::MAX_EXTRA_RUNS,
        ]
        .into_iter()
        .any(|extra| *parts == parts_with_cache(extra, live_format(limits)))
    {
        return Err("native cartridges require Inkling 2's dense BMG state layout".into());
    }
    Ok(parts)
}

fn active(id: usize, part: &PartLimits) -> bool {
    part.name == "cycles" || crate::spec::runs_at(usize::from(CYCLES), id / 3)
}

fn fits(engine: &mut dyn Engine, layout: &[nagaya_abi::PartLimits], slot: SlotId, end: u64) -> Result<(), String> {
    if end > crate::spec::MAX_SLOT_TOKENS as u64 {
        return Err("native cartridge context is outside the supported position range".into());
    }
    for (part, limits) in layout.iter().enumerate().filter(|(_, limits)| limits.is_row()) {
        let start = if limits.kind == PartKind::Ring {
            end.saturating_sub(WINDOW as u64)
        } else {
            0
        };
        engine
            .coverage()
            .ok_or("engine has no coverage capability")?
            .fits(&CoverageSpan { part, start, end }, slot)?;
    }
    Ok(())
}

fn clear_after_error(engine: &mut dyn Engine, slot: SlotId, error: String) -> String {
    if engine
        .slots()
        .is_some_and(|slots| slots.slot_clear(slot) == WriteResult::Ok)
    {
        error
    } else {
        format!("{error}; destination slot {slot} is poisoned and must be cleared")
    }
}

/// Compile a full rendered excerpt on an empty scratch slot and seal it in the local library.
pub fn compile(
    engine: &mut Inkling2Engine,
    slot: SlotId,
    tokenizer: &Tokenizer,
    source: &str,
    library: &Path,
) -> Result<ContentId, String> {
    let format = match live_format(&engine.limits()) {
        KvFormat::F32 => GlobalFormat::F32,
        KvFormat::Bf16 => GlobalFormat::Bf16,
    };
    compile_with_format(engine, slot, tokenizer, source, library, format)
}

/// Compile an excerpt with an explicit on-disk encoding for global KV.
pub fn compile_with_format(
    engine: &mut Inkling2Engine,
    slot: SlotId,
    tokenizer: &Tokenizer,
    source: &str,
    library: &Path,
    format: GlobalFormat,
) -> Result<ContentId, String> {
    let identity = engine.identity();
    if identity.tokenizer_hash != tokenizer.hash() {
        return Err("tokenizer does not match the cartridge producer".into());
    }
    let limits = engine.limits();
    let layout = layout(&limits)?;
    check_format(&limits, format)?;
    let mut prefix = tokenizer.encode_content(PREFIX_TEXT).map_err(|e| e.to_string())?;
    if prefix.len() < PREFIX_TOKENS {
        return Err("cartridge compiler prefix has fewer than eight tokens".into());
    }
    prefix.truncate(PREFIX_TOKENS);
    let tokens = tokenizer.encode_content(source).map_err(|e| e.to_string())?;
    let n = tokens.len() as u64;
    if n < WINDOW as u64 || engine.slot_high(slot) != 0 {
        return Err("compile needs an empty slot and at least one sliding window of source tokens".into());
    }
    let end = n + PREFIX_TOKENS as u64;
    fits(engine, layout, slot, end)?;
    let block = engine.limits().max_pass_inputs;
    #[cfg(feature = "oracle-pages")]
    let producer = engine.dense_producer_for_slot(slot)?;
    #[cfg(not(feature = "oracle-pages"))]
    let producer = identity_digest(&identity);
    let mut manifest = Manifest::new(producer, CYCLES, source.as_bytes(), &tokens, &prefix, block);
    manifest.global_format = format;
    let state = State::Slot(slot);
    let result = (|| {
        let mut at = 0;
        for ids in [prefix.as_slice(), tokens.as_slice()]
            .into_iter()
            .flat_map(|ids| ids.chunks(block as usize))
        {
            let last = at + ids.len() as u64;
            let segment = Segment {
                decode_rows: false,
                state,
                inputs: SegmentInputs::Tokens(ids.to_vec()),
                positions: (at..last).collect(),
                meta: Vec::new(),
                outputs: Default::default(),
                control: Vec::new(),
                layer_loop: None,
                cycles: Some(CYCLES),
            };
            engine
                .pass(&[segment], &[])
                .map_err(|e| format!("compile cartridge at {at}: {}", e.message))?;
            at = last;
        }
        publish(library, &manifest, |out| {
            for (id, limits) in layout.iter().enumerate().filter(|(id, part)| active(*id, part)) {
                let mut bytes = vec![0; payload_size(limits, n) as usize];
                let read = match limits.kind {
                    PartKind::Cells => engine.cells_read(state, id, PREFIX_TOKENS as u64, n, &mut bytes),
                    PartKind::Ring => engine.cells_read(state, id, end - WINDOW as u64, WINDOW as u64, &mut bytes),
                    PartKind::Fixed => engine.part_read(state, id, &mut bytes),
                    PartKind::Derived => unreachable!(),
                };
                read.map_err(|e| format!("read cartridge part {}: {e:?}", limits.name))?;
                let payload = if packed(limits, format) {
                    pack_global(&mut bytes, format)?
                } else {
                    &bytes
                };
                out.write_all(payload).map_err(io)?;
            }
            Ok(())
        })
    })();
    if engine.slot_clear(slot) != WriteResult::Ok {
        return Err(format!("scratch slot {slot} is poisoned after compilation"));
    }
    result
}

fn tensor<'a>(snapshot: &'a Snapshot, part: &PartLimits) -> Result<&'a Tensor, String> {
    snapshot
        .tensors
        .iter()
        .find(|tensor| tensor.name == part.name)
        .filter(|tensor| {
            // A row part holds `[rows, ...row shape]`; a fixed part holds its shape.
            let shape = if part.is_row() {
                tensor.shape.get(1..)
            } else {
                Some(&tensor.shape[..])
            };
            tensor.kind == part.kind && tensor.dtype == part.dtype && shape == Some(&part.shape[..])
        })
        .ok_or_else(|| format!("the snapshot holds no part {} of this engine's layout", part.name))
}

/// The positions `start..end` of a row part of a snapshot, by its coverage (`(first, last)`, `last` exclusive).
fn rows<'a>(tensor: &'a Tensor, part: &PartLimits, start: u64, end: u64) -> Result<&'a [u8], String> {
    let row = part.shape.iter().product::<u64>() * part.dtype.element_bytes();
    let (first, last) = tensor.coverage.unwrap_or((0, 0));
    if start < first || end > last || tensor.data.len() as u64 != (last - first) * row {
        return Err(format!(
            "the snapshot holds positions {first}..{last} of part {}, not {start}..{end}",
            part.name
        ));
    }
    Ok(&tensor.data[((start - first) * row) as usize..((end - first) * row) as usize])
}

/// The positions and the cycle count of a whole snapshot of this engine: each active cells part covers `0..end`.
fn snapshot_end(layout: &[PartLimits], snapshot: &Snapshot, which: &str) -> Result<u64, String> {
    let mut end = None;
    for (_, part) in layout.iter().enumerate().filter(|(id, part)| active(*id, part)) {
        let tensor = tensor(snapshot, part)?;
        match part.kind {
            PartKind::Cells => match (tensor.coverage, end) {
                (Some((0, last)), None) => end = Some(last),
                (Some((0, last)), Some(seen)) if last == seen => {}
                _ => return Err(format!("the {which} snapshot is not whole: part {} differs", part.name)),
            },
            _ if part.name == "cycles" && tensor.data != u32::from(CYCLES).to_le_bytes() => {
                return Err(format!("the {which} snapshot does not use {CYCLES} cycles"));
            }
            _ => {}
        }
    }
    end.ok_or_else(|| format!("the {which} snapshot holds no cells part"))
}

/// The positions that an export drops at the edges of a span. A chat template writes a header before the content of a
/// message and an end marker after it, and a span of the content alone mounts as content (`docs/lab.md`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Trim {
    pub start: u64,
    pub end: u64,
}

impl Trim {
    pub const NONE: Trim = Trim { start: 0, end: 0 };
}

/// Seal the positions of the held snapshot `child` after its prefix, the held snapshot `parent`, as a span cartridge
/// in `library`. `trim` drops positions at the edges. A drop at the start is exact: the rows after it are those of
/// the child. A drop at the end is not: the state of the convolutions is that of the end of the child, so the first
/// `CONV_TAPS - 1` positions after a mount read the inputs of the dropped positions. Both are whole snapshots of the engine of `identity` (`ChainLimits::max_depth` 0). The parent must be
/// a prefix of the child: each cells part holds the same bytes for the positions of the parent. The span keeps the
/// rows of its own positions and the state of the sliding runs and the convolutions at the end of the child. It runs
/// on the host and reads no card.
pub fn export_span(
    identity: &[u8; 32],
    limits: &nagaya_abi::Limits,
    child: (&ContentId, &Snapshot),
    parent: (&ContentId, &Snapshot),
    trim: Trim,
    library: &Path,
) -> Result<ContentId, String> {
    let layout = layout(limits)?;
    let child_end = snapshot_end(layout, child.1, "child")?;
    let parent_end = snapshot_end(layout, parent.1, "parent")?;
    if parent_end >= child_end {
        return Err(format!(
            "the child snapshot ({child_end} positions) does not extend its parent ({parent_end} positions)"
        ));
    }
    let from = parent_end.saturating_add(trim.start);
    let end = child_end.saturating_sub(trim.end);
    let n = end.saturating_sub(from);
    if n < MIN_SPAN_TOKENS || end > crate::spec::MAX_SLOT_TOKENS as u64 {
        return Err(format!(
            "a span holds at least {MIN_SPAN_TOKENS} positions after its trim and ends by {}; this one is {from}..{end}",
            crate::spec::MAX_SLOT_TOKENS
        ));
    }
    for (_, part) in layout
        .iter()
        .enumerate()
        .filter(|(id, part)| active(*id, part) && part.kind == PartKind::Cells)
    {
        if rows(tensor(child.1, part)?, part, 0, parent_end)? != rows(tensor(parent.1, part)?, part, 0, parent_end)? {
            return Err(format!(
                "the parent snapshot is not a prefix of the child: part {} differs before position {parent_end}",
                part.name
            ));
        }
    }
    let format = match live_format(limits) {
        KvFormat::F32 => GlobalFormat::F32,
        KvFormat::Bf16 => GlobalFormat::Bf16,
    };
    let mut manifest = Manifest::span(
        *identity,
        CYCLES,
        child.0.as_bytes(),
        parent.0.as_bytes(),
        from,
        end,
        limits.max_pass_inputs,
    );
    manifest.global_format = format;
    publish(library, &manifest, |out| {
        for (_, part) in layout.iter().enumerate().filter(|(id, part)| active(*id, part)) {
            let tensor = tensor(child.1, part)?;
            let bytes = match part.kind {
                PartKind::Cells => rows(tensor, part, from, end)?,
                PartKind::Ring => rows(tensor, part, end - n.min(WINDOW as u64), end)?,
                PartKind::Fixed => &tensor.data,
                PartKind::Derived => unreachable!("Inkling native parts contain no derived part"),
            };
            if bytes.len() as u64 != payload_size(part, n) {
                return Err(format!("the snapshot's part {} has another size", part.name));
            }
            out.write_all(bytes).map_err(io)?;
        }
        Ok(())
    })
}

/// Size of a mount's input and largest per-part staging buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Mount {
    pub positions: u64,
    pub artifact_bytes: u64,
    pub staging_bytes: usize,
}

fn check_format(limits: &nagaya_abi::Limits, format: GlobalFormat) -> Result<(), String> {
    if live_format(limits) == KvFormat::Bf16 && format != GlobalFormat::Bf16 {
        return Err("a live BF16 cache requires a native BF16 cartridge".into());
    }
    Ok(())
}

/// Validate an artifact against the served identity and native layout before scheduling a mount.
pub fn validate(
    identity: &[u8; 32],
    limits: &nagaya_abi::Limits,
    source_digest: &[u8; 32],
    artifact: &mut Artifact,
) -> Result<u64, String> {
    let manifest = artifact.manifest();
    if &manifest.source_digest != source_digest {
        return Err("cartridge source digest does not match this revision".into());
    }
    // An excerpt keeps the compile policy: the fixed prefix, and one window of source at least. A span names its
    // own prefix (the parent snapshot), and needs the positions of the state of a convolution.
    let (policy, shortest) = match manifest.origin {
        Origin::Excerpt => (manifest.prefix_tokens == PREFIX_TOKENS as u64, WINDOW as u64),
        Origin::Span => (true, MIN_SPAN_TOKENS),
    };
    if manifest.producer != *identity
        || manifest.cycles != CYCLES
        || manifest.block != limits.max_pass_inputs
        || !policy
    {
        return Err("cartridge producer or compilation policy is incompatible with this engine".into());
    }
    check_format(limits, manifest.global_format)?;
    let n = manifest.tokens;
    if !(shortest..=crate::spec::MAX_SLOT_TOKENS as u64).contains(&n) {
        return Err(format!(
            "cartridge token count {n} is outside the native position range {shortest}..={}",
            crate::spec::MAX_SLOT_TOKENS
        ));
    }
    let bytes: u64 = layout(limits)?
        .iter()
        .enumerate()
        .filter(|(id, part)| active(*id, part))
        .map(|(_, part)| {
            let bytes = payload_size(part, n);
            if packed(part, manifest.global_format) {
                bytes / 2
            } else {
                bytes
            }
        })
        .sum();
    if artifact.payload_len() != bytes
        || u32::from_le_bytes(artifact.payload_end::<4>().map_err(io)?) != u32::from(CYCLES)
    {
        return Err("cartridge payload length or cycle count does not match its native layout".into());
    }
    Ok(n)
}

/// Append a verified artifact behind the current prefix in a different, empty destination slot.
pub fn mount(
    engine: &mut dyn Engine,
    prefix_slot: SlotId,
    destination_slot: SlotId,
    source_digest: &[u8; 32],
    artifact: &mut Artifact,
) -> Result<Mount, String> {
    let identity = identity_digest(&engine.identity());
    mount_with_producer(
        engine,
        prefix_slot,
        destination_slot,
        source_digest,
        artifact,
        &identity,
    )
}

pub(crate) fn mount_with_producer(
    engine: &mut dyn Engine,
    prefix_slot: SlotId,
    destination_slot: SlotId,
    source_digest: &[u8; 32],
    artifact: &mut Artifact,
    producer: &[u8; 32],
) -> Result<Mount, String> {
    let limits = engine.limits();
    let n = validate(producer, &limits, source_digest, artifact)?;
    let slots = engine.slots().ok_or("engine has no slot capability")?;
    let prefix = slots.slot_high(prefix_slot);
    let end = prefix.checked_add(n).ok_or("cartridge position overflow")?;
    if prefix_slot == destination_slot || slots.slot_high(destination_slot) != 0 {
        return Err("mount needs a separate empty destination slot".into());
    }
    // The ring of the destination holds the last window before `end`. A span shorter than a window gives its own rows,
    // and the live prefix gives the rows before them: `ring_start..prefix`.
    let ring_start = end.saturating_sub(WINDOW as u64);
    let ring_head = prefix.saturating_sub(ring_start);
    let layout = layout(&limits)?;
    fits(engine, layout, destination_slot, end)?;
    for (part, limits) in layout.iter().enumerate().filter(|(_, limits)| limits.is_row()) {
        // A ring span must cover the whole window before its end (`Coverage::fits`). The live prefix holds its last
        // window, and the rows that the mount reads, `ring_start..prefix`, lie inside it.
        let start = match limits.kind {
            PartKind::Cells => 0,
            _ if ring_head == 0 => continue,
            _ => prefix.saturating_sub(WINDOW as u64),
        };
        engine.coverage().ok_or("engine has no coverage capability")?.fits(
            &CoverageSpan {
                part,
                start,
                end: prefix,
            },
            prefix_slot,
        )?;
    }
    if prefix > 0 {
        let mut cycles = [0; 4];
        engine
            .parts()
            .ok_or("engine has no part capability")?
            .part_read(State::Slot(prefix_slot), layout.len() - 1, &mut cycles)
            .map_err(|e| format!("read live prefix cycle count: {e:?}"))?;
        if u32::from_le_bytes(cycles) != u32::from(CYCLES) {
            return Err("the live prefix uses a different cycle count".into());
        }
    }
    let bytes = artifact.payload_len();
    let format = artifact.manifest().global_format;
    let mut reader = artifact.payload().map_err(io)?;
    let row_bytes = live_row_bytes(&limits);
    let state = State::Slot(destination_slot);
    let mut staging_bytes = 0;
    let mut wrote = false;
    let result = (|| {
        for (id, limits) in layout.iter().enumerate() {
            let (head, head_from) = match limits.kind {
                PartKind::Cells => (prefix * row_bytes, 0),
                PartKind::Ring => (ring_head * row_bytes, ring_start),
                _ => (0, 0),
            };
            let mut data = vec![0; (head + payload_size(limits, n)) as usize];
            let (live, payload) = data.split_at_mut(head as usize);
            let parts = engine.parts().ok_or("engine has no part capability")?;
            if active(id, limits) {
                if packed(limits, format) {
                    let bytes = payload.len() / 2;
                    reader.read_exact(&mut payload[..bytes]).map_err(io)?;
                    unpack_global(payload, format)?;
                } else {
                    reader.read_exact(payload).map_err(io)?;
                    check_finite(limits.dtype, payload).map_err(|error| format!("{}: {error}", limits.name))?;
                }
                if head != 0 {
                    parts
                        .cells_read(State::Slot(prefix_slot), id, head_from, prefix - head_from, live)
                        .map_err(|e| format!("read live prefix part {}: {e:?}", limits.name))?;
                }
            }
            let result = match limits.kind {
                PartKind::Cells => parts.cells_write(state, id, 0, end, &data),
                PartKind::Ring => parts.cells_write(state, id, ring_start, end - ring_start, &data),
                PartKind::Fixed => parts.part_write(state, id, &data),
                PartKind::Derived => unreachable!(),
            };
            wrote |= result != WriteResult::Refused;
            ok(result, &limits.name, || engine.last_error())?;
            staging_bytes = staging_bytes.max(data.len());
        }
        ok(
            engine.parts().ok_or("engine has no part capability")?.set_n(state, end),
            "publish mounted position",
            || engine.last_error(),
        )?;
        Ok(Mount {
            positions: end,
            artifact_bytes: bytes,
            staging_bytes,
        })
    })();
    result.map_err(|error| {
        if wrote {
            clear_after_error(engine, destination_slot, error)
        } else {
            error
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nagaya_store::{Snapshot, Tensor};

    #[test]
    fn native_float_parts_require_finite_values() {
        assert!(check_finite(Dtype::BF16, &0x3f80u16.to_le_bytes()).is_ok());
        assert!(check_finite(Dtype::BF16, &0x7f80u16.to_le_bytes()).is_err());
        assert!(check_finite(Dtype::F32, &f32::NAN.to_le_bytes()).is_err());
        assert!(check_finite(Dtype::U32, &3u32.to_le_bytes()).is_ok());
    }

    #[test]
    fn packed_planes_round_to_nearest_even_and_widen_without_overwriting() {
        for (format, expected) in [
            (GlobalFormat::F16, [0x3c00, 0xc000, 0, 0x0001, 0x3c00]),
            (GlobalFormat::Bf16, [0x3f80, 0xc000, 0, 0x3380, 0x3f80]),
        ] {
            let mut bytes: Vec<_> = [1.0f32, -2.0, 0.0, 2f32.powi(-24), 1.0 + 2f32.powi(-11)]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            let packed = pack_global(&mut bytes, format).unwrap();
            assert_eq!(
                packed,
                expected.into_iter().flat_map(u16::to_le_bytes).collect::<Vec<_>>()
            );
            unpack_global(&mut bytes, format).unwrap();
            assert_eq!(
                bytes,
                expected
                    .into_iter()
                    .flat_map(|bits| widen(bits, format).to_le_bytes())
                    .collect::<Vec<_>>()
            );
        }
    }

    fn limits() -> nagaya_abi::Limits {
        let config = crate::spec::Config {
            model_dir: std::path::PathBuf::from("unused"),
            slots: vec![crate::spec::SLOT_TOKENS; 2],
            max_block: crate::spec::DEFAULT_MAX_BLOCK,
            extra_runs: DEFAULT_EXTRA_RUNS,
            cache: KvFormat::F32,
            mode: None,
            template: None,
        };
        crate::spec::limits(&config, 0)
    }

    /// The value of element `e` of the row of position `p` of part `id`: distinct for each, so a slice is checkable.
    fn value(id: usize, p: u64, e: usize) -> f32 {
        (id * 1_000_000 + p as usize * 1_000 + e % 1_000) as f32
    }

    /// A whole snapshot of the positions `0..end`, as the store holds one of this engine (`max_depth` 0).
    fn snapshot(limits: &nagaya_abi::Limits, end: u64) -> Snapshot {
        let tensors = limits
            .parts
            .iter()
            .enumerate()
            .map(|(id, part)| {
                let elems = part.shape.iter().product::<u64>() as usize;
                // As `snapshot_from_engine` writes one: `[rows, ...row shape]`, every cells row, and the ring rows of
                // the last window, with the coverage `(first, last)`.
                let first = if part.kind == PartKind::Ring {
                    end.saturating_sub(WINDOW as u64)
                } else {
                    0
                };
                let mut shape = part.shape.clone();
                if part.is_row() {
                    shape.insert(0, end - first);
                }
                let (data, coverage) = match part.kind {
                    PartKind::Cells | PartKind::Ring => (
                        (first..end)
                            .flat_map(|p| (0..elems).flat_map(move |e| value(id, p, e).to_le_bytes()))
                            .collect(),
                        Some((first, end)),
                    ),
                    _ if part.name == "cycles" => (u32::from(CYCLES).to_le_bytes().to_vec(), None),
                    _ => ((0..elems).flat_map(|e| value(id, end, e).to_le_bytes()).collect(), None),
                };
                Tensor {
                    name: part.name.clone(),
                    kind: part.kind,
                    dtype: part.dtype,
                    shape,
                    data,
                    coverage,
                    block_format: None,
                }
            })
            .collect();
        Snapshot { tensors, parent: None }
    }

    fn id(seed: u8) -> ContentId {
        ContentId::from_hex(&format!("{seed:02x}").repeat(32)).unwrap()
    }

    fn export(limits: &nagaya_abi::Limits, from: u64, end: u64) -> Result<(tempfile::TempDir, ContentId), String> {
        let dir = tempfile::tempdir().unwrap();
        let (child, parent) = (snapshot(limits, end), snapshot(limits, from));
        let id = export_span(
            &[5; 32],
            limits,
            (&id(1), &child),
            (&id(2), &parent),
            Trim::NONE,
            dir.path(),
        )?;
        Ok((dir, id))
    }

    #[test]
    fn a_span_export_holds_the_rows_after_its_parent_and_the_state_at_its_end() {
        let limits = limits();
        // A span shorter than one window, and a span longer than one: the ring keeps min(n, WINDOW) rows.
        for (from, end) in [(40u64, 52u64), (10, 10 + WINDOW as u64 + 7)] {
            let (dir, id) = export(&limits, from, end).unwrap();
            let mut artifact = Artifact::open(dir.path(), id).unwrap();
            let digest = Manifest::span_digest(id_bytes(1), from, end);
            assert_eq!(validate(&[5; 32], &limits, &digest, &mut artifact).unwrap(), end - from);
            let manifest = artifact.manifest().clone();
            assert_eq!(manifest.origin, nagaya_store::cartridge::Origin::Span);
            assert_eq!((manifest.prefix_tokens, manifest.prefix_digest), (from, *id_bytes(2)));
            let mut payload = Vec::new();
            artifact.payload().unwrap().read_to_end(&mut payload).unwrap();
            let mut at = 0;
            for (part, limits) in limits.parts.iter().enumerate().filter(|(id, part)| active(*id, part)) {
                let elems = limits.shape.iter().product::<u64>() as usize;
                let rows = match limits.kind {
                    PartKind::Cells => from..end,
                    PartKind::Ring => end - (end - from).min(WINDOW as u64)..end,
                    _ => 0..0,
                };
                let expected: Vec<u8> = if limits.name == "cycles" {
                    u32::from(CYCLES).to_le_bytes().to_vec()
                } else if rows.is_empty() {
                    (0..elems).flat_map(|e| value(part, end, e).to_le_bytes()).collect()
                } else {
                    rows.flat_map(|p| (0..elems).flat_map(move |e| value(part, p, e).to_le_bytes()))
                        .collect()
                };
                assert_eq!(payload[at..at + expected.len()], expected[..], "part {}", limits.name);
                at += expected.len();
            }
            assert_eq!(at, payload.len());
        }
    }

    fn id_bytes(seed: u8) -> &'static [u8; 32] {
        Box::leak(Box::new(*id(seed).as_bytes()))
    }

    #[test]
    fn an_export_refuses_a_parent_that_is_not_its_prefix_and_spans_too_short_for_the_convolutions() {
        let limits = limits();
        let dir = tempfile::tempdir().unwrap();
        let child = snapshot(&limits, 50);
        let mut parent = snapshot(&limits, 40);
        let cells = parent.tensors.iter_mut().find(|t| t.kind == PartKind::Cells).unwrap();
        cells.data[7] ^= 1;
        let error = export_span(
            &[5; 32],
            &limits,
            (&id(1), &child),
            (&id(2), &parent),
            Trim::NONE,
            dir.path(),
        )
        .unwrap_err();
        assert!(error.contains("prefix"), "{error}");
        let error = export(&limits, 50, 40).unwrap_err();
        assert!(error.contains("extend"), "{error}");
        let error = export(&limits, 40, 40 + MIN_SPAN_TOKENS - 1).unwrap_err();
        assert!(error.contains("at least"), "{error}");
        assert!(export(&limits, 40, 40 + MIN_SPAN_TOKENS).is_ok());
        let mut alien = snapshot(&limits, 50);
        alien.tensors.iter_mut().find(|t| t.name == "cycles").unwrap().data = 5u32.to_le_bytes().to_vec();
        let error = export_span(
            &[5; 32],
            &limits,
            (&id(1), &alien),
            (&id(2), &snapshot(&limits, 40)),
            Trim::NONE,
            dir.path(),
        )
        .unwrap_err();
        assert!(error.contains("cycles"), "{error}");
    }

    #[test]
    fn a_trimmed_span_holds_the_rows_inside_its_edges_and_the_state_at_the_end_of_the_child() {
        let limits = limits();
        let dir = tempfile::tempdir().unwrap();
        let (child, parent) = (snapshot(&limits, 60), snapshot(&limits, 40));
        let trim = Trim { start: 2, end: 1 };
        let exported = export_span(&[5; 32], &limits, (&id(1), &child), (&id(2), &parent), trim, dir.path()).unwrap();
        let mut artifact = Artifact::open(dir.path(), exported).unwrap();
        let digest = Manifest::span_digest(id_bytes(1), 42, 59);
        assert_eq!(validate(&[5; 32], &limits, &digest, &mut artifact).unwrap(), 17);
        assert_eq!(artifact.manifest().prefix_tokens, 42);
        let mut payload = Vec::new();
        artifact.payload().unwrap().read_to_end(&mut payload).unwrap();
        let mut at = 0;
        for (part, limits) in limits.parts.iter().enumerate().filter(|(id, part)| active(*id, part)) {
            let elems = limits.shape.iter().product::<u64>() as usize;
            let expected: Vec<u8> = match limits.kind {
                PartKind::Cells | PartKind::Ring => (42..59)
                    .flat_map(|p| (0..elems).flat_map(move |e| value(part, p, e).to_le_bytes()))
                    .collect(),
                _ if limits.name == "cycles" => u32::from(CYCLES).to_le_bytes().to_vec(),
                // The convolutions keep the state at the end of the child (position 60), not at the cut.
                _ => (0..elems).flat_map(|e| value(part, 60, e).to_le_bytes()).collect(),
            };
            assert_eq!(payload[at..at + expected.len()], expected[..], "part {}", limits.name);
            at += expected.len();
        }
        assert_eq!(at, payload.len());
        let too_much = Trim { start: 10, end: 8 };
        let error = export_span(
            &[5; 32],
            &limits,
            (&id(1), &child),
            (&id(2), &parent),
            too_much,
            dir.path(),
        )
        .unwrap_err();
        assert!(error.contains("at least"), "{error}");
    }

    #[test]
    fn validation_keeps_the_excerpt_policy_and_refuses_another_producer() {
        let limits = limits();
        let (dir, id) = export(&limits, 40, 52).unwrap();
        let mut artifact = Artifact::open(dir.path(), id).unwrap();
        let digest = Manifest::span_digest(id_bytes(1), 40, 52);
        assert!(validate(&[6; 32], &limits, &digest, &mut artifact).is_err());
        assert!(validate(&[5; 32], &limits, &[0; 32], &mut artifact).is_err());
        // An excerpt of 12 tokens with the compile prefix is still refused: an excerpt holds one window at least.
        let excerpt = Manifest::new(
            [5; 32],
            CYCLES,
            b"short",
            &[1; 12],
            &[1; PREFIX_TOKENS],
            limits.max_pass_inputs,
        );
        let short = publish(dir.path(), &excerpt, |out| out.write_all(&[0; 4]).map_err(io)).unwrap();
        let mut short = Artifact::open(dir.path(), short).unwrap();
        let error = validate(&[5; 32], &limits, blake3::hash(b"short").as_bytes(), &mut short).unwrap_err();
        assert!(error.contains("range"), "{error}");
    }

    #[test]
    fn fp16_refuses_overflow_and_non_finite_values() {
        for value in [f32::MAX, f32::INFINITY, f32::NAN] {
            assert!(pack_global(&mut value.to_le_bytes(), GlobalFormat::F16).is_err());
        }
        assert!(unpack_global(&mut [0, 0x7c, 0, 0], GlobalFormat::F16).is_err());
    }
}

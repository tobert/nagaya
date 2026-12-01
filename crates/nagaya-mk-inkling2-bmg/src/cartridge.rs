//! Local native cartridges for complete Inkling 2 excerpts.

use crate::{
    Inkling2Engine,
    spec::{DEFAULT_CYCLES, DEFAULT_EXTRA_RUNS, KvFormat, WINDOW, parts_with_cache},
};
use nagaya_abi::{
    CoverageSpan, Dtype, Engine, PartKind, PartLimits, Parts, Segment, SegmentInputs, SlotId, Slots, State, WriteResult,
};
use nagaya_family_inkling2::tokenizer::Tokenizer;
use nagaya_store::{
    ContentId,
    cartridge::{Artifact, GlobalFormat, Manifest, publish},
    identity_digest,
};
use std::{io::Read, path::Path};

const PREFIX_TEXT: &str = "Beginning of an independent source file.\n";
const PREFIX_TOKENS: usize = 8;
const CYCLES: u8 = DEFAULT_CYCLES as u8;

fn payload_size(part: &PartLimits, tokens: u64) -> u64 {
    let rows = match part.kind {
        PartKind::Cells => tokens,
        PartKind::Ring => WINDOW as u64,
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
    if end > crate::spec::MAX_SLOT_TOKENS as u64 || end < WINDOW as u64 {
        return Err("native cartridge context is outside the supported position range".into());
    }
    for (part, limits) in layout.iter().enumerate().filter(|(_, limits)| limits.is_row()) {
        let start = if limits.kind == PartKind::Ring {
            end - WINDOW as u64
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
    if manifest.producer != *identity
        || manifest.cycles != CYCLES
        || manifest.block != limits.max_pass_inputs
        || manifest.prefix_tokens != PREFIX_TOKENS as u64
    {
        return Err("cartridge producer or compilation policy is incompatible with this engine".into());
    }
    check_format(limits, manifest.global_format)?;
    let n = manifest.tokens;
    if !(WINDOW as u64..=crate::spec::MAX_SLOT_TOKENS as u64).contains(&n) {
        return Err("cartridge token count is outside the native position range".into());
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
    if prefix_slot == destination_slot || slots.slot_high(destination_slot) != 0 || n < WINDOW as u64 {
        return Err("mount needs a separate empty destination and at least one sliding window of source".into());
    }
    let layout = layout(&limits)?;
    fits(engine, layout, destination_slot, end)?;
    for (part, _) in layout
        .iter()
        .enumerate()
        .filter(|(_, limits)| limits.kind == PartKind::Cells)
    {
        engine.coverage().ok_or("engine has no coverage capability")?.fits(
            &CoverageSpan {
                part,
                start: 0,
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
            let head = if limits.kind == PartKind::Cells {
                prefix * row_bytes
            } else {
                0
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
                        .cells_read(State::Slot(prefix_slot), id, 0, prefix, live)
                        .map_err(|e| format!("read live prefix part {}: {e:?}", limits.name))?;
                }
            }
            let result = match limits.kind {
                PartKind::Cells => parts.cells_write(state, id, 0, end, &data),
                PartKind::Ring => parts.cells_write(state, id, end - WINDOW as u64, WINDOW as u64, &data),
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

    #[test]
    fn fp16_refuses_overflow_and_non_finite_values() {
        for value in [f32::MAX, f32::INFINITY, f32::NAN] {
            assert!(pack_global(&mut value.to_le_bytes(), GlobalFormat::F16).is_err());
        }
        assert!(unpack_global(&mut [0, 0x7c, 0, 0], GlobalFormat::F16).is_err());
    }
}

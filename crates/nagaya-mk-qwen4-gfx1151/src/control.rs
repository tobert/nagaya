//! Pure host control-vector math, tap layout, and launch-cut planning for Qwen4-35B-A3B.
//! Residual row width is 8,192 (4 streams x 2,048), fold width is 2,048, across 40 layers.

#![allow(dead_code)]

use std::ops::Range;

use nagaya_abi::{ControlItem, ControlLimit, ControlOp, Tap};

use crate::spec;

pub const LAYERS: usize = spec::LAYERS as usize;
pub const STREAMS: usize = spec::HC_COUNT as usize;
pub const STREAM_WIDTH: usize = spec::EMBD as usize;
pub const WIDTH: usize = STREAMS * STREAM_WIDTH; // 8,192
pub const FOLD_WIDTH: usize = STREAM_WIDTH; // 2,048
pub const TABLES: u32 = 8;

pub const LIMIT: ControlLimit = ControlLimit {
    tables: TABLES,
    layers: spec::LAYERS,
    width: WIDTH as u32,
};

pub const RESIDUAL_TAP: &str = "residual";
pub const FOLD_TAP: &str = "fold";
pub const RESIDUAL_BYTES: usize = LAYERS * WIDTH * 4;
pub const FOLD_BYTES: usize = FOLD_WIDTH * 4;

const LANES: usize = 8;

fn join(s: [f32; LANES]) -> f32 {
    ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]))
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "a dot product needs rows of one length");
    let mut lanes = [0.0f32; LANES];
    for (j, (x, y)) in a.iter().zip(b).enumerate() {
        let product = x * y;
        lanes[j % LANES] += product;
    }
    join(lanes)
}

pub fn sum_squares(v: &[f32]) -> f32 {
    dot(v, v)
}

pub(crate) fn op_code(op: ControlOp) -> u32 {
    match op {
        ControlOp::Add => 0,
        ControlOp::Ablate => 1,
        ControlOp::Clamp => 2,
    }
}

pub fn apply_row(op: ControlOp, strength: f32, h: &mut [f32], v: &[f32], vv: f32) -> bool {
    assert_eq!(h.len(), WIDTH, "a residual row has {WIDTH} values");
    assert_eq!(v.len(), WIDTH, "a vector of one layer has {WIDTH} values");
    if vv == 0.0 {
        return false;
    }
    let norm = vv.sqrt();
    let along = dot(h, v) / norm;
    let coefficient = match op {
        ControlOp::Add => strength,
        ControlOp::Ablate => (-strength * along) / norm,
        ControlOp::Clamp => (strength - along) / norm,
    };
    for (x, y) in h.iter_mut().zip(v) {
        let product = coefficient * y;
        *x += product;
    }
    true
}

pub(crate) fn list_problem(segment: usize, items: &[ControlItem]) -> Option<String> {
    if let Err(message) = LIMIT.check(items) {
        return Some(format!("segment {segment}: {message}"));
    }
    for (i, item) in items.iter().enumerate() {
        if let Some((layer, _)) = item
            .layers
            .iter()
            .flatten()
            .find(|(layer, _)| *layer as usize >= LAYERS)
        {
            return Some(format!(
                "segment {segment}: control item {i} names layer {layer}, but the engine has {LAYERS} layers, 0 to {}; name a layer below {LAYERS}",
                LAYERS - 1
            ));
        }
    }
    None
}

pub(crate) fn write_problem(index: u32, bytes: &[u8]) -> Option<String> {
    if index >= LIMIT.tables {
        return Some(format!(
            "the control table has {} entries, not entry {index}; write an entry below {}",
            LIMIT.tables, LIMIT.tables
        ));
    }
    if bytes.len() as u64 != LIMIT.entry_bytes() {
        return Some(format!(
            "a vector is {} layers of {} f32 values, {} bytes, not {} bytes; send the whole vector",
            LIMIT.layers,
            LIMIT.width,
            LIMIT.entry_bytes(),
            bytes.len()
        ));
    }
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .position(|b| !f32::from_le_bytes(*b).is_finite())
        .map(|at| {
            format!("value {at} of the vector is not finite; the op needs finite values, so replace it with a number")
        })
}

pub(crate) fn write_sums(index: u32, bytes: &[u8]) -> Result<Vec<f32>, String> {
    if let Some(problem) = write_problem(index, bytes) {
        return Err(problem);
    }
    let values: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Ok(values
        .as_chunks::<WIDTH>()
        .0
        .iter()
        .map(|row| sum_squares(row))
        .collect())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TapSet {
    pub residual: bool,
    pub fold: bool,
}

impl TapSet {
    pub(crate) fn any(self) -> bool {
        self.residual || self.fold
    }
}

pub(crate) fn tap_set(taps: &[Tap]) -> Result<TapSet, String> {
    let mut set = TapSet::default();
    for tap in taps {
        let seen = match tap.name.as_str() {
            RESIDUAL_TAP => &mut set.residual,
            FOLD_TAP => &mut set.fold,
            other => {
                return Err(format!(
                    "the pass names the tap `{other}`, but the engine gives the taps `{RESIDUAL_TAP}` and `{FOLD_TAP}`; name one of them"
                ));
            }
        };
        if *seen {
            return Err(format!(
                "the pass names the tap `{}` twice; name each tap once",
                tap.name
            ));
        }
        *seen = true;
    }
    Ok(set)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TapOutput {
    pub name: &'static str,
    pub segment: usize,
    pub bytes: usize,
}

pub(crate) fn tap_layout(wants: &[bool], taps: TapSet) -> Result<Vec<TapOutput>, String> {
    if !taps.any() {
        return Ok(Vec::new());
    }
    if !wants.iter().any(|want| *want) {
        return Err(
            "the pass names a tap, but no segment asks for a logit row; a tap reads the row of the last token, so ask for that row"
                .to_owned(),
        );
    }
    let rows = || {
        wants
            .iter()
            .enumerate()
            .filter(|(_, want)| **want)
            .map(|(segment, _)| segment)
    };
    let mut outputs = Vec::new();
    if taps.residual {
        outputs.extend(rows().map(|segment| TapOutput {
            name: RESIDUAL_TAP,
            segment,
            bytes: RESIDUAL_BYTES,
        }));
    }
    if taps.fold {
        outputs.extend(rows().map(|segment| TapOutput {
            name: FOLD_TAP,
            segment,
            bytes: FOLD_BYTES,
        }));
    }
    Ok(outputs)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SegmentShape<'a> {
    pub rows: usize,
    pub logit_row: bool,
    pub control: &'a [ControlItem],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReadRow {
    pub segment: usize,
    pub row: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Action {
    pub segment: usize,
    pub rows: Range<usize>,
    pub entry: u32,
    pub op: ControlOp,
    pub strength: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Cut {
    pub layer: usize,
    pub reads: Vec<ReadRow>,
    pub actions: Vec<Action>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CutPlan {
    pub cuts: Vec<Cut>,
    pub fuse_hc_off: bool,
}

fn action_strength(item: &ControlItem, layer: usize) -> Option<f32> {
    let strength = item.strength_at(layer as u32)?;
    if item.op != ControlOp::Clamp && strength == 0.0 {
        return None;
    }
    Some(strength)
}

pub(crate) fn plan_cuts(segments: &[SegmentShape], taps: TapSet) -> Result<CutPlan, String> {
    let mut starts = Vec::with_capacity(segments.len());
    let mut total = 0;
    for (index, segment) in segments.iter().enumerate() {
        assert!(segment.rows > 0, "segment {index} has no rows");
        if let Some(problem) = list_problem(index, segment.control) {
            return Err(problem);
        }
        starts.push(total);
        total += segment.rows;
    }
    let reads: Vec<ReadRow> = if taps.residual {
        segments
            .iter()
            .enumerate()
            .filter(|(_, segment)| segment.logit_row)
            .map(|(index, segment)| ReadRow {
                segment: index,
                row: starts[index] + segment.rows - 1,
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut cuts = Vec::new();
    for layer in 0..LAYERS {
        let mut actions = Vec::new();
        for (index, segment) in segments.iter().enumerate() {
            for item in segment.control {
                if let Some(strength) = action_strength(item, layer) {
                    actions.push(Action {
                        segment: index,
                        rows: starts[index]..starts[index] + segment.rows,
                        entry: item.index,
                        op: item.op,
                        strength,
                    });
                }
            }
        }
        if !reads.is_empty() || !actions.is_empty() {
            cuts.push(Cut {
                layer,
                reads: reads.clone(),
                actions,
            });
        }
    }
    let fuse_hc_off = cuts.iter().any(|cut| !cut.actions.is_empty());
    Ok(CutPlan { cuts, fuse_hc_off })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_control_dimensions_and_arithmetic() {
        assert_eq!(LAYERS, 40);
        assert_eq!(WIDTH, 8_192);
        assert_eq!(FOLD_WIDTH, 2_048);
        assert_eq!(RESIDUAL_BYTES, 40 * 8_192 * 4);
        assert_eq!(FOLD_BYTES, 2_048 * 4);
        assert_eq!(LIMIT.entry_bytes(), (40 * 8_192 * 4) as u64);

        let mut h = vec![1.0f32; WIDTH];
        let v: Vec<f32> = (0..WIDTH).map(|i| ((i % 17) as f32 - 8.0) / 16.0).collect();
        let vv = sum_squares(&v);
        assert!(apply_row(ControlOp::Ablate, 1.0, &mut h, &v, vv));
        assert!(dot(&h, &v).abs() < 1e-3);
        assert!(apply_row(ControlOp::Clamp, 2.5, &mut h, &v, vv));
        let along = dot(&h, &v) / vv.sqrt();
        assert!((along - 2.5).abs() < 1e-3);
    }
}

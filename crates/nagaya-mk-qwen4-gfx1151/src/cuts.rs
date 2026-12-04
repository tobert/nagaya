//! Device control table and cut-pass execution for `residual`/`fold` taps and control vectors.

#![allow(dead_code)]

use std::ffi::c_void;

use nagaya_abi::ControlItem;

use crate::binding::Binding;
use crate::context::Copy as CopyKind;
use crate::control::{
    self, Action, CutPlan, FOLD_WIDTH, LAYERS, LIMIT, SegmentShape, TABLES, TapOutput, TapSet, WIDTH,
};

pub(crate) struct CutDevice<'a> {
    pub binding: &'a Binding,
    pub h: *mut f32,
    pub mixed: *const f32,
}

impl CutDevice<'_> {
    unsafe fn read(&self, from: *const f32, out: &mut [f32]) {
        unsafe {
            (self.binding.rt_memcpy)(
                out.as_mut_ptr().cast(),
                from.cast(),
                std::mem::size_of_val(out) as u64,
                CopyKind::DeviceToHost as u32,
            )
        };
    }
}

pub(crate) struct ControlTable {
    device: *mut f32,
    sums: Vec<Vec<f32>>,
    written: Vec<bool>,
}

impl ControlTable {
    pub(crate) unsafe fn new(binding: &Binding) -> ControlTable {
        let bytes = LIMIT.table_bytes();
        let device = unsafe { (binding.rt_malloc)(bytes) } as *mut f32;
        assert!(!device.is_null(), "qwen4_rt_malloc({bytes}) gave no control table");
        unsafe { (binding.rt_memset)(device.cast(), 0, bytes) };
        ControlTable {
            device,
            sums: vec![vec![0.0; LAYERS]; TABLES as usize],
            written: vec![false; TABLES as usize],
        }
    }

    fn entry(&self, index: u32) -> *mut f32 {
        assert!(index < TABLES, "control table has {TABLES} entries, not {index}");
        self.device.wrapping_add(index as usize * LAYERS * WIDTH)
    }

    pub(crate) unsafe fn write(&mut self, binding: &Binding, index: u32, bytes: &[u8]) -> Result<(), String> {
        let sums = control::write_sums(index, bytes)?;
        unsafe {
            (binding.rt_memcpy)(
                self.entry(index).cast::<c_void>(),
                bytes.as_ptr().cast(),
                bytes.len() as u64,
                CopyKind::HostToDevice as u32,
            )
        };
        self.sums[index as usize] = sums;
        self.written[index as usize] = true;
        Ok(())
    }

    fn layer(&self, entry: u32, layer: usize) -> *const f32 {
        assert!(layer < LAYERS, "model has {LAYERS} layers, not {layer}");
        self.entry(entry).wrapping_add(layer * WIDTH)
    }

    pub(crate) fn unwritten(&self, lists: &[&[ControlItem]]) -> Option<String> {
        for (segment, items) in lists.iter().enumerate() {
            for (i, item) in items.iter().enumerate() {
                if item.index >= TABLES {
                    continue;
                }
                if !self.written[item.index as usize] {
                    return Some(format!(
                        "segment {segment}: control item {i} names table entry {}, but no control_write filled it; write the vector first",
                        item.index
                    ));
                }
            }
        }
        None
    }

    pub(crate) fn sum_squares(&self, entry: u32, layer: usize) -> f32 {
        self.sums[entry as usize][layer]
    }
}

pub(crate) struct Cuts {
    plan: CutPlan,
    taps: TapSet,
    layout: Vec<TapOutput>,
    fold_rows: Vec<usize>,
    next: usize,
    residual: Vec<Vec<f32>>,
    fold: Vec<Vec<f32>>,
}

impl Cuts {
    pub(crate) fn new(shapes: &[SegmentShape], taps: TapSet) -> Result<Cuts, String> {
        let wants: Vec<bool> = shapes.iter().map(|shape| shape.logit_row).collect();
        let layout = control::tap_layout(&wants, taps)?;
        let plan = control::plan_cuts(shapes, taps)?;
        let mut start = 0;
        let mut fold_rows = Vec::new();
        for shape in shapes {
            if shape.logit_row {
                fold_rows.push(start + shape.rows - 1);
            }
            start += shape.rows;
        }
        let reads = if taps.residual { fold_rows.len() } else { 0 };
        Ok(Cuts {
            plan,
            taps,
            layout,
            residual: vec![vec![0.0; LAYERS * WIDTH]; reads],
            fold: vec![vec![0.0; FOLD_WIDTH]; if taps.fold { fold_rows.len() } else { 0 }],
            fold_rows,
            next: 0,
        })
    }

    pub(crate) fn layers(&self) -> Vec<usize> {
        self.plan.cuts.iter().map(|cut| cut.layer).collect()
    }

    pub(crate) fn fuse_hc_off(&self) -> bool {
        self.plan.fuse_hc_off
    }

    pub(crate) unsafe fn at_cut(
        &mut self,
        device: &CutDevice,
        table: Option<&ControlTable>,
        layer: usize,
    ) -> Result<(), String> {
        let Some(cut) = self.plan.cuts.get(self.next) else {
            return Err(format!("the plan has no cut after layer {layer}"));
        };
        if cut.layer != layer {
            return Err(format!(
                "the plan cuts after layer {}, but the pass stopped after layer {layer}",
                cut.layer
            ));
        }
        self.next += 1;
        let mut done = 0;
        while done < cut.actions.len() {
            let segment = cut.actions[done].segment;
            let mut end = done;
            while end < cut.actions.len() && cut.actions[end].segment == segment {
                end += 1;
            }
            let Some(table) = table else {
                return Err("the pass has control items, but the engine has no control table".to_owned());
            };
            unsafe { apply_segment(device, table, layer, &cut.actions[done..end]) };
            done = end;
        }
        for (k, read) in cut.reads.iter().enumerate() {
            let row = &mut self.residual[k][layer * WIDTH..(layer + 1) * WIDTH];
            unsafe { device.read(device.h.wrapping_add(read.row * WIDTH), row) };
        }
        Ok(())
    }

    pub(crate) unsafe fn finish(&mut self, device: &CutDevice) -> Result<(), String> {
        if self.next != self.plan.cuts.len() {
            return Err(format!(
                "the pass ran {} of its {} cuts",
                self.next,
                self.plan.cuts.len()
            ));
        }
        if self.taps.fold {
            for (k, row) in self.fold_rows.iter().enumerate() {
                unsafe { device.read(device.mixed.wrapping_add(row * FOLD_WIDTH), &mut self.fold[k]) };
            }
        }
        Ok(())
    }

    pub(crate) fn into_outputs(self) -> Result<Vec<(&'static str, Vec<u8>)>, String> {
        let rows = self.residual.into_iter().chain(self.fold);
        let mut outputs = Vec::with_capacity(self.layout.len());
        for (want, values) in self.layout.iter().zip(rows) {
            let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
            if bytes.len() != want.bytes {
                return Err(format!(
                    "the tap `{}` of segment {} holds {} bytes, but the layout says {}",
                    want.name,
                    want.segment,
                    bytes.len(),
                    want.bytes
                ));
            }
            outputs.push((want.name, bytes));
        }
        Ok(outputs)
    }
}

unsafe fn apply_segment(device: &CutDevice, table: &ControlTable, layer: usize, actions: &[Action]) {
    let rows = actions[0].rows.clone();
    assert!(
        actions.iter().all(|action| action.rows == rows),
        "the actions of one segment share its rows"
    );
    for action in actions {
        let sum_squares = table.sum_squares(action.entry, layer);
        if sum_squares == 0.0 {
            continue;
        }
        unsafe {
            (device.binding.control_apply)(
                device.h.wrapping_add(rows.start * WIDTH),
                rows.len() as u32,
                table.layer(action.entry, layer),
                sum_squares,
                control::op_code(action.op),
                action.strength,
            )
        };
    }
}

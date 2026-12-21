//! GPU gate of the checks of `OP_OUT_MIX`: a task that the op cannot run traps, and a
//! good task runs. The task has real buffers of zeros, so a check that is missing lets the launch succeed, and the test
//! shows it. The model is not needed.
//!
//! A trap breaks the CUDA context of its process. The test runs each task in a child process: it starts its own
//! executable again, with the variant in `NAGAYA_OUT_MIX_VARIANT`. The child leaves at once, with no teardown.
//!
//! `NAGAYA_TEST_CARDS=<pci address> cargo test -p nagaya-mk-inkling2-sm121 --features cuda --test cuda_out_mix_traps
//!  -- --test-threads=1`

#![cfg(feature = "cuda")]

mod common;

use std::process::Command;
use std::time::{Duration, Instant};

use common::gpu::{CONV_BYTES, RowSlot, open, upload_row_table};
use nagaya_mk_cuda::outmix::{self, OutMixBuffers, OutMixShape, OutMixTable, out_floats, scratch_floats};
use nagaya_mk_cuda::protocol::{FLAG_ACCUMULATE, FLAG_ROWS, FLAG_SOFTCAP_30, MkTaskTable, OUT_MIX_TABLE_STATE};
use nagaya_mk_cuda::ring::{Ring, Task};

const VARIABLE: &str = "NAGAYA_OUT_MIX_VARIANT";
const TEST: &str = "a_task_that_the_op_cannot_run_traps_and_a_good_task_runs";

/// The variants: a name, and what it is expected to do.
const VARIANTS: [(&str, bool); 35] = [
    ("none", true),
    ("scratch", false),
    ("rows", false),
    ("depth_low", false),
    ("depth_high", false),
    ("accumulate_no_x", false),
    ("x_no_accumulate", false),
    ("flag", false),
    ("r_slot", false),
    ("no_query", false),
    ("no_norm_weight", false),
    ("align", false),
    ("serial_finisher", true),
    ("items_short", false),
    ("items_long", false),
    ("split", true),
    ("split_items", false),
    ("split_b", false),
    ("split_a", false),
    ("split_item_bytes", false),
    // The rows form (`FLAG_ROWS`): a good table runs, and each bad table traps. `rows_block` runs the good task in the block
    // cubin, which must trap on the flag, and `block_plain` runs the task with no flag there, which must run.
    ("rows_ok", true),
    ("rows_none", false),
    ("rows_count_zero", false),
    ("rows_count_other", false),
    ("rows_count_nine", false),
    ("rows_table_align", false),
    ("rows_conv_align", false),
    ("rows_block", false),
    ("block_plain", true),
    // Two rows on one conv buffer race; a conv buffer of 0; more than 8 rows in the task; the split form with the flag.
    ("rows_shared_conv", false),
    ("rows_conv_zero", false),
    ("rows_positions_zero", false),
    ("rows_positions_align", false),
    ("rows_over", false),
    ("rows_split", false),
];

/// The child: launch one task, and exit with 0 when the launch did what the variant expects.
fn child(variant: &str) {
    let expect_ok = VARIANTS.iter().find(|(n, _)| *n == variant).expect("a known variant").1;
    let dev = open();
    let rows_variant = variant.starts_with("rows_");
    let rows = if rows_variant { 2 } else { 16 };
    let zeros = |bytes: usize| {
        let p = dev.alloc_device(bytes).unwrap();
        dev.memset_zero(p, bytes).unwrap();
        p
    };
    let packed = zeros(outmix::shape().packed_bytes());
    let attn = zeros(rows * 3072 * 4);
    let r = zeros(rows * 2304 * 4);
    let x = zeros(rows * 2304 * 4);
    let ring = Ring::new(&dev, scratch_floats(rows), false).unwrap();
    ring.zero_device().unwrap();
    let plane = zeros(rows * 2304 * 4);
    let plane_rf = zeros(rows * 4);
    let r_rf = zeros(rows * 4);
    let mut table = OutMixTable {
        planes: vec![(plane, plane_rf)],
        r,
        r_rf,
        conv_weight: zeros(2304 * 4 * 2),
        conv_state: zeros(16 * 2304 * 4),
        norm_weight: zeros(2304 * 4),
        out: zeros(out_floats(rows) * 4),
        query: zeros(2304 * 4),
    };
    let mut shape = OutMixShape::new(rows, 2, false, true).unwrap();
    if variant.starts_with("split") || variant == "rows_split" {
        shape = shape.with_split(true);
    }
    let mut x_ptr = 0;
    match variant {
        "accumulate_no_x" => shape.accumulate = true,
        "x_no_accumulate" => x_ptr = x,
        "no_query" => table.query = 0,
        "no_norm_weight" => table.norm_weight = 0,
        _ => {}
    }
    let attn_ptr = attn;
    let mut built: MkTaskTable = table.table().unwrap();
    if variant == "r_slot" {
        built.ptr[1] = plane;
    }
    // The rows form: the slot of the state holds a table of 2 rows (a bad variant breaks it), and the live count may be changed.
    if rows_variant && variant != "rows_none" {
        let slot = |conv: u64| RowSlot {
            conv,
            k_plane: 0,
            v_plane: 0,
            plane_rows: 0,
        };
        let conv = zeros(CONV_BYTES);
        let (first, second) = match variant {
            "rows_conv_align" => (conv + 4, zeros(CONV_BYTES)),
            "rows_shared_conv" => (conv, conv),
            "rows_conv_zero" => (conv, 0),
            _ => (conv, zeros(CONV_BYTES)),
        };
        let (row_table, positions) = upload_row_table(&dev, &[0, 0], &[slot(first), slot(second)]);
        // The address of the positions is the first word of the header: each row reads its position for the conv ring.
        let bad_positions = match variant {
            "rows_positions_zero" => Some(0u64),
            "rows_positions_align" => Some(positions + 2),
            _ => None,
        };
        if let Some(bad) = bad_positions {
            unsafe { dev.copy_htod(row_table, (&raw const bad).cast(), 8) }.unwrap();
        }
        let count = match variant {
            "rows_count_zero" => Some(0u32),
            "rows_count_other" => Some(1),
            "rows_count_nine" | "rows_over" => Some(9),
            _ => None,
        };
        if let Some(count) = count {
            unsafe { dev.copy_htod(row_table + 8, (&raw const count).cast(), 4) }.unwrap();
        }
        built.ptr[OUT_MIX_TABLE_STATE] = if variant == "rows_table_align" {
            row_table + 8
        } else {
            row_table
        };
    } else if variant == "rows_none" {
        built.ptr[OUT_MIX_TABLE_STATE] = 0;
    }
    let table_ptr = dev.alloc_device(std::mem::size_of::<MkTaskTable>()).unwrap();
    unsafe { dev.copy_htod(table_ptr, (&raw const built).cast(), std::mem::size_of::<MkTaskTable>()) }.unwrap();
    // `descriptor` refuses a bad pair of `accumulate` and `x`, so the variants that need one build it by hand.
    let buffers = OutMixBuffers {
        attn: attn_ptr,
        packed,
        r,
        x: if shape.accumulate { x } else { x_ptr },
        scratch: ring.scratch(),
        table: table_ptr,
    };
    let mut desc = if variant == "accumulate_no_x" || variant == "x_no_accumulate" {
        let mut good = OutMixShape::new(rows, 2, false, true)
            .unwrap()
            .descriptor(&OutMixBuffers { x: 0, ..buffers })
            .unwrap();
        if variant == "accumulate_no_x" {
            good.flags |= FLAG_ACCUMULATE;
        } else {
            good.e = x;
        }
        good
    } else {
        shape.descriptor(&buffers).unwrap()
    };
    match variant {
        "scratch" => desc.scale_bytes -= 1,
        "rows" => desc.rows = 513,
        // 16 rows spread the finisher over 8 items after the 576 of the matmul: only 576 and 584 are tasks.
        "serial_finisher" => desc.items = 576,
        "items_short" => desc.items = 583,
        "items_long" => desc.items = 585,
        // The split form of 16 rows has 144 + 8 items, the raw sums at `f`'s raw offset, and no weight.
        "split_items" => desc.items += 1,
        "split_b" => desc.b = 16,
        "split_a" => desc.a += 16,
        "split_item_bytes" => desc.item_bytes = 16 * 768 * 2,
        "depth_low" => desc.layer = 1,
        "depth_high" => desc.layer = 6,
        "flag" => desc.flags |= FLAG_SOFTCAP_30,
        // `descriptor` has no check of the address, so the kernel check is the one that the variant tests.
        "align" => desc.a += 4,
        _ => {}
    }
    if variant == "rows_over" {
        desc.rows = 9;
    }
    if rows_variant {
        desc.flags |= FLAG_ROWS;
    }
    let mut ring = ring;
    ring.set(&[Task::with_items(desc)]);
    let result = if variant == "rows_block" || variant == "block_plain" {
        unsafe { ring.run_block_grid(dev.sm_count(), dev.max_block_dynamic_shared_bytes().unwrap()) }
    } else {
        unsafe { ring.run() }
    };
    match (result, expect_ok) {
        (Ok(()), true) => eprintln!("cuda_out_mix_traps: variant {variant} ran with no error"),
        (Err(error), false) => eprintln!("cuda_out_mix_traps: variant {variant} trapped: {error}"),
        (Ok(()), false) => {
            eprintln!("cuda_out_mix_traps: variant {variant} ran with no error, but it must trap");
            std::process::exit(3);
        }
        (Err(error), true) => {
            eprintln!("cuda_out_mix_traps: variant {variant} must run, and it failed: {error}");
            std::process::exit(4);
        }
    }
    std::process::exit(0);
}

#[test]
fn a_task_that_the_op_cannot_run_traps_and_a_good_task_runs() {
    if let Ok(value) = std::env::var(VARIABLE) {
        child(&value);
    }
    let me = std::env::current_exe().expect("the path of the test executable");
    for (name, _) in VARIANTS {
        let mut process = Command::new(&me)
            .args(["--exact", TEST, "--nocapture", "--test-threads=1"])
            .env(VARIABLE, name)
            .spawn()
            .expect("start the child");
        let start = Instant::now();
        let status = loop {
            if let Some(status) = process.try_wait().expect("wait for the child") {
                break status;
            }
            if start.elapsed() > Duration::from_secs(60) {
                let _ = process.kill();
                panic!("variant {name}: the child did not end in 60 s; the launch hangs");
            }
            std::thread::sleep(Duration::from_millis(50));
        };
        assert!(status.success(), "variant {name}: the child ended with {status}");
    }
}

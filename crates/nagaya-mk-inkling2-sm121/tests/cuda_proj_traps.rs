//! GPU gate of the checks of `OP_PROJ`: a task that the op cannot run traps, and a
//! good task runs. The task has real buffers of zeros, so a check that is missing lets the launch succeed, and the test
//! shows it. The model is not needed.
//!
//! A trap breaks the CUDA context of its process. The test runs each task in a child process: it starts its own
//! executable again, with the variant in `NAGAYA_PROJ_VARIANT`. The child leaves at once, with no teardown.
//!
//! `NAGAYA_TEST_CARDS=<pci address> cargo test -p nagaya-mk-inkling2-sm121 --features cuda --test cuda_proj_traps
//!  -- --test-threads=1`

#![cfg(feature = "cuda")]

mod common;

use std::process::Command;
use std::time::{Duration, Instant};

use common::gpu::{CONV_BYTES, RowSlot, open, upload_row_table};
use nagaya_mk_cuda::attn::CacheFormat;
use nagaya_mk_cuda::proj::ProjLayout;
use nagaya_mk_cuda::protocol::{
    FLAG_ACCUMULATE, FLAG_FULL_LAYER, FLAG_NORM, FLAG_ROWS, MkTaskTable, PROJ_TABLE_K_CONV, PROJ_TABLE_K_OUT,
    PROJ_TABLE_K_STATE, PROJ_TABLE_NORM_K, PROJ_TABLE_NORM_Q, PROJ_TABLE_NORM_V, PROJ_TABLE_Q_SCALE,
    PROJ_TABLE_REL_SCALE, PROJ_TABLE_RF_K, PROJ_TABLE_RF_V, PROJ_TABLE_ROWS, PROJ_TABLE_V_CONV, PROJ_TABLE_V_OUT,
    PROJ_TABLE_V_STATE, PROJ_TABLE_X_K, PROJ_TABLE_X_V,
};
use nagaya_mk_cuda::ring::{Ring, Task};

const VARIABLE: &str = "NAGAYA_PROJ_VARIANT";
const TEST: &str = "a_task_that_the_op_cannot_run_traps_and_a_good_task_runs";

/// The variants: a name, and what it is expected to do.
const VARIANTS: [(&str, bool); 35] = [
    ("none", true),
    ("scratch", false),
    ("rows", false),
    ("slot", false),
    ("align", false),
    ("flag", false),
    ("full", false),
    ("no_norm", false),
    ("items", false),
    ("plane_zero", false),
    ("plane_odd", false),
    ("plane_align", false),
    // The rows form (`FLAG_ROWS`): a good table runs, and each bad table or task traps. `rows_block` runs the good task in the
    // block cubin, which must trap on the flag, and `block_plain` runs the task with no flag there, which must run.
    ("rows_ok", true),
    ("rows_none", false),
    ("rows_count_zero", false),
    ("rows_count_other", false),
    ("rows_count_nine", false),
    ("rows_table_align", false),
    ("rows_conv_align", false),
    ("rows_pos0", false),
    ("rows_plane_odd", false),
    ("rows_block", false),
    ("block_plain", true),
    // Two rows on one conv buffer or one plane race. A pointer of an entry is 0 or off 16 bytes. The positions are 0 or off 4.
    ("rows_shared_conv", false),
    ("rows_shared_plane", false),
    ("rows_k_zero", false),
    ("rows_k_align", false),
    ("rows_v_zero", false),
    ("rows_v_align", false),
    ("rows_conv_zero", false),
    ("rows_positions_zero", false),
    ("rows_positions_align", false),
    // A full layer runs a position inside its plane and traps on a position at or past the end of it. A sliding layer is a ring.
    ("rows_full_ok", true),
    ("rows_full_position", false),
    ("rows_sliding_far_ok", true),
];

/// Write `count` as the live count of rows in the table of rows that `table` points to.
fn rows_table_count(dev: &nagaya_mk_cuda::driver::CudaDevice, table: &MkTaskTable, count: u32) {
    let at = table.ptr[PROJ_TABLE_ROWS] + 8;
    unsafe { dev.copy_htod(at, (&raw const count).cast(), 4) }.unwrap();
}

/// The child: launch one task, and exit with 0 when the launch did what the variant expects.
fn child(variant: &str) {
    let expect_ok = VARIANTS.iter().find(|(n, _)| *n == variant).expect("a known variant").1;
    let dev = open();
    let layout = ProjLayout {
        full: variant.starts_with("rows_full"),
    };
    let rows = 16;
    let zeros = |bytes: usize| {
        let p = dev.alloc_device(bytes).unwrap();
        dev.memset_zero(p, bytes).unwrap();
        p
    };
    let packed = zeros(layout.shape().packed_bytes());
    let x = zeros(rows * 2304 * 4);
    let rf = zeros(rows * 4);
    let out = zeros(ProjLayout::output_floats(rows) * 4);
    let ring = Ring::new(&dev, layout.scratch_floats(rows), false).unwrap();
    ring.zero_device().unwrap();
    let norm = zeros(2304 * 2);
    let scale = zeros(24 * 128 * 2);
    let conv = zeros(1024 * 4 * 2);
    // The conv rings of the key and the value: 16 rows (`CONV_RING`).
    let state = zeros(16 * 1024 * 4);
    // Two planes of 64 rows for 8 heads, f32.
    let slot = zeros(8 * 64 * 512);
    let mut table = MkTaskTable::default();
    for (slot_index, p) in [
        (PROJ_TABLE_NORM_Q, norm),
        (PROJ_TABLE_NORM_K, norm),
        (PROJ_TABLE_NORM_V, norm),
        (PROJ_TABLE_X_K, x),
        (PROJ_TABLE_X_V, x),
        (PROJ_TABLE_RF_K, rf),
        (PROJ_TABLE_RF_V, rf),
        (PROJ_TABLE_Q_SCALE, scale),
        (PROJ_TABLE_REL_SCALE, scale),
        (PROJ_TABLE_K_CONV, conv),
        (PROJ_TABLE_V_CONV, conv),
        (PROJ_TABLE_K_STATE, state),
        (PROJ_TABLE_V_STATE, state),
        (PROJ_TABLE_K_OUT, slot),
        (PROJ_TABLE_V_OUT, slot),
    ] {
        table.ptr[slot_index] = p;
    }
    match variant {
        "slot" => table.ptr[PROJ_TABLE_V_STATE] = 0,
        "align" => table.ptr[PROJ_TABLE_X_K] += 4,
        "plane_align" => table.ptr[PROJ_TABLE_K_OUT] += 4,
        _ => {}
    }
    let rows_variant = variant.starts_with("rows_");
    // The rows form: 2 rows on slots of 64 rows (the last variant has 9 rows), in a table of rows.
    let row_count = if variant == "rows_count_nine" { 9 } else { 2 };
    if rows_variant && variant != "rows_none" {
        let plane = || zeros(8 * 64 * 512);
        let mut slots = [
            RowSlot {
                conv: zeros(CONV_BYTES),
                k_plane: plane(),
                v_plane: plane(),
                plane_rows: if variant == "rows_plane_odd" { 96 } else { 64 },
            },
            RowSlot {
                conv: zeros(CONV_BYTES),
                k_plane: plane(),
                v_plane: plane(),
                plane_rows: 64,
            },
        ];
        match variant {
            "rows_conv_align" => slots[0].conv += 4,
            "rows_shared_conv" => slots[1].conv = slots[0].conv,
            "rows_shared_plane" => slots[1].k_plane = slots[0].k_plane,
            "rows_k_zero" => slots[1].k_plane = 0,
            "rows_k_align" => slots[1].k_plane += 8,
            "rows_v_zero" => slots[1].v_plane = 0,
            "rows_v_align" => slots[1].v_plane += 8,
            "rows_conv_zero" => slots[1].conv = 0,
            _ => {}
        }
        let positions: [u32; 2] = match variant {
            "rows_full_position" => [64, 1],
            "rows_sliding_far_ok" => [1000, 1],
            _ => [0, 1],
        };
        let (row_table, positions_ptr) = upload_row_table(&dev, &positions, &slots);
        match variant {
            "rows_positions_zero" => {
                let none = 0u64;
                unsafe { dev.copy_htod(row_table, (&raw const none).cast(), 8) }.unwrap();
            }
            "rows_positions_align" => {
                let bad = positions_ptr + 2;
                unsafe { dev.copy_htod(row_table, (&raw const bad).cast(), 8) }.unwrap();
            }
            _ => {}
        }
        let row_table = if variant == "rows_table_align" {
            row_table + 8
        } else {
            row_table
        };
        table.ptr[PROJ_TABLE_ROWS] = row_table;
    }
    let table_ptr = dev.alloc_device(std::mem::size_of::<MkTaskTable>()).unwrap();
    unsafe { dev.copy_htod(table_ptr, (&raw const table).cast(), std::mem::size_of::<MkTaskTable>()) }.unwrap();
    let rows = if rows_variant { row_count } else { rows };
    let mut desc = layout
        .descriptor(
            rows,
            0,
            64,
            CacheFormat::F32,
            x,
            packed,
            out,
            table_ptr,
            rf,
            ring.scratch(),
        )
        .unwrap();
    match variant {
        "scratch" => desc.scale_bytes -= 1,
        "rows" => desc.rows = 513,
        "flag" => desc.flags |= FLAG_ACCUMULATE,
        "full" => desc.flags |= FLAG_FULL_LAYER,
        "no_norm" => desc.flags &= !FLAG_NORM,
        "items" => desc.items -= 3,
        "plane_zero" => desc.layer = 0,
        "plane_odd" => desc.layer = 96,
        _ => {}
    }
    if rows_variant {
        desc.flags |= FLAG_ROWS;
    }
    match variant {
        // The table says 0 rows, or another count than the task, and a live count of 9 is over the most.
        "rows_count_zero" => rows_table_count(&dev, &table, 0),
        "rows_count_other" => rows_table_count(&dev, &table, 1),
        "rows_pos0" => desc.pos0 = 1,
        _ => {}
    }
    let mut ring = ring;
    ring.set(&[Task::with_items(desc)]);
    let result = if variant == "rows_block" || variant == "block_plain" {
        unsafe { ring.run_block_grid(dev.sm_count(), dev.max_block_dynamic_shared_bytes().unwrap()) }
    } else {
        unsafe { ring.run() }
    };
    match (result, expect_ok) {
        (Ok(()), true) => eprintln!("cuda_proj_traps: variant {variant} ran with no error"),
        (Err(error), false) => eprintln!("cuda_proj_traps: variant {variant} trapped: {error}"),
        (Ok(()), false) => {
            eprintln!("cuda_proj_traps: variant {variant} ran with no error, but it must trap");
            std::process::exit(3);
        }
        (Err(error), true) => {
            eprintln!("cuda_proj_traps: variant {variant} must run, and it failed: {error}");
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

//! GPU gate of the checks of the rows form (`FLAG_ROWS`) of the down op: a bad table of rows or a bad task traps, a good
//! task runs, and the block cubin traps on the flag. The task has real buffers of zeros and an empty pair list, so a check
//! that is missing lets the launch succeed, and the test shows it. The model is not needed.
//!
//! A trap breaks the CUDA context of its process. The test runs each task in a child process: it starts its own
//! executable again, with the variant in `NAGAYA_DOWN_VARIANT`. The child leaves at once, with no teardown.
//!
//! `NAGAYA_TEST_CARDS=<pci address> cargo test -p nagaya-mk-inkling2-sm121 --features cuda --test cuda_down_traps
//!  -- --test-threads=1`

#![cfg(feature = "cuda")]

mod common;

use std::process::Command;
use std::time::{Duration, Instant};

use common::gpu::{CONV_BYTES, RowSlot, open, upload_row_table};
use nagaya_mk_cuda::experts::{
    EXPERT_TABLE_CONV_STATE, EXPERT_TABLE_CONV_WEIGHT, EXPERT_TABLE_OUT, EXPERT_TABLE_OUT_RF, EXPERT_TABLE_QACT,
    EXPERT_TABLE_RESIDUAL,
};
use nagaya_mk_cuda::protocol::{
    FLAG_DOWN, FLAG_PAIRS, FLAG_ROWS, FLAG_UP, MkTaskDescriptor, MkTaskTable, OP_EXPERT_NVFP4,
};
use nagaya_mk_cuda::ring::{Ring, Task};

const VARIABLE: &str = "NAGAYA_DOWN_VARIANT";
const TEST: &str = "a_task_that_the_rows_form_cannot_run_traps_and_a_good_task_runs";

/// The variants: a name, and whether the launch must run.
const VARIANTS: [(&str, bool); 16] = [
    // The plain form runs in the first kernel and in the block kernel.
    ("plain", true),
    ("block_plain", true),
    // The rows form: a good table of 2 tokens runs, and each bad table or task traps.
    ("rows_ok", true),
    ("rows_none", false),
    ("rows_count_zero", false),
    ("rows_count_other", false),
    ("rows_count_nine", false),
    ("rows_table_align", false),
    ("rows_conv_align", false),
    ("rows_up", false),
    ("rows_block", false),
    // Two tokens on one conv buffer race; a conv buffer of 0; more than 8 tokens.
    ("rows_shared_conv", false),
    ("rows_conv_zero", false),
    ("rows_positions_zero", false),
    ("rows_positions_align", false),
    ("rows_over", false),
];

/// The child: launch one task, and exit with 0 when the launch did what the variant expects.
fn child(variant: &str) {
    let expect_ok = VARIANTS.iter().find(|(n, _)| *n == variant).expect("a known variant").1;
    let dev = open();
    let zeros = |bytes: usize| {
        let p = dev.alloc_device(bytes).unwrap();
        dev.memset_zero(p, bytes).unwrap();
        p
    };
    let rows_variant = variant.starts_with("rows_");
    let tokens: u32 = match variant {
        "rows_over" => 9,
        _ if rows_variant => 2,
        _ => 1,
    };
    let tiles = 36u32;
    let tpi = 6u32;
    let bound = 8usize;
    // A pair list of zeros has no live pair, so no item reads the weights or the rows.
    let pairs = zeros(4096);
    let mut table = MkTaskTable::default();
    for slot in [
        EXPERT_TABLE_QACT,
        EXPERT_TABLE_RESIDUAL,
        EXPERT_TABLE_CONV_WEIGHT,
        EXPERT_TABLE_CONV_STATE,
        EXPERT_TABLE_OUT,
        EXPERT_TABLE_OUT_RF,
    ] {
        table.ptr[slot] = zeros(4096);
    }
    if rows_variant {
        // The slot of the state holds a table of 2 rows. A bad variant breaks it.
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
        table.ptr[EXPERT_TABLE_CONV_STATE] = match variant {
            "rows_table_align" => row_table + 8,
            "rows_none" => 0,
            _ => row_table,
        };
    }
    let table_ptr = dev.alloc_device(std::mem::size_of::<MkTaskTable>()).unwrap();
    unsafe { dev.copy_htod(table_ptr, (&raw const table).cast(), std::mem::size_of::<MkTaskTable>()) }.unwrap();
    let mut ring = Ring::new(&dev, 4096, false).unwrap();
    ring.zero_device().unwrap();
    let mut flags = FLAG_PAIRS | FLAG_DOWN;
    if rows_variant {
        flags |= FLAG_ROWS;
    }
    if variant == "rows_up" {
        flags = FLAG_PAIRS | FLAG_UP | FLAG_ROWS;
    }
    let desc = MkTaskDescriptor {
        opcode: OP_EXPERT_NVFP4,
        flags,
        items: (bound as u32 * tiles / tpi).max(1),
        rows: if variant == "rows_up" { 16 } else { 8 * tokens },
        a: zeros(4096),
        b: zeros(4096),
        c: zeros(4096),
        d: table_ptr,
        e: pairs,
        f: ring.scratch(),
        n: 2304,
        k: if variant == "rows_up" { 2304 } else { 1152 },
        kt: tokens,
        group_items: if variant == "rows_up" { tiles / tpi } else { 0 },
        pos0: tpi,
        p0: 1.0,
        p1: 1.0,
        ..Default::default()
    };
    ring.set(&[Task::with_items(desc)]);
    let result = if variant == "rows_block" || variant == "block_plain" {
        unsafe { ring.run_block_grid(dev.sm_count(), dev.max_block_dynamic_shared_bytes().unwrap()) }
    } else {
        unsafe { ring.run() }
    };
    match (result, expect_ok) {
        (Ok(()), true) => eprintln!("cuda_down_traps: variant {variant} ran with no error"),
        (Err(error), false) => eprintln!("cuda_down_traps: variant {variant} trapped: {error}"),
        (Ok(()), false) => {
            eprintln!("cuda_down_traps: variant {variant} ran with no error, but it must trap");
            std::process::exit(3);
        }
        (Err(error), true) => {
            eprintln!("cuda_down_traps: variant {variant} must run, and it failed: {error}");
            std::process::exit(4);
        }
    }
    std::process::exit(0);
}

#[test]
fn a_task_that_the_rows_form_cannot_run_traps_and_a_good_task_runs() {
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

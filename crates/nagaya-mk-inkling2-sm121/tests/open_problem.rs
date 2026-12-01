//! The memory rule of `open_problem` (spec 3.3b): the planned device bytes against the free bytes of the GPU and the
//! bytes that the unload of a swap frees, with the floor of 2 GiB of the engine's memory rule. It needs no GPU.

use nagaya_mk_cuda::attn::CacheFormat;
use nagaya_mk_cuda::memory::{Available, Count};
use nagaya_mk_inkling2_sm121::describe::{open_memory_message, open_memory_problem};
use nagaya_mk_inkling2_sm121::drafter::memory::DrafterBytes;
use nagaya_mk_inkling2_sm121::health::MIN_FREE_AFTER_BYTES;

const GIB: u64 = 1 << 30;
const HOST: Count = Count::MemAvailable;

#[test]
fn an_open_fits_when_the_free_bytes_hold_the_plan_and_the_floor() {
    let planned = 20 * GIB;
    let total = 121 * GIB;
    assert_eq!(
        open_memory_problem(planned, planned + MIN_FREE_AFTER_BYTES, total, 0, HOST, None),
        None
    );
    assert!(open_memory_problem(planned, planned + MIN_FREE_AFTER_BYTES - 1, total, 0, HOST, None).is_some());
}

#[test]
fn the_freed_bytes_count_as_free() {
    let planned = 20 * GIB;
    let total = 121 * GIB;
    let free = 5 * GIB;
    assert!(open_memory_problem(planned, free, total, 0, HOST, None).is_some());
    let need = planned + MIN_FREE_AFTER_BYTES - free;
    assert_eq!(open_memory_problem(planned, free, total, need, HOST, None), None);
    assert!(open_memory_problem(planned, free, total, need - 1, HOST, None).is_some());
}

#[test]
fn a_huge_count_of_freed_bytes_does_not_wrap() {
    assert_eq!(
        open_memory_problem(40 * GIB, 30 * GIB, 121 * GIB, u64::MAX, HOST, None),
        None
    );
    assert!(open_memory_problem(u64::MAX, 30 * GIB, 121 * GIB, 0, HOST, None).is_some());
}

#[test]
fn the_message_names_each_number_and_what_to_do() {
    let message = open_memory_problem(
        20_000_000_000,
        7_000_000_000,
        121_000_000_000,
        3_000_000_000,
        HOST,
        None,
    )
    .unwrap();
    for number in [
        "20000000000",
        "7000000000",
        "121000000000",
        "3000000000",
        &MIN_FREE_AFTER_BYTES.to_string(),
    ] {
        assert!(message.contains(number), "{number} is not in: {message}");
    }
    assert!(message.contains("MemAvailable of the host"), "{message}");
    let gpu = open_memory_problem(1, 0, 2, 0, Count::GpuFree, None).unwrap();
    assert!(gpu.contains("free bytes of the GPU"), "{gpu}");
    assert!(message.contains("`slots`") && message.contains("`unload`"), "{message}");
}

/// A machine that cannot hold the drafter refuses the open (DFlash2 design 6.4): the message names the bytes that are
/// short, the drafter's share of the plan by part, and that removing `drafter` frees it. With no drafter it names none.
#[test]
fn a_refusal_names_the_bytes_short_and_the_drafters_share() {
    let drafter = DrafterBytes::of(4, 512);
    let planned = 28_000_000_000 + drafter.total();
    let free = 28_000_000_000 + MIN_FREE_AFTER_BYTES;
    // The trunk alone would fit; the drafter does not.
    assert_eq!(
        open_memory_problem(planned - drafter.total(), free, 121 * GIB, 0, HOST, None),
        None
    );
    let message = open_memory_problem(planned, free, 121 * GIB, 0, HOST, Some(&drafter)).unwrap();
    for number in [
        format!("{} bytes are short", drafter.total()),
        "1396382980 bytes for the drafter".to_owned(),
        "989967360 of weights".to_owned(),
        "188743680 of context rings (47185920 a slot)".to_owned(),
        "217671940 of work".to_owned(),
        "remove `drafter`".to_owned(),
    ] {
        assert!(message.contains(&number), "{number} is not in: {message}");
    }
    let plain = open_memory_problem(planned, free, 121 * GIB, 0, HOST, None).unwrap();
    assert!(!plain.contains("drafter"), "{plain}");
    let available = Available {
        bytes: planned - 5,
        count: HOST,
    };
    let message = open_memory_message(planned, available, 121 * GIB, CacheFormat::E4m3, Some(&drafter));
    assert!(message.contains("5 bytes are short"), "{message}");
    assert!(message.contains("1396382980 bytes for the drafter"), "{message}");
    assert!(
        message.contains("`slots`") && !message.contains("set `cache`"),
        "{message}"
    );
    let message = open_memory_message(planned, available, 121 * GIB, CacheFormat::F32, None);
    assert!(
        message.contains("set `cache`") && !message.contains("drafter"),
        "{message}"
    );
}

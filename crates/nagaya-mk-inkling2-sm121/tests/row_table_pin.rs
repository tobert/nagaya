//! Host test (no GPU; it needs the feature `cuda` to build the pass module): the byte offsets of the 4 conv streams that
//! the rows form of the kernels uses (`ROW_CONV_OFFSET_*` of `nagaya-mk-cuda`) are the offsets of the conv buffer of a run
//! (`conv_offset` of `src/pass/slot.rs`), and the buffer has the size that the test helpers assume.

#![cfg(feature = "cuda")]

use nagaya_mk_cuda::protocol::CONV_RING;
use nagaya_mk_cuda::protocol::{ROW_CONV_OFFSET_ATTN, ROW_CONV_OFFSET_K, ROW_CONV_OFFSET_MLP, ROW_CONV_OFFSET_V};
use nagaya_mk_inkling2_sm121::pass::slot::{CONV_RING_BYTES, conv_offset};

#[test]
fn the_conv_offsets_of_the_kernels_are_those_of_the_conv_buffer_of_a_run() {
    assert_eq!(conv_offset(0), ROW_CONV_OFFSET_K);
    assert_eq!(conv_offset(1), ROW_CONV_OFFSET_V);
    assert_eq!(conv_offset(2), ROW_CONV_OFFSET_ATTN);
    assert_eq!(conv_offset(3), ROW_CONV_OFFSET_MLP);
    assert_eq!(CONV_RING_BYTES, ROW_CONV_OFFSET_MLP + CONV_RING * 2304 * 4);
}

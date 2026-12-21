#![cfg(feature = "fake")]

use nagaya_abi::fake::{FakeAlways, FakeBroken};
use nagaya_abi::{
    Capability, Determinism, Engine, Lifetime, OutputsWanted, PartError, PartKind, PassErrorKind, PassStatus, Segment,
    SegmentInputs, State, Tier, WriteResult,
};

#[test]
fn fake_limits_has_four_part_kinds() {
    let limits = FakeAlways::new().limits();
    let names: Vec<&str> = limits.parts.iter().map(|part| part.name.as_str()).collect();
    assert_eq!(names, ["state", "cells", "ring", "pooled"]);
    let kinds: Vec<PartKind> = limits.parts.iter().map(|part| part.kind).collect();
    assert_eq!(
        kinds,
        [PartKind::Fixed, PartKind::Cells, PartKind::Ring, PartKind::Derived,]
    );
    assert_eq!(limits.parts[0].shape, vec![16]);
    assert_eq!(limits.parts[1].shape, vec![8]);
    assert_eq!(limits.parts[2].shape, vec![8]);
    assert_eq!(limits.parts[3].shape, vec![8]);
}

#[test]
fn fake_declares_two_slot_sizes() {
    let limits = FakeAlways::new().limits();
    let sizes: Vec<u64> = limits.slots.iter().map(|slot| slot.bytes).collect();
    assert_eq!(sizes, [64, 256]);
    assert_eq!(limits.slots.len(), 2);
    // Slot 0 is the small one. The gates for several segments need one slot for each segment.
    assert_eq!(limits.slots[0].count, 1);
    assert_eq!(limits.slots[1].count, 7);
    assert_eq!(
        limits.slots.iter().map(|slot| slot.count).sum::<u32>(),
        limits.max_segments
    );
}

#[test]
fn fake_declares_one_mandatory_and_one_elastic_term() {
    let limits = FakeAlways::new().limits();
    assert_eq!(limits.memory.mandatory.len(), 1);
    let mandatory = &limits.memory.mandatory[0];
    assert_eq!(mandatory.name, "weights");
    assert_eq!(mandatory.tier, Tier::Device(0));
    assert_eq!(mandatory.bytes, 4096);
    assert_eq!(mandatory.lifetime, Lifetime::Engine);
    assert_eq!(limits.memory.elastic.len(), 1);
    let elastic = &limits.memory.elastic[0];
    assert_eq!(elastic.name, "workspace");
    assert_eq!(elastic.tier, Tier::Host);
    assert_eq!(elastic.unit_bytes, 256);
    assert_eq!(elastic.minimum, 1);
    assert_eq!(elastic.maximum, 8);
}

#[test]
fn fake_is_always_deterministic() {
    assert_eq!(FakeAlways::new().limits().determinism, Determinism::Always);
}

#[test]
fn fake_capabilities_match_accessors() {
    let mut engine = FakeAlways::new();
    assert_eq!(
        engine.limits().capabilities,
        vec![
            Capability::Parts,
            Capability::Coverage,
            Capability::Seal,
            Capability::Slots,
        ]
    );
    assert!(engine.parts().is_some());
    assert!(engine.coverage().is_some());
    assert!(engine.seal().is_some());
    assert!(engine.slots().is_some());
}

#[test]
fn fixed_part_round_trips() {
    let mut engine = FakeAlways::new();
    let state = State::Slot(0);
    let bytes: Vec<u8> = (0u8..16).collect();
    {
        let parts = engine.parts().unwrap();
        assert_eq!(parts.part_write(state, 0, &bytes), WriteResult::Ok);
    }
    let mut out = [0u8; 16];
    {
        let parts = engine.parts().unwrap();
        assert_eq!(parts.part_read(state, 0, &mut out), Ok(()));
    }
    assert_eq!(&out[..], &bytes[..]);
}

#[test]
fn cells_append_and_read_a_range() {
    let mut engine = FakeAlways::new();
    let state = State::Slot(1);
    let rows: Vec<u8> = (0u8..4).flat_map(|i| [i; 8]).collect();
    {
        let parts = engine.parts().unwrap();
        assert_eq!(parts.cells_write(state, 1, 0, 4, &rows), WriteResult::Ok);
    }
    let mut out = [0u8; 16];
    {
        let parts = engine.parts().unwrap();
        assert_eq!(parts.cells_read(state, 1, 1, 2, &mut out), Ok(()));
    }
    assert_eq!(&out[..], &rows[8..24]);
}

#[test]
fn set_n_limits_the_readable_rows() {
    let mut engine = FakeAlways::new();
    let state = State::Slot(1);
    let rows: Vec<u8> = (0u8..2).flat_map(|i| [i; 8]).collect();
    {
        let parts = engine.parts().unwrap();
        assert_eq!(parts.cells_write(state, 1, 0, 2, &rows), WriteResult::Ok);
        assert_eq!(parts.set_n(state, 1), WriteResult::Ok);
    }
    let mut out = [0u8; 8];
    {
        let parts = engine.parts().unwrap();
        assert_eq!(parts.cells_read(state, 1, 0, 1, &mut out), Ok(()));
        assert_eq!(parts.cells_read(state, 1, 1, 1, &mut out), Err(PartError::Refused));
    }
    assert_eq!(out, [0u8; 8]);
}

#[test]
fn a_row_write_refuses_a_position_that_is_not_the_next_row() {
    let mut engine = FakeAlways::new();
    let state = State::Slot(1);
    let parts = engine.parts().unwrap();
    assert_eq!(parts.cells_write(state, 1, 0, 1, &[1; 8]), WriteResult::Ok);
    assert_eq!(
        parts.cells_write(state, 1, 2, 1, &[2; 8]),
        WriteResult::Refused,
        "a cells part appends at its last row"
    );
    assert_eq!(parts.cells_write(state, 2, 0, 1, &[3; 8]), WriteResult::Ok);
    assert_eq!(
        parts.cells_write(state, 2, 3, 1, &[4; 8]),
        WriteResult::Refused,
        "a ring places rows at the position of its window end"
    );
}

#[test]
fn ring_keeps_the_last_window() {
    let mut engine = FakeAlways::new();
    let state = State::Slot(1);
    {
        let parts = engine.parts().unwrap();
        for i in 0u8..6 {
            assert_eq!(parts.cells_write(state, 2, u64::from(i), 1, &[i; 8]), WriteResult::Ok);
        }
    }
    let mut out = [0u8; 32];
    {
        let parts = engine.parts().unwrap();
        assert_eq!(parts.cells_read(state, 2, 2, 4, &mut out), Ok(()));
        assert_eq!(
            parts.cells_read(state, 2, 0, 4, &mut [0u8; 32]),
            Err(PartError::Refused)
        );
    }
    let expected: Vec<u8> = (2u8..6).flat_map(|i| [i; 8]).collect();
    assert_eq!(&out[..], &expected[..]);
}

#[test]
fn derived_part_is_not_stored() {
    let mut engine = FakeAlways::new();
    let state = State::Slot(0);
    {
        let parts = engine.parts().unwrap();
        assert_eq!(parts.part_write(state, 3, &[0u8; 8]), WriteResult::Refused);
    }
    let mut out = [0u8; 8];
    {
        let parts = engine.parts().unwrap();
        assert_eq!(parts.part_read(state, 3, &mut out), Err(PartError::Refused));
    }
    assert!(engine.last_error().is_some());
}

#[test]
fn seal_flips_one_bit_of_the_fixed_part() {
    let mut engine = FakeAlways::new();
    let state = State::Slot(0);
    let before = [0u8; 16];
    {
        let parts = engine.parts().unwrap();
        assert_eq!(parts.part_write(state, 0, &before), WriteResult::Ok);
    }
    engine.seal().unwrap().seal(state).unwrap();
    let mut after = [0u8; 16];
    {
        let parts = engine.parts().unwrap();
        assert_eq!(parts.part_read(state, 0, &mut after), Ok(()));
    }
    assert_eq!(after[0], 1);
    assert_eq!(&before[1..], &after[1..]);
}

#[test]
fn coverage_fits_both_slot_sizes() {
    let mut engine = FakeAlways::new();
    let coverage = engine.coverage().unwrap();
    let small = coverage.coverage(State::Slot(0), 1, &[0u8; 8 * 8]);
    assert_eq!((small.start, small.end), (0, 8));
    assert!(coverage.fits(&small, 0).is_ok());
    let large = coverage.coverage(State::Slot(0), 1, &[0u8; 8 * 16]);
    assert_eq!((large.start, large.end), (0, 16));
    assert!(coverage.fits(&large, 0).is_err());
    assert!(coverage.fits(&large, 1).is_ok());
}

#[test]
fn broken_fake_loses_a_bit_on_restore() {
    let mut engine = FakeBroken::new();
    let state = State::Slot(0);
    let written = [0xAAu8; 16];
    {
        let parts = engine.parts().unwrap();
        assert_eq!(parts.part_write(state, 0, &written), WriteResult::Ok);
    }
    let mut read = [0u8; 16];
    {
        let parts = engine.parts().unwrap();
        assert_eq!(parts.part_read(state, 0, &mut read), Ok(()));
    }
    assert_eq!(read[0] ^ written[0], 1);
    assert_eq!(&read[1..], &written[1..]);
}

#[test]
fn broken_fake_has_the_same_limits() {
    assert_eq!(FakeBroken::new().limits(), FakeAlways::new().limits());
}

#[test]
fn an_empty_pass_is_ok_with_no_outputs() {
    let mut engine = FakeAlways::new();
    let out = engine.pass(&[], &[]).unwrap();
    assert_eq!(out.status, PassStatus::Ok);
    assert_eq!(out.ms, 0);
    assert!(out.outputs.is_empty());
    assert_eq!(engine.last_error(), None);
}

#[test]
fn fake_identity_names_the_model() {
    assert_eq!(FakeAlways::new().identity().model, "fake-always");
    assert_eq!(FakeBroken::new().identity().model, "fake-broken");
}

fn token_segment(tokens: &[u32]) -> Segment {
    Segment {
        decode_rows: false,
        control: Vec::new(),
        state: State::Slot(0),
        inputs: SegmentInputs::Tokens(tokens.to_vec()),
        positions: (0..tokens.len() as u64).collect(),
        meta: Vec::new(),
        outputs: OutputsWanted::default(),
        layer_loop: None,
        cycles: None,
    }
}

fn read_state(engine: &mut dyn Engine) -> Vec<u8> {
    let mut out = [0u8; 16];
    engine.parts().unwrap().part_read(State::Slot(0), 0, &mut out).unwrap();
    out.to_vec()
}

#[test]
fn different_tokens_give_different_state() {
    let mut first = FakeAlways::new();
    first.pass(&[token_segment(&[1, 2, 3])], &[]).unwrap();
    let mut second = FakeAlways::new();
    second.pass(&[token_segment(&[4, 5, 6])], &[]).unwrap();
    assert_ne!(read_state(&mut first), read_state(&mut second));
}

#[test]
fn same_tokens_give_the_same_state() {
    let mut first = FakeAlways::new();
    let out_first = first.pass(&[token_segment(&[7, 8])], &[]).unwrap();
    let mut second = FakeAlways::new();
    let out_second = second.pass(&[token_segment(&[7, 8])], &[]).unwrap();
    assert_eq!(read_state(&mut first), read_state(&mut second));
    assert_eq!(out_first.outputs, out_second.outputs);
}

#[test]
fn a_pass_appends_cells_and_advances_the_ring() {
    let mut engine = FakeAlways::new();
    engine.pass(&[token_segment(&[1, 2, 3, 4, 5])], &[]).unwrap();
    let mut cells = [0u8; 5 * 8];
    {
        let parts = engine.parts().unwrap();
        assert_eq!(parts.part_read(State::Slot(0), 1, &mut cells), Ok(()));
    }
    let mut ring_tail = [0u8; 4 * 8];
    {
        let parts = engine.parts().unwrap();
        assert_eq!(parts.cells_read(State::Slot(0), 2, 1, 4, &mut ring_tail), Ok(()));
        assert_eq!(
            parts.cells_read(State::Slot(0), 2, 0, 1, &mut [0u8; 8]),
            Err(PartError::Refused)
        );
    }
}

#[test]
fn broken_corruption_is_visible_after_passes() {
    let mut good = FakeAlways::new();
    let mut broken = FakeBroken::new();
    let segment = token_segment(&[9, 10]);
    let good_out = good.pass(std::slice::from_ref(&segment), &[]).unwrap();
    let broken_out = broken.pass(&[segment], &[]).unwrap();
    assert_eq!(good_out.outputs, broken_out.outputs);
    let expected = good_out.outputs.first().unwrap().bytes.clone();
    assert_ne!(expected, vec![0u8; 16]);
    let good_state = read_state(&mut good);
    let broken_state = read_state(&mut broken);
    assert_eq!(good_state, expected);
    assert_eq!(broken_state[0] ^ good_state[0], 1);
    assert_eq!(&broken_state[1..], &good_state[1..]);
}

#[test]
fn ring_coverage_keeps_the_window_base() {
    let mut engine = FakeAlways::new();
    engine.pass(&[token_segment(&[1, 2, 3, 4, 5, 6])], &[]).unwrap();
    let mut ring = [0u8; 4 * 8];
    {
        let parts = engine.parts().unwrap();
        assert_eq!(parts.part_read(State::Slot(0), 2, &mut ring), Ok(()));
    }
    let coverage = engine.coverage().unwrap();
    let span = coverage.coverage(State::Slot(0), 2, &ring);
    assert_eq!((span.start, span.end), (2, 6));
}

#[test]
fn a_row_part_of_a_fake_slot_reads_its_real_length() {
    let mut engine = FakeAlways::new();
    engine.pass(&[token_segment(&[1, 2, 3, 4, 5])], &[]).unwrap();
    let high = engine.slots().unwrap().slot_high(0);
    assert_eq!(high, 5, "five tokens give five rows");
    let mut cells = vec![0u8; high as usize * 8];
    assert_eq!(engine.parts().unwrap().part_read(State::Slot(0), 1, &mut cells), Ok(()));
    let span = engine.coverage().unwrap().coverage(State::Slot(0), 2, &[]);
    assert_eq!(span.start, 1, "the ring holds the last four rows of five");
    let count = high - span.start;
    let mut ring = vec![0u8; count as usize * 8];
    assert_eq!(
        engine
            .parts()
            .unwrap()
            .cells_read(State::Slot(0), 2, span.start, count, &mut ring),
        Ok(())
    );
    assert_eq!(ring.len(), 4 * 8);
}

#[test]
fn slot_clear_removes_the_rows() {
    let mut engine = FakeAlways::new();
    engine.pass(&[token_segment(&[1, 2, 3])], &[]).unwrap();
    assert_eq!(engine.slots().unwrap().slot_high(0), 3);
    assert_eq!(engine.slots().unwrap().slot_clear(0), WriteResult::Ok);
    assert_eq!(engine.slots().unwrap().slot_high(0), 0);
    let mut out = [0u8; 8];
    assert_eq!(
        engine.parts().unwrap().cells_read(State::Slot(0), 1, 0, 1, &mut out),
        Err(PartError::Refused)
    );
}

#[test]
fn fake_declares_no_checkpoint_grain() {
    assert_eq!(FakeAlways::new().limits().checkpoint_grain, None);
}

#[test]
fn a_checkpoint_grain_is_part_of_the_limits() {
    let none = FakeAlways::new().limits();
    let mut grain = none.clone();
    grain.checkpoint_grain = Some(256);
    assert_eq!(grain.clone().checkpoint_grain, Some(256));
    assert_ne!(none, grain);
}

/// The bytes of the fixed part of slot 0 and the cells high mark, to show that a refused pass changed nothing.
fn state_snapshot(engine: &mut FakeAlways) -> (Vec<u8>, u64) {
    let mut bytes = vec![0u8; 16];
    engine
        .parts()
        .unwrap()
        .part_read(State::Slot(0), 0, &mut bytes)
        .unwrap();
    let high = engine.coverage().unwrap().coverage(State::Slot(0), 1, &[]).end;
    (bytes, high)
}

#[test]
fn a_rows_segment_is_refused_and_changes_nothing() {
    let mut engine = FakeAlways::new();
    engine.pass(&[token_segment(&[1, 2])], &[]).unwrap();
    let before = state_snapshot(&mut engine);
    let mut rows = token_segment(&[3]);
    rows.inputs = SegmentInputs::Rows(vec![0; 4]);
    let error = engine.pass(&[rows], &[]).unwrap_err();
    assert_eq!(error.kind, PassErrorKind::Refused, "{}", error.message);
    assert_eq!(state_snapshot(&mut engine), before);
}

#[test]
fn more_segments_than_max_segments_are_refused_and_change_nothing() {
    let mut engine = FakeAlways::new();
    let max = engine.limits().max_segments as usize;
    let mut other = token_segment(&[9]);
    other.state = State::Slot(1);
    let segments: Vec<Segment> = (0..=max)
        .map(|index| if index == 0 { token_segment(&[1]) } else { other.clone() })
        .collect();
    let before = state_snapshot(&mut engine);
    let error = engine.pass(&segments, &[]).unwrap_err();
    assert_eq!(error.kind, PassErrorKind::Refused, "{}", error.message);
    assert_eq!(state_snapshot(&mut engine), before);
}

#[test]
fn the_fake_declares_a_pass_of_several_segments() {
    let limits = FakeAlways::new().limits();
    assert_eq!(limits.max_segments, 8);
    assert_eq!(limits.max_pass_inputs, 64);
    assert_eq!(limits.max_logit_rows, 8);
}

#[test]
fn a_pass_with_more_tokens_than_max_pass_inputs_is_refused_and_changes_nothing() {
    let mut engine = FakeAlways::new();
    let max = engine.limits().max_pass_inputs as usize;
    let before = state_snapshot(&mut engine);
    let tokens = vec![1u32; max + 1];
    let error = engine.pass(&[token_segment(&tokens)], &[]).unwrap_err();
    assert_eq!(error.kind, PassErrorKind::Refused, "{}", error.message);
    assert_eq!(state_snapshot(&mut engine), before);
}

#[test]
fn a_pass_with_more_logit_rows_than_max_logit_rows_is_refused_and_changes_nothing() {
    let mut engine = FakeAlways::new();
    let max = engine.limits().max_logit_rows;
    let before = state_snapshot(&mut engine);
    let mut segment = token_segment(&[1, 2]);
    segment.outputs.logit_rows = vec![1; max as usize + 1];
    let error = engine.pass(&[segment], &[]).unwrap_err();
    assert_eq!(error.kind, PassErrorKind::Refused, "{}", error.message);
    assert_eq!(state_snapshot(&mut engine), before);
}

fn token_segment_at(state: u32, start: u64, tokens: &[u32]) -> Segment {
    Segment {
        decode_rows: false,
        control: Vec::new(),
        state: State::Slot(state),
        inputs: SegmentInputs::Tokens(tokens.to_vec()),
        positions: (start..start + tokens.len() as u64).collect(),
        meta: Vec::new(),
        outputs: OutputsWanted::default(),
        layer_loop: None,
        cycles: None,
    }
}

#[test]
fn two_passes_give_the_state_of_one_pass_of_the_same_tokens() {
    let mut whole = FakeAlways::new();
    whole.pass(&[token_segment_at(0, 0, &[1, 2, 3, 4])], &[]).unwrap();
    let mut split = FakeAlways::new();
    split.pass(&[token_segment_at(0, 0, &[1, 2])], &[]).unwrap();
    let last = split.pass(&[token_segment_at(0, 2, &[3, 4])], &[]).unwrap();
    assert_eq!(read_state(&mut whole), read_state(&mut split));
    assert_eq!(last.outputs[0].bytes, read_state(&mut split));
}

#[test]
fn a_segment_gives_the_same_bits_alone_and_beside_another() {
    let mut alone = FakeAlways::new();
    alone.pass(&[token_segment_at(0, 0, &[1, 2, 3])], &[]).unwrap();
    let mut beside = FakeAlways::new();
    beside
        .pass(&[token_segment_at(0, 0, &[1, 2, 3]), token_segment_at(1, 0, &[9])], &[])
        .unwrap();
    assert_eq!(read_state(&mut alone), read_state(&mut beside));
}

#[test]
fn the_count_defects_change_bits_and_the_others_do_not() {
    use nagaya_abi::fake::{FakeRowCount, FakeSegmentCount};
    let mut alone = FakeSegmentCount::new();
    alone.pass(&[token_segment_at(0, 0, &[1, 2, 3])], &[]).unwrap();
    let mut beside = FakeSegmentCount::new();
    beside
        .pass(&[token_segment_at(0, 0, &[1, 2, 3]), token_segment_at(1, 0, &[9])], &[])
        .unwrap();
    assert_ne!(read_state(&mut alone), read_state(&mut beside));

    let mut whole = FakeRowCount::new();
    whole.pass(&[token_segment_at(0, 0, &[1, 2, 3, 4])], &[]).unwrap();
    let mut split = FakeRowCount::new();
    split.pass(&[token_segment_at(0, 0, &[1, 2])], &[]).unwrap();
    split.pass(&[token_segment_at(0, 2, &[3, 4])], &[]).unwrap();
    assert_ne!(read_state(&mut whole), read_state(&mut split));
}

#[test]
fn a_cells_write_refused_before_any_change_is_a_refused_pass() {
    let mut engine = FakeAlways::new();
    engine.pass(&[token_segment(&[1, 2])], &[]).unwrap();
    let before = state_snapshot(&mut engine);
    // Slot 0 holds 64 bytes. Eight rows of eight bytes fill it, so nine tokens do not fit.
    let error = engine.pass(&[token_segment(&[3; 9])], &[]).unwrap_err();
    assert_eq!(error.kind, PassErrorKind::Refused, "{}", error.message);
    assert_eq!(state_snapshot(&mut engine), before);
}

#[test]
fn a_write_refused_after_an_earlier_segment_changed_state_is_poison() {
    let mut engine = FakeAlways::new();
    let mut first = token_segment(&[1]);
    first.state = State::Slot(1);
    let error = engine.pass(&[first, token_segment(&[3; 9])], &[]).unwrap_err();
    assert_eq!(error.kind, PassErrorKind::Ran(PassStatus::Poison), "{}", error.message);
}

// ---- logits

fn logit_segment(start: u64, tokens: &[u32], rows: &[u64]) -> Segment {
    let mut segment = token_segment_at(0, start, tokens);
    segment.outputs.logit_rows = rows.to_vec();
    segment
}

fn logits_of(out: &nagaya_abi::PassOut) -> Vec<&nagaya_abi::Output> {
    out.outputs.iter().filter(|output| output.name == "logits").collect()
}

#[test]
fn a_fake_with_a_vocabulary_gives_one_f32_row_for_each_logit_row() {
    let mut engine = FakeAlways::new().with_vocab(270);
    let out = engine.pass(&[logit_segment(0, &[1, 2, 3], &[0, 2])], &[]).unwrap();
    let rows = logits_of(&out);
    assert_eq!(rows.len(), 2);
    for row in &rows {
        assert_eq!(row.dtype, nagaya_abi::Dtype::F32);
        assert_eq!(row.bytes.len(), 270 * 4);
        assert!(
            row.bytes
                .as_chunks::<4>()
                .0
                .iter()
                .all(|b| f32::from_le_bytes(*b).is_finite())
        );
    }
    assert_ne!(rows[0].bytes, rows[1].bytes, "two positions give two rows");
}

/// A pass of several segments gives one `logits` output for each logit row, in segment order (engine-abi, "Logit
/// outputs"). The driver splits the outputs of a joined pass by that rule, so an extra `state` output breaks it.
#[test]
fn a_joined_pass_of_a_fake_with_a_vocabulary_gives_only_logits() {
    let mut engine = FakeAlways::new().with_vocab(64);
    let first = logit_segment(0, &[1, 2], &[1]);
    let mut second = logit_segment(0, &[3, 4, 5], &[0, 2]);
    second.state = State::Slot(1);
    let out = engine.pass(&[first, second], &[]).unwrap();
    let names: Vec<&str> = out.outputs.iter().map(|output| output.name.as_str()).collect();
    assert_eq!(names, ["logits", "logits", "logits"]);
}

#[test]
fn a_fake_without_a_vocabulary_gives_no_logits() {
    let mut engine = FakeAlways::new();
    let out = engine.pass(&[logit_segment(0, &[1, 2, 3], &[2])], &[]).unwrap();
    assert!(logits_of(&out).is_empty());
}

#[test]
fn the_same_tokens_give_the_same_logit_bits_and_other_tokens_do_not() {
    let row = |tokens: &[u32]| {
        let mut engine = FakeAlways::new().with_vocab(64);
        let last = tokens.len() as u64 - 1;
        let out = engine.pass(&[logit_segment(0, tokens, &[last])], &[]).unwrap();
        logits_of(&out)[0].bytes.clone()
    };
    assert_eq!(row(&[7, 8, 9]), row(&[7, 8, 9]));
    assert_ne!(row(&[7, 8, 9]), row(&[7, 8, 10]));
    assert_ne!(row(&[7, 8, 9]), row(&[7, 9, 8]));
}

#[test]
fn a_logit_row_depends_on_the_tokens_up_to_its_position_only() {
    let mut whole = FakeAlways::new().with_vocab(64);
    let out_whole = whole.pass(&[logit_segment(0, &[4, 5, 6, 7], &[1])], &[]).unwrap();
    let mut short = FakeAlways::new().with_vocab(64);
    let out_short = short.pass(&[logit_segment(0, &[4, 5], &[1])], &[]).unwrap();
    assert_eq!(logits_of(&out_whole)[0].bytes, logits_of(&out_short)[0].bytes);
}

#[test]
fn a_split_pass_gives_the_logit_bits_of_one_pass() {
    let mut one = FakeAlways::new().with_vocab(64);
    let out_one = one.pass(&[logit_segment(0, &[4, 5, 6, 7], &[3])], &[]).unwrap();
    let mut split = FakeAlways::new().with_vocab(64);
    split.pass(&[logit_segment(0, &[4, 5], &[])], &[]).unwrap();
    let out_split = split.pass(&[logit_segment(2, &[6, 7], &[3])], &[]).unwrap();
    assert_eq!(logits_of(&out_one)[0].bytes, logits_of(&out_split)[0].bytes);
}

#[test]
fn a_logit_row_outside_the_segment_is_refused_and_changes_nothing() {
    let mut engine = FakeAlways::new().with_vocab(64);
    let before = state_snapshot(&mut engine);
    let error = engine.pass(&[logit_segment(0, &[1, 2], &[2])], &[]).unwrap_err();
    assert_eq!(error.kind, PassErrorKind::Refused, "{}", error.message);
    assert_eq!(state_snapshot(&mut engine), before);
}

#[test]
fn a_logit_bias_adds_to_each_value_of_each_row() {
    let floats = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };
    let bias: Vec<f32> = (0..64).map(|token| if token % 2 == 0 { -40.0 } else { 1.0 }).collect();
    let mut plain = FakeAlways::new().with_vocab(64);
    let mut biased = FakeAlways::new().with_vocab(64).with_logit_bias(bias.clone());
    let segment = logit_segment(0, &[4, 5, 6], &[0, 2]);
    let want = logits_of(&plain.pass(std::slice::from_ref(&segment), &[]).unwrap())
        .iter()
        .map(|row| floats(&row.bytes))
        .collect::<Vec<_>>();
    let got = logits_of(&biased.pass(&[segment], &[]).unwrap())
        .iter()
        .map(|row| floats(&row.bytes))
        .collect::<Vec<_>>();
    assert_eq!(got.len(), 2);
    for (got, want) in got.iter().zip(&want) {
        let sums: Vec<f32> = want.iter().zip(&bias).map(|(value, bias)| value + bias).collect();
        assert_eq!(got, &sums);
    }
}

#[test]
#[should_panic(expected = "one bias for each token")]
fn a_logit_bias_of_the_wrong_length_is_refused() {
    let _ = FakeAlways::new().with_vocab(64).with_logit_bias(vec![0.0; 63]);
}

#[test]
fn a_fake_engine_names_its_family() {
    // The default family has no library, so the process does not serve a plain fake as a model (spec 11.3).
    assert_eq!(FakeAlways::new().identity().family, "fake");
    assert_eq!(FakeAlways::new().with_family("toy").identity().family, "toy");
}

#[test]
fn a_slot_class_declares_its_tokens() {
    let limits = FakeAlways::new().limits();
    assert!(limits.slots.iter().all(|class| class.tokens > 0));
}

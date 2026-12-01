//! A batch of decode rows (milestone 37 step 12): the rules of the batch path of a pass that need no GPU.
//!
//! A batch is 1 to `MAX_BATCH_ROWS` rows. Each row is one token on its own slot at the next position of that slot. The
//! weight ops run once over all rows; `OP_PROJ`, `OP_OUT_MIX` and the down op take the rows form (`FLAG_ROWS`) and find
//! the state of each row in a table of rows (`RowTable`). The attention is one plain task of 1 row for each row, so each
//! row keeps the bits of the same step in a pass alone.

use nagaya_mk_cuda::attn::{AttnShape, CacheFormat};
use nagaya_mk_cuda::protocol::{MkTaskTable, ROW_TABLE_MAX_ROWS, RowEntry, RowTable, RowTableHeader, TABLE_POINTERS};

/// The most rows of a batch: the rows of a table of rows.
pub const MAX_BATCH_ROWS: usize = ROW_TABLE_MAX_ROWS;

/// The task tables of 128 bytes that hold one table of rows of 272 bytes.
pub const ROW_TABLE_TABLES: usize = size_of::<RowTable>().div_ceil(size_of::<MkTaskTable>());

/// The order of the rows of a batch on `slots`: the indices of the rows by rising slot. A batch keys its ring by the set
/// of its slots, so two calls on one set in another order share a ring. Two rows on one slot are refused: they would
/// race on its state.
pub fn slot_order(slots: &[usize]) -> Result<Vec<usize>, String> {
    let mut order: Vec<usize> = (0..slots.len()).collect();
    order.sort_by_key(|i| slots[*i]);
    if let Some(pair) = order.windows(2).find(|w| slots[w[0]] == slots[w[1]]) {
        return Err(format!(
            "rows {} and {} of the batch are both on slot {}. A batch has one row on each slot",
            pair[0].min(pair[1]),
            pair[0].max(pair[1]),
            slots[pair[0]]
        ));
    }
    Ok(order)
}

/// The rows of a verify block (`Pass::run_verify`) on a pass of `max_rows` rows: 1 to `MAX_BATCH_ROWS`, the rows of the
/// attention regions of the scratch. A block of 2 to 8 rows reaches no block form of an op (`step.rs`), so each op but
/// the attention gives each row its bits of 1 row, and the attention runs one task of 1 row for each row.
pub fn check_verify_rows(rows: usize, max_rows: usize) -> Result<(), String> {
    let most = MAX_BATCH_ROWS.min(max_rows);
    if !(1..=most).contains(&rows) {
        return Err(format!(
            "a verify block has 1 to {most} rows, and this one has {rows}. Verify at most {} drafts in one block",
            most - 1
        ));
    }
    Ok(())
}

/// The table of rows of one run: the address of the positions, then the entry of each row.
pub fn row_table(positions: u64, entries: &[RowEntry]) -> Result<RowTable, String> {
    if entries.is_empty() || entries.len() > MAX_BATCH_ROWS {
        return Err(format!(
            "a table of rows holds 1 to {MAX_BATCH_ROWS} rows, and the batch has {}",
            entries.len()
        ));
    }
    if positions == 0 || !positions.is_multiple_of(4) {
        return Err(format!(
            "the positions of a table of rows are at {positions:#x}, which is null or not 4-byte aligned"
        ));
    }
    let mut table = RowTable {
        header: RowTableHeader {
            positions,
            rows: entries.len() as u32,
            reserved: 0,
        },
        entries: [RowEntry::default(); ROW_TABLE_MAX_ROWS],
    };
    table.entries[..entries.len()].copy_from_slice(entries);
    Ok(table)
}

/// A table of rows as the task tables that hold it, in order: its bytes, then zeros. The first table is 128-byte
/// aligned, so the table of rows is 16-byte aligned.
pub fn row_table_tables(table: &RowTable) -> [MkTaskTable; ROW_TABLE_TABLES] {
    let mut words = [0u64; ROW_TABLE_TABLES * TABLE_POINTERS];
    let h = &table.header;
    words[0] = h.positions;
    words[1] = u64::from(h.rows) | (u64::from(h.reserved) << 32);
    for (r, e) in table.entries.iter().enumerate() {
        let at = 2 + 4 * r;
        words[at] = e.k_plane;
        words[at + 1] = e.v_plane;
        words[at + 2] = e.conv;
        words[at + 3] = u64::from(e.plane_rows) | (u64::from(e.window) << 32);
    }
    std::array::from_fn(|t| MkTaskTable {
        ptr: words[t * TABLE_POINTERS..(t + 1) * TABLE_POINTERS]
            .try_into()
            .expect("16 words"),
    })
}

/// The attention of one row of a batch: the shape of the same row in a pass alone, `AttnShape::new(1, ..)`. Its
/// partials must fit `region` bytes, the scratch of the row.
pub fn row_attn_shape(
    position: usize,
    window: usize,
    plane_rows: usize,
    format: CacheFormat,
    region: usize,
) -> Result<AttnShape, String> {
    let shape = AttnShape::new(1, position, window, plane_rows, format)?;
    if shape.scratch_floats() * 4 > region {
        return Err(format!(
            "the attention of a batch row at position {position} needs {} bytes of scratch, and the region of a row \
             has {region}. Make the scratch layout for a longer slot",
            shape.scratch_floats() * 4
        ));
    }
    Ok(shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pass::layout::ScratchLayout;
    use crate::spec::{MAX_SLOT_TOKENS, RING_ALLOC, WINDOW};
    use nagaya_mk_cuda::protocol::ATTN_CHUNK_KEYS;

    #[test]
    fn a_verify_block_has_1_to_8_rows_within_the_rows_of_the_pass() {
        for rows in 1..=8 {
            check_verify_rows(rows, 512).unwrap();
        }
        check_verify_rows(4, 4).unwrap();
        for (rows, max_rows) in [(0, 512), (9, 512), (512, 512)] {
            let e = check_verify_rows(rows, max_rows).unwrap_err();
            assert!(e.contains("a verify block has 1 to 8 rows"), "{e}");
        }
        let e = check_verify_rows(5, 4).unwrap_err();
        assert!(e.contains("a verify block has 1 to 4 rows"), "{e}");
    }

    #[test]
    fn the_rows_go_by_rising_slot_and_a_repeat_slot_is_refused() {
        assert_eq!(slot_order(&[3, 0, 2]).unwrap(), vec![1, 2, 0]);
        assert_eq!(slot_order(&[1]).unwrap(), vec![0]);
        let e = slot_order(&[2, 5, 2]).unwrap_err();
        assert!(e.contains("rows 0 and 2 of the batch are both on slot 2"), "{e}");
    }

    #[test]
    fn a_table_of_rows_holds_1_to_8_rows_and_aligned_positions() {
        let entry = RowEntry {
            k_plane: 0x1000,
            v_plane: 0x2000,
            conv: 0x3000,
            plane_rows: 64,
            window: 0,
        };
        let t = row_table(0x40, &[entry; 3]).unwrap();
        assert_eq!(t.header.rows, 3);
        assert_eq!(t.header.positions, 0x40);
        assert_eq!(t.entries[2], entry);
        assert_eq!(t.entries[3], RowEntry::default());
        assert!(row_table(0x40, &[]).is_err());
        assert!(row_table(0x40, &[entry; 9]).is_err());
        assert!(row_table(0, &[entry]).is_err());
        assert!(row_table(0x42, &[entry]).is_err());
    }

    #[test]
    fn the_task_tables_of_a_table_of_rows_hold_its_bytes_in_order() {
        assert_eq!(ROW_TABLE_TABLES, 3);
        let mut entries = [RowEntry::default(); 8];
        for (r, e) in entries.iter_mut().enumerate() {
            let r = r as u64;
            *e = RowEntry {
                k_plane: 0x1_0000 + r,
                v_plane: 0x2_0000 + r,
                conv: 0x3_0000 + r,
                plane_rows: 64 * (r as u32 + 1),
                window: 1024 + r as u32,
            };
        }
        let t = row_table(0x80, &entries).unwrap();
        let tables = row_table_tables(&t);
        let bytes: Vec<u8> = tables
            .iter()
            .flat_map(|t| t.ptr.iter().flat_map(|p| p.to_le_bytes()))
            .collect();
        // The bytes of the struct, as the device reads them (`repr(C)`, little endian).
        let raw = unsafe { std::slice::from_raw_parts((&t as *const RowTable).cast::<u8>(), size_of::<RowTable>()) };
        assert_eq!(&bytes[..raw.len()], raw);
        assert!(bytes[raw.len()..].iter().all(|b| *b == 0));
    }

    #[test]
    fn a_row_attention_fits_the_region_of_a_row_at_every_position_of_the_longest_slot() {
        for seq in [1, 1_000, 131_072, MAX_SLOT_TOKENS] {
            let s = ScratchLayout::new(8, seq);
            let (_, region) = s.attn_row(7);
            let plane = seq.next_multiple_of(ATTN_CHUNK_KEYS);
            for p in [0, seq / 2, seq - 1] {
                row_attn_shape(p, 0, plane, CacheFormat::E4m3, region).unwrap();
                // A sliding plane holds `RING_ALLOC` rows on the device (the ring and the spare of a rewind).
                row_attn_shape(p, WINDOW, RING_ALLOC, CacheFormat::E4m3, region).unwrap();
            }
        }
        let e = row_attn_shape(100_000, 0, 131_072, CacheFormat::F32, 64).unwrap_err();
        assert!(e.contains("region of a row has 64"), "{e}");
    }
}

//! The shared persistent megakernel interpreter for CUDA GPUs (`sm_121`).
//!
//! `kernels/megakernel.cu` is compiled ahead of time by `nvcc` into one `.cubin` per engine under the feature `cuda`.
//! `driver` loads the `.cubin` through the CUDA Driver API (`libcuda`) and `ring` drives the 128-byte task ring, and `graph` plans its dependencies.
//! Without the feature `cuda`, the crate needs no GPU and no CUDA toolkit.

pub mod attn;
#[cfg(feature = "cuda")]
pub mod driver;
pub mod experts;
pub mod graph;
pub mod memory;
pub mod mma_model;
pub mod outmix;
pub mod proj;
pub mod protocol;
pub mod ptxas;
pub mod repack;
#[cfg(feature = "cuda")]
pub mod ring;
pub mod rows;
pub mod safetensors;
pub mod test_cards;

/// Entry point of every CUDA persistent megakernel `.cubin`.
pub const KERNEL_ENTRY: &str = "mk_persistent_interpreter";

/// Compiled `sm_121a` `.cubin` for the Inkling 2 engine.
#[cfg(feature = "cuda")]
pub const INKLING2_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/megakernel_inkling2_sm121.cubin"));

/// Compiled `sm_121a` `.cubin` for each format of the cache of the attention. Each holds one format only, and it
/// traps on a task whose flags name another format. `INKLING2_CUBIN` holds the f32 and the e4m3 formats.
#[cfg(feature = "cuda")]
pub const INKLING2_CACHE_F32_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/megakernel_inkling2_sm121_cache_f32.cubin"));
#[cfg(feature = "cuda")]
pub const INKLING2_CACHE_BF16_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/megakernel_inkling2_sm121_cache_bf16.cubin"));
#[cfg(feature = "cuda")]
pub const INKLING2_CACHE_E4M3_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/megakernel_inkling2_sm121_cache_e4m3.cubin"));

/// The profile cubin of the bf16 cache format. The profile cubin above holds the f32 and e4m3 formats.
#[cfg(feature = "cuda")]
pub const INKLING2_PROFILE_CACHE_BF16_CUBIN: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/megakernel_inkling2_profile_sm121_cache_bf16.cubin"
));

/// The block cubins (`MK_BLOCK`): the kernel of a pass of many rows, in blocks of
/// [`protocol::BLOCK_KERNEL_THREADS`] threads. One for each cubin above that an engine or a pass test loads.
#[cfg(feature = "cuda")]
pub const INKLING2_BLOCK_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/megakernel_inkling2_block_sm121.cubin"));
#[cfg(feature = "cuda")]
pub const INKLING2_BLOCK_PROFILE_CUBIN: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/megakernel_inkling2_block_profile_sm121.cubin"
));
#[cfg(feature = "cuda")]
pub const INKLING2_BLOCK_CACHE_F32_CUBIN: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/megakernel_inkling2_block_sm121_cache_f32.cubin"
));
#[cfg(feature = "cuda")]
pub const INKLING2_BLOCK_CACHE_BF16_CUBIN: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/megakernel_inkling2_block_sm121_cache_bf16.cubin"
));
#[cfg(feature = "cuda")]
pub const INKLING2_BLOCK_CACHE_E4M3_CUBIN: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/megakernel_inkling2_block_sm121_cache_e4m3.cubin"
));
#[cfg(feature = "cuda")]
pub const INKLING2_BLOCK_PROFILE_CACHE_BF16_CUBIN: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/megakernel_inkling2_block_profile_sm121_cache_bf16.cubin"
));

/// Compiled `sm_121a` `.cubin`s with MXFP8 dense weights (`J`, `wo`, `head`).
#[cfg(feature = "cuda")]
pub const INKLING2_CACHE_F32_DENSE_MXFP8_CUBIN: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/megakernel_inkling2_sm121_cache_f32_dense_mxfp8.cubin"
));
#[cfg(feature = "cuda")]
pub const INKLING2_CACHE_BF16_DENSE_MXFP8_CUBIN: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/megakernel_inkling2_sm121_cache_bf16_dense_mxfp8.cubin"
));
#[cfg(feature = "cuda")]
pub const INKLING2_CACHE_E4M3_DENSE_MXFP8_CUBIN: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/megakernel_inkling2_sm121_cache_e4m3_dense_mxfp8.cubin"
));
#[cfg(feature = "cuda")]
pub const INKLING2_BLOCK_CACHE_F32_DENSE_MXFP8_CUBIN: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/megakernel_inkling2_block_sm121_cache_f32_dense_mxfp8.cubin"
));
#[cfg(feature = "cuda")]
pub const INKLING2_BLOCK_CACHE_BF16_DENSE_MXFP8_CUBIN: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/megakernel_inkling2_block_sm121_cache_bf16_dense_mxfp8.cubin"
));
#[cfg(feature = "cuda")]
pub const INKLING2_BLOCK_CACHE_E4M3_DENSE_MXFP8_CUBIN: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/megakernel_inkling2_block_sm121_cache_e4m3_dense_mxfp8.cubin"
));

/// The drafter cubin (`MK_DRAFTER`): the DFlash2 drafter's ops (lane F), `OP_COPY`, `OP_MATMUL_BF16` without the block
/// form, and `OP_EMBED`, in the producer shape. A trunk opcode traps there (DFlash2 design 4.3).
#[cfg(feature = "cuda")]
pub const INKLING2_DRAFTER_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/megakernel_inkling2_drafter_sm121.cubin"));

/// The drafter cubin that records the time of each task (`MK_DRAFTER` and `MK_PROFILE`).
#[cfg(feature = "cuda")]
pub const INKLING2_DRAFTER_PROFILE_CUBIN: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/megakernel_inkling2_drafter_profile_sm121.cubin"
));

/// Compiled `sm_121a` `.cubin` for Inkling 2 profiling (`MK_PROFILE`).
#[cfg(feature = "cuda")]
pub const INKLING2_PROFILE_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/megakernel_inkling2_profile_sm121.cubin"));

/// The probe cubin (`MK_PROBES`): the engine ops and the probe ops (`OP_PROBE_*`, `OP_REDUCE_PROBE`, `OP_ROWS_PROBE`). An
/// engine cubin has no probe op, and it traps on a probe opcode.
#[cfg(feature = "cuda")]
pub const INKLING2_PROBE_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/megakernel_inkling2_probe_sm121.cubin"));

/// The probe cubin that also records the time of each task (`MK_PROBES` and `MK_PROFILE`).
#[cfg(feature = "cuda")]
pub const INKLING2_PROBE_PROFILE_CUBIN: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/megakernel_inkling2_probe_profile_sm121.cubin"
));

/// Test cubin with a spin limit of 65,536 polls (`MK_SPIN_LIMIT`). A wait that never ends traps in about 10 ms.
/// A production engine must not load it.
#[cfg(feature = "cuda")]
pub const INKLING2_SPIN_TEST_CUBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/megakernel_inkling2_spin_test_sm121.cubin"));

/// Version string reported by `nvcc --version` at build time, for engine identity (spec 12.1).
#[cfg(feature = "cuda")]
pub const NVCC_VERSION: &str = env!("CUDA_NVCC_VERSION");

/// Return the index of each wanted PCI address in `cards`, in the order of `wanted`.
pub fn match_addresses(cards: &[String], wanted: &[String]) -> Result<Vec<usize>, String> {
    let mut found = Vec::with_capacity(wanted.len());
    for (index, address) in wanted.iter().enumerate() {
        let address = address.to_ascii_lowercase();
        if wanted[..index].iter().any(|other| other.eq_ignore_ascii_case(&address)) {
            return Err(format!("the profile names the PCI address {address} twice"));
        }
        let matches: Vec<usize> = (0..cards.len())
            .filter(|card| cards[*card].eq_ignore_ascii_case(&address))
            .collect();
        match matches[..] {
            [card] => found.push(card),
            [] => {
                return Err(format!(
                    "no CUDA GPU has the PCI address {address}; the GPUs are at {}",
                    cards.join(", ")
                ));
            }
            _ => return Err(format!("two CUDA GPUs give the PCI address {address}")),
        }
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use std::mem::{align_of, offset_of, size_of};

    use super::*;
    use crate::protocol::{
        self, BlockStats, ExpertPair, ExpertPairHeader, MkTaskDescriptor, MkTaskTable, RowEntry, RowTable,
        RowTableHeader,
    };
    use crate::safetensors::SafeTensorsHeader;

    #[test]
    fn descriptor_and_stats_layouts_are_fixed() {
        assert_eq!(size_of::<MkTaskDescriptor>(), 128);
        assert_eq!(align_of::<MkTaskDescriptor>(), 128);
        let offsets = [
            (offset_of!(MkTaskDescriptor, opcode), 0),
            (offset_of!(MkTaskDescriptor, flags), 2),
            (offset_of!(MkTaskDescriptor, items), 4),
            (offset_of!(MkTaskDescriptor, wait0_event), 8),
            (offset_of!(MkTaskDescriptor, wait0_target), 12),
            (offset_of!(MkTaskDescriptor, wait1_event), 16),
            (offset_of!(MkTaskDescriptor, wait1_target), 20),
            (offset_of!(MkTaskDescriptor, signal), 24),
            (offset_of!(MkTaskDescriptor, rows), 28),
            (offset_of!(MkTaskDescriptor, a), 32),
            (offset_of!(MkTaskDescriptor, b), 40),
            (offset_of!(MkTaskDescriptor, c), 48),
            (offset_of!(MkTaskDescriptor, d), 56),
            (offset_of!(MkTaskDescriptor, e), 64),
            (offset_of!(MkTaskDescriptor, f), 72),
            (offset_of!(MkTaskDescriptor, n), 80),
            (offset_of!(MkTaskDescriptor, k), 84),
            (offset_of!(MkTaskDescriptor, kt), 88),
            (offset_of!(MkTaskDescriptor, group_items), 92),
            (offset_of!(MkTaskDescriptor, item_bytes), 96),
            (offset_of!(MkTaskDescriptor, scale_bytes), 100),
            (offset_of!(MkTaskDescriptor, pos0), 104),
            (offset_of!(MkTaskDescriptor, layer), 108),
            (offset_of!(MkTaskDescriptor, p0), 112),
            (offset_of!(MkTaskDescriptor, p1), 116),
            (offset_of!(MkTaskDescriptor, p2), 120),
            (offset_of!(MkTaskDescriptor, p3), 124),
        ];
        for (index, (got, want)) in offsets.into_iter().enumerate() {
            assert_eq!(got, want, "descriptor field {index}");
        }
        assert_eq!(size_of::<BlockStats>(), 24);
        assert_eq!(offset_of!(BlockStats, tasks_run), 0);
        assert_eq!(offset_of!(BlockStats, pad), 4);
        assert_eq!(offset_of!(BlockStats, wait_ns), 8);
        assert_eq!(offset_of!(BlockStats, exec_ns), 16);
    }

    #[test]
    fn the_task_table_is_128_bytes_of_16_pointers_and_the_header_says_so() {
        assert_eq!(size_of::<MkTaskTable>(), 128);
        assert_eq!(align_of::<MkTaskTable>(), 128);
        assert_eq!(offset_of!(MkTaskTable, ptr), 0);
        assert_eq!(size_of::<[u64; protocol::TABLE_POINTERS]>(), 128);
        const { assert!(protocol::EXPERT_TABLE_AMAX < protocol::TABLE_POINTERS) };
        let header = include_str!(concat!(env!("OUT_DIR"), "/mk_protocol.h"));
        for line in [
            "#define MK_TABLE_BYTES 128\n",
            "#define MK_TABLE_ALIGN 128\n",
            "#define MK_TABLE_POINTERS 16\n",
            "#define MK_TABLE_OFF_ptr 0\n",
            "#define MK_EXPERT_TABLE_AMAX 0\n",
        ] {
            assert!(header.contains(line), "{line:?} is not in the header");
        }
    }

    #[test]
    fn the_row_table_has_the_layout_that_the_kernel_checks() {
        assert_eq!(size_of::<RowTableHeader>(), protocol::ROW_TABLE_HEADER_BYTES);
        assert_eq!(offset_of!(RowTableHeader, positions), 0);
        assert_eq!(offset_of!(RowTableHeader, rows), 8);
        assert_eq!(size_of::<RowEntry>(), 32);
        assert_eq!(offset_of!(RowEntry, k_plane), 0);
        assert_eq!(offset_of!(RowEntry, v_plane), 8);
        assert_eq!(offset_of!(RowEntry, conv), 16);
        assert_eq!(offset_of!(RowEntry, plane_rows), 24);
        assert_eq!(offset_of!(RowEntry, window), 28);
        assert_eq!(size_of::<RowTable>(), 16 + 8 * 32);
        assert_eq!(align_of::<RowTable>(), 16);
        assert_eq!(offset_of!(RowTable, header), 0);
        assert_eq!(offset_of!(RowTable, entries), 16);
        assert_eq!(protocol::ROW_TABLE_MAX_ROWS, 8);
        // The 4 conv rings of a run, `CONV_RING` (16) rows each, one after the other.
        assert_eq!(protocol::CONV_RING, 16);
        assert_eq!(protocol::ROW_CONV_OFFSET_K, 0);
        assert_eq!(protocol::ROW_CONV_OFFSET_V, 65_536);
        assert_eq!(protocol::ROW_CONV_OFFSET_ATTN, 131_072);
        assert_eq!(protocol::ROW_CONV_OFFSET_MLP, 278_528);
        const {
            assert!(
                protocol::PROJ_TABLE_ROWS < protocol::TABLE_POINTERS
                    && protocol::PROJ_TABLE_ROWS > protocol::PROJ_TABLE_V_OUT
            )
        };
        let header = include_str!(concat!(env!("OUT_DIR"), "/mk_protocol.h"));
        for line in [
            "#define MK_ROW_TABLE_BYTES 272\n",
            "#define MK_ROW_TABLE_ALIGN 16\n",
            "#define MK_ROW_TABLE_HEADER_BYTES 16\n",
            "#define MK_ROW_TABLE_MAX_ROWS 8\n",
            "#define MK_ROW_ENTRY_BYTES 32\n",
            "#define MK_ROW_TABLE_OFF_entries 16\n",
            "#define MK_ROW_HEADER_OFF_rows 8\n",
            "#define MK_ROW_ENTRY_OFF_plane_rows 24\n",
            "#define MK_ROW_ENTRY_OFF_window 28\n",
            "#define MK_ROW_CONV_OFFSET_MLP 278528\n",
            "#define MK_CONV_RING 16\n",
            "#define MK_PROJ_TABLE_ROWS 15\n",
            "#define FLAG_ROWS 4096u\n",
        ] {
            assert!(header.contains(line), "{line:?} is not in the header");
        }
    }

    #[test]
    fn the_expert_pair_and_its_list_have_the_layout_that_the_kernel_checks() {
        assert_eq!(size_of::<ExpertPair>(), 136);
        assert_eq!(offset_of!(ExpertPair, expert), 0);
        assert_eq!(offset_of!(ExpertPair, count), 4);
        assert_eq!(offset_of!(ExpertPair, x_row), 8);
        assert_eq!(offset_of!(ExpertPair, y_row), 40);
        assert_eq!(offset_of!(ExpertPair, weight), 72);
        assert_eq!(size_of::<ExpertPairHeader>(), protocol::EXPERT_PAIR_HEADER_BYTES);
        assert_eq!(offset_of!(ExpertPairHeader, pairs), 0);
        let header = include_str!(concat!(env!("OUT_DIR"), "/mk_protocol.h"));
        for line in [
            "#define MK_EXPERT_PAIR_BYTES 136\n",
            "#define MK_EXPERT_PAIR_HEADER_BYTES 16\n",
            "#define MK_EXPERT_PAIR_OFF_weight 72\n",
            "#define MK_EXPERT_PAIR_OFF_y_row 40\n",
            "#define MK_EXPERT_PAIR_HEADER_OFF_pairs 0\n",
        ] {
            assert!(header.contains(line), "{line:?} is not in the header");
        }
    }

    /// The drafter's params block and ring (DFlash2 design 4.3, 5.1) have the layout that `ops_drafter.cuh` reads.
    #[test]
    fn the_drafter_params_and_ring_have_the_layout_that_the_kernel_checks() {
        use protocol::DraftParams;
        assert_eq!(size_of::<DraftParams>(), 64);
        assert_eq!(align_of::<DraftParams>(), 64);
        assert_eq!(offset_of!(DraftParams, tokens), 0);
        assert_eq!(offset_of!(DraftParams, draft_pos), 32);
        assert_eq!(offset_of!(DraftParams, draft_lo), 36);
        assert_eq!(offset_of!(DraftParams, commit_pos0), 40);
        assert_eq!(offset_of!(DraftParams, commit_rows), 44);
        assert_eq!(offset_of!(DraftParams, commit_ring), 48);
        assert_eq!(offset_of!(DraftParams, draft_ring), 56);
        // 47.2 MB a slot: 5 layers x (K, V) x 8 heads x 2,304 rows x 128 x 2 bytes. The ring is a whole number of
        // attention chunks, so a chunk of positions never crosses its end.
        assert_eq!(protocol::DRAFT_RING_BYTES, 47_185_920);
        assert_eq!(protocol::DRAFT_RING_ROWS % protocol::ATTN_CHUNK_KEYS, 0);
        const { assert!(protocol::DRAFT_RING_ROWS >= 2048 + 7) };
        const { assert!(protocol::DF_KV_TABLE_INV_FREQ < protocol::TABLE_POINTERS) };
        let header = include_str!(concat!(env!("OUT_DIR"), "/mk_protocol.h"));
        for line in [
            "#define OP_DF_CTX 90u\n",
            "#define OP_DF_KV 91u\n",
            "#define MK_DRAFT_RING_ROWS 2304\n",
            "#define MK_DRAFT_PARAMS_BYTES 64\n",
            "#define MK_DRAFT_PARAMS_OFF_commit_pos0 40\n",
            "#define MK_DRAFT_PARAMS_OFF_commit_ring 48\n",
            "#define MK_DF_KV_TABLE_INV_FREQ 5\n",
        ] {
            assert!(header.contains(line), "{line:?} is not in the header");
        }
    }

    /// The draft's result block and the ops of the block (DFlash2 design 4.2, stages c2 and c3) have the layout and
    /// the numbers that `ops_drafter.cuh` reads.
    #[test]
    fn the_draft_result_and_the_block_ops_have_the_layout_that_the_kernel_checks() {
        use protocol::DraftResult;
        assert_eq!(size_of::<DraftResult>(), 64);
        assert_eq!(align_of::<DraftResult>(), 64);
        assert_eq!(offset_of!(DraftResult, tokens), 0);
        assert_eq!(offset_of!(DraftResult, status), 28);
        assert_eq!(offset_of!(DraftResult, confidence), 32);
        // The attention: 9 chunks of the context ring and one of the block's own keys.
        assert_eq!(
            protocol::DF_ATTN_CHUNKS,
            protocol::DRAFT_RING_ROWS / protocol::ATTN_CHUNK_KEYS + 1
        );
        // The top-16 chunks cover the unpadded vocabulary, and the last one is not empty.
        const { assert!(protocol::DF_TOPK_CHUNK * protocol::DF_TOPK_CHUNKS >= 200_058) };
        const { assert!(protocol::DF_TOPK_CHUNK * (protocol::DF_TOPK_CHUNKS - 1) < 200_058) };
        assert_eq!(
            protocol::FLAGS
                .iter()
                .filter(|(_, v)| v & protocol::FLAG_DF_SECOND != 0)
                .count(),
            1,
            "no other flag shares the bit of FLAG_DF_SECOND"
        );
        let header = include_str!(concat!(env!("OUT_DIR"), "/mk_protocol.h"));
        for line in [
            "#define OP_DF_CONV 92u\n",
            "#define OP_DF_QK 93u\n",
            "#define OP_DF_ATTN 94u\n",
            "#define OP_DF_SWIGLU 95u\n",
            "#define OP_DF_TOPK 96u\n",
            "#define OP_DF_SELECT 97u\n",
            "#define MK_DRAFT_RESULT_BYTES 64\n",
            "#define MK_DRAFT_RESULT_OFF_status 28\n",
            "#define MK_DRAFT_RESULT_OFF_confidence 32\n",
            "#define MK_DRAFT_BLOCK 8\n",
            "#define MK_DRAFT_HEADS 32\n",
            "#define MK_DF_TOPK_CHUNK 2048\n",
            "#define MK_DF_TOPK_CHUNKS 98\n",
            "#define MK_DF_ATTN_CHUNKS 10\n",
        ] {
            assert!(header.contains(line), "{line:?} is not in the header");
        }
    }

    #[test]
    fn the_bound_of_the_pairs_is_exact_at_one_row_and_never_below_the_most_pairs() {
        assert_eq!(protocol::expert_pair_bound(1), 8);
        assert_eq!(protocol::expert_pair_bound(2), 16);
        assert_eq!(protocol::expert_pair_bound(16), 128);
        assert_eq!(protocol::expert_pair_bound(512), 8 * 512 / 16 + 128);
        // The bound never passes the 8 pairs of one row for each row, and it grows by 1 pair for each 2 rows after
        // 128 pairs of slack.
        for rows in 1..=1024usize {
            let bound = protocol::expert_pair_bound(rows);
            assert!(
                bound <= 8 * rows && bound <= 8 * rows / 16 + 128,
                "rows {rows}: bound {bound}"
            );
        }
    }

    #[test]
    fn the_header_of_the_kernel_comes_from_the_protocol() {
        let header = include_str!(concat!(env!("OUT_DIR"), "/mk_protocol.h"));
        let all = protocol::OPCODES
            .iter()
            .chain(protocol::PROBE_READ_VARIANTS)
            .chain(protocol::PROBE_MMA_KINDS)
            .chain(protocol::FLAGS);
        for (name, value) in all {
            assert!(
                header.contains(&format!("#define {name} {value}u\n")),
                "{name} is not in the header"
            );
        }
        assert!(header.contains("#define OP_COPY 21u\n"));
        assert!(header.contains("#define OP_HALT 255u\n"));
        assert!(header.contains("#define MK_DESC_BYTES 128\n"));
        assert!(header.contains("#define MK_DESC_OFF_a 32\n"));
        assert!(header.contains("#define MK_DESC_OFF_layer 108\n"));
        assert!(header.contains("#define MK_DESC_OFF_p3 124\n"));
        assert!(header.contains("#define MK_STATS_OFF_exec_ns 16\n"));
        assert!(header.contains("#define MK_PROFILE_WORDS 3u\n"));
        assert!(header.contains("#define MK_PROBE_ITEM_BYTES 32768\n"));
        assert!(header.contains("#define OP_PROBE_READ 230u\n"));
        assert!(header.contains("#define PROBE_READ_SMEM_BULK 4u\n"));
        assert!(header.contains("#define PROBE_MMA_MXFP8 2u\n"));
    }

    #[test]
    fn the_probe_smem_size_holds_the_stages_and_their_barriers() {
        assert_eq!(protocol::probe_smem_bytes(2), 2 * 16384 + 256);
        assert_eq!(protocol::probe_smem_bytes(6), 6 * 16384 + 256);
        let bytes = protocol::probe_smem_bytes(3);
        assert!(bytes >= 3 * protocol::PROBE_STAGE_BYTES + 3 * 8 && bytes.is_multiple_of(256));
    }

    #[test]
    fn opcodes_and_flags_are_distinct() {
        for table in [
            protocol::OPCODES,
            protocol::PROBE_READ_VARIANTS,
            protocol::PROBE_SMEM_VARIANTS,
            protocol::PROBE_MMA_KINDS,
            protocol::FLAGS,
        ] {
            for (i, (name, value)) in table.iter().enumerate() {
                assert!(
                    table[..i].iter().all(|(other, v)| v != value && other != name),
                    "{name} = {value} repeats an earlier entry"
                );
            }
        }
    }

    #[test]
    fn each_opcode_sits_in_the_range_of_its_lane() {
        let lanes: [(&str, std::ops::RangeInclusive<u16>, &[&str]); 6] = [
            ("dense, lane D", 40..=49, &["OP_MATMUL_BF16", "OP_PROJ", "OP_OUT_MIX"]),
            (
                "MoE, lane M",
                50..=69,
                &[
                    "OP_QUANT_NVFP4",
                    "OP_QUANT_MXFP8",
                    "OP_EXPERT_NVFP4",
                    "OP_EXPERT_MXFP8",
                    "OP_ROUTE",
                ],
            ),
            (
                "rows, lane R",
                70..=79,
                &["OP_EMBED", "OP_MIX", "OP_GATE_DOWN", "OP_GATE_UP", "OP_MIX_OUT"],
            ),
            ("attention, lane A", 80..=89, &["OP_ATTN"]),
            (
                "drafter, lane F",
                90..=99,
                &[
                    "OP_DF_CTX",
                    "OP_DF_KV",
                    "OP_DF_CONV",
                    "OP_DF_QK",
                    "OP_DF_ATTN",
                    "OP_DF_SWIGLU",
                    "OP_DF_TOPK",
                    "OP_DF_SELECT",
                ],
            ),
            ("shared", 0..=39, &["OP_NOP", "OP_COPY"]),
        ];
        let mut named = 0;
        for (lane, range, names) in &lanes {
            for name in *names {
                let value = protocol::OPCODES
                    .iter()
                    .find(|(known, _)| known == name)
                    .unwrap_or_else(|| panic!("{name} is not in the table of the opcodes"))
                    .1;
                assert!(
                    range.contains(&value),
                    "{name} = {value} is outside the range of {lane}"
                );
                named += 1;
            }
        }
        // Every opcode of the table is in a lane, or it is the halt, a probe or a test opcode (230 and up).
        for (name, value) in protocol::OPCODES {
            let in_lane = lanes
                .iter()
                .any(|(_, range, names)| range.contains(value) && names.contains(name));
            assert!(in_lane || *value >= 230, "{name} = {value} is in no lane");
        }
        assert_eq!(named, 24);
    }

    #[test]
    fn each_flag_is_one_bit_and_no_two_flags_share_a_bit() {
        let mut seen = 0u16;
        for (name, value) in protocol::FLAGS {
            assert_eq!(value.count_ones(), 1, "{name} = {value:#x} is not one bit");
            assert_eq!(seen & value, 0, "{name} = {value:#x} shares a bit with an earlier flag");
            seen |= value;
        }
        for name in ["FLAG_NORM", "FLAG_PAIRS", "FLAG_UP", "FLAG_DOWN"] {
            assert!(
                protocol::FLAGS.iter().any(|(known, _)| *known == name),
                "{name} is not in the table"
            );
        }
        assert_eq!(protocol::FLAG_NORM, 1 << 3);
        assert_eq!(protocol::FLAG_PAIRS, 1 << 5);
    }

    #[test]
    fn match_addresses_maps_case_insensitively_and_refuses_duplicates_and_missing() {
        let cards = vec!["0000:0a:00.0".to_owned(), "0000:08:00.0".to_owned()];
        assert_eq!(match_addresses(&cards, &["0000:0A:00.0".to_owned()]).unwrap(), vec![0]);
        let dup = match_addresses(&cards, &["0000:0a:00.0".to_owned(), "0000:0A:00.0".to_owned()]).unwrap_err();
        assert!(dup.contains("twice"), "{dup}");
        let missing = match_addresses(&cards, &["0000:99:00.0".to_owned()]).unwrap_err();
        assert!(missing.contains("0000:99:00.0"), "{missing}");
    }

    #[test]
    fn test_cards_parser_checks_format_duplicates_and_count() {
        assert!(test_cards::parse(None, 1).is_err());
        assert!(test_cards::parse(Some("not-a-pci"), 1).is_err());
        assert!(test_cards::parse(Some("0000:0a:00.0,0000:0a:00.0"), 2).is_err());
        assert!(test_cards::parse(Some("0000:0a:00.0"), 2).is_err());
        assert_eq!(
            test_cards::parse(Some("0000:0A:00.0"), 1).unwrap(),
            vec!["0000:0a:00.0".to_owned()]
        );
    }

    #[test]
    fn safetensors_header_parses_valid_and_refuses_truncated_or_oob() {
        let dir = std::env::temp_dir().join(format!("nagaya-mk-cuda-st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // Valid safetensors file with 1 tensor of 8 bytes.
        let valid_path = dir.join("valid.safetensors");
        let header = br#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        std::fs::write(&valid_path, &bytes).unwrap();
        let parsed = SafeTensorsHeader::read(&valid_path).unwrap();
        assert_eq!(parsed.tensors["w"].nbytes, 8);
        assert_eq!(parsed.tensors["w"].shape, vec![2]);

        // Truncated file (< 8 bytes).
        let trunc_path = dir.join("trunc.safetensors");
        std::fs::write(&trunc_path, b"123").unwrap();
        assert!(SafeTensorsHeader::read(&trunc_path).is_err());

        // Out-of-bounds offset.
        let oob_path = dir.join("oob.safetensors");
        let oob_header = br#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
        let mut oob = (oob_header.len() as u64).to_le_bytes().to_vec();
        oob.extend_from_slice(oob_header);
        oob.extend_from_slice(&[0u8; 8]);
        std::fs::write(&oob_path, &oob).unwrap();
        assert!(SafeTensorsHeader::read(&oob_path).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn compiled_cubins_are_distinct_elf_modules() {
        assert!(!NVCC_VERSION.is_empty());
        assert!(
            INKLING2_CUBIN.len() > 4096,
            "INKLING2_CUBIN holds {} bytes",
            INKLING2_CUBIN.len()
        );
        assert_eq!(&INKLING2_CUBIN[..4], b"\x7fELF");
        assert!(
            INKLING2_PROFILE_CUBIN.len() > 4096,
            "INKLING2_PROFILE_CUBIN holds {} bytes",
            INKLING2_PROFILE_CUBIN.len()
        );
        assert_eq!(&INKLING2_PROFILE_CUBIN[..4], b"\x7fELF");
        assert_ne!(INKLING2_CUBIN, INKLING2_PROFILE_CUBIN);
    }
}

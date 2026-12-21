//! The trunk cubins do not move when the drafter's source and opcodes are added (DFlash2 design 4.3, the gate of stage
//! c1). The hash of the cubin of the cache format and of its block cubin is in the identity (`cubin_blake3`,
//! `block_cubin_blake3`), so a moved byte empties the stores: it must be an identity change on purpose, never a side
//! effect of the drafter (`MK_DRAFTER` changes only the drafter cubin).
//!
//! The pins are the blake3 of the cubins that `nvcc` [`PINNED_NVCC`] built from branch `gb10-c0` at c9879395, the base
//! of stage c1. The build has no `-lineinfo` (`nagaya-mk-cuda/build.rs`), so the same code gives the same bytes. An
//! intended change of a trunk kernel updates the pins in its own commit, with the identity change in its message.
//! Another `nvcc` gives other bytes, so the test refuses to compare and says so.
//!
//! `cargo test -p nagaya-mk-inkling2-sm121 --features cuda --test cubin_pins` (no GPU needed; the real `nvcc`).

#![cfg(feature = "cuda")]

use nagaya_mk_cuda::NVCC_VERSION;
use nagaya_mk_cuda::attn::CacheFormat;
use nagaya_mk_cuda::repack::DenseFormat;

/// The `nvcc` whose bytes the pins are.
const PINNED_NVCC: &str = "Build cuda_13.2.r13.2/compiler.37953736_0";

/// (cache format, dense format, blake3 of the cubin, blake3 of the block cubin).
const PINS: [(CacheFormat, DenseFormat, &str, &str); 6] = [
    (
        CacheFormat::F32,
        DenseFormat::Bf16,
        "452a793e6ed12a0d9bdd8650d6afcf9bcd4c892adfde9a2fcd04383e10eb9239",
        "ed41d5830b9326bbee71aacce28b7d947fd62e020a981bbff49e1048c759aaf5",
    ),
    (
        CacheFormat::Bf16,
        DenseFormat::Bf16,
        "269e021ecd3a40afc0a1beb35554a73b100d0a9216aecefa14e11fc6aa7eb13e",
        "0dcc15dd92f0046a77346d55194b592b7e23f51d26cd69393db49d243e1ef08c",
    ),
    (
        CacheFormat::E4m3,
        DenseFormat::Bf16,
        "64889bfe35d45ed38f3bca7e8cc72a63015b6cc8d1550ebba76033e41f714c3b",
        "2dcb438918cbd63998ba21751c1b7c45da413753f3dcf2169c369ae5c99069b0",
    ),
    (
        CacheFormat::F32,
        DenseFormat::Mxfp8,
        "3aeb26cd3cbc6ee2e391adf213b95ed5e4f88aea248645df47d107e18f6e651a",
        "23c872d00c6d86b2f989851fc67d4463ea1c4e22dcbf9134c7e097de5d070180",
    ),
    (
        CacheFormat::Bf16,
        DenseFormat::Mxfp8,
        "d77b9f4ea5f20bb66802814ffb15c8dc7e64672a2d8d0d7bfdcc525988d8bbe6",
        "6217dcb2698105ab20ea767469f7ae688f61c8173544c0752d62b97229f1b909",
    ),
    (
        CacheFormat::E4m3,
        DenseFormat::Mxfp8,
        "7db7b19327ad4f7db18809ec2af838166f48ec2b599d02f27fde2c4e14071fdd",
        "0a2724068d04e3b41ee7a9959f51a205f15d5655516cc514f18b487beecc5f53",
    ),
];

#[test]
fn the_trunk_cubins_keep_their_bytes() {
    assert_eq!(
        NVCC_VERSION, PINNED_NVCC,
        "the pins are the bytes of {PINNED_NVCC}, and this build used {NVCC_VERSION}. Build with that nvcc, or pin the \
         hashes of this one from a build of the base commit"
    );
    let mut moved = Vec::new();
    for (cache, dense, want, want_block) in PINS {
        let got = blake3::hash(cache.cubin_for(dense)).to_hex().to_string();
        let got_block = blake3::hash(cache.block_cubin_for(dense)).to_hex().to_string();
        println!("({cache:?}, {dense:?}, \"{got}\", \"{got_block}\"),");
        if got != want {
            moved.push(format!("the cubin of {cache:?} {dense:?}"));
        }
        if got_block != want_block {
            moved.push(format!("the block cubin of {cache:?} {dense:?}"));
        }
    }
    assert!(
        moved.is_empty(),
        "these trunk cubins changed bytes: {}. The hash is in the identity, so this empties the stores. A drafter change \
         must not reach them (put it under MK_DRAFTER); an intended kernel change updates the pins here and names the \
         identity change in its commit",
        moved.join(", ")
    );
}

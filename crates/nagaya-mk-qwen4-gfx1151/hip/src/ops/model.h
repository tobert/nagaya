// SPDX-License-Identifier: MIT
// Qwen4-35B-A3B-FP8 (qwen4_moe) text dimensions, from config.json.
#pragma once
#include <cstdint>

namespace qwen4::model {
constexpr uint32_t kLayers = 40;
constexpr uint32_t kEmbd = 2048;
constexpr uint32_t kHc = 4;                     // hyper-connection streams
constexpr uint32_t kHcDim = kHc * kEmbd;        // 8192
constexpr uint32_t kHcRank = 256;
constexpr uint32_t kVocab = 248320;
constexpr float kRmsEps = 1e-6f;
// attention (QSA) layers: il % 4 == 3 (10 layers)
constexpr uint32_t kHeads = 16, kKvHeads = 2, kHeadDim = 256, kRopeDims = 64;
constexpr float kRopeTheta = 1e7f;
constexpr uint32_t kIdxHeads = 4, kIdxDim = 128, kIdxRatio = 4, kIdxBudget = 2048;
// gated DeltaNet layers (30 layers)
constexpr uint32_t kGdnKHeads = 16, kGdnVHeads = 32, kGdnKDim = 128, kGdnVDim = 128, kGdnConv = 4;
constexpr uint32_t kGdnKeyDim = kGdnKHeads * kGdnKDim;               // 2048
constexpr uint32_t kGdnValDim = kGdnVHeads * kGdnVDim;               // 4096
constexpr uint32_t kGdnConvDim = 2 * kGdnKeyDim + kGdnValDim;        // 8192
// MoE
constexpr uint32_t kExperts = 256, kTopK = 8, kFf = 512, kFfShared = 512;
// PLE (0-indexed layer 1 only; config ple_layer_ids = [2])
constexpr uint32_t kPleLayer = 1, kPleHeads = 16, kPleHeadDim = 128, kPleConv = 4, kPleDilation = 3;
constexpr uint32_t kPleEos = 248044;
constexpr uint32_t kMaxPassTokens = 256;
constexpr uint32_t kMaxContext = 1048576;
inline constexpr bool is_attn_layer(uint32_t il) { return il % 4 == 3; }
}  // namespace qwen4::model

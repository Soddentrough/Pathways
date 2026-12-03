#pragma once
// Upways 5.0 Turbo Variant H INT8 Neural Reconstructor Weight Layout Metadata (52,264 active params, 66,912 B).
// Matches Upways/upways/export.py & Upways/checkpoints/upways_v5t_weights_int8.hpp strictly 1:1.

#include <cstddef>
#include <cstdint>

namespace upways_v5t {

inline constexpr size_t INT8_WEIGHT_BYTES = 48384u;
inline constexpr size_t FP32_WEIGHT_BYTES = 18528u;
inline constexpr size_t TOTAL_WEIGHT_BYTES = 66912u;
inline constexpr size_t TOTAL_WEIGHT_BUFFER_SIZE = 66912u;
inline constexpr size_t INT8_WEIGHT_SECTION_OFFSET = 0u;
inline constexpr size_t INT8_WEIGHT_SECTION_BYTES = 48384u;
inline constexpr size_t FP32_WEIGHT_SECTION_OFFSET = 48384u;
inline constexpr size_t FP32_WEIGHT_SECTION_BYTES = 18528u;
inline constexpr size_t TOTAL_PARAMETER_COUNT = 52264u;
inline constexpr size_t ACTIVE_PARAMETER_COUNT = 52264u;

// Pointwise 1x1 16x16 col-major tile offsets (in uint32 elements within 48,384 B INT8 section)
inline constexpr uint32_t U32_WT_RAD_ENC2_PW   = 0u;      // 16  -> 32
inline constexpr uint32_t U32_WT_GUIDE_ENC2_PW = 128u;    // 16  -> 16
inline constexpr uint32_t U32_WT_ENC2_PW2      = 192u;    // 48  -> 48
inline constexpr uint32_t U32_WT_ENC3_PW       = 768u;    // 48  -> 96
inline constexpr uint32_t U32_WT_BOT_PW1       = 1920u;   // 96  -> 96
inline constexpr uint32_t U32_WT_BOT_PW2       = 4224u;   // 96  -> 96
inline constexpr uint32_t U32_WT_KHEAD_L3      = 6528u;   // 96  -> 32
inline constexpr uint32_t U32_WT_DEC2_UP_PW    = 7296u;   // 144 -> 48
inline constexpr uint32_t U32_WT_DEC2_PW       = 9024u;   // 48  -> 48
inline constexpr uint32_t U32_WT_KHEAD_L2      = 9600u;   // 48  -> 16
inline constexpr uint32_t U32_WT_DEC1_PW       = 9792u;   // 80  -> 32
inline constexpr uint32_t U32_WT_DEN_HEAD      = 10432u;  // 32  -> 64
inline constexpr uint32_t U32_WT_SR_PW1        = 10944u;  // 48  -> 32
inline constexpr uint32_t U32_WT_SR_PW2        = 11328u;  // 32  -> 32
inline constexpr uint32_t U32_WT_SR_HEAD       = 11584u;  // 32  -> 64

} // namespace upways_v5t

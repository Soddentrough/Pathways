#pragma once
// Upways v6.4 ("GenSS-RT-v6.4") Neural Reconstructor Weight Layout Metadata (739,120 params, 866,112 B).
// Matches Upways/upways/export.py constants strictly 1:1.

#include <cstddef>
#include <cstdint>

namespace upways_v6 {

inline constexpr size_t ACTIVE_PARAMETER_COUNT = 739120u;

inline constexpr size_t S1_Q8_BYTES            = 10496u;
inline constexpr size_t S2ENC_Q8_BYTES         = 11264u;
inline constexpr size_t S2DEC_Q8_BYTES         = 8448u;
inline constexpr size_t S3_Q8_BYTES            = 614400u;
inline constexpr size_t Q8_WEIGHT_BYTES        = S1_Q8_BYTES + S2ENC_Q8_BYTES + S2DEC_Q8_BYTES + S3_Q8_BYTES; // 644,608 B

inline constexpr size_t S1_FP32_BYTES          = 8064u;
inline constexpr size_t S2ENC_FP32_BYTES       = 8320u;
inline constexpr size_t S2DEC_FP32_BYTES       = 4736u;
inline constexpr size_t S3_FP32_BYTES          = 39424u;
inline constexpr size_t S2L0_FP32_BYTES        = 3120u;
inline constexpr size_t S4_FP32_BYTES          = 1296u;
inline constexpr size_t FP32_WEIGHT_BYTES      = S1_FP32_BYTES + S2ENC_FP32_BYTES + S2DEC_FP32_BYTES + S3_FP32_BYTES + S2L0_FP32_BYTES + S4_FP32_BYTES; // 64,960 B

inline constexpr size_t ADALN_FP16_PARAMS      = 78272u;
inline constexpr size_t ADALN_FP16_BYTES       = ADALN_FP16_PARAMS * 2u; // 156,544 B
inline constexpr size_t TOTAL_WEIGHT_BYTES     = Q8_WEIGHT_BYTES + FP32_WEIGHT_BYTES + ADALN_FP16_BYTES; // 866,112 B

inline constexpr uint32_t BYTE_S1_Q8           = 0u;
inline constexpr uint32_t BYTE_S2ENC_Q8        = 10496u;
inline constexpr uint32_t BYTE_S2DEC_Q8        = 21760u;
inline constexpr uint32_t BYTE_S3_Q8           = 30208u;
inline constexpr uint32_t BYTE_S1_FP32         = 644608u;
inline constexpr uint32_t BYTE_S2ENC_FP32      = 652672u;
inline constexpr uint32_t BYTE_S2DEC_FP32      = 660992u;
inline constexpr uint32_t BYTE_S3_FP32         = 665728u;
inline constexpr uint32_t BYTE_S2L0_FP32       = 705152u;
inline constexpr uint32_t BYTE_S4_FP32         = 708272u;
inline constexpr uint32_t BYTE_ADALN_FP16      = 709568u;

static_assert(Q8_WEIGHT_BYTES == 644608u, "Q8_WEIGHT_BYTES must be 644,608 B");
static_assert(FP32_WEIGHT_BYTES == 64960u, "FP32_WEIGHT_BYTES must be 64,960 B");
static_assert(ADALN_FP16_BYTES == 156544u, "ADALN_FP16_BYTES must be 156,544 B");
static_assert(TOTAL_WEIGHT_BYTES == 866112u, "TOTAL_WEIGHT_BYTES must be 866,112 B");
static_assert(BYTE_S2ENC_Q8 == BYTE_S1_Q8 + S1_Q8_BYTES);
static_assert(BYTE_S2DEC_Q8 == BYTE_S2ENC_Q8 + S2ENC_Q8_BYTES);
static_assert(BYTE_S3_Q8 == BYTE_S2DEC_Q8 + S2DEC_Q8_BYTES);
static_assert(BYTE_S1_FP32 == BYTE_S3_Q8 + S3_Q8_BYTES);
static_assert(BYTE_S2ENC_FP32 == BYTE_S1_FP32 + S1_FP32_BYTES);
static_assert(BYTE_S2DEC_FP32 == BYTE_S2ENC_FP32 + S2ENC_FP32_BYTES);
static_assert(BYTE_S3_FP32 == BYTE_S2DEC_FP32 + S2DEC_FP32_BYTES);
static_assert(BYTE_S2L0_FP32 == BYTE_S3_FP32 + S3_FP32_BYTES);
static_assert(BYTE_S4_FP32 == BYTE_S2L0_FP32 + S2L0_FP32_BYTES);
static_assert(BYTE_ADALN_FP16 == BYTE_S4_FP32 + S4_FP32_BYTES);
static_assert(BYTE_ADALN_FP16 + ADALN_FP16_BYTES == TOTAL_WEIGHT_BYTES);

} // namespace upways_v6

#pragma once

#include "gguf.hpp"
#include "m4_pool.hpp"

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <vector>

namespace qwen4m4 {

constexpr int QK_K = 256;
constexpr int K_SCALE_SIZE = 12;
constexpr int QK5_0 = 32;
constexpr int QK6_0 = 32;
constexpr int QK8_0 = 32;

#pragma pack(push, 1)
struct BlockQ3_K {
    uint8_t hmask[QK_K / 8]; // 32
    uint8_t qs[QK_K / 4];    // 64
    uint8_t scales[12];      // 12
    uint16_t d;              // 2 -> total 110 bytes
};

struct BlockQ4_K {
    uint16_t d;                    // 2
    uint16_t dmin;                 // 2
    uint8_t scales[K_SCALE_SIZE];  // 12
    uint8_t qs[QK_K / 2];          // 128 -> total 144 bytes
};

struct BlockQ5_0 {
    uint16_t d;              // 2
    uint8_t qh[4];           // 4
    uint8_t qs[QK5_0 / 2];   // 16 -> total 22 bytes
};

struct BlockQ6_K {
    uint8_t ql[QK_K / 2];      // 128
    uint8_t qh[QK_K / 4];      // 64
    int8_t  scales[QK_K / 16]; // 16
    uint16_t d;                // 2 -> total 210 bytes
};

struct BlockQ6_0 {
    uint16_t d;
    uint8_t qh[QK6_0 / 4]; // 8
    uint8_t qs[QK6_0 / 2]; // 16 -> total 26 bytes
};

struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[QK8_0]; // 34 bytes
};

struct BlockQ8_K {
    float   d;
    float   sum;
    int8_t  qs[QK_K];
    int16_t bsums[QK_K / 16]; // 16 -> 296 bytes
};
#pragma pack(pop)

static_assert(sizeof(BlockQ3_K) == 110, "BlockQ3_K size mismatch");
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K size mismatch");
static_assert(sizeof(BlockQ5_0) == 22,  "BlockQ5_0 size mismatch");
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K size mismatch");
static_assert(sizeof(BlockQ6_0) == 26,  "BlockQ6_0 size mismatch");
static_assert(sizeof(BlockQ8_0) == 34,  "BlockQ8_0 size mismatch");
static_assert(sizeof(BlockQ8_K) == 296, "BlockQ8_K size mismatch");

inline float fp16_to_fp32(uint16_t h) {
    __fp16 f16;
    std::memcpy(&f16, &h, sizeof(uint16_t));
    return static_cast<float>(f16);
}

inline uint16_t fp32_to_fp16(float f) {
    __fp16 f16 = static_cast<__fp16>(f);
    uint16_t h;
    std::memcpy(&h, &f16, sizeof(uint16_t));
    return h;
}

inline float bf16_to_fp32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

inline uint16_t fp32_to_bf16(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(float));
    uint32_t lsb = (b >> 16) & 1u;
    b += 0x7FFFu + lsb;
    return static_cast<uint16_t>(b >> 16);
}

void dequant_row_q3_K(const BlockQ3_K* x, float* y, int64_t k);
void dequant_row_q4_K(const BlockQ4_K* x, float* y, int64_t k);
void dequant_row_q5_0(const BlockQ5_0* x, float* y, int64_t k);
void dequant_row_q6_K(const BlockQ6_K* x, float* y, int64_t k);
void dequant_row_q6_0(const BlockQ6_0* x, float* y, int64_t k);
void dequant_row_bf16(const uint16_t* x, float* y, int64_t k);
void dequant_row_f16(const uint16_t* x, float* y, int64_t k);
void quantize_row_f16(const float* x, uint16_t* y, int64_t k);

void quantize_row_q8_K_scalar(const float* x, BlockQ8_K* y, int64_t k);
void quantize_row_q8_K(const float* x, BlockQ8_K* y, int64_t k);

float vec_dot_q3_K_q8_K(const BlockQ3_K* x, const BlockQ8_K* y, int64_t k);
float vec_dot_q4_K_q8_K(const BlockQ4_K* x, const BlockQ8_K* y, int64_t k);
float vec_dot_q6_K_q8_K(const BlockQ6_K* x, const BlockQ8_K* y, int64_t k);
float vec_dot_bf16_f32(const uint16_t* w, const float* x, int64_t k);
float vec_dot_f32(const float* x, const float* y, int64_t k);

void gemv_4rows_q3_K(const BlockQ3_K* row0, const BlockQ8_K* y, int64_t nb, float out[4]);
void gemv_4rows_q4_K(const BlockQ4_K* row0, const BlockQ8_K* y, int64_t nb, float out[4]);
void gemv_4rows_q6_K(const BlockQ6_K* row0, const BlockQ8_K* y, int64_t nb, float out[4]);
void gemv_4rows_bf16(const uint16_t* row0, const float* x, int64_t cols, float out[4]);

void gemm_4rows_tokens(TensorType tp,
                       const void* row0_ptr,
                       const BlockQ8_K* const* q8_ptrs,
                       int n_tok,
                       int64_t cols,
                       float* out_stride4);

inline float dot_row_q8(TensorType tp, const void* row_ptr, const BlockQ8_K* q8, const float* x_f32, int64_t cols) {
    if (tp == TensorType::Q4_K) return vec_dot_q4_K_q8_K(static_cast<const BlockQ4_K*>(row_ptr), q8, cols);
    if (tp == TensorType::Q6_K) return vec_dot_q6_K_q8_K(static_cast<const BlockQ6_K*>(row_ptr), q8, cols);
    if (tp == TensorType::Q3_K) return vec_dot_q3_K_q8_K(static_cast<const BlockQ3_K*>(row_ptr), q8, cols);
    if (tp == TensorType::BF16) return vec_dot_bf16_f32(static_cast<const uint16_t*>(row_ptr), x_f32, cols);
    if (tp == TensorType::F32)  return vec_dot_f32(static_cast<const float*>(row_ptr), x_f32, cols);
    return 0.0f;
}

inline void dot_4rows_q8(TensorType tp, const void* row0_ptr, const BlockQ8_K* q8, int64_t cols, float out[4]) {
    const int64_t nb = cols / QK_K;
    if (tp == TensorType::Q4_K) {
        gemv_4rows_q4_K(static_cast<const BlockQ4_K*>(row0_ptr), q8, nb, out);
    } else if (tp == TensorType::Q6_K) {
        gemv_4rows_q6_K(static_cast<const BlockQ6_K*>(row0_ptr), q8, nb, out);
    } else if (tp == TensorType::Q3_K) {
        gemv_4rows_q3_K(static_cast<const BlockQ3_K*>(row0_ptr), q8, nb, out);
    }
}

void matvec_quant(M4ThreadPool& pool,
                  const TensorInfo& W,
                  const BlockQ8_K* x_q8,
                  const float* x_f32,
                  float* y_out);

struct MatVecTarget {
    const TensorInfo* W;
    float* y_out;
};

void matvec_multi_quant(M4ThreadPool& pool,
                        const MatVecTarget* targets,
                        int n_targets,
                        const BlockQ8_K* x_q8,
                        const float* x_f32);

void matmul_quant(M4ThreadPool& pool,
                  const TensorInfo& W,
                  const float* X,
                  const BlockQ8_K* X_q8,
                  float* Y,
                  int64_t n_tokens,
                  std::vector<float>& scratch);

// GQA shared-KV-head native FP16 attention kernels (loads each K/V token ONCE for 8 query heads!)
void k_dot_8q_f16(const uint16_t* k_row, const float* q8_base, int64_t q_head_stride, int64_t head_dim, float out_dots[8]);
void v_mad_8q_f16(float* o8_base, int64_t o_head_stride, const float weights[8], const uint16_t* v_row, int64_t head_dim);
float vec_dot_f32_f16(const float* q, const uint16_t* k_row, int64_t head_dim);

// Hardware-accelerated vector exp via Apple Accelerate vvexpf (dst y = exp(src x))
void vec_exp_f32(const float* x, float* y, int n);

// Apple AMX sgemm wrappers for multi-token GQA attention
void sgemm_nt(int M, int N, int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc, float alpha = 1.0f, float beta = 0.0f);
void sgemm_nn(int M, int N, int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc, float alpha = 1.0f, float beta = 0.0f);

bool verify_quant_kernels();

} // namespace qwen4m4

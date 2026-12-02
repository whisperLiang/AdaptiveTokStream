// Deterministic Reference & Entropy Core (DREC) CUDA kernels.
// Exact INT16 fixed-point arithmetic using PTX mma.sync.aligned.m16n8k32 s8/u8 limbs.
// All 4D NHWC kernels respect channel-sliced row strides (stride(3) >= C).

#include "drec_kernels.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

namespace {

const int16_t* g_wsilu_lut_dev = nullptr;
at::Tensor g_wsilu_lut_holder;
const uint8_t* g_scale_lut_dev[16] = { nullptr };
at::Tensor g_scale_lut_holders[16];

inline int check_nhwc_stride(const at::Tensor& t, const char* name)
{
    TORCH_CHECK(t.dim() == 4 && t.size(0) == 1, name, " must be [1, C, H, W]");
    const int64_t C = t.size(1);
    const int64_t W = t.size(3);
    const int64_t s1 = t.stride(1);
    const int64_t s2 = t.stride(2);
    const int64_t s3 = t.stride(3);
    TORCH_CHECK(s1 == 1 || C == 1, name, " must have contiguous channel stride");
    TORCH_CHECK(s3 >= C && (t.size(2) == 1 || s2 == W * s3), name, " must be NHWC (optionally channel-sliced)");
    return static_cast<int>(s3);
}

__device__ __forceinline__ int16_t clamp_i16(int64_t v)
{
    if (v > 32767LL) return 32767;
    if (v < -32768LL) return -32768;
    return static_cast<int16_t>(v);
}

__device__ __forceinline__ int64_t rne_shift_i64(int64_t val, int shift)
{
    if (shift == 0) return val;
    if (shift < 0) return val << (-shift);
    const int64_t q = val >> shift;
    const int64_t r = val - (q << shift);
    const int64_t half = 1LL << (shift - 1);
    const int64_t inc = (r > half) || ((r == half) && ((q & 1LL) != 0));
    return q + inc;
}

__device__ __forceinline__ int32_t align_shift_i32(int16_t val, int b_src, int b_dst)
{
    const int diff = b_src - b_dst;
    if (diff == 0) return static_cast<int32_t>(val);
    if (diff < 0) return static_cast<int32_t>(val) << (-diff);
    return static_cast<int32_t>(rne_shift_i64(static_cast<int64_t>(val), diff));
}

__device__ __forceinline__ int32_t eval_wsilu_i32(
    int64_t acc_i64, int shift_q13, int shift_out, int b_out, const int16_t* __restrict__ wsilu_lut)
{
    const int64_t u_q13 = rne_shift_i64(acc_i64, shift_q13);
    if (u_q13 <= -32768LL) {
        return 0;
    }
    if (u_q13 >= 32767LL) {
        return static_cast<int32_t>(clamp_i16(rne_shift_i64(acc_i64, shift_out)));
    }
    const int16_t w_q13 = __ldg(&wsilu_lut[static_cast<int>(u_q13) + 32768]);
    if (b_out <= 13) {
        return static_cast<int32_t>(rne_shift_i64(static_cast<int64_t>(w_q13), 13 - b_out));
    }
    return static_cast<int32_t>(clamp_i16(static_cast<int64_t>(w_q13) << (b_out - 13)));
}

// PTX mma.sync.aligned.m16n8k32 wrappers for all 4 (s8/u8) limb combinations
__device__ __forceinline__ void mma_m16n8k32_s8_s8(
    int32_t d[4], const uint32_t a[4], const uint32_t b[2], const int32_t c[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

__device__ __forceinline__ void mma_m16n8k32_s8_u8(
    int32_t d[4], const uint32_t a[4], const uint32_t b[2], const int32_t c[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

__device__ __forceinline__ void mma_m16n8k32_u8_s8(
    int32_t d[4], const uint32_t a[4], const uint32_t b[2], const int32_t c[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

__device__ __forceinline__ void mma_m16n8k32_u8_u8(
    int32_t d[4], const uint32_t a[4], const uint32_t b[2], const int32_t c[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

template <DrecEpilogue EPILOGUE>
__global__ __launch_bounds__(256, 2) void drec_conv1x1_mma_kernel(
    const int16_t* __restrict__ A,
    const int8_t* __restrict__ B_hi,
    const uint8_t* __restrict__ B_lo,
    const int64_t* __restrict__ bias_i64,
    const int8_t* __restrict__ shift_out,
    const int8_t* __restrict__ shift_q13,
    const int16_t* __restrict__ wsilu_lut,
    const int16_t* __restrict__ sc1,
    const int16_t* __restrict__ sc2,
    const int16_t* __restrict__ quant,
    int16_t* __restrict__ out,
    const int M, const int N, const int K,
    const int stride_A, const int stride_out, const int stride_sc1, const int stride_sc2,
    const int b_out, const int b_sc1, const int b_sc2, const int b_q_shift)
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int SMEM_WORDS = 9;

    __shared__ uint32_t sA_hi[BM][SMEM_WORDS];
    __shared__ uint32_t sA_lo[BM][SMEM_WORDS];
    __shared__ uint32_t sB_hi[BN][SMEM_WORDS];
    __shared__ uint32_t sB_lo[BN][SMEM_WORDS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 2;
    const int warp_n = warp_id & 3;

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;

    int32_t acc_hh[2][2][4];
    int32_t acc_hl[2][2][4];
    int32_t acc_lh[2][2][4];
    int32_t acc_ll[2][2][4];

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc_hh[mi][ni][r] = 0;
                acc_hl[mi][ni][r] = 0;
                acc_lh[mi][ni][r] = 0;
                acc_ll[mi][ni][r] = 0;
            }
        }
    }

    const int ld_word = tid & 7;
    const int ld_row0 = tid >> 3;
    const int ld_row1 = ld_row0 + 32;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int gm0 = block_m + ld_row0;
        const int gm1 = block_m + ld_row1;
        const int gk = k0 + (ld_word << 2);

        if (gm0 < M) {
            const uint2 raw = *reinterpret_cast<const uint2*>(&A[static_cast<int64_t>(gm0) * stride_A + gk]);
            sA_lo[ld_row0][ld_word] = __byte_perm(raw.x, raw.y, 0x6420);
            sA_hi[ld_row0][ld_word] = __byte_perm(raw.x, raw.y, 0x7531);
        } else {
            sA_lo[ld_row0][ld_word] = 0u;
            sA_hi[ld_row0][ld_word] = 0u;
        }

        if (gm1 < M) {
            const uint2 raw = *reinterpret_cast<const uint2*>(&A[static_cast<int64_t>(gm1) * stride_A + gk]);
            sA_lo[ld_row1][ld_word] = __byte_perm(raw.x, raw.y, 0x6420);
            sA_hi[ld_row1][ld_word] = __byte_perm(raw.x, raw.y, 0x7531);
        } else {
            sA_lo[ld_row1][ld_word] = 0u;
            sA_hi[ld_row1][ld_word] = 0u;
        }

        const int gn0 = block_n + ld_row0;
        const int gn1 = block_n + ld_row1;
        if (gn0 < N) {
            sB_hi[ld_row0][ld_word] = *reinterpret_cast<const uint32_t*>(&B_hi[static_cast<int64_t>(gn0) * K + gk]);
            sB_lo[ld_row0][ld_word] = *reinterpret_cast<const uint32_t*>(&B_lo[static_cast<int64_t>(gn0) * K + gk]);
        } else {
            sB_hi[ld_row0][ld_word] = 0u;
            sB_lo[ld_row0][ld_word] = 0u;
        }

        if (gn1 < N) {
            sB_hi[ld_row1][ld_word] = *reinterpret_cast<const uint32_t*>(&B_hi[static_cast<int64_t>(gn1) * K + gk]);
            sB_lo[ld_row1][ld_word] = *reinterpret_cast<const uint32_t*>(&B_lo[static_cast<int64_t>(gn1) * K + gk]);
        } else {
            sB_hi[ld_row1][ld_word] = 0u;
            sB_lo[ld_row1][ld_word] = 0u;
        }

        __syncthreads();

        uint32_t a_hi[2][4];
        uint32_t a_lo[2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = warp_m * 32 + mi * 16 + group_id;
            const int r1 = r0 + 8;
            a_hi[mi][0] = sA_hi[r0][tid_in_grp];
            a_hi[mi][1] = sA_hi[r1][tid_in_grp];
            a_hi[mi][2] = sA_hi[r0][tid_in_grp + 4];
            a_hi[mi][3] = sA_hi[r1][tid_in_grp + 4];

            a_lo[mi][0] = sA_lo[r0][tid_in_grp];
            a_lo[mi][1] = sA_lo[r1][tid_in_grp];
            a_lo[mi][2] = sA_lo[r0][tid_in_grp + 4];
            a_lo[mi][3] = sA_lo[r1][tid_in_grp + 4];
        }

        uint32_t b_hi[2][2];
        uint32_t b_lo[2][2];
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c0 = warp_n * 16 + ni * 8 + group_id;
            b_hi[ni][0] = sB_hi[c0][tid_in_grp];
            b_hi[ni][1] = sB_hi[c0][tid_in_grp + 4];
            b_lo[ni][0] = sB_lo[c0][tid_in_grp];
            b_lo[ni][1] = sB_lo[c0][tid_in_grp + 4];
        }

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                mma_m16n8k32_s8_s8(acc_hh[mi][ni], a_hi[mi], b_hi[ni], acc_hh[mi][ni]);
                mma_m16n8k32_s8_u8(acc_hl[mi][ni], a_hi[mi], b_lo[ni], acc_hl[mi][ni]);
                mma_m16n8k32_u8_s8(acc_lh[mi][ni], a_lo[mi], b_hi[ni], acc_lh[mi][ni]);
                mma_m16n8k32_u8_u8(acc_ll[mi][ni], a_lo[mi], b_lo[ni], acc_ll[mi][ni]);
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int row_top = block_m + warp_m * 32 + mi * 16 + group_id;
        const int row_bot = row_top + 8;

        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col0 = block_n + warp_n * 16 + ni * 8 + tid_in_grp * 2;
            const int col1 = col0 + 1;

            if constexpr (EPILOGUE == DrecEpilogue::BiasWSiLUChunkAdd) {
                const int out_n = N >> 2;
                const int out_c = (block_n + warp_n * 16 + ni * 8) / 4 + (tid_in_grp >> 1);
                const int64_t b0 = (col0 < N) ? bias_i64[col0] : 0LL;
                const int64_t b1 = (col1 < N) ? bias_i64[col1] : 0LL;
                const int sh_o0 = (col0 < N) ? static_cast<int>(shift_out[col0]) : 0;
                const int sh_o1 = (col1 < N) ? static_cast<int>(shift_out[col1]) : 0;
                const int sh_q0 = (col0 < N) ? static_cast<int>(shift_q13[col0]) : 0;
                const int sh_q1 = (col1 < N) ? static_cast<int>(shift_q13[col1]) : 0;

                {
                    const int64_t v0 = (static_cast<int64_t>(acc_hh[mi][ni][0]) << 16)
                                     + (static_cast<int64_t>(acc_hl[mi][ni][0]) << 8)
                                     + (static_cast<int64_t>(acc_lh[mi][ni][0]) << 8)
                                     + static_cast<int64_t>(acc_ll[mi][ni][0]) + b0;
                    const int64_t v1 = (static_cast<int64_t>(acc_hh[mi][ni][1]) << 16)
                                     + (static_cast<int64_t>(acc_hl[mi][ni][1]) << 8)
                                     + (static_cast<int64_t>(acc_lh[mi][ni][1]) << 8)
                                     + static_cast<int64_t>(acc_ll[mi][ni][1]) + b1;
                    int32_t pair_sum = eval_wsilu_i32(v0, sh_q0, sh_o0, b_out, wsilu_lut)
                                     + eval_wsilu_i32(v1, sh_q1, sh_o1, b_out, wsilu_lut);
                    int32_t other = __shfl_xor_sync(0xffffffffu, pair_sum, 1);
                    if ((lane & 1) == 0 && row_top < M && out_c < out_n) {
                        out[static_cast<int64_t>(row_top) * stride_out + out_c] =
                            clamp_i16(static_cast<int64_t>(pair_sum) + other);
                    }
                }
                {
                    const int64_t v2 = (static_cast<int64_t>(acc_hh[mi][ni][2]) << 16)
                                     + (static_cast<int64_t>(acc_hl[mi][ni][2]) << 8)
                                     + (static_cast<int64_t>(acc_lh[mi][ni][2]) << 8)
                                     + static_cast<int64_t>(acc_ll[mi][ni][2]) + b0;
                    const int64_t v3 = (static_cast<int64_t>(acc_hh[mi][ni][3]) << 16)
                                     + (static_cast<int64_t>(acc_hl[mi][ni][3]) << 8)
                                     + (static_cast<int64_t>(acc_lh[mi][ni][3]) << 8)
                                     + static_cast<int64_t>(acc_ll[mi][ni][3]) + b1;
                    int32_t pair_sum = eval_wsilu_i32(v2, sh_q0, sh_o0, b_out, wsilu_lut)
                                     + eval_wsilu_i32(v3, sh_q1, sh_o1, b_out, wsilu_lut);
                    int32_t other = __shfl_xor_sync(0xffffffffu, pair_sum, 1);
                    if ((lane & 1) == 0 && row_bot < M && out_c < out_n) {
                        out[static_cast<int64_t>(row_bot) * stride_out + out_c] =
                            clamp_i16(static_cast<int64_t>(pair_sum) + other);
                    }
                }
            } else {
                if (col0 < N) {
                    const int64_t b0 = bias_i64[col0];
                    const int64_t b1 = bias_i64[col1];
                    const int sh_o0 = static_cast<int>(shift_out[col0]);
                    const int sh_o1 = static_cast<int>(shift_out[col1]);
                    int sh_q0 = 0, sh_q1 = 0;
                    if constexpr (EPILOGUE == DrecEpilogue::BiasWSiLU) {
                        sh_q0 = static_cast<int>(shift_q13[col0]);
                        sh_q1 = static_cast<int>(shift_q13[col1]);
                    }
                    int64_t q0 = 0, q1 = 0;
                    if constexpr (EPILOGUE == DrecEpilogue::BiasWithQuant || EPILOGUE == DrecEpilogue::BiasShortcutWithQuant) {
                        q0 = static_cast<int64_t>(quant[col0]);
                        q1 = static_cast<int64_t>(quant[col1]);
                    }

                    auto apply_and_store = [&](int row, int idx0, int idx1) {
                        if (row >= M) return;
                        const int64_t raw0 = (static_cast<int64_t>(acc_hh[mi][ni][idx0]) << 16)
                                           + (static_cast<int64_t>(acc_hl[mi][ni][idx0]) << 8)
                                           + (static_cast<int64_t>(acc_lh[mi][ni][idx0]) << 8)
                                           + static_cast<int64_t>(acc_ll[mi][ni][idx0]) + b0;
                        const int64_t raw1 = (static_cast<int64_t>(acc_hh[mi][ni][idx1]) << 16)
                                           + (static_cast<int64_t>(acc_hl[mi][ni][idx1]) << 8)
                                           + (static_cast<int64_t>(acc_lh[mi][ni][idx1]) << 8)
                                           + static_cast<int64_t>(acc_ll[mi][ni][idx1]) + b1;
                        int16_t res0, res1;
                        const int64_t out_off = static_cast<int64_t>(row) * stride_out + col0;
                        if constexpr (EPILOGUE == DrecEpilogue::Bias) {
                            res0 = clamp_i16(rne_shift_i64(raw0, sh_o0));
                            res1 = clamp_i16(rne_shift_i64(raw1, sh_o1));
                        } else if constexpr (EPILOGUE == DrecEpilogue::BiasWSiLU) {
                            res0 = clamp_i16(eval_wsilu_i32(raw0, sh_q0, sh_o0, b_out, wsilu_lut));
                            res1 = clamp_i16(eval_wsilu_i32(raw1, sh_q1, sh_o1, b_out, wsilu_lut));
                        } else if constexpr (EPILOGUE == DrecEpilogue::BiasShortcut) {
                            const int64_t s1_off = static_cast<int64_t>(row) * stride_sc1 + col0;
                            int64_t v0 = rne_shift_i64(raw0, sh_o0) + align_shift_i32(sc1[s1_off], b_sc1, b_out);
                            int64_t v1 = rne_shift_i64(raw1, sh_o1) + align_shift_i32(sc1[s1_off + 1], b_sc1, b_out);
                            res0 = clamp_i16(v0);
                            res1 = clamp_i16(v1);
                        } else if constexpr (EPILOGUE == DrecEpilogue::BiasShortcut2) {
                            const int64_t s1_off = static_cast<int64_t>(row) * stride_sc1 + col0;
                            const int64_t s2_off = static_cast<int64_t>(row) * stride_sc2 + col0;
                            int64_t v0 = rne_shift_i64(raw0, sh_o0)
                                       + align_shift_i32(sc1[s1_off], b_sc1, b_out)
                                       + align_shift_i32(sc2[s2_off], b_sc2, b_out);
                            int64_t v1 = rne_shift_i64(raw1, sh_o1)
                                       + align_shift_i32(sc1[s1_off + 1], b_sc1, b_out)
                                       + align_shift_i32(sc2[s2_off + 1], b_sc2, b_out);
                            res0 = clamp_i16(v0);
                            res1 = clamp_i16(v1);
                        } else if constexpr (EPILOGUE == DrecEpilogue::BiasWithQuant) {
                            int64_t v0 = rne_shift_i64(raw0, sh_o0);
                            int64_t v1 = rne_shift_i64(raw1, sh_o1);
                            res0 = clamp_i16(rne_shift_i64(v0 * q0, b_q_shift));
                            res1 = clamp_i16(rne_shift_i64(v1 * q1, b_q_shift));
                        } else if constexpr (EPILOGUE == DrecEpilogue::BiasShortcutWithQuant) {
                            const int64_t s1_off = static_cast<int64_t>(row) * stride_sc1 + col0;
                            int64_t v0 = rne_shift_i64(raw0, sh_o0) + align_shift_i32(sc1[s1_off], b_sc1, b_out);
                            int64_t v1 = rne_shift_i64(raw1, sh_o1) + align_shift_i32(sc1[s1_off + 1], b_sc1, b_out);
                            res0 = clamp_i16(rne_shift_i64(v0 * q0, b_q_shift));
                            res1 = clamp_i16(rne_shift_i64(v1 * q1, b_q_shift));
                        }
                        *reinterpret_cast<short2*>(&out[out_off]) = make_short2(res0, res1);
                    };

                    apply_and_store(row_top, 0, 1);
                    apply_and_store(row_bot, 2, 3);
                }
            }
        }
    }
}

__global__ void drec_d3x3_kernel(
    const int16_t* __restrict__ x, const int16_t* __restrict__ w,
    const int8_t* __restrict__ shift, int16_t* __restrict__ out,
    const int H, const int W, const int C, const int stride_x, const int stride_out)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int hw = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= C || hw >= H * W) return;
    const int h = hw / W;
    const int ww = hw - h * W;

    int64_t acc = 0;
    #pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        const int ih = h + ky - 1;
        if (ih >= 0 && ih < H) {
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const int iw = ww + kx - 1;
                if (iw >= 0 && iw < W) {
                    const int64_t xv = static_cast<int64_t>(x[(static_cast<int64_t>(ih) * W + iw) * stride_x + c]);
                    const int64_t wv = static_cast<int64_t>(w[(ky * 3 + kx) * C + c]);
                    acc += xv * wv;
                }
            }
        }
    }
    out[static_cast<int64_t>(hw) * stride_out + c] = clamp_i16(rne_shift_i64(acc, static_cast<int>(shift[c])));
}

__global__ void drec_pixel_shuffle_2_i16_kernel(
    const int16_t* __restrict__ x, int16_t* __restrict__ out,
    const int C_out, const int H_out, const int W_out, const int stride_x, const int stride_out)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = C_out * H_out * W_out;
    if (idx >= total) return;
    const int c = idx % C_out;
    const int hw = idx / C_out;
    const int w = hw % W_out;
    const int h = hw / W_out;
    const int src_c = c * 4 + (h & 1) * 2 + (w & 1);
    const int src_h = h >> 1;
    const int src_w = w >> 1;
    const int W_in = W_out >> 1;
    out[static_cast<int64_t>(hw) * stride_out + c] = x[(static_cast<int64_t>(src_h) * W_in + src_w) * stride_x + src_c];
}

__global__ void drec_pixel_unshuffle_2_i16_kernel(
    const int16_t* __restrict__ x, int16_t* __restrict__ out,
    const int C_in, const int H_out, const int W_out, const int stride_x, const int stride_out)
{
    const int C_out = C_in * 4;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = C_out * H_out * W_out;
    if (idx >= total) return;
    const int c = idx % C_out;
    const int hw = idx / C_out;
    const int w = hw % W_out;
    const int h = hw / W_out;
    const int src_c = c >> 2;
    const int sub = c & 3;
    const int src_h = (h << 1) + (sub >> 1);
    const int src_w = (w << 1) + (sub & 1);
    const int W_in = W_out << 1;
    out[static_cast<int64_t>(hw) * stride_out + c] = x[(static_cast<int64_t>(src_h) * W_in + src_w) * stride_x + src_c];
}

__global__ void drec_replicate_pad_i16_kernel(
    const int16_t* __restrict__ x, int16_t* __restrict__ out,
    const int C, const int H_in, const int W_in, const int H_out, const int W_out,
    const int stride_x, const int stride_out)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = C * H_out * W_out;
    if (idx >= total) return;
    const int c = idx % C;
    const int hw = idx / C;
    const int w = hw % W_out;
    const int h = hw / W_out;
    const int sh = h < H_in ? h : (H_in - 1);
    const int sw = w < W_in ? w : (W_in - 1);
    out[static_cast<int64_t>(hw) * stride_out + c] = x[(static_cast<int64_t>(sh) * W_in + sw) * stride_x + c];
}

__global__ void drec_slice_i16_kernel(
    const int16_t* __restrict__ x, int16_t* __restrict__ out,
    const int C, const int W_in, const int H_out, const int W_out,
    const int stride_x, const int stride_out)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = C * H_out * W_out;
    if (idx >= total) return;
    const int c = idx % C;
    const int hw = idx / C;
    const int w = hw % W_out;
    const int h = hw / W_out;
    out[static_cast<int64_t>(hw) * stride_out + c] = x[(static_cast<int64_t>(h) * W_in + w) * stride_x + c];
}

__global__ void drec_int8_to_i16_shifted_kernel(
    const int8_t* __restrict__ x, int16_t* __restrict__ out, int shift_left, int N)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = static_cast<int16_t>(static_cast<int32_t>(x[i]) << shift_left);
}

__global__ void drec_int16_to_fp16_4d_kernel(
    const int16_t* __restrict__ x, at::Half* __restrict__ out, float inv_scale,
    int C, int HW, int stride_x, int stride_out)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * HW) return;
    const int c = idx % C;
    const int hw = idx / C;
    out[static_cast<int64_t>(hw) * stride_out + c] =
        static_cast<at::Half>(__float2half_rn(static_cast<float>(x[static_cast<int64_t>(hw) * stride_x + c]) * inv_scale));
}

__global__ void drec_fp16_to_int16_4d_kernel(
    const at::Half* __restrict__ x, int16_t* __restrict__ out, float scale,
    int C, int HW, int stride_x, int stride_out)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * HW) return;
    const int c = idx % C;
    const int hw = idx / C;
    const float fv = __half2float(static_cast<__half>(x[static_cast<int64_t>(hw) * stride_x + c])) * scale;
    out[static_cast<int64_t>(hw) * stride_out + c] = clamp_i16(static_cast<int64_t>(__float2int_rn(fv)));
}

__global__ void drec_fp16_unshuffle_8_to_i16_kernel(
    const at::Half* __restrict__ frame, int16_t* __restrict__ out,
    float scale, int C_in, int H8, int W8, int stride_in, int stride_out)
{
    const int C_out = C_in * 64;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = C_out * H8 * W8;
    if (idx >= total) return;
    const int c = idx % C_out;
    const int hw = idx / C_out;
    const int w = hw % W8;
    const int h = hw / W8;
    const int sc = c >> 6;
    const int sub = c & 63;
    const int sh = (h << 3) + (sub >> 3);
    const int sw = (w << 3) + (sub & 7);
    const int W_in = W8 << 3;
    const float fv = __half2float(static_cast<__half>(frame[(static_cast<int64_t>(sh) * W_in + sw) * stride_in + sc])) * scale;
    out[static_cast<int64_t>(hw) * stride_out + c] = clamp_i16(static_cast<int64_t>(__float2int_rn(fv)));
}

__global__ void drec_pixel_shuffle_8_to_fp16_kernel(
    const int16_t* __restrict__ x, at::Half* __restrict__ out,
    float inv_scale, int32_t clamp_lim, bool clamp_half,
    int C_out, int H_out, int W_out, int stride_x, int stride_out)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = C_out * H_out * W_out;
    if (idx >= total) return;
    const int c = idx % C_out;
    const int hw = idx / C_out;
    const int w = hw % W_out;
    const int h = hw / W_out;
    const int src_c = (c << 6) + ((h & 7) << 3) + (w & 7);
    const int src_h = h >> 3;
    const int src_w = w >> 3;
    const int W_in = W_out >> 3;
    int32_t v = static_cast<int32_t>(x[(static_cast<int64_t>(src_h) * W_in + src_w) * stride_x + src_c]);
    if (clamp_half) {
        if (v > clamp_lim) v = clamp_lim;
        if (v < -clamp_lim) v = -clamp_lim;
    }
    out[static_cast<int64_t>(hw) * stride_out + c] = static_cast<at::Half>(__float2half_rn(static_cast<float>(v) * inv_scale));
}

__global__ void drec_multiply_broadcast_i16_kernel(
    const int16_t* __restrict__ a, const int16_t* __restrict__ b,
    int16_t* __restrict__ out, int shift_total, int C, int HW, int stride_a, int stride_out)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * HW) return;
    const int c = idx % C;
    const int hw = idx / C;
    const int64_t prod = static_cast<int64_t>(a[static_cast<int64_t>(hw) * stride_a + c]) * static_cast<int64_t>(b[c]);
    out[static_cast<int64_t>(hw) * stride_out + c] = clamp_i16(rne_shift_i64(prod, shift_total));
}

__global__ void drec_add_and_multiply_broadcast_i16_kernel(
    const int16_t* __restrict__ a, const int16_t* __restrict__ b,
    const int16_t* __restrict__ q, int16_t* __restrict__ out,
    int shift_total, int C, int HW, int stride_a, int stride_b, int stride_out)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * HW) return;
    const int c = idx % C;
    const int hw = idx / C;
    const int64_t sum = static_cast<int64_t>(a[static_cast<int64_t>(hw) * stride_a + c])
                      + static_cast<int64_t>(b[static_cast<int64_t>(hw) * stride_b + c]);
    out[static_cast<int64_t>(hw) * stride_out + c] = clamp_i16(rne_shift_i64(sum * static_cast<int64_t>(q[c]), shift_total));
}

__global__ void drec_divide_by_qdec_i16_inplace_kernel(
    at::Half* __restrict__ y, const int16_t* __restrict__ q_dec,
    float inv_scale, int16_t min_q_i16, int C, int HW, int stride_y, int stride_q)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * HW) return;
    const int c = idx % C;
    const int hw = idx / C;
    int16_t qi = q_dec[static_cast<int64_t>(hw) * stride_q + c];
    if (qi < min_q_i16) qi = min_q_i16;
    const float qf = static_cast<float>(qi) * inv_scale;
    const int64_t y_off = static_cast<int64_t>(hw) * stride_y + c;
    const float yf = __half2float(static_cast<__half>(y[y_off])) / qf;
    y[y_off] = static_cast<at::Half>(__float2half_rn(yf));
}

__global__ void drec_build_index_dec_kernel(
    const int16_t* __restrict__ scales, const uint8_t* __restrict__ scale_lut,
    int16_t skip_thres_i16, uint8_t* __restrict__ out, bool* __restrict__ cond,
    int C, int HW, int stride_s)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * HW) return;
    const int c = idx % C;
    const int hw = idx / C;
    const int16_t s = scales[static_cast<int64_t>(hw) * stride_s + c];
    out[idx] = __ldg(&scale_lut[static_cast<uint16_t>(s)]);
    cond[idx] = (s > skip_thres_i16);
}

__global__ void drec_build_index_enc_kernel(
    const at::Half* __restrict__ symbols, const int16_t* __restrict__ scales,
    const uint8_t* __restrict__ scale_lut, int16_t skip_thres_i16,
    int16_t* __restrict__ out, bool* __restrict__ cond,
    int C, int HW, int stride_sym, int stride_s)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * HW) return;
    const int c = idx % C;
    const int hw = idx / C;
    const int16_t s = scales[static_cast<int64_t>(hw) * stride_s + c];
    const uint8_t q_idx = __ldg(&scale_lut[static_cast<uint16_t>(s)]);
    const int16_t sym = static_cast<int16_t>(__half2short_rn(static_cast<__half>(symbols[static_cast<int64_t>(hw) * stride_sym + c])));
    out[idx] = static_cast<int16_t>((sym << 8) + static_cast<int16_t>(q_idx));
    cond[idx] = (s > skip_thres_i16);
}

__global__ void drec_process_with_mask_dmci_kernel(
    const at::Half* __restrict__ y, const int16_t* __restrict__ scales,
    const int16_t* __restrict__ means, const bool* __restrict__ mask,
    int b_means, int b_yhat, float inv_means_scale, int16_t skip_thres_i16,
    at::Half* __restrict__ y_q_out, int16_t* __restrict__ y_hat_out, int16_t* __restrict__ s_hat_out,
    int C, int HW, int sy, int ss, int sm, int smask, int syq, int syh, int ssh)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * HW) return;
    const int c = idx % C;
    const int hw = idx / C;
    const int64_t o_yq = static_cast<int64_t>(hw) * syq + c;
    const int64_t o_yh = static_cast<int64_t>(hw) * syh + c;
    const int64_t o_sh = static_cast<int64_t>(hw) * ssh + c;
    if (!mask[static_cast<int64_t>(hw) * smask + c]) {
        y_q_out[o_yq] = static_cast<at::Half>(0.0f);
        y_hat_out[o_yh] = 0;
        s_hat_out[o_sh] = 0;
        return;
    }
    const int16_t s = scales[static_cast<int64_t>(hw) * ss + c];
    const int16_t m = means[static_cast<int64_t>(hw) * sm + c];
    const float yf = __half2float(static_cast<__half>(y[static_cast<int64_t>(hw) * sy + c]));
    const float mf = static_cast<float>(m) * inv_means_scale;
    int32_t yq = (s > skip_thres_i16) ? __float2int_rn(yf - mf) : 0;
    if (yq > 127) yq = 127;
    if (yq < -128) yq = -128;
    y_q_out[o_yq] = static_cast<at::Half>(__short2half_rn(static_cast<short>(yq)));
    const int64_t yh_at_m = (static_cast<int64_t>(yq) << b_means) + static_cast<int64_t>(m);
    y_hat_out[o_yh] = clamp_i16(rne_shift_i64(yh_at_m, b_means - b_yhat));
    s_hat_out[o_sh] = s;
}

template <bool ADD_INPLACE, bool MUL_QDEC>
__global__ void drec_process_with_mask_dmc_kernel(
    const at::Half* __restrict__ y, const int16_t* __restrict__ scales,
    const int16_t* __restrict__ means, const bool* __restrict__ mask,
    const int16_t* __restrict__ q_dec,
    int b_means, int b_yhat_pre, int b_yhat_out, int b_qdec,
    float inv_means_scale, int16_t skip_thres_i16, int16_t min_q_i16,
    at::Half* __restrict__ y_q_io, int16_t* __restrict__ y_hat_io,
    int C, int HW, int sy, int ss, int sm, int smask, int sq, int syq, int syh)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * HW) return;
    const int c = idx % C;
    const int hw = idx / C;
    const int64_t o_yq = static_cast<int64_t>(hw) * syq + c;
    const int64_t o_yh = static_cast<int64_t>(hw) * syh + c;
    int32_t yq = 0;
    int64_t yh_part = 0;
    if (mask[static_cast<int64_t>(hw) * smask + c]) {
        const int16_t s = scales[static_cast<int64_t>(hw) * ss + c];
        const int16_t m = means[static_cast<int64_t>(hw) * sm + c];
        const float yf = __half2float(static_cast<__half>(y[static_cast<int64_t>(hw) * sy + c]));
        const float mf = static_cast<float>(m) * inv_means_scale;
        yq = (s > skip_thres_i16) ? __float2int_rn(yf - mf) : 0;
        if (yq > 127) yq = 127;
        if (yq < -128) yq = -128;
        const int64_t yh_at_m = (static_cast<int64_t>(yq) << b_means) + static_cast<int64_t>(m);
        yh_part = rne_shift_i64(yh_at_m, b_means - b_yhat_pre);
    }
    if constexpr (ADD_INPLACE) {
        const int32_t prev_q = static_cast<int32_t>(__half2short_rn(static_cast<__half>(y_q_io[o_yq])));
        y_q_io[o_yq] = static_cast<at::Half>(__short2half_rn(static_cast<short>(prev_q + yq)));
        const int64_t total_yh = static_cast<int64_t>(y_hat_io[o_yh]) + yh_part;
        if constexpr (MUL_QDEC) {
            int16_t qi = q_dec[static_cast<int64_t>(hw) * sq + c];
            if (qi < min_q_i16) qi = min_q_i16;
            y_hat_io[o_yh] = clamp_i16(rne_shift_i64(total_yh * static_cast<int64_t>(qi), b_yhat_pre + b_qdec - b_yhat_out));
        } else {
            y_hat_io[o_yh] = clamp_i16(total_yh);
        }
    } else {
        y_q_io[o_yq] = static_cast<at::Half>(__short2half_rn(static_cast<short>(yq)));
        y_hat_io[o_yh] = clamp_i16(yh_part);
    }
}

template <bool ADD_INPLACE, bool MUL_QDEC>
__global__ void drec_restore_y_kernel(
    const at::Half* __restrict__ y_fp16, const int16_t* __restrict__ means,
    const bool* __restrict__ mask, const int16_t* __restrict__ q_dec,
    int b_means, int b_yhat_pre, int b_yhat_out, int b_qdec, int16_t min_q_i16,
    int16_t* __restrict__ y_hat_io,
    int C, int HW, int sy, int sm, int smask, int sq, int syh)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * HW) return;
    const int c = idx % C;
    const int hw = idx / C;
    const int64_t o_yh = static_cast<int64_t>(hw) * syh + c;
    int64_t yh_part = 0;
    if (mask[static_cast<int64_t>(hw) * smask + c]) {
        const int32_t yq = static_cast<int32_t>(__half2short_rn(static_cast<__half>(y_fp16[static_cast<int64_t>(hw) * sy + c])));
        const int64_t yh_at_m = (static_cast<int64_t>(yq) << b_means) + static_cast<int64_t>(means[static_cast<int64_t>(hw) * sm + c]);
        yh_part = rne_shift_i64(yh_at_m, b_means - b_yhat_pre);
    }
    if constexpr (ADD_INPLACE) {
        const int64_t total_yh = static_cast<int64_t>(y_hat_io[o_yh]) + yh_part;
        if constexpr (MUL_QDEC) {
            int16_t qi = q_dec[static_cast<int64_t>(hw) * sq + c];
            if (qi < min_q_i16) qi = min_q_i16;
            y_hat_io[o_yh] = clamp_i16(rne_shift_i64(total_yh * static_cast<int64_t>(qi), b_yhat_pre + b_qdec - b_yhat_out));
        } else {
            y_hat_io[o_yh] = clamp_i16(total_yh);
        }
    } else {
        y_hat_io[o_yh] = clamp_i16(yh_part);
    }
}

template <bool ADD_INPLACE>
__global__ void drec_restore_y_4x_kernel(
    const at::Half* __restrict__ y_fp16, const int16_t* __restrict__ means,
    const bool* __restrict__ mask, int b_means, int b_yhat,
    int16_t* __restrict__ out, int C_q, int HW, int sy, int sm, int smask, int sout)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C_q * HW) return;
    const int c = idx % C_q;
    const int hw = idx / C_q;
    const int32_t yq = static_cast<int32_t>(__half2short_rn(static_cast<__half>(y_fp16[static_cast<int64_t>(hw) * sy + c])));
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int ch = g * C_q + c;
        const int64_t o_out = static_cast<int64_t>(hw) * sout + ch;
        int64_t yh_part = 0;
        if (mask[static_cast<int64_t>(hw) * smask + ch]) {
            const int64_t yh_at_m = (static_cast<int64_t>(yq) << b_means) + static_cast<int64_t>(means[static_cast<int64_t>(hw) * sm + ch]);
            yh_part = rne_shift_i64(yh_at_m, b_means - b_yhat);
        }
        if constexpr (ADD_INPLACE) {
            out[o_out] = clamp_i16(static_cast<int64_t>(out[o_out]) + yh_part);
        } else {
            out[o_out] = clamp_i16(yh_part);
        }
    }
}

__global__ void drec_restore_y_4x_add_mul_kernel(
    const at::Half* __restrict__ y_fp16, const int16_t* __restrict__ means,
    const bool* __restrict__ mask, const int16_t* __restrict__ y_hat_so_far,
    const int16_t* __restrict__ q_1d, int b_means, int b_yhat_pre, int b_q, int b_yhat_out,
    int16_t* __restrict__ out, int C_q, int HW, int sy, int sm, int smask, int syh, int sout)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C_q * HW) return;
    const int c = idx % C_q;
    const int hw = idx / C_q;
    const int32_t yq = static_cast<int32_t>(__half2short_rn(static_cast<__half>(y_fp16[static_cast<int64_t>(hw) * sy + c])));
    const int shift_mul = b_yhat_pre + b_q - b_yhat_out;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int ch = g * C_q + c;
        int64_t yh_part = 0;
        if (mask[static_cast<int64_t>(hw) * smask + ch]) {
            const int64_t yh_at_m = (static_cast<int64_t>(yq) << b_means) + static_cast<int64_t>(means[static_cast<int64_t>(hw) * sm + ch]);
            yh_part = rne_shift_i64(yh_at_m, b_means - b_yhat_pre);
        }
        const int64_t sum = static_cast<int64_t>(y_hat_so_far[static_cast<int64_t>(hw) * syh + ch]) + yh_part;
        out[static_cast<int64_t>(hw) * sout + ch] = clamp_i16(rne_shift_i64(sum * static_cast<int64_t>(q_1d[ch]), shift_mul));
    }
}

__global__ void drec_single_part_4x_read_i16_kernel(
    const int16_t* __restrict__ x, const bool* __restrict__ mask,
    int16_t* __restrict__ out, int C_q, int HW, int sx, int smask, int sout)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C_q * HW) return;
    const int c = idx % C_q;
    const int hw = idx / C_q;
    int32_t acc = 0;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int ch = g * C_q + c;
        if (mask[static_cast<int64_t>(hw) * smask + ch]) {
            acc += static_cast<int32_t>(x[static_cast<int64_t>(hw) * sx + ch]);
        }
    }
    out[static_cast<int64_t>(hw) * sout + c] = clamp_i16(acc);
}

__global__ void drec_single_part_4x_write_i16_kernel(
    const int16_t* __restrict__ x, int16_t* __restrict__ out, int C_q, int HW, int sx, int sout)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C_q * HW) return;
    const int c = idx % C_q;
    const int hw = idx / C_q;
    int32_t acc = 0;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        acc += static_cast<int32_t>(x[static_cast<int64_t>(hw) * sx + g * C_q + c]);
    }
    out[static_cast<int64_t>(hw) * sout + c] = clamp_i16(acc);
}

__global__ void drec_add_i16_inplace_4d_kernel(
    int16_t* __restrict__ dst, const int16_t* __restrict__ src, int C, int HW, int sdst, int ssrc)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * HW) return;
    const int c = idx % C;
    const int hw = idx / C;
    const int64_t od = static_cast<int64_t>(hw) * sdst + c;
    dst[od] = clamp_i16(static_cast<int64_t>(dst[od]) + static_cast<int64_t>(src[static_cast<int64_t>(hw) * ssrc + c]));
}

__global__ void drec_prefix_mod_add_bias_i16_kernel(
    int16_t* __restrict__ y_hat, const bool* __restrict__ unreceived,
    const int16_t* __restrict__ bias_1d, int C, int HW, int syh, int su)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * HW) return;
    const int c = idx % C;
    const int hw = idx / C;
    if (unreceived[static_cast<int64_t>(hw) * su + c]) {
        const int64_t o = static_cast<int64_t>(hw) * syh + c;
        y_hat[o] = clamp_i16(static_cast<int64_t>(y_hat[o]) + static_cast<int64_t>(bias_1d[c]));
    }
}

__global__ void drec_requant_i16_4d_kernel(
    const int16_t* __restrict__ src, int16_t* __restrict__ dst, int diff, int C, int HW, int ssrc, int sdst)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * HW) return;
    const int c = idx % C;
    const int hw = idx / C;
    dst[static_cast<int64_t>(hw) * sdst + c] =
        clamp_i16(rne_shift_i64(static_cast<int64_t>(src[static_cast<int64_t>(hw) * ssrc + c]), diff));
}

} // namespace

void drec_set_wsilu_lut(const at::Tensor& lut_i16)
{
    TORCH_CHECK(lut_i16.is_cuda() && lut_i16.scalar_type() == at::kShort && lut_i16.numel() == 65536,
                "WSiLU LUT must be CUDA int16[65536]");
    g_wsilu_lut_holder = lut_i16.contiguous();
    g_wsilu_lut_dev = g_wsilu_lut_holder.data_ptr<int16_t>();
}

void drec_set_scale_lut(int scale_bits, const at::Tensor& lut_u8)
{
    TORCH_CHECK(scale_bits >= 0 && scale_bits < 16, "scale_bits out of range [0, 15]");
    TORCH_CHECK(lut_u8.is_cuda() && lut_u8.scalar_type() == at::kByte && lut_u8.numel() == 65536,
                "Scale LUT must be CUDA uint8[65536]");
    g_scale_lut_holders[scale_bits] = lut_u8.contiguous();
    g_scale_lut_dev[scale_bits] = g_scale_lut_holders[scale_bits].data_ptr<uint8_t>();
}

at::Tensor drec_conv1x1_cuda(
    const at::Tensor& x_i16, const at::Tensor& w_hi_i8, const at::Tensor& w_lo_u8,
    const at::Tensor& bias_i64, const at::Tensor& shift_out_i8, const at::Tensor& shift_q13_i8,
    int b_out, DrecEpilogue epilogue,
    const at::optional<at::Tensor>& sc1_i16, int b_sc1,
    const at::optional<at::Tensor>& sc2_i16, int b_sc2,
    const at::optional<at::Tensor>& quant_i16, int b_q_shift, at::Tensor& out_i16)
{
    const int sA = check_nhwc_stride(x_i16, "x_i16");
    const int sOut = check_nhwc_stride(out_i16, "out_i16");
    const int sSc1 = sc1_i16.has_value() ? check_nhwc_stride(*sc1_i16, "sc1_i16") : 0;
    const int sSc2 = sc2_i16.has_value() ? check_nhwc_stride(*sc2_i16, "sc2_i16") : 0;
    const int M = static_cast<int>(x_i16.size(2) * x_i16.size(3));
    const int K = static_cast<int>(x_i16.size(1));
    const int N = static_cast<int>(w_hi_i8.size(0));
    TORCH_CHECK(K % 32 == 0 && N % 8 == 0, "DREC conv1x1 requires K%32==0 and N%8==0");

    const dim3 block(256);
    const dim3 grid((N + 63) / 64, (M + 63) / 64);
    auto stream = at::cuda::getCurrentCUDAStream();

    const int16_t* x_ptr = x_i16.data_ptr<int16_t>();
    const int8_t* bhi_ptr = w_hi_i8.data_ptr<int8_t>();
    const uint8_t* blo_ptr = w_lo_u8.data_ptr<uint8_t>();
    const int64_t* bias_ptr = bias_i64.data_ptr<int64_t>();
    const int8_t* sh_o_ptr = shift_out_i8.data_ptr<int8_t>();
    const int8_t* sh_q_ptr = shift_q13_i8.defined() ? shift_q13_i8.data_ptr<int8_t>() : nullptr;
    const int16_t* sc1_ptr = sc1_i16.has_value() ? sc1_i16->data_ptr<int16_t>() : nullptr;
    const int16_t* sc2_ptr = sc2_i16.has_value() ? sc2_i16->data_ptr<int16_t>() : nullptr;
    const int16_t* q_ptr = quant_i16.has_value() ? quant_i16->data_ptr<int16_t>() : nullptr;
    int16_t* out_ptr = out_i16.data_ptr<int16_t>();

    switch (epilogue) {
        case DrecEpilogue::Bias:
            drec_conv1x1_mma_kernel<DrecEpilogue::Bias><<<grid, block, 0, stream>>>(
                x_ptr, bhi_ptr, blo_ptr, bias_ptr, sh_o_ptr, sh_q_ptr, g_wsilu_lut_dev,
                sc1_ptr, sc2_ptr, q_ptr, out_ptr, M, N, K, sA, sOut, sSc1, sSc2, b_out, b_sc1, b_sc2, b_q_shift);
            break;
        case DrecEpilogue::BiasWSiLU:
            drec_conv1x1_mma_kernel<DrecEpilogue::BiasWSiLU><<<grid, block, 0, stream>>>(
                x_ptr, bhi_ptr, blo_ptr, bias_ptr, sh_o_ptr, sh_q_ptr, g_wsilu_lut_dev,
                sc1_ptr, sc2_ptr, q_ptr, out_ptr, M, N, K, sA, sOut, sSc1, sSc2, b_out, b_sc1, b_sc2, b_q_shift);
            break;
        case DrecEpilogue::BiasWSiLUChunkAdd:
            drec_conv1x1_mma_kernel<DrecEpilogue::BiasWSiLUChunkAdd><<<grid, block, 0, stream>>>(
                x_ptr, bhi_ptr, blo_ptr, bias_ptr, sh_o_ptr, sh_q_ptr, g_wsilu_lut_dev,
                sc1_ptr, sc2_ptr, q_ptr, out_ptr, M, N, K, sA, sOut, sSc1, sSc2, b_out, b_sc1, b_sc2, b_q_shift);
            break;
        case DrecEpilogue::BiasShortcut:
            drec_conv1x1_mma_kernel<DrecEpilogue::BiasShortcut><<<grid, block, 0, stream>>>(
                x_ptr, bhi_ptr, blo_ptr, bias_ptr, sh_o_ptr, sh_q_ptr, g_wsilu_lut_dev,
                sc1_ptr, sc2_ptr, q_ptr, out_ptr, M, N, K, sA, sOut, sSc1, sSc2, b_out, b_sc1, b_sc2, b_q_shift);
            break;
        case DrecEpilogue::BiasShortcut2:
            drec_conv1x1_mma_kernel<DrecEpilogue::BiasShortcut2><<<grid, block, 0, stream>>>(
                x_ptr, bhi_ptr, blo_ptr, bias_ptr, sh_o_ptr, sh_q_ptr, g_wsilu_lut_dev,
                sc1_ptr, sc2_ptr, q_ptr, out_ptr, M, N, K, sA, sOut, sSc1, sSc2, b_out, b_sc1, b_sc2, b_q_shift);
            break;
        case DrecEpilogue::BiasWithQuant:
            drec_conv1x1_mma_kernel<DrecEpilogue::BiasWithQuant><<<grid, block, 0, stream>>>(
                x_ptr, bhi_ptr, blo_ptr, bias_ptr, sh_o_ptr, sh_q_ptr, g_wsilu_lut_dev,
                sc1_ptr, sc2_ptr, q_ptr, out_ptr, M, N, K, sA, sOut, sSc1, sSc2, b_out, b_sc1, b_sc2, b_q_shift);
            break;
        case DrecEpilogue::BiasShortcutWithQuant:
            drec_conv1x1_mma_kernel<DrecEpilogue::BiasShortcutWithQuant><<<grid, block, 0, stream>>>(
                x_ptr, bhi_ptr, blo_ptr, bias_ptr, sh_o_ptr, sh_q_ptr, g_wsilu_lut_dev,
                sc1_ptr, sc2_ptr, q_ptr, out_ptr, M, N, K, sA, sOut, sSc1, sSc2, b_out, b_sc1, b_sc2, b_q_shift);
            break;
    }
    return out_i16;
}

at::Tensor drec_d3x3_cuda(
    const at::Tensor& x_i16, const at::Tensor& w_i16, const at::Tensor& shift_i8, at::Tensor& out_i16)
{
    const int sx = check_nhwc_stride(x_i16, "d3x3_x");
    const int sout = check_nhwc_stride(out_i16, "d3x3_out");
    const int C = static_cast<int>(x_i16.size(1));
    const int H = static_cast<int>(x_i16.size(2));
    const int W = static_cast<int>(x_i16.size(3));
    const dim3 block(64, 4);
    const dim3 grid((C + 63) / 64, (H * W + 3) / 4);
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_d3x3_kernel<<<grid, block, 0, stream>>>(
        x_i16.data_ptr<int16_t>(), w_i16.data_ptr<int16_t>(), shift_i8.data_ptr<int8_t>(),
        out_i16.data_ptr<int16_t>(), H, W, C, sx, sout);
    return out_i16;
}

at::Tensor drec_pixel_shuffle_2_i16_cuda(const at::Tensor& x_i16, at::Tensor& out_i16)
{
    const int sx = check_nhwc_stride(x_i16, "ps2_x");
    const int sout = check_nhwc_stride(out_i16, "ps2_out");
    const int C_out = static_cast<int>(x_i16.size(1) / 4);
    const int H_out = static_cast<int>(x_i16.size(2) * 2);
    const int W_out = static_cast<int>(x_i16.size(3) * 2);
    const int total = C_out * H_out * W_out;
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_pixel_shuffle_2_i16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        x_i16.data_ptr<int16_t>(), out_i16.data_ptr<int16_t>(), C_out, H_out, W_out, sx, sout);
    return out_i16;
}

at::Tensor drec_pixel_unshuffle_2_i16_cuda(const at::Tensor& x_i16, at::Tensor& out_i16)
{
    const int sx = check_nhwc_stride(x_i16, "pu2_x");
    const int sout = check_nhwc_stride(out_i16, "pu2_out");
    const int C_in = static_cast<int>(x_i16.size(1));
    const int H_out = static_cast<int>(x_i16.size(2) / 2);
    const int W_out = static_cast<int>(x_i16.size(3) / 2);
    const int total = C_in * 4 * H_out * W_out;
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_pixel_unshuffle_2_i16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        x_i16.data_ptr<int16_t>(), out_i16.data_ptr<int16_t>(), C_in, H_out, W_out, sx, sout);
    return out_i16;
}

at::Tensor drec_replicate_pad_i16_cuda(const at::Tensor& x_i16, int padB, int padR, at::Tensor& out_i16)
{
    const int sx = check_nhwc_stride(x_i16, "pad_x");
    const int sout = check_nhwc_stride(out_i16, "pad_out");
    const int C = static_cast<int>(x_i16.size(1));
    const int H_in = static_cast<int>(x_i16.size(2));
    const int W_in = static_cast<int>(x_i16.size(3));
    const int H_out = H_in + padB;
    const int W_out = W_in + padR;
    const int total = C * H_out * W_out;
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_replicate_pad_i16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        x_i16.data_ptr<int16_t>(), out_i16.data_ptr<int16_t>(), C, H_in, W_in, H_out, W_out, sx, sout);
    return out_i16;
}

at::Tensor drec_slice_i16_cuda(const at::Tensor& x_i16, int H, int W, at::Tensor& out_i16)
{
    const int sx = check_nhwc_stride(x_i16, "slice_x");
    const int sout = check_nhwc_stride(out_i16, "slice_out");
    const int C = static_cast<int>(x_i16.size(1));
    const int W_in = static_cast<int>(x_i16.size(3));
    const int total = C * H * W;
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_slice_i16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        x_i16.data_ptr<int16_t>(), out_i16.data_ptr<int16_t>(), C, W_in, H, W, sx, sout);
    return out_i16;
}

at::Tensor drec_int8_to_i16_shifted_cuda(const at::Tensor& x_i8, int shift_left, at::Tensor& out_i16)
{
    const int N = static_cast<int>(x_i8.numel());
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_int8_to_i16_shifted_kernel<<<(N + 255) / 256, 256, 0, stream>>>(
        x_i8.data_ptr<int8_t>(), out_i16.data_ptr<int16_t>(), shift_left, N);
    return out_i16;
}

at::Tensor drec_int16_to_fp16_cuda(const at::Tensor& x_i16, int b_in, at::Tensor& out_fp16)
{
    const int sx = check_nhwc_stride(x_i16, "i16_to_fp16_x");
    const int sout = check_nhwc_stride(out_fp16, "i16_to_fp16_out");
    const int C = static_cast<int>(x_i16.size(1));
    const int HW = static_cast<int>(x_i16.size(2) * x_i16.size(3));
    const int total = C * HW;
    const float inv_scale = ldexpf(1.0f, -b_in);
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_int16_to_fp16_4d_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        x_i16.data_ptr<int16_t>(), out_fp16.data_ptr<at::Half>(), inv_scale, C, HW, sx, sout);
    return out_fp16;
}

at::Tensor drec_fp16_to_int16_cuda(const at::Tensor& x_fp16, int b_out, at::Tensor& out_i16)
{
    const int sx = check_nhwc_stride(x_fp16, "fp16_to_i16_x");
    const int sout = check_nhwc_stride(out_i16, "fp16_to_i16_out");
    const int C = static_cast<int>(x_fp16.size(1));
    const int HW = static_cast<int>(x_fp16.size(2) * x_fp16.size(3));
    const int total = C * HW;
    const float scale = ldexpf(1.0f, b_out);
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_fp16_to_int16_4d_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        x_fp16.data_ptr<at::Half>(), out_i16.data_ptr<int16_t>(), scale, C, HW, sx, sout);
    return out_i16;
}

at::Tensor drec_fp16_unshuffle_8_to_i16_cuda(const at::Tensor& frame_fp16, int b_out, at::Tensor& out_i16)
{
    const int sin = check_nhwc_stride(frame_fp16, "frame_fp16");
    const int sout = check_nhwc_stride(out_i16, "unsh_out");
    const int C_in = static_cast<int>(frame_fp16.size(1));
    const int H8 = static_cast<int>(frame_fp16.size(2) / 8);
    const int W8 = static_cast<int>(frame_fp16.size(3) / 8);
    const int total = C_in * 64 * H8 * W8;
    const float scale = ldexpf(1.0f, b_out);
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_fp16_unshuffle_8_to_i16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        frame_fp16.data_ptr<at::Half>(), out_i16.data_ptr<int16_t>(), scale, C_in, H8, W8, sin, sout);
    return out_i16;
}

at::Tensor drec_pixel_shuffle_8_to_fp16_cuda(const at::Tensor& x_i16, int b_in, bool clamp_half, at::Tensor& out_fp16)
{
    const int sx = check_nhwc_stride(x_i16, "ps8_x");
    const int sout = check_nhwc_stride(out_fp16, "ps8_out");
    const int C_out = static_cast<int>(x_i16.size(1) / 64);
    const int H_out = static_cast<int>(x_i16.size(2) * 8);
    const int W_out = static_cast<int>(x_i16.size(3) * 8);
    const int total = C_out * H_out * W_out;
    const float inv_scale = ldexpf(1.0f, -b_in);
    const int32_t clamp_lim = (b_in > 0) ? (1 << (b_in - 1)) : 0;
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_pixel_shuffle_8_to_fp16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        x_i16.data_ptr<int16_t>(), out_fp16.data_ptr<at::Half>(),
        inv_scale, clamp_lim, clamp_half, C_out, H_out, W_out, sx, sout);
    return out_fp16;
}

at::Tensor drec_multiply_broadcast_i16_cuda(
    const at::Tensor& a_i16, const at::Tensor& b_1d_i16, int shift_total, at::Tensor& out_i16)
{
    const int sa = check_nhwc_stride(a_i16, "mul_a");
    const int sout = check_nhwc_stride(out_i16, "mul_out");
    const int C = static_cast<int>(a_i16.size(1));
    const int HW = static_cast<int>(a_i16.size(2) * a_i16.size(3));
    const int total = C * HW;
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_multiply_broadcast_i16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        a_i16.data_ptr<int16_t>(), b_1d_i16.data_ptr<int16_t>(),
        out_i16.data_ptr<int16_t>(), shift_total, C, HW, sa, sout);
    return out_i16;
}

at::Tensor drec_add_and_multiply_broadcast_i16_cuda(
    const at::Tensor& a_i16, const at::Tensor& b_i16, const at::Tensor& q_1d_i16,
    int shift_total, at::Tensor& out_i16)
{
    const int sa = check_nhwc_stride(a_i16, "addmul_a");
    const int sb = check_nhwc_stride(b_i16, "addmul_b");
    const int sout = check_nhwc_stride(out_i16, "addmul_out");
    const int C = static_cast<int>(a_i16.size(1));
    const int HW = static_cast<int>(a_i16.size(2) * a_i16.size(3));
    const int total = C * HW;
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_add_and_multiply_broadcast_i16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        a_i16.data_ptr<int16_t>(), b_i16.data_ptr<int16_t>(), q_1d_i16.data_ptr<int16_t>(),
        out_i16.data_ptr<int16_t>(), shift_total, C, HW, sa, sb, sout);
    return out_i16;
}

at::Tensor drec_divide_by_qdec_i16_inplace_cuda(
    at::Tensor& y_fp16, const at::Tensor& q_dec_i16, int b_qdec)
{
    const int sy = check_nhwc_stride(y_fp16, "div_y");
    const int sq = check_nhwc_stride(q_dec_i16, "div_q");
    const int C = static_cast<int>(y_fp16.size(1));
    const int HW = static_cast<int>(y_fp16.size(2) * y_fp16.size(3));
    const int total = C * HW;
    const float inv_scale = ldexpf(1.0f, -b_qdec);
    const int16_t min_q = static_cast<int16_t>(b_qdec > 0 ? (1 << (b_qdec - 1)) : 1);
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_divide_by_qdec_i16_inplace_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        y_fp16.data_ptr<at::Half>(), q_dec_i16.data_ptr<int16_t>(), inv_scale, min_q, C, HW, sy, sq);
    return y_fp16;
}

std::tuple<at::Tensor, at::Tensor> drec_build_index_dec_cuda(
    const at::Tensor& scales_i16, int b_scales, int skip_thres_i16,
    at::Tensor& out_u8, at::Tensor& cond_out_bool)
{
    TORCH_CHECK(b_scales >= 0 && b_scales < 16 && g_scale_lut_dev[b_scales] != nullptr,
                "DREC scale LUT not initialized for b_scales");
    const int ss = check_nhwc_stride(scales_i16, "idx_dec_scales");
    const int C = static_cast<int>(scales_i16.size(1));
    const int HW = static_cast<int>(scales_i16.size(2) * scales_i16.size(3));
    const int total = C * HW;
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_build_index_dec_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        scales_i16.data_ptr<int16_t>(), g_scale_lut_dev[b_scales],
        static_cast<int16_t>(skip_thres_i16), out_u8.data_ptr<uint8_t>(),
        cond_out_bool.data_ptr<bool>(), C, HW, ss);
    return { out_u8, cond_out_bool };
}

std::tuple<at::Tensor, at::Tensor> drec_build_index_enc_cuda(
    const at::Tensor& symbols_fp16, const at::Tensor& scales_i16, int b_scales, int skip_thres_i16,
    at::Tensor& out_i16, at::Tensor& cond_out_bool)
{
    TORCH_CHECK(b_scales >= 0 && b_scales < 16 && g_scale_lut_dev[b_scales] != nullptr,
                "DREC scale LUT not initialized for b_scales");
    const int ssym = check_nhwc_stride(symbols_fp16, "idx_enc_sym");
    const int ss = check_nhwc_stride(scales_i16, "idx_enc_scales");
    const int C = static_cast<int>(scales_i16.size(1));
    const int HW = static_cast<int>(scales_i16.size(2) * scales_i16.size(3));
    const int total = C * HW;
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_build_index_enc_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        symbols_fp16.data_ptr<at::Half>(), scales_i16.data_ptr<int16_t>(),
        g_scale_lut_dev[b_scales], static_cast<int16_t>(skip_thres_i16),
        out_i16.data_ptr<int16_t>(), cond_out_bool.data_ptr<bool>(), C, HW, ssym, ss);
    return { out_i16, cond_out_bool };
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> drec_process_with_mask_dmci_cuda(
    const at::Tensor& y_fp16, const at::Tensor& scales_i16, const at::Tensor& means_i16,
    const at::Tensor& mask_bool, int b_means, int b_yhat, int skip_thres_i16,
    at::Tensor& y_q_fp16, at::Tensor& y_hat_i16, at::Tensor& s_hat_i16)
{
    const int sy = check_nhwc_stride(y_fp16, "pwm_i_y");
    const int ss = check_nhwc_stride(scales_i16, "pwm_i_s");
    const int sm = check_nhwc_stride(means_i16, "pwm_i_m");
    const int smask = check_nhwc_stride(mask_bool, "pwm_i_mask");
    const int syq = check_nhwc_stride(y_q_fp16, "pwm_i_yq");
    const int syh = check_nhwc_stride(y_hat_i16, "pwm_i_yh");
    const int ssh = check_nhwc_stride(s_hat_i16, "pwm_i_sh");
    const int C = static_cast<int>(y_fp16.size(1));
    const int HW = static_cast<int>(y_fp16.size(2) * y_fp16.size(3));
    const int total = C * HW;
    const float inv_means = ldexpf(1.0f, -b_means);
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_process_with_mask_dmci_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        y_fp16.data_ptr<at::Half>(), scales_i16.data_ptr<int16_t>(), means_i16.data_ptr<int16_t>(),
        mask_bool.data_ptr<bool>(), b_means, b_yhat, inv_means, static_cast<int16_t>(skip_thres_i16),
        y_q_fp16.data_ptr<at::Half>(), y_hat_i16.data_ptr<int16_t>(), s_hat_i16.data_ptr<int16_t>(),
        C, HW, sy, ss, sm, smask, syq, syh, ssh);
    return { y_q_fp16, y_hat_i16, s_hat_i16 };
}

std::tuple<at::Tensor, at::Tensor> drec_process_with_mask_dmc_cuda(
    const at::Tensor& y_fp16, const at::Tensor& scales_i16, const at::Tensor& means_i16,
    const at::Tensor& mask_bool, int b_means, int b_yhat_pre, int b_yhat_out, int skip_thres_i16,
    bool add_inplace, bool multiply_qdec, const at::optional<at::Tensor>& q_dec_i16, int b_qdec,
    at::Tensor& y_q_fp16, at::Tensor& y_hat_i16)
{
    const int sy = check_nhwc_stride(y_fp16, "pwm_y");
    const int ss = check_nhwc_stride(scales_i16, "pwm_s");
    const int sm = check_nhwc_stride(means_i16, "pwm_m");
    const int smask = check_nhwc_stride(mask_bool, "pwm_mask");
    const int sq = q_dec_i16.has_value() ? check_nhwc_stride(*q_dec_i16, "pwm_q") : 0;
    const int syq = check_nhwc_stride(y_q_fp16, "pwm_yq");
    const int syh = check_nhwc_stride(y_hat_i16, "pwm_yh");
    const int C = static_cast<int>(y_fp16.size(1));
    const int HW = static_cast<int>(y_fp16.size(2) * y_fp16.size(3));
    const int total = C * HW;
    const float inv_means = ldexpf(1.0f, -b_means);
    const int16_t min_q = static_cast<int16_t>(b_qdec > 0 ? (1 << (b_qdec - 1)) : 1);
    const int16_t* q_ptr = q_dec_i16.has_value() ? q_dec_i16->data_ptr<int16_t>() : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (!add_inplace) {
        drec_process_with_mask_dmc_kernel<false, false><<<(total + 255) / 256, 256, 0, stream>>>(
            y_fp16.data_ptr<at::Half>(), scales_i16.data_ptr<int16_t>(), means_i16.data_ptr<int16_t>(),
            mask_bool.data_ptr<bool>(), q_ptr, b_means, b_yhat_pre, b_yhat_out, b_qdec,
            inv_means, static_cast<int16_t>(skip_thres_i16), min_q,
            y_q_fp16.data_ptr<at::Half>(), y_hat_i16.data_ptr<int16_t>(),
            C, HW, sy, ss, sm, smask, sq, syq, syh);
    } else if (!multiply_qdec) {
        drec_process_with_mask_dmc_kernel<true, false><<<(total + 255) / 256, 256, 0, stream>>>(
            y_fp16.data_ptr<at::Half>(), scales_i16.data_ptr<int16_t>(), means_i16.data_ptr<int16_t>(),
            mask_bool.data_ptr<bool>(), q_ptr, b_means, b_yhat_pre, b_yhat_out, b_qdec,
            inv_means, static_cast<int16_t>(skip_thres_i16), min_q,
            y_q_fp16.data_ptr<at::Half>(), y_hat_i16.data_ptr<int16_t>(),
            C, HW, sy, ss, sm, smask, sq, syq, syh);
    } else {
        drec_process_with_mask_dmc_kernel<true, true><<<(total + 255) / 256, 256, 0, stream>>>(
            y_fp16.data_ptr<at::Half>(), scales_i16.data_ptr<int16_t>(), means_i16.data_ptr<int16_t>(),
            mask_bool.data_ptr<bool>(), q_ptr, b_means, b_yhat_pre, b_yhat_out, b_qdec,
            inv_means, static_cast<int16_t>(skip_thres_i16), min_q,
            y_q_fp16.data_ptr<at::Half>(), y_hat_i16.data_ptr<int16_t>(),
            C, HW, sy, ss, sm, smask, sq, syq, syh);
    }
    return { y_q_fp16, y_hat_i16 };
}

at::Tensor drec_restore_y_cuda(
    const at::Tensor& y_fp16, const at::Tensor& means_i16, const at::Tensor& mask_bool,
    int b_means, int b_yhat_pre, int b_yhat_out, bool add_inplace, bool multiply_qdec,
    const at::optional<at::Tensor>& q_dec_i16, int b_qdec, at::Tensor& y_hat_i16)
{
    const int sy = check_nhwc_stride(y_fp16, "ry_y");
    const int sm = check_nhwc_stride(means_i16, "ry_m");
    const int smask = check_nhwc_stride(mask_bool, "ry_mask");
    const int sq = q_dec_i16.has_value() ? check_nhwc_stride(*q_dec_i16, "ry_q") : 0;
    const int syh = check_nhwc_stride(y_hat_i16, "ry_yh");
    const int C = static_cast<int>(y_fp16.size(1));
    const int HW = static_cast<int>(y_fp16.size(2) * y_fp16.size(3));
    const int total = C * HW;
    const int16_t min_q = static_cast<int16_t>(b_qdec > 0 ? (1 << (b_qdec - 1)) : 1);
    const int16_t* q_ptr = q_dec_i16.has_value() ? q_dec_i16->data_ptr<int16_t>() : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (!add_inplace) {
        drec_restore_y_kernel<false, false><<<(total + 255) / 256, 256, 0, stream>>>(
            y_fp16.data_ptr<at::Half>(), means_i16.data_ptr<int16_t>(), mask_bool.data_ptr<bool>(),
            q_ptr, b_means, b_yhat_pre, b_yhat_out, b_qdec, min_q, y_hat_i16.data_ptr<int16_t>(),
            C, HW, sy, sm, smask, sq, syh);
    } else if (!multiply_qdec) {
        drec_restore_y_kernel<true, false><<<(total + 255) / 256, 256, 0, stream>>>(
            y_fp16.data_ptr<at::Half>(), means_i16.data_ptr<int16_t>(), mask_bool.data_ptr<bool>(),
            q_ptr, b_means, b_yhat_pre, b_yhat_out, b_qdec, min_q, y_hat_i16.data_ptr<int16_t>(),
            C, HW, sy, sm, smask, sq, syh);
    } else {
        drec_restore_y_kernel<true, true><<<(total + 255) / 256, 256, 0, stream>>>(
            y_fp16.data_ptr<at::Half>(), means_i16.data_ptr<int16_t>(), mask_bool.data_ptr<bool>(),
            q_ptr, b_means, b_yhat_pre, b_yhat_out, b_qdec, min_q, y_hat_i16.data_ptr<int16_t>(),
            C, HW, sy, sm, smask, sq, syh);
    }
    return y_hat_i16;
}

at::Tensor drec_restore_y_4x_cuda(
    const at::Tensor& y_fp16, const at::Tensor& means_i16, const at::Tensor& mask_bool,
    int b_means, int b_yhat, bool add_inplace, at::Tensor& y_hat_i16)
{
    const int sy = check_nhwc_stride(y_fp16, "ry4_y");
    const int sm = check_nhwc_stride(means_i16, "ry4_m");
    const int smask = check_nhwc_stride(mask_bool, "ry4_mask");
    const int sout = check_nhwc_stride(y_hat_i16, "ry4_out");
    const int C_q = static_cast<int>(y_fp16.size(1));
    const int HW = static_cast<int>(y_fp16.size(2) * y_fp16.size(3));
    const int total = C_q * HW;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (add_inplace) {
        drec_restore_y_4x_kernel<true><<<(total + 255) / 256, 256, 0, stream>>>(
            y_fp16.data_ptr<at::Half>(), means_i16.data_ptr<int16_t>(), mask_bool.data_ptr<bool>(),
            b_means, b_yhat, y_hat_i16.data_ptr<int16_t>(), C_q, HW, sy, sm, smask, sout);
    } else {
        drec_restore_y_4x_kernel<false><<<(total + 255) / 256, 256, 0, stream>>>(
            y_fp16.data_ptr<at::Half>(), means_i16.data_ptr<int16_t>(), mask_bool.data_ptr<bool>(),
            b_means, b_yhat, y_hat_i16.data_ptr<int16_t>(), C_q, HW, sy, sm, smask, sout);
    }
    return y_hat_i16;
}

at::Tensor drec_restore_y_4x_add_mul_cuda(
    const at::Tensor& y_fp16, const at::Tensor& means_i16, const at::Tensor& mask_bool,
    const at::Tensor& y_hat_so_far_i16, const at::Tensor& q_1d_i16,
    int b_means, int b_yhat_pre, int b_q, int b_yhat_out, at::Tensor& out_i16)
{
    const int sy = check_nhwc_stride(y_fp16, "ry4m_y");
    const int sm = check_nhwc_stride(means_i16, "ry4m_m");
    const int smask = check_nhwc_stride(mask_bool, "ry4m_mask");
    const int syh = check_nhwc_stride(y_hat_so_far_i16, "ry4m_yh");
    const int sout = check_nhwc_stride(out_i16, "ry4m_out");
    const int C_q = static_cast<int>(y_fp16.size(1));
    const int HW = static_cast<int>(y_fp16.size(2) * y_fp16.size(3));
    const int total = C_q * HW;
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_restore_y_4x_add_mul_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        y_fp16.data_ptr<at::Half>(), means_i16.data_ptr<int16_t>(), mask_bool.data_ptr<bool>(),
        y_hat_so_far_i16.data_ptr<int16_t>(), q_1d_i16.data_ptr<int16_t>(),
        b_means, b_yhat_pre, b_q, b_yhat_out, out_i16.data_ptr<int16_t>(),
        C_q, HW, sy, sm, smask, syh, sout);
    return out_i16;
}

at::Tensor drec_single_part_4x_read_i16_cuda(
    const at::Tensor& x_i16, const at::Tensor& mask_bool, at::Tensor& out_i16)
{
    const int sx = check_nhwc_stride(x_i16, "sp4r_x");
    const int smask = check_nhwc_stride(mask_bool, "sp4r_mask");
    const int sout = check_nhwc_stride(out_i16, "sp4r_out");
    const int C_q = static_cast<int>(x_i16.size(1) / 4);
    const int HW = static_cast<int>(x_i16.size(2) * x_i16.size(3));
    const int total = C_q * HW;
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_single_part_4x_read_i16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        x_i16.data_ptr<int16_t>(), mask_bool.data_ptr<bool>(), out_i16.data_ptr<int16_t>(),
        C_q, HW, sx, smask, sout);
    return out_i16;
}

at::Tensor drec_single_part_4x_write_i16_cuda(const at::Tensor& x_i16, at::Tensor& out_i16)
{
    const int sx = check_nhwc_stride(x_i16, "sp4w_x");
    const int sout = check_nhwc_stride(out_i16, "sp4w_out");
    const int C_q = static_cast<int>(x_i16.size(1) / 4);
    const int HW = static_cast<int>(x_i16.size(2) * x_i16.size(3));
    const int total = C_q * HW;
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_single_part_4x_write_i16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        x_i16.data_ptr<int16_t>(), out_i16.data_ptr<int16_t>(), C_q, HW, sx, sout);
    return out_i16;
}

at::Tensor drec_add_i16_inplace_cuda(at::Tensor& dst_i16, const at::Tensor& src_i16)
{
    const int sdst = check_nhwc_stride(dst_i16, "add_dst");
    const int ssrc = check_nhwc_stride(src_i16, "add_src");
    const int C = static_cast<int>(dst_i16.size(1));
    const int HW = static_cast<int>(dst_i16.size(2) * dst_i16.size(3));
    const int total = C * HW;
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_add_i16_inplace_4d_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        dst_i16.data_ptr<int16_t>(), src_i16.data_ptr<int16_t>(), C, HW, sdst, ssrc);
    return dst_i16;
}

at::Tensor drec_prefix_mod_add_bias_i16_cuda(
    at::Tensor& y_hat_i16, const at::Tensor& unreceived_mask_bool, const at::Tensor& bias_1d_i16)
{
    const int syh = check_nhwc_stride(y_hat_i16, "pmod_yh");
    const int su = check_nhwc_stride(unreceived_mask_bool, "pmod_u");
    const int C = static_cast<int>(y_hat_i16.size(1));
    const int HW = static_cast<int>(y_hat_i16.size(2) * y_hat_i16.size(3));
    const int total = C * HW;
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_prefix_mod_add_bias_i16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        y_hat_i16.data_ptr<int16_t>(), unreceived_mask_bool.data_ptr<bool>(),
        bias_1d_i16.data_ptr<int16_t>(), C, HW, syh, su);
    return y_hat_i16;
}

at::Tensor drec_requant_i16_cuda(const at::Tensor& src_i16, int b_src, int b_dst, at::Tensor& dst_i16)
{
    const int ssrc = check_nhwc_stride(src_i16, "req_src");
    const int sdst = check_nhwc_stride(dst_i16, "req_dst");
    const int C = static_cast<int>(src_i16.size(1));
    const int HW = static_cast<int>(src_i16.size(2) * src_i16.size(3));
    const int total = C * HW;
    auto stream = at::cuda::getCurrentCUDAStream();
    drec_requant_i16_4d_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        src_i16.data_ptr<int16_t>(), dst_i16.data_ptr<int16_t>(), b_src - b_dst, C, HW, ssrc, sdst);
    return dst_i16;
}

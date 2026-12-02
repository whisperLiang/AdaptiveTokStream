// Deterministic Reference & Entropy Core (DREC) CUDA kernels.
// Exact INT16 fixed-point arithmetic using PTX s8/u8 limb Tensor Core MMA.
#pragma once

#include <torch/extension.h>
#include <cstdint>

enum class DrecEpilogue : int {
    Bias = 0,
    BiasWSiLU = 1,
    BiasWSiLUChunkAdd = 2,
    BiasShortcut = 3,
    BiasShortcut2 = 4,
    BiasWithQuant = 5,
    BiasShortcutWithQuant = 6,
};

void drec_set_wsilu_lut(const at::Tensor& lut_i16);
void drec_set_scale_lut(int scale_bits, const at::Tensor& lut_u8);

at::Tensor drec_conv1x1_cuda(
    const at::Tensor& x_i16,
    const at::Tensor& w_hi_i8,
    const at::Tensor& w_lo_u8,
    const at::Tensor& bias_i64,
    const at::Tensor& shift_out_i8,
    const at::Tensor& shift_q13_i8,
    int b_out,
    DrecEpilogue epilogue,
    const at::optional<at::Tensor>& sc1_i16,
    int b_sc1,
    const at::optional<at::Tensor>& sc2_i16,
    int b_sc2,
    const at::optional<at::Tensor>& quant_i16,
    int b_q_shift,
    at::Tensor& out_i16);

at::Tensor drec_d3x3_cuda(
    const at::Tensor& x_i16,
    const at::Tensor& w_i16,
    const at::Tensor& shift_i8,
    at::Tensor& out_i16);

at::Tensor drec_pixel_shuffle_2_i16_cuda(const at::Tensor& x_i16, at::Tensor& out_i16);
at::Tensor drec_pixel_unshuffle_2_i16_cuda(const at::Tensor& x_i16, at::Tensor& out_i16);
at::Tensor drec_replicate_pad_i16_cuda(const at::Tensor& x_i16, int padB, int padR, at::Tensor& out_i16);
at::Tensor drec_slice_i16_cuda(const at::Tensor& x_i16, int H, int W, at::Tensor& out_i16);

at::Tensor drec_int8_to_i16_shifted_cuda(const at::Tensor& x_i8, int shift_left, at::Tensor& out_i16);
at::Tensor drec_int16_to_fp16_cuda(const at::Tensor& x_i16, int b_in, at::Tensor& out_fp16);
at::Tensor drec_fp16_to_int16_cuda(const at::Tensor& x_fp16, int b_out, at::Tensor& out_i16);
at::Tensor drec_fp16_unshuffle_8_to_i16_cuda(const at::Tensor& frame_fp16, int b_out, at::Tensor& out_i16);
at::Tensor drec_pixel_shuffle_8_to_fp16_cuda(const at::Tensor& x_i16, int b_in, bool clamp_half, at::Tensor& out_fp16);

at::Tensor drec_multiply_broadcast_i16_cuda(
    const at::Tensor& a_i16,
    const at::Tensor& b_1d_i16,
    int shift_total,
    at::Tensor& out_i16);

at::Tensor drec_add_and_multiply_broadcast_i16_cuda(
    const at::Tensor& a_i16,
    const at::Tensor& b_i16,
    const at::Tensor& q_1d_i16,
    int shift_total,
    at::Tensor& out_i16);

at::Tensor drec_divide_by_qdec_i16_inplace_cuda(
    at::Tensor& y_fp16,
    const at::Tensor& q_dec_i16,
    int b_qdec);

std::tuple<at::Tensor, at::Tensor> drec_build_index_dec_cuda(
    const at::Tensor& scales_i16,
    int b_scales,
    int skip_thres_i16,
    at::Tensor& out_u8,
    at::Tensor& cond_out_bool);

std::tuple<at::Tensor, at::Tensor> drec_build_index_enc_cuda(
    const at::Tensor& symbols_fp16,
    const at::Tensor& scales_i16,
    int b_scales,
    int skip_thres_i16,
    at::Tensor& out_i16,
    at::Tensor& cond_out_bool);

std::tuple<at::Tensor, at::Tensor, at::Tensor> drec_process_with_mask_dmci_cuda(
    const at::Tensor& y_fp16,
    const at::Tensor& scales_i16,
    const at::Tensor& means_i16,
    const at::Tensor& mask_bool,
    int b_means,
    int b_yhat,
    int skip_thres_i16,
    at::Tensor& y_q_fp16,
    at::Tensor& y_hat_i16,
    at::Tensor& s_hat_i16);

std::tuple<at::Tensor, at::Tensor> drec_process_with_mask_dmc_cuda(
    const at::Tensor& y_fp16,
    const at::Tensor& scales_i16,
    const at::Tensor& means_i16,
    const at::Tensor& mask_bool,
    int b_means,
    int b_yhat_pre,
    int b_yhat_out,
    int skip_thres_i16,
    bool add_inplace,
    bool multiply_qdec,
    const at::optional<at::Tensor>& q_dec_i16,
    int b_qdec,
    at::Tensor& y_q_fp16,
    at::Tensor& y_hat_i16);

at::Tensor drec_restore_y_cuda(
    const at::Tensor& y_fp16,
    const at::Tensor& means_i16,
    const at::Tensor& mask_bool,
    int b_means,
    int b_yhat_pre,
    int b_yhat_out,
    bool add_inplace,
    bool multiply_qdec,
    const at::optional<at::Tensor>& q_dec_i16,
    int b_qdec,
    at::Tensor& y_hat_i16);

at::Tensor drec_restore_y_4x_cuda(
    const at::Tensor& y_fp16,
    const at::Tensor& means_i16,
    const at::Tensor& mask_bool,
    int b_means,
    int b_yhat,
    bool add_inplace,
    at::Tensor& y_hat_i16);

at::Tensor drec_restore_y_4x_add_mul_cuda(
    const at::Tensor& y_fp16,
    const at::Tensor& means_i16,
    const at::Tensor& mask_bool,
    const at::Tensor& y_hat_so_far_i16,
    const at::Tensor& q_1d_i16,
    int b_means,
    int b_yhat_pre,
    int b_q,
    int b_yhat_out,
    at::Tensor& out_i16);

at::Tensor drec_single_part_4x_read_i16_cuda(
    const at::Tensor& x_i16,
    const at::Tensor& mask_bool,
    at::Tensor& out_i16);

at::Tensor drec_single_part_4x_write_i16_cuda(
    const at::Tensor& x_i16,
    at::Tensor& out_i16);

at::Tensor drec_add_i16_inplace_cuda(at::Tensor& dst_i16, const at::Tensor& src_i16);

at::Tensor drec_prefix_mod_add_bias_i16_cuda(
    at::Tensor& y_hat_i16,
    const at::Tensor& unreceived_mask_bool,
    const at::Tensor& bias_1d_i16);

at::Tensor drec_requant_i16_cuda(
    const at::Tensor& src_i16,
    int b_src,
    int b_dst,
    at::Tensor& dst_i16);

// Deterministic Reference & Entropy Core (DREC) Low-Delay (DMCLD) Proxy implementation.

#include "drec_dmc_ld_proxy.h"

#include <algorithm>
#include <c10/cuda/CUDAGuard.h>
#include <torch/torch.h>

#include "common_cpp.h"
#include "cuda_check.h"
#include "def_elementwise.h"
#include "memory_pool.h"

DrecDMCLDProxy::DrecDMCLDProxy()
{
    CUDA_CHECK(cudaMallocHost((void**)&m_size_ptr, sizeof(int)));
    CUDA_CHECK(cudaEventCreateWithFlags(&m_event_y, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&m_event_z_ready, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&m_event_y_ready, cudaEventDisableTiming));
    m_thread = std::thread(&DrecDMCLDProxy::worker, this);
}

DrecDMCLDProxy::~DrecDMCLDProxy()
{
    {
        std::lock_guard<std::mutex> lk(m_mutex_pending);
        m_finish = true;
    }
    m_cv_pending.notify_all();
    if (m_thread.joinable()) {
        m_thread.join();
    }
    cudaEventDestroy(m_event_y);
    cudaEventDestroy(m_event_z_ready);
    cudaEventDestroy(m_event_y_ready);
    cudaFreeHost(m_size_ptr);
    clear_cuda_graph();
}

at::Tensor DrecDMCLDProxy::run_feature_adaptor_i(const at::Tensor& x)
{
    auto out = m_fai[0].forward(x);
    out = m_fai[1].forward(out);
    out = m_fai[2].forward(out);
    return m_fai[3].forward(out);
}

at::Tensor DrecDMCLDProxy::run_feature_adaptor_m(const at::Tensor& x)
{
    auto out = m_fam[0].forward(x);
    out = m_fam[1].forward(out);
    out = m_fam[2].forward(out);
    return m_fam[3].forward(out);
}

at::Tensor DrecDMCLDProxy::run_feature_extractor(const at::Tensor& x)
{
    auto out = m_fext[0].forward(x);
    for (int i = 1; i < 5; ++i) out = m_fext[i].forward(out);
    return out;
}

at::Tensor DrecDMCLDProxy::run_temporal_prior(const at::Tensor& x)
{
    return m_tpe.forward(x);
}

at::Tensor DrecDMCLDProxy::run_hyper_decoder(const at::Tensor& x)
{
    auto out = m_hd_conv0.forward(x);
    out = m_hd_conv1.forward(out);
    return m_hd_conv2.forward(out);
}

at::Tensor DrecDMCLDProxy::run_prior_fusion(const at::Tensor& x)
{
    auto out = m_pf[0].forward(x);
    out = m_pf[1].forward(out);
    out = m_pf[2].forward(out);
    return drec_conv1x1_cuda(
        out, m_pf_conv3.w_hi, m_pf_conv3.w_lo, m_pf_conv3.bias_i64,
        m_pf_conv3.shift_out, m_pf_conv3.shift_q13, m_pf_conv3.b_out,
        DrecEpilogue::Bias, at::nullopt, 0, at::nullopt, 0, at::nullopt, 0, m_pf_conv3_out);
}

at::Tensor DrecDMCLDProxy::run_spatial_prior(const at::Tensor& x)
{
    auto out = m_sp[0].forward(x);
    out = m_sp[1].forward(out);
    return drec_conv1x1_cuda(
        out, m_sp_conv2.w_hi, m_sp_conv2.w_lo, m_sp_conv2.bias_i64,
        m_sp_conv2.shift_out, m_sp_conv2.shift_q13, m_sp_conv2.b_out,
        DrecEpilogue::Bias, at::nullopt, 0, at::nullopt, 0, at::nullopt, 0, m_sp_conv2_out);
}

at::Tensor DrecDMCLDProxy::run_decoder(const at::Tensor& y_hat, const at::Tensor& quant_i16)
{
    m_dec_up.forward(y_hat);
    auto out = m_dec_conv[0].forward(m_cat_decoder_i16);
    out = m_dec_conv[1].forward(out);
    out = m_dec_conv[2].forward(out);
    const int b_q_shift = m_b_dec_pre_q + m_b_q_decoder - m_b_feature_p;
    return drec_conv1x1_cuda(
        out, m_dec_conv2.w_hi, m_dec_conv2.w_lo, m_dec_conv2.bias_i64,
        m_dec_conv2.shift_out, m_dec_conv2.shift_q13, m_dec_conv2.b_out,
        DrecEpilogue::BiasWithQuant, at::nullopt, 0, at::nullopt, 0, quant_i16, b_q_shift, m_dec_conv2_out);
}

at::Tensor DrecDMCLDProxy::run_recon_head_reset(const at::Tensor& x)
{
    auto out = m_rhr[0].forward(x);
    out = m_rhr[1].forward(out);
    out = m_rhr[2].forward(out);
    return drec_conv1x1_cuda(
        out, m_rhr_head.w_hi, m_rhr_head.w_lo, m_rhr_head.bias_i64,
        m_rhr_head.shift_out, m_rhr_head.shift_q13, m_rhr_head.b_out,
        DrecEpilogue::Bias, at::nullopt, 0, at::nullopt, 0, at::nullopt, 0, m_rhr_head_out);
}

at::Tensor DrecDMCLDProxy::run_recon_head_display(const at::Tensor& x_i16)
{
    drec_int16_to_fp16_cuda(x_i16, m_b_feature_p, m_feature_p_fp16);
    return m_recon_head_display.forward(m_feature_p_fp16);
}

void DrecDMCLDProxy::add_ref_feature_from_frame(const at::Tensor& frame, bool apply_adaptor)
{
    pre_allocate_tensors(frame);
    m_feature_i = drec_fp16_unshuffle_8_to_i16_cuda(frame, m_b_feature_i, m_feature_i);
    if (apply_adaptor) {
        m_memory = run_feature_adaptor_i(m_feature_i);
        m_ctx = run_feature_extractor(m_memory);
        m_temporal_params = run_temporal_prior(m_memory);
    }
    m_memory_has_value = apply_adaptor;
}

void DrecDMCLDProxy::pht_analyze(const at::Tensor& x, int qp, int padding_b, int padding_r)
{
    m_enc_unshuffle_out = pad_and_unshuffle_8_cuda(x, padding_b, padding_r, m_enc_unshuffle_out);
    auto lambda_enc_0 = [&](int q) {
        drec_int16_to_fp16_cuda(m_ctx, m_b_ctx, m_ctx_fp16);
        auto y = m_encoder.forward(m_cat_encoder_fp16, m_q_encoder[q]);
        auto y_pad = pad_for_y(y, m_y_pad);
        auto z = m_hyper_encoder.forward(y_pad);
        std::tie(m_z_hat_fp16, m_z_hat_io) = round_z_cuda(z, m_z_hat_fp16, m_z_hat_io);
        m_z_hat_i16 = drec_int8_to_i16_shifted_cuda(m_z_hat_io, m_b_z, m_z_hat_i16);

        m_hyper_params_pad4 = run_hyper_decoder(m_z_hat_i16);
        if (m_hyper_params_pad4.data_ptr() != m_hyper_params.data_ptr()) {
            m_hyper_params = drec_slice_i16_cuda(
                m_hyper_params_pad4, static_cast<int>(m_temporal_params.size(2)),
                static_cast<int>(m_temporal_params.size(3)), m_hyper_params);
        }
        m_temporal_params = drec_multiply_broadcast_i16_cuda(
            m_temporal_params, m_q_feature_i16[q], m_b_tp_in + m_b_q_feature - m_b_tp_out, m_temporal_params);
        m_common_params = run_prior_fusion(m_cat_prior_fusion);

        auto [q_dec, scales, means] = chunk_tensors_3(m_common_params);
        y = drec_divide_by_qdec_i16_inplace_cuda(y, q_dec, m_b_q_dec_common);
        std::tie(m_y_q, m_y_hat) = drec_process_with_mask_dmc_cuda(
            y, scales, means, m_mask_0, m_b_means_common, m_b_yhat_pre, m_b_yhat_pre, m_skip_thres_i16,
            false, false, at::nullopt, 0, m_y_q, m_y_hat);
        m_means = run_spatial_prior(m_cat_spatial_prior);
        std::tie(m_y_q, m_y_hat) = drec_process_with_mask_dmc_cuda(
            y, scales, m_means, m_mask_1, m_b_means_spatial, m_b_yhat_pre, m_b_yhat_final, m_skip_thres_i16,
            true, true, q_dec, m_b_q_dec_common, m_y_q, m_y_hat);
        std::tie(m_y_symbol_prev, m_skip_cond) = drec_build_index_enc_cuda(
            m_y_q, scales, m_b_scales, m_skip_thres_i16, m_y_symbol_prev, m_skip_cond);
        std::tie(m_y_symbol, m_y_size, m_y_num) = conditional_index_part1_cuda(
            m_y_symbol_prev, m_skip_cond, m_y_symbol, m_y_size, m_y_num);
    };
    run(lambda_enc_0, m_gexec_enc_0, qp);
}

void DrecDMCLDProxy::decode_prior(int qp)
{
    m_z_hat_i16 = drec_int8_to_i16_shifted_cuda(m_z_hat_io, m_b_z, m_z_hat_i16);
    m_hyper_params_pad4 = run_hyper_decoder(m_z_hat_i16);
    if (m_hyper_params_pad4.data_ptr() != m_hyper_params.data_ptr()) {
        m_hyper_params = drec_slice_i16_cuda(
            m_hyper_params_pad4, static_cast<int>(m_temporal_params.size(2)),
            static_cast<int>(m_temporal_params.size(3)), m_hyper_params);
    }
    m_temporal_params = drec_multiply_broadcast_i16_cuda(
        m_temporal_params, m_q_feature_i16[qp], m_b_tp_in + m_b_q_feature - m_b_tp_out, m_temporal_params);
    m_common_params = run_prior_fusion(m_cat_prior_fusion);
    const auto [q_dec, scales, means] = chunk_tensors_3(m_common_params);
    std::tie(m_y_indexes_prev, m_skip_cond) = drec_build_index_dec_cuda(
        scales, m_b_scales, m_skip_thres_i16, m_y_indexes_prev, m_skip_cond);
    std::tie(m_y_indexes, m_y_size, m_y_num) = conditional_index_part1_cuda(
        m_y_indexes_prev, m_skip_cond, m_y_indexes, m_y_size, m_y_num);
}

void DrecDMCLDProxy::restore_y_latents(const at::Tensor& residuals)
{
    const auto [q_dec, scales, means] = chunk_tensors_3(m_common_params);
    m_y_hat = drec_restore_y_cuda(
        residuals, means, m_mask_0, m_b_means_common, m_b_yhat_pre, m_b_yhat_pre,
        false, false, at::nullopt, 0, m_y_hat);
    m_means = run_spatial_prior(m_cat_spatial_prior);
    m_y_hat = drec_restore_y_cuda(
        residuals, m_means, m_mask_1, m_b_means_spatial, m_b_yhat_pre, m_b_yhat_final,
        true, true, q_dec, m_b_q_dec_common, m_y_hat);
}

void DrecDMCLDProxy::reconstruct_y(const at::Tensor& residuals, int qp)
{
    restore_y_latents(residuals);
    m_feature_p = run_decoder(m_y_hat, m_q_decoder_i16[qp]);
}

void DrecDMCLDProxy::ensure_prefix_masks()
{
    if (!m_has_prefix_mod || m_prefix_masks_ready || !m_mask_0.defined()) return;
    const at::Tensor masks[2] = { m_mask_0, m_mask_1 };
    auto ch = at::arange(g_ch_y, m_mask_0.options().dtype(at::kLong)).view({ 1, g_ch_y, 1, 1 });
    auto band = at::div(at::remainder(ch, 64), 8, "trunc");
    auto received = at::zeros_like(m_mask_0);
    for (int g = 0; g < 2; ++g) {
        for (int b = 0; b < 8; ++b) {
            received = received | (masks[g] & band.eq(b));
            m_pht_unreceived_16[8 * g + b] = received.logical_not().contiguous(at::MemoryFormat::ChannelsLast);
        }
    }
    if (!m_pht_q_dec_active_i16.defined()) {
        m_pht_q_dec_active_i16 = at::empty({ g_ch_d }, m_q_decoder_i16[0].options());
    }
    m_prefix_masks_ready = true;
}

void DrecDMCLDProxy::prepare_context(bool has_memory)
{
    apply_feature_adaptor(has_memory);
    m_temporal_params = run_temporal_prior(m_memory);
    m_ctx = run_feature_extractor(m_memory);
}

void DrecDMCLDProxy::pht_prepare()
{
    run([&](bool has_memory) { prepare_context(has_memory); }, m_gexec_pht_context, m_memory_has_value);
}

void DrecDMCLDProxy::pht_prior(const at::Tensor& z, int qp)
{
    m_z_height = static_cast<int>(m_z_hat_io.size(2));
    m_z_width = static_cast<int>(m_z_hat_io.size(3));
    m_z_hat_io.copy_(z);
    run([&](int q) { decode_prior(q); }, m_gexec_dec_1, qp);
}

std::vector<at::Tensor> DrecDMCLDProxy::pht_symbols(bool encoding) const
{
    if (encoding) return { m_z_hat_io, m_y_q, m_y_symbol_prev, m_skip_cond };
    return { m_z_hat_io, m_y_q_r, m_y_indexes_prev, m_skip_cond };
}

std::vector<at::Tensor> DrecDMCLDProxy::pht_conditions(int qp) const
{
    return { m_q_encoder[qp], m_q_decoder_i16[qp], m_q_feature_i16[qp], m_common_params,
             m_means, m_y_hat, m_z_hat_i16 };
}

std::vector<at::Tensor> DrecDMCLDProxy::pht_masks() const
{
    return { m_mask_0, m_mask_1 };
}

void DrecDMCLDProxy::pht_render(const at::Tensor& residuals, int qp, bool reset,
                                int stage, int total_layers)
{
    m_y_q_r.copy_(residuals);
    if (m_has_prefix_mod) {
        ensure_prefix_masks();
        const int slot = std::clamp((stage * 16) / total_layers - 1, 0, 15);
        run([&]() { restore_y_latents(m_y_q_r); }, m_gexec_pht_restore);
        if (slot < 15) {
            drec_prefix_mod_add_bias_i16_cuda(m_y_hat, m_pht_unreceived_16[slot], m_pht_prefix_bias_i16[qp][slot]);
        }
        m_pht_q_dec_active_i16.copy_(m_pht_prefix_scale_i16[qp][slot], true);
        run([&]() { m_feature_p = run_decoder(m_y_hat, m_pht_q_dec_active_i16); }, m_gexec_pht_decoder_mod);
    } else {
        run([&](int q) { reconstruct_y(m_y_q_r, q); }, m_gexec_pht_synthesis, qp);
    }
    if (reset) {
        run([&]() { m_feature_i = run_recon_head_reset(m_feature_p); }, m_gexec_pht_refresh);
    }
}

at::Tensor DrecDMCLDProxy::pht_display()
{
    run([&]() { m_x_hat = run_recon_head_display(m_feature_p); }, m_gexec_pht_display);
    return m_x_hat;
}

void DrecDMCLDProxy::pht_load_reference(const std::vector<at::Tensor>& reference, bool refresh)
{
    if (refresh) {
        m_feature_i.copy_(reference.at(0));
    } else {
        m_memory.copy_(reference.at(0));
        m_feature_p.copy_(reference.at(1));
    }
    m_memory_has_value = !refresh;
}

std::vector<at::Tensor> DrecDMCLDProxy::audit_reference(bool intra) const
{
    if (intra) return { m_feature_i.clone() };
    return { m_memory.clone(), m_feature_p.clone() };
}

std::vector<at::Tensor> DrecDMCLDProxy::audit_context() const
{
    return { m_memory.clone(), m_ctx.clone() };
}

py::tuple DrecDMCLDProxy::compress(const at::Tensor& x, int qp, bool reset_feature_memory,
                                   int padding_b, int padding_r)
{
    m_result_ready = false;
    m_worker_error = nullptr;
    m_qp = qp;
    auto stream = at::cuda::getCurrentCUDAStream();

    pht_analyze(x, qp, padding_b, padding_r);

    CUDA_CHECK(cudaEventRecord(m_event_y, stream));
    {
        std::unique_lock<std::mutex> lk(m_mutex_pending);
        m_pending = true;
        m_pending_work = DMCWorkType::Encode;
    }
    m_cv_pending.notify_one();

    auto lambda_enc_1 = [&](int q, bool reset_mem) {
        m_feature_p = run_decoder(m_y_hat, m_q_decoder_i16[q]);
        add_ref_feature_and_apply_adaptor(m_feature_p, reset_mem);
        m_temporal_params = run_temporal_prior(m_memory);
    };
    run(lambda_enc_1, m_gexec_enc_1, m_qp, reset_feature_memory);

    std::unique_lock<std::mutex> lk(m_mutex_result);
    m_cv_result.wait(lk, [this] { return m_result_ready || m_finish; });
    if (m_worker_error) std::rethrow_exception(m_worker_error);
    if (m_result_ready) {
        return py::make_tuple(m_entropy_encoder.get_encoded_stream(), m_entropy_coder_parallel);
    }
    return py::make_tuple(py::array_t<uint8_t>(0), 1);
}

at::Tensor DrecDMCLDProxy::decompress(const py::array_t<uint8_t>& bit_stream, int qp, int height,
                                      int width, int entropy_coder_parallel, bool reset_feature_memory)
{
    m_result_ready = false;
    m_worker_error = nullptr;
    m_entropy_coder_parallel = entropy_coder_parallel;
    py::buffer_info bit_stream_buf = bit_stream.request();
    m_bit_stream = static_cast<uint8_t*>(bit_stream_buf.ptr);
    m_bit_stream_size = static_cast<int>(bit_stream.size());
    m_z_height = (height + 63) / 64;
    m_z_width = (width + 63) / 64;
    m_qp = qp;

    auto stream = at::cuda::getCurrentCUDAStream();

    {
        std::unique_lock<std::mutex> lk(m_mutex_pending);
        m_pending = true;
        m_pending_work = DMCWorkType::DecodeZ;
    }
    m_cv_pending.notify_one();

    auto lambda_dec_0 = [&](bool memory_has_value) {
        apply_feature_adaptor(memory_has_value);
        m_temporal_params = run_temporal_prior(m_memory);
    };
    run(lambda_dec_0, m_gexec_dec_0, m_memory_has_value);

    {
        std::unique_lock<std::mutex> lk(m_mutex_result);
        m_cv_result.wait(lk, [this] { return m_result_ready || m_finish; });
        if (m_worker_error) {
            auto err = m_worker_error;
            m_worker_error = nullptr;
            m_result_ready = false;
            std::rethrow_exception(err);
        }
        m_result_ready = false;
    }
    CUDA_CHECK(cudaStreamWaitEvent(stream, m_event_z_ready));

    run([&](int q) { decode_prior(q); }, m_gexec_dec_1, m_qp);

    CUDA_CHECK(cudaEventRecord(m_event_y, stream));
    {
        std::unique_lock<std::mutex> lk(m_mutex_pending);
        m_pending = true;
        m_pending_work = DMCWorkType::DecodeY;
    }
    m_cv_pending.notify_one();

    run([&]() { m_ctx = run_feature_extractor(m_memory); }, m_gexec_dec_2);

    {
        std::unique_lock<std::mutex> lk(m_mutex_result);
        m_cv_result.wait(lk, [this] { return m_result_ready || m_finish; });
        if (m_worker_error) {
            auto err = m_worker_error;
            m_worker_error = nullptr;
            m_result_ready = false;
            std::rethrow_exception(err);
        }
        m_result_ready = false;
    }
    CUDA_CHECK(cudaStreamWaitEvent(stream, m_event_y_ready));

    auto lambda_dec_3 = [&](int q, bool do_reset) {
        m_y_q_r = conditional_recover_with_type_conversion_cuda(
            m_y_decoded, m_skip_cond, m_y_num, at::kHalf, m_y_q_r);
        reconstruct_y(m_y_q_r, q);
        if (do_reset) {
            m_feature_i = run_recon_head_reset(m_feature_p);
        }
        m_x_hat = run_recon_head_display(m_feature_p);
    };
    run(lambda_dec_3, m_gexec_dec_3, m_qp, reset_feature_memory);
    m_memory_has_value = !reset_feature_memory;
    return m_x_hat;
}

void DrecDMCLDProxy::set_drec_param(const std::map<std::string, at::Tensor>& state_dict,
                                    const std::map<std::string, at::Tensor>& drec_tensors,
                                    const std::map<std::string, int>& drec_ints,
                                    float /*skip_threshold*/)
{
    m_device = state_dict.at("q_encoder").device();
    auto q_encoder = state_dict.at("q_encoder");
    auto q_decoder_i16 = drec_tensors.at("q_decoder_i16");
    auto q_feature_i16 = drec_tensors.at("q_feature_i16");
    for (int i = 0; i < g_qp_num; ++i) {
        m_q_encoder[i] = q_encoder.index({ at::indexing::Slice(i, i + 1), at::indexing::Slice(),
                                           at::indexing::None, at::indexing::None });
        m_q_decoder_i16[i] = q_decoder_i16[i].contiguous();
        m_q_feature_i16[i] = q_feature_i16[i].contiguous();
    }

    m_has_prefix_mod = drec_tensors.count("pht_prefix_bias_i16") > 0
                    && drec_tensors.count("pht_prefix_scale_i16") > 0;
    m_prefix_masks_ready = false;
    destroy_cuda_graph_exec(m_gexec_pht_restore);
    destroy_cuda_graph_exec(m_gexec_pht_decoder_mod);
    if (m_has_prefix_mod) {
        auto bias = drec_tensors.at("pht_prefix_bias_i16");
        auto scale = drec_tensors.at("pht_prefix_scale_i16");
        for (int i = 0; i < g_qp_num; ++i) {
            for (int s = 0; s < 16; ++s) {
                m_pht_prefix_bias_i16[i][s] = bias[i][s].contiguous();
                m_pht_prefix_scale_i16[i][s] = scale[i][s].contiguous();
            }
        }
    }

    m_encoder.set_param(get_submodule_state_dict(state_dict, "encoder."));
    m_hyper_encoder.set_param(get_submodule_state_dict(state_dict, "hyper_encoder."));
    m_recon_head_display.set_param(get_submodule_state_dict(state_dict, "recon_head."));

    for (int i = 0; i < 4; ++i) {
        m_fai[i].set_param(drec_tensors, drec_ints, "feature_adaptor_i.conv." + std::to_string(i) + ".");
        m_fam[i].set_param(drec_tensors, drec_ints, "feature_adaptor_m.conv." + std::to_string(i) + ".");
    }
    for (int i = 0; i < 5; ++i) {
        m_fext[i].set_param(drec_tensors, drec_ints, "feature_extractor.conv." + std::to_string(i) + ".");
    }
    m_tpe.set_param(drec_tensors, drec_ints, "temporal_prior_encoder.conv.", false);
    m_hd_conv0.set_param(drec_tensors, drec_ints, "hyper_decoder.conv.0.", false);
    m_hd_conv1.set_param(drec_tensors, drec_ints, "hyper_decoder.conv.1.", false);
    m_hd_conv2.set_param(drec_tensors, drec_ints, "hyper_decoder.conv.2.");

    for (int i = 0; i < 3; ++i) {
        m_pf[i].set_param(drec_tensors, drec_ints, "y_prior_fusion.conv." + std::to_string(i) + ".");
    }
    m_pf_conv3.set_param(drec_tensors, drec_ints, "y_prior_fusion.conv.3.");

    for (int i = 0; i < 2; ++i) {
        m_sp[i].set_param(drec_tensors, drec_ints, "y_spatial_prior.conv." + std::to_string(i) + ".");
    }
    m_sp_conv2.set_param(drec_tensors, drec_ints, "y_spatial_prior.conv.2.");

    m_dec_up.set_param(drec_tensors, drec_ints, "decoder.up.");
    for (int i = 0; i < 3; ++i) {
        m_dec_conv[i].set_param(drec_tensors, drec_ints, "decoder.conv1." + std::to_string(i) + ".");
    }
    m_dec_conv2.set_param(drec_tensors, drec_ints, "decoder.conv2.");

    for (int i = 0; i < 3; ++i) {
        m_rhr[i].set_param(drec_tensors, drec_ints, "recon_head.conv." + std::to_string(i) + ".");
    }
    m_rhr_head.set_param(drec_tensors, drec_ints, "recon_head.head.");

    m_b_feature_i = drec_ints.at("b_feature_i");
    m_b_z = drec_ints.at("b_z");
    m_b_ctx = drec_ints.at("b_ctx");
    m_b_feature_p = drec_ints.at("b_feature_p");
    m_b_q_dec_common = drec_ints.at("b_q_dec_common");
    m_b_scales = drec_ints.at("b_scales");
    m_b_means_common = drec_ints.at("b_means_common");
    m_b_means_spatial = drec_ints.at("b_means_spatial");
    m_b_yhat_pre = drec_ints.at("b_yhat_pre");
    m_b_yhat_final = drec_ints.at("b_yhat_final");
    m_b_tp_in = drec_ints.at("b_tp_in");
    m_b_tp_out = drec_ints.at("b_tp_out");
    m_b_q_feature = drec_ints.at("b_q_feature");
    m_b_q_decoder = drec_ints.at("b_q_decoder");
    m_b_dec_pre_q = drec_ints.at("b_dec_pre_q");
    m_skip_thres_i16 = drec_ints.at("skip_thres_i16");

    auto z_cdf = tensor_to_vector_1d<int>(state_dict.at("bit_estimator_z.quantized_cdf"));
    auto z_len = tensor_to_vector_1d<int>(state_dict.at("bit_estimator_z.cdf_length"));
    auto y_cdf = tensor_to_vector_1d<int>(state_dict.at("gaussian_encoder.quantized_cdf"));
    auto y_len = tensor_to_vector_1d<int>(state_dict.at("gaussian_encoder.cdf_length"));
    m_entropy_encoder.set_cdf(z_cdf, z_len, 0);
    m_entropy_encoder.set_cdf(y_cdf, y_len, 1);
    m_entropy_decoder.set_cdf(z_cdf, z_len, 0);
    m_entropy_decoder.set_cdf(y_cdf, y_len, 1);
}

void DrecDMCLDProxy::add_ref_feature_and_apply_adaptor(const at::Tensor& feature, bool reset_feature_memory)
{
    if (reset_feature_memory) {
        m_feature_i = run_recon_head_reset(feature);
        m_memory = run_feature_adaptor_i(m_feature_i);
    } else {
        m_memory = run_feature_adaptor_m(m_cat_feature_adaptor_m);
    }
    m_ctx = run_feature_extractor(m_memory);
}

void DrecDMCLDProxy::apply_feature_adaptor(bool memory_has_value)
{
    if (memory_has_value) {
        m_memory = run_feature_adaptor_m(m_cat_feature_adaptor_m);
    } else {
        m_memory = run_feature_adaptor_i(m_feature_i);
    }
}

void DrecDMCLDProxy::clear_cuda_graph()
{
    for (int i = 0; i < g_qp_num; ++i) {
        destroy_cuda_graph_exec(m_gexec_enc_0[i]);
        destroy_cuda_graph_exec(m_gexec_pht_synthesis[i]);
        destroy_cuda_graph_exec(m_gexec_dec_1[i]);
        for (int j = 0; j < 2; ++j) {
            destroy_cuda_graph_exec(m_gexec_enc_1[i][j]);
            destroy_cuda_graph_exec(m_gexec_dec_3[i][j]);
        }
    }
    for (int i = 0; i < 2; ++i) {
        destroy_cuda_graph_exec(m_gexec_dec_0[i]);
        destroy_cuda_graph_exec(m_gexec_pht_context[i]);
    }
    destroy_cuda_graph_exec(m_gexec_dec_2);
    destroy_cuda_graph_exec(m_gexec_pht_restore);
    destroy_cuda_graph_exec(m_gexec_pht_decoder_mod);
    destroy_cuda_graph_exec(m_gexec_pht_display);
    destroy_cuda_graph_exec(m_gexec_pht_refresh);
}

std::tuple<at::Tensor, at::Tensor> DrecDMCLDProxy::get_mask_2x(const at::Tensor& y)
{
    const int C = static_cast<int>(y.size(1));
    const int H = static_cast<int>(y.size(2));
    const int W = static_cast<int>(y.size(3));
    auto m = at::ones({ 1, C / 2, H, W }, y.options().dtype(at::kBool));
    auto m0 = get_one_mask(torch::tensor({ { 1, 0 }, { 0, 1 } }, y.options().dtype(at::kBool)), H, W);
    auto m1 = get_one_mask(torch::tensor({ { 0, 1 }, { 1, 0 } }, y.options().dtype(at::kBool)), H, W);
    auto mask_0 = at::cat({ m * m0, m * m1 }, 1).contiguous(at::MemoryFormat::ChannelsLast);
    auto mask_1 = at::cat({ m * m1, m * m0 }, 1).contiguous(at::MemoryFormat::ChannelsLast);
    return { mask_0, mask_1 };
}

void DrecDMCLDProxy::pre_allocate_tensors(const at::Tensor& frame)
{
    int H = (static_cast<int>(frame.size(2)) + 15) / 16 * 16;
    int W = (static_cast<int>(frame.size(3)) + 15) / 16 * 16;
    const int H8 = H / 8;
    const int W8 = W / 8;
    if (m_H8 == H8 && m_W8 == W8) return;

    m_H8 = H8;
    m_W8 = W8;
    m_prefix_masks_ready = false;
    clear_cuda_graph();
    g_tensor_pool.clear(0, 0);
    g_tensor_pool.clear(H8, W8);

    auto opt_dev = at::TensorOptions().device(frame.device());
    auto opt_fp16 = opt_dev.dtype(at::kHalf).memory_format(at::MemoryFormat::ChannelsLast);
    auto opt_i16 = opt_dev.dtype(at::kShort).memory_format(at::MemoryFormat::ChannelsLast);

    const int H16 = H8 / 2;
    const int W16 = W8 / 2;
    auto [padR, padB] = get_padding_size(H16, W16, 4);
    const int H16_pad4 = H16 + padB;
    const int W16_pad4 = W16 + padR;
    const int H64 = H16_pad4 / 4;
    const int W64 = W16_pad4 / 4;

    auto y_tmpl = at::empty({ 1, g_ch_y, H16, W16 }, opt_i16);
    std::tie(m_mask_0, m_mask_1) = get_mask_2x(y_tmpl);
    m_y_decoded = at::empty({ y_tmpl.numel() }, opt_dev.dtype(at::kChar));
    m_y_to_decode = std::make_shared<std::vector<uint8_t>>(y_tmpl.numel());
    m_y_to_encode = std::make_shared<std::vector<int16_t>>(y_tmpl.numel());

    // Separate FP16 encoder cat vs INT16 decoder cat
    m_cat_encoder_fp16 = at::empty({ 1, g_ch_src_d + g_ch_m, H8, W8 }, opt_fp16);
    std::tie(m_enc_unshuffle_out, m_ctx_fp16) = split_tensors_2(m_cat_encoder_fp16, g_ch_src_d, g_ch_m);

    m_cat_decoder_i16 = at::empty({ 1, g_ch_d + g_ch_m, H8, W8 }, opt_i16);
    std::tie(m_decoder_up_out, m_ctx) = split_tensors_2(m_cat_decoder_i16, g_ch_d, g_ch_m);

    m_cat_feature_adaptor_m = at::empty({ 1, g_ch_m + g_ch_d, H8, W8 }, opt_i16);
    std::tie(m_memory, m_feature_p) = split_tensors_2(m_cat_feature_adaptor_m, g_ch_m, g_ch_d);

    m_cat_prior_fusion = at::empty({ 1, g_ch_y * 3, H16, W16 }, opt_i16);
    std::tie(m_hyper_params, m_temporal_params) = split_tensors_2(m_cat_prior_fusion, g_ch_y, g_ch_y * 2);
    m_hyper_params_pad4 = (padR == 0 && padB == 0) ? m_hyper_params : at::empty({ 1, g_ch_y, H16_pad4, W16_pad4 }, opt_i16);

    m_cat_spatial_prior = at::empty({ 1, g_ch_y * 4, H16, W16 }, opt_i16);
    std::tie(m_y_hat, m_common_params) = split_tensors_2(m_cat_spatial_prior, g_ch_y, g_ch_y * 3);

    m_feature_i = at::empty({ 1, g_ch_src_d, H8, W8 }, opt_i16);
    m_feature_p_fp16 = at::empty({ 1, g_ch_d, H8, W8 }, opt_fp16);
    m_display_head_out_fp16 = at::empty({ 1, g_ch_src_d, H8, W8 }, opt_fp16);

    m_z_hat_fp16 = at::empty({ 1, g_ch_z, H64, W64 }, opt_fp16);
    m_z_hat_i16 = at::empty({ 1, g_ch_z, H64, W64 }, opt_i16);
    m_z_hat_io = at::empty({ 1, g_ch_z, H64, W64 }, opt_i16.dtype(at::kChar));

    m_means = at::empty({ 1, g_ch_y, H16, W16 }, opt_i16);
    m_y_q = at::empty({ 1, g_ch_y, H16, W16 }, opt_fp16);
    m_y_q_r = at::empty({ 1, g_ch_y, H16, W16 }, opt_fp16);

    m_y_symbol = at::empty({ y_tmpl.numel() }, opt_dev.dtype(at::kShort));
    m_y_symbol_prev = at::empty_like(m_y_symbol);
    m_y_indexes = at::empty({ y_tmpl.numel() }, opt_dev.dtype(at::kByte));
    m_y_indexes_prev = at::empty_like(m_y_indexes);
    m_skip_cond = at::empty({ y_tmpl.numel() }, opt_dev.dtype(at::kBool));
    const int block_num = static_cast<int>((y_tmpl.numel() + COND_KERNEL_THREAD_NUM1 * COND_KERNEL_PER_THREAD_NUM - 1)
                          / (COND_KERNEL_THREAD_NUM1 * COND_KERNEL_PER_THREAD_NUM));
    m_y_size = at::empty({ 1 }, opt_dev.dtype(at::kInt));
    m_y_num = at::empty({ block_num, COND_KERNEL_THREAD_NUM1 }, opt_dev.dtype(at::kInt));

    // Pre-allocate FP16 encoder & unaliased FP16 display recon head
    m_y = m_encoder.pre_allocate_tensors(m_cat_encoder_fp16);
    m_y_pad = (padR == 0 && padB == 0) ? m_y : at::empty({ 1, g_ch_y, H16_pad4, W16_pad4 }, opt_fp16);
    m_hyper_encoder.pre_allocate_tensors(m_y_pad);
    m_x_hat = m_recon_head_display.pre_allocate_tensors(m_feature_p_fp16, m_display_head_out_fp16);

    // Pre-allocate DREC INT16 submodules
    m_tpe.pre_allocate_tensors(m_memory, m_temporal_params);
    m_tpe.release_tensors();
    g_tensor_pool.set_reusable(m_temporal_params, false);

    auto hd_out = m_hd_conv0.pre_allocate_tensors(m_z_hat_i16);
    hd_out = m_hd_conv1.pre_allocate_tensors(hd_out);
    hd_out = m_hd_conv2.pre_allocate_tensors(hd_out, false, m_hyper_params_pad4);
    m_hd_conv0.release_tensors();
    m_hd_conv1.release_tensors();
    m_hd_conv2.release_tensors();
    g_tensor_pool.set_reusable(hd_out, false);

    m_pf_conv3_out = m_common_params;
    auto pf_out = m_pf[0].pre_allocate_tensors(m_cat_prior_fusion, true);
    pf_out = m_pf[1].pre_allocate_tensors(pf_out);
    pf_out = m_pf[2].pre_allocate_tensors(pf_out);
    for (int i = 0; i < 3; ++i) m_pf[i].release_tensors();

    m_sp_conv2_out = m_means;
    auto sp_out = m_sp[0].pre_allocate_tensors(m_cat_spatial_prior, true);
    sp_out = m_sp[1].pre_allocate_tensors(sp_out);
    for (int i = 0; i < 2; ++i) m_sp[i].release_tensors();

    m_dec_up.pre_allocate_tensors(m_y_hat, m_decoder_up_out);
    m_dec_conv2_out = m_feature_p;
    auto dec_out = m_dec_conv[0].pre_allocate_tensors(m_cat_decoder_i16, true);
    dec_out = m_dec_conv[1].pre_allocate_tensors(dec_out);
    dec_out = m_dec_conv[2].pre_allocate_tensors(dec_out);
    for (int i = 0; i < 3; ++i) m_dec_conv[i].release_tensors();

    auto fai_out = m_fai[0].pre_allocate_tensors(m_feature_i, true);
    fai_out = m_fai[1].pre_allocate_tensors(fai_out);
    fai_out = m_fai[2].pre_allocate_tensors(fai_out);
    fai_out = m_fai[3].pre_allocate_tensors(fai_out, false, m_memory);
    for (int i = 0; i < 4; ++i) m_fai[i].release_tensors();
    g_tensor_pool.set_reusable(m_memory, false);

    auto fam_out = m_fam[0].pre_allocate_tensors(m_cat_feature_adaptor_m, true);
    fam_out = m_fam[1].pre_allocate_tensors(fam_out);
    fam_out = m_fam[2].pre_allocate_tensors(fam_out);
    fam_out = m_fam[3].pre_allocate_tensors(fam_out, false, m_memory);
    for (int i = 0; i < 4; ++i) m_fam[i].release_tensors();
    g_tensor_pool.set_reusable(m_memory, false);

    auto fext_out = m_fext[0].pre_allocate_tensors(m_memory, true);
    for (int i = 1; i < 4; ++i) fext_out = m_fext[i].pre_allocate_tensors(fext_out);
    fext_out = m_fext[4].pre_allocate_tensors(fext_out, false, m_ctx);
    for (int i = 0; i < 5; ++i) m_fext[i].release_tensors();
    g_tensor_pool.set_reusable(m_ctx, false);

    m_rhr_head_out = m_feature_i;
    auto rhr_out = m_rhr[0].pre_allocate_tensors(m_feature_p, true);
    rhr_out = m_rhr[1].pre_allocate_tensors(rhr_out);
    rhr_out = m_rhr[2].pre_allocate_tensors(rhr_out);
    for (int i = 0; i < 3; ++i) m_rhr[i].release_tensors();

    g_tensor_pool.clear(0, 0);
}

void DrecDMCLDProxy::worker()
{
    at::cuda::CUDAStream high_priority_stream = at::cuda::getStreamFromPool(true);
    at::cuda::CUDAStreamGuard guard(high_priority_stream);

    while (!m_finish) {
        std::unique_lock<std::mutex> lk(m_mutex_pending);
        m_cv_pending.wait(lk, [this] { return m_pending || m_finish; });
        if (m_finish) break;
        m_pending = false;
        lk.unlock();

        try {
            if (m_pending_work == DMCWorkType::Encode) {
                m_entropy_encoder.reset();
                CUDA_CHECK(cudaStreamWaitEvent(at::cuda::getCurrentCUDAStream(), m_event_y));
                auto out = conditional_index_part2_cuda(m_y_symbol, m_y_size, m_size_ptr);
                CUDA_CHECK(cudaMemcpyAsync(m_y_to_encode->data(), out.data_ptr<int16_t>(),
                                           (*m_size_ptr) * sizeof(int16_t), cudaMemcpyDeviceToHost,
                                           at::cuda::getCurrentCUDAStream()));
                CUDA_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream()));
                m_entropy_coder_parallel = compute_ec_parallel(*m_size_ptr);
                m_entropy_encoder.set_entropy_coder_parallel(m_entropy_coder_parallel);
                m_entropy_encoder.encode_y(m_y_to_encode, *m_size_ptr);
                auto t = tensor_to_vector_1d<int8_t, true>(m_z_hat_io);
                m_entropy_encoder.encode_z(t, m_qp * g_ch_z, g_ch_z);
                m_entropy_encoder.flush();
            } else if (m_pending_work == DMCWorkType::DecodeZ) {
                m_entropy_decoder.set_entropy_coder_parallel(m_entropy_coder_parallel);
                m_entropy_decoder.set_stream(m_bit_stream, m_bit_stream_size);
                const int z_num = g_ch_z * m_z_height * m_z_width;
                m_entropy_decoder.decode_z(z_num, m_qp * g_ch_z, g_ch_z);
                auto z_cpu = m_entropy_decoder.get_decoded_tensor_cpp();
                CUDA_CHECK(cudaMemcpyAsync(m_z_hat_io.data_ptr<int8_t>(), z_cpu->data(),
                                           z_num * sizeof(int8_t), cudaMemcpyHostToDevice,
                                           at::cuda::getCurrentCUDAStream()));
                CUDA_CHECK(cudaEventRecord(m_event_z_ready, at::cuda::getCurrentCUDAStream()));
            } else if (m_pending_work == DMCWorkType::DecodeY) {
                CUDA_CHECK(cudaStreamWaitEvent(at::cuda::getCurrentCUDAStream(), m_event_y));
                auto out = conditional_index_part2_cuda(m_y_indexes, m_y_size, m_size_ptr);
                const int y_num = *m_size_ptr;
                CUDA_CHECK(cudaMemcpyAsync(m_y_to_decode->data(), out.data_ptr<uint8_t>(),
                                           y_num * sizeof(uint8_t), cudaMemcpyDeviceToHost,
                                           at::cuda::getCurrentCUDAStream()));
                CUDA_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream()));
                m_entropy_decoder.decode_y(m_y_to_decode, y_num);
                auto y_cpu = m_entropy_decoder.get_decoded_tensor_cpp();
                CUDA_CHECK(cudaMemcpyAsync(m_y_decoded.data_ptr<int8_t>(), y_cpu->data(),
                                           y_num * sizeof(int8_t), cudaMemcpyHostToDevice,
                                           at::cuda::getCurrentCUDAStream()));
                CUDA_CHECK(cudaEventRecord(m_event_y_ready, at::cuda::getCurrentCUDAStream()));
            }
        } catch (...) {
            m_worker_error = std::current_exception();
        }

        {
            std::lock_guard<std::mutex> lk_result(m_mutex_result);
            m_result_ready = true;
        }
        m_cv_result.notify_one();
    }
}

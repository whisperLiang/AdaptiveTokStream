// Deterministic Reference & Entropy Core (DREC) Intra (DMCI) Proxy implementation.

#include "drec_dmci_proxy.h"

#include <c10/cuda/CUDAGuard.h>
#include <torch/torch.h>

#include "common_cpp.h"
#include "cuda_check.h"
#include "def_elementwise.h"
#include "memory_pool.h"

DrecDMCIProxy::DrecDMCIProxy()
{
    CUDA_CHECK(cudaMallocHost((void**)&m_size_ptr, sizeof(int)));
    CUDA_CHECK(cudaEventCreateWithFlags(&m_event_y, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&m_event_z_ready, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&m_event_y_ready, cudaEventDisableTiming));
    m_thread = std::thread(&DrecDMCIProxy::worker, this);
}

DrecDMCIProxy::~DrecDMCIProxy()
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

at::Tensor DrecDMCIProxy::run_hyper_decoder(const at::Tensor& x)
{
    auto out = m_hd_conv0.forward(x);
    out = m_hd_conv1.forward(out);
    return m_hd_conv2.forward(out);
}

at::Tensor DrecDMCIProxy::run_prior_fusion(const at::Tensor& x)
{
    auto out = m_pf_conv0.forward(x);
    out = m_pf_conv1.forward(out);
    out = m_pf_conv2.forward(out);
    return drec_conv1x1_cuda(
        out, m_pf_conv3.w_hi, m_pf_conv3.w_lo, m_pf_conv3.bias_i64,
        m_pf_conv3.shift_out, m_pf_conv3.shift_q13, m_pf_conv3.b_out,
        DrecEpilogue::Bias, at::nullopt, 0, at::nullopt, 0, at::nullopt, 0,
        m_pf_conv3_out);
}

at::Tensor DrecDMCIProxy::run_spatial_prior(const at::Tensor& x)
{
    auto out = m_sp_conv0.forward(x);
    out = m_sp_conv1.forward(out);
    out = m_sp_conv2.forward(out);
    return drec_conv1x1_cuda(
        out, m_sp_conv3.w_hi, m_sp_conv3.w_lo, m_sp_conv3.bias_i64,
        m_sp_conv3.shift_out, m_sp_conv3.shift_q13, m_sp_conv3.b_out,
        DrecEpilogue::Bias, at::nullopt, 0, at::nullopt, 0, at::nullopt, 0,
        m_sp_conv3_out);
}

at::Tensor DrecDMCIProxy::run_decoder(const at::Tensor& x, const at::Tensor& quant_i16)
{
    auto out = m_dec_up.forward(x);
    for (int i = 0; i < 12; ++i) {
        out = m_dec_conv[i].forward(out);
    }
    out = drec_multiply_broadcast_i16_cuda(
        out, quant_i16, m_b_dec_pre_q + m_b_q_dec - m_b_dec_post_q, out);
    out = m_dec_2.forward(out);
    return drec_pixel_shuffle_8_to_fp16_cuda(out, m_b_dec2_out, true, m_dec_shuffle_out);
}

py::tuple DrecDMCIProxy::compress(const at::Tensor& x, int qp, int padding_b, int padding_r)
{
    pre_allocate_tensors(static_cast<int>(x.size(2)), static_cast<int>(x.size(3)));
    m_result_ready = false;
    m_worker_error = nullptr;
    m_qp = qp;

    auto stream = at::cuda::getCurrentCUDAStream();
    m_enc_unshuffle_out = pad_and_unshuffle_8_cuda(x, padding_b, padding_r, m_enc_unshuffle_out);

    auto lambda_enc_0 = [&](int q) {
        auto y = m_encoder.forward(m_enc_unshuffle_out, m_q_scale_enc[q]);
        auto y_pad = pad_for_y(y, m_y_pad);
        auto z = m_hyper_encoder.forward(y_pad);
        std::tie(m_z_hat_fp16, m_z_hat_io) = round_z_cuda(z, m_z_hat_fp16, m_z_hat_io);
        m_z_hat_i16 = drec_int8_to_i16_shifted_cuda(m_z_hat_io, m_b_z, m_z_hat_i16);

        m_hyper_params = run_hyper_decoder(m_z_hat_i16);
        auto params = run_prior_fusion(m_hyper_params);
        const int yH = static_cast<int>(y.size(2));
        const int yW = static_cast<int>(y.size(3));
        params = drec_slice_i16_cuda(params, yH, yW, m_cropped_params);

        auto [scales, means] = chunk_tensors_2(params);
        y = multiply_with_broadcast_cuda(y, m_q_scale_y_enc[q], y);
        m_reduced_params = drec_conv1x1_cuda(
            params, m_y_spatial_prior_reduction.w_hi, m_y_spatial_prior_reduction.w_lo,
            m_y_spatial_prior_reduction.bias_i64, m_y_spatial_prior_reduction.shift_out,
            m_y_spatial_prior_reduction.shift_q13, m_y_spatial_prior_reduction.b_out,
            DrecEpilogue::Bias, at::nullopt, 0, at::nullopt, 0, at::nullopt, 0, m_reduced_params);

        // Step 0
        std::tie(m_y_q, m_y_hat, m_s_hat) = drec_process_with_mask_dmci_cuda(
            y, scales, means, m_mask_0, m_b_means, m_b_yhat_pre, m_skip_thres_i16,
            m_y_q, m_y_hat, m_s_hat);
        m_y_q_w = single_part_for_writing_4x_cuda(m_y_q, m_y_q_w);
        m_s_w = drec_single_part_4x_write_i16_cuda(m_s_hat, m_s_w);
        std::tie(m_y_symbol_prev, m_skip_cond) = drec_build_index_enc_cuda(
            m_y_q_w, m_s_w, m_b_scales, m_skip_thres_i16, m_y_symbol_prev, m_skip_cond);
        std::tie(m_y_symbol[0], m_y_size[0], m_y_num) = conditional_index_part1_cuda(
            m_y_symbol_prev, m_skip_cond, m_y_symbol[0], m_y_size[0], m_y_num);
        m_y_hat_so_far.copy_(m_y_hat);

        // Step 1
        m_spatial_prior_out = run_spatial_prior(
            m_y_spatial_prior_adaptor_1.forward(m_cat_spatial_prior_adaptor));
        std::tie(scales, means) = chunk_tensors_2(m_spatial_prior_out);
        std::tie(m_y_q, m_y_hat, m_s_hat) = drec_process_with_mask_dmci_cuda(
            y, scales, means, m_mask_1, m_b_means, m_b_yhat_pre, m_skip_thres_i16,
            m_y_q, m_y_hat, m_s_hat);
        m_y_q_w = single_part_for_writing_4x_cuda(m_y_q, m_y_q_w);
        m_s_w = drec_single_part_4x_write_i16_cuda(m_s_hat, m_s_w);
        std::tie(m_y_symbol_prev, m_skip_cond) = drec_build_index_enc_cuda(
            m_y_q_w, m_s_w, m_b_scales, m_skip_thres_i16, m_y_symbol_prev, m_skip_cond);
        std::tie(m_y_symbol[1], m_y_size[1], m_y_num) = conditional_index_part1_cuda(
            m_y_symbol_prev, m_skip_cond, m_y_symbol[1], m_y_size[1], m_y_num);
        drec_add_i16_inplace_cuda(m_y_hat_so_far, m_y_hat);

        // Step 2
        m_spatial_prior_out = run_spatial_prior(
            m_y_spatial_prior_adaptor_2.forward(m_cat_spatial_prior_adaptor));
        std::tie(scales, means) = chunk_tensors_2(m_spatial_prior_out);
        std::tie(m_y_q, m_y_hat, m_s_hat) = drec_process_with_mask_dmci_cuda(
            y, scales, means, m_mask_2, m_b_means, m_b_yhat_pre, m_skip_thres_i16,
            m_y_q, m_y_hat, m_s_hat);
        m_y_q_w = single_part_for_writing_4x_cuda(m_y_q, m_y_q_w);
        m_s_w = drec_single_part_4x_write_i16_cuda(m_s_hat, m_s_w);
        std::tie(m_y_symbol_prev, m_skip_cond) = drec_build_index_enc_cuda(
            m_y_q_w, m_s_w, m_b_scales, m_skip_thres_i16, m_y_symbol_prev, m_skip_cond);
        std::tie(m_y_symbol[2], m_y_size[2], m_y_num) = conditional_index_part1_cuda(
            m_y_symbol_prev, m_skip_cond, m_y_symbol[2], m_y_size[2], m_y_num);
        drec_add_i16_inplace_cuda(m_y_hat_so_far, m_y_hat);

        // Step 3
        m_spatial_prior_out = run_spatial_prior(
            m_y_spatial_prior_adaptor_3.forward(m_cat_spatial_prior_adaptor));
        std::tie(scales, means) = chunk_tensors_2(m_spatial_prior_out);
        std::tie(m_y_q, m_y_hat, m_s_hat) = drec_process_with_mask_dmci_cuda(
            y, scales, means, m_mask_3, m_b_means, m_b_yhat_pre, m_skip_thres_i16,
            m_y_q, m_y_hat, m_s_hat);
        m_y_q_w = single_part_for_writing_4x_cuda(m_y_q, m_y_q_w);
        m_s_w = drec_single_part_4x_write_i16_cuda(m_s_hat, m_s_w);
        std::tie(m_y_symbol_prev, m_skip_cond) = drec_build_index_enc_cuda(
            m_y_q_w, m_s_w, m_b_scales, m_skip_thres_i16, m_y_symbol_prev, m_skip_cond);
        std::tie(m_y_symbol[3], m_y_size[3], m_y_num) = conditional_index_part1_cuda(
            m_y_symbol_prev, m_skip_cond, m_y_symbol[3], m_y_size[3], m_y_num);

        m_y_hat = drec_add_and_multiply_broadcast_i16_cuda(
            m_y_hat_so_far, m_y_hat, m_q_scale_y_dec_i16[q],
            m_b_yhat_pre + m_b_q_y_dec - m_b_yhat_final, m_y_hat);
    };

    run(lambda_enc_0, m_gexec_enc_0, m_qp);

    CUDA_CHECK(cudaEventRecord(m_event_y, stream));
    {
        std::unique_lock<std::mutex> lk(m_mutex_pending);
        m_pending = true;
        m_pending_work = DMCWorkType::Encode;
    }
    m_cv_pending.notify_one();

    auto lambda_enc_1 = [&](int q) {
        m_x_hat = run_decoder(m_y_hat, m_q_scale_dec_i16[q]);
    };
    run(lambda_enc_1, m_gexec_enc_1, m_qp);

    std::unique_lock<std::mutex> lk(m_mutex_result);
    m_cv_result.wait(lk, [this] { return m_result_ready || m_finish; });
    if (m_worker_error) std::rethrow_exception(m_worker_error);
    if (m_result_ready) {
        return py::make_tuple(m_entropy_encoder.get_encoded_stream(), m_x_hat, m_entropy_coder_parallel);
    }
    return py::make_tuple(py::array_t<uint8_t>(0), at::Tensor(), 1);
}

at::Tensor DrecDMCIProxy::decompress(const py::array_t<uint8_t>& bit_stream, int qp, int height,
                                     int width, int entropy_coder_parallel)
{
    pre_allocate_tensors(height, width);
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

    auto wait_worker = [&](DMCWorkType work, cudaEvent_t ready_evt, bool record_y) {
        if (record_y) CUDA_CHECK(cudaEventRecord(m_event_y, stream));
        {
            std::unique_lock<std::mutex> lk(m_mutex_pending);
            m_pending = true;
            m_pending_work = work;
        }
        m_cv_pending.notify_one();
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
        CUDA_CHECK(cudaStreamWaitEvent(stream, ready_evt));
    };

    wait_worker(DMCWorkType::DecodeZ, m_event_z_ready, false);

    at::Tensor scales, means;
    auto lambda_dec_0 = [&]() {
        m_z_hat_i16 = drec_int8_to_i16_shifted_cuda(m_z_hat_io, m_b_z, m_z_hat_i16);
        m_hyper_params = run_hyper_decoder(m_z_hat_i16);
        auto params = run_prior_fusion(m_hyper_params);
        const int yH = (height + 15) / 16;
        const int yW = (width + 15) / 16;
        params = drec_slice_i16_cuda(params, yH, yW, m_cropped_params);
        std::tie(scales, means) = chunk_tensors_2(params);
        m_reduced_params = drec_conv1x1_cuda(
            params, m_y_spatial_prior_reduction.w_hi, m_y_spatial_prior_reduction.w_lo,
            m_y_spatial_prior_reduction.bias_i64, m_y_spatial_prior_reduction.shift_out,
            m_y_spatial_prior_reduction.shift_q13, m_y_spatial_prior_reduction.b_out,
            DrecEpilogue::Bias, at::nullopt, 0, at::nullopt, 0, at::nullopt, 0, m_reduced_params);
        m_y_indexes = decode_y_step_build_index(scales, m_mask_0, m_y_indexes_skip_cond, m_y_indexes_num);
    };
    run(lambda_dec_0, m_gexec_dec_0);
    wait_worker(DMCWorkType::DecodeY, m_event_y_ready, true);

    auto lambda_dec_1 = [&]() {
        m_y_q_r = conditional_recover_with_type_conversion_cuda(
            m_y_decoded, m_y_indexes_skip_cond, m_y_indexes_num, at::kHalf, m_y_q_r);
        m_y_hat_so_far = drec_restore_y_4x_cuda(
            m_y_q_r, means, m_mask_0, m_b_means, m_b_yhat_pre, false, m_y_hat_so_far);
        m_spatial_prior_out = run_spatial_prior(
            m_y_spatial_prior_adaptor_1.forward(m_cat_spatial_prior_adaptor));
        std::tie(scales, means) = chunk_tensors_2(m_spatial_prior_out);
        m_y_indexes = decode_y_step_build_index(scales, m_mask_1, m_y_indexes_skip_cond, m_y_indexes_num);
    };
    run(lambda_dec_1, m_gexec_dec_1);
    wait_worker(DMCWorkType::DecodeY, m_event_y_ready, true);

    auto lambda_dec_2 = [&]() {
        m_y_q_r = conditional_recover_with_type_conversion_cuda(
            m_y_decoded, m_y_indexes_skip_cond, m_y_indexes_num, at::kHalf, m_y_q_r);
        drec_restore_y_4x_cuda(
            m_y_q_r, means, m_mask_1, m_b_means, m_b_yhat_pre, true, m_y_hat_so_far);
        m_spatial_prior_out = run_spatial_prior(
            m_y_spatial_prior_adaptor_2.forward(m_cat_spatial_prior_adaptor));
        std::tie(scales, means) = chunk_tensors_2(m_spatial_prior_out);
        m_y_indexes = decode_y_step_build_index(scales, m_mask_2, m_y_indexes_skip_cond, m_y_indexes_num);
    };
    run(lambda_dec_2, m_gexec_dec_2);
    wait_worker(DMCWorkType::DecodeY, m_event_y_ready, true);

    auto lambda_dec_3 = [&]() {
        m_y_q_r = conditional_recover_with_type_conversion_cuda(
            m_y_decoded, m_y_indexes_skip_cond, m_y_indexes_num, at::kHalf, m_y_q_r);
        drec_restore_y_4x_cuda(
            m_y_q_r, means, m_mask_2, m_b_means, m_b_yhat_pre, true, m_y_hat_so_far);
        m_spatial_prior_out = run_spatial_prior(
            m_y_spatial_prior_adaptor_3.forward(m_cat_spatial_prior_adaptor));
        std::tie(scales, means) = chunk_tensors_2(m_spatial_prior_out);
        m_y_indexes = decode_y_step_build_index(scales, m_mask_3, m_y_indexes_skip_cond, m_y_indexes_num);
    };
    run(lambda_dec_3, m_gexec_dec_3);
    wait_worker(DMCWorkType::DecodeY, m_event_y_ready, true);

    auto lambda_dec_4 = [&](int q) {
        m_y_q_r = conditional_recover_with_type_conversion_cuda(
            m_y_decoded, m_y_indexes_skip_cond, m_y_indexes_num, at::kHalf, m_y_q_r);
        m_y_hat = drec_restore_y_4x_add_mul_cuda(
            m_y_q_r, means, m_mask_3, m_y_hat_so_far, m_q_scale_y_dec_i16[q],
            m_b_means, m_b_yhat_pre, m_b_q_y_dec, m_b_yhat_final, m_y_hat);
        m_x_hat = run_decoder(m_y_hat, m_q_scale_dec_i16[q]);
    };
    run(lambda_dec_4, m_gexec_dec_4, m_qp);
    return m_x_hat;
}

void DrecDMCIProxy::set_drec_param(const std::map<std::string, at::Tensor>& state_dict,
                                   const std::map<std::string, at::Tensor>& drec_tensors,
                                   const std::map<std::string, int>& drec_ints,
                                   float /*skip_threshold*/)
{
    m_device = state_dict.at("q_scale_enc").device();
    auto q_scale_enc = state_dict.at("q_scale_enc");
    auto q_scale_y_enc = state_dict.at("q_scale_y_enc");
    auto q_scale_dec_i16 = drec_tensors.at("q_scale_dec_i16");
    auto q_scale_y_dec_i16 = drec_tensors.at("q_scale_y_dec_i16");
    for (int i = 0; i < g_qp_num; ++i) {
        m_q_scale_enc[i] = q_scale_enc.index({ at::indexing::Slice(i, i + 1), at::indexing::Slice(),
                                               at::indexing::None, at::indexing::None });
        m_q_scale_y_enc[i] = q_scale_y_enc.index({ at::indexing::Slice(i, i + 1), at::indexing::Slice(),
                                                   at::indexing::None, at::indexing::None });
        m_q_scale_dec_i16[i] = q_scale_dec_i16[i].contiguous();
        m_q_scale_y_dec_i16[i] = q_scale_y_dec_i16[i].contiguous();
    }

    m_encoder.set_param(get_submodule_state_dict(state_dict, "enc."));
    m_hyper_encoder.set_param(get_submodule_state_dict(state_dict, "hyper_enc."));

    m_hd_conv0.set_param(drec_tensors, drec_ints, "hyper_dec.conv.0.", true);
    m_hd_conv1.set_param(drec_tensors, drec_ints, "hyper_dec.conv.1.", true);
    m_hd_conv2.set_param(drec_tensors, drec_ints, "hyper_dec.conv.2.");

    m_pf_conv0.set_param(drec_tensors, drec_ints, "y_prior_fusion.conv.0.");
    m_pf_conv1.set_param(drec_tensors, drec_ints, "y_prior_fusion.conv.1.");
    m_pf_conv2.set_param(drec_tensors, drec_ints, "y_prior_fusion.conv.2.");
    m_pf_conv3.set_param(drec_tensors, drec_ints, "y_prior_fusion.conv.3.");

    m_y_spatial_prior_reduction.set_param(drec_tensors, drec_ints, "y_spatial_prior_reduction.");
    m_y_spatial_prior_adaptor_1.set_param(drec_tensors, drec_ints, "y_spatial_prior_adaptor_1.");
    m_y_spatial_prior_adaptor_2.set_param(drec_tensors, drec_ints, "y_spatial_prior_adaptor_2.");
    m_y_spatial_prior_adaptor_3.set_param(drec_tensors, drec_ints, "y_spatial_prior_adaptor_3.");

    m_sp_conv0.set_param(drec_tensors, drec_ints, "y_spatial_prior.conv.0.");
    m_sp_conv1.set_param(drec_tensors, drec_ints, "y_spatial_prior.conv.1.");
    m_sp_conv2.set_param(drec_tensors, drec_ints, "y_spatial_prior.conv.2.");
    m_sp_conv3.set_param(drec_tensors, drec_ints, "y_spatial_prior.conv.3.");

    m_dec_up.set_param(drec_tensors, drec_ints, "dec.dec_1.0.", true);
    for (int i = 0; i < 12; ++i) {
        m_dec_conv[i].set_param(drec_tensors, drec_ints, "dec.dec_1." + std::to_string(i + 1) + ".");
    }
    m_dec_2.set_param(drec_tensors, drec_ints, "dec.dec_2.");

    m_b_z = drec_ints.at("b_z");
    m_b_scales = drec_ints.at("b_scales");
    m_b_means = drec_ints.at("b_means");
    m_b_yhat_pre = drec_ints.at("b_yhat_pre");
    m_b_yhat_final = drec_ints.at("b_yhat_final");
    m_b_q_y_dec = drec_ints.at("b_q_y_dec");
    m_b_q_dec = drec_ints.at("b_q_dec");
    m_b_dec_pre_q = drec_ints.at("b_dec_pre_q");
    m_b_dec_post_q = drec_ints.at("b_dec_post_q");
    m_b_dec2_out = drec_ints.at("b_dec2_out");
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

void DrecDMCIProxy::clear_cuda_graph()
{
    for (int i = 0; i < g_qp_num; ++i) {
        destroy_cuda_graph_exec(m_gexec_enc_0[i]);
        destroy_cuda_graph_exec(m_gexec_enc_1[i]);
        destroy_cuda_graph_exec(m_gexec_dec_4[i]);
    }
    destroy_cuda_graph_exec(m_gexec_dec_0);
    destroy_cuda_graph_exec(m_gexec_dec_1);
    destroy_cuda_graph_exec(m_gexec_dec_2);
    destroy_cuda_graph_exec(m_gexec_dec_3);
}

at::Tensor DrecDMCIProxy::decode_y_step_build_index(
    const at::Tensor& scales, const at::Tensor& mask,
    at::Tensor& skip_cond_out, at::Tensor& indexes_num_out)
{
    m_scales_r = drec_single_part_4x_read_i16_cuda(scales, mask, m_scales_r);
    std::tie(m_y_indexes_prev, skip_cond_out) = drec_build_index_dec_cuda(
        m_scales_r, m_b_scales, m_skip_thres_i16, m_y_indexes_prev, skip_cond_out);
    std::tie(m_y_indexes, m_y_indexes_size, indexes_num_out) = conditional_index_part1_cuda(
        m_y_indexes_prev, skip_cond_out, m_y_indexes, m_y_indexes_size, indexes_num_out);
    return m_y_indexes;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> DrecDMCIProxy::get_mask_4x(const at::Tensor& y)
{
    const int C = static_cast<int>(y.size(1));
    const int H = static_cast<int>(y.size(2));
    const int W = static_cast<int>(y.size(3));
    auto m = at::ones({ 1, C / 4, H, W }, y.options().dtype(at::kBool));
    auto m0 = get_one_mask(torch::tensor({ { 1, 0 }, { 0, 0 } }, y.options().dtype(at::kBool)), H, W);
    auto m1 = get_one_mask(torch::tensor({ { 0, 1 }, { 0, 0 } }, y.options().dtype(at::kBool)), H, W);
    auto m2 = get_one_mask(torch::tensor({ { 0, 0 }, { 1, 0 } }, y.options().dtype(at::kBool)), H, W);
    auto m3 = get_one_mask(torch::tensor({ { 0, 0 }, { 0, 1 } }, y.options().dtype(at::kBool)), H, W);
    auto mask_0 = at::cat({ m * m0, m * m1, m * m2, m * m3 }, 1).contiguous(at::MemoryFormat::ChannelsLast);
    auto mask_1 = at::cat({ m * m3, m * m2, m * m1, m * m0 }, 1).contiguous(at::MemoryFormat::ChannelsLast);
    auto mask_2 = at::cat({ m * m2, m * m3, m * m0, m * m1 }, 1).contiguous(at::MemoryFormat::ChannelsLast);
    auto mask_3 = at::cat({ m * m1, m * m0, m * m3, m * m2 }, 1).contiguous(at::MemoryFormat::ChannelsLast);
    return { mask_0, mask_1, mask_2, mask_3 };
}

void DrecDMCIProxy::pre_allocate_tensors(int height, int width)
{
    int H = (height + 15) / 16 * 16;
    int W = (width + 15) / 16 * 16;
    const int H8 = H / 8;
    const int W8 = W / 8;
    if (m_H8 == H8 && m_W8 == W8) return;

    m_H8 = H8;
    m_W8 = W8;
    clear_cuda_graph();
    g_tensor_pool.clear(0, 0);
    g_tensor_pool.clear(H8, W8);

    auto opt_dev = at::TensorOptions().device(m_device);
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
    std::tie(m_mask_0, m_mask_1, m_mask_2, m_mask_3) = get_mask_4x(y_tmpl);
    const int y_quarter_numel = static_cast<int>(y_tmpl.numel() / 4);

    m_y_decoded = at::empty({ y_quarter_numel }, opt_dev.dtype(at::kChar));
    m_y_to_decode = std::make_shared<std::vector<uint8_t>>(y_quarter_numel);
    for (int i = 0; i < 4; ++i) {
        m_y_to_encode[i] = std::make_shared<std::vector<int16_t>>(y_quarter_numel);
    }

    m_cat_spatial_prior_adaptor = at::empty({ 1, g_ch_y * 2, H16, W16 }, opt_i16);
    std::tie(m_y_hat_so_far, m_reduced_params) = split_tensors_2(m_cat_spatial_prior_adaptor, g_ch_y, g_ch_y);

    m_enc_unshuffle_out = at::empty({ 1, g_ch_src, H8, W8 }, opt_fp16);
    m_z_hat_fp16 = at::empty({ 1, g_ch_z, H64, W64 }, opt_fp16);
    m_z_hat_i16 = at::empty({ 1, g_ch_z, H64, W64 }, opt_i16);
    m_z_hat_io = at::empty({ 1, g_ch_z, H64, W64 }, opt_i16.dtype(at::kChar));
    m_hyper_params = at::empty({ 1, g_ch_y, H16_pad4, W16_pad4 }, opt_i16);
    m_cropped_params = at::empty({ 1, g_ch_y * 2, H16, W16 }, opt_i16);
    m_y_q = at::empty({ 1, g_ch_y, H16, W16 }, opt_fp16);
    m_y_hat = at::empty({ 1, g_ch_y, H16, W16 }, opt_i16);
    m_s_hat = at::empty({ 1, g_ch_y, H16, W16 }, opt_i16);
    m_y_q_r = at::empty({ 1, g_ch_y / 4, H16, W16 }, opt_fp16);
    m_scales_r = at::empty({ 1, g_ch_y / 4, H16, W16 }, opt_i16);
    m_spatial_prior_out = at::empty({ 1, g_ch_y * 2, H16, W16 }, opt_i16);
    m_y_q_w = at::empty({ 1, g_ch_y / 4, H16, W16 }, opt_fp16);
    m_s_w = at::empty({ 1, g_ch_y / 4, H16, W16 }, opt_i16);

    m_y_symbol_prev = at::empty({ y_quarter_numel }, opt_dev.dtype(at::kShort));
    m_skip_cond = at::empty({ y_quarter_numel }, opt_dev.dtype(at::kBool));
    const int block_num = (y_quarter_numel + COND_KERNEL_THREAD_NUM1 * COND_KERNEL_PER_THREAD_NUM - 1)
                          / (COND_KERNEL_THREAD_NUM1 * COND_KERNEL_PER_THREAD_NUM);
    m_y_num = at::empty({ block_num, COND_KERNEL_THREAD_NUM1 }, opt_dev.dtype(at::kInt));
    for (int i = 0; i < 4; ++i) {
        m_y_symbol[i] = at::empty({ y_quarter_numel }, opt_dev.dtype(at::kShort));
        m_y_size[i] = at::empty({ 1 }, opt_dev.dtype(at::kInt));
    }
    m_y_indexes = at::empty({ y_quarter_numel }, opt_dev.dtype(at::kByte));
    m_y_indexes_prev = at::empty_like(m_y_indexes);
    m_y_indexes_skip_cond = at::empty({ y_quarter_numel }, opt_dev.dtype(at::kBool));
    m_y_indexes_size = at::empty({ 1 }, opt_dev.dtype(at::kInt));
    m_y_indexes_num = at::empty({ block_num, COND_KERNEL_THREAD_NUM1 }, opt_dev.dtype(at::kInt));

    // Pre-allocate FP16 encoder
    m_y = m_encoder.pre_allocate_tensors(m_enc_unshuffle_out);
    m_y_pad = (padR == 0 && padB == 0) ? m_y : at::empty({ 1, g_ch_y, H16_pad4, W16_pad4 }, opt_fp16);
    m_hyper_encoder.pre_allocate_tensors(m_y_pad);

    // Pre-allocate DREC INT16 hyper decoder
    auto hd_out = m_hd_conv0.pre_allocate_tensors(m_z_hat_i16);
    hd_out = m_hd_conv1.pre_allocate_tensors(hd_out);
    hd_out = m_hd_conv2.pre_allocate_tensors(hd_out, false, m_hyper_params);
    m_hd_conv0.release_tensors();
    m_hd_conv1.release_tensors();
    m_hd_conv2.release_tensors();
    g_tensor_pool.set_reusable(hd_out, false);

    // Pre-allocate DREC INT16 prior fusion
    m_pf_conv3_out = g_tensor_pool.empty({ 1, g_ch_y * 2, H16_pad4, W16_pad4 }, opt_i16);
    auto pf_out = m_pf_conv0.pre_allocate_tensors(m_hyper_params, true);
    pf_out = m_pf_conv1.pre_allocate_tensors(pf_out);
    pf_out = m_pf_conv2.pre_allocate_tensors(pf_out);
    m_pf_conv0.release_tensors();
    m_pf_conv1.release_tensors();
    m_pf_conv2.release_tensors();

    // Pre-allocate DREC INT16 spatial prior adaptors & prior
    auto adaptor_out = m_y_spatial_prior_adaptor_1.pre_allocate_tensors(m_cat_spatial_prior_adaptor, true);
    m_y_spatial_prior_adaptor_2.pre_allocate_tensors(m_cat_spatial_prior_adaptor, true, adaptor_out);
    m_y_spatial_prior_adaptor_3.pre_allocate_tensors(m_cat_spatial_prior_adaptor, true, adaptor_out);
    m_sp_conv3_out = m_spatial_prior_out;
    auto sp_out = m_sp_conv0.pre_allocate_tensors(adaptor_out, true);
    sp_out = m_sp_conv1.pre_allocate_tensors(sp_out);
    sp_out = m_sp_conv2.pre_allocate_tensors(sp_out);
    m_sp_conv0.release_tensors();
    m_sp_conv1.release_tensors();
    m_sp_conv2.release_tensors();

    // Pre-allocate DREC INT16 intra decoder
    m_dec_shuffle_out = at::empty({ 1, 3, H16 * 16, W16 * 16 }, opt_fp16);
    auto dec_out = m_dec_up.pre_allocate_tensors(m_y_hat);
    for (int i = 0; i < 12; ++i) {
        dec_out = m_dec_conv[i].pre_allocate_tensors(dec_out);
    }
    dec_out = m_dec_2.pre_allocate_tensors(dec_out);
    m_dec_up.release_tensors();
    for (int i = 0; i < 12; ++i) {
        m_dec_conv[i].release_tensors();
    }
    m_dec_2.release_tensors();
    m_x_hat = m_dec_shuffle_out;
    g_tensor_pool.clear(0, 0);
}

void DrecDMCIProxy::worker()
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
                int total_symbol_count = 0;
                for (int i = 3; i >= 0; --i) {
                    auto out = conditional_index_part2_cuda(m_y_symbol[i], m_y_size[i], m_size_ptr);
                    m_y_to_encode_size[i] = *m_size_ptr;
                    total_symbol_count += *m_size_ptr;
                    CUDA_CHECK(cudaMemcpyAsync(m_y_to_encode[i]->data(), out.data_ptr<int16_t>(),
                                               (*m_size_ptr) * sizeof(int16_t), cudaMemcpyDeviceToHost,
                                               at::cuda::getCurrentCUDAStream()));
                }
                CUDA_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream()));
                m_entropy_coder_parallel = compute_ec_parallel(total_symbol_count);
                m_entropy_encoder.set_entropy_coder_parallel(m_entropy_coder_parallel);
                for (int i = 3; i >= 0; --i) {
                    m_entropy_encoder.encode_y(m_y_to_encode[i], m_y_to_encode_size[i]);
                }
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
                auto out = conditional_index_part2_cuda(m_y_indexes, m_y_indexes_size, m_size_ptr);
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

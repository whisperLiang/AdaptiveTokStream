// Deterministic Reference & Entropy Core (DREC) Intra (DMCI) Proxy.
#pragma once

#include "dmci_proxy.h"
#include "drec_layers.h"

class DrecDMCIProxy : public DMCCommon {
public:
    static constexpr int g_ch_src = 3 * 8 * 8;
    static constexpr int g_ch_enc_dec = 384;
    static constexpr int g_ch_y = 256;
    static constexpr int g_ch_z = 128;

    DrecDMCIProxy();
    ~DrecDMCIProxy();

    py::tuple compress(const at::Tensor& x, int qp, int padding_b, int padding_r);
    at::Tensor decompress(const py::array_t<uint8_t>& bit_stream, int qp, int height,
                          int width, int entropy_coder_parallel);
    void set_drec_param(const std::map<std::string, at::Tensor>& state_dict,
                        const std::map<std::string, at::Tensor>& drec_tensors,
                        const std::map<std::string, int>& drec_ints,
                        float skip_threshold);

private:
    void clear_cuda_graph();
    at::Tensor decode_y_step_build_index(const at::Tensor& scales, const at::Tensor& mask,
                                         at::Tensor& skip_cond_out, at::Tensor& indexes_num_out);
    std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> get_mask_4x(const at::Tensor& y);
    void pre_allocate_tensors(int height, int width);
    void worker();

    at::Tensor run_hyper_decoder(const at::Tensor& x);
    at::Tensor run_prior_fusion(const at::Tensor& x);
    at::Tensor run_spatial_prior(const at::Tensor& x);
    at::Tensor run_decoder(const at::Tensor& x, const at::Tensor& quant_i16);

private:
    // FP16 encoder-only params & proxies
    at::Tensor m_q_scale_enc[g_qp_num];
    at::Tensor m_q_scale_y_enc[g_qp_num];
    DMCIEncoderProxy m_encoder;
    DMCIHyperEncoderProxy m_hyper_encoder;

    // DREC INT16 params & proxies
    at::Tensor m_q_scale_dec_i16[g_qp_num];
    at::Tensor m_q_scale_y_dec_i16[g_qp_num];

    DrecResUpProxy m_hd_conv0;
    DrecResUpProxy m_hd_conv1;
    DrecDepthConvBlockProxy m_hd_conv2;

    DrecDepthConvBlockProxy m_pf_conv0;
    DrecDepthConvBlockProxy m_pf_conv1;
    DrecDepthConvBlockProxy m_pf_conv2;
    DrecConv1x1Param m_pf_conv3;
    at::Tensor m_pf_conv3_out;

    DrecConv1x1Param m_y_spatial_prior_reduction;
    DrecDepthConvBlockProxy m_y_spatial_prior_adaptor_1;
    DrecDepthConvBlockProxy m_y_spatial_prior_adaptor_2;
    DrecDepthConvBlockProxy m_y_spatial_prior_adaptor_3;

    DrecDepthConvBlockProxy m_sp_conv0;
    DrecDepthConvBlockProxy m_sp_conv1;
    DrecDepthConvBlockProxy m_sp_conv2;
    DrecConv1x1Param m_sp_conv3;
    at::Tensor m_sp_conv3_out;

    DrecResUpProxy m_dec_up;
    DrecDepthConvBlockProxy m_dec_conv[12];
    DrecDepthConvBlockProxy m_dec_2;
    at::Tensor m_dec_shuffle_out;

    // Fixed-point bit specs
    int m_b_z{ 8 };
    int m_b_scales{ 10 };
    int m_b_means{ 6 };
    int m_b_yhat_pre{ 6 };
    int m_b_yhat_final{ 9 };
    int m_b_q_y_dec{ 13 };
    int m_b_q_dec{ 14 };
    int m_b_dec_pre_q{ 10 };
    int m_b_dec_post_q{ 10 };
    int m_b_dec2_out{ 13 };
    int m_skip_thres_i16{ 0 };

    // Worker thread state
    bool m_finish{ false };
    bool m_result_ready{ false };
    std::exception_ptr m_worker_error{ nullptr };
    std::thread m_thread;
    std::mutex m_mutex_result;
    std::mutex m_mutex_pending;
    std::condition_variable m_cv_pending;
    std::condition_variable m_cv_result;
    bool m_pending{ false };
    DMCWorkType m_pending_work{ DMCWorkType::Encode };

    uint8_t* m_bit_stream{ nullptr };
    int m_bit_stream_size{ 0 };
    int m_z_width{ 0 };
    int m_z_height{ 0 };

    cudaEvent_t m_event_y{ nullptr };
    cudaEvent_t m_event_z_ready{ nullptr };
    cudaEvent_t m_event_y_ready{ nullptr };
    int* m_size_ptr{ nullptr };

    int m_qp{ 0 };
    std::shared_ptr<std::vector<int16_t>> m_y_to_encode[4]{ nullptr };
    std::shared_ptr<std::vector<uint8_t>> m_y_to_decode{ nullptr };
    int m_y_to_encode_size[4]{ 0 };

    at::Device m_device{ at::kCUDA };

    // CUDA graphs and pre-allocated tensors
    int m_H8{ 0 };
    int m_W8{ 0 };
    cudaGraphExec_t m_gexec_enc_0[g_qp_num]{ nullptr };
    cudaGraphExec_t m_gexec_enc_1[g_qp_num]{ nullptr };
    cudaGraphExec_t m_gexec_dec_0{ nullptr };
    cudaGraphExec_t m_gexec_dec_1{ nullptr };
    cudaGraphExec_t m_gexec_dec_2{ nullptr };
    cudaGraphExec_t m_gexec_dec_3{ nullptr };
    cudaGraphExec_t m_gexec_dec_4[g_qp_num]{ nullptr };

    at::Tensor m_mask_0, m_mask_1, m_mask_2, m_mask_3;
    at::Tensor m_enc_unshuffle_out;
    at::Tensor m_y, m_y_pad;
    at::Tensor m_z_hat_fp16, m_z_hat_i16, m_z_hat_io;
    at::Tensor m_hyper_params, m_cropped_params;
    at::Tensor m_y_q, m_y_hat, m_s_hat;
    at::Tensor m_reduced_params;
    at::Tensor m_y_q_w, m_s_w;
    at::Tensor m_y_symbol[4], m_y_symbol_prev, m_skip_cond, m_y_size[4], m_y_num;
    at::Tensor m_x_hat;
    at::Tensor m_y_q_r, m_scales_r, m_y_decoded;
    at::Tensor m_y_indexes, m_y_indexes_prev, m_y_indexes_skip_cond, m_y_indexes_size, m_y_indexes_num;
    at::Tensor m_spatial_prior_out;
    at::Tensor m_cat_spatial_prior_adaptor, m_y_hat_so_far;
};

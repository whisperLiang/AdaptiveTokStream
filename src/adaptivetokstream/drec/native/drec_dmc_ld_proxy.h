// Deterministic Reference & Entropy Core (DREC) Low-Delay (DMCLD) Proxy.
// Unaliases FP16 display recon head from deterministic INT16 reference m_feature_i.
#pragma once

#include "dmc_ld_proxy.h"
#include "drec_layers.h"

class DrecDMCLDProxy : public DMCCommon {
public:
    static constexpr int g_ch_src_d = 3 * 8 * 8;
    static constexpr int g_ch_y = 128;
    static constexpr int g_ch_z = 128;
    static constexpr int g_ch_d = 256;
    static constexpr int g_ch_m = 256;

    DrecDMCLDProxy();
    ~DrecDMCLDProxy();

    void add_ref_feature_from_frame(const at::Tensor& frame, bool apply_adaptor);
    py::tuple compress(const at::Tensor& x, int qp, bool reset_feature_memory,
                       int padding_b, int padding_r);
    at::Tensor decompress(const py::array_t<uint8_t>& bit_stream, int qp, int height,
                          int width, int entropy_coder_parallel, bool reset_feature_memory);
    void set_drec_param(const std::map<std::string, at::Tensor>& state_dict,
                        const std::map<std::string, at::Tensor>& drec_tensors,
                        const std::map<std::string, int>& drec_ints,
                        float skip_threshold);

    std::vector<at::Tensor> audit_reference(bool intra) const;
    std::vector<at::Tensor> audit_context() const;

    // PHT-Tok progressive interface
    void pht_prepare();
    void pht_analyze(const at::Tensor& x, int qp, int padding_b, int padding_r);
    void pht_prior(const at::Tensor& z, int qp);
    std::vector<at::Tensor> pht_symbols(bool encoding) const;
    std::vector<at::Tensor> pht_conditions(int qp) const;
    std::vector<at::Tensor> pht_masks() const;
    void pht_render(const at::Tensor& residuals, int qp, bool reset,
                    int stage = 8, int total_layers = 8);
    at::Tensor pht_display();
    void pht_load_reference(const std::vector<at::Tensor>& reference, bool refresh);

private:
    void prepare_context(bool has_memory);
    void decode_prior(int qp);
    void restore_y_latents(const at::Tensor& residuals);
    void reconstruct_y(const at::Tensor& residuals, int qp);
    void ensure_prefix_masks();
    void add_ref_feature_and_apply_adaptor(const at::Tensor& feature, bool reset_feature_memory);
    void apply_feature_adaptor(bool memory_has_value);
    void clear_cuda_graph();
    std::tuple<at::Tensor, at::Tensor> get_mask_2x(const at::Tensor& y);
    void pre_allocate_tensors(const at::Tensor& frame);
    void worker();

    at::Tensor run_feature_adaptor_i(const at::Tensor& x);
    at::Tensor run_feature_adaptor_m(const at::Tensor& x);
    at::Tensor run_feature_extractor(const at::Tensor& x);
    at::Tensor run_temporal_prior(const at::Tensor& x);
    at::Tensor run_hyper_decoder(const at::Tensor& x);
    at::Tensor run_prior_fusion(const at::Tensor& x);
    at::Tensor run_spatial_prior(const at::Tensor& x);
    at::Tensor run_decoder(const at::Tensor& y_hat, const at::Tensor& quant_i16);
    at::Tensor run_recon_head_reset(const at::Tensor& x);
    at::Tensor run_recon_head_display(const at::Tensor& x_i16);

private:
    // FP16 encoder-only & unaliased FP16 display proxies
    at::Tensor m_q_encoder[g_qp_num];
    DMCLDEncoderProxy m_encoder;
    DMCLDHyperEncoderProxy m_hyper_encoder;
    DMCLDReconHeadProxy m_recon_head_display;
    at::Tensor m_feature_p_fp16;
    at::Tensor m_display_head_out_fp16;

    // DREC INT16 params & proxies
    at::Tensor m_q_decoder_i16[g_qp_num];
    at::Tensor m_q_feature_i16[g_qp_num];

    DrecDepthConvBlockProxy m_fai[4];
    DrecDepthConvBlockProxy m_fam[4];
    DrecDepthConvBlockProxy m_fext[5];
    DrecResDownProxy m_tpe;

    DrecResUpProxy m_hd_conv0;
    DrecResUpProxy m_hd_conv1;
    DrecDepthConvBlockProxy m_hd_conv2;

    DrecDepthConvBlockProxy m_pf[3];
    DrecConv1x1Param m_pf_conv3;
    at::Tensor m_pf_conv3_out;

    DrecDepthConvBlockProxy m_sp[2];
    DrecConv1x1Param m_sp_conv2;
    at::Tensor m_sp_conv2_out;

    DrecSubpelConv2xProxy m_dec_up;
    DrecDepthConvBlockProxy m_dec_conv[3];
    DrecConv1x1Param m_dec_conv2;
    at::Tensor m_dec_conv2_out;

    DrecDepthConvBlockProxy m_rhr[3];
    DrecConv1x1Param m_rhr_head;
    at::Tensor m_rhr_head_out;

    // Fixed-point bit specs
    int m_b_feature_i{ 13 };
    int m_b_z{ 8 };
    int m_b_ctx{ 10 };
    int m_b_feature_p{ 10 };
    int m_b_q_dec_common{ 8 };
    int m_b_scales{ 10 };
    int m_b_means_common{ 7 };
    int m_b_means_spatial{ 7 };
    int m_b_yhat_pre{ 6 };
    int m_b_yhat_final{ 7 };
    int m_b_tp_in{ 10 };
    int m_b_tp_out{ 10 };
    int m_b_q_feature{ 14 };
    int m_b_q_decoder{ 14 };
    int m_b_dec_pre_q{ 10 };
    int m_skip_thres_i16{ 0 };

    // Prefix modulation (deterministic INT16)
    bool m_has_prefix_mod{ false };
    bool m_prefix_masks_ready{ false };
    at::Tensor m_pht_prefix_bias_i16[g_qp_num][16];
    at::Tensor m_pht_prefix_scale_i16[g_qp_num][16];
    at::Tensor m_pht_unreceived_16[16];
    at::Tensor m_pht_q_dec_active_i16;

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
    std::shared_ptr<std::vector<int16_t>> m_y_to_encode{ nullptr };
    std::shared_ptr<std::vector<uint8_t>> m_y_to_decode{ nullptr };
    at::Device m_device{ at::kCUDA };

    // CUDA graphs and pre-allocated buffers
    int m_H8{ 0 };
    int m_W8{ 0 };
    cudaGraphExec_t m_gexec_enc_0[g_qp_num]{ nullptr };
    cudaGraphExec_t m_gexec_enc_1[g_qp_num][2]{ nullptr };
    cudaGraphExec_t m_gexec_dec_0[2]{ nullptr };
    cudaGraphExec_t m_gexec_dec_1[g_qp_num]{ nullptr };
    cudaGraphExec_t m_gexec_dec_2{ nullptr };
    cudaGraphExec_t m_gexec_dec_3[g_qp_num][2]{ nullptr };
    cudaGraphExec_t m_gexec_pht_context[2]{ nullptr };
    cudaGraphExec_t m_gexec_pht_synthesis[g_qp_num]{ nullptr };
    cudaGraphExec_t m_gexec_pht_restore{ nullptr };
    cudaGraphExec_t m_gexec_pht_decoder_mod{ nullptr };
    cudaGraphExec_t m_gexec_pht_display{ nullptr };
    cudaGraphExec_t m_gexec_pht_refresh{ nullptr };

    bool m_memory_has_value{ true };
    at::Tensor m_mask_0, m_mask_1;
    at::Tensor m_cat_encoder_fp16, m_enc_unshuffle_out, m_ctx_fp16;
    at::Tensor m_cat_decoder_i16, m_decoder_up_out, m_ctx;
    at::Tensor m_cat_feature_adaptor_m, m_memory, m_feature_p;
    at::Tensor m_cat_prior_fusion, m_hyper_params, m_temporal_params;
    at::Tensor m_cat_spatial_prior, m_y_hat, m_common_params;
    at::Tensor m_feature_i;
    at::Tensor m_y, m_y_pad;
    at::Tensor m_hyper_params_pad4;
    at::Tensor m_z_hat_fp16, m_z_hat_i16, m_z_hat_io;
    at::Tensor m_means;
    at::Tensor m_y_q, m_y_q_r;
    at::Tensor m_y_symbol, m_y_symbol_prev;
    at::Tensor m_y_indexes, m_y_indexes_prev;
    at::Tensor m_skip_cond, m_y_decoded, m_y_size, m_y_num;
    at::Tensor m_x_hat;
};

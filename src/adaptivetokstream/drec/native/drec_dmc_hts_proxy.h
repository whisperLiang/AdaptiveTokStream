// Deterministic Reference & Entropy Core (DREC) 8-frame HT-S (DMCHTS) Proxy.
// Unaliases FP16 display recon head from deterministic INT16 reference m_feature_i.
#pragma once

#include "dmc_hts_proxy.h"
#include "drec_layers.h"

class DrecDMCHTSProxy : public DMCCommon {
public:
    static constexpr int g_frame_delay = 8;
    static constexpr int g_ch_src_d_intra = 3 * 8 * 8;
    static constexpr int g_ch_src_d = g_ch_src_d_intra * g_frame_delay;
    static constexpr int g_ch_y = 256;
    static constexpr int g_ch_z = 128;
    static constexpr int g_ch_d = 512;
    static constexpr int g_ch_m = 512;
    static constexpr int g_ch_recon = 256;

    DrecDMCHTSProxy();
    ~DrecDMCHTSProxy();

    void add_ref_feature_from_frame(const at::Tensor& frame, bool apply_adaptor);
    py::tuple compress(const at::Tensor& x, int qp, bool reset_feature_memory,
                       int padding_b, int padding_r);
    std::vector<at::Tensor> decompress(const py::array_t<uint8_t>& bit_stream, int qp,
                                       int height, int width, int entropy_coder_parallel,
                                       bool reset_feature_memory);
    void set_drec_param(const std::map<std::string, at::Tensor>& state_dict,
                        const std::map<std::string, at::Tensor>& drec_tensors,
                        const std::map<std::string, int>& drec_ints,
                        float skip_threshold);

    std::vector<at::Tensor> audit_reference(bool intra) const;
    std::vector<at::Tensor> audit_context() const;

    // PHT-Tok progressive interface
    void pht_analyze(const at::Tensor& x, int qp, int padding_b, int padding_r);
    void pht_prepare();
    void pht_prior(const at::Tensor& hyper, int qp);
    std::vector<at::Tensor> pht_symbols(bool encoding) const;
    std::vector<at::Tensor> pht_conditions(int qp) const;
    std::vector<at::Tensor> pht_masks() const;
    void pht_group(const at::Tensor& y, int group);
    std::vector<at::Tensor> pht_render(int groups, int qp, bool display, bool reset,
                                       int stage = 4, int total_layers = 4);
    std::vector<at::Tensor> pht_display();
    void pht_load_reference(const std::vector<at::Tensor>& reference, bool intra);

private:
    void analyze_latents(int qp);
    void decode_prior();
    void ensure_prefix_masks();
    void add_ref_feature_and_apply_adaptor(const at::Tensor& feature, bool reset_feature_memory);
    void apply_feature_adaptor(bool memory_has_value);
    void clear_cuda_graph();
    std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> get_mask_4x(const at::Tensor& y);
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
    std::vector<at::Tensor> run_recon_head_display(const at::Tensor& x_i16);

private:
    // FP16 encoder-only & unaliased FP16 display proxies
    at::Tensor m_q_encoder[g_qp_num];
    DMCHTSEncoderProxy m_encoder;
    DMCHTSHyperEncoderProxy m_hyper_encoder;
    DMCHTSReconHeadProxy m_recon_head_display;
    at::Tensor m_feature_p_fp16;
    at::Tensor m_display_head_out_fp16;

    // DREC INT16 params & proxies
    at::Tensor m_q_decoder_i16[g_qp_num];
    at::Tensor m_q_feature_i16[g_qp_num];

    DrecDepthConvBlockProxy m_fai[4];
    DrecDepthConvBlockProxy m_fam[6];
    DrecDepthConvBlockProxy m_fext[5];
    DrecResDownProxy m_tpe;

    DrecResUpProxy m_hd_conv0;
    DrecResUpProxy m_hd_conv1;
    DrecDepthConvBlockProxy m_hd_conv2;

    DrecDepthConvBlockProxy m_pf[3];
    DrecConv1x1Param m_pf_conv3;
    at::Tensor m_pf_conv3_out;

    DrecConv1x1Param m_y_spatial_prior_reduction;
    DrecDepthConvBlockProxy m_y_spatial_prior_adaptor_1;
    DrecDepthConvBlockProxy m_y_spatial_prior_adaptor_2;
    DrecDepthConvBlockProxy m_y_spatial_prior_adaptor_3;

    DrecDepthConvBlockProxy m_sp[3];
    DrecConv1x1Param m_sp_conv3;
    at::Tensor m_sp_conv3_out;

    DrecSubpelConv2xProxy m_dec_up;
    DrecDepthConvBlockProxy m_dec_conv[7];

    // Reset recon head (only conv1[3] + conv2[7])
    DrecDepthConvBlockProxy m_rhr_conv1;
    DrecDepthConvBlockProxy m_rhr_conv2[3];
    DrecConv1x1Param m_rhr_head;
    at::Tensor m_rhr_head_out;

    // Fixed-point bit specs
    int m_b_feature_i{ 13 };
    int m_b_z{ 8 };
    int m_b_memory{ 10 };
    int m_b_temporal_input{ 10 };
    int m_b_ctx{ 10 };
    int m_b_feature_p{ 11 };
    int m_b_q_dec_common{ 8 };
    int m_b_scales{ 10 };
    int m_b_means_common{ 6 };
    int m_b_means_spatial{ 6 };
    int m_b_yhat_pre{ 6 };
    int m_b_yhat_final{ 6 };
    int m_b_q_feature{ 14 };
    int m_b_q_decoder{ 14 };
    int m_b_dec_pre_q{ 11 };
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
    cudaGraphExec_t m_gexec_dec_0[g_qp_num][2]{ nullptr };
    cudaGraphExec_t m_gexec_dec_1{ nullptr };
    cudaGraphExec_t m_gexec_dec_2{ nullptr };
    cudaGraphExec_t m_gexec_dec_3[g_qp_num][2]{ nullptr };
    cudaGraphExec_t m_gexec_pht_context[2]{ nullptr };
    cudaGraphExec_t m_gexec_pht_decoder[g_qp_num]{ nullptr };
    cudaGraphExec_t m_gexec_pht_decoder_mod{ nullptr };
    cudaGraphExec_t m_gexec_pht_display{ nullptr };
    cudaGraphExec_t m_gexec_pht_reset{ nullptr };

    bool m_memory_has_value{ true };
    at::Tensor m_mask_0, m_mask_1, m_mask_2, m_mask_3;
    at::Tensor m_cat_encoder_fp16, m_enc_unshuffle_out, m_ctx_fp16;
    at::Tensor m_cat_decoder_i16, m_decoder_up_out, m_ctx;
    at::Tensor m_cat_feature_adaptor_m, m_memory, m_feature_p;
    at::Tensor m_cat_prior_fusion, m_hyper_params, m_temporal_params;
    at::Tensor m_cat_spatial_prior_adaptor, m_y_hat, m_reduced_params;
    at::Tensor m_feature_i, m_temporal_input;
    at::Tensor m_y, m_y_pad;
    at::Tensor m_hyper_params_pad4, m_common_params;
    at::Tensor m_z_hat_fp16, m_z_hat_i16, m_z_hat_io;
    at::Tensor m_means;
    at::Tensor m_y_q, m_y_q_r;
    at::Tensor m_y_symbol, m_y_symbol_prev;
    at::Tensor m_y_indexes, m_y_indexes_prev;
    at::Tensor m_skip_cond, m_y_decoded, m_y_size, m_y_num;
    std::vector<at::Tensor> m_x_hat;
};

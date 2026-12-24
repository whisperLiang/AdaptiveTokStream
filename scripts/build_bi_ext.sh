#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CPAT_ROOT="${CP_ADAPTOK_ROOT:-$HOME/CP-AdapTok}"
PHT="${SUMI_CP_PHT_TOK:-$ROOT/third_party/CP-AdapTok-pht-tok}"
EXP="$ROOT/artifacts/bi_s1s5_experiment"
NATIVE_BI="$EXP/native_bi"
export PHT_BUILD_ROOT="${PHT_BUILD_ROOT:-$EXP/pht_build}"
export PYTHON_BIN="${PYTHON_BIN:-$CPAT_ROOT/.venv-native/bin/python}"
export CUTLASS_HOME="${CUTLASS_HOME:-$CPAT_ROOT/.build/cutlass}"
export CUDA_HOME="${CUDA_HOME:-$CPAT_ROOT/.build/cuda-packages/nvidia/cu13}"
export PATH="$(dirname "$PYTHON_BIN"):$CUDA_HOME/bin:$PATH"
export MAX_JOBS="${MAX_JOBS:-12}"

rm -rf "$NATIVE_BI"
mkdir -p "$EXP"
cp -a "$PHT/native" "$NATIVE_BI"

"$PYTHON_BIN" - "$NATIVE_BI" <<'PY'
import sys
from pathlib import Path

nb = Path(sys.argv[1])

# 1. Patch drec_dmc_video_base.h
vb_h = nb / "drec/drec_dmc_video_base.h"
txt = vb_h.read_text(encoding="utf-8")
target = "    bool m_has_prefix_mod{ false };\n    bool m_prefix_masks_ready{ false };"
repl = "    bool m_has_prefix_mod{ false };\n    bool m_band_interleaved{ false };\n    bool m_prefix_masks_ready{ false };"
assert target in txt
vb_h.write_text(txt.replace(target, repl, 1), encoding="utf-8")

# 2. Patch drec_dmc_video_base.cpp
vb_cpp = nb / "drec/drec_dmc_video_base.cpp"
txt = vb_cpp.read_text(encoding="utf-8")
t1 = """    for (int g = 0; g < num_masks; ++g) {
        for (int b = 0; b < partitions; ++b) {
            received = received | (masks[g] & band.eq(b));
            m_pht_unreceived_16[partitions * g + b] =
                received.logical_not().contiguous(at::MemoryFormat::ChannelsLast);
        }
    }"""
r1 = """    if (m_band_interleaved && num_masks == 2 && partitions == 8) {
        for (int b8 = 0; b8 < 4; ++b8) {
            for (int g = 0; g < 2; ++g) {
                for (int sub = 0; sub < 2; ++sub) {
                    const int b16 = 2 * b8 + sub;
                    received = received | (masks[g] & band.eq(b16));
                    m_pht_unreceived_16[4 * b8 + 2 * g + sub] =
                        received.logical_not().contiguous(at::MemoryFormat::ChannelsLast);
                }
            }
        }
    } else {
        for (int g = 0; g < num_masks; ++g) {
            for (int b = 0; b < partitions; ++b) {
                received = received | (masks[g] & band.eq(b));
                m_pht_unreceived_16[partitions * g + b] =
                    received.logical_not().contiguous(at::MemoryFormat::ChannelsLast);
            }
        }
    }"""
assert t1 in txt
txt = txt.replace(t1, r1, 1)

t2 = "    m_has_prefix_mod = drec_tensors.count(\"pht_prefix_bias_i16\") > 0\n                    && drec_tensors.count(\"pht_prefix_scale_i16\") > 0;\n    m_prefix_masks_ready = false;"
r2 = t2 + "\n    m_band_interleaved = drec_ints.count(\"band_interleaved\") > 0 && drec_ints.at(\"band_interleaved\") != 0;"
assert t2 in txt
txt = txt.replace(t2, r2, 1)
vb_cpp.write_text(txt, encoding="utf-8")

# 3. Patch drec_dmc_ld_proxy.h
ld_h = nb / "drec/drec_dmc_ld_proxy.h"
txt = ld_h.read_text(encoding="utf-8")
th1 = "    at::Tensor pht_display();"
rh1 = "    at::Tensor pht_display();\n    at::Tensor pht_render_display(const at::Tensor& residuals, int qp, int stage = 8, int total_layers = 8);"
assert th1 in txt
txt = txt.replace(th1, rh1, 1)

th2 = "    DMCLDReconHeadProxy m_recon_head_display;"
rh2 = "    DMCLDDecoderProxy m_decoder_display;\n    DMCLDReconHeadProxy m_recon_head_display;"
assert th2 in txt
txt = txt.replace(th2, rh2, 1)

th3 = "    cudaGraphExec_t m_gexec_pht_display{ nullptr };"
rh3 = "    cudaGraphExec_t m_gexec_pht_display{ nullptr };\n    cudaGraphExec_t m_gexec_pht_display_dec{ nullptr };"
assert th3 in txt
txt = txt.replace(th3, rh3, 1)

th4 = "    at::Tensor m_mask_0, m_mask_1;"
rh4 = """    at::Tensor m_mask_0, m_mask_1, m_b0_fp16, m_y_q_b0;
    at::Tensor m_q_decoder_fp16[g_qp_num];
    at::Tensor m_pht_prefix_scale_fp16[g_qp_num][16];
    at::Tensor m_pht_q_dec_active_fp16;
    at::Tensor m_y_hat_fp16, m_cat_decoder_fp16, m_decoder_up_out_fp16, m_ctx_dec_fp16;"""
assert th4 in txt
txt = txt.replace(th4, rh4, 1)
ld_h.write_text(txt, encoding="utf-8")

# 3b. Patch drec_bind.inc
bind_inc = nb / "drec/drec_bind.inc"
btxt = bind_inc.read_text(encoding="utf-8")
tb1 = '        .def("pht_display", &DrecDMCLDProxy::pht_display)'
rb1 = '''        .def("pht_display", &DrecDMCLDProxy::pht_display)
        .def("pht_render_display", &DrecDMCLDProxy::pht_render_display,
             py::arg("residuals"), py::arg("qp"),
             py::arg("stage") = 8, py::arg("total_layers") = 8)'''
assert tb1 in btxt
bind_inc.write_text(btxt.replace(tb1, rb1, 1), encoding="utf-8")

# 4. Patch drec_dmc_ld_proxy.cpp: preserve means_0 on Bands 1..3 + FP16 display-only suffix decoder
ld_cpp = nb / "drec/drec_dmc_ld_proxy.cpp"
txt = ld_cpp.read_text(encoding="utf-8")

ta = """        std::tie(m_y_q, m_y_hat) = drec_process_with_mask_dmc_cuda(
            y, scales, means, m_mask_0, m_b_means_common, m_b_yhat_pre, m_b_yhat_pre, m_skip_thres_i16,
            false, false, at::nullopt, 0, m_y_q, m_y_hat);
        m_means = run_spatial_prior(m_cat_spatial_prior);
        std::tie(m_y_q, m_y_hat) = drec_process_with_mask_dmc_cuda(
            y, scales, m_means, m_mask_1, m_b_means_spatial, m_b_yhat_pre, m_b_yhat_final, m_skip_thres_i16,
            true, true, q_dec, m_b_q_dec_common, m_y_q, m_y_hat);"""
ra = """        std::tie(m_y_q, m_y_hat) = drec_process_with_mask_dmc_cuda(
            y, scales, means, m_mask_0, m_b_means_common, m_b_yhat_pre, m_b_yhat_pre, m_skip_thres_i16,
            false, false, at::nullopt, 0, m_y_q, m_y_hat);
        if (m_band_interleaved) {
            at::mul_out(m_y_q_b0, m_y_q, m_b0_fp16);
            m_y_hat = drec_restore_y_cuda(
                m_y_q_b0, means, m_mask_0, m_b_means_common, m_b_yhat_pre, m_b_yhat_pre,
                false, false, at::nullopt, 0, m_y_hat);
            m_means = run_spatial_prior(m_cat_spatial_prior);
            m_y_hat = drec_restore_y_cuda(
                m_y_q, means, m_mask_0, m_b_means_common, m_b_yhat_pre, m_b_yhat_pre,
                false, false, at::nullopt, 0, m_y_hat);
        } else {
            m_means = run_spatial_prior(m_cat_spatial_prior);
        }
        std::tie(m_y_q, m_y_hat) = drec_process_with_mask_dmc_cuda(
            y, scales, m_means, m_mask_1, m_b_means_spatial, m_b_yhat_pre, m_b_yhat_final, m_skip_thres_i16,
            true, true, q_dec, m_b_q_dec_common, m_y_q, m_y_hat);"""
assert ta in txt
txt = txt.replace(ta, ra, 1)

tb = """void DrecDMCLDProxy::restore_y_latents(const at::Tensor& residuals)
{
    const auto [q_dec, scales, means] = chunk_tensors_3(m_common_params);
    m_y_hat = drec_restore_y_cuda(
        residuals, means, m_mask_0, m_b_means_common, m_b_yhat_pre, m_b_yhat_pre,
        false, false, at::nullopt, 0, m_y_hat);
    m_means = run_spatial_prior(m_cat_spatial_prior);
    m_y_hat = drec_restore_y_cuda(
        residuals, m_means, m_mask_1, m_b_means_spatial, m_b_yhat_pre, m_b_yhat_final,
        true, true, q_dec, m_b_q_dec_common, m_y_hat);
}"""
rb = """void DrecDMCLDProxy::restore_y_latents(const at::Tensor& residuals)
{
    const auto [q_dec, scales, means] = chunk_tensors_3(m_common_params);
    if (m_band_interleaved) {
        at::mul_out(m_y_q_b0, residuals, m_b0_fp16);
        m_y_hat = drec_restore_y_cuda(
            m_y_q_b0, means, m_mask_0, m_b_means_common, m_b_yhat_pre, m_b_yhat_pre,
            false, false, at::nullopt, 0, m_y_hat);
        m_means = run_spatial_prior(m_cat_spatial_prior);
        m_y_hat = drec_restore_y_cuda(
            residuals, means, m_mask_0, m_b_means_common, m_b_yhat_pre, m_b_yhat_pre,
            false, false, at::nullopt, 0, m_y_hat);
    } else {
        m_y_hat = drec_restore_y_cuda(
            residuals, means, m_mask_0, m_b_means_common, m_b_yhat_pre, m_b_yhat_pre,
            false, false, at::nullopt, 0, m_y_hat);
        m_means = run_spatial_prior(m_cat_spatial_prior);
    }
    m_y_hat = drec_restore_y_cuda(
        residuals, m_means, m_mask_1, m_b_means_spatial, m_b_yhat_pre, m_b_yhat_final,
        true, true, q_dec, m_b_q_dec_common, m_y_hat);
}"""
assert tb in txt
txt = txt.replace(tb, rb, 1)

tc = "if (stage * 2 >= total_layers) m_pht_mask0_exact = true;"
rc = "if (m_band_interleaved ? (stage >= 1) : (stage * 2 >= total_layers)) m_pht_mask0_exact = true;"
assert txt.count(tc) == 2
txt = txt.replace(tc, rc)

t_disp = """at::Tensor DrecDMCLDProxy::pht_display()
{
    run([&]() { m_x_hat = run_recon_head_display(m_feature_p); }, m_gexec_pht_display);
    return m_x_hat;
}"""
r_disp = """at::Tensor DrecDMCLDProxy::pht_display()
{
    run([&]() { m_x_hat = run_recon_head_display(m_feature_p); }, m_gexec_pht_display);
    return m_x_hat;
}

at::Tensor DrecDMCLDProxy::pht_render_display(const at::Tensor& residuals, int qp,
                                              int stage, int total_layers)
{
    if (residuals.data_ptr() != m_y_q_r.data_ptr()) {
        m_y_q_r.copy_(residuals);
    }
    if (m_pht_mask0_exact) {
        run([&]() { restore_y_latents_cached(m_y_q_r); }, m_gexec_pht_restore_cached);
    } else {
        run([&]() { restore_y_latents(m_y_q_r); }, m_gexec_pht_restore);
        if (m_band_interleaved ? (stage >= 1) : (stage * 2 >= total_layers)) m_pht_mask0_exact = true;
    }
    if (m_has_prefix_mod) {
        ensure_prefix_masks_common({ m_mask_0, m_mask_1 }, g_ch_y, g_ch_d);
        const int slot = std::clamp((stage * 16) / total_layers - 1, 0, 15);
        if (slot < 15) {
            drec_prefix_mod_add_bias_i16_cuda(
                m_y_hat, m_pht_unreceived_16[slot], m_pht_prefix_bias_i16[qp][slot]);
        }
        m_pht_q_dec_active_fp16.copy_(m_pht_prefix_scale_fp16[qp][slot], true);
    } else {
        m_pht_q_dec_active_fp16.copy_(m_q_decoder_fp16[qp], true);
    }
    run([&]() {
        drec_int16_to_fp16_cuda(m_y_hat, m_b_yhat_final, m_y_hat_fp16);
        drec_int16_to_fp16_cuda(m_ctx, m_b_ctx, m_ctx_dec_fp16);
        m_feature_p_fp16 = m_decoder_display.forward(
            m_y_hat_fp16, m_cat_decoder_fp16, m_pht_q_dec_active_fp16);
        m_x_hat = m_recon_head_display.forward(m_feature_p_fp16);
    }, m_gexec_pht_display_dec);
    return m_x_hat;
}"""
assert t_disp in txt
txt = txt.replace(t_disp, r_disp, 1)

td = """    destroy_cuda_graph_exec(m_gexec_pht_restore);
    destroy_cuda_graph_exec(m_gexec_pht_restore_cached);
    destroy_cuda_graph_exec(m_gexec_pht_decoder_mod);
    load_common_drec_params(state_dict, drec_tensors, drec_ints);

    m_encoder.set_param(get_submodule_state_dict(state_dict, "encoder."));
    m_hyper_encoder.set_param(get_submodule_state_dict(state_dict, "hyper_encoder."));
    m_recon_head_display.set_param(get_submodule_state_dict(state_dict, "recon_head."));"""
rd = """    clear_cuda_graph();
    load_common_drec_params(state_dict, drec_tensors, drec_ints);

    m_encoder.set_param(get_submodule_state_dict(state_dict, "encoder."));
    m_hyper_encoder.set_param(get_submodule_state_dict(state_dict, "hyper_encoder."));
    m_decoder_display.set_param(get_submodule_state_dict(state_dict, "decoder."));
    m_recon_head_display.set_param(get_submodule_state_dict(state_dict, "recon_head."));

    auto q_decoder = state_dict.at("q_decoder");
    for (int i = 0; i < g_qp_num; ++i) {
        m_q_decoder_fp16[i] = q_decoder.index({
            at::indexing::Slice(i, i + 1), at::indexing::Slice(),
            at::indexing::None, at::indexing::None
        }).contiguous();
    }
    if (m_has_prefix_mod && state_dict.count("pht_prefix_scale") > 0) {
        auto scale = state_dict.at("pht_prefix_scale");
        for (int i = 0; i < g_qp_num; ++i) {
            for (int s = 0; s < 16; ++s) {
                m_pht_prefix_scale_fp16[i][s] = (m_q_decoder_fp16[i] * scale.index({
                    at::indexing::Slice(i, i + 1), s, at::indexing::Slice(),
                    at::indexing::None, at::indexing::None
                })).contiguous();
            }
        }
    }
    m_pht_q_dec_active_fp16 = at::empty_like(m_q_decoder_fp16[0]);"""
assert td in txt
txt = txt.replace(td, rd, 1)

t_clr = "    destroy_cuda_graph_exec(m_gexec_pht_display);"
r_clr = "    destroy_cuda_graph_exec(m_gexec_pht_display);\n    destroy_cuda_graph_exec(m_gexec_pht_display_dec);"
assert t_clr in txt
txt = txt.replace(t_clr, r_clr, 1)

te = "    std::tie(m_mask_0, m_mask_1) = get_mask_2x(y_tmpl);"
re = """    std::tie(m_mask_0, m_mask_1) = get_mask_2x(y_tmpl);
    auto ch_idx = at::arange(g_ch_y, opt_dev.dtype(at::kLong)).view({ 1, g_ch_y, 1, 1 });
    auto is_b0 = at::remainder(ch_idx, 64).lt(16);
    m_b0_fp16 = is_b0.to(at::kHalf).expand({ 1, g_ch_y, H16, W16 }).contiguous(at::MemoryFormat::ChannelsLast);
    m_y_q_b0 = at::empty({ 1, g_ch_y, H16, W16 }, opt_fp16);
    m_y_hat_fp16 = at::empty({ 1, g_ch_y, H16, W16 }, opt_fp16);
    m_cat_decoder_fp16 = at::empty({ 1, g_ch_d + g_ch_m, H8, W8 }, opt_fp16);
    std::tie(m_decoder_up_out_fp16, m_ctx_dec_fp16) = split_tensors_2(m_cat_decoder_fp16, g_ch_d, g_ch_m);"""
assert te in txt
txt = txt.replace(te, re, 1)

tf = "    m_x_hat = m_recon_head_display.pre_allocate_tensors(m_feature_p_fp16, m_display_head_out_fp16);"
rf = """    m_decoder_display.pre_allocate_tensors(
        m_y_hat_fp16, m_decoder_up_out_fp16, m_cat_decoder_fp16, m_feature_p_fp16);
    m_x_hat = m_recon_head_display.pre_allocate_tensors(m_feature_p_fp16, m_display_head_out_fp16);"""
assert tf in txt
txt = txt.replace(tf, rf, 1)

ld_cpp.write_text(txt, encoding="utf-8")
print("Patched native_bi C++ sources cleanly (BI causal prior + FP16 pht_render_display).")
PY

build="$PHT_BUILD_ROOT/dual"
proxy="$build/src/layers/extensions/inference"
cuda_headers="$("$PYTHON_BIN" -c 'from sysconfig import get_path; print(get_path("purelib") + "/nvidia/cu13/include")')"
if [[ -d "$cuda_headers" ]]; then
    export CPLUS_INCLUDE_PATH="$cuda_headers${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
fi
cp -a "$NATIVE_BI/drec/." "$proxy/"
touch "$proxy/bind.cpp"
(cd "$proxy" && "$PYTHON_BIN" setup.py build_ext --build-lib "$build/site")
echo "BI_INCREMENTAL_REBUILD_OK"

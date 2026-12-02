// DREC INT16 proxy layer implementations.

#include "drec_layers.h"

#include <torch/torch.h>
#include "memory_pool.h"

void DrecConv1x1Param::set_param(const std::map<std::string, at::Tensor>& drec_tensors,
                                 const std::map<std::string, int>& drec_ints,
                                 const std::string& prefix,
                                 bool has_wsilu)
{
    w_hi = drec_tensors.at(prefix + "w_hi").contiguous();
    w_lo = drec_tensors.at(prefix + "w_lo").contiguous();
    bias_i64 = drec_tensors.at(prefix + "bias_i64").contiguous();
    shift_out = drec_tensors.at(prefix + "shift_out").contiguous();
    if (has_wsilu) {
        shift_q13 = drec_tensors.at(prefix + "shift_q13").contiguous();
    } else {
        shift_q13 = at::Tensor();
    }
    b_out = drec_ints.at(prefix + "b_out");
}

void DrecD3x3Param::set_param(const std::map<std::string, at::Tensor>& drec_tensors,
                              const std::map<std::string, int>& drec_ints,
                              const std::string& prefix)
{
    w_i16 = drec_tensors.at(prefix + "w_i16").contiguous();
    shift_out = drec_tensors.at(prefix + "shift_out").contiguous();
    b_out = drec_ints.at(prefix + "b_out");
}

at::Tensor DrecDepthConvBlockProxy::forward(const at::Tensor& x,
                                            const at::optional<at::Tensor>& quant,
                                            int b_q_shift)
{
    at::Tensor cur = x;
    int b_sc = m_b_in;
    if (m_has_adaptor) {
        cur = drec_conv1x1_cuda(
            x, m_adaptor.w_hi, m_adaptor.w_lo, m_adaptor.bias_i64,
            m_adaptor.shift_out, m_adaptor.shift_q13, m_adaptor.b_out,
            DrecEpilogue::Bias, at::nullopt, 0, at::nullopt, 0, at::nullopt, 0,
            m_adaptor_out);
        b_sc = m_adaptor.b_out;
    }
    at::Tensor shortcut = cur;
    cur = drec_conv1x1_cuda(
        cur, m_dc_conv1.w_hi, m_dc_conv1.w_lo, m_dc_conv1.bias_i64,
        m_dc_conv1.shift_out, m_dc_conv1.shift_q13, m_dc_conv1.b_out,
        DrecEpilogue::BiasWSiLU, at::nullopt, 0, at::nullopt, 0, at::nullopt, 0,
        m_dc_conv1_out);
    cur = drec_d3x3_cuda(cur, m_dc_depth.w_i16, m_dc_depth.shift_out, m_dc_depth_out);
    cur = drec_conv1x1_cuda(
        cur, m_dc_conv2.w_hi, m_dc_conv2.w_lo, m_dc_conv2.bias_i64,
        m_dc_conv2.shift_out, m_dc_conv2.shift_q13, m_dc_conv2.b_out,
        DrecEpilogue::BiasShortcut, shortcut, b_sc, at::nullopt, 0, at::nullopt, 0,
        m_dc_conv2_out);

    at::Tensor shortcut_ffn = cur;
    cur = drec_conv1x1_cuda(
        cur, m_ffn_conv1.w_hi, m_ffn_conv1.w_lo, m_ffn_conv1.bias_i64,
        m_ffn_conv1.shift_out, m_ffn_conv1.shift_q13, m_ffn_conv1.b_out,
        DrecEpilogue::BiasWSiLUChunkAdd, at::nullopt, 0, at::nullopt, 0, at::nullopt, 0,
        m_ffn_conv1_out);

    if (m_shortcut) {
        cur = drec_conv1x1_cuda(
            cur, m_ffn_conv2.w_hi, m_ffn_conv2.w_lo, m_ffn_conv2.bias_i64,
            m_ffn_conv2.shift_out, m_ffn_conv2.shift_q13, m_ffn_conv2.b_out,
            DrecEpilogue::BiasShortcut2, shortcut_ffn, m_dc_conv2.b_out,
            shortcut, b_sc, at::nullopt, 0, m_ffn_conv2_out);
    } else if (quant.has_value()) {
        cur = drec_conv1x1_cuda(
            cur, m_ffn_conv2.w_hi, m_ffn_conv2.w_lo, m_ffn_conv2.bias_i64,
            m_ffn_conv2.shift_out, m_ffn_conv2.shift_q13, m_ffn_conv2.b_out,
            DrecEpilogue::BiasShortcutWithQuant, shortcut_ffn, m_dc_conv2.b_out,
            at::nullopt, 0, quant, b_q_shift, m_ffn_conv2_out);
    } else {
        cur = drec_conv1x1_cuda(
            cur, m_ffn_conv2.w_hi, m_ffn_conv2.w_lo, m_ffn_conv2.bias_i64,
            m_ffn_conv2.shift_out, m_ffn_conv2.shift_q13, m_ffn_conv2.b_out,
            DrecEpilogue::BiasShortcut, shortcut_ffn, m_dc_conv2.b_out,
            at::nullopt, 0, at::nullopt, 0, m_ffn_conv2_out);
    }
    return cur;
}

at::Tensor DrecDepthConvBlockProxy::pre_allocate_tensors(
    at::Tensor& x, bool input_further_use, const at::optional<at::Tensor>& out_buf)
{
    const int H = static_cast<int>(x.size(2));
    const int W = static_cast<int>(x.size(3));
    const bool dc_input_modifiable = !m_shortcut && (!input_further_use || m_has_adaptor);
    auto options = x.options().dtype(at::kShort).memory_format(at::MemoryFormat::ChannelsLast);
    const int ch_dc = static_cast<int>(m_dc_conv1.w_hi.size(0));
    const int C = static_cast<int>(m_dc_conv1.w_hi.size(1));
    const int ch_ffn = static_cast<int>(m_ffn_conv2.w_hi.size(1));

    at::Tensor dc_input = x;
    if (m_has_adaptor) {
        const int C1 = static_cast<int>(m_adaptor.w_hi.size(0));
        m_adaptor_out = g_tensor_pool.empty({ 1, C1, H, W }, options);
        dc_input = m_adaptor_out;
    }

    m_dc_conv1_out = g_tensor_pool.empty({ 1, ch_dc, H, W }, options);
    m_dc_depth_out = g_tensor_pool.empty_like(m_dc_conv1_out);
    if (out_buf.has_value()) {
        m_dc_conv2_out = out_buf.value();
    } else if (dc_input_modifiable) {
        m_dc_conv2_out = dc_input;
    } else {
        m_dc_conv2_out = g_tensor_pool.empty({ 1, C, H, W }, options);
    }
    m_ffn_conv1_out = g_tensor_pool.empty({ 1, ch_ffn, H, W }, options);
    m_ffn_conv2_out = m_dc_conv2_out;

    if (!input_further_use && (m_has_adaptor || out_buf.has_value())) {
        g_tensor_pool.release(x);
    }
    if (out_buf.has_value() && m_has_adaptor) {
        g_tensor_pool.release(m_adaptor_out);
    }
    g_tensor_pool.release(m_dc_conv1_out);
    g_tensor_pool.release(m_dc_depth_out);
    g_tensor_pool.release(m_ffn_conv1_out);
    return m_ffn_conv2_out;
}

void DrecDepthConvBlockProxy::release_tensors()
{
    if (m_adaptor_out.defined()) {
        g_tensor_pool.release(m_adaptor_out);
    }
    g_tensor_pool.release(m_ffn_conv2_out);
}

void DrecDepthConvBlockProxy::set_param(const std::map<std::string, at::Tensor>& drec_tensors,
                                        const std::map<std::string, int>& drec_ints,
                                        const std::string& prefix,
                                        bool shortcut)
{
    m_shortcut = shortcut;
    m_b_in = drec_ints.at(prefix + "b_in");
    m_has_adaptor = drec_tensors.count(prefix + "adaptor.w_hi") > 0;
    if (m_has_adaptor) {
        m_adaptor.set_param(drec_tensors, drec_ints, prefix + "adaptor.");
    }
    m_dc_conv1.set_param(drec_tensors, drec_ints, prefix + "dc.0.", true);
    m_dc_depth.set_param(drec_tensors, drec_ints, prefix + "dc.2.");
    m_dc_conv2.set_param(drec_tensors, drec_ints, prefix + "dc.3.");
    m_ffn_conv1.set_param(drec_tensors, drec_ints, prefix + "ffn.0.", true);
    m_ffn_conv2.set_param(drec_tensors, drec_ints, prefix + "ffn.2.");
}

// -----------------------------------------------------------------------------
// DrecSubpelConv2xProxy: 1x1 GEMM + INT16 pixel_shuffle(2)
// -----------------------------------------------------------------------------
at::Tensor DrecSubpelConv2xProxy::forward(const at::Tensor& x)
{
    auto out = drec_conv1x1_cuda(
        x, m_conv.w_hi, m_conv.w_lo, m_conv.bias_i64,
        m_conv.shift_out, m_conv.shift_q13, m_conv.b_out,
        DrecEpilogue::Bias, at::nullopt, 0, at::nullopt, 0, at::nullopt, 0,
        m_conv_out);
    return drec_pixel_shuffle_2_i16_cuda(out, m_shuffle_out);
}

at::Tensor DrecSubpelConv2xProxy::pre_allocate_tensors(at::Tensor& x)
{
    const int H = static_cast<int>(x.size(2));
    const int W = static_cast<int>(x.size(3));
    auto options = x.options().dtype(at::kShort).memory_format(at::MemoryFormat::ChannelsLast);
    const int C = static_cast<int>(m_conv.w_hi.size(0));
    m_conv_out = g_tensor_pool.empty({ 1, C, H, W }, options);
    m_shuffle_out = g_tensor_pool.empty({ 1, C / 4, H * 2, W * 2 }, options);
    return m_shuffle_out;
}

at::Tensor DrecSubpelConv2xProxy::pre_allocate_tensors(at::Tensor& x, at::Tensor& out_buf)
{
    const int H = static_cast<int>(x.size(2));
    const int W = static_cast<int>(x.size(3));
    auto options = x.options().dtype(at::kShort).memory_format(at::MemoryFormat::ChannelsLast);
    const int C = static_cast<int>(m_conv.w_hi.size(0));
    m_conv_out = g_tensor_pool.empty({ 1, C, H, W }, options);
    m_shuffle_out = out_buf;
    return m_shuffle_out;
}

void DrecSubpelConv2xProxy::release_tensors()
{
    g_tensor_pool.release(m_conv_out);
    g_tensor_pool.release(m_shuffle_out);
}

void DrecSubpelConv2xProxy::set_param(const std::map<std::string, at::Tensor>& drec_tensors,
                                      const std::map<std::string, int>& drec_ints,
                                      const std::string& prefix)
{
    m_conv.set_param(drec_tensors, drec_ints, prefix + "conv.0.");
}

// -----------------------------------------------------------------------------
// DrecResUpProxy: SubpelConv2x + DepthConvBlock
// -----------------------------------------------------------------------------
at::Tensor DrecResUpProxy::forward(const at::Tensor& x)
{
    return m_conv.forward(m_up.forward(x));
}

at::Tensor DrecResUpProxy::pre_allocate_tensors(at::Tensor& x)
{
    auto out = m_up.pre_allocate_tensors(x);
    return m_conv.pre_allocate_tensors(out);
}

void DrecResUpProxy::release_tensors()
{
    m_up.release_tensors();
    m_conv.release_tensors();
}

void DrecResUpProxy::set_param(const std::map<std::string, at::Tensor>& drec_tensors,
                               const std::map<std::string, int>& drec_ints,
                               const std::string& prefix,
                               bool shortcut)
{
    m_up.set_param(drec_tensors, drec_ints, prefix + "up.");
    m_conv.set_param(drec_tensors, drec_ints, prefix + "conv.", shortcut);
}

// -----------------------------------------------------------------------------
// DrecResDownProxy: pixel_unshuffle(2) + 1x1 GEMM + DepthConvBlock
// -----------------------------------------------------------------------------
at::Tensor DrecResDownProxy::forward(const at::Tensor& x)
{
    auto unsh = drec_pixel_unshuffle_2_i16_cuda(x, m_unshuffle_out);
    auto out = drec_conv1x1_cuda(
        unsh, m_down.w_hi, m_down.w_lo, m_down.bias_i64,
        m_down.shift_out, m_down.shift_q13, m_down.b_out,
        DrecEpilogue::Bias, at::nullopt, 0, at::nullopt, 0, at::nullopt, 0,
        m_down_out);
    return m_conv.forward(out);
}

at::Tensor DrecResDownProxy::pre_allocate_tensors(
    at::Tensor& x, const at::optional<at::Tensor>& out_buf)
{
    const int H = static_cast<int>(x.size(2));
    const int W = static_cast<int>(x.size(3));
    const int C_in = static_cast<int>(x.size(1));
    auto options = x.options().dtype(at::kShort).memory_format(at::MemoryFormat::ChannelsLast);
    const int C_out = static_cast<int>(m_down.w_hi.size(0));
    m_unshuffle_out = g_tensor_pool.empty({ 1, C_in * 4, H / 2, W / 2 }, options);
    m_down_out = g_tensor_pool.empty({ 1, C_out, H / 2, W / 2 }, options);
    g_tensor_pool.release(m_unshuffle_out);
    return m_conv.pre_allocate_tensors(m_down_out, false, out_buf);
}

void DrecResDownProxy::release_tensors()
{
    g_tensor_pool.release(m_down_out);
    m_conv.release_tensors();
}

void DrecResDownProxy::set_param(const std::map<std::string, at::Tensor>& drec_tensors,
                                 const std::map<std::string, int>& drec_ints,
                                 const std::string& prefix,
                                 bool shortcut)
{
    m_down.set_param(drec_tensors, drec_ints, prefix + "down.");
    m_conv.set_param(drec_tensors, drec_ints, prefix + "conv.", shortcut);
}

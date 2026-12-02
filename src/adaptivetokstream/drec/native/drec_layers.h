// DREC INT16 proxy layer building blocks (100% deterministic integer arithmetic).
#pragma once

#include <torch/extension.h>
#include <map>
#include <string>

#include "drec_kernels.cuh"

struct DrecConv1x1Param {
    at::Tensor w_hi;       // [Cout, Cin] int8
    at::Tensor w_lo;       // [Cout, Cin] uint8
    at::Tensor bias_i64;   // [Cout] int64
    at::Tensor shift_out;  // [Cout] int8
    at::Tensor shift_q13;  // [Cout] int8 (optional, defined for WSiLU modes)
    int b_out{ 0 };

    void set_param(const std::map<std::string, at::Tensor>& drec_tensors,
                   const std::map<std::string, int>& drec_ints,
                   const std::string& prefix,
                   bool has_wsilu = false);
};

struct DrecD3x3Param {
    at::Tensor w_i16;      // [9, C] int16
    at::Tensor shift_out;  // [C] int8
    int b_out{ 0 };

    void set_param(const std::map<std::string, at::Tensor>& drec_tensors,
                   const std::map<std::string, int>& drec_ints,
                   const std::string& prefix);
};

class DrecDepthConvBlockProxy {
public:
    DrecDepthConvBlockProxy() = default;
    ~DrecDepthConvBlockProxy() = default;

    at::Tensor forward(const at::Tensor& x,
                       const at::optional<at::Tensor>& quant = at::nullopt,
                       int b_q_shift = 0);
    at::Tensor pre_allocate_tensors(at::Tensor& x, bool input_further_use = false,
                                    const at::optional<at::Tensor>& out_buf = at::nullopt);
    void release_tensors();
    void set_param(const std::map<std::string, at::Tensor>& drec_tensors,
                   const std::map<std::string, int>& drec_ints,
                   const std::string& prefix,
                   bool shortcut = false);

private:
    DrecConv1x1Param m_adaptor;
    DrecConv1x1Param m_dc_conv1;
    DrecD3x3Param m_dc_depth;
    DrecConv1x1Param m_dc_conv2;
    DrecConv1x1Param m_ffn_conv1;
    DrecConv1x1Param m_ffn_conv2;

    bool m_has_adaptor{ false };
    bool m_shortcut{ false };
    int m_b_in{ 0 };

    at::Tensor m_adaptor_out;
    at::Tensor m_dc_conv1_out;
    at::Tensor m_dc_depth_out;
    at::Tensor m_dc_conv2_out;
    at::Tensor m_ffn_conv1_out;
    at::Tensor m_ffn_conv2_out;
};

class DrecSubpelConv2xProxy {
public:
    DrecSubpelConv2xProxy() = default;
    ~DrecSubpelConv2xProxy() = default;

    at::Tensor forward(const at::Tensor& x);
    at::Tensor pre_allocate_tensors(at::Tensor& x);
    at::Tensor pre_allocate_tensors(at::Tensor& x, at::Tensor& out_buf);
    void release_tensors();
    void set_param(const std::map<std::string, at::Tensor>& drec_tensors,
                   const std::map<std::string, int>& drec_ints,
                   const std::string& prefix);

private:
    DrecConv1x1Param m_conv;
    at::Tensor m_conv_out;
    at::Tensor m_shuffle_out;
};

class DrecResUpProxy {
public:
    DrecResUpProxy() = default;
    ~DrecResUpProxy() = default;

    at::Tensor forward(const at::Tensor& x);
    at::Tensor pre_allocate_tensors(at::Tensor& x);
    void release_tensors();
    void set_param(const std::map<std::string, at::Tensor>& drec_tensors,
                   const std::map<std::string, int>& drec_ints,
                   const std::string& prefix,
                   bool shortcut);

private:
    DrecSubpelConv2xProxy m_up;
    DrecDepthConvBlockProxy m_conv;
};

class DrecResDownProxy {
public:
    DrecResDownProxy() = default;
    ~DrecResDownProxy() = default;

    at::Tensor forward(const at::Tensor& x);
    at::Tensor pre_allocate_tensors(at::Tensor& x,
                                    const at::optional<at::Tensor>& out_buf = at::nullopt);
    void release_tensors();
    void set_param(const std::map<std::string, at::Tensor>& drec_tensors,
                   const std::map<std::string, int>& drec_ints,
                   const std::string& prefix,
                   bool shortcut);

private:
    DrecConv1x1Param m_down;
    DrecDepthConvBlockProxy m_conv;
    at::Tensor m_unshuffle_out;
    at::Tensor m_down_out;
};

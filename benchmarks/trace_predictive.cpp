// Optional Linux diagnostic interposer for the pinned DCVC-UF extension.
// Build against the same LibTorch as the codec and load with LD_PRELOAD.
#include <ATen/ATen.h>
#include <dlfcn.h>
#include <torch/extension.h>

struct CUgraphExec_st;
using Graph = CUgraphExec_st*;
using at::Tensor;

namespace {
void* native_codec = nullptr;
bool skip_graphs = false;
thread_local bool recording = false;
thread_local int convolutions = 0;
thread_local std::vector<std::pair<std::string, Tensor>> tensors;

template <typename Function>
Function* native(const char* symbol)
{
    if (!native_codec) {
        throw std::runtime_error("configure the predictive trace before decoding");
    }
    auto* address = dlsym(native_codec, symbol);
    if (!address) {
        throw std::runtime_error(std::string("pinned DCVC symbol is unavailable: ") + symbol);
    }
    return reinterpret_cast<Function*>(address);
}

void save(const char* name, const Tensor& value)
{
    if (recording && value.defined()) {
        tensors.emplace_back(name, value.detach().to(at::kCPU, value.scalar_type(), false, true));
    }
}

template <typename Callback, typename GraphType, typename... Args>
void run(const char* symbol, const Callback& callback, GraphType& graph, Args... args)
{
    if (skip_graphs || recording) {
        callback(args...);
    } else {
        native<void(const Callback&, GraphType&, Args...)>(symbol)(callback, graph, args...);
    }
}
} // namespace

// Match the exported static methods. The original graph path remains callable.
class DMCCommon {
public:
    static void run(const std::function<void()>&, Graph&);
    static void run(const std::function<void(int)>&, Graph (&)[64], int);
    static void run(const std::function<void(bool)>&, Graph (&)[2], bool);
    static void run(const std::function<void(int, bool)>&, Graph (&)[64][2], int, bool);
};

void DMCCommon::run(const std::function<void()>& cb, Graph& graph)
{
    ::run("_ZN9DMCCommon3runERKSt8functionIFvvEERP14CUgraphExec_st", cb, graph);
}

void DMCCommon::run(const std::function<void(int)>& cb, Graph (&graph)[64], int qp)
{
    ::run("_ZN9DMCCommon3runERKSt8functionIFviEERA64_P14CUgraphExec_sti", cb, graph, qp);
}

void DMCCommon::run(const std::function<void(bool)>& cb, Graph (&graph)[2], bool reset)
{
    ::run("_ZN9DMCCommon3runERKSt8functionIFvbEERA2_P14CUgraphExec_stb", cb, graph, reset);
}

void DMCCommon::run(const std::function<void(int, bool)>& cb, Graph (&graph)[64][2], int qp, bool reset)
{
    ::run("_ZN9DMCCommon3runERKSt8functionIFvibEERA64_A2_P14CUgraphExec_stib", cb, graph, qp, reset);
}

Tensor int8_to_dtype_cuda(const Tensor& x, at::ScalarType dtype, int c, int h, int w, Tensor& out)
{
    using Function = decltype(int8_to_dtype_cuda);
    static auto* original = native<Function>("_Z18int8_to_dtype_cudaRKN2at6TensorEN3c1010ScalarTypeEiiiRS0_");
    save("int8_to_dtype.input", x);
    auto result = original(x, dtype, c, h, w, out);
    save("int8_to_dtype.output", result);
    return result;
}

Tensor transposed_conv(int sm, const Tensor& x, const Tensor& weight, int stride, Tensor& out)
{
    using Function = decltype(transposed_conv);
    static auto* original = native<Function>("_Z15transposed_conviRKN2at6TensorES2_iRS0_");
    const bool capture = recording && convolutions++ < 12;
    if (capture) {
        save("transposed_conv.input", x);
        save("transposed_conv.weight", weight);
    }
    auto result = original(sm, x, weight, stride, out);
    if (capture) {
        save("transposed_conv.output", result);
    }
    return result;
}

Tensor conv1x1_bias(int sm, const Tensor& x, const Tensor& weight, const Tensor& bias, Tensor& out)
{
    using Function = decltype(conv1x1_bias);
    static auto* original = native<Function>("_Z12conv1x1_biasiRKN2at6TensorES2_S2_RS0_");
    const bool capture = recording && convolutions++ < 12;
    if (capture) {
        save("conv1x1_bias.input", x);
        save("conv1x1_bias.weight", weight);
        save("conv1x1_bias.bias", bias);
    }
    auto result = original(sm, x, weight, bias, out);
    if (capture) {
        save("conv1x1_bias.output", result);
    }
    return result;
}

Tensor conv1x1_bias_wsilu(int sm, const Tensor& x, const Tensor& weight, const Tensor& bias, Tensor& out)
{
    using Function = decltype(conv1x1_bias_wsilu);
    static auto* original = native<Function>("_Z18conv1x1_bias_wsiluiRKN2at6TensorES2_S2_RS0_");
    const bool capture = recording && convolutions++ < 12;
    if (capture) {
        save("conv1x1_bias_wsilu.input", x);
        save("conv1x1_bias_wsilu.weight", weight);
        save("conv1x1_bias_wsilu.bias", bias);
    }
    auto result = original(sm, x, weight, bias, out);
    if (capture) {
        save("conv1x1_bias_wsilu.output", result);
    }
    return result;
}

Tensor d3x3(int sm, const Tensor& x, const Tensor& weight, Tensor& out)
{
    using Function = decltype(d3x3);
    static auto* original = native<Function>("_Z4d3x3iRKN2at6TensorES2_RS0_");
    auto result = original(sm, x, weight, out);
    if (recording && convolutions++ < 12) {
        save("d3x3.output", result);
    }
    return result;
}

std::tuple<Tensor, Tensor> build_index_dec_cuda(const Tensor& scales, float skip,
                                                const std::optional<Tensor>& fx, int fixed_skip,
                                                Tensor& out, Tensor& mask)
{
    using Function = decltype(build_index_dec_cuda);
    static auto* original = native<Function>("_Z20build_index_dec_cudaRKN2at6TensorEfRKSt8optionalIS0_EiRS0_S7_");
    save("entropy.scales", scales);
    auto result = original(scales, skip, fx, fixed_skip, out, mask);
    save("entropy.indexes", std::get<0>(result));
    save("entropy.keep", std::get<1>(result));
    return result;
}

Tensor conditional_recover_with_type_conversion_cuda(const Tensor& x, const Tensor& mask,
                                                      const Tensor& count, at::ScalarType dtype,
                                                      Tensor& out)
{
    using Function = decltype(conditional_recover_with_type_conversion_cuda);
    static auto* original = native<Function>(
        "_Z45conditional_recover_with_type_conversion_cudaRKN2at6TensorES2_S2_N3c1010ScalarTypeERS0_");
    if (recording) {
        // The decoder writes a compact symbol prefix. The remaining storage is uninitialized.
        save("rans.symbols", x.flatten().slice(0, 0, mask.count_nonzero().item<int64_t>()));
    }
    return original(x, mask, count, dtype, out);
}

PYBIND11_MODULE(sumi_native_trace, module)
{
    module.def("configure", [](const std::string& path, bool graphs) {
        native_codec = dlopen(path.c_str(), RTLD_NOLOAD | RTLD_LAZY);
        if (!native_codec) {
            throw std::runtime_error("codec extension must be loaded before configuring the trace");
        }
        skip_graphs = !graphs;
    });
    module.def("begin", [] {
        tensors.clear();
        convolutions = 0;
        recording = true;
    });
    module.def("take", [] {
        recording = false;
        return std::move(tensors);
    });
}

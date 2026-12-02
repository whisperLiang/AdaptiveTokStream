// DREC pybind11 bindings appended to inference_extensions_cuda bind.cpp.
    m.def("drec_set_wsilu_lut", &drec_set_wsilu_lut);
    m.def("drec_set_scale_lut", &drec_set_scale_lut);
    m.def("drec_conv1x1", [](const at::Tensor& x, const at::Tensor& w_hi, const at::Tensor& w_lo,
                             const at::Tensor& bias_i64, const at::Tensor& shift_out,
                             const at::Tensor& shift_q13, int b_out, int epilogue,
                             const at::optional<at::Tensor>& sc1, int b_sc1,
                             const at::optional<at::Tensor>& sc2, int b_sc2,
                             const at::optional<at::Tensor>& quant, int b_q_shift,
                             at::Tensor out) {
        return drec_conv1x1_cuda(x, w_hi, w_lo, bias_i64, shift_out, shift_q13, b_out,
                                 static_cast<DrecEpilogue>(epilogue), sc1, b_sc1, sc2, b_sc2,
                                 quant, b_q_shift, out);
    });
    m.def("drec_d3x3", [](const at::Tensor& x, const at::Tensor& w, const at::Tensor& shift, at::Tensor out) {
        return drec_d3x3_cuda(x, w, shift, out);
    });

    py::class_<DrecDMCIProxy>(m, "DrecDMCIProxy")
        .def(py::init<>())
        .def("set_drec_param", &DrecDMCIProxy::set_drec_param)
        .def("compress", &DrecDMCIProxy::compress)
        .def("decompress", &DrecDMCIProxy::decompress);

    py::class_<DrecDMCLDProxy>(m, "DrecDMCLDProxy")
        .def(py::init<>())
        .def("set_drec_param", &DrecDMCLDProxy::set_drec_param)
        .def("add_ref_feature_from_frame", &DrecDMCLDProxy::add_ref_feature_from_frame)
        .def("compress", &DrecDMCLDProxy::compress)
        .def("decompress", &DrecDMCLDProxy::decompress)
        .def("audit_reference", &DrecDMCLDProxy::audit_reference)
        .def("audit_context", &DrecDMCLDProxy::audit_context)
        .def("pht_prepare", &DrecDMCLDProxy::pht_prepare)
        .def("pht_analyze", &DrecDMCLDProxy::pht_analyze)
        .def("pht_prior", &DrecDMCLDProxy::pht_prior)
        .def("pht_symbols", &DrecDMCLDProxy::pht_symbols)
        .def("pht_conditions", &DrecDMCLDProxy::pht_conditions)
        .def("pht_masks", &DrecDMCLDProxy::pht_masks)
        .def("pht_render", &DrecDMCLDProxy::pht_render,
             py::arg("residuals"), py::arg("qp"), py::arg("reset"),
             py::arg("stage") = 8, py::arg("total_layers") = 8)
        .def("pht_display", &DrecDMCLDProxy::pht_display)
        .def("pht_load_reference", &DrecDMCLDProxy::pht_load_reference);

    py::class_<DrecDMCHTSProxy>(m, "DrecDMCHTSProxy")
        .def(py::init<>())
        .def("set_drec_param", &DrecDMCHTSProxy::set_drec_param)
        .def("add_ref_feature_from_frame", &DrecDMCHTSProxy::add_ref_feature_from_frame)
        .def("compress", &DrecDMCHTSProxy::compress)
        .def("decompress", &DrecDMCHTSProxy::decompress)
        .def("audit_reference", &DrecDMCHTSProxy::audit_reference)
        .def("audit_context", &DrecDMCHTSProxy::audit_context)
        .def("pht_analyze", &DrecDMCHTSProxy::pht_analyze)
        .def("pht_prepare", &DrecDMCHTSProxy::pht_prepare)
        .def("pht_prior", &DrecDMCHTSProxy::pht_prior)
        .def("pht_symbols", &DrecDMCHTSProxy::pht_symbols)
        .def("pht_conditions", &DrecDMCHTSProxy::pht_conditions)
        .def("pht_masks", &DrecDMCHTSProxy::pht_masks)
        .def("pht_group", &DrecDMCHTSProxy::pht_group)
        .def("pht_render", &DrecDMCHTSProxy::pht_render,
             py::arg("groups"), py::arg("qp"), py::arg("display"), py::arg("reset"),
             py::arg("stage") = 4, py::arg("total_layers") = 4)
        .def("pht_display", &DrecDMCHTSProxy::pht_display)
        .def("pht_load_reference", &DrecDMCHTSProxy::pht_load_reference);

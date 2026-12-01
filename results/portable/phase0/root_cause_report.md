# 浮点基线异构复现

批次 `pps-2026-12-01` 使用 `car-turn` 的 32 帧原生 1920×1080 Train 片段、QP 32 和冻结检查点。H100 PCIe 与 RTX A6000 分别编码，再让两台主机从各自进程读取同一个 PCU 资产。每个对照同时核对 `units.bin` 和 `hello.bin` 的 SHA256。完整码流、硬件环境和逐单元回执均可查阅。[矩阵](cross_gpu_matrix.csv) · [原生码流](../compatibility/representative_bitstreams) · [基线清单](baseline_manifest.json)

| 浮点码流 | H100 本机 | A6000 本机 | H100 → A6000 | A6000 → H100 |
|---|---:|---:|---|---|
| Official Native LD | 32/32 | 32/32 | 32/32，首帧 RGB 有分歧 | 32/32，首帧 RGB 有分歧 |
| Official Native HT-S | 32/32 | 32/32 | 32/32，首帧 RGB 有分歧 | 32/32，首帧 RGB 有分歧 |
| PHT-LD | 32/32 | 32/32 | 1/32，第一 P 单元 rANS 错误 | 1/32，第一 P 单元 rANS 错误 |
| PHT-HT-S | 32/32 | 32/32 | 1/32，第一 P 单元 rANS 错误 | 1/32，第一 P 单元 rANS 错误 |

同一码流的 I 帧 Hyperprior 整数、第一次转置卷积输出，以及随后的 `conv1x1_bias_wsilu` 输入、权重、偏置均逐位一致。首个观测到分歧的算子是 `DMCIHyperDecoderProxy` 第一个上采样块里的融合 `1×1 Conv + WSiLU`。该输出共 261,120 个 FP16 元素，105,318 个不同。首个差异坐标为 `[0, 0, 0, 0]`，最大绝对误差为 `0.005859375`。逐算子捕获关闭 CUDA Graph，独立的默认 Graph 解码复现了同一 I 帧摘要分歧和 PHT rANS 错误。[逐算子数据](first_divergent_operator.json) · [回执](receipts)

| 方向 | 粒度 | 第一 P 单元熵索引差异 | Keep mask 差异 |
|---|---|---:|---:|
| H100 → A6000 | LD | 22.2066% | 3.9380% |
| H100 → A6000 | HT-S | 21.9094% | 2.1455% |
| A6000 → H100 | LD | 22.2277% | 3.8963% |
| A6000 → H100 | HT-S | 21.9230% | 2.1051% |

PHT 第一 P 单元的 Hyperprior 整数及对应 Z CDF 一致。初始化时，I/P 的 Gaussian Y CDF 各有 4/2,432 个表项相差 1。该差异早于 GPU 算子，来自原运行时在每台主机重新生成表的路径。随后观测到的 I 帧 GPU 算子、重建与参考分歧进入第一 P 单元的熵上下文。融合卷积与 WSiLU 各子步骤的误差贡献仍待分离，Official Native 也缺少对所有跨卡符号的独立核对。[数值分歧](numerical_divergence.csv) · [熵上下文](entropy_context_comparison.json)

控制实验在目标 GPU 上固定使用对应来源 GPU 的 Gaussian Y CDF，原码流和全部检查点保持一致。LD 和 HT-S 的两个互换方向仍然在第一 P 单元触发同一错误。规范 CDF 需要冻结，预测链中的算子仍需要独立的确定性实现。[同表控制](cdf_control)

闭环确定性需要覆盖 I 帧 Hyperprior、逐组主潜变量熵上下文、I 帧参考合成，以及 P 帧参考适配、时序先验、尺度、均值、熵索引、掩码、分组与参考合成。只消费已提交参考且不反馈到预测链的显示重建、颜色转换与感知增强适合保留浮点。规范链版本、CDF 和合法前缀仍需端到端验证。

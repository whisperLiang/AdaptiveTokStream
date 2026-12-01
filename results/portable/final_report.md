# Portable Progressive Streaming 校准验收

**工程 PARTIAL_PASS。科研 BLOCKED。** 浮点基线的异构解码门禁为 FAIL。已完成真实 H100/A6000 双向复现、首个分歧算子定位、共享解码工作进程、单算子定点等价验证、原生前缀测量，以及四个训练集原子／渐进显示对照。完整确定性参考和熵依赖闭环、Matched Native、P2/P3 及 P4/N1 的正式比较仍未完成。[机器裁决](final_verdict.json) · [冻结门槛](../../configs/experiments/portable.yaml) · [复现命令](reproduction_commands.md)

## 异构硬件和确定性

- **首处数值分歧。** 初始化时，Gaussian Y CDF 的 4/2,432 个整数表项各差 1。冻结为发送端同表后，PHT 双向仍在第一 P 单元报 rANS 错误。第一个捕获到分歧的 GPU 算子是 I 帧 Hyperprior 解码器第一个融合 1×1 Conv + WSiLU。输入、权重和偏置相同，105,318 / 261,120 个输出不同，最大绝对差 0.005859375。I 帧参考差异传入 P 的熵索引和 Keep mask。[根因报告](phase0/root_cause_report.md) · [逐算子证据](phase0/first_divergent_operator.json)
- **Official Native。** LD 和 HT-S 在两个互换方向都返回 32/32 帧，但首帧 RGB 哈希分歧。该证据确认重建差异，Official Native 长链参考和逐符号兼容性仍待确认。PHT 的四个跨卡格均只解出 I 帧。[四向矩阵](phase0/cross_gpu_matrix.csv) · [互操作图](figures/phase0_compatibility.pdf)
- **整数化边界。** 需覆盖 I/P 参考合成、Hyperprior、参考特征提取、时序先验、均值和尺度、熵索引、掩码、CDF、符号与分组映射。仅用于当前显示且不回写参考链的计算可保留浮点。
- **定点实测。** 首个分歧算子的训练样本用定点乘积、整数累加和 WSiLU 查表，在 CPU、sm_90 和 sm_86 的 261,120 个输出上零差异。未融合的 FP32 关闭 TF32 后也在该单算子样本上取得同哈希。单算子结果没有覆盖完整编解码闭环。Portable Profile、固定 CDF 协议、整个 DREC 的率失真及性能损失仍待实测。[整数算子证据](compatibility/integer_ops.csv)

## 公平运行时与静态前缀

Native 和 PHT 共用 CUDA 初始化、Stream 管理、Host 输出转换和解码工作进程。两种浮点编解码路径继续使用各自的冻结检查点和原生扩展。A6000 的共享输出诊断排除每轮前两个单元并各运行三轮。LD 的工作进程输出／IPC 中位附加耗时为 Native 15.956 ms、PHT 15.959 ms，HT-S 为 123.501 ms、123.521 ms。两种粒度的附加耗时相差约 0.02%。完整解码时长仍有差异，且 H100 部分计时存在另一项训练的 GPU 竞争。阶段 1 的公共核心公平性门禁待 Matched Native 和独占 H100 复测。[分阶段配对数据](runtime/native_pht_paired.csv)

在 A6000 的 32 帧 Train 片段，PHT-LD 参考档为 183,586 B / 29.811 dB，Full 为 187,322 B / 29.839 dB。PHT-HT-S 参考档为 112,795 B / 26.944 dB，Full 为 155,032 B / 28.000 dB。所有点使用实际序列化前缀。逐帧相邻前缀 PSNR 回退在 LD 为 27/217、HT-S 为 28/465。完整整数表示分段开销及第二可增强前缀的等 PSNR 开销缺少同整数 Native 对照。[前缀曲线](static_rd/curves.csv) · [单调性](static_rd/monotonicity.csv) · [率失真图](figures/calibration_prefixes.pdf)

## 渐进机制、动态收益与统计裁决

本批次 M1 诊断在 H100 上使用原生 1080p Train 片段，LD 和 HT-S 分别覆盖稳定、突降恢复两条绝对时间轨迹。每个配对使用同一次编码、同一发送历史、相同双向应用层字节和参考事件。原子回放仅在该单元的完整显示版本已可用时显示，否则保持上一帧。两臂逐帧评分，四个配对额外挽救 0 帧，主 QoE 和冻结敏感度权重的差值均为 0。H100 GPU 竞争和较高的显示截止违约率限制该结果的解释范围。[M1 配对原始数据](mechanism/atomic_vs_progressive.csv)

QoE 用归档的 40 个 Train 观测冻结 PSNR、LPIPS-Alex 和 DISTS 的 P10–P90 仿射尺度。主分数保留尺度外的差异，Live 主权重以截止违约计入迟到或丢帧，敏感度分析分别核对惩罚权重的改变。统计程序在每个独立视频 × 网络轨迹内先聚合种子，随后对两维分别重采样。当前只有一个 Train 源视频，无法获得正式配对置信区间。[QoE 配置](manifests/qoe_calibration.json) · [数据划分](manifests/datasets.json)

编码后前缀调整的独立收益需要 P2/P3。参考优先调度的额外收益需要 P3/P4。系统净收益需要真实闭环的 P4/N1，以及同预算和同目标 QoE 的强 Native 对照。以上对照均未正式执行，无法判断 PHT 的稳定优势、Native 的稳定网络优势或 LD/HT-S 的统计显著性。现有证据覆盖浮点跨卡故障、共享输出路径以及单算子整数等价。动态传输的系统优效主张仍待验证。

## 汇总

| 验收项目 | LD | HT-S | 裁决 |
|---|---|---|---|
| 浮点 PHT 跨硬件 | 双向第一 P 单元 rANS 错误 | 双向第一 P 单元 rANS 错误 | FAIL |
| 完整 Portable 兼容性和长参考链 | 未实现完整 DREC | 未实现完整 DREC | BLOCKED |
| Portable BD-Rate 和实时性损失 | 缺少 Portable Native | 缺少 Portable Native | BLOCKED |
| H100 编码／直接解码／在线解码 FPS | 本批次无独占 Portable 证据 | 本批次无独占 Portable 证据 | BLOCKED |
| Full 分段开销、第二前缀等 PSNR 效率 | 无同整数对照 | 无同整数对照 | BLOCKED |
| 原生合法前缀 | A6000 实测 8 档 | A6000 实测 16 档 | 校准通过 |
| 参考提交和增量等价性 | H100 实测代表性 I/P | H100 实测代表性 I/P | 校准通过 |
| M1 额外显示帧、ΔQoE | 两个条件均 0、0 | 两个条件均 0、0 | 训练诊断未获收益 |
| P3−P2、P4−N1 和 95% CI | 未执行 | 未执行 | BLOCKED |
| 同硬字节预算／同目标 QoE | 未执行 | 未执行 | BLOCKED |
| 实体 TCP | Official Native 双向账本差 0 B，PHT 双向 rANS 失败 | Official Native 双向账本差 0 B，PHT 双向 rANS 失败 | Portable 验收 BLOCKED |

实体 TCP 使用稳定局域链路和应用层限速，Native 四次完整会话均返回 32 帧。PHT 的早期 rANS 拒绝使终态字节账本不可用。链路总字节、重传和系统级整形条件仍待 Portable 会话验证。[双端回执](socket/summary.csv)

172 个 CPU 测试通过。15 个真实模型用例逐项通过，其中 Ordered 首轮的一个 LD A3 L16 I 帧断言失败，单项复跑通过，原始基线的六个 Ordered 条件全部通过。Ruff 和 mypy 零错误，17/17 定向变异被检测。新鲜覆盖率的核心范围为 92.90%。仅合并与冻结基线逐字节一致文件的历史证据后，同口径核心覆盖率为 93.94%，最高 CRAP 为 9.95。两个覆盖口径的证据分别保留。[质量检查](quality/coverage_scope.json) · [首轮 CUDA 日志](quality/ordered.log)

历史 Test 像素读取 0，模型优化器更新 0。本批次正式 Validation 与 Independent Test 评估均为 0。独立最终 Test 缺少授权。交付批次的硬件、结果、回归检查、实现提交与失败日志见 [机器裁决](final_verdict.json) 和 [执行记录](work_log.md)。

# 原生 1080p 实验图表

| 图 | 内容 | 数据位置 |
| --- | --- | --- |
| [1](figure_01.pdf) | 统一系统架构 | [协议与参考契约](../../../docs/DOMAIN.md) |
| [2](figure_02.pdf) | Pooled PSNR、LPIPS、DISTS 相对实际应用码率 | [174 帧率失真表](../static_rd/curves.csv) |
| [3](figure_03.pdf) | 各原生档的累计真实码流与 PSNR | [174 帧率失真表](../static_rd/curves.csv) |
| [4](figure_04.pdf) | 固定官方参考与连续闭环参考对照 | [固定与闭环](../static_rd/reference_history.csv) |
| [5](figure_05.pdf) | H100 编码、直接解码与串行总吞吐 | [H100 汇总](../runtime/summary.csv) |
| [6](figure_06.pdf) | 稳定链路的播放延迟扫描与 PSNR QoE | [动态回放](../dynamic/summary.csv) |
| [7](figure_07.pdf) | 同一 Live 事件时间轴的带宽、QP 与选档 | [复现命令](../reproduction_commands.md) |
| [8](figure_08.pdf) | 稳定与带宽突变下的实际显示、截止违约和卡顿或冻结 | [正式回放计划](../manifests/formal_dynamic_plan.json) 与 [动态回放](../dynamic/summary.csv) |
| [9](figure_09.pdf) | VOD 与 Live 的调度消融 | [消融汇总](../ablation/summary.csv) |
| [10](figure_10.pdf) | 独立进程或独立设备 TCP 应用字节及其构成 | [真实 Socket 账本](../socket/summary.csv) |
| [11](figure_11.pdf) | 采集、计算、传输与显示延迟分布 | [复现命令](../reproduction_commands.md) |
| [12](figure_12.pdf) | Train `car-turn` 真 1080p 首帧和接收端重建局部放大 | [源视频清单](../manifests/calibration.json) |

图 2 的完整档随原生 QP 变化，AdapTok 曲线沿合法 Token 前缀变化。图 3 同时展示表示能力，短于预测后端参考档的前缀需要另行交付参考。图 5 的 Native 采用共享内存结果，虚线位于 30 FPS。图 7 与图 11 使用同一真实编解码事件回放，网络服务和传播根据该轨迹计算，各阶段可能重叠。图 8 保留正式批次的启动顺序，稳定 Live 轨迹包含首场景的 CUDA 图捕获。两种 AdapTok 的 Live 曲线重合，所有 PHT 与 Native 在 VOD 的违约和卡顿子图中重合于零。图 9 的 Live 数据取独立 Train 预热对照。所有画质数据来自实际重建。见 [绘图脚本](../../../scripts/plot_unified.py) 与 [PDF 字号、对齐及碰撞验证](qa_summary.json)。

# AdaptiveTokStream 原生 1080p 重构与实验

## 交付版本

| 项目 | 记录 |
| --- | --- |
| 目标分支 | `refactor/unified-progressive-streaming` |
| 基线 | `4ba56750e6209da1db800d4cbe11974828c9247e` |
| 生产实现 | `53d4e687ed5e68710454681edd4773a3a741924a` |
| 最终代码与实测数据 | `b1d7e97bad3d5397722f3e18b7e2d3308d3b3e69` |
| 工作树核对 | 上述版本的 `git status --porcelain` 为空，固定子模块版本一致。 |
| CP-AdapTok main | `a1c1997c2117321d26ffbedcbe2d433d560904df` |
| CP-AdapTok Ordered | `73946752f8f8b6fe2c93a9954faa7140c1e3c458` |
| 原版 AdapTok / DCVC / Swift | `a72076cf6474f930a181aa78971de70d65289b49` / `cbdae87a5445114cdc7f48816da63ea80bdeac40` / `622d125e0af04a45622312361a91ee79849d47c6` |
| 生产源码变更 | `src/` 共 28 个文件，新增 4,645 行，删除 2,566 行。见[文件级变更](manifests/implementation.json)。 |

旧 `codec.py`、Token 专用协议和专用播放路径由不可变 PCU、合法累计字节边界、通用接收缓冲与逐帧播放状态机接替。VOD 读取预编码资产。Live 按采集时间逐单元选择 QP 并沿真实参考链编码。两个执行模式和两种传输方式共用 `StreamSender`、`ProgressiveReceiver`、`Playback` 和应用字节账本。代码、协议和术语见 [README](../../README.md) 与 [领域文档](../../docs/DOMAIN.md)。

实验交付包含 278 个 174 帧历史率失真聚合点、22 组 H100 计时、64 组正式动态回放、44 组修后消融、18 场双端 TCP 字节核对和 12 张图。保留早期和控制批次后，动态与消融原表分别有 204 与 152 行。[完成清单](manifests/formal_dynamic_completion.json) [完整性审计](manifests/integrity_audit.json) [图表索引](figures/README.md)

模型及度量权重的完整 SHA256 按配置保存。AdapTok 官方权重 revision 为 `c514b22615a140c06f4c9792e93cbef9e5c79f32`，模型 SHA256 为 `be5432949a87dee253c86f7ccb87bb5370b435ed180f8cda546b09d6a63c8cdd`。A3、A4 和 Native 分别记录官方 I 权重及对应 LD 或 HT-S 权重。H100 编译和 ABI、扩展文件及其哈希记录在 `phase0/`。见 [权重清单](manifests/weights.json) 与 [上游审计](../../docs/UPSTREAM_AUDIT.md)。

CP-AdapTok main 的已提交验收记录包括 `cows`、`goat`、`parkour`。三个内容 ID 都在本轮 Test 封存清单，已核对上游记录哈希。原样本重跑标记 `BLOCKED`，本轮独立复测使用 Train `car-turn` 的前 17 帧并保留原生分辨率。见 [上游验收凭证](phase0/adaptok_saved_acceptance.json)。

## 工程裁决

| 门禁 | 结果 |
| --- | --- |
| 三个渐进后端 | `PASS`。官方 AdapTok-S128 / S96 与 Ordered PHT-LD / PHT-HT-S 均通过统一 API 发出纯字节码流并独立重建 1920×1080。 |
| Native 官方对照 | `PASS`。LD 与 HT-S 的 SPS/I/P NAL 及与官方接收端输出逐像素一致。独立工作进程隔离 CUDA TensorPool，跨角色共享内存传递输出。 |
| AdapTok 官方模型和 17 帧尾窗 | `PASS`。全 2048 Token 布局、135 / 220 Tiles、7 个预算、Token ID、Mask、PTS、幅面及官方 ID 查表后原生 Mask 解码逐位一致。 |
| AdapTok 原始浮点前向 | `PARTIAL_PASS`。原版 `encode_eval()` 的 straight-through 表达式 `z + (q-z)` 带来确定性 FP32 舍入。上游重复输出差为 0，查表前量化舍入最大差为 `2.98e-8`。A6000 两个窗口、全部七档的最大归一化 RGB 差分别为 S128 `2.83e-5` 和 S96 `3.19e-5`，严格逐位门禁对这条前向路径仍有差异。 |
| 严格字节前缀、一次编码及一次接收 / 增量接收 | `PASS`。已测配置的实际序列化边界均逐字节匹配，只有收到连续合法范围后才解码。 |
| PHT 参考同步 | `PASS`。六个 A3/A4 层数组合对照 Ordered 真实 rANS 码流。动态 QP、参考前缀提交、增强后的参考漂移、非法依赖及 I 帧恢复均有实测。全部实测参考漂移为 0。 |
| 原生隔离和数据封存 | `PASS`。构建时核验固定源码、扩展来源与模型哈希。接收进程源像素、发送端 Token 和参考 Tensor 读取均为 0，优化器更新和封存 Test 像素读取均为 0。 |
| 紧凑反馈 | `PASS`。同一份旧 96 帧控制日志由实际序列化从 43,580 B 降至 1,997 B，降低 95.42%。 |

指定基线在 A6000 用齐全的旧素材与实际模型复跑，101 项全过。重构版通过 159 项 CPU 测试与 13 项实际 CUDA 测试。CUDA 项包含 AdapTok 2 项、Ordered 环境 9 项及 Native 环境 2 项，其中包含实际模型 Socket 和独立 RGB/PTS 检查。S128/S96 等价测试由独立解释器执行，PHT 与 Native 分别使用 dual 与 official 扩展。代表性 PCU 保留完整首两个编码单元、HELLO、UNIT 元信息和 SHA256，供独立检查。见 [模型等价记录](contracts/)、[T01–T30](quality/test_groups.csv) 与 [真实码流](static_rd/representative/)。

Ruff 与启用 `check_untyped_defs` 的 mypy 均为 0 个错误。合并实际模型与 CLI 执行后的核心语句覆盖率为 93.88%（2,239 / 2,385），整个 `src/` 为 93.88%。按 413 个生产函数审计，最大圈复杂度 9，最大 CRAP 9.951。jscpd 的 80-token 阈值记录 0 处重复。关键协议、参考、播放与调度的 16 个定向变异全部检出。见 [覆盖范围](quality/coverage_scope.json)、[CRAP 函数明细](quality/crap_audit.json) 与 [变异记录](quality/targeted_mutations.json)。

同机 TCP 早期存档在播放循环中同步压缩 FFV1。改用 RGB24/NUT 后，32 帧真实 1080p 样本的本地写入 P50 从 13.41 ms 降到 5.42 ms，RGB 与 PTS 逐项一致。对应 32 帧文件大小为 43.58 MB 和 199.07 MB。该大小只用于本地存档。见 [存档性能记录](engineering/socket_archive_cost.json)。

## 比较口径

Train Calibration 使用 `car-turn`、`surf`、`train`、`mallard-fly` 各 32 帧。历史回归使用 `blackswan`、`car-roundabout`、`dog` 的相同 174 帧。冻结长队列分别使用 `soapbox` 99 帧与 `dance-twirl` 90 帧。全部为原生 1920×1080，采用冻结清单声明的 30 FPS 与对应 PTS。历史队列已被既有研究观察。见 [Train](manifests/calibration.json)、[历史](manifests/validation.json) 与 [冻结队列](manifests/long.json)。

率失真表保留每档实际码流和容器字节，应用层率含 UNIT 与 DATA 开销，按列名将一次性的 HELLO 排除。正式稳定闭环档位保留合法参考层。短于参考前缀的档只进入单元表示与单调性检查。动态表同时保留按时条件画质与完整显示时间轴画质。Live 首帧无像素时显示黑帧，此后保持最近已显示帧。VOD 单独统计卡顿和截止时间，源帧从始至终保留在画质分母。各种采集、执行、传输和播放时钟的作用域见 [复现命令](reproduction_commands.md)。

## A · 原生率失真

下表以各方法共同观测码率区间的几何中点作对照。差值为候选减锚点。PSNR 越高越好，LPIPS-Alex 与 DISTS 越低越好。每行的码率点从该配对真实应用字节范围内插值得到。见 [等码率质量](static_rd/equal_bytes_quality.csv) 与 [等质量码率和 BD-Rate](static_rd/equal_quality_rates.csv)。

| 锚点 → 候选 | 码率 Mbit/s | Δ PSNR dB | Δ LPIPS | Δ DISTS |
| --- | ---: | ---: | ---: | ---: |
| S128 → PHT-LD A3 L8 | 1.994 | +7.653 | +0.0639 | +0.0712 |
| S128 → PHT-HT-S A3 L16 | 1.584 | +5.402 | +0.1090 | +0.0791 |
| S96 → PHT-LD A3 L8 | 2.405 | +8.360 | +0.0397 | +0.0650 |
| S96 → PHT-HT-S A3 L16 | 1.624 | +5.850 | +0.0931 | +0.0791 |
| PHT-LD A3 L8 → A4 L8 | 2.515 | −0.163 | −0.0943 | −0.0469 |
| PHT-HT-S A3 L8 → A4 L8 | 1.626 | −0.096 | −0.1183 | −0.0417 |

十组配置均在同一 174 帧上完成，率失真表有 278 个按配置、QP 和前缀聚合的历史点。历史样本的像素指标支持两种 PHT A3。感知指标支持两种 AdapTok。在共同应用码率处，两种 PHT A4 都把 LPIPS 降到低于 S128 与 S96，AdapTok 的 DISTS 仍较低。该结论限定在历史共同队列及观测重叠区间。BD-Rate 对不足四个独立非支配点或没有重叠质量区间的组合标记 `N/A`。固定官方参考与连续参考闭环的实测对照保存所有档。单调性表记录单帧阶段倒退次数和最大幅度。见 [分视频 RD](static_rd/curves_by_clip.csv)、[参考历史](static_rd/reference_history.csv) 与 [单调性](static_rd/monotonicity_by_clip.csv)。

历史队列保存 47,676 条真实逐帧质量记录，可重算 834 个分视频率失真点。记录按配置、源视频、QP、档位和编码单元索引。见 [原始逐帧表](static_rd/historical_frames.csv.gz)。

以 Native 家族为锚点时，PHT A3 的等码率 PSNR 变化为 LD −0.098 dB，HT-S −1.111 dB。重叠质量区间上，A4 的 LPIPS BD-Rate 分别为 −54.08% 和 −64.96%，PSNR BD-Rate 分别为 +14.65% 和 +20.22%。见 [等质量码率和 BD-Rate](static_rd/equal_quality_rates.csv)。

在 `blackswan` 的固定参考对照中，LD 第 5 档使用固定官方参考时为 1.635 Mbit/s、31.665 dB，改用连续参考闭环时为 1.248 Mbit/s、30.950 dB。HT-S 第 8 档对应 0.886 Mbit/s、27.606 dB 与 0.892 Mbit/s、27.453 dB。参考来源会改变单元字节及重建值，两个条件各自保留。见 [参考历史](static_rd/reference_history.csv)。

174 帧各 QP 的逐帧相邻档位中，LD A3 L8 的 PSNR、LPIPS、DISTS 倒退率分别为 13.16%、28.91%、35.05%。HT-S A3 L16 对应 9.42%、20.45%、23.35%。S128 三项各有 1,044 个对照，记录 0 次倒退。S96 的 DISTS 倒退 3 次，PSNR 和 LPIPS 各记录 0 次。见 [单调性原表](static_rd/monotonicity_by_clip.csv)。

## B · H100 编解码性能

同一张 H100 PCIe 使用 `soapbox` 原生 99 帧，重复 3 次。十组配置的直接与逐档计时，加上两份优化后的 Native 工作者计时，共 22 组。完整时间轴每方法均含 297 帧。稳态统一剔除每轮开头两个原生编码单元，各后端原生单元长度决定剩余有效帧数。FPS 分母包含实际分块、序列化或 rANS、解码与对应同步。`runtime/summary.csv` 同时报告整段和稳态的 FPS、冷加载、稳态 P50/P95/P99，以及进程内分配峰值与独立解码工作进程的 PyTorch 分配峰值。见 [性能汇总](runtime/summary.csv)。

| 配置 | 直接 Encoder FPS | 直接 Decoder FPS | 直接 Serial FPS | 逐档累计 Decoder FPS |
| --- | ---: | ---: | ---: | ---: |
| PHT-LD A3 L8 | 136.77 | 97.37 | 56.88 | 46.34 |
| PHT-HT-S A3 L16 | 105.68 | 222.99 | 71.70 | 30.00 |
| AdapTok-S128 | 2.75 | 2.78 | 1.38 | 0.91 |
| AdapTok-S96 | 1.70 | 1.70 | 0.85 | 0.56 |
| Native LD 共享内存 | 114.63 | 40.58 | 29.97 | 单档 |
| Native HT-S 共享内存 | 103.26 | 44.79 | 31.24 | 单档 |

PHT 两个默认配置的直接编码和直接解码稳定通过各 30 FPS 的门槛。按同一份数据、同一预热规则对照 Ordered 公共接口，LD 和 HT-S 的适配路径解码额外开销分别为 0.166% 和 0.677%。AdapTok 的 CPU 13-bit 打包在 135 Tile、138,240 个真实 ID 的单层对照中输出相同 224,640 B，中位耗时由 3,752.39 ms 降至 2.33 ms。完整路径仍受 FP32 模型推理与分块限制。见 [LD 同配置计时](runtime/paired-pht_ld/paired.json)、[HT-S 同配置计时](runtime/paired-pht_hts/paired.json) 与 [Token 打包](engineering/token_packing.json)。

Native LD 的稳态解码由早期像素经 Pipe 的 19.31 FPS 提升到共享内存的 40.58 FPS。HT-S 从 11.86 FPS 到 44.79 FPS。两组共享内存测量累计走过 Pipe 的元数据和码流分别为 1.82 MB 和 1.30 MB，各有 7.39 GB RGB 浮点结果经共享内存输出。独立设备 Socket 的接收端各自拥有模型。见 [Native LD](runtime/native-ld/shared/runtime.json) 与 [Native HT-S](runtime/native-hts/shared/runtime.json)。

## C · 动态 VOD 与 Live

回放使用同一绝对网络时间轴、40 ms RTT 和 3.0 Mbit/s 初始估计。Ordered 的四条确定性轨迹保留原始速率拐点，随机轨迹使用种子 272026、272027、272028。Swift 从原始数据文件加载。正式八组配置 × 两条轨迹 × 两部冻结长视频 × 两种模式共 64 个条件，Live 预算 500 ms，VOD 预算 1,000 ms。另有 `soapbox` 的轨迹与延迟扫描，包含 100、250、500、1,000、2,000 ms。见 [计划](manifests/formal_dynamic_plan.json)、[完成清单](manifests/formal_dynamic_completion.json)、[Trace 哈希](manifests/trace_hashes.json) 与 [速率标定](manifests/calibration_bandwidths.csv)。

LD、HT-S 与 AdapTok 的典型采集等待依次为 0、233.33、500 ms。播放使用每帧的独立来源时间。VOD 在线阶段复用固定 QP 的真实参考链，预编码和离线 RD 成本单列。Live 的 PHT 与 Native 在线沿真实参考链编码。较早的 Native Live 轨迹使用进程间像素 Pipe，判读 Native 主对照优先使用共享内存版正式回放。各批次按 `replay_set` 独立配对。见 [实际回放](dynamic/summary.csv) 与 [逐帧画质](dynamic/display_by_frame.csv.gz)。

QoE 的画质分量由 Train 的十分位范围归一化并截断到 [0,1]。感知 QoE 对 LPIPS 和 DISTS 的归一化分数等权取平均。两类指标统一扣除截止违约率、丢帧率、每秒 0.2 的 VOD 卡顿、每单位 0.05 的归一化画质波动和每秒 0.05 的中位播放延迟。配对单位是视频 × Trace，随机种子先在同一视频和轨迹内聚合。有限视频数时保留点估计和原始结果。见 [校准尺度](manifests/qoe_calibration.json) 与 [配对汇总](dynamic/paired_summary.csv)。

感知 QoE 的 Train-only 取样规则在首批正式原始回放完成之前写入计划，数值范围在首批回放之后于 02:09 落盘。最终评分统一使用该 Train 范围，感知尺度估计使用 40 个 Train 点和 0 个评价点。这部分的数值冻结时序为 `PARTIAL_PASS`。见 [取样计划](manifests/perceptual_calibration_plan.json) 与 [尺度来源](manifests/qoe_calibration_provenance.json)。

PSNR 采用最早冻结的 14 个 Train 率失真点，来自 S128 四条 Train 视频和 S96 的 `car-turn`。范围为 16.047–26.542 dB，闭环 PHT 或 Native 部分结果达到该范围上端。请同时阅读未截断的 PSNR 和感知原值。冷启动批次首场景包含 CUDA 图捕获。例如 LD 正式 `soapbox` 稳定 Live 的首个编码耗时约 565 ms，同批后续带宽突变场景约 22 ms。两条原始观察分别保留。控制实验只用 Train 样本预热并重置参考状态。见 [预热对照计划](manifests/warm_live_plan.json) 与 [PSNR 校准点](manifests/qoe_psnr_train_points.csv)。

`soapbox` 稳定 Live 延迟扫描的数据如下。PSNR 基于完整显示时间轴。500 ms 是该批次冷启动场景，其余四个预算处于后续场景。见 [动态原表](dynamic/summary.csv)。

| 预算 ms | PHT-LD PSNR / 丢帧率 | PHT-HT-S PSNR / 丢帧率 | AdapTok-S128 PSNR / 丢帧率 |
| ---: | ---: | ---: | ---: |
| 100 | 29.035 / 0% | 5.537 / 100% | 5.537 / 100% |
| 250 | 30.115 / 0% | 16.989 / 59.6% | 5.537 / 100% |
| 500（冷启动） | 5.537 / 100% | 10.451 / 31.3% | 5.537 / 100% |
| 1,000 | 30.153 / 0% | 29.740 / 0% | 5.537 / 100% |
| 2,000 | 30.150 / 0% | 29.238 / 0% | 5.537 / 100% |

早期匹配 VOD 的五个预算下，两个 PHT 配置在该片段均显示全部 99 帧，100 ms 预算分别有 0.027 s 和 0.053 s 卡顿。S128 在 2,000 ms 时显示全部 99 帧，累计卡顿 27.584 s。S96 的 1,000 ms 稳定 VOD 有 7.1% 丢帧及 49.511 s 卡顿。正式 AdapTok Live 的两种步长、两部视频及两条轨迹共 8 个观察，在 500 ms 下均无帧按时显示，完整时间轴显示预定义黑帧。见 [动态原表](dynamic/summary.csv)。

在 1,000 ms 的正式 VOD 中，S128 的四个视频 × Trace 观察平均为 20.191 dB、6.34% 丢帧及 27.624 秒累计卡顿。S96 分别为 20.500 dB、7.40% 及 47.466 秒。Train 同片段跨 GPU 预编码核对中，S128 有 2 / 552,960 个不同 ID，S96 有 2 / 901,120 个不同 ID。`dance-twirl` 两种步长的四个 VOD 场景均用独占 H100 重新预编码、回放和评分，原 A6000 预编码观察以 `a6000-vod` 保留。见 [受控重跑凭证](manifests/formal_adaptok_h100_vod_receipt.json) 与 [跨 GPU Token 对照](contracts/adaptok_cross_gpu_encoding.json)。

Train 预热的 `soapbox` Live 500 ms 对照中，PHT-LD 相对 Native LD 配对均值为 +0.956 dB、少 1.01 个百分点丢帧、多发送 15.4 kB。PHT-HT-S 相对 Native HT-S 为 +14.174 dB、少 75.25 个百分点丢帧、多发送 234.6 kB。共享进程间像素路径的实测成本是 HT-S 结果的一部分。Native HT-S 的单元解码中位耗时在两条轨迹均约 166 ms，其中共享输出和 IPC 约 147 ms。PHT-HT-S 对应单元解码中位耗时为 22–26 ms。同机独立 Socket 接收端 2 秒预算下的 Native HT-S 保留了完整 50 帧。见 [预热回放](dynamic/summary.csv) 与 [Native HT-S Socket](socket/native-hts/live/socket.json)。

正式 Native 配对使用两部视频 × 两条轨迹。差值为 PHT Joint-Adaptive 减 Native QP-Only。VOD 中两组都保持固定预编码 QP。LPIPS 越低越好。两部视频不计算视频簇置信区间。见 [正式配对数据](dynamic/paired_summary.csv)。

| 对照 | 模式 | Δ PSNR dB | Δ LPIPS | Δ 丢帧率（百分点） | Δ 前向 kB |
| --- | --- | ---: | ---: | ---: | ---: |
| LD | VOD 1,000 ms | −1.442 | +0.0470 | 0.00 | −170.0 |
| HT-S | VOD 1,000 ms | −0.248 | +0.0179 | 0.00 | −36.4 |
| LD | Live 500 ms | +4.317 | +0.1137 | −2.58 | −78.9 |
| HT-S | Live 500 ms | +8.069 | −0.2601 | −72.78 | +282.2 |

补充的 A4 对照也使用两部视频 × 两条轨迹。下表为 A4 减默认 A3，LD 固定 L8，HT-S 同时从 A3 L16 改到 A4 L8。两组 A4 的 LPIPS 和 DISTS 均有改善，平均 PSNR 轻微下降。[正式配对数据](dynamic/paired_summary.csv)

| 对照 | 模式 | Δ PSNR dB | Δ LPIPS | Δ DISTS | Δ 丢帧率（百分点） | Δ 前向 kB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LD L8 | VOD | −0.011 | −0.0989 | −0.0434 | 0.00 | +25.7 |
| HT-S A3 L16 → A4 L8 | VOD | −0.152 | −0.1151 | −0.0382 | 0.00 | +0.7 |
| LD L8 | Live | −0.091 | −0.0402 | −0.0191 | 0.00 | +26.4 |
| HT-S A3 L16 → A4 L8 | Live | −0.378 | −0.0619 | −0.0104 | +2.22 | −68.5 |

## D · 调度消融

消融使用同一条物理编码、显示和计量路径。VOD 支持预编码前缀、内容 RD、MPC 与受限 Oracle，在线 QP 项适用于 Live。Live 内容质量预测基于冻结先验。受限 Oracle 使用预编码资产真实 RD、未来链路服务和有限候选搜索。LD 的 VOD 初次验证在两条轨迹上各覆盖六种可用策略，显示质量均为 30.8012 dB。阶段耗时、字节、违约、丢帧、卡顿和延迟逐项记录。见 [原始消融](ablation/summary.csv) 与 [成对差值](ablation/paired_summary.csv)。

HT-S 的早期 MPC 和 Oracle 记录各有 34 帧丢帧和 136 秒累计 VOD 卡顿，原因是调度窗口仍锚定在已发送完的旧单元，范围内无可发送选项时过早发出 EOS。用三单元 VOD 测试复现并修正为从首个可发送单元开始。真实 HT-S 复跑的两个轨迹、六种策略均达到 29.389 dB，零丢帧、零卡顿。早期记录在 `ablation-final` 批次，修后记录在 `ablation-beam-fixed` 批次。见 [消融复跑计划](manifests/ablation_beam_fixed_plan.json)。

修复后完成 44 个消融观察。用 Train 预热的 Live 对照以 `soapbox` 的两条轨迹取配对均值。S3 相对 QP-Only 在 LD 高 0.096 dB、多发送 11.7 kB，在 HT-S 低 1.197 dB、多发送 129.1 kB。MPC 相对 S3 在 LD 提升 0.092 dB，增加 6.7 kB 和约 6.05 ms 前缀调度 CPU 时间，在 HT-S 显示质量持平。VOD 内容策略保持相同显示画质，LD 和 HT-S 分别增加 9.1 kB 和 3.2 kB。受限 Oracle 的 VOD 显示画质持平。正式默认策略保留 S3。见 [消融配对记录](ablation/paired_summary.csv)。

## E · 实体 TCP

- E1 收发端为独立进程，使用真实 PCU 和本地 TCP，接收端保存完整原生 1080p 显示时间轴。同机实验使用应用层速率节奏。PHT-LD 在同一 50 帧、同一前向字节数上复测存档优化，VOD 截止违约从 42 帧降到 0，Live 丢帧从 42 帧降到 0。两种 AdapTok 在 2 秒固定预算各有 50 帧 Live 丢帧和 1 帧 VOD 丢帧，S128 和 S96 的 VOD 截止违约分别为 4 帧和 5 帧。见 [双端统计](socket/summary.csv) 与 [早期 FFV1 记录](socket/initial_ffv1/)。
- E2 在独立网络命名空间的 `lo` 上使用 `tc/netem` 做 15 ms 延迟、1 ms 抖动与 12 Mbit/s 链路整形。PHT-LD 的真实 P 帧分段完成档位 1、5、8，在关键参考缺失时拒绝了依赖帧，随后独立 I 帧换代恢复。第一次整形为 66 包、0 个队列丢包。5% 配置复跑记录 74 包、5 个队列丢包和内核 4 次 TCP 段重传，前向 74,764 B、反向 616 B 双端一致，旧增强的 535 B 单独计入。HT-S 的 4 秒 VOD 另测 6 个队列丢包和 5 次 TCP 段重传。S128 的 15 秒 VOD 固定 Stage 5，另测 7 个队列丢包和 1 次增量重传。两组均显示 32 帧且零丢帧。应用字节、队列字节与重传使用各自账本。见 [LD 恢复事件](socket/e2/retransmission/recovery.json)、[HT-S 整形](socket/e2/hts-a3-l16/) 与 [S128 整形](socket/e2/s128/)。
- E3 由 H100 主机发出 AdapTok-S128 的 Stage 5 真实码流，A6000 主机独立重建 `road` 96 帧。前向 676,526 B、反向 647 B，双端字节差为 0。显示质量 23.8634 dB / LPIPS 0.11636 / DISTS 0.04380。25 秒播放预算下有一次 VOD 截止时间违约和 0.504 秒卡顿，最终保留 96 帧。两端各自使用 HELLO 后的单调时钟。见 [跨主机记录](socket/e3/cross_host.json)。
- Ordered 的异构 GPU 参考链兼容性为 `FAIL`。A6000 已加载固定源码、权重和独立编译的 `sm_86` 扩展。两种后端收到与 H100 源文件 SHA256 一致的资产后均成功解出 I 帧，第一 P 单元报 `invalid or truncated PHT rANS record`。直接文件解码复现同一错误。两种 GPU 的 I 帧参考哈希已有差异，第一 P 单元的熵索引差异率为 LD 22.21%、HT-S 21.91%。使用 A6000 预编码并由 A6000 解码时，H100 主机可通过 TCP 传送同一份资产。LD 完整显示 32 帧，前向 192,011 B、反向 1,576 B。HT-S 完整显示 32 帧，前向 156,740 B、反向 728 B。见 [熵上下文核对](socket/e3/heterogeneous/predictive_context_comparison.json)、[LD 跨主机](socket/e3/sm86/ld-a3-l8/cross_host.json) 与 [HT-S 跨主机](socket/e3/sm86/hts-a3-l16/cross_host.json)。

## 科研裁决

| 问题 | 状态 | 实测结论 |
| --- | --- | --- |
| 同实际码率的 PHT 与 AdapTok | `PARTIAL_PASS` | 历史重叠码率上，PHT A3 的 PSNR 更高，AdapTok 的 LPIPS 与 DISTS 更低。A4 将 LPIPS 降至低于两组 AdapTok。 |
| A3 与 A4 的取舍 | `PASS` | 两个 A4 的 LPIPS 与 DISTS 均优于同层数 A3，PSNR 各有小幅下降。结论适用于 174 帧历史回归。 |
| PHT 与 Native Dynamic-QP | `PARTIAL_PASS` | Live 的整体显示指标对 PHT 有局部正结果，VOD 在两组配对中节约字节并降低 PSNR。HT-S Live 量化了共享像素与 IPC 的实际代价。 |
| 联合 QP 和前缀 | `PARTIAL_PASS` | LD 相对 QP-Only 小幅增益，HT-S 在相同对照下下降。 |
| 内容感知的独立收益 | `FAIL` | VOD 两条轨迹的实际显示画质持平，内容策略额外发送字节。 |
| Deadline-MPC 优于 Joint-Adaptive | `FAIL` | 修正调度窗口后，VOD 全部持平。预热 Live 的 LD 有小幅收益和额外成本，HT-S 持平。 |
| LD 与 HT-S 各自的延迟区间 | `PARTIAL_PASS` | LD 在 100–250 ms 实测区间优势明显。1,000 ms 及以上两者可保持完整显示，HT-S 的稳态直接解码吞吐更高。 |
| AdapTok 质量抵消等待成本 | `PARTIAL_PASS` | 等码率时可获得部分感知指标优势。正式任务的 Live 采集加推理超出 500 ms，VOD 仍有较高解码和卡顿成本。 |

工程与科研总裁决均为 `PARTIAL_PASS`。两部冻结评价视频只支持该队列上的配对点估计。详见 [机器裁决](final_verdict.json)、[十二张实验图](figures/README.md)、[执行记录](../../docs/WORK_LOG.md) 与 [完整复现命令](reproduction_commands.md)。

## 剩余限制与瓶颈

- 上游 `cows`、`goat`、`parkour` 原样本复跑为 `BLOCKED`。项目要求封存这批 Test 像素，验收保留上游记录和独立 Train 控制。[验收凭证](phase0/adaptok_saved_acceptance.json)
- AdapTok 原始浮点前向的逐位等价门禁为 `PARTIAL_PASS`。码流 ID 和独立 Mask 重建已通过原生路径验收，FP32 前向和 GPU 间量化边界有可重复差异。原生分块、推理和 500 ms 采集等待共同限制实时 Live。[舍入控制](phase0/adaptok-roundoff.log) [跨 GPU Token 对照](contracts/adaptok_cross_gpu_encoding.json)
- Ordered 的 H100 编码到 A6000 解码为 `FAIL`。双端 TCP 字节一致，异构 GPU 得到的 I 帧参考和 P 单元熵上下文不同。Native 在同机模拟中还受共享像素与 IPC 开销影响。[熵上下文对照](socket/e3/heterogeneous/predictive_context_comparison.json) [H100 计时](runtime/summary.csv)
- 感知 QoE 数值尺度在首批正式原始回放之后冻结。最终比较的尺度始终来自 Train，研究推论限于两部冻结视频。[尺度来源](manifests/qoe_calibration_provenance.json) [完整性审计](manifests/integrity_audit.json)

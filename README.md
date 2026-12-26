# Sumi

**Sumi: Elastic Real-Time Video Streaming with Progressive Neural Codecs**

Sumi 是原生 1080p 渐进式神经视频流传输框架。编码器为每单元生成一次不可变二进制码流（PCU），通过频带交错（Band-Interleaved）渐进分层将紧凑且空间完整的必传参考前缀与可选增强后缀解耦；调度器依据播放截止时间、实测网络反馈、在线后缀能量与链路抖动边界联合决策 `(QP, k_ref ∈ {1, 2, 4, 8})`，并以可取消的显示后缀充当应用受限期的零浪费带宽探测（Suffix-as-a-Probe）。事件模拟器、持久 TCP 和真实 Linux 内核非队头阻塞 UDP 共用发送状态、字节账本、参考提交与逐帧播放语义。

## 核心能力与架构

- **主方案 `Sumi`（`PHT-LD-BI` + 统一联合 RD 规划 + 可取消后缀探测）**：
  - **频带交错渐进编码（`PHT-LD-BI`）**：按 `BI_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)` 交错组织双棋盘格频带并训练因果 Band-0 空间先验（`artifacts/bi_s1s5_experiment/weights/pht_tok_ld_bi_v1`，`drec_spec_v1.json` 标记 `band_interleaved = 1`，INT16 DREC 零参考漂移），使前两档 `BI-S1+S2` 即可紧凑覆盖完整空间主频带。
  - **漏桶均摊与奇偶相位感知码控（`leaky_bucket_budget`）**：在干净低排队链路上按截止期约束窗口 `W = min(2.5τ, 0.5·slack)` 平滑均摊瞬时线缆余量，并针对 DCVC-UF 奇偶帧比特波动维护独立相位复杂度缩放，消除无拥塞时的 `QP=8` 误塌缩；一旦出现排队或丢包立即回退严格单帧排空。该机制同样公平应用于匹配单体基线 `Native`。
  - **统一 `(QP, k_ref)` 码率-失真联合规划（`unified_rd_planner`）**：在线跟踪逐帧相对后缀能量 `γ_t`，将强参考增强容量约束为抖动自适应持续预算 `g · max(0, τ - 2·rttvar)`，在同一 RD + 档位切换滞回目标下联合求解 `(QP, k_ref ∈ {1, 2, 4, 8})`，消除硬编码 `QP==63` 门槛与人工带宽比例阈值。
  - **可取消后缀探测（`suffix_probe`）**：当发送端处于干净、零排队的应用受限状态时，由拥塞控制授予 `probe_credit_bytes`，调度器以可随时取消的 `TIER_OPT` 显示后缀填充探测额度，且在必传在途字节账本中与 `TIER_BASE` 解耦，将探测字节直接转化为接收端画质增益并解锁上行速率爬坡。
  - **FP16 TensorCore 显示后缀解码（`pht_render_display`）**：渲染 `k > k_ref` 显示后缀时走独立 FP16 解码路径，保持 INT16 DREC 参考缓冲完全比特精确，同时将额外后缀解码耗时降至 <0.8 ms。
- **双内核传输栈**：
  - **持久 TCP（v2）**：支持可选 `streaming.compact_ld` 可逆紧凑封装（PHT-LD L8 P 帧每帧节省封装开销，需收发端版本一致）。
  - **内核非队头阻塞 UDP（`network.transport: udp`）**：基于真实 OS `AF_INET` / `SOCK_DGRAM` 套接字，MTU 安全分片（`MAX_CHUNK_BYTES = 1140`）、发送时单调 `wire_seq`、SACK/NACK/PTO、可选条件 XOR-FEC/UEP（`network.udp_fec`）、帧内/跨帧优先级调度与过期参考链取消（`abandon_unit()`）。
- **实时协同与重叠解码**：支持按需释放回报（`immediate_retire`）、主动独立帧追赶（`live_catch_up`）、拥塞顺延周期 I 帧（`defer_periodic_intra`）、编码后可选后缀取消（`cancel_post_encode_opt`）、单次重叠预解码（`overlap_pre_decode`）、自适应后缀准入（`adaptive_suffix`）、漏桶相位码控（`leaky_bucket_budget`）、统一联合 RD 规划（`unified_rd_planner`）与可取消后缀探测（`suffix_probe`）。
- **多模式调度**：内置 12 种策略（`fixed`、`qp_only`、`full_only`、`stage5_only`、`atomic_stage`、`prefix_only`、`no_deadline`、`joint`、`content`、`deadline_mpc`、`vod_waterfill`、`oracle`）；默认配置（[configs/default.yaml](configs/default.yaml)）保持 `vod` / `tcp` 与全部可选直播开关关闭。

## 后端与基线矩阵

| 后端 | 角色定位 | 原生编码单元 | 合法前缀 |
| --- | --- | --- | --- |
| `pht_ld`（PHT-Tok-LD） | 本文低延迟主后端（`Sumi`） | 1 帧 | I 帧 1 档，P 帧 8 或 16 档（BI 主方案动态 `k_ref ∈ {1, 2, 4, 8}`；顺序模式默认参考档 5 / 10） |
| `pht_hts`（PHT-Tok-HT-S） | 本文高吞吐后端 | 1 帧 I / 8 帧 P | I 帧 1 档，P-Chunk 8 或 16 档（默认参考档 4 / 8） |
| `native_ld` / `native_hts` | 内部匹配强基线（`Native` DCVC-UF） | 1 帧 I，P 为 1 / 8 帧 | 完整原生 NAL（支持默认 / `drec` / `matched-drec`） |
| `adaptok_budget`（S128 / S96） | 外部可变长度基线 | 16 帧独立窗口 | 每窗口按预算原子选定 7 档之一（`adaptok` 保留用于静态 7 档剖析） |

PHT-Tok 的每个合法截断点直接来自原生 rANS 码流。Native DCVC-UF 每单元发送完整 SPS/I/P 序列片段。原始 AdapTok 在 1920×1080 使用 135 个 S128 Tile 或 220 个 S96 Tile，作为外部可变预算基线在每个 16 帧窗口前原子选择单一预算。此外，`benchmarks/baselines/` 还集成了用于横向对比的外部与传统基线：H.264（WebRTC GCC 与 MAE-NSDI-26 风格）、H.265 zerolatency、GRACE（NSDI'24 WebRTC/UDP）、Swift（CABAC/official）与传统 ABR。

## 安装与资源

```bash
git submodule update --init --recursive
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/python -m sumi list-backends
.venv/bin/python -m sumi doctor
```

| 进程环境 | 固定依赖 | 推理配置 |
| --- | --- | --- |
| PHT-Tok | CP-AdapTok PHT-Tok `f9cc80823b3c0c9da8a69a07257e797f4158d618` | Python 3.12，PyTorch 2.9.1+cu130，统一 dual CUDA（含 BI 因果先验与 FP16 `pht_render_display`）与 rANS，FP16 / DREC INT16 |
| Native DCVC | CP-AdapTok main，DCVC `cbdae87a5445114cdc7f48816da63ea80bdeac40` | Python 3.12，PyTorch 2.9.1+cu130，official CUDA，FP16 |
| AdapTok（外部基线） | CP-AdapTok main `a1c1997c2117321d26ffbedcbe2d433d560904df` | Python 3.10，PyTorch 2.5.1+cu121，FP32 |

- **权重与校验**：AdapTok 外部基线环境可用 [主分支锁文件](third_party/CP-AdapTok-main/baselines/adaptok/requirements-lock.txt) 安装依赖，固定 Hugging Face revision `c514b22615a140c06f4c9792e93cbef9e5c79f32` 的 `config.json` 与 `model.safetensors` 可通过 [scripts/fetch_weights.py](scripts/fetch_weights.py) 下载。PHT-Tok 默认读取 `SUMI_PHT_TOK_WEIGHTS`（未设置时回退至 `artifacts/weights/PHT-Tok`），也可通过 `--checkpoint` 显式指定主方案权重 `artifacts/bi_s1s5_experiment/weights/pht_tok_ld_bi_v1`（或顺序对比权重 `artifacts/weights/pht_tok_ld_v3_dual`）。Native 使用官方 I、LD、HT-S 权重。权重身份由加载时计算的 SHA256 校验。
- **CUDA 扩展**：基础 PHT-Tok 与 Native 分别使用 [上游构建脚本](https://github.com/whisperLiang/CP-AdapTok/blob/PHT-Tok/native/build.sh) 的 `dual` 与 `official` 构建（`dual` 同时构建 rANS 扩展），需核对 CUTLASS `4370102f9dacab813282e1d67722fceb0b90a019`、CUDA 13.0 与 PyTorch C++11 ABI。运行主方案 `Sumi` 时，通过 [scripts/build_bi_ext.sh](scripts/build_bi_ext.sh) 增量构建支持 `band_interleaved` 因果空间先验与 FP16 `pht_render_display` 的 `dual` 扩展（输出至 `artifacts/bi_s1s5_experiment/pht_build/dual/site`），并将对应的 `site` 同时加入 `PYTHONPATH` 与 `SUMI_EXTENSION_DIR`。同一解释器进程仅选择一个上游后端环境。
- **常用环境变量**：`SUMI_EXTENSION_DIR`、`SUMI_CP_PHT_TOK`、`SUMI_PHT_TOK_WEIGHTS`、`SUMI_ADAPTOK_WEIGHTS`、`SUMI_OFFICIAL_WEIGHTS`、`SUMI_NATIVE_PYTHON`、`SUMI_ADAPTOK_PYTHON`。

## 编码、仿真与离线评测

```bash
export SUMI_PHT_TOK_WEIGHTS="$PWD/artifacts/bi_s1s5_experiment/weights/pht_tok_ld_bi_v1"
python -m sumi prepare-video --input video.mp4 --output artifacts/video
python -m sumi encode-video --prepared artifacts/video --output artifacts/adaptok_b4 \
  --backend adaptok_budget --variant s128 --checkpoint "$ADAPTOK_WEIGHTS" --qp 4
python -m sumi encode-video --prepared artifacts/video --output artifacts/ld \
  --backend pht_ld --variant drec --layers 8 --reference-stage 8 --checkpoint "$SUMI_PHT_TOK_WEIGHTS"
python -m sumi encode-video --prepared artifacts/video --output artifacts/hts \
  --backend pht_hts --variant fp16 --checkpoint "$PWD/artifacts/weights/PHT-Tok"
python -m sumi encode-video --prepared artifacts/video --output artifacts/native \
  --backend native_hts --checkpoint "$NATIVE_WEIGHTS"
```

`prepare-video` 保持原始尺寸与 PTS；真实视频可用 `--fps` 显式重设播放时间轴（原始 PTS 保存在元数据中），正式实验固定 1920×1080。

```bash
python -m sumi profile-codec --prepared artifacts/video --asset artifacts/ld \
  --backend pht_ld --variant drec --layers 8 --reference-stage 8 \
  --checkpoint "$SUMI_PHT_TOK_WEIGHTS" --output artifacts/rd
python -m sumi simulate --asset artifacts/ld --rd artifacts/rd/rd.json \
  --backend pht_ld --variant drec --layers 8 --reference-stage 8 \
  --checkpoint "$SUMI_PHT_TOK_WEIGHTS" --mode vod --policy joint \
  --trace configs/traces/drop_recovery.txt --save-video --output artifacts/vod
python -m sumi simulate --config configs/sumi.yaml --prepared artifacts/video \
  --prior artifacts/bi_s1s5_experiment/calibration/pht_ld_bi_kref8_l8/stage-prior.json \
  --save-video --output artifacts/live
python -m sumi benchmark --prepared artifacts/video --backend pht_ld \
  --variant drec --layers 8 --reference-stage 8 \
  --checkpoint "$SUMI_PHT_TOK_WEIGHTS" --repeats 3 --output artifacts/bench
python -m sumi evaluate --prepared artifacts/video \
  --reconstruction artifacts/vod/reconstruction.nut --log artifacts/vod/simulation.json \
  --output artifacts/evaluation
```

Live 动态 QP 与统一联合 `(QP, k_ref)` 规划需要覆盖候选 QP 与 `k_ref` 档位的校准表（`stage-prior.json`）。对支持 QP 的后端，`encode-video` 默认生成多 QP 对齐的 VOD 阶梯资产（`ladder.json`，可用 `--qp 32` 锁定单 QP）；VOD 模式下 `vod_waterfill` 等自适应策略按缓冲水位与吞吐跨 GOP 切换 QP，并在 GOP 内以合法前缀渐进增强（`simulate` 与持久 TCP 均支持）。

## 实时 TCP 与内核 UDP

预设配置文件：
- [configs/sumi.yaml](configs/sumi.yaml)：**主方案（`Sumi`）**——Live 内核非队头阻塞 UDP（无 XOR-FEC），`PHT-LD-BI`（`layers: 8, reference_stage: 8`），启用 `compact_ld`、`overlap_pre_decode`、`cancel_post_encode_opt`、`adaptive_suffix`、`leaky_bucket_budget`、`unified_rd_planner`、`suffix_probe` 与 `opportunistic_suffix`（无参数 Cantelli + P 帧链式几何 NACK 联合规划）。
- [configs/native_mae.yaml](configs/native_mae.yaml)：**顶会单体基线（`Native-MAE`）**——Live 内核非队头阻塞 UDP（无 XOR-FEC），`native_ld` Dense-QP（`8..63`），启用 USENIX NSDI '26 MAE 官方码控栈（`mae_rate_control: true`：100 ms 短窗 Trendline、`aggressive_state` 瞬时 VBV 收紧、10–20 包 RobustThroughput、WebRTC AIMD 与线缆/丢包开销预留）。
- [configs/native_risk_aware.yaml](configs/native_risk_aware.yaml)：**对称风险感知单体消融基线（`Native-RiskAware`）**——Live 内核非队头阻塞 UDP（无 XOR-FEC），`native_ld` Dense-QP（`8..63`），与 `Sumi` 共享完全相同的无参数 Cantelli + P 帧链式几何 NACK 效用函数（`risk_aware_qp: true`）。
- [configs/default.yaml](configs/default.yaml)：默认 VOD / TCP 基准配置（可选直播开关均关闭）。
- [configs/ld_p1.yaml](configs/ld_p1.yaml)：Live TCP，启用 `joint_reference` 与 `compact_ld`。
- [configs/ld_p2.yaml](configs/ld_p2.yaml)：Live TCP，在 P1 基础上启用 `selective_prefix_split` 与 `defer_periodic_intra`。

`run-receiver`、`run-sender` 与 `socket-demo` 会根据 `network.transport`（`tcp` 或 `udp`）自动路由至持久 TCP 或真实内核 UDP 运行时：

```bash
# 真实内核 UDP（主方案 Sumi，需准备对应权重、BI 扩展与 kref8 stage-prior.json）
python -m sumi socket-demo --config configs/sumi.yaml \
  --prepared artifacts/video \
  --prior artifacts/bi_s1s5_experiment/calibration/pht_ld_bi_kref8_l8/stage-prior.json \
  --output artifacts/udp_sumi_demo

# 持久 TCP（VOD 示例）
python -m sumi run-receiver --host 127.0.0.1 --port 8765 \
  --backend pht_ld --checkpoint "$PWD/artifacts/weights/PHT-Tok" --output artifacts/receiver
python -m sumi run-sender --host 127.0.0.1 --port 8765 \
  --asset artifacts/ld --mode vod --policy vod_waterfill --output artifacts/sender
python -m sumi socket-demo --asset artifacts/ld --backend pht_ld \
  --checkpoint "$PWD/artifacts/weights/PHT-Tok" --policy vod_waterfill --output artifacts/socket
```

`socket-demo` 校验双端应用字节并保存接收端无损 RGB24/NUT 视频。启用 `overlap_pre_decode`、`cancel_post_encode_opt`、`adaptive_suffix`、`unified_rd_planner` 与 `suffix_probe` 时需配合 `mode: live` 与 `policy: deadline_mpc`（详见 [src/sumi/config.py](src/sumi/config.py) 的配置约束）；启用 `compact_ld` 时需保证收发端均支持 `0x40` 紧凑 UNIT 索引。Native 在同一应用中运行双角色时使用独立解码进程并报告 IPC 开销。

## 实测概览（1080p@30fps，150 ms 播放截止期，内核 UDP，PyAV 统一评分）

在真实 Linux `veth` + `tc/netem` 内核 UDP 环境下，将主方案 `Sumi` 与匹配漏桶单体强基线 `Native` 进行严格区组随机化配对评测（100% `audit_zero_reads=True`，`pass3_rerenders=0`，归档于 `artifacts/bi_s1s5_experiment/rtc_eval_sumi/`）：

### 1. `stratified24` 分层综合评测（24 区组：N1–N8 真实带宽轨迹 + `exp5` 丢包）

| 方法 | QoE | VMAF | FPS | DMR | SR | P95 Age (ms) | 平均 QP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Sumi` | **+0.3240** | 77.19 | **25.63** | **14.56%** | 11.83% | 537.8 | **44.3** |
| `Native` | +0.3216 | **77.20** | 25.55 | 14.83% | **11.50%** | **504.2** | 43.2 |

在干净高余量分组（`N1/N2/N4`，9 区组）上，`Sumi` 相对 `Native` 取得 `+0.0135` QoE（胜率 `66.7%`，`+0.11` VMAF，DMR `-0.48 pp`，P95 Age `217.1 vs 230.7 ms`）；在高压波动分组（`N3/N5–N8`，11 区组）上，`Sumi` 领先 `+0.0113` QoE（`+0.26` VMAF，DMR `-0.73 pp`）。

### 2. 去重盲测集 `blind24_dedup`（24 条去重未见轨迹 × 未见 UVG 视频 `Jockey` / `Bosphorus` / `HoneyBee`）

| 方法 | QoE | VMAF | FPS | DMR | SR | P95 Age (ms) | 平均 QP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Sumi` | -0.0337 | 70.72 | **22.85** | **23.82%** | 21.07% | 430.6 | **39.5** |
| `Native` | **-0.0158** | **71.31** | 22.65 | 24.50% | **20.15%** | **404.2** | 38.8 |

在盲测干净高余量分组（`N1/N2/N4`，9 区组）上，`Sumi` 显著领先 `Native` **`+0.0420` QoE**（95% CI `[+0.0061, +0.0793]`，胜率 `66.7%`，`+0.65` VMAF，DMR `-1.44 pp`，P95 Age `161.5 vs 191.5 ms`）。汇总全部 48 区组（`stratified24` + `blind24_dedup`），干净链路（18 区组）上 `Sumi` 显著胜出 `Native` **`+0.0278` QoE**（95% CI `[+0.0075, +0.0506]`，`+0.38` VMAF，DMR `-0.96 pp`），全部 48 区组总体持平（`-0.0078`，95% CI `[-0.0404, +0.0247]`，DMR `-0.48 pp`，画质波动 `-0.084 dB`）。

### 3. 高余量 8 Mbps 场景（6 段 1080p 视频，15 ms RTT）

| 方法 | QoE | VMAF | FPS | DMR | SR | P95 Age (ms) | 提升/后缀帧占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Sumi` | +0.9038 | 92.40 | 29.10 | 3.00% | **0.00%** | **150.3** | 89.9% |
| `Native` | **+0.9156** | **92.99** | **29.17** | **2.78%** | **0.00%** | 161.1 | — |

## 复现与文档

- **`Sumi` 主方案构建、训练与评测**：
  - 增量构建 BI CUDA 扩展（因果 Band-0 空间先验 + FP16 `pht_render_display`）：`bash scripts/build_bi_ext.sh`
  - Band-Interleaved 权重训练与 DREC 校准：`python -m benchmarks.train_pht_ld_bi`
  - 56-QP 统一参考先验校准（`k_ref ∈ {1, 2, 4, 8}`）：`python -m benchmarks.calibrate_sumi_prior`
  - 离线 1080p DREC 码率-失真对比（BI vs Seq vs Native）：`python -m benchmarks.eval_bi_vs_seq_rd`
  - 内核 UDP 配对评测（`Sumi` vs `Native` / `Sumi-Seq`）：
    - `python -m benchmarks.run_bi_rtc_eval --panel stratified24`
    - `python -m benchmarks.run_bi_rtc_eval --panel blind24_dedup`
    - `python -m benchmarks.run_bi_rtc_eval --panel high_headroom_8mbps`
  - 六方法全队列同口径评测核对与补跑（复用经核验的外部基线归档，重新评测 `Sumi` / `Native` / `Sumi-Seq`）：`.venv/bin/python -m benchmarks.run_bi_matched_eval [--run]`（详见 [benchmarks/run_bi_matched_eval.py](benchmarks/run_bi_matched_eval.py)）
- **统一评测与历史基线入口**：
  - 统一套件：`python -m benchmarks <suite>`（涵盖 `motivation`、`cohort`、`paper-panel`、`paper-eval`、`matrix`、`replay`、`online-tcp`、`cross-host-tcp`、`ld-p0` / `ld-p1` / `ld-p2` / `ld-p3` 及其 `*-analysis`、`portable-gates`、`statistics` 等）
  - 顺序基线双参考训练与 DREC 校准：`python -m benchmarks.train_pht_ld_v3_dual`
  - 198 块全基线配对评测：`python -m benchmarks.run_rtc_v3_overlap_eval --splits main24 holdout24 exp5`
  - 1080p 官方 GRACE 对比：`python -m benchmarks.run_grace_1080p_comparison`
  - 单元测试：`pytest tests/ -m "not model"`（含 `Sumi` / `Native`、协议、UDP 非队头阻塞/可取消 RTC、调度器与外部基线等测试套件）
- **技术文档**：
  - [API、参考依赖与 TCP v2 / compact_ld 协议](docs/DOMAIN.md)
  - [LD P0：直播窗口、独立刷新与 Stage-5-Only 复测](docs/LD_P0.md)
  - [LD P1：参考档与显示档联合决策、紧凑封装及断连实验](docs/LD_P1.md)
  - [LD P2：收发协同优化、拥塞推迟周期 I 帧与选择性拆包](docs/LD_P2.md)
  - [LD P3：PHT-LD-v2 教师锚定蒸馏与内核非队头阻塞 UDP](docs/LD_P3.md)
  - [固定上游审计](docs/UPSTREAM_AUDIT.md)
  - [历史归档说明](results/README.md)

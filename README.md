# Sumi

**Sumi: Elastic Real-Time Video Streaming with Progressive Neural Codecs**

Sumi 是原生 1080p 渐进式神经视频流传输框架。编码器为每单元生成一次不可变二进制码流（PCU），通过频带交错（Band-Interleaved）渐进分层将紧凑且空间完整的必传参考前缀与可选增强后缀解耦；调度器依据播放截止时间、实测网络反馈与参考依赖动态联合决策 QP、参考提交档位（`k_ref ∈ {1, 2, 4, 8}`）与零机会成本后缀准入。事件模拟器、持久 TCP 和真实 Linux 内核非队头阻塞 UDP 共用发送状态、字节账本、参考提交与逐帧播放语义。

## 核心能力与架构

- **最新主方案 `Sumi-BI-DynRef`（`PHT-LD-BI` + 动态参考提升）**：
  - **频带交错渐进编码（`PHT-LD-BI`）**：按 `BI_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)` 交错组织双棋盘格频带并训练因果 Band-0 空间先验（`artifacts/bi_s1s5_experiment/weights/pht_tok_ld_bi_v1`，`drec_spec_v1.json` 标记 `band_interleaved = 1`，INT16 DREC 零参考漂移），使前两档 `BI-S1+S2`（原 S1+S5）即可紧凑覆盖完整空间主频带。
  - **动态参考提升与零机会成本后缀准入（`budget_aware_suffix`）**：在受限、丢包或存在排队的链路上锚定紧凑参考档 `k_ref = 2`（极端低码率保活 `k_ref = 1`），优先保证 QP 爬坡与低截止期违约率；在干净高余量链路上，仅当 QP 饱和至上限（`QP_max = 63`）且无发送队列积压时动态将提交参考档提升至 `k_ref ∈ {4, 8}`，并在 `k_ref = 4` 上对高边际 VMAF/kB 的显示后缀执行 RD 门控准入。
  - **FP16 TensorCore 显示后缀解码（`pht_render_display`）**：渲染 `k > k_ref` 显示后缀时走独立 FP16 解码路径，保持 INT16 DREC 参考缓冲完全比特精确，同时将额外后缀解码耗时从约 4.1 ms 降至 <0.8 ms。
- **多代渐进式权重兼容**：除主方案 `PHT-LD-BI` 外，同时兼容封板 PHT-Tok 权重、`PHT-LD-v2`（教师锚定去耦合 DPB 蒸馏）与 `PHT-LD-v3`（顺序 8 层 `k_ref ∈ {1, 5}` 双参考训练，`artifacts/weights/pht_tok_ld_v3_dual`）。`pht_ld` 与 `native_ld` 支持 Dense-QP（`8..63`），`pht_hts` 与 `native_hts` 使用 `QP ∈ {16, 32, 48, 63}`。
- **双内核传输栈**：
  - **持久 TCP（v2）**：支持可选 `streaming.compact_ld` 可逆紧凑封装（PHT-LD L8 P 帧每帧节省封装开销，需收发端版本一致）。
  - **内核非队头阻塞 UDP（`network.transport: udp`）**：基于真实 OS `AF_INET` / `SOCK_DGRAM` 套接字，MTU 安全分片（`MAX_CHUNK_BYTES = 1140`）、发送时单调 `wire_seq`、SACK/NACK/PTO、可选条件 XOR-FEC/UEP（`network.udp_fec`）、帧内/跨帧优先级调度与过期参考链取消（`abandon_unit()`）。
- **实时协同与重叠解码**：支持按需释放回报（`immediate_retire`）、主动独立帧追赶（`live_catch_up`）、拥塞顺延周期 I 帧（`defer_periodic_intra`）、编码后可选后缀取消（`cancel_post_encode_opt`）、单次重叠预解码（`overlap_pre_decode`）、自适应后参考后缀准入（`adaptive_suffix`）与零机会成本预算感知动态参考/后缀（`budget_aware_suffix`）。
- **多模式调度**：内置 12 种策略（`fixed`、`qp_only`、`full_only`、`stage5_only`、`atomic_stage`、`prefix_only`、`no_deadline`、`joint`、`content`、`deadline_mpc`、`vod_waterfill`、`oracle`）；默认配置（[configs/default.yaml](configs/default.yaml)）保持 `vod` / `tcp` 与全部可选直播开关关闭。

## 后端与基线矩阵

| 后端 | 角色定位 | 原生编码单元 | 合法前缀 |
| --- | --- | --- | --- |
| `pht_ld`（PHT-Tok-LD） | 本文低延迟主后端 | 1 帧 | I 帧 1 档，P 帧 8 或 16 档（BI 主方案动态 `k_ref ∈ {1, 2, 4, 8}`；顺序模式默认参考档 5 / 10） |
| `pht_hts`（PHT-Tok-HT-S） | 本文高吞吐后端 | 1 帧 I / 8 帧 P | I 帧 1 档，P-Chunk 8 或 16 档（默认参考档 4 / 8） |
| `native_ld` / `native_hts` | 内部匹配强基线（Native DCVC-UF） | 1 帧 I，P 为 1 / 8 帧 | 完整原生 NAL（支持默认 / `drec` / `matched-drec`） |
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

- **权重与校验**：AdapTok 外部基线环境可用 [主分支锁文件](third_party/CP-AdapTok-main/baselines/adaptok/requirements-lock.txt) 安装依赖，固定 Hugging Face revision `c514b22615a140c06f4c9792e93cbef9e5c79f32` 的 `config.json` 与 `model.safetensors` 可通过 [scripts/fetch_weights.py](scripts/fetch_weights.py) 下载。PHT-Tok 默认读取 `SUMI_PHT_TOK_WEIGHTS`（未设置时回退至 `artifacts/weights/PHT-Tok`），也可通过 `--checkpoint` 显式指定最新主方案权重 `artifacts/bi_s1s5_experiment/weights/pht_tok_ld_bi_v1`（或历史顺序权重 `artifacts/weights/pht_tok_ld_v3_dual`、`artifacts/weights/pht_tok_ld_v2_joint`）。Native 使用官方 I、LD、HT-S 权重。权重身份由加载时计算的 SHA256 校验。
- **CUDA 扩展**：基础 PHT-Tok 与 Native 分别使用 [上游构建脚本](https://github.com/whisperLiang/CP-AdapTok/blob/PHT-Tok/native/build.sh) 的 `dual` 与 `official` 构建（`dual` 同时构建 rANS 扩展），需核对 CUTLASS `4370102f9dacab813282e1d67722fceb0b90a019`、CUDA 13.0 与 PyTorch C++11 ABI。运行最新主方案 `Sumi-BI-DynRef` 时，通过 [scripts/build_bi_ext.sh](scripts/build_bi_ext.sh) 增量构建支持 `band_interleaved` 因果空间先验与 FP16 `pht_render_display` 的 `dual` 扩展（输出至 `artifacts/bi_s1s5_experiment/pht_build/dual/site`），并将对应的 `site` 同时加入 `PYTHONPATH` 与 `SUMI_EXTENSION_DIR`。同一解释器进程仅选择一个上游后端环境。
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
python -m sumi simulate --config configs/sumi_bi_dynref.yaml --prepared artifacts/video \
  --prior artifacts/bi_s1s5_experiment/calibration/pht_ld_bi_kref8_l8/stage-prior.json \
  --save-video --output artifacts/live
python -m sumi benchmark --prepared artifacts/video --backend pht_ld \
  --variant drec --layers 8 --reference-stage 8 \
  --checkpoint "$SUMI_PHT_TOK_WEIGHTS" --repeats 3 --output artifacts/bench
python -m sumi evaluate --prepared artifacts/video \
  --reconstruction artifacts/vod/reconstruction.nut --log artifacts/vod/simulation.json \
  --output artifacts/evaluation
```

Live 动态 QP 与动态参考提升需要覆盖候选 QP 与 `k_ref` 档位的校准表（`stage-prior.json`）。对支持 QP 的后端，`encode-video` 默认生成多 QP 对齐的 VOD 阶梯资产（`ladder.json`，可用 `--qp 32` 锁定单 QP）；VOD 模式下 `vod_waterfill` 等自适应策略按缓冲水位与吞吐跨 GOP 切换 QP，并在 GOP 内以合法前缀渐进增强（`simulate` 与持久 TCP 均支持）。

## 实时 TCP 与内核 UDP

预设配置文件：
- [configs/sumi_bi_dynref.yaml](configs/sumi_bi_dynref.yaml)：**最新主方案（`Sumi-BI-DynRef`）**——Live 内核非队头阻塞 UDP + XOR-FEC/UEP，`PHT-LD-BI`（`layers: 8, reference_stage: 8`），启用动态参考提升（`k_ref ∈ {1, 2, 4, 8}`）、`compact_ld`、`overlap_pre_decode`、`cancel_post_encode_opt`、`adaptive_suffix` 与 `budget_aware_suffix`。
- [configs/default.yaml](configs/default.yaml)：默认 VOD / TCP 基准配置（可选直播开关均关闭）。
- [configs/ld_p1.yaml](configs/ld_p1.yaml)：Live TCP，启用 `joint_reference` 与 `compact_ld`。
- [configs/ld_p2.yaml](configs/ld_p2.yaml)：Live TCP，在 P1 基础上启用 `selective_prefix_split` 与 `defer_periodic_intra`。
- [configs/ld_p3_udp.yaml](configs/ld_p3_udp.yaml)：Live 内核非队头阻塞 UDP + XOR-FEC/UEP（历史 `PHT-LD-v2` 配置）。

`run-receiver`、`run-sender` 与 `socket-demo` 会根据 `network.transport`（`tcp` 或 `udp`）自动路由至持久 TCP 或真实内核 UDP 运行时：

```bash
# 真实内核 UDP（最新主方案 Sumi-BI-DynRef，需准备对应权重、BI 扩展与 kref8 stage-prior.json）
python -m sumi socket-demo --config configs/sumi_bi_dynref.yaml \
  --prepared artifacts/video \
  --prior artifacts/bi_s1s5_experiment/calibration/pht_ld_bi_kref8_l8/stage-prior.json \
  --output artifacts/udp_bi_dynref_demo

# 持久 TCP（VOD 示例）
python -m sumi run-receiver --host 127.0.0.1 --port 8765 \
  --backend pht_ld --checkpoint "$PWD/artifacts/weights/PHT-Tok" --output artifacts/receiver
python -m sumi run-sender --host 127.0.0.1 --port 8765 \
  --asset artifacts/ld --mode vod --policy vod_waterfill --output artifacts/sender
python -m sumi socket-demo --asset artifacts/ld --backend pht_ld \
  --checkpoint "$PWD/artifacts/weights/PHT-Tok" --policy vod_waterfill --output artifacts/socket
```

`socket-demo` 校验双端应用字节并保存接收端无损 RGB24/NUT 视频。启用 `overlap_pre_decode`、`cancel_post_encode_opt`、`adaptive_suffix` 与 `budget_aware_suffix` 时需配合 `mode: live` 与 `policy: deadline_mpc`（且 `budget_aware_suffix` 需同时启用 `adaptive_suffix`，详见 [src/sumi/config.py](src/sumi/config.py) 的配置约束）；启用 `compact_ld` 时需保证收发端均支持 `0x40` 紧凑 UNIT 索引。Native 在同一应用中运行双角色时使用独立解码进程并报告 IPC 开销。

## 实测概览（1080p@30fps，150 ms 播放截止期，内核 UDP）

### 主方案 `Sumi-BI-DynRef` 配对实测

在真实 Linux `veth` + `tc/netem` 内核 UDP 环境下，将最新主方案 `Sumi-BI-DynRef`（`PHT_bi_dynref`）与顺序基线 `Sumi-Seq (r=5)`（`PHT_v3_k5_AdaptiveSuffix`）及匹配单体神经基线 `Native+`（`Native_Dynamic_QP_Plus`）进行严格配对评测：

#### 1. `stratified24` 分层综合评测（24 区组：N1–N8 真实带宽轨迹 + `exp5` 丢包）

| 方法 | QoE | VMAF | FPS | DMR | SR | P95 Age (ms) | 平均 QP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Sumi-BI-DynRef`（`PHT_bi_dynref`） | **+0.3142** | **75.76** | **25.71** | **14.29%** | **11.25%** | **423.9** | **40.65** |
| `Sumi-Seq (r=5)`（`PHT_v3_k5_AdaptiveSuffix`） | +0.2793 | 75.05 | 25.48 | 15.07% | 11.90% | 430.0 | 39.35 |
| `Native+`（`Native_Dynamic_QP_Plus`） | +0.2503 | 74.24 | 25.15 | 16.17% | 11.35% | 610.8 | 39.08 |

相比 `Native+`，`Sumi-BI-DynRef` 提升 `+0.0639` QoE（95% CI `[+0.0105, +0.1336]`，`+1.53` VMAF，DMR `-1.88 pp`）；相比 `Sumi-Seq (r=5)` 提升 `+0.0349` QoE（`+0.72` VMAF，DMR `-0.78 pp`），其中在高压波动场景（`N3/N5–N8`）分别领先 `Sumi-Seq (r=5)` `+0.0840` QoE（95% CI `[+0.0065, +0.1819]`，`+1.65` VMAF）与 `Native+` `+0.1281` QoE（95% CI `[+0.0196, +0.2654]`，`+2.79` VMAF）。

#### 2. `blind24` 零泄漏盲测（24 未见轨迹 × 3 未见 1080p 视频：Jockey / Bosphorus / HoneyBee）

| 方法 | QoE | VMAF | FPS | DMR | SR | P95 Age (ms) | 平均 QP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Sumi-BI-DynRef`（`PHT_bi_dynref`） | **+0.0002** | **69.64** | **22.88** | **23.74%** | **17.93%** | **351.8** | **33.18** |
| `Sumi-Seq (r=5)`（`PHT_v3_k5_AdaptiveSuffix`） | -0.0593 | 69.06 | 22.41 | 25.29% | 19.62% | 398.5 | 32.01 |
| `Native+`（`Native_Dynamic_QP_Plus`） | -0.0724 | 68.68 | 21.94 | 26.86% | 19.03% | 363.3 | 30.63 |

在完全未见的轨迹与视频上，`Sumi-BI-DynRef` 相比 `Native+` 提升 `+0.0725` QoE（95% CI `[+0.0143, +0.1242]`，胜率 `75.0%`，`+0.96` VMAF，DMR `-3.12 pp`），相比 `Sumi-Seq (r=5)` 提升 `+0.0594` QoE（胜率 `75.0%`，`+0.58` VMAF，DMR `-1.56 pp`）；在干净高余量分组（`N1/N2/N4`）相对两者分别提升 `+0.0505` 与 `+0.0635` QoE（胜率均 `88.9%`）。

#### 3. 高余量 8 Mbps 场景（6 段 1080p 视频，15 ms RTT）

| 方法 | QoE | VMAF | FPS | DMR | SR | 提升/后缀帧占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Sumi-BI-DynRef`（`PHT_bi_dynref`） | **+0.8757** | **90.64** | **29.12** | **2.94%** | **0.00%** | 43.4% |
| `Sumi-Seq (r=5)`（`PHT_v3_k5_AdaptiveSuffix`） | +0.8591 | 90.00 | 29.05 | 3.17% | 0.00% | 71.0% |

在高余量链路上，`Sumi-BI-DynRef` 在 6/6 视频上 100% 胜出 `Sumi-Seq (r=5)`（`+0.0166` QoE，95% CI `[+0.0092, +0.0241]`，`+0.64` VMAF）。

### 7 方法全基线横向对照（216 配对区组，72 条真实轨迹 × 3 段视频）

下表保留完整 7 方法横向面板（`main24` + `holdout24` + 零泄漏 `blind24`），用于对比顺序基线 `Sumi-Seq (r=5)` 与传统/外部神经视频传输系统：

| 方法 | QoE | VMAF | FPS | DMR | SR | P95 Age (ms) | 前缀到就绪均值 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PHT_v3_k5_AdaptiveSuffix`（`Sumi-Seq`） | **-0.0879** | **67.93** | 22.70 | 24.32% | 20.56% | **770.4** | **19.49** |
| `Native_Dynamic_QP_Plus` | -0.1079 | 67.64 | 22.35 | 25.51% | 20.23% | 828.1 | 19.76 |
| `PHT_v3_k5_Atomic`（Wait-5） | -0.1334 | 67.26 | 22.15 | 26.15% | 20.88% | 823.3 | 22.49 |
| `PHT_v3_FullOnly` | -0.2957 | 64.31 | 20.80 | 30.68% | 24.33% | 835.7 | — |
| `H264_MAE_Style` | -0.3168 | 45.20 | **23.93** | **20.22%** | **19.70%** | 838.7 | — |
| `H264_WebRTC_GCC` | -0.6299 | 46.15 | 20.35 | 32.15% | 29.67% | 1200.5 | — |
| `GRACE_WebRTC` | -2.3727 | 14.96 | 5.11 | 82.97% | 67.56% | 1155.8 | — |

## 复现与文档

- **`Sumi-BI-DynRef` 主方案构建、训练与评测**：
  - 增量构建 BI CUDA 扩展（因果 Band-0 空间先验 + FP16 `pht_render_display`）：`bash scripts/build_bi_ext.sh`
  - Band-Interleaved 权重训练与 DREC 校准：`python -m benchmarks.train_pht_ld_bi`
  - 56-QP 动态参考先验校准（`k_ref ∈ {1, 2, 4, 8}`）：`python -m benchmarks.calibrate_bi_dynref_prior`
  - 离线 1080p DREC 码率-失真对比（BI vs Seq vs Native）：`python -m benchmarks.eval_bi_vs_seq_rd`
  - 实时内核 UDP 配对评测：`python -m benchmarks.run_bi_rtc_eval --panel stratified24` 与 `--panel blind24`
- **统一评测与历史基线入口**：
  - 统一套件：`python -m benchmarks <suite>`（涵盖 `motivation`、`cohort`、`paper-panel`、`paper-eval`、`matrix`、`replay`、`online-tcp`、`cross-host-tcp`、`ld-p0` / `ld-p1` / `ld-p2` / `ld-p3` 及其 `*-analysis`、`portable-gates`、`statistics` 等）
  - 顺序基线双参考训练与 DREC 校准：`python -m benchmarks.train_pht_ld_v3_dual`
  - 198 块全基线配对评测：`python -m benchmarks.run_rtc_v3_overlap_eval --splits main24 holdout24 exp5`
  - 零泄漏盲测（24 未见轨迹 × 3 未见视频）：`python -m benchmarks.run_rtc_v3_blind_eval`
  - 1080p 官方 GRACE 对比：`python -m benchmarks.run_grace_1080p_comparison`
  - 单元测试：`pytest tests/ -m "not model"`（含 `Sumi-BI-DynRef`、协议、UDP 非队头阻塞/可取消 RTC、调度器与外部基线等 53 个测试文件）
- **技术文档**：
  - [API、参考依赖与 TCP v2 / compact_ld 协议](docs/DOMAIN.md)
  - [LD P0：直播窗口、独立刷新与 Stage-5-Only 复测](docs/LD_P0.md)
  - [LD P1：参考档与显示档联合决策、紧凑封装及断连实验](docs/LD_P1.md)
  - [LD P2：收发协同优化、拥塞推迟周期 I 帧与选择性拆包](docs/LD_P2.md)
  - [LD P3：PHT-LD-v2 教师锚定蒸馏与内核非队头阻塞 UDP](docs/LD_P3.md)
  - [固定上游审计](docs/UPSTREAM_AUDIT.md)
  - [历史归档说明](results/README.md)

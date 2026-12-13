# LD-P3：底层渐进编码优化（PHT-LD-v2）与无队头阻塞内核 UDP 传输

本轮在 [LD P2](LD_P2.md) 之上并行推进两项底层优化：**教师锚定去耦合 DPB L8 渐进编解码蒸馏（`PHT-LD-v2`）**与**真实 Linux 内核非队头阻塞 UDP 传输层**。默认配置（[default.yaml](../configs/default.yaml)）与 `NetworkConfig`（`transport: "tcp"`、`udp_fec: false`）保持 100% 向后兼容；启用 P3 UDP + `PHT-LD-v2` 的示例配置见 [ld_p3_udp.yaml](../configs/ld_p3_udp.yaml)。

## 一、核心实现

### 1. 底层渐进编码：`PHT-LD-v2`（[train_pht_ld_v2.py](../benchmarks/train_pht_ld_v2.py)、[eval_pht_ld_v2_rd.py](../benchmarks/eval_pht_ld_v2_rd.py)）
- **严格零重叠训练语料**：仅读取已审计的纯训练清单 `artifacts/scale_data/scale_manifest.json`（520 条 1080p 序列，48,143 帧，`overlap_count == 0`），不接触任何 12 段测试视频或校准视频。
- **教师锚定去耦合 DPB 蒸馏配方（`TeacherAnchoredL8Config`）**：
  - 冻结编码器、超先验、熵模型与量化缩放表，避免联合微调触发码率-失真尺度失衡；
  - 闭环级联解码时执行 `set_ref_feature(feat_ref.detach())` 并移除速率项，彻底根除反向传播穿过 DPB 引起的时序特征衰减与码率作弊；
  - 以冻结原生全通道特征为教师，联合优化 Stage 1（`w_s1=0.25`）、中段随机层（`w_mid=0.15`）、Stage 5 参考层（`w_ref=0.45`）与 Stage 8 全层（`w_full=0.15`）的教师归一化相对 Y/RGB 失真、Y 空间梯度保真（`w_grad_y=0.08`）以及参考/全层特征对齐（`beta_feat_ref=6.0, beta_feat_full=6.0`）。
- **独立 DREC 定点校准与先验冻结**：训练产物连同独立生成的 `drec_spec_v1.json` 与 `provenance_ld.json` 存放于 `artifacts/weights/pht_tok_ld_v2_joint/`；校准集专属的阶段先验冻结于 `artifacts/dynamic_streaming_eval/calibration/pht_ld_v2_l8/stage-prior.json`。

### 2. 真实 Linux 内核非队头阻塞 UDP 传输层（[udp_transport.py](../src/adaptivetokstream/udp_transport.py)、[udp_runtime.py](../src/adaptivetokstream/udp_runtime.py)）
- **配置与入口（[config.py](../src/adaptivetokstream/config.py)、[socket_runtime.py](../src/adaptivetokstream/socket_runtime.py)）**：`NetworkConfig` 新增 `transport: Literal["tcp", "udp"] = "tcp"` 与 `udp_fec: bool = False`；`run_sender`、`run_receiver` 与 `socket_demo` 自动按 `transport` 路由至真实 OS `AF_INET, SOCK_DGRAM` 运行时。
- **核心协议机制**：
  - QUIC RFC 9000 风格发送时单调 `wire_seq`（在 `pop_next()` 分配），消除高优先级抢占引发的伪乱序丢包；
  - 严格 `cum_ack_seq` + 64 位后向 SACK 位图 + 动态抗抖动选择性 NACK / PTO（重传包绕过 CWND 封锁防死锁）+ RFC 9002 单次回复与 `ack_delay` 扣除 RTT 估计；
  - 帧内 Stage-1 优先、跨帧有序的非 HOL 调度堆 `(band, unit_id, priority, seq, order)`，配合 `CATCH_UP_INTRA` 触发时的 `abandon_unit()` 物理清空过期参考链；
  - 公平条件 XOR-FEC / UEP：仅当 `loss_ewma >= 0.025` 且跨度分片 `>= 3` 时发射无编号（`seq=0`）XOR 校验包（ATS 对 Stage-1 基础层启用 `k=4` UEP，Native/Stage-5 对整帧启用 `k=6` FEC），支持丢 1 包 0-RTT 恢复并抑制 NACK；
  - 接收端截止期感知的缺口跳过交付，以及 [kernel_tcp_emulator.py](../benchmarks/kernel_tcp_emulator.py) 中新增的 `/proc/net/udp` 套接字检测，确保 UDP 与 TCP 接受完全等价的 Linux `netns` + `tc/netem` 整形与断连注入。

## 二、复现命令

```bash
export ATS_EXTENSION_DIR="$HOME/CP-AdapTok/.build/pht-tok/dual/site"
export PYTHONPATH="$PWD/src:$PWD/artifacts/env/native:$ATS_EXTENSION_DIR:$PWD"
export ATS_CP_PHT_TOK="$PWD/third_party/CP-AdapTok-pht-tok"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
py="$HOME/CP-AdapTok/.venv-native/bin/python"

# 1. 单元测试与代码检查
"$py" -m pytest tests/ -m "not model" -q
"$py" -m ruff check src/adaptivetokstream/config.py \
  src/adaptivetokstream/udp_transport.py \
  src/adaptivetokstream/udp_runtime.py \
  src/adaptivetokstream/socket_runtime.py \
  benchmarks/kernel_tcp_emulator.py \
  benchmarks/train_pht_ld_v2.py \
  benchmarks/eval_pht_ld_v2_rd.py \
  benchmarks/run_ld_p3.py \
  benchmarks/analyze_ld_p3.py \
  benchmarks/__main__.py \
  tests/streaming/test_udp_non_hol.py \
  tests/test_ld_p3_analysis.py

# 2. 训练并 DREC 校准 PHT-LD-v2（H100 ~22 分钟）
flock /tmp/cp-adaptok-h100.lock "$py" -u benchmarks/train_pht_ld_v2.py \
  --steps 1000 --seed 202612 \
  --out-dir "$PWD/artifacts/weights/pht_tok_ld_v2_joint"

# 3. 12 视频离线 E1 RD 评测 + 校准集 stage-prior.json 冻结（H100 ~37 分钟）
flock /tmp/cp-adaptok-h100.lock "$py" -u benchmarks/eval_pht_ld_v2_rd.py \
  --ckpt "$PWD/artifacts/weights/pht_tok_ld_v2_joint" \
  --out-dir "$PWD/artifacts/dynamic_streaming_eval/analysis/ld_p3" \
  --prior-out "$PWD/artifacts/dynamic_streaming_eval/calibration/pht_ld_v2_l8/stage-prior.json"

# 4. 快速冒烟（24 场实机 TCP vs UDP）
out_smoke="$PWD/artifacts/dynamic_streaming_eval/analysis/ld_p3/smoke"
flock /tmp/cp-adaptok-h100.lock "$py" -u -m benchmarks ld-p3 --smoke --out "$out_smoke" --seed 272026
"$py" -u -m benchmarks ld-p3-analysis "$out_smoke"

# 5. 完整 180 场 Codec × Transport 配对区组评测（5 场景 × 6 轮 × 6 方法 = 54,000 帧，H100 ~35 分钟）
out="$PWD/artifacts/dynamic_streaming_eval/analysis/ld_p3/panel"
flock /tmp/cp-adaptok-h100.lock "$py" -u -m benchmarks ld-p3 --out "$out" --repeats 6 --seed 272026
"$py" -u -m benchmarks ld-p3-analysis "$out"
(cd "$out" && sha256sum --quiet -c checksums.sha256)

# 6. 生成离线 RD + 实机配对评测总览图
"$py" "$PWD/artifacts/dynamic_streaming_eval/analysis/ld_p3/plot_p3.py"
```

## 三、2026-12-13 H100 实机评测结果摘要

- **离线 12 视频 E1 RD（相对 `Native DCVC-LD`）**：`PHT-LD-v2 Stage 5` 将 PSNR BD-Rate 由 `+20.99%` 降至 **`+7.74%`**（12/12 视频全胜，差距缩减 63%），Stage 8 VMAF BD-Rate 由 `+12.37%` 改善至 **`+9.62%`**（10/12 胜），`QP=16` Stage 1 兜底前缀提升 **`+2.14 VMAF / +0.56 dB`**（12/12 胜）；因保留高频纹理带来小幅码率增加（`+3.5%` 至 `+6.4%`），Stage 5 VMAF BD-Rate 为 `+3.90%`（`v1` 为 `+2.16%`）。
- **180 场真实内核 TCP vs 非 HOL UDP 实机均值（VMAF / DMR，每格 `n = 6`）**：

| 场景 | `tcp_native` | `tcp_p2_v1` | `tcp_p2_v2` | `udp_native` | `udp_stage5_v2` | `udp_ats_v2` |
|---|---:|---:|---:|---:|---:|---:|
| `cliff150` (150 ms) | **83.77 / 2.56%** | 83.49 / 2.39% | 81.35 / 5.50% | 69.07 / 14.33% | 69.21 / 14.89% | 67.16 / 17.89% |
| `loss5_150` (5%, 150 ms) | **64.06 / 9.39%** | 62.31 / 10.00% | 60.87 / 14.00% | 54.73 / 26.56% | 53.25 / 28.33% | 53.43 / 27.56% |
| `loss10_200` (10%, 200 ms) | 48.73 / 34.11% | 41.35 / 43.28% | 47.80 / 34.67% | 59.59 / 16.94% | **60.37 / 15.44%** | 58.50 / 17.89% |
| `loss5_400` (5%, 400 ms) | 70.62 / 0.50% | 68.85 / 1.33% | 70.25 / 0.89% | **70.82 / 1.89%** | 70.51 / 2.61% | 68.37 / 5.94% |
| `bidir1000` (1 s 断连) | 61.59 / 15.72% | 58.96 / 17.94% | 60.77 / 15.89% | **68.92 / 11.17%** | 67.04 / 13.89% | 68.29 / 12.00% |

完整机制拆解、统计检验与消融分析见 `artifacts/dynamic_streaming_eval/analysis/ld_p3/REPORT.md`。

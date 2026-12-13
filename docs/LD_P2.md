# PHT-LD 直播的 P2 收发协同优化与实机验证

本轮建立在 [LD P1](LD_P1.md) 之上，默认配置（[default.yaml](../configs/default.yaml)）保持 P0 行为不变，两个新增 P2 策略开关默认关闭；示例配置 [ld_p2.yaml](../configs/ld_p2.yaml) 同时启用 P1 与 P2 开关。

## 一、核心改动

### 1. 公共直播传输与估计器修正（所有直播方法共用）
- **排队估计防自屏蔽（[streaming.py](../src/adaptivetokstream/streaming.py)）**：将 `observe_kernel_telemetry()` 中的抖动保护项上限设为 `min(rttvar_ms, 0.25 * max(min_rtt_ms, frame_ms))`，防止带宽骤降期间 `rttvar` 同步膨胀屏蔽排队延迟 `w_q`；对 `kernel_delivery_bps` 采用更快的下行跟踪（`0.5/0.5`），仅在严重排队（`w_q >= 1.0` 或 `w_b >= 1.0`）时维持 `0.25 s` 短期拥塞记忆，避免骤降中途因短暂停顿误反弹至陈旧的 `c_tcp`。
- **内核发送队列水位对齐（[socket_runtime.py](../src/adaptivetokstream/socket_runtime.py)）**：将 `TCP_NOTSENT_LOWAT` 由 `16,384 B` 对齐至 `KERNEL_QUEUE_LIMIT_BYTES = 24,576 B`，消除非阻塞写入与内核可写通知之间的阈值错配；同时暴露 `tcpi_flags` 中的 `delivery_rate_app_limited`。
- **接收端截止期驱动的子参考前缀延迟解码（[playback.py](../src/adaptivetokstream/playback.py)、[socket_runtime.py](../src/adaptivetokstream/socket_runtime.py)）**：直播增量解码模式下（`partial_prefix_lead_s = 0.035`），若仅到达低于 `reference_stage` 的局部前缀且距播放截止期仍大于 `35 ms`，接收端暂不耗费 GPU 解码，等待参考前缀到达以单次完成解码与 ACK；若至截止前 `35 ms` 仍未收齐参考前缀，则由事件循环准时唤醒解码 Stage 1 兜底，同时为后续到达的 Stage 5 形成增量流水线。

### 2. 两个可独立启停的 P2 开关（[config.py](../src/adaptivetokstream/config.py)）
- `streaming.defer_periodic_intra`（公共直播机制，适用于 `pht_ld` 与 `native_ld`）：在 [media.py](../src/adaptivetokstream/media.py) 中允许将软周期 I 帧最多顺延 1 秒（`round(fps)` 帧），永不推迟第 0 帧或断连刷新 I 帧。仅当链路存在真实拥塞或传输耗时占播放预算一半以上（`kernel_congestion_alpha >= 0.5` 或 `wire_wait > 0.5 * (due - now)`）**且**预测该 I 帧将超时（`finish > due`）时顺延；拥塞缓解后立即补发。
- `streaming.selective_prefix_split`（ATS 专属，要求 `pht_ld` L8 直播 `deadline_mpc`）：取消 16 KiB 的任意非解码边界切包，改按合法前缀边界封包；仅当 P 帧 `reference_stage > 1`、Stage 2..5 剩余字节 `>= 3,072 B`，且满足以下三条因果触发条件之一时在 Stage-1 边界切分 DATA：
  1. `deadline`：保守吞吐下预测余量 `<= 45 ms`；
  2. `congestion`：拥塞因子 `alpha >= 0.35` 且保守余量 `<= 90 ms`；
  3. `tight_large`：帧目标大小 `>= 10,240 B` 且剩余播放时间 `<= 165 ms`（防范突发带宽骤降）。

## 二、复现命令

```bash
export ATS_EXTENSION_DIR="$HOME/CP-AdapTok/.build/pht-tok/dual/site"
export PYTHONPATH="$PWD/src:$PWD/artifacts/env/native:$ATS_EXTENSION_DIR:$PWD"
export ATS_CP_PHT_TOK="$PWD/third_party/CP-AdapTok-pht-tok"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
py="$HOME/CP-AdapTok/.venv-native/bin/python"

# 1. 快速冒烟（cliff150 + cliff200，12 场）
out_smoke="$PWD/artifacts/dynamic_streaming_eval/analysis/ld_p2/smoke"
flock /tmp/cp-adaptok-h100.lock "$py" -u -m benchmarks ld-p2 --smoke --out "$out_smoke" --seed 261218
"$py" -u -m benchmarks ld-p2-analysis "$out_smoke"

# 2. 完整配对区组实机评测（5 场景 × 6 轮 + 骤降消融，共 144 场 / 43,200 帧）
out="$PWD/artifacts/dynamic_streaming_eval/analysis/ld_p2/panel"
flock /tmp/cp-adaptok-h100.lock "$py" -u -m benchmarks ld-p2 --out "$out" --repeats 6 --seed 261218
"$py" -u -m benchmarks ld-p2-analysis "$out"
(cd "$out" && sha256sum --quiet -c checksums.sha256)
```

## 三、2026-12-13 H100 实机评测结果（144 场 / 43,200 帧）

全部 5 个场景均在独立 Linux 网络命名空间与内核 TCP 上运行，主比较的四组方法（`p2`、`p1_defer`、`stage5`、`native`）开启完全一致的公共 P2 传输改进与 `defer_periodic_intra`；`cliff150` 与 `cliff200` 额外运行关闭 `defer_periodic_intra` 的 `p1` 与 `stage5_nodefer` 消融。单元格为 `VMAF / DMR`。

| 场景（n=6/法） | p1 (无推迟) | stage5_nodefer | p1_defer | stage5 | **p2 (ATS+选择分包)** | native |
|---|---:|---:|---:|---:|---:|---:|
| `cliff150` (150 ms) | 81.43 / 4.28% | 81.54 / 4.22% | 82.71 / 3.33% | 83.39 / 3.22% | **83.86 / 2.83%** | 83.41 / 3.50% |
| `cliff200` (200 ms) | 83.44 / 1.50% | 83.01 / 1.39% | 85.23 / 0.00% | 85.50 / 0.22% | **85.70 / 0.00%** | 85.94 / 0.33% |
| `competition_N3` (400 ms) | — | — | 74.89 / 0.00% | 75.02 / 0.00% | 74.97 / 0.00% | 74.96 / 0.00% |
| `loss5` (400 ms) | — | — | 69.43 / 0.22% | 69.32 / 0.56% | 68.01 / 2.50% | 70.09 / 1.22% |
| `bidir1000` (400 ms) | — | — | 58.91 / 17.83% | 58.82 / 17.94% | 57.20 / 20.11% | 58.45 / 19.89% |

关键统计结论：
- **周期 I 帧拥塞推迟达到 Holm 统计显著**：合并骤降场景（`cliff150 + cliff200`，`n=12`）上，`p1_defer` 相对 `p1` 为 **12 胜 0 负、+1.53 VMAF**（95% CI `[+1.03, +2.03]`，`p_holm = 0.0015`）；`stage5` 相对 `stage5_nodefer` 为 **12 胜 0 负、+2.17 VMAF**（95% CI `[+1.32, +3.05]`，`p_holm = 0.0015`）；`p2` 相对 `p1` 为 **10 胜 2 负、+2.34 VMAF**（`p_holm = 0.0034`）。
- **收发协同拆包大幅压缩开销并直接观测到两类渐进救帧**：`cliff150` 上 `p2` 的额外解码次数由 P1 无条件拆包的 `+163 次/场（+54.3%）` 降至 **`+1.67 次/场（+0.56%）`**（降幅 99.0%）；6 场共触发的 10 次额外 Stage-1 解码中，**4 帧直接以 Stage-1 前缀按时显示**（其中 3 帧的 Stage 5 严格晚于截止期到达），**6 帧通过增量流水线将 Stage 5 尾部解码压至 4.7–8.2 ms 并按时显示满参考档**。
- **ATS 独立画质优势尚未在全场景达到统计显著**：在合并骤降场景（`n=12`）上，`p2` 相对 `p1_defer`、`stage5`、`native` 的点估计均为正（`+0.81`、`+0.34`、`+0.11` VMAF，DMR `-0.25`、`-0.31`、`-0.50` pp），但 Holm 校正后 p 值分别为 `0.6665`、`1.0000`、`1.0000`；在全部 5 场景合并（`n=30`）上三项主对比均无统计显著差异（`p_holm = 0.5896`）。
- **已知权衡**：`jitter_guard` 上限修复了骤降场景的带宽幻觉，但使 `competition_N3` 低码流应用受限视频在 `iperf3` 常驻排队下保持保守估计（全组约 `75.0 VMAF`，低于 P1 的 `78–79 VMAF`，DMR 维持 `0.00%`）。完整诊断与逐帧证据见 `artifacts/dynamic_streaming_eval/analysis/ld_p2/REPORT.md`。

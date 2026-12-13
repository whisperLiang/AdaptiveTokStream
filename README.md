# AdaptiveTokStream

AdaptiveTokStream 是原生 1080p 渐进式视频传输框架。编码器生成真实二进制编码单元（PCU）。调度器按播放截止时间、可用带宽和参考依赖选择 QP 与可传输前缀。事件模拟与持久 TCP 共用发送状态、字节缓冲、参考提交和逐帧播放。

| 后端 | 角色定位 | 原生编码单元 | 合法前缀 |
| --- | --- | --- | --- |
| SF-AdapTok (`adaptive` / `uniform`) | 本文生成式后端 | 4 帧因果 Chunk | 2160–103680 Token 共 7 档字节前缀（Stage 1 锁定 Base-Anchor） |
| PHT-Tok-LD | 本文低延迟后端 | 1 帧 | I 帧 1 档，P 帧 8 或 16 档 |
| PHT-Tok-HT-S | 本文高吞吐后端 | 1 帧 I / 8 帧 P | I 帧 1 档，P-Chunk 8 或 16 档 |
| Native DCVC-UF LD / HT-S | 内部匹配强基线 | 1 帧 I，P 为 1 / 8 帧 | 完整原生 NAL |
| AdapTok-S128 / S96 (`adaptok_budget`) | 外部可变长度基线 | 16 帧独立窗口 | 每窗口按预算原子选定 32–2048 Token 单档（`adaptok` 保留用于静态 7 档剖析） |

SF-AdapTok 以四帧 Chunk 覆盖原生 1920×1080（补边为 9×15 共 135 个 128×128 窗），结合 ViT-B Foundation 与两级 PolarBSQ-8192 细节表示，通过 `SFT1` 容器输出严格字节前缀并锁定 Stage-1 Base-Anchor 零漂移参考。原始 AdapTok 在 1920×1080 使用 135 个 S128 Tile 或 220 个 S96 Tile，作为外部可变预算基线（`adaptok_budget`）在每个 16 帧窗口前原子选择单一预算。PHT-Tok 的每个合法截断点直接来自原生 rANS 码流。Native DCVC-UF 每单元发送完整 SPS/I/P 序列片段。

## 安装与资源

```bash
git submodule update --init --recursive
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/python -m adaptivetokstream list-backends
.venv/bin/python -m adaptivetokstream doctor
```

| 进程环境 | 固定依赖 | 推理配置 |
| --- | --- | --- |
| SF-AdapTok | CP-AdapTok SF-AdapTok `843faf8b7378488fda62232b4b377d6bf59bf357` | Python 3.12，PyTorch 2.9.1+cu130，BF16 autocast |
| PHT-Tok | CP-AdapTok PHT-Tok `f9cc80823b3c0c9da8a69a07257e797f4158d618` | Python 3.12，PyTorch 2.9.1+cu130，统一 dual CUDA 与 rANS，FP16 / DREC INT16 |
| Native DCVC | CP-AdapTok main，DCVC `cbdae87a5445114cdc7f48816da63ea80bdeac40` | Python 3.12，PyTorch 2.9.1+cu130，official CUDA，FP16 |
| AdapTok（外部基线） | CP-AdapTok main `a1c1997c2117321d26ffbedcbe2d433d560904df` | Python 3.10，PyTorch 2.5.1+cu121，FP32 |

SF-AdapTok 加载已训练的 `sf-adaptok.pt`（SHA256 `2cebc2f5afbb6a54eb995589a87cc08824ffe760ccf2b7612acb3ce08e0978ce`）与固定配置 [sf_adaptok_1080p.yaml](third_party/CP-AdapTok-sf/configs/sf_adaptok_1080p.yaml)，可通过 `scripts/fetch_weights.py --family sf_adaptok` 校验准备。AdapTok 外部基线环境可用 [主分支锁文件](third_party/CP-AdapTok-main/baselines/adaptok/requirements-lock.txt) 安装依赖，固定 Hugging Face revision `c514b22615a140c06f4c9792e93cbef9e5c79f32` 的 `config.json` 与 `model.safetensors` 用 `scripts/fetch_weights.py` 下载，加载时会调用上游官方校验。PHT-Tok 使用封板的 `weights/pht_tok` 目录，内含官方 I 帧权重、已训练的 LD / HT-S 权重和清单。可通过 `ATS_CP_PHT_TOK` 指定固定提交的上游检出目录。Native 目录使用官方 I、LD、HT-S 权重。权重身份由加载时计算的 SHA256 校验。

PHT-Tok 和 Native 分别使用 [上游构建脚本](https://github.com/whisperLiang/CP-AdapTok/blob/PHT-Tok/native/build.sh) 的 `dual` 与 `official` 构建。`dual` 同时构建 rANS 扩展。校验 CUTLASS `4370102f9dacab813282e1d67722fceb0b90a019`、CUDA 13.0 与 PyTorch C++11 ABI。将相应的 `site` 同时加入 `PYTHONPATH` 和 `ATS_EXTENSION_DIR`。同一解释器选择一个后端环境。

## 编码与运行

```bash
export PHT_TOK_WEIGHTS="$PWD/third_party/CP-AdapTok-pht-tok/weights/pht_tok"
python -m adaptivetokstream prepare-video --input video.mp4 --output artifacts/video
python -m adaptivetokstream encode-video --prepared artifacts/video --output artifacts/sf \
  --backend sf_adaptok --variant adaptive --checkpoint "$SF_ADAPTOK_WEIGHTS"
python -m adaptivetokstream encode-video --prepared artifacts/video --output artifacts/adaptok_b4 \
  --backend adaptok_budget --variant s128 --checkpoint "$ADAPTOK_WEIGHTS" --qp 4
python -m adaptivetokstream encode-video --prepared artifacts/video --output artifacts/ld \
  --backend pht_ld --variant fp16 --checkpoint "$PHT_TOK_WEIGHTS"
python -m adaptivetokstream encode-video --prepared artifacts/video --output artifacts/hts \
  --backend pht_hts --variant fp16 --checkpoint "$PHT_TOK_WEIGHTS"
python -m adaptivetokstream encode-video --prepared artifacts/video --output artifacts/native \
  --backend native_hts --checkpoint "$NATIVE_WEIGHTS"
```

`prepare-video` 保持原始尺寸和 PTS。真实用户视频可以用 `--fps` 显式重设播放时间轴，原始 PTS 保存在元数据。协议允许同一分辨率上的多种编码粒度，正式实验固定 1920×1080。

```bash
python -m adaptivetokstream profile-codec --prepared artifacts/video --asset artifacts/ld \
  --backend pht_ld --checkpoint "$PHT_TOK_WEIGHTS" --output artifacts/rd
python -m adaptivetokstream simulate --asset artifacts/ld --rd artifacts/rd/rd.json \
  --backend pht_ld --checkpoint "$PHT_TOK_WEIGHTS" --mode vod --policy joint \
  --trace configs/traces/drop_recovery.txt --save-video --output artifacts/vod
python -m adaptivetokstream simulate --prepared artifacts/video --backend pht_ld \
  --checkpoint "$PHT_TOK_WEIGHTS" --mode live --policy joint --prior artifacts/calibration/stage-prior.json \
  --delay-ms 500 --save-video --output artifacts/live
python -m adaptivetokstream benchmark --prepared artifacts/video --backend pht_ld \
  --checkpoint "$PHT_TOK_WEIGHTS" --repeats 3 --output artifacts/bench
python -m adaptivetokstream evaluate --prepared artifacts/video \
  --reconstruction artifacts/vod/reconstruction.nut --log artifacts/vod/simulation.json \
  --output artifacts/evaluation
```

Live 动态 QP 需要覆盖候选 QP 的 Train Calibration 表。对支持 QP 的后端（`pht_ld`、`pht_hts`、`native_*`、`adaptok_budget`），`encode-video` 默认生成多 QP 对齐的 VOD 阶梯资产（`ladder.json`，可通过 `--qp 32` 手动锁定单 QP）；VOD 模式在 `vod_waterfill` 等自适应策略下按缓冲水位与吞吐跨 GOP 动态切换 QP，并在 GOP 内以码流合法前缀渐进增强（`simulate` 与持久 TCP 均支持）。独立 I 帧用于恢复。Live 的每帧显示截止时间由源 PTS 和会话播放预算决定，首帧缺图时显示黑帧，之后保持最近实际显示帧。

## TCP

```bash
python -m adaptivetokstream run-receiver --host 127.0.0.1 --port 8765 \
  --backend pht_ld --checkpoint "$PHT_TOK_WEIGHTS" --output artifacts/receiver

python -m adaptivetokstream run-sender --host 127.0.0.1 --port 8765 \
  --asset artifacts/ld --mode vod --policy vod_waterfill --output artifacts/sender

python -m adaptivetokstream socket-demo --asset artifacts/ld --backend pht_ld \
  --checkpoint "$PHT_TOK_WEIGHTS" --policy vod_waterfill --output artifacts/socket
```

`socket-demo` 检查双端应用字节并保存接收端无损 RGB24/NUT 视频。Live 演示使用 `--prepared artifacts/video --mode live`。同机 TCP 使用应用层 Trace 节奏控制，指标按实际应用字节统计。Native 在同一应用中运行双角色时使用独立解码进程，运行表报告 IPC。

## 复现与评测

- [API、参考依赖与协议](docs/DOMAIN.md)
- [LD 直播窗口、独立刷新与 Stage-5-Only 复测](docs/LD_P0.md)
- [PHT-LD 参考档与显示档联合决策、紧凑封装及断连实验](docs/LD_P1.md)
- [上游审计](docs/UPSTREAM_AUDIT.md)
- [历史归档说明](results/README.md)
- 统一实验入口：`python -m benchmarks <suite>`（涵盖 `cohort`、`matrix`、`replay`、`online-tcp`、`cross-host-tcp`、`portable-gates`、`statistics` 等）

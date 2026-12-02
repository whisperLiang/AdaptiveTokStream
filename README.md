# AdaptiveTokStream

AdaptiveTokStream 是原生 1080p 渐进式视频传输框架。编码器生成真实二进制编码单元（PCU）。调度器按播放截止时间、可用带宽和参考依赖选择 QP 与可传输前缀。事件模拟与持久 TCP 共用发送状态、字节缓冲、参考提交和逐帧播放。

| 后端 | 原生编码单元 | 合法前缀 |
| --- | --- | --- |
| AdapTok-S128 / S96 | 16 帧窗口 | 每 Tile 32–2048 个 Token，共 7 档 |
| PHT-Tok-LD | 1 帧 | I 帧 1 档，P 帧 8 或 16 档 |
| PHT-Tok-HT-S | 1 帧 I / 8 帧 P | I 帧 1 档，P-Chunk 8 或 16 档 |
| Native DCVC-UF LD / HT-S | 1 帧 I，P 为 1 / 8 帧 | 完整原生 NAL |

AdapTok 在 1920×1080 使用 135 个 S128 Tile 或 220 个 S96 Tile。尺寸、反射填充、尾帧重复、Mask 和拼接沿用 CP-AdapTok main。Ordered PHT 的每个合法截断点直接来自原生 rANS 码流。Native DCVC-UF 每单元发送完整 SPS/I/P 序列片段。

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
| AdapTok | CP-AdapTok main `a1c1997c2117321d26ffbedcbe2d433d560904df` | Python 3.10，PyTorch 2.5.1+cu121，FP32 |
| Ordered PHT | CP-AdapTok Ordered `53a7a207705c54a4e087d1704cc12b58cb610b6f` | Python 3.12，PyTorch 2.9.1+cu130，统一 dual CUDA 与 rANS，FP16 / DREC INT16 |
| Native DCVC | CP-AdapTok main，DCVC `cbdae87a5445114cdc7f48816da63ea80bdeac40` | Python 3.12，PyTorch 2.9.1+cu130，official CUDA，FP16 |

AdapTok 环境可用 [主分支锁文件](third_party/CP-AdapTok-main/baselines/adaptok/requirements-lock.txt) 安装依赖。固定 Hugging Face revision `c514b22615a140c06f4c9792e93cbef9e5c79f32` 的 `config.json` 与 `model.safetensors` 用 `scripts/fetch_weights.py` 下载，加载时会调用上游官方校验。Ordered L8/L16 复用训练完成的 A3/A4 目录，目录需包括官方 I 帧权重和对应 LD / HT-S 权重。Native 目录使用官方 I、LD、HT-S 权重。权重身份由加载时计算的 SHA256 校验。

Ordered 和 Native 分别构建扩展。在临时工作目录按 [Ordered 构建脚本](third_party/CP-AdapTok-ordered/native/build.sh) 构建 `dual` 与 `official`，Ordered 另运行 `build_entropy.sh dual`。校验 CUTLASS `4370102f9dacab813282e1d67722fceb0b90a019`，CUDA 13.0 与 PyTorch C++11 ABI。将相应的 `site` 同时加入 `PYTHONPATH` 和 `ATS_EXTENSION_DIR`。同一解释器选择一个后端环境。

## 编码与运行

```bash
python -m adaptivetokstream prepare-video --input video.mp4 --output artifacts/video
python -m adaptivetokstream encode-video --prepared artifacts/video --output artifacts/s128 \
  --backend adaptok --variant s128 --checkpoint "$ADAPTOK_WEIGHTS"
python -m adaptivetokstream encode-video --prepared artifacts/video --output artifacts/s96 \
  --backend adaptok --variant s96 --checkpoint "$ADAPTOK_WEIGHTS"
python -m adaptivetokstream encode-video --prepared artifacts/video --output artifacts/ld \
  --backend pht_ld --variant a3 --layers 8 --reference-stage 5 --checkpoint "$A3_WEIGHTS" --qp 32
python -m adaptivetokstream encode-video --prepared artifacts/video --output artifacts/hts \
  --backend pht_hts --variant a3 --layers 16 --reference-stage 8 --checkpoint "$A3_WEIGHTS" --qp 32
python -m adaptivetokstream encode-video --prepared artifacts/video --output artifacts/native \
  --backend native_hts --checkpoint "$NATIVE_WEIGHTS" --qp 32
```

`prepare-video` 保持原始尺寸和 PTS。真实用户视频可以用 `--fps` 显式重设播放时间轴，原始 PTS 保存在元数据。协议允许同一分辨率上的多种编码粒度，正式实验固定 1920×1080。

```bash
python -m adaptivetokstream profile-codec --prepared artifacts/video --asset artifacts/ld \
  --backend pht_ld --checkpoint "$A3_WEIGHTS" --output artifacts/rd
python -m adaptivetokstream simulate --asset artifacts/ld --rd artifacts/rd/rd.json \
  --backend pht_ld --checkpoint "$A3_WEIGHTS" --mode vod --policy joint \
  --trace configs/traces/drop_recovery.txt --save-video --output artifacts/vod
python -m adaptivetokstream simulate --prepared artifacts/video --backend pht_ld \
  --checkpoint "$A3_WEIGHTS" --mode live --policy joint --prior artifacts/calibration/stage-prior.json \
  --delay-ms 500 --save-video --output artifacts/live
python -m adaptivetokstream benchmark --prepared artifacts/video --backend pht_ld \
  --checkpoint "$A3_WEIGHTS" --repeats 3 --output artifacts/bench
python -m adaptivetokstream evaluate --prepared artifacts/video \
  --reconstruction artifacts/vod/reconstruction.nut --log artifacts/vod/simulation.json \
  --output artifacts/evaluation
```

Live 动态 QP 需要覆盖候选 QP 的 Train Calibration 表。手动固定 QP 可用 `--policy fixed --qp 32`。VOD 使用一条预编码参考链并在码流合法前缀之间调整。独立 I 帧用于恢复。Live 的每帧显示截止时间由源 PTS 和会话播放预算决定，首帧缺图时显示黑帧，之后保持最近实际显示帧。

## TCP

```bash
python -m adaptivetokstream run-receiver --host 127.0.0.1 --port 8765 \
  --backend pht_ld --checkpoint "$A3_WEIGHTS" --output artifacts/receiver

python -m adaptivetokstream run-sender --host 127.0.0.1 --port 8765 \
  --asset artifacts/ld --mode vod --policy fixed --output artifacts/sender

python -m adaptivetokstream socket-demo --asset artifacts/ld --backend pht_ld \
  --checkpoint "$A3_WEIGHTS" --policy fixed --output artifacts/socket
```

`socket-demo` 检查双端应用字节并保存接收端无损 RGB24/NUT 视频。Live 演示使用 `--prepared artifacts/video --mode live`。同机 TCP 使用应用层 Trace 节奏控制，指标按实际应用字节统计。Native 在同一应用中运行双角色时使用独立解码进程，运行表报告 IPC。

## 复现与评测

- [API、参考依赖与协议](docs/DOMAIN.md)
- [上游审计](docs/UPSTREAM_AUDIT.md)
- [历史归档说明](results/README.md)
- 统一实验入口：`python -m benchmarks <suite>`（涵盖 `cohort`、`matrix`、`replay`、`online-tcp`、`cross-host-tcp`、`portable-gates`、`statistics` 等）

# 原生 1080p 实验复现

在 AdaptiveTokStream 任务分支初始化 Git 子模块。使用已安装的三个 Python 运行环境配置 GPU 矩阵。权重路径可替换为本地相同 SHA256 的文件。示例中 `ATS_ROOT` 是当前仓库绝对路径，`CP_DATA` 指向原 CP-AdapTok 数据目录。三类扩展路径见 README 和 `phase0/*_runtime.json`。

```bash
export ATS_ROOT="$(pwd)"
export CP_DATA=/path/to/CP-AdapTok/data
export CP_ADAPTOK_DATA_ROOT="$CP_DATA"
export PYTHONDONTWRITEBYTECODE=1

for group in calibration validation long; do
  PYTHONPATH="$ATS_ROOT/third_party/CP-AdapTok-ordered" "$PY312" scripts/freeze_cohort.py \
    --cohort "$group" --output "artifacts/data/$group" \
    --manifest "results/unified/manifests/$group.json"
done

PYTHONPATH="$ATS_ROOT/src" .venv/bin/python scripts/run_matrix.py \
  --environment artifacts/environments.yaml --sources artifacts/data \
  --artifacts artifacts/matrix --results results/unified \
  --phase calibration runtime historical --skip-perceptual-calibration

PYTHONPATH="$ATS_ROOT/src" .venv/bin/python scripts/run_matrix.py \
  --environment artifacts/environments.yaml --sources artifacts/data \
  --artifacts artifacts/matrix --results results/unified --phase socket \
  --case s128 s96 ld-a3-l8 hts-a3-l16 native-ld native-hts
```

`--phase frozen` 在锁定的长视频队列进行额外静态率失真复测。使用 `--case` 或 `--video` 可以按独立工作单元续跑。主要比较的计划在 `configs/experiments/unified.yaml`。`--skip-perceptual-calibration` 用于 PSNR 校准，感知归一化另按 `manifests/perceptual_calibration_plan.json` 计算。`runtime` 会保留已存在的 JSON。重测当前 Native 共享内存路径时使用下方独立目录，原始 Pipe 记录可继续用作性能对照。

```yaml
gpu_lock: /tmp/cp-adaptok-h100.lock
adaptok:
  python: /path/to/adaptok/bin/python
  paths: []
  weights: /path/to/official/adaptok/revision
ordered:
  python: /path/to/native/bin/python
  paths: [/path/to/dual/site]
  extensions: /path/to/dual/site
  weights: /path/to/ordered/checkpoints
native:
  python: /path/to/native/bin/python
  paths: [/path/to/official/site]
  extensions: /path/to/official/site
  weights: /path/to/official/checkpoints
```

```bash
.venv/bin/pytest -q -m 'not model' --cov=adaptivetokstream
.venv/bin/ruff check src tests scripts
.venv/bin/mypy src/adaptivetokstream
.venv/bin/radon cc src -s
.venv/bin/python scripts/verify_mutations.py --output results/unified/quality/targeted_mutations.json
npx --yes jscpd@4.0.5 src/adaptivetokstream --min-tokens 80 --reporters json \
  --output results/unified/quality/duplication
```

模型测试分别在独立运行环境下执行。命令使用 `ATS_GPU_FIXTURE` 指向已准备的原生 1080p 视频目录，`ATS_TEST_EVIDENCE` 指向 `results/unified/contracts`。AdapTok 设置 `ATS_ADAPTOK_CHECKPOINT` 并运行 `tests/integration/test_adaptok_cuda.py`。Ordered 设置 `ATS_TEST_FAMILY=ordered` 和 A3/A4 的父目录 `ATS_PREDICTIVE_WEIGHTS`，运行 `tests/integration/test_predictive_cuda.py -k ordered`。Native 设置 `ATS_TEST_FAMILY=native` 和官方权重目录，运行同一文件的 `-k native_dcvc`。真实 Socket 测试另需 `ATS_PHT_ASSET` 指向 A3 L8 LD 的真实 VOD 资产。

```bash
for backend in native_ld native_hts; do
  "$PY312" -m adaptivetokstream benchmark --backend "$backend" \
    --checkpoint "$ATS_NATIVE_WEIGHTS" --prepared artifacts/data/long/soapbox \
    --repeats 3 --output "results/unified/runtime/${backend/_/-}/shared"
done
```

## 共同队列、参考对照和冻结回放

`$PY312` 指向具有相应原生扩展和感知指标权重的 Python。运行不同后端时按 README 设置 `PYTHONPATH` 和 `ATS_EXTENSION_DIR`。下方 A1 对照使用同一 Ordered 模型配置和官方固定参考，A2 对照使用对应参考层闭环。两者均使用 `blackswan` 的 50 帧与 QP 32。

```bash
export PYTHONPATH="$ATS_ROOT/src:$ATS_ENV_ORDERED"
export ATS_EXTENSION_DIR="$ATS_ORDERED_EXTENSIONS"
for codec in pht_ld pht_hts; do
  "$PY312" scripts/fixed_reference_study.py --backend "$codec" \
    --checkpoint "$ATS_A3_WEIGHTS" --native "$ATS_NATIVE_WEIGHTS" \
    --prepared artifacts/data/validation/blackswan --output "artifacts/fixed-history/$codec"
  "$PY312" scripts/paired_runtime.py --backend "$codec" --repeats 3 \
    --checkpoint "$ATS_A3_WEIGHTS" --prepared artifacts/data/long/soapbox \
    --output "results/unified/runtime/paired-$codec"
done

PYTHONPATH=src .venv/bin/python scripts/run_frozen_pairs.py \
  --environment artifacts/environments.yaml --sources artifacts/data \
  --artifacts artifacts/formal --results results/unified \
  --pairs results/unified/manifests/formal_dynamic_plan.json

PYTHONPATH=src .venv/bin/python scripts/run_matrix.py \
  --environment artifacts/environments.yaml --sources artifacts/data \
  --artifacts artifacts/matched --results results/unified --phase dynamic --video soapbox

PYTHONPATH=src .venv/bin/python scripts/run_matrix.py \
  --environment artifacts/environments.yaml --sources artifacts/data \
  --artifacts artifacts/ablation-final --results results/unified \
  --phase ablation --case ld-a3-l8 hts-a3-l16 --video soapbox --psnr-only

PYTHONPATH=src .venv/bin/python scripts/run_frozen_pairs.py \
  --environment artifacts/environments.yaml --sources artifacts/data \
  --artifacts artifacts/warm-live --results results/unified \
  --pairs results/unified/manifests/warm_live_plan.json --psnr-only \
  --warmup-train artifacts/data/calibration/car-turn

PYTHONPATH=src .venv/bin/python scripts/run_frozen_pairs.py \
  --environment artifacts/environments.yaml --sources artifacts/data \
  --artifacts artifacts/ablation-beam-fixed --results results/unified \
  --pairs results/unified/manifests/ablation_beam_fixed_plan.json --psnr-only \
  --warmup-train artifacts/data/calibration/car-turn

PYTHONPATH=src .venv/bin/python scripts/audit_progression.py \
  --historical artifacts/matrix/historical --output results/unified/static_rd/monotonicity_by_clip.csv
PYTHONPATH=src .venv/bin/python scripts/retain_bitstreams.py \
  --asset artifacts/matrix/historical/ld-a3-l8/blackswan/qp32/asset --units 2 \
  --output results/unified/static_rd/representative/ld-a3-l8
```

正式矩阵在独占 H100 上运行。VOD 应使用同一张 H100 上的离线资产。若已为 `dance-twirl` 的 S128 / S96 准备了其他 GPU 的资产，可使用 `manifests/formal_adaptok_h100_vod_plan.json` 对应的四个 VOD 条件，在新的 `--artifacts` 目录从 H100 预编码复跑。

`blackswan` 的各模型 QP 32 对照使用 `--phase historical --video blackswan --artifacts artifacts/matrix` 的输出。若已完成全量历史矩阵，可在汇总时直接用 `--balanced artifacts/matrix`。该参数读取 `blackswan` 的 `qp32` 或 `native_budget` 子目录。

在 `car-turn` Train 队列上为计划中的六个配置各运行一次 `experiments --cohort calibration --prepared artifacts/data/calibration/car-turn`。QP 后端加 `--qp 32`。按 `artifacts/perceptual-calibration/calibration/<case>/car-turn` 写入各自目录。绘表时在 `collect_results.py` 传入对应的 `--perceptual-calibration artifacts/perceptual-calibration`。如以独立的构建环境补测合法 Train 输入，可重复传入该参数。动态表为每帧指标保留 gzip CSV。`replay_set` 标识测量批次，组合统计以同批次和共同网络条件配对。

已冻结的 QoE 尺度记录在 `manifests/qoe_calibration.json`。完成主要实验后运行以下汇总命令。存在原始先导回放与跨 GPU 对照时，可分别追加 `--replays artifacts/pilot` 和 `--replays artifacts/a6000-vod`。

```bash
PYTHONPATH="$ATS_ROOT/src" .venv/bin/python scripts/collect_results.py \
  --artifacts artifacts/matrix --results results/unified \
  --fixed-reference artifacts/fixed-history --balanced artifacts/matrix \
  --replays artifacts/matched --replays artifacts/formal \
  --replays artifacts/warm-live --replays artifacts/ablation-final \
  --replays artifacts/ablation-beam-fixed
```

## 独立进程与实体链路

一般同机 VOD 与 Live 可分别运行 `run_matrix.py --phase socket` 或 README 的 `socket-demo`。E2 从准备好的 `car-turn` 的前五帧编码一个含真实独立 I 帧的 PHT-LD 资产。保留原始五个 PTS 与 1080p 像素，更新 `video.json` 内帧数、`pts_us` 和 `frames_sha256`。用以下设置编码与运行。

```bash
printf 'streaming:\n  gop_frames: 4\n' > artifacts/netem/codec.yaml
"$PY312" -m adaptivetokstream encode-video --backend pht_ld --variant a3 --layers 8 \
  --checkpoint "$ATS_A3_WEIGHTS" --qp 32 --config artifacts/netem/codec.yaml \
  --prepared artifacts/netem/clip --output artifacts/netem/asset

unshare --user --map-root-user --net bash -s -- "$PY312" "$ATS_A3_WEIGHTS" <<'NETEM'
set -e
mkdir -p artifacts/netem/reproduced
ip link set lo up
tc qdisc replace dev lo root netem delay 15ms 1ms loss 5% rate 12mbit
tc -s qdisc show dev lo > artifacts/netem/reproduced/qdisc_before.txt
nstat -az TcpRetransSegs > artifacts/netem/reproduced/tcp_before.txt
"$1" scripts/socket_recovery_probe.py --asset artifacts/netem/asset \
  --checkpoint "$2" --output artifacts/netem/reproduced
tc -s qdisc show dev lo > artifacts/netem/reproduced/qdisc_after.txt
nstat -az TcpRetransSegs > artifacts/netem/reproduced/tcp_after.txt
NETEM
```

E3 使用两台实体设备。发送端准备 1920×1080 的 96 帧 `road.mp4` 和 AdapTok-S128 PCU。接收端只需要同哈希模型、解码运行时和监听端口。评价阶段才使用源 RGB 文件。两端时钟各自从会话 HELLO 起算，并核对实际 TCP 承载的双向应用字节数。

```bash
"$PY310" -m adaptivetokstream run-receiver --backend adaptok --variant s128 \
  --checkpoint "$ATS_ADAPTOK_CHECKPOINT" --host "$ATS_RECEIVER_IP" --port 8765 \
  --timeout 200 --output artifacts/e3-receiver

.venv/bin/python -m adaptivetokstream run-sender --asset artifacts/road-s128 \
  --host "$ATS_RECEIVER_IP" --port 8765 --timeout 200 --mode vod --policy fixed \
  --fixed-stage 5 --delay-ms 25000 --rtt-ms 0.2 --bandwidth-mbps 250 --output artifacts/e3-sender

PYTHONPATH=src .venv/bin/python scripts/replay_legacy_feedback.py \
  --receiver-log results/unified/engineering/legacy_receiver_96.json \
  --output results/unified/engineering/feedback_replay.json
```

对 Ordered 异构 GPU，在两个主机上分别构建其目标架构的 dual 扩展。传输同一份 H100 源资产目录及 SHA256，并在两个主机上执行以下诊断。比较 `.json` 的 I 帧参考摘要及 `.npz` 内第一 P 单元的 `indexes`、`keep`。两个主机上的命令使用相同文件内容、模型和原生解码选项。

```bash
"$PY312" scripts/diagnose_pht_context.py --checkpoint "$ATS_A3_WEIGHTS" \
  --asset artifacts/matrix/calibration/ld-a3-l8/car-turn/qp32/asset \
  --output artifacts/ordered-context/ld-a3-l8.json
```

## 图表

将 `ATS_FIGURE_QA` 指向 `nature-figure/scripts`。`ATS_TIMELINE` 指向目标 1080p Live 轨迹的 `simulation.json`。使用同一帧范围的原始队列和独立接收端保存的视频生成可视对照。

```bash
"$PY312" scripts/plot_unified.py --results results/unified \
  --timeline "$ATS_TIMELINE" --prepared "$ATS_FIGURE_SOURCE" \
  --reconstruction "$ATS_FIGURE_RECONSTRUCTION" --qa-tools "$ATS_FIGURE_QA"
```

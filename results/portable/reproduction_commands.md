# PPS 校准批次复现

从 AdaptiveTokStream 仓库根目录运行。每台主机使用对应的固定扩展和权重。PY 指向该模型环境的 Python，ATS_EXTENSION_DIR 指向原生扩展，ATS_WEIGHTS 指向当前后端权重。TRAIN_CAR_TURN 是已准备的 32 帧原生 1080p Train 目录。[基线清单](phase0/baseline_manifest.json) · [H100 环境](phase0/environment_h100.json) · [A6000 环境](phase0/environment_a6000.json)

## 独立码流与接收

~~~bash
git submodule update --init --recursive
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/src:$ATS_RUNTIME_EXTRAS:$ATS_EXTENSION_DIR"

# BACKEND 取 native_ld、native_hts、pht_ld 或 pht_hts。
# DEVICE 取实际设备标签 h100 或 a6000。
"$PY" -m adaptivetokstream encode-video --backend "$BACKEND" \
  --checkpoint "$ATS_WEIGHTS" --prepared "$TRAIN_CAR_TURN" --qp 32 \
  --output "artifacts/portable/phase0/$DEVICE/$BACKEND"

# ORIGIN 取编码主机标签，各主机分别接收两种来源。
"$PY" scripts/probe_predictive.py decode \
  --asset "results/portable/compatibility/representative_bitstreams/$ORIGIN-$BACKEND" \
  --checkpoint "$ATS_WEIGHTS" --capture \
  --output "artifacts/portable/phase0/decode/$DEVICE/$ORIGIN/$BACKEND.json"

.venv/bin/python scripts/probe_predictive.py compare \
  --root artifacts/portable/phase0 --output results/portable/phase0
~~~

A6000 的 Official Native 使用独立构建目录、CUDA 13.0 和对应 PyTorch ABI。首次 NVCC 编译崩溃。构建副本使用单线程 split compile 后成功，原生 DCVC 源码和权重保持原版。PHT 使用固定 Ordered dual 扩展和 pht_entropy_native。[上游环境配置](../unified/reproduction_commands.md)

## 逐算子追踪、CDF 和整数算子

~~~bash
trace_dir="$PWD/artifacts/portable/phase0/trace-$DEVICE"
"$PY" scripts/build_predictive_trace.py --output "$trace_dir/ats_native_trace.so"
PYTHONPATH="$PYTHONPATH:$trace_dir" LD_PRELOAD="$trace_dir/ats_native_trace.so" \
  "$PY" scripts/probe_predictive.py decode --native-trace --no-cuda-graphs \
  --asset results/portable/compatibility/representative_bitstreams/h100-pht_ld \
  --checkpoint "$ATS_A3_WEIGHTS" \
  --output "artifacts/portable/phase0/operators/$DEVICE/pht_ld.json"

# ORIGIN_RECEIPT 指向来源设备自解同一码流的 JSON，旁边有同名 NPZ。
"$PY" scripts/probe_predictive.py decode --capture --cdf-reference "$ORIGIN_RECEIPT" \
  --asset "results/portable/compatibility/representative_bitstreams/$ORIGIN-$BACKEND" \
  --checkpoint "$ATS_A3_WEIGHTS" \
  --output "artifacts/portable/phase0/cdf-control/$DEVICE/$BACKEND.json"

.venv/bin/python scripts/validate_drec_operator.py freeze --prepared "$TRAIN_CAR_TURN" \
  --trace artifacts/portable/phase0/operators/h100/pht_ld.json \
  --asset results/portable/compatibility/representative_bitstreams/h100-pht_ld \
  --output artifacts/portable/integer-operator

# 将同一个校准包复制至两台主机，分别运行。
"$PY" scripts/validate_drec_operator.py run --bundle artifacts/portable/integer-operator \
  --output "artifacts/portable/integer-operator/$DEVICE.json"
~~~

完整张量保存在上面各命令的 artifacts/portable 目录。JSON 回执和配置保存了内容 SHA256。单个算子的定点诊断使用冻结校准张量。PCU 接收端使用独立码流和本机模型。

## 运行时、静态前缀及显示回放

~~~bash
# 每个输出路径独占 GPU 并使用独立解释器。
for path in core gpu host worker; do
  "$PY" scripts/measure_predictive_runtime.py --paths "$path" --repeats 3 \
    --asset "results/portable/compatibility/representative_bitstreams/h100-$BACKEND" \
    --checkpoint "$ATS_WEIGHTS" --output "artifacts/portable/runtime/reused/$BACKEND/$path"
done

for backend in pht_ld pht_hts; do
  "$PY" -m scripts.replay_atomic_availability --plan configs/experiments/portable.yaml \
    --prepared "$TRAIN_CAR_TURN" --checkpoint "$ATS_A3_WEIGHTS" --backend "$backend" \
    --output "artifacts/portable/availability/paired/$backend"
done

.venv/bin/python scripts/portable_statistics.py freeze \
  --table results/unified/manifests/qoe_perceptual_train_points.csv \
  --cohort results/unified/manifests/calibration.json \
  --output results/portable/manifests/qoe_calibration.json

.venv/bin/python scripts/portable_statistics.py score-availability \
  --qoe results/portable/manifests/qoe_calibration.json \
  --comparison "$COMPARISON" --output "$QOE_RECEIPT"

"$PY" -m adaptivetokstream profile-codec --psnr-only --backend "$BACKEND" \
  --asset "results/portable/compatibility/representative_bitstreams/h100-$BACKEND" \
  --checkpoint "$ATS_A3_WEIGHTS" --prepared "$TRAIN_CAR_TURN" \
  --output "artifacts/portable/static/$BACKEND"
~~~

## 实体 TCP 基线

在接收主机启动监听，再由编码主机发送。同一行命令在反向运行时交换两端角色。该诊断使用真实 TCP 和应用层限速，端点时间使用各自协商起点。

~~~bash
"$PY" -m adaptivetokstream run-receiver --backend "$BACKEND" --checkpoint "$ATS_WEIGHTS" \
  --host "$RECEIVER_IP" --port 8765 --timeout 15 --output "$RX_OUTPUT"

.venv/bin/python -m adaptivetokstream run-sender --host "$RECEIVER_IP" --port 8765 \
  --asset "results/portable/compatibility/representative_bitstreams/$ORIGIN-$BACKEND" \
  --mode vod --policy fixed --delay-ms 2000 --rtt-ms 0.2 --bandwidth-mbps 250 \
  --timeout 15 --output "$TX_OUTPUT"
~~~

## 检查与图表

~~~bash
.venv/bin/python -m pytest -q -m 'not model' --cov=adaptivetokstream
.venv/bin/ruff check src tests scripts
.venv/bin/mypy src/adaptivetokstream
.venv/bin/radon cc src -j
.venv/bin/python scripts/verify_mutations.py --output artifacts/portable/quality/targeted_mutations.json
npx --yes jscpd@4.0.5 src/adaptivetokstream --min-tokens 80 --reporters json \
  --output artifacts/portable/quality/duplication

# 进入各自的 Ordered、Official Native 和 AdapTok 解释器后运行相应命令。
export ATS_GPU_FIXTURE="$TRAIN_CAR_TURN"
ATS_TEST_FAMILY=ordered ATS_PREDICTIVE_WEIGHTS="$ATS_ORDERED_WEIGHTS" \
  ATS_PHT_ASSET="$PWD/results/portable/compatibility/representative_bitstreams/h100-pht_ld" \
  "$PY" -m pytest -q tests/integration/test_predictive_cuda.py tests/test_socket_e2e.py \
    tests/integration/test_perceptual_metrics.py -k 'ordered or socket or raster'
ATS_TEST_FAMILY=native ATS_PREDICTIVE_WEIGHTS="$ATS_OFFICIAL_WEIGHTS" \
  "$PY" -m pytest -q tests/integration/test_predictive_cuda.py -k native_dcvc
ATS_ADAPTOK_CHECKPOINT="$ATS_ADAPTOK_WEIGHTS" \
  "$PY" -m pytest -q tests/integration/test_adaptok_cuda.py

MPLBACKEND=Agg "$PY" scripts/plot_portable.py --results results/portable --qa-tools "$FIGURE_QA"
"$PY" "$FIGURE_QA/audit_pdf_text.py" --min-pt 5 results/portable/figures/phase0_compatibility.pdf
"$PY" "$FIGURE_QA/audit_figure_collisions.py" results/portable/figures/phase0_compatibility.pdf
~~~

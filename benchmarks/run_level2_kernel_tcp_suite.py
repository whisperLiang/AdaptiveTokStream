"""Step 5 Level 2 Authentic Kernel TCP (dual-netns tc/netem + --pacing kernel) Evaluation Suite."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import av
import numpy as np
import yaml

from adaptivetokstream.media import read_prepared, write_json
from adaptivetokstream.metrics import QualityMetrics
from adaptivetokstream.profiling import write_csv
from benchmarks.baselines.realtime_traditional import _score_timeline
from benchmarks.dynamic_eval_common import (
    cached_ref_yuv,
    frozen_auxiliary_qoe,
    score_displayed_timeline,
)
from benchmarks.kernel_tcp_emulator import run_in_emulated_netns

ROOT = Path(__file__).resolve().parents[1]
COHORT_MANIFEST = ROOT / "artifacts/dynamic_streaming_eval/manifests/video_cohorts.json"
TRACE_MANIFEST = ROOT / "artifacts/dynamic_streaming_eval/manifests/trace_manifest.json"
CAL_DIR = ROOT / "artifacts/dynamic_streaming_eval/calibration"
OUT_DIR = ROOT / "artifacts/dynamic_streaming_eval/level2_kernel_tcp"

NATIVE_PY = os.environ.get("ATS_NATIVE_PYTHON", sys.executable)
PHT_WEIGHTS = Path(os.environ.get("ATS_PHT_TOK_WEIGHTS", ROOT / "artifacts/weights/PHT-Tok"))
NATIVE_WEIGHTS = Path(os.environ.get("ATS_OFFICIAL_WEIGHTS", Path.home() / "CP-AdapTok/checkpoints"))


def _pht_env() -> dict[str, str]:
    env = os.environ.copy()
    ext_site = os.environ.get("ATS_EXTENSION_DIR", str(Path.home() / "CP-AdapTok/.build/pht-tok/dual/site"))
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["ATS_EXTENSION_DIR"] = ext_site
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'artifacts/env/native'}:{ext_site}:{ROOT}"
    return env


def _read_nut_frames(nut_path: Path, expected_n: int) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    with av.open(str(nut_path)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            frames.append(frame.to_ndarray(format="rgb24").copy())
            if len(frames) >= expected_n:
                break
    assert len(frames) == expected_n, f"expected {expected_n} frames in {nut_path}, got {len(frames)}"
    return frames


def _run_neural_kernel_session(
    *,
    run_dir: Path,
    method: str,
    backend: str,
    policy: str,
    ckpt: Path,
    prior_path: Path,
    cal_manifest: dict[str, Any],
    video: Any,
    ref_yuv: Path,
    trace_path: Path | None,
    constant_mbps: float,
    rtt_ms: float,
    jitter_ms: float,
    loss_pct: float,
    burst_loss: tuple[float, float] | None,
    outage_window: tuple[float, float] | None,
    competing_iperf3: dict[str, Any] | None,
    delay_ms: int,
    metrics: QualityMetrics,
    save_vmaf_series: bool = False,
    streaming_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sum_path = run_dir / "summary.json"
    if sum_path.is_file():
        return json.loads(sum_path.read_bytes())

    run_dir.mkdir(parents=True, exist_ok=True)
    rx_dir = run_dir / "receiver"
    tx_dir = run_dir / "sender"
    ready_file = run_dir / "ready.json"
    ledger_out = run_dir / "net_ledger.json"

    streaming_cfg: dict[str, Any] = {
        "mode": "live",
        "policy": policy,
        "delay_ms": delay_ms,
    }
    if streaming_extra:
        streaming_cfg.update(streaming_extra)

    cfg_dict = {
        "codec": {
            "backend": backend,
            "variant": "drec",
            "layers": 8 if backend.startswith("pht_") else None,
            "checkpoint": str(ckpt),
            "device": "cuda:0",
        },
        "network": {
            "bandwidth_mbps": constant_mbps,
            "initial_estimate_mbps": 3.0,
            "rtt_ms": rtt_ms,
            "jitter_ms": jitter_ms,
            "pacing": "kernel",
        },
        "streaming": streaming_cfg,
        "seed": 272026,
    }
    cfg_path = run_dir / "effective.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_dict))

    env = _pht_env()
    dur_s = len(video.pts_us) / float(video.fps)
    timeout_s = max(180.0, dur_s * 3.0 + 90.0)
    rx_cmd = [
        NATIVE_PY, "-m", "adaptivetokstream", "run-receiver",
        "--config", str(cfg_path),
        "--host", "10.200.1.2", "--port", "0", "--timeout", str(timeout_s),
        "--ready-file", str(ready_file), "--output", str(rx_dir),
    ]
    tx_cmd_tpl = [
        NATIVE_PY, "-m", "adaptivetokstream", "run-sender",
        "--config", str(cfg_path),
        "--prepared", str(video.path),
        "--prior", str(prior_path),
        "--host", "{HOST}", "--port", "{PORT}", "--timeout", str(timeout_s),
        "--output", str(tx_dir),
    ]

    net_ledger = run_in_emulated_netns(
        trace_path=trace_path,
        constant_mbps=constant_mbps,
        rtt_ms=rtt_ms,
        jitter_ms=jitter_ms,
        loss_pct=loss_pct,
        burst_loss=burst_loss,
        queue_ms=80.0,
        outage_window=outage_window,
        competing_iperf3=competing_iperf3,
        receiver_cmd=rx_cmd,
        sender_cmd_template=tx_cmd_tpl,
        ready_file=ready_file,
        ledger_out=ledger_out,
        rx_env=env,
        tx_env=env,
        timeout_s=timeout_s,
    )

    tx_json = json.loads((tx_dir / "sender.json").read_bytes())
    rx_json = json.loads((rx_dir / "receiver.json").read_bytes())
    assert tx_json["forward_application_bytes"] == rx_json["forward_application_bytes"]
    assert tx_json["reverse_application_bytes"] == rx_json["reverse_application_bytes"]

    disp_frames = _read_nut_frames(rx_dir / "reconstruction.nut", len(video.pts_us))
    report = {**rx_json, "sender": tx_json, "sender_events": tx_json.get("events", [])}
    row = score_displayed_timeline(
        video, disp_frames, report, metrics,
        ref_yuv=ref_yuv, compute_vmaf_flag=True, vmaf_threads=8,
        save_vmaf_series=save_vmaf_series,
    )
    # Remove large uncompressed NUT once VMAF/perceptual metrics are recorded
    (rx_dir / "reconstruction.nut").unlink(missing_ok=True)

    tcp_info = tx_json.get("tcp_info_final", {})
    b_rtx = int(tcp_info.get("bytes_retrans", 0))
    b_app = int(tx_json["forward_application_bytes"])
    b_veth_tx = int(net_ledger["veth0_tx_bytes"])
    comp_b = int(net_ledger.get("competing_iperf3_bytes", 0))
    b_ip_video = max(b_app + b_rtx, b_veth_tx - comp_b)
    b_l24_hdr = max(0, b_ip_video - b_app - b_rtx)

    row.update({
        "method": method,
        "video": video.path.name,
        "trace": trace_path.name if trace_path else f"const_{constant_mbps}M",
        "delay_ms": delay_ms,
        "rtt_ms": rtt_ms,
        "loss_pct": loss_pct,
        "rx_application_bytes": int(rx_json.get("rx_application_bytes", b_app)),
        "b_rtx_bytes": b_rtx,
        "total_retrans_segs": int(tcp_info.get("total_retrans", 0)),
        "tcp_rtt_final_ms": round(float(tcp_info.get("rtt_ms", rtt_ms)), 2),
        "b_ip_video_bytes": b_ip_video,
        "b_l24_header_bytes": b_l24_hdr,
        "eta_useful_total": round(row["used_for_playback_bytes"] / max(1, b_ip_video), 5),
        "competing_iperf3_bytes": comp_b,
        "tc_dropped_packets": int(net_ledger.get("tc_dropped_packets", 0)),
        "qoe_aux": frozen_auxiliary_qoe(row, cal_manifest),
        "audit_zero_reads": (
            rx_json.get("decoder_source_pixel_reads", -1) == 0
            and rx_json.get("sender_token_reads", -1) == 0
            and rx_json.get("sender_reference_tensor_reads", -1) == 0
        ),
    })
    write_json(sum_path, row)
    return row


def _run_trad_kernel_session(
    *,
    run_dir: Path,
    method: str,
    kind: str,
    cal_manifest: dict[str, Any],
    video: Any,
    trace_path: Path | None,
    constant_mbps: float,
    rtt_ms: float,
    jitter_ms: float,
    loss_pct: float,
    burst_loss: tuple[float, float] | None,
    outage_window: tuple[float, float] | None,
    competing_iperf3: dict[str, Any] | None,
    delay_ms: int,
    metrics: QualityMetrics,
) -> dict[str, Any]:
    sum_path = run_dir / "summary.json"
    if sum_path.is_file():
        return json.loads(sum_path.read_bytes())

    run_dir.mkdir(parents=True, exist_ok=True)
    rx_dir = run_dir / "receiver"
    tx_dir = run_dir / "sender"
    ready_file = run_dir / "ready.json"
    ledger_out = run_dir / "net_ledger.json"

    env = _pht_env()
    dur_s = len(video.pts_us) / float(video.fps)
    timeout_s = max(180.0, dur_s * 3.0 + 90.0)
    rx_cmd = [
        NATIVE_PY, "-m", "benchmarks.baselines.realtime_traditional", "receiver",
        "--kind", kind, "--host", "10.200.1.2", "--port", "0",
        "--video", str(video.path), "--delay-ms", str(delay_ms),
        "--ready-file", str(ready_file), "--output", str(rx_dir), "--timeout", str(timeout_s),
    ]
    tx_cmd_tpl = [
        NATIVE_PY, "-m", "benchmarks.baselines.realtime_traditional", "sender",
        "--kind", kind, "--host", "{HOST}", "--port", "{PORT}",
        "--video", str(video.path), "--delay-ms", str(delay_ms),
        "--initial-mbps", "3.0", "--output", str(tx_dir), "--timeout", str(timeout_s),
    ]

    net_ledger = run_in_emulated_netns(
        trace_path=trace_path,
        constant_mbps=constant_mbps,
        rtt_ms=rtt_ms,
        jitter_ms=jitter_ms,
        loss_pct=loss_pct,
        burst_loss=burst_loss,
        queue_ms=80.0,
        outage_window=outage_window,
        competing_iperf3=competing_iperf3,
        receiver_cmd=rx_cmd,
        sender_cmd_template=tx_cmd_tpl,
        ready_file=ready_file,
        ledger_out=ledger_out,
        rx_env=env,
        tx_env=env,
        timeout_s=timeout_s,
    )

    tx_json = json.loads((tx_dir / "sender.json").read_bytes())
    rx_json = json.loads((rx_dir / "receiver.json").read_bytes())
    disp_arr = np.load(rx_dir / "displayed_rgb.npy")
    (rx_dir / "displayed_rgb.npy").unlink(missing_ok=True)
    displayed_list = [disp_arr[i] for i in range(len(disp_arr))]

    row = _score_timeline(
        video, displayed_list, rx_json["playback"],
        fwd_app_bytes=int(tx_json["forward_application_bytes"]),
        used_bytes=int(rx_json["used_for_playback_bytes"]),
        wasted_bytes=int(rx_json["wasted_bytes"]),
        metrics=metrics, compute_vmaf_flag=True,
    )
    row.pop("vmaf_per_frame", None)
    row.pop("psnr_per_frame", None)
    row.pop("playback", None)

    tcp_info = tx_json.get("tcp_info_final", {})
    b_rtx = int(tcp_info.get("bytes_retrans", 0))
    b_app = int(tx_json["forward_application_bytes"])
    b_veth_tx = int(net_ledger["veth0_tx_bytes"])
    comp_b = int(net_ledger.get("competing_iperf3_bytes", 0))
    b_ip_video = max(b_app + b_rtx, b_veth_tx - comp_b)
    row.update({
        "method": method,
        "video": video.path.name,
        "trace": trace_path.name if trace_path else f"const_{constant_mbps}M",
        "delay_ms": delay_ms,
        "rtt_ms": rtt_ms,
        "loss_pct": loss_pct,
        "rx_application_bytes": int(rx_json.get("rx_application_bytes", b_app)),
        "b_rtx_bytes": b_rtx,
        "total_retrans_segs": int(tcp_info.get("total_retrans", 0)),
        "tcp_rtt_final_ms": round(float(tcp_info.get("rtt_ms", rtt_ms)), 2),
        "b_ip_video_bytes": b_ip_video,
        "b_l24_header_bytes": max(0, b_ip_video - b_app - b_rtx),
        "eta_useful_total": round(row["used_for_playback_bytes"] / max(1, b_ip_video), 5),
        "competing_iperf3_bytes": comp_b,
        "tc_dropped_packets": int(net_ledger.get("tc_dropped_packets", 0)),
        "qoe_aux": frozen_auxiliary_qoe(row, cal_manifest),
    })
    write_json(sum_path, row)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="all", choices=("e4_group_a", "e4_group_b", "e3_2_stress", "e4_3_long120", "all"))
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cohorts = json.loads(COHORT_MANIFEST.read_bytes())
    traces = json.loads(TRACE_MANIFEST.read_bytes())
    cal = json.loads((CAL_DIR / "frozen_calibration_manifest.json").read_bytes())
    metrics = QualityMetrics("cuda:0", perceptual=True, batch_size=24, include_dists=False)

    vmap = {v["name"]: read_prepared(Path(v["path"])) for v in cohorts["streaming_test"] if v["name"] in ("ReadySteadyGo", "ShakeNDry", "mae_lecture")}
    rmap = {vn: cached_ref_yuv(v, vn) for vn, v in vmap.items()}
    strat8 = traces["stratified_test_traces_16"][:8]  # 1 per N1..N8

    neural_specs = [
        ("ATS_PHT_LD", "pht_ld", "deadline_mpc", PHT_WEIGHTS, CAL_DIR / "pht_ld_l8/stage-prior.json"),
        ("PHT_LD_Full_Only", "pht_ld", "full_only", PHT_WEIGHTS, CAL_DIR / "pht_ld_l8/stage-prior.json"),
        ("Native_DCVC_LD", "native_ld", "qp_only", NATIVE_WEIGHTS, CAL_DIR / "native_ld/stage-prior.json"),
    ]
    trad_specs = [
        ("H264_MAE_Style", "h264_mae"),
        ("H265_LL_Dynamic", "h265_ll"),
    ]

    if args.suite in ("e4_group_a", "all"):
        print("[Level 2] Running E4.1 Group A (Raw Traces over Kernel TCP + tc/netem)...", flush=True)
        rows_a: list[dict[str, Any]] = []
        a_traces = [tr for tr in strat8 if tr["scenario"] in ("N1_wired_office", "N2_home_wifi", "N4_stationary_4g5g", "N5_walking_mobility", "N6_driving_handover", "N8_shared_uplink")]
        for vn in ("ReadySteadyGo", "ShakeNDry", "mae_lecture"):
            for tr in a_traces:
                tp = Path(tr["path"])
                rtt, jit = float(tr["rtt_ms"]), float(tr["jitter_ms"])
                for mname, bname, pol, ckpt, prior in neural_specs:
                    r = _run_neural_kernel_session(
                        run_dir=OUT_DIR / f"e4_group_a/{mname}/{vn}__{tr['name']}",
                        method=mname, backend=bname, policy=pol, ckpt=ckpt, prior_path=prior,
                        cal_manifest=cal, video=vmap[vn], ref_yuv=rmap[vn],
                        trace_path=tp, constant_mbps=5.0, rtt_ms=rtt, jitter_ms=jit,
                        loss_pct=0.0, burst_loss=None, outage_window=None, competing_iperf3=None,
                        delay_ms=400, metrics=metrics,
                    )
                    r["scenario"] = tr["scenario"]
                    rows_a.append(r)
                for mname, kind in trad_specs:
                    r = _run_trad_kernel_session(
                        run_dir=OUT_DIR / f"e4_group_a/{mname}/{vn}__{tr['name']}",
                        method=mname, kind=kind, cal_manifest=cal, video=vmap[vn],
                        trace_path=tp, constant_mbps=5.0, rtt_ms=rtt, jitter_ms=jit,
                        loss_pct=0.0, burst_loss=None, outage_window=None, competing_iperf3=None,
                        delay_ms=400, metrics=metrics,
                    )
                    r["scenario"] = tr["scenario"]
                    rows_a.append(r)
        write_csv(OUT_DIR / "e4_group_a.csv", rows_a)

    if args.suite in ("e4_group_b", "all"):
        print("[Level 2] Running E4.1 Group B (Shared Bottleneck with competing iperf3 TCP)...", flush=True)
        rows_b: list[dict[str, Any]] = []
        b_traces = [tr for tr in strat8 if tr["scenario"] in ("N2_home_wifi", "N3_congested_wifi", "N4_stationary_4g5g", "N5_walking_mobility", "N6_driving_handover", "N8_shared_uplink")]
        for vn in ("ReadySteadyGo", "mae_lecture"):
            for tr in b_traces:
                tp = Path(tr["path"])
                rtt, jit = float(tr["rtt_ms"]), float(tr["jitter_ms"])
                comp = {"duration_s": 11, "bitrate_mbps": round(0.45 * float(tr["mean_mbps"]), 2)}
                for mname, bname, pol, ckpt, prior in neural_specs:
                    r = _run_neural_kernel_session(
                        run_dir=OUT_DIR / f"e4_group_b/{mname}/{vn}__{tr['name']}",
                        method=mname, backend=bname, policy=pol, ckpt=ckpt, prior_path=prior,
                        cal_manifest=cal, video=vmap[vn], ref_yuv=rmap[vn],
                        trace_path=tp, constant_mbps=5.0, rtt_ms=rtt, jitter_ms=jit,
                        loss_pct=0.0, burst_loss=None, outage_window=None, competing_iperf3=comp,
                        delay_ms=400, metrics=metrics,
                    )
                    r["scenario"] = tr["scenario"]
                    rows_b.append(r)
                for mname, kind in trad_specs:
                    r = _run_trad_kernel_session(
                        run_dir=OUT_DIR / f"e4_group_b/{mname}/{vn}__{tr['name']}",
                        method=mname, kind=kind, cal_manifest=cal, video=vmap[vn],
                        trace_path=tp, constant_mbps=5.0, rtt_ms=rtt, jitter_ms=jit,
                        loss_pct=0.0, burst_loss=None, outage_window=None, competing_iperf3=comp,
                        delay_ms=400, metrics=metrics,
                    )
                    r["scenario"] = tr["scenario"]
                    rows_b.append(r)
        write_csv(OUT_DIR / "e4_group_b.csv", rows_b)

    if args.suite in ("e3_2_stress", "all"):
        print("[Level 2] Running E3.2 Weak-Network Stress (RTT, Loss, GE Burst, Outages)...", flush=True)
        rows_s: list[dict[str, Any]] = []
        stress_tr = Path(next(tr["path"] for tr in strat8 if tr["scenario"] == "N4_stationary_4g5g"))
        vn = "ReadySteadyGo"
        stress_cases: list[tuple[str, str, float, float, tuple[float, float] | None, tuple[float, float] | None]] = []
        for rtt_v in (10.0, 30.0, 60.0, 100.0, 200.0):
            stress_cases.append(("rtt", f"rtt_{int(rtt_v)}ms", rtt_v, 0.0, None, None))
        for loss_v in (0.0, 0.5, 1.0, 3.0, 5.0, 10.0):
            stress_cases.append(("loss", f"loss_{loss_v}pct", 35.0, loss_v, None, None))
        stress_cases.append(("burst", "ge_burst_1p5_25", 35.0, 0.0, (1.5, 25.0), None))
        for out_ms in (100, 300, 500, 1000, 2000):
            stress_cases.append(("outage", f"outage_{out_ms}ms", 35.0, 0.0, None, (4.0, 4.0 + out_ms / 1000.0)))

        stress_trad = [("H264_MAE_Style", "h264_mae")]
        for axis, cname, rtt_v, loss_v, burst_v, out_v in stress_cases:
            for mname, bname, pol, ckpt, prior in neural_specs:
                r = _run_neural_kernel_session(
                    run_dir=OUT_DIR / f"e3_2_stress/{axis}/{cname}/{mname}",
                    method=mname, backend=bname, policy=pol, ckpt=ckpt, prior_path=prior,
                    cal_manifest=cal, video=vmap[vn], ref_yuv=rmap[vn],
                    trace_path=stress_tr, constant_mbps=3.0, rtt_ms=rtt_v, jitter_ms=5.0,
                    loss_pct=loss_v, burst_loss=burst_v, outage_window=out_v, competing_iperf3=None,
                    delay_ms=400, metrics=metrics,
                )
                r["stress_axis"] = axis; r["stress_case"] = cname
                rows_s.append(r)
            for mname, kind in stress_trad:
                r = _run_trad_kernel_session(
                    run_dir=OUT_DIR / f"e3_2_stress/{axis}/{cname}/{mname}",
                    method=mname, kind=kind, cal_manifest=cal, video=vmap[vn],
                    trace_path=stress_tr, constant_mbps=3.0, rtt_ms=rtt_v, jitter_ms=5.0,
                    loss_pct=loss_v, burst_loss=burst_v, outage_window=out_v, competing_iperf3=None,
                    delay_ms=400, metrics=metrics,
                )
                r["stress_axis"] = axis; r["stress_case"] = cname
                rows_s.append(r)
        write_csv(OUT_DIR / "e3_2_stress.csv", rows_s)

    if args.suite in ("e4_3_long120", "all"):
        print("[Level 2] Running E4.3 120s Multi-Scene Continuous Kernel TCP Stability...", flush=True)
        long120_ent = next(c for c in cohorts["long_sessions"] if c["name"] == "uvg_concat_120s")
        v120 = read_prepared(Path(long120_ent["path"]))
        r120 = cached_ref_yuv(v120, "uvg_concat_120s")
        tr_mobile = Path(next(tr["path"] for tr in strat8 if tr["scenario"] == "N5_walking_mobility"))
        res120 = _run_neural_kernel_session(
            run_dir=OUT_DIR / "e4_3_long120/ATS_PHT_LD",
            method="ATS_PHT_LD", backend="pht_ld", policy="deadline_mpc",
            ckpt=PHT_WEIGHTS, prior_path=CAL_DIR / "pht_ld_l8/stage-prior.json",
            cal_manifest=cal, video=v120, ref_yuv=r120,
            trace_path=tr_mobile, constant_mbps=2.5, rtt_ms=45.0, jitter_ms=10.0,
            loss_pct=0.0, burst_loss=None, outage_window=(60.0, 60.5), competing_iperf3=None,
            delay_ms=400, metrics=metrics, save_vmaf_series=True,
        )
        write_json(OUT_DIR / "e4_3_long120_summary.json", res120)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

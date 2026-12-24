"""Phase 2 minimal scientific verification: Kernel-UDP PHT-Tok (k_ref=1,5) vs Native Dynamic-QP+ and H.264."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import random
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.run_ld_p0 import ROOT, TIMEOUT, WarmPeer, shutdown

PY_NATIVE = os.environ.get("SUMI_NATIVE_PYTHON", sys.executable)
EXT_DUAL = os.environ.get("SUMI_EXTENSION_DIR", str(Path.home() / "CP-AdapTok/.build/pht-tok/dual/site"))
PHT_V2_WEIGHTS = ROOT / "artifacts/weights/pht_tok_ld_v2_joint"
PHT_V3_WEIGHTS = ROOT / "artifacts/weights/pht_tok_ld_v3_dual"
PHT_R1_WEIGHTS = ROOT / "artifacts/weights/pht_tok_ld_r1_sfu"
NATIVE_WEIGHTS = Path(os.environ.get("SUMI_OFFICIAL_WEIGHTS", Path.home() / "CP-AdapTok/checkpoints"))
CAL_ROOT = ROOT / "artifacts/dynamic_streaming_eval/calibration"
COHORT_MANIFEST = ROOT / "artifacts/dynamic_streaming_eval/manifests/video_cohorts.json"
FROZEN_CAL_MANIFEST = CAL_ROOT / "frozen_calibration_manifest.json"

PHASE2_VIDEOS = ("ReadySteadyGo", "Beauty", "mae_lecture")

# Strict per-worker extension isolation: official/site vs dual/site NEVER co-load in one process.
CODEC_WORKERS = {
    "native_ld": {
        "backend": "native_ld",
        "layers": None,
        "reference_stage": None,
        "checkpoint": NATIVE_WEIGHTS,
        "prior": CAL_ROOT / "native_ld/stage-prior.json",
        "ext_site": EXT_DUAL,
    },
    "pht_ld_v2_kref5": {
        "backend": "pht_ld",
        "layers": 8,
        "reference_stage": 5,
        "checkpoint": PHT_V2_WEIGHTS,
        "prior": CAL_ROOT / "pht_ld_v2_l8/stage-prior.json",
        "ext_site": EXT_DUAL,
    },
    "pht_ld_v2_kref1": {
        "backend": "pht_ld",
        "layers": 8,
        "reference_stage": 1,
        "checkpoint": PHT_V2_WEIGHTS,
        "prior": CAL_ROOT / "pht_ld_v2_kref1_l8/stage-prior.json",
        "ext_site": EXT_DUAL,
    },
    "pht_ld_v3_kref5": {
        "backend": "pht_ld",
        "layers": 8,
        "reference_stage": 5,
        "checkpoint": PHT_V3_WEIGHTS,
        "prior": CAL_ROOT / "pht_ld_v3_l8/stage-prior.json",
        "ext_site": EXT_DUAL,
    },
    "pht_ld_v3_kref1": {
        "backend": "pht_ld",
        "layers": 8,
        "reference_stage": 1,
        "checkpoint": PHT_V3_WEIGHTS,
        "prior": CAL_ROOT / "pht_ld_v3_kref1_l8/stage-prior.json",
        "ext_site": EXT_DUAL,
    },
    "pht_ld_r1_kref1": {
        "backend": "pht_ld",
        "layers": 8,
        "reference_stage": 1,
        "checkpoint": PHT_R1_WEIGHTS,
        "prior": CAL_ROOT / "pht_ld_r1_kref1_l8/stage-prior.json",
        "ext_site": EXT_DUAL,
    },
    "pht_ld_bi_kref8": {
        "backend": "pht_ld",
        "layers": 8,
        "reference_stage": 8,
        "checkpoint": ROOT / "artifacts/bi_s1s5_experiment/weights/pht_tok_ld_bi_v1",
        "prior": ROOT / "artifacts/bi_s1s5_experiment/calibration/pht_ld_bi_kref8_l8/stage-prior.json",
        "ext_site": str(ROOT / "artifacts/bi_s1s5_experiment/pht_build/dual/site"),
    },
    "grace_webrtc": {
        "backend": "grace_webrtc",
        "layers": None,
        "reference_stage": None,
        "checkpoint": ROOT / "third_party/grace/models/grace",
        "prior": None,
        "ext_site": EXT_DUAL,
    },
}

METHOD_SPECS = {
    "Native_Dynamic_QP": {
        "runner": "neural",
        "codec_key": "native_ld",
        "policy": "qp_only",
        "joint_reference": False,
        "compact_ld": False,
        "selective_prefix_split": False,
        "cancel_post_encode_opt": False,
        "defer_periodic_intra": False,
        "live_catch_up": False,
        "immediate_retire": False,
        "qp": None,
    },
    "Native_Dynamic_QP_Plus": {
        "runner": "neural",
        "codec_key": "native_ld",
        "policy": "qp_only",
        "joint_reference": False,
        "compact_ld": False,
        "selective_prefix_split": False,
        "cancel_post_encode_opt": False,
        "qp": None,
    },
    "PHT_v2_FullOnly": {
        "runner": "neural",
        "codec_key": "pht_ld_v2_kref1",
        "policy": "full_only",
        "joint_reference": False,
        "compact_ld": False,
        "selective_prefix_split": False,
        "cancel_post_encode_opt": False,
        "qp": None,
    },
    "SUMI_PHT_v2_kref5": {
        "runner": "neural",
        "codec_key": "pht_ld_v2_kref5",
        "policy": "deadline_mpc",
        "joint_reference": True,
        "compact_ld": True,
        "selective_prefix_split": True,
        "cancel_post_encode_opt": False,
        "qp": None,
    },
    "SUMI_PHT_v2_kref1": {
        "runner": "neural",
        "codec_key": "pht_ld_v2_kref1",
        "policy": "deadline_mpc",
        "joint_reference": False,
        "max_useful_stage": 5,
        "compact_ld": False,
        "selective_prefix_split": True,
        "cancel_post_encode_opt": True,
        "qp": None,
    },
    "PHT_v3_FullOnly": {
        "runner": "neural",
        "codec_key": "pht_ld_v3_kref5",
        "policy": "full_only",
        "joint_reference": False,
        "compact_ld": True,
        "overlap_pre_decode": False,
        "selective_prefix_split": False,
        "cancel_post_encode_opt": False,
        "qp": None,
    },
    "PHT_v3_k5_Atomic": {
        "runner": "neural",
        "codec_key": "pht_ld_v3_kref5",
        "policy": "stage5_only",
        "joint_reference": False,
        "compact_ld": True,
        "overlap_pre_decode": False,
        "selective_prefix_split": False,
        "cancel_post_encode_opt": False,
        "qp": None,
    },
    "PHT_v3_k5_Overlap": {
        "runner": "neural",
        "codec_key": "pht_ld_v3_kref5",
        "policy": "stage5_only",
        "joint_reference": False,
        "compact_ld": True,
        "overlap_pre_decode": True,
        "selective_prefix_split": False,
        "cancel_post_encode_opt": False,
        "qp": None,
    },
    "PHT_v3_k5_AdaptiveSuffix": {
        "runner": "neural",
        "codec_key": "pht_ld_v3_kref5",
        "policy": "deadline_mpc",
        "joint_reference": False,
        "compact_ld": True,
        "overlap_pre_decode": True,
        "selective_prefix_split": False,
        "cancel_post_encode_opt": True,
        "adaptive_suffix": True,
        "qp": None,
    },
    # Primary Sumi-BI-DynRef configuration: Band-Interleaved L8 with dynamic reference
    # promotion (k_ref in {1, 2, 4, 8}), Pass-1 overlap, FP16 display suffix, and
    # zero-opportunity-cost RD-gated suffix admission.
    "PHT_bi_dynref": {
        "runner": "neural",
        "codec_key": "pht_ld_bi_kref8",
        "policy": "deadline_mpc",
        "joint_reference": False,
        "compact_ld": True,
        "overlap_pre_decode": True,
        "selective_prefix_split": False,
        "cancel_post_encode_opt": True,
        "adaptive_suffix": True,
        "budget_aware_suffix": True,
        "qp": None,
    },
    "SUMI_PHT_v3_kref1": {
        "runner": "neural",
        "codec_key": "pht_ld_v3_kref1",
        "policy": "deadline_mpc",
        "joint_reference": False,
        "max_useful_stage": 5,
        "compact_ld": False,
        "selective_prefix_split": True,
        "cancel_post_encode_opt": True,
        "qp": None,
    },
    "PHT_v2_Progressive": {
        "runner": "neural",
        "codec_key": "pht_ld_v2_kref1",
        "policy": "deadline_mpc",
        "joint_reference": False,
        "compact_ld": False,
        "selective_prefix_split": True,
        "cancel_post_encode_opt": True,
        "defer_periodic_intra": False,
        "live_catch_up": False,
        "immediate_retire": False,
        "qp": None,
    },
    "SUMI_PHT_r1_kref1": {
        "runner": "neural",
        "codec_key": "pht_ld_r1_kref1",
        "policy": "deadline_mpc",
        "joint_reference": False,
        "compact_ld": False,
        "selective_prefix_split": True,
        "cancel_post_encode_opt": True,
        "qp": None,
    },
    "H264_WebRTC_GCC": {
        "runner": "h264",
        "h264_kind": "h264_webrtc_gcc",
    },
    "H264_MAE_Style": {
        "runner": "h264",
        "h264_kind": "h264_mae",
    },
    "GRACE_WebRTC": {
        "runner": "neural",
        "codec_key": "grace_webrtc",
    },
    "LockedQP48_FullOnly": {
        "runner": "neural",
        "codec_key": "pht_ld_v2_kref1",
        "policy": "full_only",
        "joint_reference": False,
        "compact_ld": False,
        "selective_prefix_split": False,
        "cancel_post_encode_opt": False,
        "qp": 48,
    },
    "LockedQP48_SUMI_kref1": {
        "runner": "neural",
        "codec_key": "pht_ld_v2_kref1",
        "policy": "deadline_mpc",
        "joint_reference": False,
        "compact_ld": False,
        "selective_prefix_split": True,
        "cancel_post_encode_opt": True,
        "qp": 48,
    },
    "LockedQP48_FullOnly_v3": {
        "runner": "neural",
        "codec_key": "pht_ld_v3_kref1",
        "policy": "full_only",
        "joint_reference": False,
        "compact_ld": False,
        "selective_prefix_split": False,
        "cancel_post_encode_opt": False,
        "qp": 48,
    },
    "LockedQP48_SUMI_v3_kref1": {
        "runner": "neural",
        "codec_key": "pht_ld_v3_kref1",
        "policy": "deadline_mpc",
        "joint_reference": False,
        "max_useful_stage": 5,
        "compact_ld": False,
        "selective_prefix_split": True,
        "cancel_post_encode_opt": True,
        "qp": 48,
    },
}

PRIMARY_METHODS = (
    "Native_Dynamic_QP_Plus",
    "PHT_v2_FullOnly",
    "SUMI_PHT_v2_kref5",
    "SUMI_PHT_v2_kref1",
    "SUMI_PHT_r1_kref1",
    "H264_WebRTC_GCC",
    "H264_MAE_Style",
)
PHASE2B_METHODS = (
    "Native_Dynamic_QP_Plus",
    "PHT_v2_FullOnly",
    "SUMI_PHT_v2_kref5",
    "SUMI_PHT_v2_kref1",
    "SUMI_PHT_r1_kref1",
    "H264_MAE_Style",
)
PHASE2C_METHODS = (
    "Native_Dynamic_QP_Plus",
    "PHT_v2_FullOnly",
    "SUMI_PHT_v2_kref1",
    "H264_WebRTC_GCC",
    "H264_MAE_Style",
)
LOCKED_QP_METHODS = ("LockedQP48_FullOnly", "LockedQP48_SUMI_kref1")
LOCKED_QP_SCENARIOS = {
    "cliff_10to2_150ms",
    "cliff_5to0p8_150ms",
    "cliff_6to1p5_200ms",
    "osc_250ms_200ms",
    "cliff_10to2_150ms_p1",
    "cliff_5to0p8_150ms_p1",
}
CORE_NEURAL_METHODS = ("Native_Dynamic_QP_Plus", "PHT_v2_FullOnly", "SUMI_PHT_v2_kref1")
CORE_NEURAL_METHODS_V3 = ("Native_Dynamic_QP_Plus", "PHT_v3_k5_Atomic", "PHT_v3_k5_Overlap")
EXP2_V3_METHODS = (*CORE_NEURAL_METHODS_V3, "H264_WebRTC_GCC", "H264_MAE_Style")
LOCKED_QP_METHODS_V3 = ("LockedQP48_FullOnly_v3", "LockedQP48_SUMI_v3_kref1")


def _worker_env(ext_site: str | None) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    if ext_site:
        env["SUMI_EXTENSION_DIR"] = ext_site
        env["PYTHONPATH"] = f"{ext_site}:{ROOT / 'src'}:{ROOT / 'artifacts/env/native'}:{ROOT}"
    else:
        env.pop("SUMI_EXTENSION_DIR", None)
        env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'artifacts/env/native'}:{ROOT}"
    return env


def build_scenarios(trace_dir: Path, profile: str = "phase2") -> list[dict[str, Any]]:
    trace_dir.mkdir(parents=True, exist_ok=True)
    # Swift right-endpoint step trace: line i=(t_i, mbps_i) sets rate mbps_i on (t_{i-1}, t_i].
    cliff_10to2 = trace_dir / "cliff_10to2.txt"
    cliff_10to2.write_text("0.000 10.0\n3.000 10.0\n6.500 2.0\n15.000 10.0\n")

    stable = {
        "scenario": "stable_5mbps_200ms",
        "trace_path": None,
        "constant_mbps": 5.0,
        "initial_mbps": 5.0,
        "delay_ms": 200,
        "loss_pct": 0.0,
        "phase_offset_s": 0.0,
        "burst_cross_traffic": None,
    }
    c10 = {
        "scenario": "cliff_10to2_150ms",
        "trace_path": str(cliff_10to2),
        "constant_mbps": 5.0,
        "initial_mbps": 4.0,
        "delay_ms": 150,
        "loss_pct": 0.0,
        "phase_offset_s": 0.017,
        "burst_cross_traffic": None,
    }
    burst = {
        "scenario": "burst_cross_200ms",
        "trace_path": None,
        "constant_mbps": 6.0,
        "initial_mbps": 5.0,
        "delay_ms": 200,
        "loss_pct": 0.0,
        "phase_offset_s": 0.0,
        "burst_cross_traffic": [
            {"start_s": 2.5, "duration_s": 0.4, "rate_mbps": 5.0},
            {"start_s": 5.5, "duration_s": 0.6, "rate_mbps": 5.0},
            {"start_s": 8.0, "duration_s": 0.3, "rate_mbps": 5.0},
        ],
    }
    loss5 = {
        "scenario": "loss5_150ms",
        "trace_path": None,
        "constant_mbps": 4.0,
        "initial_mbps": 4.0,
        "delay_ms": 150,
        "loss_pct": 5.0,
        "phase_offset_s": 0.0,
        "burst_cross_traffic": None,
    }

    if profile in ("exp2", "exp2_v3"):
        cliff_5to0p8 = trace_dir / "cliff_5to0p8.txt"
        cliff_5to0p8.write_text("0.000 5.0\n3.000 5.0\n6.500 0.8\n15.000 5.0\n")
        exp2_list: list[dict[str, Any]] = [stable, burst]
        for idx, phase in enumerate((0.005, 0.017, 0.029)):
            exp2_list.append({
                "scenario": f"cliff_10to2_150ms_p{idx}",
                "trace_path": str(cliff_10to2),
                "constant_mbps": 5.0,
                "initial_mbps": 4.0,
                "delay_ms": 150,
                "loss_pct": 0.0,
                "phase_offset_s": phase,
                "burst_cross_traffic": None,
            })
            exp2_list.append({
                "scenario": f"cliff_5to0p8_150ms_p{idx}",
                "trace_path": str(cliff_5to0p8),
                "constant_mbps": 4.0,
                "initial_mbps": 4.0,
                "delay_ms": 150,
                "loss_pct": 0.0,
                "phase_offset_s": phase,
                "burst_cross_traffic": None,
            })
        return exp2_list

    if profile in ("phase2b", "phase2c"):
        cliff_5to0p8 = trace_dir / "cliff_5to0p8.txt"
        cliff_5to0p8.write_text("0.000 5.0\n3.000 5.0\n6.500 0.8\n15.000 5.0\n")

        osc_4to0p6 = trace_dir / "osc_4to0p6_250ms.txt"
        osc_lines = ["0.000 4.0"]
        for k in range(1, 61):
            t_val = round(k * 0.25, 3)
            rate = 4.0 if (k % 2 == 1) else 0.6
            osc_lines.append(f"{t_val:.3f} {rate:.1f}")
        osc_4to0p6.write_text("\n".join(osc_lines) + "\n")

        return [
            stable,
            c10,
            {
                "scenario": "cliff_5to0p8_150ms",
                "trace_path": str(cliff_5to0p8),
                "constant_mbps": 4.0,
                "initial_mbps": 4.0,
                "delay_ms": 150,
                "loss_pct": 0.0,
                "phase_offset_s": 0.017,
                "burst_cross_traffic": None,
            },
            {
                "scenario": "osc_4to0p6_250ms_200ms",
                "trace_path": str(osc_4to0p6),
                "constant_mbps": 3.0,
                "initial_mbps": 3.0,
                "delay_ms": 200,
                "loss_pct": 0.0,
                "phase_offset_s": 0.013,
                "burst_cross_traffic": None,
            },
            burst,
            loss5,
        ]

    cliff_6to1p5 = trace_dir / "cliff_6to1p5.txt"
    cliff_6to1p5.write_text("0.000 6.0\n2.500 6.0\n6.000 1.5\n15.000 6.0\n")

    osc_250ms = trace_dir / "osc_250ms.txt"
    osc_lines = ["0.000 6.0"]
    for k in range(1, 61):
        t_val = round(k * 0.25, 3)
        rate = 6.0 if (k % 2 == 1) else 1.5
        osc_lines.append(f"{t_val:.3f} {rate:.1f}")
    osc_250ms.write_text("\n".join(osc_lines) + "\n")

    return [
        stable,
        c10,
        {
            "scenario": "cliff_6to1p5_200ms",
            "trace_path": str(cliff_6to1p5),
            "constant_mbps": 4.0,
            "initial_mbps": 4.0,
            "delay_ms": 200,
            "loss_pct": 0.0,
            "phase_offset_s": 0.011,
            "burst_cross_traffic": None,
        },
        {
            "scenario": "osc_250ms_200ms",
            "trace_path": str(osc_250ms),
            "constant_mbps": 4.0,
            "initial_mbps": 4.0,
            "delay_ms": 200,
            "loss_pct": 0.0,
            "phase_offset_s": 0.013,
            "burst_cross_traffic": None,
        },
        burst,
        loss5,
    ]


def build_config(job: dict[str, Any]):
    from sumi.backends.registry import BackendConfig
    from sumi.config import Config, NetworkConfig, StreamingConfig

    spec = METHOD_SPECS[job["method"]]
    cinfo = CODEC_WORKERS[spec["codec_key"]]
    backend = cinfo["backend"]
    cancel_opt = spec["cancel_post_encode_opt"]
    if job.get("profile") == "phase2b" and job["method"] == "SUMI_PHT_v2_kref5":
        cancel_opt = True
    return Config(
        BackendConfig(
            backend,
            variant="drec",
            layers=cinfo["layers"],
            reference_stage=cinfo["reference_stage"],
            checkpoint=cinfo["checkpoint"],
            device="cuda:0",
        ),
        NetworkConfig(
            bandwidth_mbps=float(job["initial_mbps"]),
            initial_estimate_mbps=float(job["initial_mbps"]),
            rtt_ms=float(job.get("rtt_ms", 30.0)),
            jitter_ms=float(job.get("jitter_ms", 5.0)),
            pacing="kernel",
            transport=str(job.get("transport", "udp")),
            udp_fec=True,
        ),
        StreamingConfig(
            mode="live",
            policy=spec["policy"],
            qp=spec["qp"],
            delay_ms=int(job["delay_ms"]),
            joint_reference=spec["joint_reference"],
            compact_ld=spec["compact_ld"],
            selective_prefix_split=spec["selective_prefix_split"],
            defer_periodic_intra=bool(job.get("defer_periodic_intra", spec.get("defer_periodic_intra", True))),
            cancel_post_encode_opt=cancel_opt,
            overlap_pre_decode=bool(spec.get("overlap_pre_decode", False)),
            adaptive_suffix=bool(spec.get("adaptive_suffix", False)),
            budget_aware_suffix=bool(spec.get("budget_aware_suffix", False)),
            max_useful_stage=spec.get("max_useful_stage"),
            live_catch_up=bool(job.get("live_catch_up", spec.get("live_catch_up", True))),
            immediate_retire=bool(job.get("immediate_retire", spec.get("immediate_retire", True))),
        ),
        seed=272026,
    ).validate()


def plan_jobs(
    scenarios: list[dict[str, Any]],
    video_map: dict[str, str],
    seed: int = 20261213,
    *,
    profile: str = "phase2",
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    blocks = [(sc, vname) for sc in scenarios for vname in PHASE2_VIDEOS]
    rng.shuffle(blocks)
    jobs: list[dict[str, Any]] = []
    for sc, vname in blocks:
        if profile == "phase2b":
            methods = list(PHASE2B_METHODS)
        elif profile == "phase2c":
            methods = list(PHASE2C_METHODS)
            if sc["scenario"] in LOCKED_QP_SCENARIOS:
                methods.extend(LOCKED_QP_METHODS)
        elif profile == "exp2":
            if sc["scenario"].endswith(("_p0", "_p2")):
                methods = list(CORE_NEURAL_METHODS)
            else:
                methods = list(PHASE2C_METHODS)
                if sc["scenario"] in LOCKED_QP_SCENARIOS:
                    methods.extend(LOCKED_QP_METHODS)
        elif profile == "exp2_v3":
            if sc["scenario"].endswith(("_p0", "_p2")):
                methods = list(CORE_NEURAL_METHODS_V3)
            else:
                methods = list(EXP2_V3_METHODS)
                if sc["scenario"] in LOCKED_QP_SCENARIOS:
                    methods.extend(LOCKED_QP_METHODS_V3)
        else:
            methods = list(PRIMARY_METHODS)
            if sc["scenario"] in LOCKED_QP_SCENARIOS:
                methods.extend(LOCKED_QP_METHODS)
        rng.shuffle(methods)
        for m in methods:
            spec = METHOD_SPECS[m]
            jobs.append({
                "profile": profile,
                "scenario": sc["scenario"],
                "video": vname,
                "video_path": video_map[vname],
                "method": m,
                "runner": spec["runner"],
                "codec_key": spec.get("codec_key", spec.get("h264_kind")),
                "group": f"{sc['scenario']}/{vname}",
                "trace_path": sc["trace_path"],
                "constant_mbps": sc["constant_mbps"],
                "initial_mbps": sc["initial_mbps"],
                "delay_ms": sc["delay_ms"],
                "rtt_ms": 30.0,
                "jitter_ms": 5.0,
                "queue_ms": 80.0,
                "loss_pct": sc["loss_pct"],
                "phase_offset_s": sc["phase_offset_s"],
                "burst_cross_traffic": sc["burst_cross_traffic"],
            })
    return jobs


def connect_udp(role: str, control: str, folder: Path, port: str) -> None:
    if role == "rx":
        conn = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        conn.bind(("10.200.1.2", 0))
        tmp = folder / "ready.tmp"
        tmp.write_text(json.dumps({"port": conn.getsockname()[1], "transport": "udp"}))
        tmp.replace(folder / "ready.json")
    else:
        conn = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        conn.connect(("10.200.1.2", int(port)))

    with conn, socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as channel:
        channel.settimeout(TIMEOUT)
        channel.connect(control)
        socket.send_fds(channel, [os.fsencode(folder)], [conn.fileno()])
        if channel.recv(8) != b"done":
            raise RuntimeError(f"{role} (udp) failed in {folder}")


def worker_loop(role: str, codec_key: str, address: str) -> None:
    from sumi import socket_runtime as rt
    from sumi.cli import _seed
    from sumi.udp_runtime import UdpReceiverRuntime, UdpSenderRuntime, wait_udp_hello

    if codec_key == "grace_webrtc":
        from benchmarks.baselines.grace_webrtc import (
            GraceModelBank,
            run_grace_udp_receiver,
            run_grace_udp_sender,
        )
        from sumi.media import read_prepared, read_prepared_metadata

        _seed(272026)
        compile_models = os.environ.get("SUMI_GRACE_COMPILE", "1") == "1"
        bank = GraceModelBank("cuda:0", compile_models=compile_models)
        bank.warmup(role=role)
        videos: dict[str, Any] = {}
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
            listener.bind(address)
            listener.listen()
            while True:
                control, _ = listener.accept()
                with control:
                    data, descriptors, _, _ = socket.recv_fds(control, 4096, 1)
                    if data == b"stop":
                        return
                    folder = Path(os.fsdecode(data))
                    with socket.socket(fileno=descriptors[0]) as sock:
                        job = json.loads((folder / "job.json").read_bytes())
                        _seed(272026)
                        run_to = float(job.get("timeout_s", TIMEOUT))
                        if role == "tx":
                            vname = job["video"]
                            if vname not in videos:
                                videos[vname] = read_prepared(Path(job["video_path"]))
                            run_grace_udp_sender(
                                sock,
                                bank,
                                videos[vname],
                                delay_ms=int(job["delay_ms"]),
                                initial_mbps=float(job["initial_mbps"]),
                                output_dir=folder / "sender",
                                timeout=run_to,
                            )
                        else:
                            meta = read_prepared_metadata(Path(job["video_path"]))
                            run_grace_udp_receiver(
                                sock,
                                bank,
                                width=int(meta["width"]),
                                height=int(meta["height"]),
                                fps=float(meta["fps"]),
                                pts_us=[int(x) for x in meta["pts_us"]],
                                delay_ms=int(job["delay_ms"]),
                                output_dir=folder / "receiver",
                                timeout=run_to,
                            )
                    control.sendall(b"done")

    audit = rt.ReceiverReadAudit() if role == "rx" else None
    sample_method = {
        "native_ld": "Native_Dynamic_QP_Plus",
        "pht_ld_v2_kref5": "SUMI_PHT_v2_kref5",
        "pht_ld_v2_kref1": "SUMI_PHT_v2_kref1",
        "pht_ld_v3_kref5": "PHT_v3_k5_Overlap",
        "pht_ld_v3_kref1": "SUMI_PHT_v3_kref1",
        "pht_ld_r1_kref1": "SUMI_PHT_r1_kref1",
        "pht_ld_bi_kref8": "PHT_bi_dynref",
    }[codec_key]
    cfg0 = build_config({"method": sample_method, "initial_mbps": 4.0, "delay_ms": 200})
    _seed(cfg0.seed)
    start = time.monotonic()
    codec = rt.build_backend(cfg0.codec)
    videos: dict[str, Any] = {}
    if role == "tx":
        peer = codec.create_encoder()
        rt._warmup_live_cuda_codec(cfg0, codec, encoder=peer)
        cohort = json.loads(COHORT_MANIFEST.read_bytes())["streaming_test"]
        videos = {r["name"]: rt.read_prepared(Path(r["path"])) for r in cohort if r["name"] in PHASE2_VIDEOS}
    else:
        peer = codec.create_decoder()
        rt._warmup_live_cuda_codec(cfg0, codec, decoder=peer)

    prior = CODEC_WORKERS[codec_key]["prior"]
    load_ms = 1000.0 * (time.monotonic() - start)

    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        listener.bind(address)
        listener.listen()
        while True:
            control, _ = listener.accept()
            with control:
                data, descriptors, _, _ = socket.recv_fds(control, 4096, 1)
                if data == b"stop":
                    peer.close()
                    return
                folder = Path(os.fsdecode(data))
                with socket.socket(fileno=descriptors[0]) as sock:
                    job = json.loads((folder / "job.json").read_bytes())
                    cfg = build_config(job)
                    _seed(cfg.seed)
                    run_to = float(job.get("timeout_s", TIMEOUT))
                    if role == "tx":
                        vname = job["video"]
                        if vname not in videos:
                            videos[vname] = rt.read_prepared(Path(job["video_path"]))
                        video = videos[vname]
                        hello = rt.make_hello(cfg, codec, None, video)
                        sched = rt.scheduler_for(cfg, prior, None, hello=hello)
                        tx = rt.StreamSender(hello, cfg, sched)
                        UdpSenderRuntime(
                            cfg, sock, tx, video=video, encoder=WarmPeer(peer),
                            timeout=run_to, output=folder / "sender",
                        ).run()
                    else:
                        body, hbytes, peer_addr = wait_udp_hello(sock, run_to)
                        hello = rt.read_hello(body)
                        assert hello.codec == codec.identity and hello.capabilities == codec.capabilities
                        units = cfg.streaming.effective_max_units(float(hello.fps), 1, cfg.network.rtt_ms)
                        rx = rt.ProgressiveReceiver(
                            WarmPeer(peer), codec.identity, codec.capabilities, cfg.streaming.max_bytes, units
                        )
                        UdpReceiverRuntime(
                            cfg, sock, peer_addr, rx, folder / "receiver", hello, run_to, load_ms, audit=audit
                        ).run(hbytes)
                control.sendall(b"done")


def start_neural_workers(
    stack: ExitStack, scratch: Path, active_codec_keys: set[str] | None = None
) -> None:
    workers: dict[str, subprocess.Popen] = {}
    for ck, info in sorted(CODEC_WORKERS.items()):
        if active_codec_keys is not None and ck not in active_codec_keys:
            continue
        env = _worker_env(info["ext_site"])
        for role in ("tx", "rx"):
            addr = str(scratch / f"{ck}_{role}")
            proc = subprocess.Popen([PY_NATIVE, __file__, "worker", role, ck, addr], env=env)
            stack.callback(shutdown, proc, addr)
            workers[addr] = proc
    start_to = max(TIMEOUT, 360.0) if (active_codec_keys is None or "grace_webrtc" in active_codec_keys) else TIMEOUT
    deadline = time.monotonic() + start_to
    for addr, proc in workers.items():
        while not Path(addr).exists():
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"Worker failed to start: {addr}")
            time.sleep(0.1)


def run_one_session(folder: Path, job: dict[str, Any], scratch: Path) -> None:
    import yaml

    from benchmarks.kernel_tcp_emulator import run_in_emulated_netns

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "job.json").write_text(json.dumps(job, indent=2))
    rx_dir = folder / "receiver"
    tx_dir = folder / "sender"
    ready_file = folder / "ready.json"
    ledger_out = folder / "net_ledger.json"

    h264_to = int(max(120, job.get("timeout_s", 120)))
    if job["runner"] == "neural":
        if job["codec_key"] != "grace_webrtc":
            cfg = build_config(job)
            (folder / "effective.yaml").write_text(yaml.safe_dump(cfg.to_dict()))
        cinfo = CODEC_WORKERS[job["codec_key"]]
        env = _worker_env(cinfo["ext_site"])
        rx_cmd = [PY_NATIVE, __file__, "connect", "rx", str(scratch / f"{job['codec_key']}_rx"), str(folder), "0"]
        tx_cmd = [PY_NATIVE, __file__, "connect", "tx", str(scratch / f"{job['codec_key']}_tx"), str(folder), "{PORT}"]
        rx_env = env
        tx_env = env
    else:
        env = _worker_env(None)
        kind = METHOD_SPECS[job["method"]]["h264_kind"]
        rx_cmd = [
            PY_NATIVE, "-m", "benchmarks.baselines.realtime_traditional", "udp-receiver",
            "--kind", kind, "--host", "10.200.1.2", "--port", "0",
            "--ready-file", str(ready_file), "--video", job["video_path"],
            "--delay-ms", str(job["delay_ms"]), "--output", str(rx_dir), "--timeout", str(h264_to),
        ]
        tx_cmd = [
            PY_NATIVE, "-m", "benchmarks.baselines.realtime_traditional", "udp-sender",
            "--kind", kind, "--host", "10.200.1.2", "--port", "{PORT}",
            "--video", job["video_path"], "--delay-ms", str(job["delay_ms"]),
            "--initial-mbps", str(job["initial_mbps"]), "--output", str(tx_dir), "--timeout", str(h264_to),
        ]
        rx_env = env
        tx_env = env

    run_in_emulated_netns(
        trace_path=Path(job["trace_path"]) if job["trace_path"] else None,
        constant_mbps=float(job["constant_mbps"]),
        rtt_ms=float(job["rtt_ms"]),
        jitter_ms=float(job["jitter_ms"]),
        loss_pct=float(job["loss_pct"]),
        burst_loss=tuple(job["burst_loss"]) if job.get("burst_loss") else None,
        queue_ms=float(job["queue_ms"]),
        phase_offset_s=float(job["phase_offset_s"]),
        burst_cross_traffic=job["burst_cross_traffic"],
        receiver_cmd=rx_cmd,
        sender_cmd_template=tx_cmd,
        ready_file=ready_file,
        ledger_out=ledger_out,
        rx_env=rx_env,
        tx_env=tx_env,
        timeout_s=float(job.get("timeout_s", TIMEOUT)),
    )


def score_session(folder: Path, video: Any, ref_yuv: Path, cal_manifest: dict[str, Any]) -> dict[str, Any]:
    from benchmarks import run_level2_kernel_tcp_suite as suite
    from benchmarks.dynamic_eval_common import frozen_auxiliary_qoe, score_displayed_timeline

    job = json.loads((folder / "job.json").read_bytes())
    tx = json.loads((folder / "sender/sender.json").read_bytes())
    rx = json.loads((folder / "receiver/receiver.json").read_bytes())
    ledger = json.loads((folder / "net_ledger.json").read_bytes())

    assert ledger["tx_rc"] == 0 and ledger["rx_rc"] == 0, f"{folder}: non-zero exit rc={ledger}"
    if job["runner"] == "neural":
        assert all(
            rx[k] == 0
            for k in ("decoder_source_pixel_reads", "sender_token_reads", "sender_reference_tensor_reads")
        ), f"{folder}: non-zero audit reads"
        audit_zero = True
        npy_path = folder / "receiver/displayed_rgb.npy"
        if npy_path.is_file():
            arr = np.load(npy_path)
            frames = [arr[i] for i in range(len(arr))]
            npy_path.unlink()
        else:
            nut = folder / "receiver/reconstruction.nut"
            frames = suite._read_nut_frames(nut, len(video.pts_us))
            nut.unlink()
    else:
        assert rx.get("audit_zero_reads") is True, f"{folder}: H.264 audit failed"
        audit_zero = True
        npy_path = folder / "receiver/displayed_rgb.npy"
        arr = np.load(npy_path)
        frames = [arr[i] for i in range(len(arr))]
        npy_path.unlink()

    row = score_displayed_timeline(
        video, frames, {**rx, "sender": tx}, None, ref_yuv=ref_yuv, save_vmaf_series=True
    )
    row.pop("lpips", None)
    row.pop("ms_ssim", None)
    qoe = frozen_auxiliary_qoe(row, cal_manifest)

    burst_bytes = int(ledger.get("competing_udp_burst_bytes", 0))
    if job.get("burst_cross_traffic"):
        assert burst_bytes > 500_000, f"{folder}: UDP burst traffic failed (competing_udp_burst_bytes={burst_bytes})"

    sc_name = job["scenario"]
    lo_target = 2.0 if "cliff_10to2" in sc_name else (0.8 if "cliff_5to0p8" in sc_name else None)
    rate_conv_ms = None
    if lo_target is not None:
        thresh = 1.25 * lo_target
        for pt in tx.get("timeseries", []):
            t_val = float(pt.get("t", 0.0))
            if t_val < 3.0:
                continue
            pacing_v = float(pt["pacing_mbps"]) if "pacing_mbps" in pt else float(pt["pacing_bps"]) / 1e6
            if pacing_v <= thresh:
                rate_conv_ms = round((t_val - 3.0) * 1000.0, 1)
                break

    pb = rx.get("playback", [])
    pts0 = pb[0]["pts_us"] if pb else 0
    cliff_dropped = 0
    cliff_partial = 0
    is_pht = str(job.get("codec_key", "")).startswith("pht")
    for p_row in pb:
        pts_s = (p_row["pts_us"] - pts0) / 1e6
        if 3.0 <= pts_s <= 6.5:
            if p_row.get("missed"):
                cliff_dropped += 1
            elif is_pht and 0 < int(p_row.get("stage") or 0) < 8:
                cliff_partial += 1

    retrans_b = int(
        tx.get("udp_retrans_bytes", tx.get("cc_telemetry", {}).get("bytes_retrans", 0))
    )
    summary_row = {
        **row,
        "scenario": job["scenario"],
        "video": job["video"],
        "method": job["method"],
        "runner": job["runner"],
        "codec_key": job["codec_key"],
        "delay_ms": job["delay_ms"],
        "qoe": qoe,
        "l_e2e_on_time_p95_ms": rx.get("l_e2e_on_time_p95_ms"),
        "l_e2e_age_p95_ms": rx.get("l_e2e_age_p95_ms"),
        "rate_convergence_ms": rate_conv_ms,
        "cliff_dropped_frames": cliff_dropped,
        "cliff_partial_prefix_frames": cliff_partial,
        "cancelled_opt_bytes": int(tx.get("udp_cancelled_opt_bytes", 0)),
        "udp_retrans_bytes": retrans_b,
        "competing_udp_burst_bytes": burst_bytes,
        "audit_zero_reads": audit_zero,
        "tx_rc": int(ledger["tx_rc"]),
        "rx_rc": int(ledger["rx_rc"]),
    }
    tmp = folder / "summary.tmp"
    tmp.write_text(json.dumps(summary_row))
    tmp.replace(folder / "summary.json")
    print(
        f"SCORED {job['scenario']:20s} | {job['video']:13s} | {job['method']:23s} | "
        f"VMAF={summary_row['mean_vmaf']:5.2f} FPS={summary_row['playback_fps']:4.1f} "
        f"Age95={summary_row['l_e2e_age_p95_ms']!s:>6s} Cancel={summary_row['cancelled_opt_bytes']:7d}",
        flush=True,
    )
    return summary_row


def _mean_opt(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return round(sum(clean) / len(clean), 3) if clean else None


def plot_cliff_5panel(
    out_dir: Path,
    rows: list[dict[str, Any]],
    *,
    scenario: str = "cliff_10to2_150ms",
    hi_mbps: float = 10.0,
    lo_mbps: float = 2.0,
    out_name: str = "fig_exp2_cliff_5panel.png",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    video = "ReadySteadyGo"
    compare = [
        ("Native_Dynamic_QP_Plus", "#555555", "--"),
        ("PHT_v3_k5_Atomic", "#1f77b4", "-."),
        ("PHT_v3_k5_Overlap", "#2ca02c", "-"),
        ("PHT_v2_FullOnly", "#1f77b4", "-."),
        ("SUMI_PHT_v2_kref5", "#ff7f0e", "-."),
        ("SUMI_PHT_v2_kref1", "#2ca02c", "-"),
        ("SUMI_PHT_r1_kref1", "#d62728", "-"),
        ("H264_WebRTC_GCC", "#8c564b", ":"),
        ("H264_MAE_Style", "#9467bd", ":"),
    ]
    fig, axes = plt.subplots(5, 1, figsize=(11, 13), sharex=True)
    # Panel (a): True link capacity step function
    t_grid = np.linspace(0.0, 10.0, 500)
    cap = np.where((t_grid > 3.0) & (t_grid <= 6.5), lo_mbps, hi_mbps)
    axes[0].plot(t_grid, cap, color="black", lw=2.0, label="True Capacity")

    for method, color, ls in compare:
        rdir = out_dir / scenario / video / method
        if not (rdir / "summary.json").is_file():
            continue
        tx_p = rdir / "sender/sender.json"
        rx_p = rdir / "receiver/receiver.json"
        if not tx_p.is_file() or not rx_p.is_file():
            continue
        tx = json.loads(tx_p.read_bytes())
        rx = json.loads(rx_p.read_bytes())
        sm = json.loads((rdir / "summary.json").read_bytes())
        ts = tx.get("timeseries", [])
        if ts:
            t_ts = [float(x["t"]) for x in ts]
            # Neural timeseries has pacing_mbps; H264 timeseries has pacing_bps
            pacing = [
                float(x["pacing_mbps"]) if "pacing_mbps" in x else float(x["pacing_bps"]) / 1e6
                for x in ts
            ]
            target_kbps = [
                float(x.get("target_bps", x.get("delivery_mbps", 0) * 1e6)) / 1000.0
                for x in ts
            ]
            cancel_kb = [float(x.get("cancelled_cum_bytes", 0)) / 1024.0 for x in ts]
            q_kb = [(float(x.get("queued_bytes", 0)) + float(x.get("inflight_bytes", 0))) / 1024.0 for x in ts]
            axes[0].plot(t_ts, pacing, color=color, ls=ls, lw=1.4, label=f"{method} pacing")
            axes[1].plot(t_ts, target_kbps, color=color, ls=ls, lw=1.4, label=f"{method} rate")
            if max(cancel_kb) > 0:
                axes[1].plot(t_ts, cancel_kb, color=color, ls="--", lw=1.1, alpha=0.7)
            axes[2].plot(t_ts, q_kb, color=color, ls=ls, lw=1.5, label=method)

        pb = rx["playback"]
        pts0 = pb[0]["pts_us"]
        t_pb = [(r["pts_us"] - pts0) / 1e6 for r in pb]
        age_ms = [
            (r["displayed_at"] - (pb[r["displayed_from"]]["pts_us"] - pts0) / 1e6) * 1000.0
            if r.get("displayed_from") is not None else 500.0
            for r in pb
        ]
        axes[3].plot(t_pb, age_ms, color=color, ls=ls, lw=1.4, label=method)
        axes[4].plot(t_pb, sm.get("vmaf_per_frame", []), color=color, ls=ls, lw=1.4, label=method)

    axes[3].axhline(150.0, color="gray", ls=":", lw=1.0, label="Deadline (150ms)")
    labels = [
        "(a) Capacity & Pacing (Mbps)",
        "(b) Target Rate (kbps) / Dashed=Cancelled (KB)",
        "(c) Send Backlog (Queue+Inflight KB)",
        "(d) Displayed Frame Age (ms)",
        "(e) Displayed Frame VMAF",
    ]
    for ax, lab in zip(axes, labels, strict=True):
        ax.set_ylabel(lab, fontsize=9)
        ax.axvline(3.0, color="crimson", ls="--", lw=1.0, alpha=0.7)
        ax.axvline(6.5, color="seagreen", ls="--", lw=1.0, alpha=0.7)
        ax.grid(True, alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=7, ncol=2)
    axes[4].set_xlabel("Time (s)")
    axes[4].set_xlim(0.0, 10.0)
    fig.suptitle(f"Exp 2 Mechanism Check: ReadySteadyGo {hi_mbps:g}->{lo_mbps:g}->{hi_mbps:g} Mbps Cliff (150 ms deadline)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / out_name, dpi=150)
    if out_name.endswith(".png"):
        fig.savefig(out_dir / f"{out_name[:-4]}.pdf")
    plt.close(fig)


def aggregate_and_report(out_dir: Path, jobs: list[dict[str, Any]], *, profile: str = "phase2") -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    csv_cols = [
        "scenario", "video", "method", "runner", "codec_key", "delay_ms",
        "mean_vmaf", "worst10_vmaf", "mean_psnr_db", "playback_fps",
        "deadline_miss_rate", "stall_ratio", "l_e2e_on_time_p95_ms", "l_e2e_age_p95_ms",
        "rate_convergence_ms", "cliff_dropped_frames", "cliff_partial_prefix_frames",
        "latency_p95_ms", "eta_useful", "actual_sent_mbps", "cancelled_opt_bytes",
        "udp_retrans_bytes", "competing_udp_burst_bytes", "qoe", "audit_zero_reads", "tx_rc", "rx_rc",
    ]
    for j in jobs:
        sp = out_dir / j["group"] / j["method"] / "summary.json"
        if not sp.is_file():
            raise FileNotFoundError(f"Missing summary: {sp}")
        rows.append(json.loads(sp.read_bytes()))

    with (out_dir / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in csv_cols})

    # Group by (scenario, method)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault((r["scenario"], r["method"]), []).append(r)
    if profile in ("exp2", "exp2_v3"):
        core_set = CORE_NEURAL_METHODS_V3 if profile == "exp2_v3" else CORE_NEURAL_METHODS
        for prefix, pooled_name in (
            ("cliff_10to2_150ms_p", "cliff_10to2_pooled_3phase"),
            ("cliff_5to0p8_150ms_p", "cliff_5to0p8_pooled_3phase"),
        ):
            for r in rows:
                if r["scenario"].startswith(prefix) and r["method"] in core_set:
                    grouped.setdefault((pooled_name, r["method"]), []).append(r)

    agg_rows: dict[str, dict[str, dict[str, Any]]] = {}
    for (sc, method), items in sorted(grouped.items()):
        agg_rows.setdefault(sc, {})[method] = {
            "mean_vmaf": _mean_opt([x["mean_vmaf"] for x in items]),
            "worst10_vmaf": _mean_opt([x["worst10_vmaf"] for x in items]),
            "playback_fps": _mean_opt([x["playback_fps"] for x in items]),
            "deadline_miss_rate": _mean_opt([x["deadline_miss_rate"] for x in items]),
            "stall_ratio": _mean_opt([x["stall_ratio"] for x in items]),
            "l_e2e_on_time_p95_ms": _mean_opt([x["l_e2e_on_time_p95_ms"] for x in items]),
            "l_e2e_age_p95_ms": _mean_opt([x["l_e2e_age_p95_ms"] for x in items]),
            "rate_convergence_ms": _mean_opt([x.get("rate_convergence_ms") for x in items]),
            "cliff_dropped_frames": _mean_opt([x.get("cliff_dropped_frames") for x in items]),
            "cliff_partial_prefix_frames": _mean_opt([x.get("cliff_partial_prefix_frames") for x in items]),
            "eta_useful": _mean_opt([x["eta_useful"] for x in items]),
            "cancelled_opt_bytes": _mean_opt([x["cancelled_opt_bytes"] for x in items]),
            "udp_retrans_bytes": _mean_opt([x["udp_retrans_bytes"] for x in items]),
            "competing_udp_burst_bytes": _mean_opt([x.get("competing_udp_burst_bytes") for x in items]),
            "qoe": _mean_opt([x["qoe"] for x in items]),
        }

    deltas: dict[str, dict[str, Any]] = {}
    full_name = "PHT_v3_FullOnly" if profile == "exp2_v3" else "PHT_v2_FullOnly"
    cands = (
        ("PHT_v3_k5_Overlap", "PHT_v3_k5_Atomic")
        if profile == "exp2_v3"
        else ("SUMI_PHT_v2_kref1", "SUMI_PHT_r1_kref1", "SUMI_PHT_v2_kref5")
    )
    for sc, m_map in agg_rows.items():
        nat = m_map.get("Native_Dynamic_QP_Plus")
        full = m_map.get(full_name)
        deltas[sc] = {}
        for cand in cands:
            if cand not in m_map:
                continue
            c = m_map[cand]
            d_entry: dict[str, Any] = {}
            if nat:
                d_entry["vs_native"] = {
                    "d_vmaf": round((c["mean_vmaf"] or 0) - (nat["mean_vmaf"] or 0), 3),
                    "d_age95_ms": round((c["l_e2e_age_p95_ms"] or 0) - (nat["l_e2e_age_p95_ms"] or 0), 2),
                    "d_dmr": round((c["deadline_miss_rate"] or 0) - (nat["deadline_miss_rate"] or 0), 4),
                    "d_qoe": round((c["qoe"] or 0) - (nat["qoe"] or 0), 4),
                }
            if full:
                d_entry["vs_pht_fullonly"] = {
                    "d_vmaf": round((c["mean_vmaf"] or 0) - (full["mean_vmaf"] or 0), 3),
                    "d_age95_ms": round((c["l_e2e_age_p95_ms"] or 0) - (full["l_e2e_age_p95_ms"] or 0), 2),
                    "d_dmr": round((c["deadline_miss_rate"] or 0) - (full["deadline_miss_rate"] or 0), 4),
                    "d_qoe": round((c["qoe"] or 0) - (full["qoe"] or 0), 4),
                }
            deltas[sc][cand] = d_entry

    locked_deltas: dict[str, Any] = {}
    lf_name, la_name = (
        ("LockedQP48_FullOnly_v3", "LockedQP48_SUMI_v3_kref1")
        if profile == "exp2_v3"
        else ("LockedQP48_FullOnly", "LockedQP48_SUMI_kref1")
    )
    for sc in sorted(LOCKED_QP_SCENARIOS):
        m_map = agg_rows.get(sc, {})
        lf, la = m_map.get(lf_name), m_map.get(la_name)
        if lf and la:
            locked_deltas[sc] = {
                "d_vmaf": round((la["mean_vmaf"] or 0) - (lf["mean_vmaf"] or 0), 3),
                "d_fps": round((la["playback_fps"] or 0) - (lf["playback_fps"] or 0), 3),
                "d_dmr": round((la["deadline_miss_rate"] or 0) - (lf["deadline_miss_rate"] or 0), 4),
                "d_age95_ms": round((la["l_e2e_age_p95_ms"] or 0) - (lf["l_e2e_age_p95_ms"] or 0), 2),
                "d_qoe": round((la["qoe"] or 0) - (lf["qoe"] or 0), 4),
                "cancelled_opt_bytes": la["cancelled_opt_bytes"],
            }

    summary_obj = {
        "total_runs": len(rows),
        "all_audit_zero": all(r["audit_zero_reads"] for r in rows),
        "all_rc_zero": all(r["tx_rc"] == 0 and r["rx_rc"] == 0 for r in rows),
        "by_scenario_method": agg_rows,
        "deltas_vs_baselines": deltas,
        "locked_qp48_deltas": locked_deltas,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_obj, indent=2))

    if "cliff_10to2_150ms" in agg_rows:
        plot_cliff_5panel(out_dir, rows, scenario="cliff_10to2_150ms", hi_mbps=10.0, lo_mbps=2.0, out_name="fig_exp2_cliff_5panel.png")
    if "cliff_5to0p8_150ms" in agg_rows:
        plot_cliff_5panel(out_dir, rows, scenario="cliff_5to0p8_150ms", hi_mbps=5.0, lo_mbps=0.8, out_name="fig_exp2_cliff_5to0p8_5panel.png")
    if "cliff_10to2_150ms_p1" in agg_rows:
        plot_cliff_5panel(out_dir, rows, scenario="cliff_10to2_150ms_p1", hi_mbps=10.0, lo_mbps=2.0, out_name="fig_exp2_cliff_10to2_5panel.png")
    if "cliff_5to0p8_150ms_p1" in agg_rows:
        plot_cliff_5panel(out_dir, rows, scenario="cliff_5to0p8_150ms_p1", hi_mbps=5.0, lo_mbps=0.8, out_name="fig_exp2_cliff_5to0p8_5panel.png")

    md = [f"# Phase 2 ({profile}) Kernel-UDP Verification Report\n"]
    md.append(f"- Total completed sessions: **{len(rows)}** | All `audit_zero_reads`: `{summary_obj['all_audit_zero']}` | All `rc==0`: `{summary_obj['all_rc_zero']}`\n")
    method_order = list(dict.fromkeys((*PRIMARY_METHODS, *EXP2_V3_METHODS, *LOCKED_QP_METHODS, *LOCKED_QP_METHODS_V3)))
    for sc, m_map in agg_rows.items():
        md.append(f"\n## Scenario: `{sc}`\n")
        md.append("| Method | VMAF | Worst10 VMAF | FPS | DMR | Stall | Age P95 (ms) | Eta | Cancel (B) | QoE |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in method_order:
            if m not in m_map:
                continue
            x = m_map[m]
            md.append(
                f"| {m} | {x['mean_vmaf']:.2f} | {x['worst10_vmaf']:.2f} | {x['playback_fps']:.2f} | "
                f"{x['deadline_miss_rate']:.4f} | {x['stall_ratio']:.4f} | {x['l_e2e_age_p95_ms']} | "
                f"{x['eta_useful']:.3f} | {int(x['cancelled_opt_bytes'] or 0)} | {x['qoe']:.4f} |"
            )
    md.append(f"\n## Locked-QP48 Mechanism Isolation (`{la_name} - {lf_name}`)\n")
    md.append("| Scenario | dVMAF | dFPS | dDMR | dAge95 (ms) | dQoE | Cancel (B) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for sc, ld in locked_deltas.items():
        md.append(
            f"| {sc} | {ld['d_vmaf']:+.2f} | {ld['d_fps']:+.2f} | {ld['d_dmr']:+.4f} | "
            f"{ld['d_age95_ms']:+.2f} | {ld['d_qoe']:+.4f} | {int(ld['cancelled_opt_bytes'] or 0)} |"
        )
    (out_dir / "PHASE2_REPORT.md").write_text("\n".join(md) + "\n")
    return summary_obj


def run_suite(out_dir: Path, *, resume: bool, profile: str = "phase2") -> None:
    from benchmarks import dynamic_eval_common as common
    from benchmarks import run_level2_kernel_tcp_suite as suite

    scenarios = build_scenarios(out_dir / "traces", profile=profile)
    cohort = json.loads(COHORT_MANIFEST.read_bytes())["streaming_test"]
    video_map = {r["name"]: r["path"] for r in cohort if r["name"] in PHASE2_VIDEOS}
    assert set(video_map) == set(PHASE2_VIDEOS), f"Missing videos: {set(PHASE2_VIDEOS) - set(video_map)}"

    jobs = plan_jobs(scenarios, video_map, profile=profile)
    sources = [Path(__file__), ROOT / "benchmarks/kernel_tcp_emulator.py", *sorted((ROOT / "src/sumi").rglob("*.py"))]
    manifest = json.dumps({
        "jobs": jobs,
        "hashes": {str(s.relative_to(ROOT)): hashlib.sha256(s.read_bytes()).hexdigest() for s in sources},
    }, indent=2)
    plan_file = out_dir / "plan.json"
    if plan_file.exists():
        if not resume and plan_file.read_text() != manifest:
            raise ValueError("Existing plan.json mismatch; pass --resume or pick a fresh --out dir.")
    else:
        plan_file.write_text(manifest)

    videos = {name: suite.read_prepared(Path(p)) for name, p in video_map.items()}
    cal_manifest = json.loads(FROZEN_CAL_MANIFEST.read_bytes())

    # Check if any work remains before starting 8 CUDA workers
    todo = [j for j in jobs if not (out_dir / j["group"] / j["method"] / "summary.json").is_file()]
    if todo:
        with ExitStack() as stack:
            scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="rtc-p2-", dir="/dev/shm")))
            common.REF_YUV_CACHE = scratch
            refs = {k: common.cached_ref_yuv(v, k) for k, v in videos.items()}
            active_codecs = {j["codec_key"] for j in todo if j["runner"] == "neural"}
            start_neural_workers(stack, scratch, active_codec_keys=active_codecs)
            pool = stack.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=2))
            pending = []
            for idx, job in enumerate(todo, 1):
                folder = out_dir / job["group"] / job["method"]
                print(time.strftime("%F %T"), idx, "/", len(todo), job["group"], job["method"], flush=True)
                if not (folder / "net_ledger.json").exists():
                    run_one_session(folder, job, scratch)
                pending.append(pool.submit(score_session, folder, videos[job["video"]], refs[job["video"]], cal_manifest))
                if len(pending) >= 3:
                    pending.pop(0).result()
            for fut in pending:
                fut.result()

    summary = aggregate_and_report(out_dir, jobs, profile=profile)
    print(f"PHASE2 ({profile}) COMPLETE: {summary['total_runs']} runs, all_audit_zero={summary['all_audit_zero']}, all_rc_zero={summary['all_rc_zero']}", flush=True)


def main() -> int:
    if sys.argv[1:2] == ["worker"]:
        worker_loop(*sys.argv[2:])
        return 0
    if sys.argv[1:2] == ["connect"]:
        connect_udp(sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5])
        return 0

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/rtc_eval/phase2")
    parser.add_argument("--profile", choices=("phase2", "phase2b", "phase2c", "exp2", "exp2_v3"), default="phase2")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    run_suite(out, resume=args.resume, profile=args.profile)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

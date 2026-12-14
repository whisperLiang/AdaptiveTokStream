"""Exp 7 (Cross-GPU & Physical Network Audit) & Exp 8 (Track B HT-S, SF-AdapTok, UDP vs TCP, 60 FPS, Full Overhead)."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import random
import resource
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from benchmarks.run_rtc_exp4_real_traces import REPRESENTATIVE_4_TRACES, select_24_real_traces
from benchmarks.run_rtc_phase2_verify import (
    CAL_ROOT,
    COHORT_MANIFEST,
    EXT_DUAL,
    FROZEN_CAL_MANIFEST,
    NATIVE_WEIGHTS,
    PHT_V2_WEIGHTS,
    PY_NATIVE,
    ROOT,
    TIMEOUT,
    WarmPeer,
    _mean_opt,
    _worker_env,
    shutdown,
)

PHT_SCALE_WEIGHTS = ROOT / "artifacts/weights/pht_tok_scale_protected"
SF_WEIGHTS = ROOT / "artifacts/weights/SF-AdapTok"
PHASE0_GATES = ROOT / "artifacts/dynamic_streaming_eval/phase0_gates.json"

CODEC_WORKERS_E8 = {
    "native_ld": {
        "backend": "native_ld",
        "variant": "drec",
        "layers": None,
        "reference_stage": None,
        "checkpoint": NATIVE_WEIGHTS,
        "prior": CAL_ROOT / "native_ld/stage-prior.json",
        "ext_site": EXT_DUAL,
    },
    "pht_ld_v2_kref1": {
        "backend": "pht_ld",
        "variant": "drec",
        "layers": 8,
        "reference_stage": 1,
        "checkpoint": PHT_V2_WEIGHTS,
        "prior": CAL_ROOT / "pht_ld_v2_kref1_l8/stage-prior.json",
        "ext_site": EXT_DUAL,
    },
    "native_hts": {
        "backend": "native_hts",
        "variant": "drec",
        "layers": None,
        "reference_stage": None,
        "checkpoint": NATIVE_WEIGHTS,
        "prior": CAL_ROOT / "native_hts/stage-prior.json",
        "ext_site": EXT_DUAL,
    },
    "pht_hts_l8": {
        "backend": "pht_hts",
        "variant": "drec",
        "layers": 8,
        "reference_stage": None,
        "checkpoint": PHT_SCALE_WEIGHTS,
        "prior": CAL_ROOT / "pht_hts_l8/stage-prior.json",
        "ext_site": EXT_DUAL,
    },
    "sf_adaptok": {
        "backend": "sf_adaptok",
        "variant": "adaptive",
        "layers": None,
        "reference_stage": None,
        "checkpoint": SF_WEIGHTS,
        "prior": CAL_ROOT / "sf_adaptive/stage-prior.json",
        "ext_site": None,
    },
}

METHOD_SPECS_E8 = {
    "Native_HTS_Dynamic_QP_Plus": {
        "codec_key": "native_hts",
        "policy": "qp_only",
        "joint_reference": False,
        "compact_ld": False,
        "selective_prefix_split": False,
        "cancel_post_encode_opt": False,
    },
    "PHT_HTS_FullOnly": {
        "codec_key": "pht_hts_l8",
        "policy": "full_only",
        "joint_reference": False,
        "compact_ld": False,
        "selective_prefix_split": False,
        "cancel_post_encode_opt": False,
    },
    "ATS_PHT_HTS": {
        "codec_key": "pht_hts_l8",
        "policy": "deadline_mpc",
        "joint_reference": False,
        "compact_ld": False,
        "selective_prefix_split": False,
        "cancel_post_encode_opt": False,
    },
    "ATS_PHT_LD": {
        "codec_key": "pht_ld_v2_kref1",
        "policy": "deadline_mpc",
        "joint_reference": False,
        "compact_ld": False,
        "selective_prefix_split": True,
        "cancel_post_encode_opt": True,
    },
    "ATS_SF_AdapTok": {
        "codec_key": "sf_adaptok",
        "policy": "deadline_mpc",
        "joint_reference": False,
        "compact_ld": False,
        "selective_prefix_split": False,
        "cancel_post_encode_opt": False,
    },
    "Native_Dynamic_QP_Plus": {
        "codec_key": "native_ld",
        "policy": "qp_only",
        "joint_reference": False,
        "compact_ld": False,
        "selective_prefix_split": False,
        "cancel_post_encode_opt": False,
    },
    "PHT_v2_FullOnly": {
        "codec_key": "pht_ld_v2_kref1",
        "policy": "full_only",
        "joint_reference": False,
        "compact_ld": False,
        "selective_prefix_split": False,
        "cancel_post_encode_opt": False,
    },
    "ATS_PHT_v2_kref1": {
        "codec_key": "pht_ld_v2_kref1",
        "policy": "deadline_mpc",
        "joint_reference": False,
        "compact_ld": False,
        "selective_prefix_split": True,
        "cancel_post_encode_opt": True,
    },
}


def build_config_e8(job: dict[str, Any]):
    from adaptivetokstream.backends.registry import BackendConfig
    from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig

    spec = METHOD_SPECS_E8[job["method"]]
    cinfo = CODEC_WORKERS_E8[spec["codec_key"]]
    return Config(
        BackendConfig(
            cinfo["backend"],
            variant=cinfo["variant"],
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
            udp_fec=(str(job.get("transport", "udp")) == "udp"),
        ),
        StreamingConfig(
            mode="live",
            policy=spec["policy"],
            delay_ms=int(job["delay_ms"]),
            joint_reference=spec["joint_reference"],
            compact_ld=spec["compact_ld"],
            selective_prefix_split=spec["selective_prefix_split"],
            defer_periodic_intra=True,
            cancel_post_encode_opt=spec["cancel_post_encode_opt"],
            live_catch_up=True,
            immediate_retire=True,
        ),
        seed=272026,
    ).validate()


def connect_e8(role: str, transport: str, control: str, folder: Path, port: str) -> None:
    if transport == "udp":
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
        return

    # TCP transport
    if role == "rx":
        srv = socket.create_server(("10.200.1.2", 0), reuse_port=False)
        try:
            tmp = folder / "ready.tmp"
            tmp.write_text(json.dumps({"port": srv.getsockname()[1], "transport": "tcp"}))
            tmp.replace(folder / "ready.json")
            srv.settimeout(TIMEOUT)
            conn, _ = srv.accept()
        finally:
            srv.close()
    else:
        conn = socket.create_connection(("10.200.1.2", int(port)), timeout=TIMEOUT)
    with conn, socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as channel:
        channel.settimeout(TIMEOUT)
        channel.connect(control)
        socket.send_fds(channel, [os.fsencode(folder)], [conn.fileno()])
        if channel.recv(8) != b"done":
            raise RuntimeError(f"{role} (tcp) failed in {folder}")


def worker_loop_e8(role: str, codec_key: str, address: str) -> None:
    import torch

    from adaptivetokstream import socket_runtime as rt
    from adaptivetokstream.cli import _seed
    from adaptivetokstream.udp_runtime import UdpReceiverRuntime, UdpSenderRuntime, wait_udp_hello

    audit = rt.ReceiverReadAudit() if role == "rx" else None
    sample_method = {
        "native_ld": "Native_Dynamic_QP_Plus",
        "pht_ld_v2_kref1": "ATS_PHT_v2_kref1",
        "native_hts": "Native_HTS_Dynamic_QP_Plus",
        "pht_hts_l8": "ATS_PHT_HTS",
        "sf_adaptok": "ATS_SF_AdapTok",
    }[codec_key]
    cfg0 = build_config_e8({"method": sample_method, "initial_mbps": 4.0, "delay_ms": 500})
    _seed(cfg0.seed)
    start = time.monotonic()
    codec = rt.build_backend(cfg0.codec)
    videos: dict[str, Any] = {}
    if role == "tx":
        peer = codec.create_encoder()
        rt._warmup_live_cuda_codec(cfg0, codec, encoder=peer)
    else:
        peer = codec.create_decoder()
        rt._warmup_live_cuda_codec(cfg0, codec, decoder=peer)

    prior = CODEC_WORKERS_E8[codec_key]["prior"]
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
                    cfg = build_config_e8(job)
                    _seed(cfg.seed)
                    run_to = float(job.get("timeout_s", TIMEOUT))
                    transport = str(job.get("transport", "udp"))
                    ru0 = resource.getrusage(resource.RUSAGE_SELF)
                    t0 = time.monotonic()
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()

                    if role == "tx":
                        vkey = job["video_path"]
                        if vkey not in videos:
                            videos[vkey] = rt.read_prepared(Path(vkey))
                        video = videos[vkey]
                        hello = rt.make_hello(cfg, codec, None, video)
                        sched = rt.scheduler_for(cfg, prior, None, hello=hello)
                        tx = rt.StreamSender(hello, cfg, sched)
                        if transport == "udp":
                            UdpSenderRuntime(
                                cfg, sock, tx, video=video, encoder=WarmPeer(peer),
                                timeout=run_to, output=folder / "sender",
                            ).run()
                        else:
                            rt.SenderRuntime(
                                cfg, rt.Channel(sock, run_to), tx, asset=None, video=video, encoder=WarmPeer(peer),
                                timeout=run_to, output=folder / "sender",
                            ).run()
                    else:
                        if transport == "udp":
                            body, hbytes, peer_addr = wait_udp_hello(sock, run_to)
                            hello = rt.read_hello(body)
                            units = cfg.streaming.effective_max_units(float(hello.fps), codec.capabilities.frames_per_unit, cfg.network.rtt_ms)
                            rx = rt.ProgressiveReceiver(
                                WarmPeer(peer), codec.identity, codec.capabilities, cfg.streaming.max_bytes, units
                            )
                            UdpReceiverRuntime(
                                cfg, sock, peer_addr, rx, folder / "receiver", hello, run_to, load_ms, audit=audit
                            ).run(hbytes)
                        else:
                            ch = rt.Channel(sock, run_to)
                            _, body, hbytes = rt._wait_hello(ch, run_to)
                            hello = rt.read_hello(body)
                            units = cfg.streaming.effective_max_units(float(hello.fps), codec.capabilities.frames_per_unit, cfg.network.rtt_ms)
                            rx = rt.ProgressiveReceiver(
                                WarmPeer(peer), codec.identity, codec.capabilities, cfg.streaming.max_bytes, units
                            )
                            rt.ReceiverRuntime(
                                cfg, ch, rx, folder / "receiver", hello, run_to, load_ms, audit=audit
                            ).run(hbytes)

                    wall_s = max(1e-6, time.monotonic() - t0)
                    ru1 = resource.getrusage(resource.RUSAGE_SELF)
                    cpu_s = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
                    vram_mb = (torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if torch.cuda.is_available() else 0.0
                    ov_dir = folder / ("sender" if role == "tx" else "receiver")
                    (ov_dir / "worker_overhead.json").write_text(json.dumps({
                        "cpu_s": round(cpu_s, 4),
                        "wall_s": round(wall_s, 4),
                        "cpu_pct_of_core": round(100.0 * cpu_s / wall_s, 2),
                        "peak_vram_mb": round(float(vram_mb), 1),
                    }))
                control.sendall(b"done")


def _start_workers_e8(stack: ExitStack, scratch: Path, active_codecs: set[str]) -> None:
    workers: dict[str, subprocess.Popen] = {}
    for ck in sorted(active_codecs):
        info = CODEC_WORKERS_E8[ck]
        env = _worker_env(info["ext_site"])
        for role in ("tx", "rx"):
            addr = str(scratch / f"{ck}_{role}")
            proc = subprocess.Popen([PY_NATIVE, __file__, "worker", role, ck, addr], env=env)
            stack.callback(shutdown, proc, addr)
            workers[addr] = proc
    deadline = time.monotonic() + TIMEOUT
    for addr, proc in workers.items():
        while not Path(addr).exists():
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"Worker failed to start: {addr}")
            time.sleep(0.1)


def _run_session_e8(folder: Path, job: dict[str, Any], scratch: Path) -> None:
    import yaml

    from benchmarks.kernel_tcp_emulator import run_in_emulated_netns

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "job.json").write_text(json.dumps(job, indent=2))
    cfg = build_config_e8(job)
    (folder / "effective.yaml").write_text(yaml.safe_dump(cfg.to_dict()))
    ck = job["codec_key"]
    env = _worker_env(CODEC_WORKERS_E8[ck]["ext_site"])
    tr = str(job.get("transport", "udp"))
    rx_cmd = [PY_NATIVE, __file__, "connect", "rx", tr, str(scratch / f"{ck}_rx"), str(folder), "0"]
    tx_cmd = [PY_NATIVE, __file__, "connect", "tx", tr, str(scratch / f"{ck}_tx"), str(folder), "{PORT}"]
    run_in_emulated_netns(
        trace_path=Path(job["trace_path"]) if job["trace_path"] else None,
        constant_mbps=float(job["constant_mbps"]),
        rtt_ms=float(job["rtt_ms"]),
        jitter_ms=float(job["jitter_ms"]),
        loss_pct=0.0,
        queue_ms=80.0,
        phase_offset_s=0.0,
        receiver_cmd=rx_cmd,
        sender_cmd_template=tx_cmd,
        ready_file=folder / "ready.json",
        ledger_out=folder / "net_ledger.json",
        rx_env=env,
        tx_env=env,
        timeout_s=float(job.get("timeout_s", TIMEOUT)),
    )


def _score_e8(folder: Path, video: Any, ref_yuv: Path, cal_manifest: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    from benchmarks import run_level2_kernel_tcp_suite as suite
    from benchmarks.dynamic_eval_common import frozen_auxiliary_qoe, score_displayed_timeline

    tx = json.loads((folder / "sender/sender.json").read_bytes())
    rx = json.loads((folder / "receiver/receiver.json").read_bytes())
    ov_tx = json.loads((folder / "sender/worker_overhead.json").read_bytes())
    ov_rx = json.loads((folder / "receiver/worker_overhead.json").read_bytes())
    ledger = json.loads((folder / "net_ledger.json").read_bytes())
    assert ledger["tx_rc"] == 0 and ledger["rx_rc"] == 0
    assert all(rx[k] == 0 for k in ("decoder_source_pixel_reads", "sender_token_reads", "sender_reference_tensor_reads"))
    nut = folder / "receiver/reconstruction.nut"
    frames = suite._read_nut_frames(nut, len(video.pts_us))
    nut.unlink()

    row = score_displayed_timeline(video, frames, {**rx, "sender": tx}, None, ref_yuv=ref_yuv, save_vmaf_series=False)
    row.pop("lpips", None)
    row.pop("ms_ssim", None)
    qoe = frozen_auxiliary_qoe(row, cal_manifest)
    sched = tx.get("scheduler", {})
    row_out = {
        **row,
        "suite": job["suite"],
        "scenario": job["scenario"],
        "video": job["video"],
        "method": job["method"],
        "codec_key": job["codec_key"],
        "transport": job["transport"],
        "fps": job["fps"],
        "delay_ms": job["delay_ms"],
        "qoe": qoe,
        "l_e2e_age_p95_ms": rx.get("l_e2e_age_p95_ms"),
        "cancelled_opt_bytes": int(tx.get("udp_cancelled_opt_bytes", 0)),
        "udp_fec_bytes_sent": int(tx.get("udp_fec_bytes_sent", 0)),
        "udp_retrans_bytes": int(tx.get("udp_retrans_bytes", 0)),
        "tx_cpu_pct": ov_tx["cpu_pct_of_core"],
        "rx_cpu_pct": ov_rx["cpu_pct_of_core"],
        "tx_peak_vram_mb": ov_tx["peak_vram_mb"],
        "rx_peak_vram_mb": ov_rx["peak_vram_mb"],
        "peak_receive_reserved_bytes": int(rx.get("peak_receive_reserved_bytes", 0)),
        "sched_qp_ms": round(float(sched.get("qp_ms", 0.0)), 3),
        "sched_prefix_ms": round(float(sched.get("prefix_ms", 0.0)), 3),
        "audit_zero_reads": True,
        "tx_rc": int(ledger["tx_rc"]),
        "rx_rc": int(ledger["rx_rc"]),
    }
    tmp = folder / "summary.tmp"
    tmp.write_text(json.dumps(row_out))
    tmp.replace(folder / "summary.json")
    return row_out


def _prepare_60fps_videos(out_dir: Path, cohort_rows: list[dict[str, Any]]) -> dict[str, str]:
    res: dict[str, str] = {}
    for vname in ("ReadySteadyGo", "Beauty"):
        src_dir = Path(next(r["path"] for r in cohort_rows if r["name"] == vname))
        dst_dir = out_dir / "videos_60fps" / f"{vname}_60fps"
        dst_dir.mkdir(parents=True, exist_ok=True)
        raw_src = src_dir / "frames.rgb"
        raw_dst = dst_dir / "frames.rgb"
        if not raw_dst.exists():
            raw_dst.symlink_to(raw_src)
        meta = json.loads((src_dir / "video.json").read_bytes())
        n = int(meta["length"])
        meta["fps"] = "60"
        meta["source_pts_us"] = [round(i * 1_000_000 / 60.0) for i in range(n)]
        (dst_dir / "video.json").write_text(json.dumps(meta))
        res[f"{vname}_60fps"] = str(dst_dir)
    return res


def _audit_exp7_physical_network() -> dict[str, Any]:
    phase0 = json.loads(PHASE0_GATES.read_bytes()) if PHASE0_GATES.is_file() else {}
    remote_host = os.environ.get("ATS_REMOTE_A6000_HOST", "").strip()
    status = {
        "phase0_cross_gpu_all_prefix_drec_ok": bool(phase0.get("cross_gpu_all_prefix_drec", {}).get("pht_ld", {}).get("all_stages_ok"))
        and bool(phase0.get("cross_gpu_all_prefix_drec", {}).get("pht_hts", {}).get("all_stages_ok")),
        "phase0_cross_host_tcp_verified": list(phase0.get("cross_host_tcp", {}).keys()),
        "phase0_clock_offset_ms": phase0.get("clock_sync", {}).get("median_clock_offset_ms"),
        "physical_cross_host_udp": "BLOCKED_NO_REMOTE_PEER" if not remote_host else f"CONFIGURED:{remote_host}",
        "note": (
            "Cross-GPU H100<->A6000 8-stage DREC compatibility and cross-host TCP passed in Phase 0; "
            "live physical-network UDP requires an explicit remote peer host (ATS_REMOTE_A6000_HOST unset, marked BLOCKED rather than bypassed)."
        ),
    }
    return status


def run_suite(out_dir: Path, *, resume: bool) -> None:
    from benchmarks import dynamic_eval_common as common
    from benchmarks import run_level2_kernel_tcp_suite as suite

    panel = select_24_real_traces(None)
    rep4 = [tr for tr in panel if tr["trace_name"] in REPRESENTATIVE_4_TRACES]
    cohort = json.loads(COHORT_MANIFEST.read_bytes())["streaming_test"]
    vid30 = {r["name"]: r["path"] for r in cohort if r["name"] in ("ReadySteadyGo", "Beauty")}
    vid60 = _prepare_60fps_videos(out_dir, cohort)
    cliff_path = out_dir / "cliff_10to2.txt"
    cliff_path.write_text("0.000 10.0\n3.000 10.0\n6.500 2.0\n15.000 10.0\n")

    jobs: list[dict[str, Any]] = []
    # 1. Track B (500ms) + Codec Generality (Native HT-S, PHT HT-S Full/ATS, ATS PHT-LD, ATS SF-AdapTok): 4 x 2 x 5 = 40
    for tr in rep4:
        for vname, vp in vid30.items():
            for m in ("Native_HTS_Dynamic_QP_Plus", "PHT_HTS_FullOnly", "ATS_PHT_HTS", "ATS_PHT_LD", "ATS_SF_AdapTok"):
                ck = METHOD_SPECS_E8[m]["codec_key"]
                jobs.append({
                    "suite": "track_b_codec",
                    "scenario": f"trackb_{tr['trace_name']}",
                    "video": vname,
                    "video_path": vp,
                    "method": m,
                    "codec_key": ck,
                    "transport": "udp",
                    "fps": 30,
                    "delay_ms": 500,
                    "trace_path": str(ROOT / tr["trace_relpath"]),
                    "constant_mbps": tr["mean_mbps"],
                    "initial_mbps": 3.0,
                    "rtt_ms": tr["rtt_ms"],
                    "jitter_ms": tr["jitter_ms"],
                    "group": f"track_b/{tr['trace_name']}/{vname}",
                })

    # 2. Protocol Generality (UDP vs TCP): 4 x 2 x 3 x 2 = 48
    for tr in rep4:
        for vname, vp in vid30.items():
            for prot in ("udp", "tcp"):
                for m in ("Native_Dynamic_QP_Plus", "PHT_v2_FullOnly", "ATS_PHT_v2_kref1"):
                    ck = METHOD_SPECS_E8[m]["codec_key"]
                    jobs.append({
                        "suite": "protocol_udp_tcp",
                        "scenario": f"prot_{prot}_{tr['trace_name']}",
                        "video": vname,
                        "video_path": vp,
                        "method": m,
                        "codec_key": ck,
                        "transport": prot,
                        "fps": 30,
                        "delay_ms": 150,
                        "trace_path": str(ROOT / tr["trace_relpath"]),
                        "constant_mbps": tr["mean_mbps"],
                        "initial_mbps": 3.0,
                        "rtt_ms": tr["rtt_ms"],
                        "jitter_ms": tr["jitter_ms"],
                        "group": f"protocol/{prot}/{tr['trace_name']}/{vname}",
                    })

    # 3. 60 FPS Scaling: 2 conditions x 2 videos x 3 methods = 12
    for sc60, tp, mbps, d_ms in (
        ("stable_5mbps_60fps", None, 5.0, 200),
        ("cliff_10to2_60fps", str(cliff_path), 5.0, 150),
    ):
        for vname, vp in vid60.items():
            for m in ("Native_Dynamic_QP_Plus", "PHT_v2_FullOnly", "ATS_PHT_v2_kref1"):
                ck = METHOD_SPECS_E8[m]["codec_key"]
                jobs.append({
                    "suite": "fps60_scaling",
                    "scenario": sc60,
                    "video": vname,
                    "video_path": vp,
                    "method": m,
                    "codec_key": ck,
                    "transport": "udp",
                    "fps": 60,
                    "delay_ms": d_ms,
                    "trace_path": tp,
                    "constant_mbps": mbps,
                    "initial_mbps": 4.0,
                    "rtt_ms": 30.0,
                    "jitter_ms": 5.0,
                    "group": f"fps60/{sc60}/{vname}",
                })

    random.Random(20261224).shuffle(jobs)
    plan_file = out_dir / "plan.json"
    sources = [Path(__file__), ROOT / "benchmarks/kernel_tcp_emulator.py", *sorted((ROOT / "src/adaptivetokstream").rglob("*.py"))]
    manifest = json.dumps({
        "jobs": jobs,
        "hashes": {str(s.relative_to(ROOT)): hashlib.sha256(s.read_bytes()).hexdigest() for s in sources},
    }, indent=2)
    if plan_file.exists():
        if not resume and plan_file.read_text() != manifest:
            raise ValueError("Existing plan.json mismatch; pass --resume or pick a fresh --out dir.")
    else:
        plan_file.write_text(manifest)

    cal_manifest = json.loads(FROZEN_CAL_MANIFEST.read_bytes())
    todo = [j for j in jobs if not (out_dir / j["group"] / j["method"] / "summary.json").is_file()]
    if todo:
        needed_vp = {j["video"]: j["video_path"] for j in todo}
        videos = {k: suite.read_prepared(Path(vp)) for k, vp in needed_vp.items()}
        with ExitStack() as stack:
            scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="rtc-e8-", dir="/dev/shm")))
            common.REF_YUV_CACHE = scratch
            refs = {k: common.cached_ref_yuv(v, k) for k, v in videos.items()}
            active_codecs = {j["codec_key"] for j in todo}
            _start_workers_e8(stack, scratch, active_codecs)
            pool = stack.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=2))
            pending = []
            for idx, job in enumerate(todo, 1):
                folder = out_dir / job["group"] / job["method"]
                print(time.strftime("%F %T"), idx, "/", len(todo), job["group"], job["method"], flush=True)
                if not (folder / "net_ledger.json").exists():
                    _run_session_e8(folder, job, scratch)
                pending.append(pool.submit(_score_e8, folder, videos[job["video"]], refs[job["video"]], cal_manifest, job))
                if len(pending) >= 3:
                    pending.pop(0).result()
            for fut in pending:
                fut.result()

    rows = [json.loads((out_dir / j["group"] / j["method"] / "summary.json").read_bytes()) for j in jobs]
    csv_cols = [
        "suite", "scenario", "video", "method", "codec_key", "transport", "fps", "delay_ms",
        "mean_vmaf", "playback_fps", "deadline_miss_rate", "l_e2e_age_p95_ms", "eta_useful",
        "cancelled_opt_bytes", "tx_cpu_pct", "rx_cpu_pct", "tx_peak_vram_mb", "rx_peak_vram_mb",
        "peak_receive_reserved_bytes", "sched_qp_ms", "sched_prefix_ms", "qoe",
        "audit_zero_reads", "tx_rc", "rx_rc",
    ]
    with (out_dir / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in csv_cols})

    agg: dict[str, dict[str, dict[str, Any]]] = {}
    for suite_name in ("track_b_codec", "protocol_udp_tcp", "fps60_scaling"):
        sub = [r for r in rows if r["suite"] == suite_name]
        keys = sorted({(r["transport"], r["method"]) for r in sub})
        for tr_p, m in keys:
            items = [r for r in sub if r["transport"] == tr_p and r["method"] == m]
            label = f"{m}_{tr_p}" if suite_name == "protocol_udp_tcp" else m
            agg.setdefault(suite_name, {})[label] = {
                "n": len(items),
                "mean_vmaf": _mean_opt([x["mean_vmaf"] for x in items]),
                "playback_fps": _mean_opt([x["playback_fps"] for x in items]),
                "deadline_miss_rate": _mean_opt([x["deadline_miss_rate"] for x in items]),
                "l_e2e_age_p95_ms": _mean_opt([x["l_e2e_age_p95_ms"] for x in items]),
                "qoe": _mean_opt([x["qoe"] for x in items]),
                "tx_cpu_pct": _mean_opt([x["tx_cpu_pct"] for x in items]),
                "rx_cpu_pct": _mean_opt([x["rx_cpu_pct"] for x in items]),
                "tx_peak_vram_mb": _mean_opt([x["tx_peak_vram_mb"] for x in items]),
                "rx_peak_vram_mb": _mean_opt([x["rx_peak_vram_mb"] for x in items]),
                "sched_ms_total": round((_mean_opt([x["sched_qp_ms"] for x in items]) or 0.0) + (_mean_opt([x["sched_prefix_ms"] for x in items]) or 0.0), 3),
            }

    exp7_audit = _audit_exp7_physical_network()
    summary_obj = {
        "total_runs": len(rows),
        "all_audit_zero": all(r["audit_zero_reads"] for r in rows),
        "all_rc_zero": all(r["tx_rc"] == 0 and r["rx_rc"] == 0 for r in rows),
        "exp7_physical_and_cross_gpu_audit": exp7_audit,
        "exp8_by_suite": agg,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_obj, indent=2))

    md = ["# Exp 7 (Physical & Cross-GPU Audit) & Exp 8 (Generality & System Overhead)\n"]
    md.append(f"- Total Exp 8 live sessions: **{len(rows)}** | `all_audit_zero`: `{summary_obj['all_audit_zero']}` | `all_rc_zero`: `{summary_obj['all_rc_zero']}`")
    md.append(f"- **Exp 7 Physical / Cross-GPU Status**: `{exp7_audit['physical_cross_host_udp']}` ({exp7_audit['note']})\n")
    for sname, s_map in agg.items():
        md.append(f"\n## `{sname}`\n")
        md.append("| Config | VMAF | FPS | DMR | Age95 (ms) | QoE | TX CPU% | RX CPU% | VRAM TX/RX (MB) | Sched (ms) |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for lbl, x in s_map.items():
            age_s = f"{x['l_e2e_age_p95_ms']:.1f}" if x.get("l_e2e_age_p95_ms") is not None else "N/A"
            md.append(
                f"| {lbl} | {x['mean_vmaf']:.2f} | {x['playback_fps']:.2f} | {x['deadline_miss_rate']:.4f} | "
                f"{age_s} | {x['qoe']:+.4f} | {x['tx_cpu_pct']:.1f}% | {x['rx_cpu_pct']:.1f}% | "
                f"{x['tx_peak_vram_mb']:.0f}/{x['rx_peak_vram_mb']:.0f} | {x['sched_ms_total']:.2f} |"
            )
    (out_dir / "EXP7_EXP8_REPORT.md").write_text("\n".join(md) + "\n")
    print(f"EXP7/8 COMPLETE: {len(rows)} runs, all_audit_zero={summary_obj['all_audit_zero']}, all_rc_zero={summary_obj['all_rc_zero']}", flush=True)


def main() -> int:
    if sys.argv[1:2] == ["worker"]:
        worker_loop_e8(*sys.argv[2:])
        return 0
    if sys.argv[1:2] == ["connect"]:
        connect_e8(sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5]), sys.argv[6])
        return 0

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/rtc_eval/exp7_exp8_generality")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    run_suite(out, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

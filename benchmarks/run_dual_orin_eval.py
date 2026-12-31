"""Dual-Orin real-Ethernet tc/netem UDP live RTC evaluation suite (FP16, 1080p@30fps).

Physical two-device edge testbed completely independent of the H100 in the media data path:
  - Encoder / Sender  : Jetson AGX Orin 64GB MAXN (default 192.168.66.151, eno1)
  - Decoder / Receiver: Jetson Orin NX 16GB Super MAXN_SUPER (default 192.168.66.56, eno1)
  - Link shaping      : Real Linux kernel tc prio + u32 + netem (sch_netem.ko) on BOTH eno1
                        interfaces matching ONLY experimental UDP ports (19100 media + 19101
                        competing bursts); SSH, control TCP, and archive transfers stay unshaped.
  - Offline scoring   : Archived sender/receiver outputs are scored with canonical PyAV libvmaf
                        (`run_rtc_phase2_verify.score_session`) for exact paper metric parity.

Subcommands:
  rx-daemon  Run persistent warm FP16 decoder + reverse tc/netem daemon on receiver Orin (56).
  tx-daemon  Run persistent warm FP16 encoder + forward tc/netem daemon on sender Orin (151).
  run        Orchestrate dual-Orin evaluation stages (`smoke`, `cliffs`, `showcase_v2`, `ablation`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import random
import re
import select
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks import run_rtc_phase2_verify as p2v
from benchmarks import run_sec63_65_eval as sec63
from benchmarks import run_sumi_showcase_v2 as show_v2
from sumi.media import write_json
from sumi.network import BandwidthTrace

DEFAULT_TX_HOST = "192.168.66.151"
DEFAULT_RX_HOST = "192.168.66.56"
DEFAULT_TX_SSH = "fy151"
DEFAULT_RX_SSH = "orin56"
DEFAULT_TX_CTRL_PORT = 19251
DEFAULT_RX_CTRL_PORT = 19256
DEFAULT_MEDIA_PORT = 19100
DEFAULT_BURST_PORT = 19101
DEFAULT_IFACE = "eno1"
DEFAULT_BASE_RTT_MS = 0.61
DEFAULT_OUT = ROOT / "artifacts/dual_orin_fp16_eval_15fps"

TX_SHM_ROOT = Path("/dev/shm/sumi_orin_tx")
RX_SHM_ROOT = Path("/dev/shm/sumi_orin_rx")


# ---------------------------------------------------------------------------
# Persistent privileged tc helper (no /etc/sudoers modifications required)
# ---------------------------------------------------------------------------

_TC_HELPER_CODE = r"""
import json, subprocess, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("cmd") == "quit":
        print(json.dumps({"rc": 0}), flush=True)
        break
    args = req["args"]
    proc = subprocess.run(["tc", *args], capture_output=True, text=True)
    print(json.dumps({"rc": proc.returncode, "out": proc.stdout, "err": proc.stderr}), flush=True)
"""


class PrivilegedTcRunner:
    """Single long-lived `sudo python3` child executing only `tc ...` commands."""

    def __init__(self, sudo_password: str | None = None) -> None:
        cmd = ["sudo", "-n", sys.executable, "-u", "-c", _TC_HELPER_CODE]
        if sudo_password is not None:
            # Refresh sudo credential cache once without echoing password
            v = subprocess.run(
                ["sudo", "-S", "-p", "", "-v"],
                input=f"{sudo_password}\n",
                text=True,
                capture_output=True,
            )
            if v.returncode != 0:
                raise RuntimeError(f"sudo -v failed: {v.stderr.strip()}")
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdin is not None and self._proc.stdout is not None
        # Verify helper is responsive
        res = self.run(["-V"], check=True)
        if res["rc"] != 0:
            raise RuntimeError(f"tc helper failed healthcheck: {res}")

    def run(self, args: list[str], *, check: bool = True) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps({"args": args}) + "\n")
        self._proc.stdin.flush()
        raw = self._proc.stdout.readline()
        if not raw:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"tc helper died unexpectedly: {err}")
        res = json.loads(raw)
        if check and int(res["rc"]) != 0:
            raise RuntimeError(f"tc {' '.join(args)} failed (rc={res['rc']}): {res.get('err', '')}")
        return res

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                assert self._proc.stdin is not None
                self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=3.0)
            except Exception:
                self._proc.kill()


def _netem_args(
    action: str,
    dev: str,
    *,
    rate_mbps: float,
    one_way_ms: float,
    jitter_ms: float = 0.0,
    loss_pct: float = 0.0,
    burst_loss: tuple[float, float] | None = None,
    queue_ms: float = 80.0,
    parent: str = "1:3",
    handle: str = "30:",
) -> list[str]:
    rate_kbit = max(20, round(rate_mbps * 1000.0))
    bdp_pkts = round((rate_mbps * 1e6 / 8.0) * (queue_ms / 1000.0) / 1500.0)
    limit_pkts = max(20, min(2000, bdp_pkts))
    args = ["qdisc", action, "dev", dev, "parent", parent, "handle", handle, "netem"]
    if one_way_ms > 0.05:
        if jitter_ms > 0.05:
            args.extend(["delay", f"{one_way_ms:.2f}ms", f"{jitter_ms:.2f}ms", "distribution", "normal"])
        else:
            args.extend(["delay", f"{one_way_ms:.2f}ms"])
    if burst_loss is not None:
        p13, p31 = burst_loss
        args.extend(["loss", "state", f"{p13:.2f}%", f"{p31:.2f}%"])
    elif loss_pct > 0.0:
        args.extend(["loss", "random", f"{loss_pct:.3f}%"])
    args.extend(["rate", f"{rate_kbit}kbit", "limit", str(limit_pkts)])
    return args


def _setup_prio_u32(
    tc: PrivilegedTcRunner,
    dev: str,
    *,
    dst_ip: str,
    match_port: int,
    port_mask: int,
    direction: str,
) -> None:
    """Attach root prio qdisc (all default traffic -> unshaped Band 1:1) and match target UDP -> 1:3."""
    tc.run(["qdisc", "del", "dev", dev, "root"], check=False)
    tc.run([
        "qdisc", "add", "dev", dev, "root", "handle", "1:", "prio",
        "bands", "3", "priomap",
        "0", "0", "0", "0", "0", "0", "0", "0",
        "0", "0", "0", "0", "0", "0", "0", "0",
    ])
    tc.run([
        "qdisc", "add", "dev", dev, "parent", "1:3", "handle", "30:",
        "netem", "rate", "1000000kbit", "limit", "2000",
    ])
    port_field = "dport" if direction == "tx" else "sport"
    tc.run([
        "filter", "add", "dev", dev, "protocol", "ip", "parent", "1:0", "prio", "1", "u32",
        "match", "ip", "dst", f"{dst_ip}/32",
        "match", "ip", "protocol", "17", "0xff",
        "match", "ip", port_field, str(match_port), f"0x{port_mask:04x}",
        "flowid", "1:3",
    ])


def _read_netem_stats(tc: PrivilegedTcRunner, dev: str) -> dict[str, Any]:
    out = tc.run(["-s", "qdisc", "show", "dev", dev], check=True)["out"]
    # Extract only the `qdisc netem 30:` stanza
    block = ""
    capture = False
    for line in out.splitlines():
        if line.startswith("qdisc "):
            capture = "netem 30:" in line
        if capture:
            block += line + "\n"
    m_drop = re.search(r"dropped\s+(\d+)", block)
    m_over = re.search(r"overlimits\s+(\d+)", block)
    m_req = re.search(r"requeues\s+(\d+)", block)
    m_sent = re.search(r"Sent\s+(\d+)\s+bytes\s+(\d+)\s+pkt", block)
    return {
        "sent_bytes": int(m_sent.group(1)) if m_sent else 0,
        "sent_pkts": int(m_sent.group(2)) if m_sent else 0,
        "dropped": int(m_drop.group(1)) if m_drop else 0,
        "overlimits": int(m_over.group(1)) if m_over else 0,
        "requeues": int(m_req.group(1)) if m_req else 0,
        "raw": block.strip(),
    }


def _read_iface_stats(dev: str) -> dict[str, int]:
    info = json.loads(subprocess.check_output(["ip", "-s", "-j", "link", "show", "dev", dev], text=True))[0]
    s64 = info.get("stats64", info.get("stats", {}))
    tx = s64.get("tx", {})
    rx = s64.get("rx", {})
    return {
        "tx_bytes": int(tx.get("bytes", 0)),
        "rx_bytes": int(rx.get("bytes", 0)),
        "tx_packets": int(tx.get("packets", 0)),
        "rx_packets": int(rx.get("packets", 0)),
        "tx_dropped": int(tx.get("dropped", 0)),
        "rx_dropped": int(rx.get("dropped", 0)),
    }


# ---------------------------------------------------------------------------
# Simple newline-delimited JSON TCP helpers
# ---------------------------------------------------------------------------

def _send_json_line(conn: socket.socket, obj: dict[str, Any]) -> None:
    conn.sendall((json.dumps(obj) + "\n").encode("utf-8"))


def _recv_json_line(conn: socket.socket, timeout: float = 300.0) -> dict[str, Any]:
    conn.settimeout(timeout)
    buf = bytearray()
    while True:
        chunk = conn.recv(65536)
        if not chunk:
            raise ConnectionError("control peer closed connection")
        buf.extend(chunk)
        nl = buf.find(b"\n")
        if nl >= 0:
            return json.loads(buf[:nl].decode("utf-8"))


# ---------------------------------------------------------------------------
# Persistent FP16 neural worker subprocess (reused by both tx-daemon & rx-daemon)
# ---------------------------------------------------------------------------

def _resolve_local_video_path(job: dict[str, Any]) -> Path:
    rel = job.get("video_rel")
    if rel:
        return (ROOT / rel).resolve()
    return Path(job["video_path"]).resolve()


def _fp16_worker_loop(role: str, codec_key: str, address: str) -> None:
    from benchmarks.run_ld_p0 import WarmPeer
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
        compile_models = os.environ.get("SUMI_GRACE_COMPILE", "0") == "1"
        fast_cudnn = os.environ.get("SUMI_GRACE_FAST_CUDNN", "1") == "1"
        adaptive_res = os.environ.get("SUMI_GRACE_ADAPTIVE_RES", "0") == "1"
        grace_variant = os.environ.get("SUMI_GRACE_VARIANT", "lite")
        bank = GraceModelBank(
            "cuda:0", compile_models=compile_models, fast_cudnn=fast_cudnn, variant=grace_variant
        )
        bank.warmup(role=role, adaptive_resolution=adaptive_res)
        videos: dict[str, Any] = {}
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
            listener.bind(address)
            listener.listen()
            while True:
                control, _ = listener.accept()
                with control:
                    data, descriptors, _, _ = socket.recv_fds(control, 65536, 1)
                    if data == b"stop":
                        return
                    req = json.loads(data.decode("utf-8"))
                    job = req["job"]
                    out_dir = Path(req["out_dir"])
                    out_dir.mkdir(parents=True, exist_ok=True)
                    _seed(272026)
                    run_to = float(job.get("timeout_s", p2v.TIMEOUT))
                    try:
                        with socket.socket(fileno=descriptors[0]) as sock:
                            vpath = _resolve_local_video_path(job)
                            if role == "tx":
                                vkey = str(vpath)
                                if vkey not in videos:
                                    videos[vkey] = read_prepared(vpath)
                                run_grace_udp_sender(
                                    sock,
                                    bank,
                                    videos[vkey],
                                    delay_ms=int(job["delay_ms"]),
                                    initial_mbps=float(job["initial_mbps"]),
                                    output_dir=out_dir,
                                    timeout=run_to,
                                    gop_frames=int(job.get("gop_frames", 129)),
                                    adaptive_resolution=adaptive_res,
                                )
                            else:
                                meta = read_prepared_metadata(vpath)
                                run_grace_udp_receiver(
                                    sock,
                                    bank,
                                    width=int(meta["width"]),
                                    height=int(meta["height"]),
                                    fps=float(meta["fps"]),
                                    pts_us=[int(x) for x in meta["pts_us"]],
                                    delay_ms=int(job["delay_ms"]),
                                    output_dir=out_dir,
                                    timeout=run_to,
                                )
                        control.sendall(b"ok")
                    except Exception as exc:
                        import traceback
                        err_msg = f"err:{exc}\n{traceback.format_exc()}"
                        control.sendall(err_msg.encode("utf-8")[:60000])

    audit = rt.ReceiverReadAudit() if role == "rx" else None
    sample_method = {"native_ld": "Native-MAE", "pht_ld_bi_split_kref8": "Sumi"}[codec_key]
    cfg0 = p2v.build_config({
        "method": sample_method,
        "variant": "fp16",
        "initial_mbps": 4.0,
        "delay_ms": 200,
    })
    _seed(cfg0.seed)
    start = time.monotonic()
    codec = rt.build_backend(cfg0.codec)
    videos: dict[str, Any] = {}
    if role == "tx":
        peer = codec.create_encoder()
        rt._warmup_live_cuda_codec(cfg0, codec, encoder=peer)
        # Pre-capture per-QP CUDA graphs for all 56 QPs (8..63) to avoid ~80ms cold spikes on Orin
        from sumi.backends.contracts import FrameBatch
        b0 = FrameBatch(np.zeros((1, 3, 1080, 1920), dtype=np.uint8), (0,), (0,))
        b1 = FrameBatch(np.zeros((1, 3, 1080, 1920), dtype=np.uint8), (1,), (66_667,))
        for wqp in range(8, 64):
            peer.encode(b0, qp=wqp, force_intra=True)
            if codec_key.startswith("pht"):
                peer.encode(b1, qp=wqp, force_intra=False, reference_stage=4)
            else:
                peer.encode(b1, qp=wqp, force_intra=False)
            peer.reset()
        import torch as _t
        _t.cuda.synchronize()
    else:
        peer = codec.create_decoder()
        rt._warmup_live_cuda_codec(cfg0, codec, decoder=peer)
        from sumi.backends.contracts import FrameBatch
        b0 = FrameBatch(np.zeros((1, 3, 1080, 1920), dtype=np.uint8), (0,), (0,))
        b1 = FrameBatch(np.zeros((1, 3, 1080, 1920), dtype=np.uint8), (1,), (66_667,))
        tmp_enc = codec.create_encoder()
        try:
            for wqp in range(8, 64):
                u0 = tmp_enc.encode(b0, qp=wqp, force_intra=True)
                if codec_key.startswith("pht"):
                    u1 = tmp_enc.encode(b1, qp=wqp, force_intra=False, reference_stage=4)
                    peer.decode_fragment(u0.descriptor, 0, u0.payload, 1, render=True)
                    peer.retire(u0.descriptor.unit_id)
                    o1 = u1.descriptor.end_offset(1)
                    o4 = u1.descriptor.end_offset(4)
                    peer.decode_fragment(u1.descriptor, 0, u1.payload[:o1], 1, render=False)
                    peer.decode_fragment(u1.descriptor, o1, u1.payload[o1:o4], 4, render=False)
                    peer.decode_fragment(u1.descriptor, o4, u1.payload[o4:], 8, render=True)
                    peer.retire(u1.descriptor.unit_id)
                else:
                    u1 = tmp_enc.encode(b1, qp=wqp, force_intra=False)
                    peer.decode_fragment(u0.descriptor, 0, u0.payload, 1, render=True)
                    peer.retire(u0.descriptor.unit_id)
                    peer.decode_fragment(u1.descriptor, 0, u1.payload, 1, render=True)
                    peer.retire(u1.descriptor.unit_id)
                tmp_enc.reset()
                peer.reset()
        finally:
            tmp_enc.close()
            del tmp_enc
        import torch as _t
        _t.cuda.synchronize()
    prior_src = p2v.CODEC_WORKERS[codec_key]["prior"]
    prior = prior_src
    if prior_src is not None and role == "tx":
        from dataclasses import asdict
        doc = json.loads(Path(prior_src).read_bytes())
        orig_c = doc.get("codec", {})
        cur_c = json.loads(json.dumps(asdict(codec.identity)))
        if (
            orig_c.get("backend") != cur_c.get("backend")
            or orig_c.get("upstream_commit") != cur_c.get("upstream_commit")
            or orig_c.get("weights_sha256") != cur_c.get("weights_sha256")
        ):
            raise ValueError(f"FP16 prior weight mismatch: {orig_c} vs {cur_c}")
        doc["codec"] = cur_c
        prior = Path(address).parent / f"fp16_prior_{codec_key}.json"
        prior.write_text(json.dumps(doc), encoding="utf-8")
    load_ms = 1000.0 * (time.monotonic() - start)

    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        listener.bind(address)
        listener.listen()
        while True:
            control, _ = listener.accept()
            with control:
                data, descriptors, _, _ = socket.recv_fds(control, 65536, 1)
                if data == b"stop":
                    peer.close()
                    return
                req = json.loads(data.decode("utf-8"))
                job = req["job"]
                out_dir = Path(req["out_dir"])
                out_dir.mkdir(parents=True, exist_ok=True)
                cfg = p2v.build_config({**job, "variant": "fp16"})
                _seed(cfg.seed)
                run_to = float(job.get("timeout_s", p2v.TIMEOUT))
                try:
                    with socket.socket(fileno=descriptors[0]) as sock:
                        if role == "tx":
                            vpath = _resolve_local_video_path(job)
                            vkey = str(vpath)
                            if vkey not in videos:
                                videos[vkey] = rt.read_prepared(vpath)
                            video = videos[vkey]
                            hello = rt.make_hello(cfg, codec, None, video)
                            sched = rt.scheduler_for(cfg, prior, None, hello=hello)
                            tx = rt.StreamSender(hello, cfg, sched)
                            UdpSenderRuntime(
                                cfg, sock, tx, video=video, encoder=WarmPeer(peer),
                                timeout=run_to, output=out_dir,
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
                                cfg, sock, peer_addr, rx, out_dir, hello, run_to, load_ms, audit=audit
                            ).run(hbytes)
                    control.sendall(b"ok")
                except Exception as exc:
                    import traceback
                    err_msg = f"err:{exc}\n{traceback.format_exc()}"
                    control.sendall(err_msg.encode("utf-8")[:60000])


def _start_local_workers(
    stack: ExitStack, scratch: Path, role: str, codec_keys: tuple[str, ...]
) -> dict[str, str]:
    addrs: dict[str, str] = {}
    for ck in codec_keys:
        addr = str(scratch / f"fp16_{ck}_{role}.sock")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = f"{ROOT}:{ROOT / 'src'}:{env.get('SUMI_EXTENSION_DIR', '')}:{env.get('PYTHONPATH', '')}"
        proc = subprocess.Popen(
            [sys.executable, __file__, "fp16-worker", role, ck, addr],
            env=env,
        )
        addrs[ck] = addr

        def _stop(p: subprocess.Popen = proc, a: str = addr) -> None:
            if p.poll() is None:
                try:
                    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as s:
                        s.settimeout(5.0)
                        s.connect(a)
                        socket.send_fds(s, [b"stop"], [])
                except Exception:
                    pass
                try:
                    p.wait(timeout=15.0)
                except subprocess.TimeoutExpired:
                    p.kill()
            Path(a).unlink(missing_ok=True)

        stack.callback(_stop)

        # Wait sequentially per worker so CUDA graph capture / cuDNN benchmark never race on one GPU
        deadline = time.monotonic() + 240.0
        while not Path(addr).exists():
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"FP16 worker failed to start: {addr} (rc={proc.poll()})")
            time.sleep(0.1)
    return addrs


def _dispatch_worker_fd(addr: str, sock: socket.socket, payload: dict[str, Any]) -> None:
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as ctrl:
        ctrl.connect(addr)
        socket.send_fds(ctrl, [json.dumps(payload).encode("utf-8")], [sock.fileno()])
        reply = ctrl.recv(65536)
    if reply != b"ok":
        raise RuntimeError(f"worker error ({addr}): {reply.decode('utf-8', errors='replace')}")


# ---------------------------------------------------------------------------
# Receiver daemon (runs on Orin NX Super 192.168.66.56)
# ---------------------------------------------------------------------------

def _burst_sink_thread(bind_ip: str, port: int, stop_ev: threading.Event, stats: dict[str, int]) -> None:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)
    s.bind((bind_ip, port))
    s.settimeout(0.1)
    rx_b = 0
    rx_p = 0
    try:
        while not stop_ev.is_set():
            try:
                data, _ = s.recvfrom(4096)
                rx_b += len(data)
                rx_p += 1
            except socket.timeout:
                continue
    finally:
        s.close()
        stats["rx_bytes"] = rx_b
        stats["rx_pkts"] = rx_p


def run_rx_daemon(args: argparse.Namespace) -> int:
    tc = PrivilegedTcRunner(os.environ.get("ORIN_RX_SUDO_PW"))
    RX_SHM_ROOT.mkdir(parents=True, exist_ok=True)
    codec_keys = tuple(k for k in args.codecs.split(",") if k)
    with ExitStack() as stack:
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="sumi_orin_rx_")))
        stack.callback(lambda: (tc.run(["qdisc", "del", "dev", args.iface, "root"], check=False), tc.close()))
        _setup_prio_u32(
            tc, args.iface, dst_ip=args.tx_ip,
            match_port=args.media_port, port_mask=0xFFFF, direction="rx",
        )
        worker_addrs = _start_local_workers(stack, scratch, "rx", codec_keys) if codec_keys else {}

        srv = socket.create_server((args.bind_ip, args.ctrl_port))
        stack.callback(srv.close)
        print(
            json.dumps({"event": "rx_daemon_ready", "ip": args.bind_ip, "ctrl_port": args.ctrl_port, "codecs": list(codec_keys)}),
            flush=True,
        )

        while True:
            conn, _ = srv.accept()
            with conn:
                req = _recv_json_line(conn, timeout=30.0)
                cmd = req.get("cmd")
                if cmd == "ping":
                    _send_json_line(conn, {"ok": True, "codecs": list(codec_keys)})
                    continue
                if cmd == "shutdown":
                    _send_json_line(conn, {"ok": True})
                    return 0
                if cmd != "run_session":
                    _send_json_line(conn, {"ok": False, "error": f"unknown cmd {cmd}"})
                    continue

                job = req["job"]
                sid = str(req["session_id"])
                media_port = int(req.get("media_port", args.media_port))
                burst_port = int(req.get("burst_port", args.burst_port))
                base_rtt = float(req.get("base_rtt_ms", DEFAULT_BASE_RTT_MS))
                sess_root = RX_SHM_ROOT / sid
                rx_dir = sess_root / "receiver"
                rx_dir.mkdir(parents=True, exist_ok=True)

                # Configure symmetric reverse feedback netem (100 Mbps, RTT/2, 0% loss)
                rev_delay = max(0.0, float(job["rtt_ms"]) / 2.0 - base_rtt / 2.0)
                tc.run(_netem_args(
                    "change", args.iface, rate_mbps=100.0, one_way_ms=rev_delay,
                    jitter_ms=0.0, loss_pct=0.0, queue_ms=80.0,
                ))

                stop_burst = threading.Event()
                burst_stats: dict[str, int] = {}
                burst_th = None
                if job.get("burst_cross_traffic"):
                    burst_th = threading.Thread(
                        target=_burst_sink_thread,
                        args=(args.bind_ip, burst_port, stop_burst, burst_stats),
                        daemon=True,
                    )
                    burst_th.start()

                rx_rc = 0
                err_txt = ""
                try:
                    if job["runner"] == "neural":
                        ck = job["codec_key"]
                        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
                        sock.bind((args.bind_ip, media_port))
                        try:
                            _send_json_line(conn, {"ready": True, "port": media_port})
                            _dispatch_worker_fd(
                                worker_addrs[ck], sock, {"job": job, "out_dir": str(rx_dir)}
                            )
                        finally:
                            sock.close()
                    else:
                        kind = p2v.METHOD_SPECS[job["method"]]["h264_kind"]
                        ready_f = sess_root / "ready.json"
                        ready_f.unlink(missing_ok=True)
                        vpath = _resolve_local_video_path(job)
                        h264_to = int(max(120, job.get("timeout_s", 120)))
                        proc = subprocess.Popen([
                            sys.executable, "-m", "benchmarks.baselines.realtime_traditional",
                            "udp-receiver",
                            "--kind", kind,
                            "--host", args.bind_ip,
                            "--port", str(media_port),
                            "--ready-file", str(ready_f),
                            "--video", str(vpath),
                            "--delay-ms", str(job["delay_ms"]),
                            "--output", str(rx_dir),
                            "--timeout", str(h264_to),
                        ])
                        dl = time.monotonic() + 30.0
                        while not ready_f.exists():
                            if proc.poll() is not None:
                                raise RuntimeError(f"h264 rx exited early rc={proc.returncode}")
                            if time.monotonic() > dl:
                                proc.kill()
                                raise TimeoutError("h264 rx ready_file timed out")
                            time.sleep(0.02)
                        _send_json_line(conn, {"ready": True, "port": media_port})
                        rx_rc = proc.wait(timeout=h264_to + 30.0)
                        if rx_rc != 0:
                            err_txt = f"h264 rx exited with rc={rx_rc}"
                except Exception as exc:
                    rx_rc = 1
                    err_txt = str(exc)
                finally:
                    if burst_th is not None:
                        stop_burst.set()
                        burst_th.join(timeout=2.0)
                    tc.run(_netem_args(
                        "change", args.iface, rate_mbps=1000.0, one_way_ms=0.0, queue_ms=80.0
                    ), check=False)

                _send_json_line(conn, {
                    "done": True,
                    "rx_rc": rx_rc,
                    "error": err_txt,
                    "rx_dir": str(rx_dir),
                    "burst_sink": burst_stats,
                })


# ---------------------------------------------------------------------------
# Sender daemon (runs on AGX Orin 64GB 192.168.66.151)
# ---------------------------------------------------------------------------

def _burst_sender_thread(
    dst_ip: str,
    burst_port: int,
    bursts: list[dict[str, Any]],
    stop_ev: threading.Event,
    stats: dict[str, int],
) -> None:
    ordered = sorted(bursts, key=lambda b: float(b["start_s"]))
    t0 = time.monotonic()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 2 * 1024 * 1024)
    pkt = b"X" * 1200
    sent_bytes = 0
    try:
        for b in ordered:
            st = float(b["start_s"])
            dur = float(b["duration_s"])
            mbps = float(b.get("rate_mbps", b.get("mbps", 0.0)))
            if dur <= 0 or mbps <= 0:
                continue
            while not stop_ev.is_set():
                now = time.monotonic() - t0
                if now >= st:
                    break
                time.sleep(min(0.005, st - now))
            if stop_ev.is_set():
                break
            end_t = st + dur
            bps = mbps * 125_000.0
            next_send = time.monotonic() - t0
            while not stop_ev.is_set():
                cur = time.monotonic() - t0
                if cur >= end_t:
                    break
                if next_send > cur:
                    time.sleep(min(0.002, next_send - cur))
                    continue
                sock.sendto(pkt, (dst_ip, burst_port))
                sent_bytes += len(pkt)
                next_send = max(cur - 0.002, next_send) + len(pkt) / bps
    finally:
        sock.close()
        stats["bytes"] = sent_bytes


def run_tx_daemon(args: argparse.Namespace) -> int:
    tc = PrivilegedTcRunner(os.environ.get("ORIN_TX_SUDO_PW"))
    TX_SHM_ROOT.mkdir(parents=True, exist_ok=True)
    codec_keys = tuple(k for k in args.codecs.split(",") if k)
    with ExitStack() as stack:
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="sumi_orin_tx_")))
        stack.callback(lambda: (tc.run(["qdisc", "del", "dev", args.iface, "root"], check=False), tc.close()))
        _setup_prio_u32(
            tc, args.iface, dst_ip=args.rx_ip,
            match_port=args.media_port, port_mask=0xFFFE, direction="tx",
        )
        worker_addrs = _start_local_workers(stack, scratch, "tx", codec_keys) if codec_keys else {}

        srv = socket.create_server((args.bind_ip, args.ctrl_port))
        stack.callback(srv.close)
        print(
            json.dumps({"event": "tx_daemon_ready", "ip": args.bind_ip, "ctrl_port": args.ctrl_port, "codecs": list(codec_keys)}),
            flush=True,
        )

        while True:
            conn, _ = srv.accept()
            with conn:
                req = _recv_json_line(conn, timeout=30.0)
                cmd = req.get("cmd")
                if cmd == "ping":
                    _send_json_line(conn, {"ok": True, "codecs": list(codec_keys)})
                    continue
                if cmd == "shutdown":
                    _send_json_line(conn, {"ok": True})
                    return 0
                if cmd != "run_session":
                    _send_json_line(conn, {"ok": False, "error": f"unknown cmd {cmd}"})
                    continue

                job = req["job"]
                sid = str(req["session_id"])
                rx_ip = str(req.get("rx_ip", args.rx_ip))
                media_port = int(req.get("media_port", args.media_port))
                burst_port = int(req.get("burst_port", args.burst_port))
                base_rtt = float(req.get("base_rtt_ms", DEFAULT_BASE_RTT_MS))
                trace_text = req.get("trace_text")

                sess_root = TX_SHM_ROOT / sid
                tx_dir = sess_root / "sender"
                tx_dir.mkdir(parents=True, exist_ok=True)
                ledger_out = sess_root / "net_ledger.json"

                if trace_text is not None:
                    tr_file = sess_root / "trace.txt"
                    tr_file.write_text(trace_text, encoding="utf-8")
                    trace = BandwidthTrace.from_swift(tr_file, ROOT / "third_party/swift")
                elif job.get("trace_rel"):
                    trace = BandwidthTrace.from_swift(ROOT / job["trace_rel"], ROOT / "third_party/swift")
                else:
                    trace = BandwidthTrace.constant(float(job["constant_mbps"]))

                one_way = max(0.0, float(job["rtt_ms"]) / 2.0 - base_rtt / 2.0)
                jitter = float(job.get("jitter_ms", 0.0)) / 2.0
                loss_pct = float(job.get("loss_pct", 0.0))
                burst_loss = tuple(job["burst_loss"]) if job.get("burst_loss") else None
                queue_ms = float(job.get("queue_ms", 80.0))
                phase_offset_s = max(0.0, float(job.get("phase_offset_s", 0.0)))
                bursts = job.get("burst_cross_traffic") or []

                init_rate = float(trace.rate_and_boundary(phase_offset_s)[0]) * 8.0 / 1e6
                tc.run(_netem_args(
                    "change", args.iface, rate_mbps=init_rate, one_way_ms=one_way,
                    jitter_ms=jitter, loss_pct=loss_pct, burst_loss=burst_loss, queue_ms=queue_ms,
                ))
                tc_before = _read_netem_stats(tc, args.iface)
                if_before = _read_iface_stats(args.iface)

                tx_done_ev = threading.Event()
                tx_state: dict[str, Any] = {"rc": 0, "error": ""}

                def _run_tx_worker() -> None:
                    try:
                        # Symmetrically warm OS page cache for source video before timed session starts
                        # (avoids cold eMMC page-fault jitter for both neural and H.264 encoders on Orin).
                        vpath_pre = _resolve_local_video_path(job)
                        for fname in ("frames.rgb", "frames.npy"):
                            fp = vpath_pre / fname
                            if fp.is_file():
                                try:
                                    with fp.open("rb") as fobj:
                                        os.posix_fadvise(fobj.fileno(), 0, 0, os.POSIX_FADV_WILLNEED)
                                except OSError:
                                    pass
                        if job["runner"] == "neural":
                            ck = job["codec_key"]
                            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
                            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
                            sock.connect((rx_ip, media_port))
                            try:
                                _dispatch_worker_fd(
                                    worker_addrs[ck], sock, {"job": job, "out_dir": str(tx_dir)}
                                )
                            finally:
                                sock.close()
                        else:
                            kind = p2v.METHOD_SPECS[job["method"]]["h264_kind"]
                            vpath = _resolve_local_video_path(job)
                            h264_to = int(max(120, job.get("timeout_s", 120)))
                            cmd_tx = [
                                sys.executable, "-m", "benchmarks.baselines.realtime_traditional",
                                "udp-sender",
                                "--kind", kind,
                                "--host", rx_ip,
                                "--port", str(media_port),
                                "--video", str(vpath),
                                "--delay-ms", str(job["delay_ms"]),
                                "--initial-mbps", str(job["initial_mbps"]),
                                "--output", str(tx_dir),
                                "--timeout", str(h264_to),
                            ]
                            if job.get("gop_frames") is not None:
                                cmd_tx.extend(["--keyint", str(int(job["gop_frames"]))])
                            proc = subprocess.run(cmd_tx, capture_output=True, text=True, timeout=h264_to + 30.0)
                            if proc.returncode != 0:
                                tx_state["rc"] = proc.returncode
                                tx_state["error"] = (proc.stderr or proc.stdout)[-2000:]
                    except Exception as exc:
                        tx_state["rc"] = 1
                        tx_state["error"] = str(exc)
                    finally:
                        tx_done_ev.set()

                tx_th = threading.Thread(target=_run_tx_worker, daemon=True)
                tx_th.start()

                # Wait for media_clock.json (neural) so trace replay aligns with media t=0
                if job["runner"] == "neural":
                    mc_path = tx_dir / "media_clock.json"
                    dl = time.monotonic() + 30.0
                    while not tx_done_ev.is_set() and time.monotonic() < dl:
                        if mc_path.is_file():
                            break
                        time.sleep(0.002)

                t_start = time.monotonic()
                stop_burst = threading.Event()
                burst_stats: dict[str, int] = {"bytes": 0}
                burst_th = None
                if bursts:
                    burst_th = threading.Thread(
                        target=_burst_sender_thread,
                        args=(rx_ip, burst_port, bursts, stop_burst, burst_stats),
                        daemon=True,
                    )
                    burst_th.start()

                cur_rate = init_rate
                rate_updates = 0
                rate_history: list[list[float]] = [[0.0, round(init_rate, 3)]]
                timeout_s = float(job.get("timeout_s", p2v.TIMEOUT))

                while not tx_done_ev.is_set():
                    elapsed = time.monotonic() - t_start
                    if elapsed > timeout_s + 20.0:
                        tx_state["rc"] = 124
                        tx_state["error"] = "tx timeout"
                        break
                    target_rate = float(trace.rate_and_boundary(elapsed + phase_offset_s)[0]) * 8.0 / 1e6
                    if abs(target_rate - cur_rate) / max(cur_rate, 0.05) > 0.01:
                        tc.run(_netem_args(
                            "change", args.iface, rate_mbps=target_rate, one_way_ms=one_way,
                            jitter_ms=jitter, loss_pct=loss_pct, burst_loss=burst_loss, queue_ms=queue_ms,
                        ))
                        cur_rate = target_rate
                        rate_updates += 1
                        rate_history.append([round(elapsed, 3), round(target_rate, 3)])
                    time.sleep(0.01)

                tx_th.join(timeout=5.0)
                if burst_th is not None:
                    stop_burst.set()
                    burst_th.join(timeout=2.0)

                tc_after = _read_netem_stats(tc, args.iface)
                if_after = _read_iface_stats(args.iface)
                tc.run(_netem_args(
                    "change", args.iface, rate_mbps=1000.0, one_way_ms=0.0, queue_ms=80.0
                ), check=False)

                ledger = {
                    "testbed": "dual_orin_wired_fp16",
                    "tx_host": args.bind_ip,
                    "rx_host": rx_ip,
                    "iface": args.iface,
                    "base_rtt_ms": base_rtt,
                    "rtt_ms": float(job["rtt_ms"]),
                    "one_way_netem_ms": round(one_way, 3),
                    "jitter_ms": float(job.get("jitter_ms", 0.0)),
                    "loss_pct": loss_pct,
                    "burst_loss": list(burst_loss) if burst_loss else None,
                    "queue_ms": queue_ms,
                    "phase_offset_s": phase_offset_s,
                    "rate_updates": rate_updates,
                    "rate_history": rate_history,
                    "competing_udp_burst_bytes": int(burst_stats.get("bytes", 0)),
                    "netem_sent_bytes": tc_after["sent_bytes"] - tc_before["sent_bytes"],
                    "netem_sent_pkts": tc_after["sent_pkts"] - tc_before["sent_pkts"],
                    "tc_dropped": tc_after["dropped"] - tc_before["dropped"],
                    "tc_overlimits": tc_after["overlimits"] - tc_before["overlimits"],
                    "tc_requeues": tc_after["requeues"] - tc_before["requeues"],
                    "iface_tx_bytes": if_after["tx_bytes"] - if_before["tx_bytes"],
                    "iface_rx_bytes": if_after["rx_bytes"] - if_before["rx_bytes"],
                    "tx_rc": int(tx_state["rc"]),
                    "rx_rc": 0,  # updated by orchestrator once rx completes
                    "tx_error": tx_state["error"],
                }
                write_json(ledger_out, ledger)
                _send_json_line(conn, {
                    "done": True,
                    "tx_rc": int(tx_state["rc"]),
                    "error": tx_state["error"],
                    "tx_dir": str(sess_root),
                })


# ---------------------------------------------------------------------------
# Orchestrator (builds stages, manages daemons, pulls & scores sessions)
# ---------------------------------------------------------------------------

def _build_stage_jobs(
    stage: str,
    out_root: Path,
    *,
    fps: int = 15,
    delay_offset_ms: int = 0,
    max_blocks: int | None = None,
) -> list[dict[str, Any]]:
    if stage == "smoke":
        jobs = sec63.stage_jobs("cliffs")
        picked = [j for j in jobs if j["group"] == "cliff_4p5to0p9/Jockey"]
    elif stage == "cliffs":
        picked = sec63.stage_jobs("cliffs")
    elif stage == "ablation":
        picked = sec63.stage_jobs("ablation")
    elif stage in ("showcase_v2", "showcase_v2_primary3", "showcase_v2_5m", "smoke_cat3"):
        if stage == "smoke_cat3":
            blocks = show_v2.build_blocks(
                out_root,
                scenarios_filter=("S4_shared_wifi_microburst_150ms",),
                videos=("ReadySteadyGo",),
            )
        else:
            vids = show_v2.PRIMARY_VIDEOS if stage == "showcase_v2_primary3" else show_v2.ALL_VIDEOS
            blocks = show_v2.build_blocks(out_root, videos=vids)
        rng = random.Random(20261229 + 99)
        rng.shuffle(blocks)
        include_grace = stage in ("showcase_v2_5m", "smoke_cat3")
        picked = []
        for b in blocks:
            ms = ["Sumi", "Native-MAE", "H264_MAE_Style", "H264_WebRTC_GCC"]
            if include_grace:
                ms.append("GRACE_WebRTC")
            rng.shuffle(ms)
            for m in ms:
                spec = p2v.METHOD_SPECS[m]
                entry = {
                    **b,
                    "stage": stage,
                    "method": m,
                    "runner": spec["runner"],
                    "codec_key": spec.get("codec_key", "h264"),
                    "variant": "fp16",
                }
                if m == "GRACE_WebRTC":
                    entry["gop_frames"] = 129
                picked.append(entry)
    else:
        raise ValueError(f"Unknown stage {stage!r}")

    if max_blocks is not None:
        seen_groups: list[str] = []
        for j in picked:
            if j["group"] not in seen_groups:
                seen_groups.append(j["group"])
        keep = set(seen_groups[:max_blocks])
        picked = [j for j in picked if j["group"] in keep]

    for j in picked:
        j["stage"] = stage
        j["variant"] = "fp16"
        j["eval_fps"] = int(fps)
        j["base_delay_ms"] = int(j["delay_ms"])
        j["delay_offset_ms"] = int(delay_offset_ms)
        j["delay_ms"] = int(j["delay_ms"]) + int(delay_offset_ms)
        if int(fps) == 15:
            j["video_path"] = str((ROOT / "artifacts/data_15fps" / j["video"]).resolve())
            if j["runner"] == "neural" and j.get("gop_frames") is None:
                j["gop_frames"] = 65
    return picked


def _rel_under_root(path_str: str | None) -> str | None:
    if not path_str:
        return None
    p = Path(path_str).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return None


def _start_remote_daemon(
    stack: ExitStack,
    ssh_alias: str,
    role: str,
    bind_ip: str,
    peer_ip: str,
    ctrl_port: int,
    iface: str,
    codecs: list[str],
    sudo_env_name: str,
    sudo_pw: str,
) -> None:
    # Kill any leftover daemon or worker holding media/control ports cleanly first
    subprocess.run(
        [
            "ssh", "-o", "BatchMode=yes", ssh_alias,
            f"pkill -9 -f '[r]un_dual_orin_eval.py {role}-daemon' 2>/dev/null || true; "
            f"pkill -9 -f '[r]un_dual_orin_eval.py fp16-worker {role}' 2>/dev/null || true; "
            f"pkill -9 -f '[r]ealtime_traditional udp-' 2>/dev/null || true; sleep 0.3",
        ],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    peer_flag = "--rx-ip" if role == "tx" else "--tx-ip"
    grace_variant = os.environ.get("SUMI_GRACE_VARIANT", "lite")
    grace_adaptive_res = os.environ.get("SUMI_GRACE_ADAPTIVE_RES", "0")
    grace_fast_cudnn = os.environ.get("SUMI_GRACE_FAST_CUDNN", "1")
    grace_compile = os.environ.get("SUMI_GRACE_COMPILE", "0")
    remote_cmd = (
        f"set -euo pipefail; "
        f"source ~/AdaptiveTokStream/env_orin.sh; "
        f"cd ~/AdaptiveTokStream; "
        f"export {sudo_env_name}={shlex.quote(sudo_pw)}; "
        f"export SUMI_GRACE_VARIANT={shlex.quote(grace_variant)}; "
        f"export SUMI_GRACE_ADAPTIVE_RES={shlex.quote(grace_adaptive_res)}; "
        f"export SUMI_GRACE_FAST_CUDNN={shlex.quote(grace_fast_cudnn)}; "
        f"export SUMI_GRACE_COMPILE={shlex.quote(grace_compile)}; "
        f"exec .venv/bin/python -u benchmarks/run_dual_orin_eval.py {role}-daemon "
        f"--bind-ip {bind_ip} {peer_flag} {peer_ip} --ctrl-port {ctrl_port} "
        f"--iface {iface} --codecs {','.join(codecs)}"
    )
    log_path = Path(tempfile.gettempdir()) / f"dual_orin_{role}_daemon.log"
    log_f = log_path.open("w")
    proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", ssh_alias, remote_cmd],
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )

    def _cleanup() -> None:
        try:
            with socket.create_connection((bind_ip, ctrl_port), timeout=5.0) as s:
                _send_json_line(s, {"cmd": "shutdown"})
                _recv_json_line(s, timeout=10.0)
        except Exception:
            pass
        try:
            proc.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()

    stack.callback(_cleanup)

    deadline = time.monotonic() + 420.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log_f.flush()
            raise RuntimeError(
                f"{role}-daemon on {ssh_alias} exited early (rc={proc.returncode}):\n"
                f"{log_path.read_text(errors='replace')[-2000:]}"
            )
        try:
            with socket.create_connection((bind_ip, ctrl_port), timeout=2.0) as s:
                _send_json_line(s, {"cmd": "ping"})
                rep = _recv_json_line(s, timeout=5.0)
                if rep.get("ok"):
                    print(f"[DUAL-ORIN] {role}-daemon ready on {bind_ip}:{ctrl_port} (codecs={rep.get('codecs')})", flush=True)
                    return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(f"{role}-daemon on {ssh_alias} timed out; log: {log_path}")


def _pull_dir_zstd(ssh_alias: str, remote_dir: str, local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    # Stream compressed tar directly over Gigabit LAN without writing temp archive on Orin
    p_ssh = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", ssh_alias, f"tar -C {shlex.quote(remote_dir)} -cf - . | zstd -1 -T4 -q -c"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    p_dec = subprocess.Popen(
        ["zstd", "-d", "-q", "-c"],
        stdin=p_ssh.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert p_ssh.stdout is not None
    p_ssh.stdout.close()
    p_tar = subprocess.Popen(
        ["tar", "-C", str(local_dir), "-xf", "-"],
        stdin=p_dec.stdout,
        stderr=subprocess.PIPE,
    )
    assert p_dec.stdout is not None
    p_dec.stdout.close()
    _, tar_err = p_tar.communicate(timeout=180.0)
    _, dec_err = p_dec.communicate(timeout=30.0)
    _, ssh_err = p_ssh.communicate(timeout=30.0)
    if p_ssh.returncode != 0 or p_dec.returncode != 0 or p_tar.returncode != 0:
        raise RuntimeError(
            f"pull {ssh_alias}:{remote_dir} failed: ssh={p_ssh.returncode} ({ssh_err.decode(errors='replace')}), "
            f"zstd={p_dec.returncode} ({dec_err.decode(errors='replace')}), tar={p_tar.returncode} ({tar_err.decode(errors='replace')})"
        )


def _session_valid(folder: Path, job: dict[str, Any]) -> bool:
    mp = folder / "metrics.json"
    if not mp.is_file():
        return False
    try:
        m = json.loads(mp.read_bytes())
        v = m.get("mean_vmaf", m.get("vmaf"))
        return (
            m.get("method") == job["method"]
            and m.get("audit_zero_reads") is True
            and v is not None
            and float(v) >= 0.0
        )
    except Exception:
        return False


def _summarize_stage(out_root: Path, stage: str, jobs: list[dict[str, Any]]) -> dict[str, Any]:
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_group: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for j in jobs:
        folder = out_root / stage / j["group"] / j["method"]
        mp = folder / "metrics.json"
        if not mp.is_file():
            continue
        m = json.loads(mp.read_bytes())
        by_method[j["method"]].append(m)
        by_group[j["group"]][j["method"]] = m

    summary: dict[str, Any] = {"stage": stage, "methods": {}, "paired_vs_sumi": {}, "groups": len(by_group)}
    fps_lbl = jobs[0].get("eval_fps", 15) if jobs else 15
    off_lbl = jobs[0].get("delay_offset_ms", 0) if jobs else 0
    print(f"\n=== DUAL-ORIN FP16 1080p@{fps_lbl}fps (delay+{off_lbl}ms) SUMMARY: {stage} ({len(by_group)} blocks) ===", flush=True)
    print(f"{'Method':<18} {'N':>3} {'VMAF':>7} {'QoE':>8} {'DMR%':>7} {'SR%':>7} {'Age95':>8} {'Mbps':>6} {'EncMs':>7} {'DecMs':>7}", flush=True)
    for method in sorted(by_method):
        rows = by_method[method]
        vmaf = float(np.mean([r.get("mean_vmaf", r.get("vmaf", 0.0)) for r in rows]))
        qoe = float(np.mean([r["qoe"] for r in rows]))
        dmr = 100.0 * float(np.mean([r["deadline_miss_rate"] for r in rows]))
        sr = 100.0 * float(np.mean([r["stall_ratio"] for r in rows]))
        ages = [
            r.get("l_e2e_age_p95_ms", r.get("age95"))
            for r in rows
            if r.get("l_e2e_age_p95_ms", r.get("age95")) is not None
        ]
        age95 = float(np.mean(ages)) if ages else float("nan")
        mbps = float(np.mean([r.get("actual_sent_mbps", r.get("bitrate_mbps", 0.0)) for r in rows]))
        encs = [r.get("mean_encode_ms") for r in rows if r.get("mean_encode_ms") is not None]
        decs = [r.get("mean_decode_ms") for r in rows if r.get("mean_decode_ms") is not None]
        enc_m = float(np.mean(encs)) if encs else float("nan")
        dec_m = float(np.mean(decs)) if decs else float("nan")
        summary["methods"][method] = {
            "n": len(rows),
            "vmaf": round(vmaf, 2),
            "qoe": round(qoe, 4),
            "dmr_pct": round(dmr, 2),
            "sr_pct": round(sr, 2),
            "age95_ms": round(age95, 1) if np.isfinite(age95) else None,
            "bitrate_mbps": round(mbps, 2),
            "mean_encode_ms": round(enc_m, 2) if np.isfinite(enc_m) else None,
            "mean_decode_ms": round(dec_m, 2) if np.isfinite(dec_m) else None,
        }
        print(
            f"{method:<18} {len(rows):>3d} {vmaf:>7.2f} {qoe:>+8.4f} {dmr:>7.2f} {sr:>7.2f} {age95:>8.1f} {mbps:>6.2f} {enc_m:>7.1f} {dec_m:>7.1f}",
            flush=True,
        )
    if "Sumi" in by_method:
        for other in sorted(m for m in by_method if m != "Sumi"):
            pairs = [
                (g["Sumi"], g[other])
                for g in by_group.values()
                if "Sumi" in g and other in g
            ]
            if not pairs:
                continue
            dv = [a.get("mean_vmaf", 0.0) - b.get("mean_vmaf", 0.0) for a, b in pairs]
            dq = [a["qoe"] - b["qoe"] for a, b in pairs]
            dd = [100.0 * (a["deadline_miss_rate"] - b["deadline_miss_rate"]) for a, b in pairs]
            ds = [100.0 * (a["stall_ratio"] - b["stall_ratio"]) for a, b in pairs]
            wins = sum(1 for x in dq if x > 0.0)
            summary["paired_vs_sumi"][other] = {
                "n": len(pairs),
                "delta_vmaf": round(float(np.mean(dv)), 2),
                "delta_qoe": round(float(np.mean(dq)), 4),
                "delta_dmr_pp": round(float(np.mean(dd)), 2),
                "delta_sr_pp": round(float(np.mean(ds)), 2),
                "qoe_wins": wins,
            }
            print(
                f"  Sumi vs {other:<16} (n={len(pairs):>2d}): "
                f"dVMAF={float(np.mean(dv)):+6.2f} dQoE={float(np.mean(dq)):+7.4f} "
                f"dDMR={float(np.mean(dd)):+6.2f}pp dSR={float(np.mean(ds)):+6.2f}pp QoE_wins={wins}/{len(pairs)}",
                flush=True,
            )
    write_json(out_root / f"summary_{stage}.json", summary)
    return summary


def run_orchestrator(args: argparse.Namespace) -> int:
    from sumi.media import read_prepared

    out_root = Path(args.output).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    all_jobs: list[dict[str, Any]] = []
    stage_map: dict[str, list[dict[str, Any]]] = {}
    for st in stages:
        sj = _build_stage_jobs(
            st, out_root, fps=args.fps, delay_offset_ms=args.delay_offset_ms, max_blocks=args.max_blocks
        )
        stage_map[st] = sj
        all_jobs.extend(sj)

    pending = [
        j for j in all_jobs
        if not (args.resume and _session_valid(out_root / j["stage"] / j["group"] / j["method"], j))
    ]
    print(f"[DUAL-ORIN] stages={stages}, total={len(all_jobs)}, pending={len(pending)}", flush=True)
    if not pending:
        for st, sj in stage_map.items():
            _summarize_stage(out_root, st, sj)
        return 0

    cal_manifest = json.loads(p2v.FROZEN_CAL_MANIFEST.read_bytes())
    # Preload video references on H100 for fast offline PyAV libvmaf scoring
    from benchmarks import dynamic_eval_common as common

    needed_codecs = sorted({j["codec_key"] for j in pending if j["runner"] == "neural"})
    tx_pw = os.environ.get("ORIN_TX_SUDO_PW", "")
    rx_pw = os.environ.get("ORIN_RX_SUDO_PW", "")

    with ExitStack() as stack:
        ref_scratch = out_root / "_ref_yuv_cache"
        ref_scratch.mkdir(parents=True, exist_ok=True)
        common.REF_YUV_CACHE = ref_scratch
        video_cache: dict[str, tuple[Any, Path]] = {}
        for j in pending:
            vp = j["video_path"]
            if vp not in video_cache:
                vid = read_prepared(Path(vp))
                ref_yuv = common.cached_ref_yuv(vid, j["video"])
                video_cache[vp] = (vid, ref_yuv)
        _start_remote_daemon(
            stack, args.rx_ssh, "rx", args.rx_ip, args.tx_ip,
            args.rx_ctrl_port, args.iface, needed_codecs, "ORIN_RX_SUDO_PW", rx_pw,
        )
        _start_remote_daemon(
            stack, args.tx_ssh, "tx", args.tx_ip, args.rx_ip,
            args.tx_ctrl_port, args.iface, needed_codecs, "ORIN_TX_SUDO_PW", tx_pw,
        )

        score_pool = stack.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=2))
        score_futs: list[tuple[str, concurrent.futures.Future]] = []

        def _score_one(folder: Path, job: dict[str, Any]) -> dict[str, Any]:
            vid, ref_yuv = video_cache[job["video_path"]]
            m = p2v.score_session(folder, vid, ref_yuv, cal_manifest)
            # Attach actual Orin encode/decode latency stats from sender.json / receiver.json
            tx_j = json.loads((folder / "sender/sender.json").read_bytes())
            rx_j = json.loads((folder / "receiver/receiver.json").read_bytes())
            enc_vals = [
                1000.0 * (float(u["t_encode_end"]) - float(u["t_encode_start"]))
                for u in tx_j.get("unit_timings", [])
                if "t_encode_start" in u and "t_encode_end" in u
            ]
            if not enc_vals:
                enc_vals = [float(e["encode_ms"]) for e in tx_j.get("events", []) if "encode_ms" in e]
            dec_vals = [float(e["decode_ms"]) for e in rx_j.get("events", []) if e.get("kind") == "DECODE_DONE" and "decode_ms" in e]
            if not dec_vals and rx_j.get("playback"):
                dec_vals = [float(r["decode_ms"]) for r in rx_j["playback"] if r.get("decode_ms") is not None]
            m["mean_encode_ms"] = round(float(np.mean(enc_vals)), 2) if enc_vals else None
            m["mean_decode_ms"] = round(float(np.mean(dec_vals)), 2) if dec_vals else None
            if "skipped_frames" in tx_j:
                m["skipped_frames"] = int(tx_j["skipped_frames"])
            if "grace_telemetry" in tx_j:
                m["grace_telemetry"] = tx_j["grace_telemetry"]
            m["testbed"] = "dual_orin_wired_fp16"
            m["stage"] = job["stage"]
            write_json(folder / "metrics.json", m)
            return m

        for idx, job in enumerate(pending, 1):
            folder = out_root / job["stage"] / job["group"] / job["method"]
            folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / "job.json", job)
            sid = f"{job['stage']}_{idx:04d}_{int(time.time() * 1000) % 1000000}"

            wire_job = {
                **job,
                "video_rel": _rel_under_root(job["video_path"]),
                "trace_rel": _rel_under_root(job.get("trace_path")),
            }
            trace_text = Path(job["trace_path"]).read_text(encoding="utf-8") if job.get("trace_path") else None

            t0 = time.monotonic()
            # 1. Start receiver on Orin-56 and wait for `ready`
            rx_conn = socket.create_connection((args.rx_ip, args.rx_ctrl_port), timeout=30.0)
            try:
                _send_json_line(rx_conn, {
                    "cmd": "run_session",
                    "session_id": sid,
                    "job": wire_job,
                    "media_port": args.media_port,
                    "burst_port": args.burst_port,
                    "base_rtt_ms": args.base_rtt_ms,
                })
                rx_ready = _recv_json_line(rx_conn, timeout=60.0)
                if not rx_ready.get("ready"):
                    raise RuntimeError(f"rx failed to become ready: {rx_ready}")

                # 2. Run sender + forward tc/netem on Orin-151
                with socket.create_connection((args.tx_ip, args.tx_ctrl_port), timeout=30.0) as tx_conn:
                    _send_json_line(tx_conn, {
                        "cmd": "run_session",
                        "session_id": sid,
                        "job": wire_job,
                        "rx_ip": args.rx_ip,
                        "media_port": args.media_port,
                        "burst_port": args.burst_port,
                        "base_rtt_ms": args.base_rtt_ms,
                        "trace_text": trace_text,
                    })
                    tx_done = _recv_json_line(tx_conn, timeout=float(job.get("timeout_s", p2v.TIMEOUT)) + 60.0)
                rx_done = _recv_json_line(rx_conn, timeout=float(job.get("timeout_s", p2v.TIMEOUT)) + 60.0)
            finally:
                rx_conn.close()

            t_stream = time.monotonic() - t0
            if int(tx_done.get("tx_rc", 1)) != 0 or int(rx_done.get("rx_rc", 1)) != 0:
                raise RuntimeError(f"Session failed ({job['group']}/{job['method']}): tx={tx_done}, rx={rx_done}")

            # 3. Pull sender/net_ledger from 151 and receiver from 56, then free /dev/shm on both Orins
            _pull_dir_zstd(args.tx_ssh, str(Path(tx_done["tx_dir"])), folder)
            _pull_dir_zstd(args.rx_ssh, str(Path(rx_done["rx_dir"])), folder / "receiver")
            # Record rx_rc into ledger
            ledger_p = folder / "net_ledger.json"
            ledger = json.loads(ledger_p.read_bytes())
            ledger["rx_rc"] = int(rx_done.get("rx_rc", 0))
            ledger["burst_sink"] = rx_done.get("burst_sink", {})
            write_json(ledger_p, ledger)

            # Clean /dev/shm on both Orins immediately
            subprocess.run(
                ["ssh", "-o", "BatchMode=yes", args.tx_ssh, f"rm -rf {shlex.quote(str(TX_SHM_ROOT / sid))}"],
                check=False,
            )
            subprocess.run(
                ["ssh", "-o", "BatchMode=yes", args.rx_ssh, f"rm -rf {shlex.quote(str(RX_SHM_ROOT / sid))}"],
                check=False,
            )

            t_pull = time.monotonic() - t0 - t_stream
            print(
                f"[{idx}/{len(pending)}] {job['stage']}/{job['group']}/{job['method']} "
                f"stream={t_stream:.1f}s pull={t_pull:.1f}s tc_drop={ledger['tc_dropped']} "
                f"rate_upd={ledger['rate_updates']}",
                flush=True,
            )
            score_futs.append((f"{job['group']}/{job['method']}", score_pool.submit(_score_one, folder, job)))

            # Drain completed scoring futures to print live metrics and avoid memory buildup
            while len(score_futs) >= 3:
                tag, fut = score_futs.pop(0)
                m = fut.result()
                print(
                    f"    scored {tag}: VMAF={m.get('mean_vmaf', 0.0):.2f}, QoE={m['qoe']:+.4f}, "
                    f"DMR={100*m['deadline_miss_rate']:.1f}%, SR={100*m['stall_ratio']:.1f}%, "
                    f"Age95={m.get('l_e2e_age_p95_ms')}ms, enc={m.get('mean_encode_ms')}ms, dec={m.get('mean_decode_ms')}ms",
                    flush=True,
                )

        for tag, fut in score_futs:
            m = fut.result()
            print(
                f"    scored {tag}: VMAF={m.get('mean_vmaf', 0.0):.2f}, QoE={m['qoe']:+.4f}, "
                f"DMR={100*m['deadline_miss_rate']:.1f}%, SR={100*m['stall_ratio']:.1f}%, "
                f"Age95={m.get('l_e2e_age_p95_ms')}ms, enc={m.get('mean_encode_ms')}ms, dec={m.get('mean_decode_ms')}ms",
                flush=True,
            )

    for st, sj in stage_map.items():
        _summarize_stage(out_root, st, sj)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pw = sub.add_parser("fp16-worker")
    pw.add_argument("role", choices=["tx", "rx"])
    pw.add_argument("codec_key")
    pw.add_argument("address")

    prx = sub.add_parser("rx-daemon")
    prx.add_argument("--bind-ip", default=DEFAULT_RX_HOST)
    prx.add_argument("--tx-ip", default=DEFAULT_TX_HOST)
    prx.add_argument("--ctrl-port", type=int, default=DEFAULT_RX_CTRL_PORT)
    prx.add_argument("--media-port", type=int, default=DEFAULT_MEDIA_PORT)
    prx.add_argument("--burst-port", type=int, default=DEFAULT_BURST_PORT)
    prx.add_argument("--iface", default=DEFAULT_IFACE)
    prx.add_argument("--codecs", default="pht_ld_bi_split_kref8,native_ld")

    ptx = sub.add_parser("tx-daemon")
    ptx.add_argument("--bind-ip", default=DEFAULT_TX_HOST)
    ptx.add_argument("--rx-ip", default=DEFAULT_RX_HOST)
    ptx.add_argument("--ctrl-port", type=int, default=DEFAULT_TX_CTRL_PORT)
    ptx.add_argument("--media-port", type=int, default=DEFAULT_MEDIA_PORT)
    ptx.add_argument("--burst-port", type=int, default=DEFAULT_BURST_PORT)
    ptx.add_argument("--iface", default=DEFAULT_IFACE)
    ptx.add_argument("--codecs", default="pht_ld_bi_split_kref8,native_ld")

    prun = sub.add_parser("run")
    prun.add_argument(
        "--stages", default="smoke",
        help="Comma-separated: smoke,smoke_cat3,cliffs,showcase_v2_primary3,showcase_v2,showcase_v2_5m,ablation",
    )
    prun.add_argument("--output", default=str(DEFAULT_OUT))
    prun.add_argument("--tx-ip", default=DEFAULT_TX_HOST)
    prun.add_argument("--rx-ip", default=DEFAULT_RX_HOST)
    prun.add_argument("--tx-ssh", default=DEFAULT_TX_SSH)
    prun.add_argument("--rx-ssh", default=DEFAULT_RX_SSH)
    prun.add_argument("--tx-ctrl-port", type=int, default=DEFAULT_TX_CTRL_PORT)
    prun.add_argument("--rx-ctrl-port", type=int, default=DEFAULT_RX_CTRL_PORT)
    prun.add_argument("--media-port", type=int, default=DEFAULT_MEDIA_PORT)
    prun.add_argument("--burst-port", type=int, default=DEFAULT_BURST_PORT)
    prun.add_argument("--iface", default=DEFAULT_IFACE)
    prun.add_argument("--base-rtt-ms", type=float, default=DEFAULT_BASE_RTT_MS)
    prun.add_argument("--fps", type=int, choices=[15, 30], default=15)
    prun.add_argument("--delay-offset-ms", type=int, default=0, help="Symmetric edge decode deadline offset (ms)")
    prun.add_argument("--max-blocks", type=int, default=None)
    prun.add_argument("--resume", action="store_true")

    args = ap.parse_args()
    if args.cmd == "fp16-worker":
        _fp16_worker_loop(args.role, args.codec_key, args.address)
        return 0
    if args.cmd == "rx-daemon":
        return run_rx_daemon(args)
    if args.cmd == "tx-daemon":
        return run_tx_daemon(args)
    return run_orchestrator(args)


if __name__ == "__main__":
    raise SystemExit(main())

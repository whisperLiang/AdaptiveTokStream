"""Paired blocked H100 evaluation of PHT-LD-v2 + Non-HOL Kernel UDP vs Kernel TCP and Native."""

from __future__ import annotations

import argparse
import concurrent.futures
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

from benchmarks.run_ld_p0 import ROOT, TIMEOUT, VIDEOS, WarmPeer, competition_evidence, shutdown
from benchmarks.run_ld_p1 import CLIFF

PHT_V2_WEIGHTS = ROOT / "artifacts/weights/pht_tok_ld_v2_joint"
PHT_V2_PRIOR = ROOT / "artifacts/dynamic_streaming_eval/calibration/pht_ld_v2_l8/stage-prior.json"

CONDITIONS = (
    # Case, video, trace, deadline_ms, loss_pct, outage_window, bidir
    ("cliff150", "ReadySteadyGo", "cliff", 150, 0.0, None, False),
    ("loss5_150", "ReadySteadyGo", "N4", 150, 5.0, None, False),
    ("loss10_200", "ReadySteadyGo", "N4", 200, 10.0, None, False),
    ("loss5_400", "ReadySteadyGo", "N4", 400, 5.0, None, False),
    ("bidir1000", "ReadySteadyGo", "N4", 400, 0.0, [4.0, 5.0], True),
)
SMOKE_CASES = ("cliff150", "loss5_150", "loss10_200", "bidir1000")

# Six matched treatments separating Codec v2 gain, Non-HOL UDP transport gain, and ATS progressive gain.
METHOD_SPECS = {
    "tcp_p2_v1": {
        "codec_key": "pht_ld_v1", "backend": "pht_ld", "policy": "deadline_mpc",
        "transport": "tcp", "udp_fec": False,
        "joint_reference": True, "compact_ld": True, "selective_prefix_split": True, "defer_periodic_intra": True,
    },
    "tcp_p2_v2": {
        "codec_key": "pht_ld_v2", "backend": "pht_ld", "policy": "deadline_mpc",
        "transport": "tcp", "udp_fec": False,
        "joint_reference": True, "compact_ld": True, "selective_prefix_split": True, "defer_periodic_intra": True,
    },
    "tcp_native": {
        "codec_key": "native_ld", "backend": "native_ld", "policy": "qp_only",
        "transport": "tcp", "udp_fec": False,
        "joint_reference": False, "compact_ld": False, "selective_prefix_split": False, "defer_periodic_intra": True,
    },
    "udp_ats_v2": {
        "codec_key": "pht_ld_v2", "backend": "pht_ld", "policy": "deadline_mpc",
        "transport": "udp", "udp_fec": True,
        "joint_reference": True, "compact_ld": True, "selective_prefix_split": True, "defer_periodic_intra": True,
    },
    "udp_stage5_v2": {
        "codec_key": "pht_ld_v2", "backend": "pht_ld", "policy": "stage5_only",
        "transport": "udp", "udp_fec": True,
        "joint_reference": False, "compact_ld": True, "selective_prefix_split": False, "defer_periodic_intra": True,
    },
    "udp_native": {
        "codec_key": "native_ld", "backend": "native_ld", "policy": "qp_only",
        "transport": "udp", "udp_fec": True,
        "joint_reference": False, "compact_ld": False, "selective_prefix_split": False, "defer_periodic_intra": True,
    },
}


def config(job):
    from adaptivetokstream.backends.registry import BackendConfig
    from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
    from benchmarks import run_level2_kernel_tcp_suite as suite

    spec = METHOD_SPECS[job["method"]]
    backend = spec["backend"]
    pht = backend == "pht_ld"
    ckpt = (
        PHT_V2_WEIGHTS
        if spec["codec_key"] == "pht_ld_v2"
        else (suite.PHT_WEIGHTS if pht else suite.NATIVE_WEIGHTS)
    )
    return Config(
        BackendConfig(
            backend,
            variant="drec",
            layers=8 if pht else None,
            checkpoint=ckpt,
            device="cuda:0",
        ),
        NetworkConfig(
            bandwidth_mbps=5.0 if job.get("competing_iperf3") else 3.0,
            rtt_ms=job["rtt_ms"],
            jitter_ms=job["jitter_ms"],
            pacing="kernel",
            transport=spec["transport"],
            udp_fec=spec["udp_fec"],
        ),
        StreamingConfig(
            mode="live",
            policy=spec["policy"],
            delay_ms=job["delay_ms"],
            joint_reference=spec["joint_reference"],
            compact_ld=spec["compact_ld"],
            selective_prefix_split=spec["selective_prefix_split"],
            defer_periodic_intra=spec["defer_periodic_intra"],
            live_catch_up=True,
            immediate_retire=True,
        ),
        seed=272026,
    ).validate()


def plan(traces, repeats, seed, *, conditions=CONDITIONS, methods=tuple(METHOD_SPECS)):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    rng = random.Random(seed)
    blocks = [(spec, rep) for spec in conditions for rep in range(1, repeats + 1)]
    rng.shuffle(blocks)
    for (case, video, trace, delay, loss_pct, outage, bidir), rep in blocks:
        tr = traces[trace] if trace != "cliff" else {"path": str(CLIFF)}
        order = list(methods)
        rng.shuffle(order)
        for method in order:
            ms = METHOD_SPECS[method]
            yield {
                "case": case,
                "video": video,
                "trace": trace,
                "method": method,
                "codec_key": ms["codec_key"],
                "transport": ms["transport"],
                "udp_fec": ms["udp_fec"],
                "rep": rep,
                "group": f"{case}/{video}_{trace}/r{rep:02d}",
                "trace_path": tr["path"],
                "delay_ms": delay,
                "rtt_ms": 35.0,
                "jitter_ms": 5.0,
                "joint_reference": ms["joint_reference"],
                "compact_ld": ms["compact_ld"],
                "selective_prefix_split": ms["selective_prefix_split"],
                "defer_periodic_intra": ms["defer_periodic_intra"],
                "loss_pct": float(loss_pct),
                "outage_window": outage,
                "bidirectional_outage": bidir,
                "competing_iperf3": None,
            }


def connect(role: str, transport: str, control: str, folder: Path, port: str) -> None:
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
    elif role == "rx":
        with socket.create_server(("10.200.1.2", 0)) as listener:
            listener.settimeout(TIMEOUT)
            tmp = folder / "ready.tmp"
            tmp.write_text(json.dumps({"port": listener.getsockname()[1], "transport": "tcp"}))
            tmp.replace(folder / "ready.json")
            conn, _ = listener.accept()
    else:
        conn = socket.create_connection(("10.200.1.2", int(port)), timeout=TIMEOUT)

    with conn, socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as channel:
        channel.settimeout(TIMEOUT)
        channel.connect(control)
        socket.send_fds(channel, [os.fsencode(folder)], [conn.fileno()])
        if channel.recv(8) != b"done":
            raise RuntimeError(f"{role} ({transport}) failed in {folder}")


def worker(role: str, codec_key: str, address: str) -> None:
    from adaptivetokstream import socket_runtime as rt
    from adaptivetokstream.cli import _seed
    from adaptivetokstream.udp_runtime import UdpReceiverRuntime, UdpSenderRuntime, wait_udp_hello
    from benchmarks import run_level2_kernel_tcp_suite as suite

    audit = rt.ReceiverReadAudit() if role == "rx" else None
    sample_method = {
        "pht_ld_v1": "tcp_p2_v1",
        "pht_ld_v2": "tcp_p2_v2",
        "native_ld": "tcp_native",
    }[codec_key]
    cfg0 = config({
        "method": sample_method, "delay_ms": 200, "rtt_ms": 35.0, "jitter_ms": 5.0, "competing_iperf3": None
    })
    _seed(cfg0.seed)
    start = time.monotonic()
    codec = rt.build_backend(cfg0.codec)
    if role == "tx":
        peer = codec.create_encoder()
        rt._warmup_live_cuda_codec(cfg0, codec, encoder=peer)
        cohort = json.loads(suite.COHORT_MANIFEST.read_bytes())["streaming_test"]
        videos = {r["name"]: rt.read_prepared(Path(r["path"])) for r in cohort if r["name"] in VIDEOS}
    else:
        peer = codec.create_decoder()
        rt._warmup_live_cuda_codec(cfg0, codec, decoder=peer)

    prior = {
        "pht_ld_v1": suite.CAL_DIR / "pht_ld_l8/stage-prior.json",
        "pht_ld_v2": PHT_V2_PRIOR,
        "native_ld": suite.CAL_DIR / "native_ld/stage-prior.json",
    }[codec_key]
    load_ms = 1000 * (time.monotonic() - start)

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
                    cfg = config(job)
                    assert job["codec_key"] == codec_key
                    _seed(cfg.seed)
                    if cfg.network.transport == "udp":
                        if role == "tx":
                            video = videos[job["video"]]
                            hello = rt.make_hello(cfg, codec, None, video)
                            sched = rt.scheduler_for(cfg, prior, None, hello=hello)
                            tx = rt.StreamSender(hello, cfg, sched)
                            UdpSenderRuntime(
                                cfg, sock, tx, video=video, encoder=WarmPeer(peer),
                                timeout=TIMEOUT, output=folder / "sender",
                            ).run()
                        else:
                            body, hbytes, peer_addr = wait_udp_hello(sock, TIMEOUT)
                            hello = rt.read_hello(body)
                            assert hello.codec == codec.identity and hello.capabilities == codec.capabilities
                            units = cfg.streaming.effective_max_units(float(hello.fps), 1, cfg.network.rtt_ms)
                            rx = rt.ProgressiveReceiver(
                                WarmPeer(peer), codec.identity, codec.capabilities, cfg.streaming.max_bytes, units
                            )
                            UdpReceiverRuntime(
                                cfg, sock, peer_addr, rx, folder / "receiver", hello, TIMEOUT, load_ms, audit=audit
                            ).run(hbytes)
                    else:
                        channel = rt.Channel(sock, TIMEOUT)
                        if role == "tx":
                            video = videos[job["video"]]
                            hello = rt.make_hello(cfg, codec, None, video)
                            sched = rt.scheduler_for(cfg, prior, None, hello=hello)
                            tx = rt.StreamSender(hello, cfg, sched)
                            rt.SenderRuntime(
                                cfg, channel, tx, asset=None, video=video, encoder=WarmPeer(peer),
                                timeout=TIMEOUT, output=folder / "sender",
                            ).run()
                        else:
                            _, body, size = rt._wait_hello(channel, TIMEOUT)
                            hello = rt.read_hello(body)
                            assert hello.codec == codec.identity and hello.capabilities == codec.capabilities
                            units = cfg.streaming.effective_max_units(float(hello.fps), 1, cfg.network.rtt_ms)
                            rx = rt.ProgressiveReceiver(
                                WarmPeer(peer), codec.identity, codec.capabilities, cfg.streaming.max_bytes, units
                            )
                            rt.ReceiverRuntime(
                                cfg, channel, rx, folder / "receiver", hello, TIMEOUT, load_ms, audit=audit
                            ).run(size)
                control.sendall(b"done")


def start_workers(stack: ExitStack, scratch: Path, env: dict[str, str], codec_keys: set[str]) -> None:
    workers = {}
    for ck in sorted(codec_keys):
        for role in ("tx", "rx"):
            addr = str(scratch / f"{ck}_{role}")
            proc = subprocess.Popen([sys.executable, __file__, "worker", role, ck, addr], env=env)
            stack.callback(shutdown, proc, addr)
            workers[addr] = proc
    deadline = time.monotonic() + TIMEOUT
    for addr, proc in workers.items():
        while not Path(addr).exists():
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"could not start {addr}")
            time.sleep(0.1)


def run_session(folder: Path, job: dict, scratch: Path, env: dict[str, str]) -> None:
    import yaml

    from benchmarks.kernel_tcp_emulator import run_in_emulated_netns

    folder.mkdir(parents=True, exist_ok=False)
    (folder / "job.json").write_text(json.dumps(job, indent=2))
    cfg = config(job)
    (folder / "effective.yaml").write_text(yaml.safe_dump(cfg.to_dict()))

    def command(role: str, port: str) -> list[str]:
        return [
            sys.executable, __file__, "connect", role, job["transport"],
            str(scratch / f"{job['codec_key']}_{role}"), str(folder), port,
        ]

    run_in_emulated_netns(
        trace_path=Path(job["trace_path"]),
        rtt_ms=job["rtt_ms"],
        jitter_ms=job["jitter_ms"],
        loss_pct=job["loss_pct"],
        outage_window=job["outage_window"],
        bidirectional_outage=job.get("bidirectional_outage", False),
        queue_ms=80.0,
        competing_iperf3=job.get("competing_iperf3"),
        receiver_cmd=command("rx", "0"),
        sender_cmd_template=command("tx", "{PORT}"),
        ready_file=folder / "ready.json",
        ledger_out=folder / "net_ledger.json",
        rx_env=env,
        tx_env=env,
        timeout_s=TIMEOUT,
    )


def score(folder: Path, video, ref) -> None:
    from benchmarks import run_level2_kernel_tcp_suite as suite

    tx = json.loads((folder / "sender/sender.json").read_bytes())
    rx = json.loads((folder / "receiver/receiver.json").read_bytes())
    job = json.loads((folder / "job.json").read_bytes())
    ledger = json.loads((folder / "net_ledger.json").read_bytes())

    assert tx["max_units"] == rx["max_units"]
    if job["transport"] == "tcp":
        for key in ("forward_application_bytes", "reverse_application_bytes"):
            assert tx[key] == rx[key]
    else:
        assert tx["transport"] == rx["transport"] == "udp"
        assert tx["udp_wire_bytes_sent"] >= rx["udp_wire_bytes_received"] > 0
        assert ledger["veth0_tx_bytes"] >= rx["udp_wire_bytes_received"]

    assert all(
        rx[k] == 0
        for k in ("decoder_source_pixel_reads", "sender_token_reads", "sender_reference_tensor_reads")
    )
    assert ledger["tx_rc"] == ledger["rx_rc"] == 0
    if job.get("competing_iperf3"):
        competition_evidence(folder, ledger)

    plans = {e["unit"]: e for e in tx["events"] if e["kind"] == "ENCODING_PLAN"}
    if "stage5" in job["method"]:
        assert all(e["reference_stage"] == (1 if e["intra"] else 5) for e in plans.values())
        assert all(
            e["selected_stage"] == plans[e["unit"]]["reference_stage"]
            for e in tx["events"]
            if e["kind"] == "PACKET_ENQUEUED"
        )
        assert all(
            p["missed"] or p["stage"] == plans[i]["reference_stage"]
            for i, p in enumerate(rx["playback"])
        )

    assert len(rx["playback"]) == len(video.pts_us) == 300
    assert all(p["pts_us"] == video.pts_us[i] for i, p in enumerate(rx["playback"]))
    nut = folder / "receiver/reconstruction.nut"
    frames = suite._read_nut_frames(nut, len(video.pts_us))
    row = suite.score_displayed_timeline(
        video, frames, {**rx, "sender": tx}, None, ref_yuv=ref, save_vmaf_series=True
    )
    for metric in ("lpips", "ms_ssim"):
        row.pop(metric)
    assert len(row["vmaf_per_frame"]) == len(video.pts_us)
    b_rtx = tx["udp_retrans_bytes"] if job["transport"] == "udp" else tx["tcp_info_final"]["bytes_retrans"]
    row.update(job, audit_zero_reads=True, b_rtx_bytes=b_rtx)
    suite.write_json(folder / "summary.tmp", row)
    (folder / "summary.tmp").replace(folder / "summary.json")
    nut.unlink()
    print(
        "SCORED", job["group"], job["method"], row["mean_vmaf"], row["on_time_frames"], flush=True
    )


def run_panel(out: Path, jobs: list[dict], seed: int) -> None:
    from benchmarks import dynamic_eval_common as common
    from benchmarks import run_level2_kernel_tcp_suite as suite

    sources = [
        Path(__file__),
        ROOT / "benchmarks/kernel_tcp_emulator.py",
        CLIFF,
        *sorted((ROOT / "src/adaptivetokstream").rglob("*.py")),
    ]
    manifest = json.dumps(
        {
            "seed": seed,
            "jobs": jobs,
            "hashes": {
                str(s.relative_to(ROOT)): hashlib.sha256(s.read_bytes()).hexdigest()
                for s in sources
            },
        },
        indent=2,
    )
    if (out / "plan.json").exists():
        if (out / "plan.json").read_text() != manifest:
            raise ValueError("Different sources or design. Select a new output directory.")
    else:
        (out / "plan.json").write_text(manifest)

    cohort = json.loads(suite.COHORT_MANIFEST.read_bytes())["streaming_test"]
    videos = {v["name"]: suite.read_prepared(Path(v["path"])) for v in cohort if v["name"] in VIDEOS}
    env = suite._pht_env()
    codec_keys = {j["codec_key"] for j in jobs}
    with ExitStack() as stack:
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="ld-p3-", dir="/dev/shm")))
        common.REF_YUV_CACHE = scratch
        start_workers(stack, scratch, env, codec_keys)
        refs = {k: common.cached_ref_yuv(v, k) for k, v in videos.items()}
        pool = stack.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=2))
        pending = []
        for i, job in enumerate(jobs, 1):
            folder = out / job["group"] / job["method"]
            if (folder / "summary.json").exists():
                continue
            print(time.strftime("%F %T"), i, "/", len(jobs), job["group"], job["method"], flush=True)
            if not (folder / "net_ledger.json").exists():
                run_session(folder, job, scratch, env)
            pending.append(pool.submit(score, folder, videos[job["video"]], refs[job["video"]]))
            if len(pending) >= 3:
                pending.pop(0).result()
        for f in pending:
            f.result()


def main() -> None:
    from benchmarks import run_level2_kernel_tcp_suite as suite

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--seed", type=int, default=261220)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    conditions = tuple(c for c in CONDITIONS if c[0] in SMOKE_CASES) if args.smoke else CONDITIONS
    repeats = 1 if args.smoke and args.repeats == 6 else args.repeats
    traces = json.loads(suite.TRACE_MANIFEST.read_bytes())["stratified_test_traces_16"][:8]
    jobs = list(
        plan({t["scenario"].split("_")[0]: t for t in traces}, repeats, args.seed, conditions=conditions)
    )
    for job in jobs:
        config(job)
    out = args.out.resolve()
    out.mkdir(exist_ok=args.resume, parents=True)
    run_panel(out, jobs, args.seed)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker(*sys.argv[2:])
    elif sys.argv[1:2] == ["connect"]:
        connect(sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5]), sys.argv[6])
    else:
        main()

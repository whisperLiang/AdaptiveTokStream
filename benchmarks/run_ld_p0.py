"""Blocked LD retest. Use fresh kernel TCP/netem per run and reset warm DREC peers.

Four isolated workers hold the two sender and two receiver models. A helper in
each network namespace passes its connected TCP descriptor to the corresponding
worker. Only control metadata and the descriptor travel over the local socket.
The GPU runs a single live session at a time. Offline CPU scoring may overlap.
"""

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

ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "legacy": ("pht_ld", "deadline_mpc"),
    "ats": ("pht_ld", "deadline_mpc"),
    "stage5": ("pht_ld", "stage5_only"),
    "native": ("native_ld", "qp_only"),
    "full": ("pht_ld", "full_only"),
}
VIDEOS = ("ReadySteadyGo", "mae_lecture")
TIMEOUT = 180


def plan(traces, competition_repeats, stress_repeats, seed):
    rng = random.Random(seed)
    cases = []
    for rep in range(1, max(competition_repeats, stress_repeats) + 1):
        if rep <= competition_repeats:
            for name in VIDEOS:
                cases.extend(
                    (rep, "competition", name, n) for n in ("N2", "N3", "N4", "N5", "N6", "N8")
                )
        if rep <= stress_repeats:
            cases.extend((rep, axis, VIDEOS[0], "N4") for axis in ("loss3", "loss5", "outage1000"))
    rng.shuffle(cases)
    for rep, axis, video, n in cases:
        comp = axis == "competition"
        tr = traces[n]
        group = f"{axis}/{video}_{n}/r{rep:02d}"
        for method in rng.sample(list(METHODS), len(METHODS)):
            yield {
                "group": group,
                "method": method,
                "case": axis,
                "video": video,
                "rep": rep,
                "trace": n,
                "trace_path": tr["path"],
                "rtt_ms": float(tr["rtt_ms"]) if comp else 35.0,
                "jitter_ms": float(tr["jitter_ms"]) if comp else 5.0,
                "loss_pct": float(axis[4:]) if axis.startswith("loss") else 0.0,
                "outage_window": [4.0, 5.0] if axis == "outage1000" else None,
                "competing_iperf3": {
                    "duration_s": 11,
                    "bitrate_mbps": round(0.45 * float(tr["mean_mbps"]), 2),
                }
                if comp
                else None,
            }


def config(job):
    from adaptivetokstream.backends.registry import BackendConfig
    from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
    from benchmarks import run_level2_kernel_tcp_suite as suite

    method = job["method"]
    ats_methods = ("p0", "joint_ref", "compact", "p1", "p1_defer", "p2", "p2_nodefer", "p2_split")
    if method in ats_methods:
        key = "ats"
    elif method.startswith("stage5"):
        key = "stage5"
    elif method.startswith("native"):
        key = "native"
    else:
        key = method
    backend, policy = METHODS[key]
    pht = backend == "pht_ld"
    legacy = job["method"] == "legacy"
    return Config(
        BackendConfig(
            backend,
            variant="drec",
            layers=8 if pht else None,
            checkpoint=suite.PHT_WEIGHTS if pht else suite.NATIVE_WEIGHTS,
            device="cuda:0",
        ),
        NetworkConfig(
            bandwidth_mbps=5.0 if job["competing_iperf3"] else 3.0,
            rtt_ms=job["rtt_ms"],
            jitter_ms=job["jitter_ms"],
            pacing="kernel",
        ),
        StreamingConfig(
            mode="live",
            policy=policy,
            delay_ms=job.get("delay_ms", 400),
            joint_reference=job.get("joint_reference", False),
            compact_ld=job.get("compact_ld", False),
            selective_prefix_split=job.get("selective_prefix_split", False),
            defer_periodic_intra=job.get("defer_periodic_intra", False),
            max_units=8 if legacy else None,
            live_catch_up=not legacy,
            immediate_retire=not legacy,
        ),
        seed=272026,
    ).validate()


def connect(role, control, folder, port):
    """This helper runs inside the same fresh namespaces as the Level 2 suite."""
    if role == "rx":
        with socket.create_server(("10.200.1.2", 0)) as listener:
            listener.settimeout(TIMEOUT)
            tmp = folder / "ready.tmp"
            tmp.write_text(json.dumps({"port": listener.getsockname()[1]}))
            tmp.replace(folder / "ready.json")
            conn, _ = listener.accept()
    else:
        conn = socket.create_connection(("10.200.1.2", int(port)), timeout=TIMEOUT)
    with conn, socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as channel:
        channel.settimeout(TIMEOUT)
        channel.connect(control)
        socket.send_fds(channel, [os.fsencode(folder)], [conn.fileno()])
        if channel.recv(8) != b"done":
            raise RuntimeError(f"{role} failed in {folder}")


class WarmPeer:
    """Same reset contract as Simulation's reused encoder and decoder."""

    def __init__(self, endpoint):
        self.endpoint = endpoint

    def __getattr__(self, key):
        return getattr(self.endpoint, key)

    def close(self):
        self.endpoint.reset()


def worker(role, backend, address):
    from adaptivetokstream import socket_runtime as rt
    from adaptivetokstream.cli import _seed
    from benchmarks import run_level2_kernel_tcp_suite as suite

    audit = rt.ReceiverReadAudit() if role == "rx" else None
    method = "ats" if backend == "pht_ld" else "native"
    cfg = config({"method": method, "rtt_ms": 35, "jitter_ms": 5, "competing_iperf3": None})
    _seed(cfg.seed)
    start = time.monotonic()
    codec = rt.build_backend(cfg.codec)
    if role == "tx":
        peer = codec.create_encoder()
        rt._warmup_live_cuda_codec(cfg, codec, encoder=peer)
        cohort = json.loads(suite.COHORT_MANIFEST.read_bytes())["streaming_test"]
        videos = {
            r["name"]: rt.read_prepared(Path(r["path"])) for r in cohort if r["name"] in VIDEOS
        }
    else:
        peer = codec.create_decoder()
        rt._warmup_live_cuda_codec(cfg, codec, decoder=peer)
    prior = suite.CAL_DIR / ("pht_ld_l8" if backend == "pht_ld" else backend) / "stage-prior.json"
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
                with socket.socket(fileno=descriptors[0]) as tcp:
                    job = json.loads((folder / "job.json").read_bytes())
                    cfg = config(job)
                    assert cfg.codec.backend == backend
                    _seed(cfg.seed)
                    channel = rt.Channel(tcp, TIMEOUT)
                    if role == "tx":
                        video = videos[job["video"]]
                        hello = rt.make_hello(cfg, codec, None, video)
                        sched = rt.scheduler_for(cfg, prior, None, hello=hello)
                        tx = rt.StreamSender(hello, cfg, sched)
                        rt.SenderRuntime(
                            cfg,
                            channel,
                            tx,
                            asset=None,
                            video=video,
                            encoder=WarmPeer(peer),
                            timeout=TIMEOUT,
                            output=folder / "sender",
                        ).run()
                    else:
                        _, body, size = rt._wait_hello(channel, TIMEOUT)
                        hello = rt.read_hello(body)
                        assert (
                            hello.codec == codec.identity
                            and hello.capabilities == codec.capabilities
                        )
                        units = cfg.streaming.effective_max_units(
                            float(hello.fps), 1, cfg.network.rtt_ms
                        )
                        rx = rt.ProgressiveReceiver(
                            WarmPeer(peer),
                            codec.identity,
                            codec.capabilities,
                            cfg.streaming.max_bytes,
                            units,
                        )
                        rt.ReceiverRuntime(
                            cfg,
                            channel,
                            rx,
                            folder / "receiver",
                            hello,
                            TIMEOUT,
                            load_ms,
                            audit=audit,
                        ).run(size)
                control.sendall(b"done")


def start_workers(stack, scratch, env):
    workers = {}
    for backend in ("pht_ld", "native_ld"):
        for role in ("tx", "rx"):
            addr = str(scratch / f"{backend}_{role}")
            proc = subprocess.Popen(
                [sys.executable, __file__, "worker", role, backend, addr], env=env
            )
            stack.callback(shutdown, proc, addr)
            workers[addr] = proc
    deadline = time.monotonic() + TIMEOUT
    for addr, proc in workers.items():
        while not Path(addr).exists():
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"could not start {addr}")
            time.sleep(0.1)


def shutdown(proc, address):
    if proc.poll() is None:
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as sock:
                sock.settimeout(2)
                sock.connect(address)
                sock.sendall(b"stop")
            proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            proc.terminate()
            proc.wait(timeout=10)


def session(folder, job, scratch, env):
    import yaml

    from benchmarks.kernel_tcp_emulator import run_in_emulated_netns

    folder.mkdir(parents=True, exist_ok=False)
    (folder / "job.json").write_text(json.dumps(job, indent=2))
    cfg = config(job)
    (folder / "effective.yaml").write_text(yaml.safe_dump(cfg.to_dict()))

    def command(role, port):
        return [
            sys.executable,
            __file__,
            "connect",
            role,
            str(scratch / f"{cfg.codec.backend}_{role}"),
            str(folder),
            port,
        ]

    run_in_emulated_netns(
        trace_path=Path(job["trace_path"]),
        rtt_ms=job["rtt_ms"],
        jitter_ms=job["jitter_ms"],
        loss_pct=job["loss_pct"],
        outage_window=job["outage_window"],
        bidirectional_outage=job.get("bidirectional_outage", False),
        queue_ms=80.0,
        competing_iperf3=job["competing_iperf3"],
        receiver_cmd=command("rx", "0"),
        sender_cmd_template=command("tx", "{PORT}"),
        ready_file=folder / "ready.json",
        ledger_out=folder / "net_ledger.json",
        rx_env=env,
        tx_env=env,
        timeout_s=TIMEOUT,
    )


def competition_evidence(folder, ledger):
    """Confirm a competing sender, including iperf3 runs without a final report."""
    log = json.loads((folder / "net_ledger.iperf3.json").read_bytes())
    total = int(ledger["competing_iperf3_bytes"])
    if total > 0:
        return total, log.get("error", "completed"), "sum_sent"
    # The emulator can stop the client before it receives the server summary.
    # Use disjoint sender intervals as a lower bound. They cannot prove delivery.
    sent = sum(
        int(interval["sum"]["bytes"])
        for interval in log.get("intervals", [])
        if interval.get("sum", {}).get("sender") and not interval["sum"].get("omitted")
    )
    if sent <= 0:
        raise ValueError(f"No evidence of iperf3 competition in {folder}")
    return sent, log.get("error", "missing sum_sent"), "intervals"


def score(folder, video, ref):
    from benchmarks import run_level2_kernel_tcp_suite as suite

    tx = json.loads((folder / "sender/sender.json").read_bytes())
    rx = json.loads((folder / "receiver/receiver.json").read_bytes())
    job = json.loads((folder / "job.json").read_bytes())
    ledger = json.loads((folder / "net_ledger.json").read_bytes())
    for key in ("forward_application_bytes", "reverse_application_bytes", "max_units"):
        assert tx[key] == rx[key]
    assert all(
        rx[k] == 0
        for k in (
            "decoder_source_pixel_reads",
            "sender_token_reads",
            "sender_reference_tensor_reads",
        )
    )
    assert ledger["tx_rc"] == ledger["rx_rc"] == 0
    if job["competing_iperf3"]:
        competition_evidence(folder, ledger)
    plans = {e["unit"]: e for e in tx["events"] if e["kind"] == "ENCODING_PLAN"}
    if job["method"].startswith("stage5"):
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
    row.update(job, audit_zero_reads=True, b_rtx_bytes=tx["tcp_info_final"]["bytes_retrans"])
    suite.write_json(folder / "summary.tmp", row)
    (folder / "summary.tmp").replace(folder / "summary.json")
    nut.unlink()
    print(
        "SCORED", job["group"], job["method"], row["mean_vmaf"], row["on_time_frames"], flush=True
    )


def main():
    from benchmarks import run_level2_kernel_tcp_suite as suite

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--competition-repeats", type=int, default=2)
    p.add_argument("--stress-repeats", type=int, default=6)
    p.add_argument("--seed", type=int, default=261212)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=args.resume, parents=True)
    traces = json.loads(suite.TRACE_MANIFEST.read_bytes())["stratified_test_traces_16"][:8]
    jobs = list(
        plan(
            {t["scenario"].split("_")[0]: t for t in traces},
            args.competition_repeats,
            args.stress_repeats,
            args.seed,
        )
    )
    run_panel(out, jobs, args.seed)


def run_panel(out, jobs, seed, *, extra_sources=()):
    from benchmarks import dynamic_eval_common as common
    from benchmarks import run_level2_kernel_tcp_suite as suite

    sources = [
        Path(__file__),
        ROOT / "benchmarks/kernel_tcp_emulator.py",
        *extra_sources,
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
    videos = {
        v["name"]: suite.read_prepared(Path(v["path"])) for v in cohort if v["name"] in VIDEOS
    }
    env = suite._pht_env()
    with ExitStack() as stack:
        scratch = Path(
            stack.enter_context(tempfile.TemporaryDirectory(prefix="ld-p0-", dir="/dev/shm"))
        )
        common.REF_YUV_CACHE = scratch
        start_workers(stack, scratch, env)
        refs = {k: common.cached_ref_yuv(v, k) for k, v in videos.items()}
        pool = stack.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=2))
        pending = []
        for i, job in enumerate(jobs, 1):
            folder = out / job["group"] / job["method"]
            if (folder / "summary.json").exists():
                continue
            print(
                time.strftime("%F %T"), i, "/", len(jobs), job["group"], job["method"], flush=True
            )
            if not (folder / "net_ledger.json").exists():
                session(folder, job, scratch, env)
            pending.append(pool.submit(score, folder, videos[job["video"]], refs[job["video"]]))
            if len(pending) >= 3:
                pending.pop(0).result()
        for f in pending:
            f.result()


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker(*sys.argv[2:])
    elif sys.argv[1:2] == ["connect"]:
        connect(*sys.argv[2:4], Path(sys.argv[4]), sys.argv[5])
    else:
        main()

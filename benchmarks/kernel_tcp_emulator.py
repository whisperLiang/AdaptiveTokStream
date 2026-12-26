"""Unprivileged dual-netns Linux tc/netem dynamic network emulator for real kernel TCP evaluation."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from sumi.media import write_json
from sumi.network import BandwidthTrace

ROOT = Path(__file__).resolve().parents[1]
SWIFT_ROOT = ROOT / "third_party/swift"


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


def _read_tc_stats(dev: str) -> dict[str, int]:
    out = subprocess.check_output(["tc", "-s", "qdisc", "show", "dev", dev], text=True)
    dropped = overlimits = requeues = 0
    for tok in out.replace(",", " ").split():
        pass
    import re

    m_drop = re.search(r"dropped\s+(\d+)", out)
    m_over = re.search(r"overlimits\s+(\d+)", out)
    m_req = re.search(r"requeues\s+(\d+)", out)
    if m_drop:
        dropped = int(m_drop.group(1))
    if m_over:
        overlimits = int(m_over.group(1))
    if m_req:
        requeues = int(m_req.group(1))
    return {"dropped": dropped, "overlimits": overlimits, "requeues": requeues, "raw": out.strip()}


def _netem_cmd(
    action: str,
    dev: str,
    *,
    rate_mbps: float,
    one_way_ms: float,
    jitter_ms: float = 0.0,
    loss_pct: float = 0.0,
    burst_loss: tuple[float, float] | None = None,
    queue_ms: float = 80.0,
) -> list[str]:
    rate_kbit = max(20, round(rate_mbps * 1000.0))
    # Bandwidth-delay-aware packet limit (floor 20 pkts so slow links don't drop every burst before cwnd opens)
    bdp_pkts = round((rate_mbps * 1e6 / 8.0) * (queue_ms / 1000.0) / 1500.0)
    limit_pkts = max(20, min(2000, bdp_pkts))
    cmd = ["tc", "qdisc", action, "dev", dev, "root", "netem"]
    if one_way_ms > 0:
        if jitter_ms > 0:
            cmd.extend(["delay", f"{one_way_ms:.2f}ms", f"{jitter_ms:.2f}ms", "distribution", "normal"])
        else:
            cmd.extend(["delay", f"{one_way_ms:.2f}ms"])
    if burst_loss is not None:
        p13, p31 = burst_loss
        cmd.extend(["loss", "state", f"{p13:.2f}%", f"{p31:.2f}%"])
    elif loss_pct > 0:
        cmd.extend(["loss", "random", f"{loss_pct:.3f}%"])
    cmd.extend(["rate", f"{rate_kbit}kbit", "limit", str(limit_pkts)])
    return cmd


def run_in_emulated_netns(
    *,
    trace_path: Path | None = None,
    constant_mbps: float = 5.0,
    rtt_ms: float = 35.0,
    jitter_ms: float = 0.0,
    loss_pct: float = 0.0,
    burst_loss: tuple[float, float] | None = None,
    queue_ms: float = 80.0,
    outage_window: tuple[float, float] | None = None,
    bidirectional_outage: bool = False,
    competing_iperf3: dict[str, Any] | None = None,
    phase_offset_s: float = 0.0,
    burst_cross_traffic: list[dict[str, float]] | None = None,
    receiver_cmd: list[str],
    sender_cmd_template: list[str],
    ready_file: Path,
    ledger_out: Path,
    media_start_file: Path | None = None,
    rx_env: dict[str, str] | None = None,
    tx_env: dict[str, str] | None = None,
    timeout_s: float = 240.0,
) -> dict[str, Any]:
    """Run Receiver (ns_rx 10.200.1.2) and Sender (ns_tx 10.200.1.1) across dynamic tc/netem veth link."""
    if bidirectional_outage and outage_window is None:
        raise ValueError("a bidirectional outage requires an outage window")
    ready_file.parent.mkdir(parents=True, exist_ok=True)
    ready_file.unlink(missing_ok=True)
    if media_start_file is not None:
        media_start_file.unlink(missing_ok=True)
    ledger_out.parent.mkdir(parents=True, exist_ok=True)

    spec = {
        "trace_path": str(trace_path.resolve()) if trace_path is not None else None,
        "constant_mbps": constant_mbps,
        "rtt_ms": rtt_ms,
        "jitter_ms": jitter_ms,
        "loss_pct": loss_pct,
        "burst_loss": list(burst_loss) if burst_loss is not None else None,
        "queue_ms": queue_ms,
        "outage_window": list(outage_window) if outage_window is not None else None,
        "bidirectional_outage": bidirectional_outage,
        "competing_iperf3": competing_iperf3,
        "phase_offset_s": float(phase_offset_s),
        "burst_cross_traffic": burst_cross_traffic,
        "receiver_cmd": receiver_cmd,
        "sender_cmd_template": sender_cmd_template,
        "ready_file": str(ready_file.resolve()),
        "media_start_file": str(media_start_file.resolve()) if media_start_file is not None else None,
        "ledger_out": str(ledger_out.resolve()),
        "rx_env": rx_env or {},
        "tx_env": tx_env or {},
        "timeout_s": timeout_s,
    }
    with tempfile.TemporaryDirectory(prefix="sumi_kemu_") as scratch:
        spec_path = Path(scratch) / "spec.json"
        spec_path.write_text(json.dumps(spec))
        ns_script = f"""
set -euo pipefail
ip link set lo up
ip link add veth0 type veth peer name veth1
ip addr add 10.200.1.1/24 dev veth0
ip link set veth0 up
unshare -n bash -c 'ip link set lo up; exec sleep 3600' </dev/null >/dev/null 2>&1 &
RX_PID=$!
trap "kill -9 $RX_PID 2>/dev/null || true" EXIT
sleep 0.15
ip link set veth1 netns "$RX_PID"
nsenter --net=/proc/$RX_PID/ns/net bash -c 'ip addr add 10.200.1.2/24 dev veth1; ip link set veth1 up'
read -r _ _ MAC0 _ < <(ip -br link show dev veth0)
read -r _ _ MAC1 _ < <(nsenter --net=/proc/$RX_PID/ns/net ip -br link show dev veth1)
ip neigh replace 10.200.1.2 lladdr "$MAC1" dev veth0 nud permanent
nsenter --net=/proc/$RX_PID/ns/net ip neigh replace 10.200.1.1 lladdr "$MAC0" dev veth1 nud permanent
ping -c 1 -W 2 10.200.1.2 >/dev/null 2>&1 || true
{shlex.quote(sys.executable)} -m benchmarks.kernel_tcp_emulator --orchestrate {shlex.quote(str(spec_path))} --rx-pid "$RX_PID"
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{ROOT}:{ROOT / 'src'}:{env.get('PYTHONPATH', '')}"
        proc = subprocess.run(
            ["unshare", "-Urn", "bash", "-c", ns_script],
            check=False,
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s + 30.0,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"kernel_tcp_emulator failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return json.loads(ledger_out.read_bytes())


def _orchestrate(spec_path: Path, rx_pid: int) -> int:
    spec = json.loads(spec_path.read_bytes())
    trace = (
        BandwidthTrace.from_swift(Path(spec["trace_path"]), SWIFT_ROOT)
        if spec["trace_path"] is not None
        else BandwidthTrace.constant(float(spec["constant_mbps"]))
    )
    one_way = float(spec["rtt_ms"]) / 2.0
    jitter = float(spec["jitter_ms"]) / 2.0
    loss_pct = float(spec["loss_pct"])
    burst = tuple(spec["burst_loss"]) if spec["burst_loss"] is not None else None
    queue_ms = float(spec["queue_ms"])
    outage = tuple(spec["outage_window"]) if spec["outage_window"] is not None else None
    phase_offset_s = max(0.0, float(spec.get("phase_offset_s", 0.0)))
    bursts = spec.get("burst_cross_traffic") or []

    init_rate = float(trace.rate_and_boundary(phase_offset_s)[0]) * 8.0 / 1e6
    subprocess.run(
        _netem_cmd(
            "add", "veth0", rate_mbps=init_rate, one_way_ms=one_way,
            jitter_ms=jitter, loss_pct=loss_pct, burst_loss=burst, queue_ms=queue_ms,
        ),
        check=True,
    )
    subprocess.run(
        ["nsenter", f"--net=/proc/{rx_pid}/ns/net",
         *_netem_cmd("add", "veth1", rate_mbps=100.0, one_way_ms=one_way, jitter_ms=0.0, queue_ms=80.0)],
        check=True,
    )

    rx_env = {**os.environ, **spec["rx_env"]}
    tx_env = {**os.environ, **spec["tx_env"]}
    ready_file = Path(spec["ready_file"])

    iperf_srv = None
    iperf_cli = None
    iperf_log = None
    burst_sink = None
    burst_gen = None
    burst_stats_path = Path(spec["ledger_out"]).with_suffix(".udp_bursts.json")
    comp = spec.get("competing_iperf3")
    if comp:
        iperf_srv = subprocess.Popen(
            ["nsenter", f"--net=/proc/{rx_pid}/ns/net", "iperf3", "-s", "-p", "5201"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    if bursts:
        burst_sink = subprocess.Popen(
            [
                "nsenter", f"--net=/proc/{rx_pid}/ns/net", sys.executable, "-c",
                ("import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.bind(('10.200.1.2',5202));\n"
                 "while True: s.recvfrom(4096)"),
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    rx_cmd = ["nsenter", f"--net=/proc/{rx_pid}/ns/net", *spec["receiver_cmd"]]
    rx_proc = subprocess.Popen(rx_cmd, env=rx_env)
    tx_proc = None
    try:
        port = None
        transport = "tcp"
        deadline = time.monotonic() + float(spec["timeout_s"])
        while time.monotonic() < deadline:
            if rx_proc.poll() is not None:
                raise RuntimeError(f"emulated receiver exited early with rc={rx_proc.returncode}")
            if ready_file.exists():
                ready_info = json.loads(ready_file.read_bytes())
                port = int(ready_info["port"])
                transport = str(ready_info.get("transport", "tcp"))
                break
            time.sleep(0.05)
        if port is None:
            raise TimeoutError("emulated receiver ready_file timed out")

        stats_before = _read_iface_stats("veth0")
        tc_before = _read_tc_stats("veth0")
        tx_cmd = [tok.replace("{PORT}", str(port)).replace("{HOST}", "10.200.1.2") for tok in spec["sender_cmd_template"]]
        tx_proc = subprocess.Popen(tx_cmd, env=tx_env)

        target_hex = f"{port:04X}"
        proc_net = Path("/proc/net/udp" if transport == "udp" else "/proc/net/tcp")
        connect_deadline = time.monotonic() + min(60.0, float(spec["timeout_s"]))
        while tx_proc.poll() is None and time.monotonic() < connect_deadline:
            rows = proc_net.read_text().splitlines()[1:]
            if any(
                len(cols := row.split()) >= 4
                and cols[2].endswith(f":{target_hex}")
                and cols[3] == "01"
                for row in rows
            ):
                break
            time.sleep(0.01)
        media_start_path = Path(spec["media_start_file"]) if spec.get("media_start_file") else None
        if media_start_path is not None:
            hello_deadline = time.monotonic() + min(30.0, float(spec["timeout_s"]))
            while tx_proc.poll() is None and time.monotonic() < hello_deadline:
                if media_start_path.is_file():
                    break
                time.sleep(0.002)
        t_start = time.monotonic()

        if comp:
            iperf_json_path = Path(spec["ledger_out"]).with_suffix(".iperf3.json")
            iperf_log = iperf_json_path.open("w")
            dur = int(comp.get("duration_s", 12))
            iperf_cmd = ["iperf3", "-c", "10.200.1.2", "-p", "5201", "-t", str(dur), "-J"]
            if comp.get("bitrate_mbps"):
                iperf_cmd.extend(["-b", f"{comp['bitrate_mbps']}M"])
            iperf_cli = subprocess.Popen(iperf_cmd, stdout=iperf_log, stderr=subprocess.DEVNULL)

        if bursts:
            burst_code = (
                "import json, socket, sys, time\n"
                "from pathlib import Path\n"
                "bursts = sorted(json.loads(sys.argv[1]), key=lambda b: float(b['start_s']))\n"
                "t0 = time.monotonic()\n"
                "sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
                "pkt = b'X' * 1200\n"
                "sent_bytes = 0\n"
                "for b in bursts:\n"
                "    st, dur, mbps = float(b['start_s']), float(b['duration_s']), float(b.get('rate_mbps', b.get('mbps', 0.0)))\n"
                "    if dur <= 0 or mbps <= 0: continue\n"
                "    now = time.monotonic() - t0\n"
                "    if st > now: time.sleep(st - now)\n"
                "    end_t = st + dur\n"
                "    bps = mbps * 125_000.0\n"
                "    next_send = time.monotonic() - t0\n"
                "    while True:\n"
                "        cur = time.monotonic() - t0\n"
                "        if cur >= end_t: break\n"
                "        if next_send > cur: time.sleep(min(0.002, next_send - cur)); continue\n"
                "        sock.sendto(pkt, ('10.200.1.2', 5202))\n"
                "        sent_bytes += len(pkt)\n"
                "        next_send = max(cur - 0.002, next_send) + len(pkt) / bps\n"
                "Path(sys.argv[2]).write_text(json.dumps({'bytes': sent_bytes}))\n"
            )
            burst_gen = subprocess.Popen(
                [sys.executable, "-c", burst_code, json.dumps(bursts), str(burst_stats_path)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )

        last_rate = init_rate
        last_loss = loss_pct
        last_outage = False
        reverse_down = False
        changes = []
        tick_s = 0.01
        next_tick = t_start + tick_s
        while tx_proc.poll() is None:
            elapsed = time.monotonic() - t_start
            if elapsed > float(spec["timeout_s"]):
                raise TimeoutError("emulated sender timed out")
            in_outage = outage is not None and outage[0] <= elapsed < outage[1]
            cur_rate = 0.02 if in_outage else float(trace.rate_and_boundary(elapsed + phase_offset_s)[0]) * 8.0 / 1e6
            cur_loss = 100.0 if in_outage else loss_pct
            rate_changed = abs(cur_rate - last_rate) / max(0.02, last_rate) > 0.01
            if rate_changed or round(cur_loss, 3) != round(last_loss, 3) or in_outage != last_outage:
                subprocess.run(
                    _netem_cmd(
                        "change", "veth0", rate_mbps=cur_rate, one_way_ms=one_way,
                        jitter_ms=jitter, loss_pct=cur_loss,
                        burst_loss=None if in_outage else burst, queue_ms=queue_ms,
                    ),
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                if spec.get("bidirectional_outage") and reverse_down != in_outage:
                    cmd = _netem_cmd(
                        "change", "veth1", rate_mbps=100.0, one_way_ms=one_way,
                        jitter_ms=0.0, loss_pct=100.0 if in_outage else 0.0, queue_ms=80.0,
                    )
                    subprocess.run(
                        ["nsenter", f"--net=/proc/{rx_pid}/ns/net", *cmd], check=True,
                    )
                    reverse_down = in_outage
                changes.append({
                    "elapsed_s": time.monotonic() - t_start, "mbps": cur_rate,
                    "loss_pct": cur_loss, "reverse_loss_pct": 100.0 if reverse_down else 0.0,
                })
                last_rate, last_loss, last_outage = cur_rate, cur_loss, in_outage
            now_mono = time.monotonic()
            if next_tick > now_mono:
                time.sleep(next_tick - now_mono)
                next_tick += tick_s
            else:
                next_tick = now_mono + tick_s

        tx_rc = tx_proc.wait(timeout=15)
        rx_rc = rx_proc.wait(timeout=30)
        stats_after = _read_iface_stats("veth0")
        tc_after = _read_tc_stats("veth0")
    finally:
        if tx_proc is not None and tx_proc.poll() is None:
            tx_proc.terminate()
            tx_proc.wait(timeout=5)
        if rx_proc.poll() is None:
            rx_proc.terminate()
            rx_proc.wait(timeout=5)
        if iperf_cli is not None:
            if iperf_cli.poll() is None:
                iperf_cli.terminate()
            iperf_cli.wait(timeout=5)
            if iperf_log:
                iperf_log.close()
        if iperf_srv is not None:
            iperf_srv.terminate()
            iperf_srv.wait(timeout=5)
        if burst_gen is not None:
            if burst_gen.poll() is None:
                burst_gen.terminate()
            burst_gen.wait(timeout=5)
        if burst_sink is not None:
            burst_sink.terminate()
            burst_sink.wait(timeout=5)

    comp_bytes = 0
    if comp:
        iperf_json_path = Path(spec["ledger_out"]).with_suffix(".iperf3.json")
        if iperf_json_path.is_file():
            try:
                ipj = json.loads(iperf_json_path.read_text())
                comp_bytes = int(ipj.get("end", {}).get("sum_sent", {}).get("bytes", 0))
            except (OSError, json.JSONDecodeError, ValueError):
                comp_bytes = 0
    burst_bytes = 0
    if bursts and burst_stats_path.is_file():
        try:
            burst_bytes = int(json.loads(burst_stats_path.read_text()).get("bytes", 0))
        except (OSError, json.JSONDecodeError, ValueError):
            burst_bytes = 0

    ledger = {
        "net_mono_start": round(t_start, 6),
        "link_changes": changes,
        "tx_rc": tx_rc,
        "rx_rc": rx_rc,
        "wall_seconds": round(time.monotonic() - t_start, 3),
        "veth0_tx_bytes": stats_after["tx_bytes"] - stats_before["tx_bytes"],
        "veth0_rx_bytes": stats_after["rx_bytes"] - stats_before["rx_bytes"],
        "veth0_tx_packets": stats_after["tx_packets"] - stats_before["tx_packets"],
        "veth0_rx_packets": stats_after["rx_packets"] - stats_before["rx_packets"],
        "tc_dropped_packets": tc_after["dropped"] - tc_before["dropped"],
        "tc_overlimits_packets": tc_after["overlimits"] - tc_before["overlimits"],
        "competing_iperf3_bytes": comp_bytes,
        "competing_udp_burst_bytes": burst_bytes,
    }
    write_json(Path(spec["ledger_out"]), ledger)
    if tx_rc != 0 or rx_rc != 0:
        raise RuntimeError(f"Emulated endpoints failed: tx_rc={tx_rc}, rx_rc={rx_rc}")
    return 0


def _run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="sumi_kemu_test_") as scratch:
        sdir = Path(scratch)
        trace_file = sdir / "step.txt"
        trace_file.write_text("0.0 4.0\n3.0 1.5\n6.0 4.0\n9.0 4.0\n")
        rx_code = """
import json, socket, sys
from pathlib import Path
s = socket.create_server(("10.200.1.2", 0))
Path(sys.argv[1]).write_text(json.dumps({"port": s.getsockname()[1]}))
c, _ = s.accept()
tot = 0
while True:
    d = c.recv(65536)
    if not d:
        break
    tot += len(d)
Path(sys.argv[2]).write_text(json.dumps({"rx_bytes": tot}))
"""
        tx_code = """
import json, re, socket, subprocess, sys, time
from pathlib import Path
from sumi.socket_runtime import _linux_tcp_telemetry
subprocess.run(["ping", "-c", "1", "-W", "1", sys.argv[1]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
ping_out = subprocess.check_output(["ping", "-c", "5", "-i", "0.05", sys.argv[1]], text=True)
m_ping = re.search(r"rtt min/avg/max/mdev = [0-9.]+/([0-9.]+)/", ping_out)
unloaded_rtt_ms = float(m_ping.group(1)) if m_ping else -1.0
c = socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=30)
c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
c.setsockopt(socket.IPPROTO_TCP, getattr(socket, "TCP_NOTSENT_LOWAT", 25), 16384)
payload = b"A" * 16384
t0 = time.monotonic()
sent = 0
while time.monotonic() - t0 < 5.0:
    ti = _linux_tcp_telemetry(c)
    if ti and ti["notsent_bytes"] > 24576:
        time.sleep(0.005)
        continue
    c.sendall(payload)
    sent += len(payload)
ti = _linux_tcp_telemetry(c)
c.close()
Path(sys.argv[3]).write_text(json.dumps({"tx_bytes": sent, "tcp_info": ti, "unloaded_rtt_ms": unloaded_rtt_ms}))
"""
        (sdir / "rx.py").write_text(rx_code)
        (sdir / "tx.py").write_text(tx_code)

        # 1. Dynamic trace shaping check (4 -> 1.5 -> 4 Mbps, avg ~3.0 Mbps, 40ms RTT)
        ledger1 = run_in_emulated_netns(
            trace_path=trace_file, rtt_ms=40.0, queue_ms=80.0,
            receiver_cmd=[sys.executable, str(sdir / "rx.py"), str(sdir / "ready1.json"), str(sdir / "rx1.json")],
            sender_cmd_template=[sys.executable, str(sdir / "tx.py"), "{HOST}", "{PORT}", str(sdir / "tx1.json")],
            ready_file=sdir / "ready1.json",
            ledger_out=sdir / "ledger1.json",
        )
        tx1 = json.loads((sdir / "tx1.json").read_text())
        rx1 = json.loads((sdir / "rx1.json").read_text())
        goodput_mbps = rx1["rx_bytes"] * 8.0 / 5.0 / 1e6
        unloaded_rtt = float(tx1["unloaded_rtt_ms"])
        rtt_measured = float(tx1["tcp_info"]["rtt_ms"])

        # 2. Loss check (2% random loss -> tcpi_bytes_retrans > 0)
        run_in_emulated_netns(
            constant_mbps=4.0, rtt_ms=40.0, loss_pct=2.0, queue_ms=80.0,
            receiver_cmd=[sys.executable, str(sdir / "rx.py"), str(sdir / "ready2.json"), str(sdir / "rx2.json")],
            sender_cmd_template=[sys.executable, str(sdir / "tx.py"), "{HOST}", "{PORT}", str(sdir / "tx2.json")],
            ready_file=sdir / "ready2.json",
            ledger_out=sdir / "ledger2.json",
        )
        tx2 = json.loads((sdir / "tx2.json").read_text())
        out = {
            "pass": (
                (1.8 <= goodput_mbps <= 3.6)
                and (35.0 <= unloaded_rtt <= 45.0)
                and (rtt_measured > unloaded_rtt)
                and (tx2["tcp_info"]["total_retrans"] > 0)
            ),
            "trace_goodput_mbps": round(goodput_mbps, 3),
            "target_5s_mean_mbps": 3.0,
            "unloaded_ping_rtt_ms": round(unloaded_rtt, 2),
            "loaded_tcp_rtt_ms": round(rtt_measured, 2),
            "veth0_tx_bytes_clean": ledger1["veth0_tx_bytes"],
            "app_bytes_clean": rx1["rx_bytes"],
            "loss_2pct_retrans_segs": tx2["tcp_info"]["total_retrans"],
            "loss_2pct_retrans_bytes": tx2["tcp_info"]["bytes_retrans"],
        }
        print(json.dumps(out, indent=2))
        if not out["pass"]:
            raise RuntimeError(f"kernel_tcp_emulator self-test failed: {out}")
        return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orchestrate", type=Path)
    parser.add_argument("--rx-pid", type=int)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.orchestrate is not None:
        assert args.rx_pid is not None
        return _orchestrate(args.orchestrate, args.rx_pid)
    if args.self_test:
        _run_self_test()
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

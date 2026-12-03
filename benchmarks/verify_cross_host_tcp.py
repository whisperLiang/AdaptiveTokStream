"""Verify real cross-host TCP streaming between H100 (sm_90) and RTX A6000 (sm_86)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
H100_IP = os.environ.get("ATS_LOCAL_HOST", "192.168.66.170")
A6000_IP = os.environ.get("ATS_REMOTE_HOST", "192.168.66.205")
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes"]
H100_PY = os.environ.get("ATS_NATIVE_PYTHON", sys.executable)
H100_EXT = os.environ.get("ATS_EXTENSION_DIR", str(ROOT / "third_party/CP-AdapTok-ordered/.build/pht-tok/dual/site"))
_DEFAULT_ORDERED = Path(os.environ.get("ATS_ORDERED_WEIGHTS", str(ROOT / "artifacts/weights/ordered")))
H100_A3 = str(Path(os.environ.get("ATS_A3_WEIGHTS", _DEFAULT_ORDERED / "a3")))

A6000_ROOT = os.environ.get("ATS_REMOTE_ROOT", "")
A6000_PY = os.environ.get("ATS_REMOTE_PYTHON", "python3")
A6000_EXT = os.environ.get("ATS_REMOTE_EXTENSION_DIR", f"{A6000_ROOT}/ext/site" if A6000_ROOT else "")
A6000_A3 = os.environ.get("ATS_REMOTE_A3_WEIGHTS", f"{A6000_ROOT}/checkpoints/a3" if A6000_ROOT else "")


def _h100_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["ATS_EXTENSION_DIR"] = H100_EXT
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'artifacts/env/native'}:{H100_EXT}"
    return env


def _online_decode_fps(rx_json: dict[str, Any], backend: str, variant: str | None = None) -> float:
    from adaptivetokstream.backends.registry import BackendConfig, capabilities

    caps = capabilities(BackendConfig(backend, variant=variant))
    events = rx_json.get("events", [])
    done_ev = [e for e in events if e.get("kind") == "DECODE_DONE"]
    steady = done_ev[2:] if len(done_ev) > 2 else done_ev
    frames = sum(
        caps.intra_frames_per_unit if (e.get("unit") == 0 and caps.stateful_reference) else caps.frames_per_unit
        for e in steady
    )
    ms = sum(float(e["decode_ms"]) for e in steady)
    return round(frames * 1000.0 / ms, 2) if ms > 0 else 0.0


def run_h100_to_a6000(backend: str, variant: str) -> dict[str, Any]:
    name = f"{backend}_{variant.replace('-', '_')}"
    local_dir = ROOT / "artifacts/portable/cross_host/h100_to_a6000" / name
    local_dir.mkdir(parents=True, exist_ok=True)
    remote_dir = f"{A6000_ROOT}/tcp/h100_to_a6000/{name}"
    asset_dir = ROOT / "artifacts/portable/online_h100" / name / "asset"

    subprocess.run(["ssh", *SSH_OPTS, A6000_IP, f"rm -rf {remote_dir} && mkdir -p {remote_dir}/receiver"], check=True)
    remote_cmd = (
        f"cd {A6000_ROOT}/repo && "
        f"OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE "
        f"CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 "
        f"ATS_EXTENSION_DIR={A6000_EXT} PYTHONPATH={A6000_ROOT}/repo/src:{A6000_EXT} "
        f"{A6000_PY} -m adaptivetokstream run-receiver "
        f"--backend {backend} --variant {variant} --checkpoint {A6000_A3} "
        f"--host {A6000_IP} --port 0 --timeout 180 "
        f"--ready-file {remote_dir}/ready.json --output {remote_dir}/receiver"
    )
    rx_log = (local_dir / "receiver.log").open("w")
    rx_proc = subprocess.Popen(
        ["ssh", *SSH_OPTS, A6000_IP, remote_cmd],
        stdout=rx_log,
        stderr=subprocess.STDOUT,
    )
    port = None
    for _ in range(180):
        if rx_proc.poll() is not None:
            rx_log.close()
            raise RuntimeError(f"A6000 receiver exited early: {rx_proc.returncode}\n{(local_dir / 'receiver.log').read_text()}")
        probe = subprocess.run(
            ["ssh", *SSH_OPTS, A6000_IP, f"cat {remote_dir}/ready.json 2>/dev/null"],
            check=False,
            capture_output=True,
            text=True,
        )
        if probe.returncode == 0 and probe.stdout.strip().startswith("{"):
            port = int(json.loads(probe.stdout)["port"])
            break
        time.sleep(0.5)
    assert port is not None, f"A6000 receiver timed out for {name}"

    tx_dir = local_dir / "sender"
    tx_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            H100_PY, "-m", "adaptivetokstream", "run-sender",
            "--asset", str(asset_dir),
            "--host", A6000_IP, "--port", str(port),
            "--timeout", "180", "--mode", "vod", "--policy", "fixed",
            "--delay-ms", "500", "--rtt-ms", "0.2", "--bandwidth-mbps", "500",
            "--output", str(tx_dir),
        ],
        cwd=str(ROOT),
        env=_h100_env(),
        check=True,
    )
    rc = rx_proc.wait(timeout=180)
    rx_log.close()
    assert rc == 0, f"A6000 receiver failed ({rc}):\n{(local_dir / 'receiver.log').read_text()}"

    subprocess.run(
        ["scp", "-q", *SSH_OPTS, f"{A6000_IP}:{remote_dir}/receiver/receiver.json", str(local_dir / "receiver.json")],
        check=True,
    )
    tx_json = json.loads((tx_dir / "sender.json").read_text())
    rx_json = json.loads((local_dir / "receiver.json").read_text())
    assert tx_json["forward_application_bytes"] == rx_json["forward_application_bytes"]
    assert tx_json["reverse_application_bytes"] == rx_json["reverse_application_bytes"]
    assert rx_json["frames"] == 99
    assert rx_json["decoder_source_pixel_reads"] == 0
    assert rx_json["sender_token_reads"] == 0
    assert rx_json["sender_reference_tensor_reads"] == 0

    out = {
        "direction": "H100->A6000",
        "backend": backend,
        "variant": variant,
        "frames": rx_json["frames"],
        "forward_application_bytes": rx_json["forward_application_bytes"],
        "reverse_application_bytes": rx_json["reverse_application_bytes"],
        "byte_difference": 0,
        "receiver_online_decode_fps": _online_decode_fps(rx_json, backend),
        "audit_zero_reads": True,
    }
    print("[CROSS-HOST TCP]", json.dumps(out), flush=True)
    return out


def run_a6000_to_h100(backend: str, variant: str) -> dict[str, Any]:
    name = f"{backend}_{variant.replace('-', '_')}"
    local_dir = ROOT / "artifacts/portable/cross_host/a6000_to_h100" / name
    rx_dir = local_dir / "receiver"
    rx_dir.mkdir(parents=True, exist_ok=True)
    remote_dir = f"{A6000_ROOT}/tcp/a6000_to_h100/{name}"
    remote_asset = f"{remote_dir}/asset"

    # Encode soapbox on A6000 first
    enc_cmd = (
        f"rm -rf {remote_dir} && mkdir -p {remote_asset} {remote_dir}/sender && cd {A6000_ROOT}/repo && "
        f"OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE "
        f"CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 "
        f"ATS_EXTENSION_DIR={A6000_EXT} PYTHONPATH={A6000_ROOT}/repo/src:{A6000_EXT} "
        f"{A6000_PY} -m adaptivetokstream encode-video "
        f"--backend {backend} --variant {variant} --checkpoint {A6000_A3} "
        f"--prepared {A6000_ROOT}/repo/artifacts/data/long/soapbox --qp 32 --output {remote_asset}"
    )
    subprocess.run(["ssh", *SSH_OPTS, A6000_IP, enc_cmd], check=True)

    # Start H100 receiver on H100_IP
    ready_file = local_dir / "ready.json"
    if ready_file.exists():
        ready_file.unlink()
    rx_proc = subprocess.Popen(
        [
            H100_PY, "-m", "adaptivetokstream", "run-receiver",
            "--backend", backend, "--variant", variant, "--checkpoint", H100_A3,
            "--host", H100_IP, "--port", "0", "--timeout", "180",
            "--ready-file", str(ready_file), "--output", str(rx_dir),
        ],
        cwd=str(ROOT),
        env=_h100_env(),
    )
    port = None
    for _ in range(180):
        if rx_proc.poll() is not None:
            raise RuntimeError(f"H100 receiver exited early: {rx_proc.returncode}")
        if ready_file.exists():
            port = int(json.loads(ready_file.read_text())["port"])
            break
        time.sleep(0.5)
    assert port is not None, f"H100 receiver timed out for {name}"

    tx_cmd = (
        f"cd {A6000_ROOT}/repo && OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE "
        f"CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 "
        f"ATS_EXTENSION_DIR={A6000_EXT} PYTHONPATH={A6000_ROOT}/repo/src:{A6000_EXT} "
        f"{A6000_PY} -m adaptivetokstream run-sender "
        f"--asset {remote_asset} --host {H100_IP} --port {port} "
        f"--timeout 180 --mode vod --policy fixed "
        f"--delay-ms 100 --rtt-ms 0.2 --bandwidth-mbps 500 --output {remote_dir}/sender"
    )
    subprocess.run(["ssh", *SSH_OPTS, A6000_IP, tx_cmd], check=True)
    rc = rx_proc.wait(timeout=180)
    assert rc == 0, f"H100 receiver failed ({rc})"

    subprocess.run(
        ["scp", "-q", *SSH_OPTS, f"{A6000_IP}:{remote_dir}/sender/sender.json", str(local_dir / "sender.json")],
        check=True,
    )
    tx_json = json.loads((local_dir / "sender.json").read_text())
    rx_json = json.loads((rx_dir / "receiver.json").read_text())
    assert tx_json["forward_application_bytes"] == rx_json["forward_application_bytes"]
    assert tx_json["reverse_application_bytes"] == rx_json["reverse_application_bytes"]
    assert rx_json["frames"] == 99
    assert rx_json["decoder_source_pixel_reads"] == 0
    assert rx_json["sender_token_reads"] == 0
    assert rx_json["sender_reference_tensor_reads"] == 0

    fps = _online_decode_fps(rx_json, backend)
    assert fps >= 30.0, f"A6000->H100 online decode FPS below 30: {fps}"
    out = {
        "direction": "A6000->H100",
        "backend": backend,
        "variant": variant,
        "frames": rx_json["frames"],
        "forward_application_bytes": rx_json["forward_application_bytes"],
        "reverse_application_bytes": rx_json["reverse_application_bytes"],
        "byte_difference": 0,
        "receiver_online_decode_fps": fps,
        "audit_zero_reads": True,
    }
    print("[CROSS-HOST TCP]", json.dumps(out), flush=True)
    return out


def main() -> int:
    results = {
        "h100_to_a6000_pht_ld": run_h100_to_a6000("pht_ld", "a3-drec"),
        "h100_to_a6000_pht_hts": run_h100_to_a6000("pht_hts", "a3-drec"),
        "a6000_to_h100_pht_ld": run_a6000_to_h100("pht_ld", "a3-drec"),
        "a6000_to_h100_pht_hts": run_a6000_to_h100("pht_hts", "a3-drec"),
    }
    out_path = ROOT / "results/portable/verified/cross_host_tcp.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

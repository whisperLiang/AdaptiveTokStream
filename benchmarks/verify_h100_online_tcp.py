"""Verify exclusive H100 encode, direct decode (core/gpu/host/worker), and real online TCP receive FPS."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PY_NATIVE = os.environ.get("ATS_NATIVE_PYTHON", sys.executable)
EXT_SITE = os.environ.get("ATS_EXTENSION_DIR", str(ROOT / "third_party/CP-AdapTok-ordered/.build/pht-tok/dual/site"))
OFFICIAL_CKPT = Path(os.environ.get("ATS_OFFICIAL_WEIGHTS", str(ROOT / "artifacts/weights/official")))
_DEFAULT_ORDERED = Path(os.environ.get("ATS_ORDERED_WEIGHTS", str(ROOT / "artifacts/weights/ordered")))
A3_CKPT = Path(os.environ.get("ATS_A3_WEIGHTS", _DEFAULT_ORDERED / "a3"))
PREPARED = ROOT / "artifacts/data/long/soapbox"


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["ATS_EXTENSION_DIR"] = EXT_SITE
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'artifacts/env/native'}:{EXT_SITE}"
    return env


def _run_case(name: str, backend: str, variant: str, ckpt: Path, work_dir: Path) -> dict[str, Any]:
    env = _env()
    case_dir = work_dir / name
    asset_dir = case_dir / "asset"
    runtime_dir = case_dir / "runtime"
    rx_dir = case_dir / "receiver"
    tx_dir = case_dir / "sender"
    for d in (asset_dir, runtime_dir, rx_dir, tx_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Encode real PCU asset on H100
    t0 = time.perf_counter()
    enc_proc = subprocess.run(
        [
            PY_NATIVE, "-m", "adaptivetokstream", "encode-video",
            "--backend", backend, "--variant", variant,
            "--checkpoint", str(ckpt), "--prepared", str(PREPARED),
            "--qp", "32", "--output", str(asset_dir),
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    enc_wall_s = time.perf_counter() - t0
    enc_meta = json.loads(enc_proc.stdout) if enc_proc.stdout.strip().startswith("{") else {}

    # 2. Direct decode paths (core, gpu, host, worker)
    subprocess.run(
        [
            PY_NATIVE, "-m", "benchmarks", "predictive-runtime",
            "--asset", str(asset_dir),
            "--checkpoint", str(ckpt),
            "--repeats", "2",
            "--paths", "core", "gpu", "host", "worker",
            "--output", str(runtime_dir),
        ],
        cwd=str(ROOT),
        env=env,
        check=True,
    )
    rt = json.loads((runtime_dir / "summary.json").read_text())["output"]

    # 3. Real online TCP receive decode (separate receiver & sender processes over 127.0.0.1)
    ready_file = case_dir / "ready.json"
    if ready_file.exists():
        ready_file.unlink()
    rx_proc = subprocess.Popen(
        [
            PY_NATIVE, "-m", "adaptivetokstream", "run-receiver",
            "--backend", backend, "--variant", variant,
            "--checkpoint", str(ckpt),
            "--host", "127.0.0.1", "--port", "0", "--timeout", "120",
            "--ready-file", str(ready_file),
            "--output", str(rx_dir),
        ],
        cwd=str(ROOT),
        env=env,
    )
    port = None
    for _ in range(180):
        if rx_proc.poll() is not None:
            raise RuntimeError(f"receiver exited early for {name} with code {rx_proc.returncode}")
        if ready_file.exists():
            port = json.loads(ready_file.read_text())["port"]
            break
        time.sleep(0.5)
    assert port is not None, f"receiver ready file timed out for {name}"

    subprocess.run(
        [
            PY_NATIVE, "-m", "adaptivetokstream", "run-sender",
            "--asset", str(asset_dir),
            "--host", "127.0.0.1", "--port", str(port),
            "--timeout", "120", "--mode", "vod", "--policy", "fixed",
            "--delay-ms", "100", "--rtt-ms", "0.2", "--bandwidth-mbps", "500",
            "--output", str(tx_dir),
        ],
        cwd=str(ROOT),
        env=env,
        check=True,
    )
    rc = rx_proc.wait(timeout=120)
    assert rc == 0, f"receiver failed for {name}: rc={rc}"

    rx_json = json.loads((rx_dir / "receiver.json").read_text())
    tx_json = json.loads((tx_dir / "sender.json").read_text())
    assert tx_json["forward_application_bytes"] == rx_json["forward_application_bytes"]
    assert tx_json["reverse_application_bytes"] == rx_json["reverse_application_bytes"]
    assert rx_json["decoder_source_pixel_reads"] == 0
    assert rx_json["sender_token_reads"] == 0
    assert rx_json["sender_reference_tensor_reads"] == 0

    # Compute online receive decode FPS from receiver DECODE_DONE events (steady-state after unit 0-1 warmup)
    from adaptivetokstream.backends.registry import BackendConfig, capabilities

    caps = capabilities(BackendConfig(backend, variant=variant))
    events = rx_json.get("events", [])
    done_ev = [e for e in events if e.get("kind") == "DECODE_DONE"]
    steady_ev = done_ev[2:] if len(done_ev) > 2 else done_ev
    steady_frames = sum(
        caps.intra_frames_per_unit if (e.get("unit") == 0 and caps.stateful_reference) else caps.frames_per_unit
        for e in steady_ev
    )
    steady_decode_ms = sum(float(e["decode_ms"]) for e in steady_ev)
    online_decode_fps = steady_frames * 1000.0 / steady_decode_ms if steady_decode_ms > 0 else 0.0

    # Also compute active decode wall-clock FPS (first DECODE_START -> last DECODE_DONE)
    first_t = next((float(e["time"]) for e in events if e.get("kind") == "DECODE_START"), 0.0)
    last_t = float(done_ev[-1]["time"]) if done_ev else 0.0
    wall_online_fps = rx_json["frames"] / max(last_t - first_t, 1e-6)

    out = {
        "backend": backend,
        "variant": variant,
        "frames": rx_json["frames"],
        "encode_json_fps": enc_meta.get("fps"),
        "encode_wall_s": round(enc_wall_s, 2),
        "direct_core_fps": round(rt["core"]["fps"], 2),
        "direct_gpu_fps": round(rt["gpu"]["fps"], 2),
        "direct_host_fps": round(rt["host"]["fps"], 2),
        "direct_worker_fps": round(rt["worker"]["fps"], 2),
        "online_decode_fps": round(online_decode_fps, 2),
        "online_wall_fps": round(wall_online_fps, 2),
        "forward_application_bytes": rx_json["forward_application_bytes"],
        "reverse_application_bytes": rx_json["reverse_application_bytes"],
        "tcp_byte_difference": 0,
        "audit_zero_reads": True,
    }
    print(f"[ONLINE] {name}: {json.dumps(out)}", flush=True)
    return out


def main() -> int:
    work_dir = ROOT / "artifacts/portable/online_h100"
    out_file = ROOT / "results/portable/verified/h100_online_tcp.json"
    cases = [
        ("pht_ld_a3_drec", "pht_ld", "a3-drec", A3_CKPT),
        ("pht_hts_a3_drec", "pht_hts", "a3-drec", A3_CKPT),
        ("native_ld_drec", "native_ld", "drec", OFFICIAL_CKPT),
        ("native_hts_drec", "native_hts", "drec", OFFICIAL_CKPT),
    ]
    results = {name: _run_case(name, b, v, c, work_dir) for name, b, v, c in cases}
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

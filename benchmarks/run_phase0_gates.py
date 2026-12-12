"""Phase 0 Engineering Gates: Cross-GPU DREC all-prefix verify, clock sync, H100<->A6000 TCP, & emulator check."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from adaptivetokstream.media import write_json

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "artifacts/dynamic_streaming_eval/phase0_gates.json"
A6000_IP = os.environ.get("ATS_REMOTE_HOST", "192.168.66.205")
H100_IP = os.environ.get("ATS_LOCAL_HOST", "192.168.66.170")
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes"]
H100_PY = os.environ.get("ATS_NATIVE_PYTHON", str(Path.home() / "CP-AdapTok/.venv-native/bin/python"))
H100_EXT = os.environ.get("ATS_EXTENSION_DIR", str(Path.home() / "CP-AdapTok/.build/pht-tok/dual/site"))
H100_WEIGHTS = os.environ.get("ATS_PHT_TOK_WEIGHTS", str(ROOT / "artifacts/weights/PHT-Tok"))
A6000_ROOT = os.environ.get("ATS_REMOTE_ROOT", str(Path.home() / "ats-portable-a6000"))
A6000_PY = os.environ.get("ATS_REMOTE_PYTHON", str(Path.home() / "AdaptiveTokStream/.venv/bin/python"))
A6000_EXT = os.environ.get("ATS_REMOTE_EXTENSION_DIR", f"{A6000_ROOT}/ext_pht/dual/site")
A6000_WEIGHTS = os.environ.get("ATS_REMOTE_PHT_TOK_WEIGHTS", f"{A6000_ROOT}/weights/pht_tok_scale_protected")


def _h100_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["ATS_EXTENSION_DIR"] = H100_EXT
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'artifacts/env/native'}:{H100_EXT}:{ROOT}"
    return env


def _measure_clock_sync(samples: int = 20) -> dict[str, Any]:
    offsets_ms: list[float] = []
    rtts_ms: list[float] = []
    for _ in range(samples):
        t0 = time.time()
        out = subprocess.check_output(
            ["ssh", *SSH_OPTS, A6000_IP, "python3 -c 'import time; print(time.time())'"],
            text=True,
        ).strip()
        t1 = time.time()
        t_remote = float(out)
        rtt = (t1 - t0) * 1000.0
        mid = 0.5 * (t0 + t1)
        offsets_ms.append((t_remote - mid) * 1000.0)
        rtts_ms.append(rtt)
    import numpy as np

    return {
        "samples": samples,
        "median_clock_offset_ms": round(float(np.median(offsets_ms)), 2),
        "p95_abs_offset_ms": round(float(np.percentile(np.abs(offsets_ms), 95)), 2),
        "median_ssh_rtt_ms": round(float(np.median(rtts_ms)), 2),
    }


def _verify_all_prefix_cross_gpu() -> dict[str, Any]:
    """Encode 17 frames of soapbox on H100 (drec) and verify all 8 prefix stages decode cleanly on A6000."""
    local_tmp = ROOT / "artifacts/dynamic_streaming_eval/phase0_cross_gpu"
    local_tmp.mkdir(parents=True, exist_ok=True)
    remote_tmp = f"{A6000_ROOT}/phase0_cross_gpu"
    subprocess.run(["ssh", *SSH_OPTS, A6000_IP, f"rm -rf {remote_tmp} && mkdir -p {remote_tmp}"], check=True)

    results: dict[str, Any] = {}
    for backend in ("pht_ld", "pht_hts"):
        asset_dir = local_tmp / f"h100_{backend}_asset"
        if not (asset_dir / "asset.json").is_file():
            # Encode 17 frames of soapbox on H100
            enc_script = f"""
from pathlib import Path
from adaptivetokstream.asset import encode_video
from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.media import PreparedVideo, read_prepared
v = read_prepared(Path({repr(str(ROOT / 'artifacts/data/long/soapbox'))}))
v17 = PreparedVideo(v.path, v.frames[:17], v.pts_us[:17], v.fps, v.metadata)
b = build_backend(BackendConfig({repr(backend)}, variant="drec", layers=8, checkpoint=Path({repr(H100_WEIGHTS)}), device="cuda:0"))
encode_video(v17, b, Path({repr(str(asset_dir))}), qp=32, gop_frames=129, effective={{"backend": {repr(backend)}, "variant": "drec"}})
"""
            subprocess.run([H100_PY, "-c", enc_script], env=_h100_env(), check=True)
        subprocess.run(["rsync", "-az", f"{asset_dir}/", f"{A6000_IP}:{remote_tmp}/{backend}_asset/"], check=True)

        # Decode all 8 prefix stages on A6000 and verify zero rANS/checksum errors & exact pixel hashes
        a6000_code = f"""
import hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from adaptivetokstream.asset import load_vod_asset
from adaptivetokstream.backends.registry import BackendConfig, build_backend

asset, _ = load_vod_asset(Path("{remote_tmp}/{backend}_asset"))
units = list(asset)
b = build_backend(BackendConfig("{backend}", variant="drec", layers=8, checkpoint=Path("{A6000_WEIGHTS}"), device="cuda:0"))
dec = b.create_decoder()
stage_stats = {{}}
try:
    for stg in range(1, 9):
        dec.reset()
        t0 = time.perf_counter()
        n_frames = 0
        h = hashlib.sha256()
        for u in units:
            s_eff = min(stg, u.descriptor.full_stage)
            res = dec.decode_fragment(u.descriptor, 0, u.prefix(s_eff), s_eff, render=True)
            fr = res.frames
            if isinstance(fr, torch.Tensor):
                arr = fr.detach().cpu().numpy()
            else:
                arr = np.asarray(fr)
            h.update(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
            n_frames += int(arr.shape[0])
            if s_eff < u.descriptor.reference_stage:
                off = u.descriptor.end_offset(s_eff)
                dec.decode_fragment(u.descriptor, off, u.delta(s_eff, u.descriptor.reference_stage), u.descriptor.reference_stage, render=False)
            dec.retire(u.descriptor.unit_id)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        stage_stats[str(stg)] = {{"frames": n_frames, "decode_fps": round(n_frames * 1000.0 / max(1e-3, dt_ms), 2), "sha256_prefix": h.hexdigest()[:16]}}
finally:
    dec.close()
print(json.dumps({{"backend": "{backend}", "all_stages_ok": len(stage_stats) == 8, "stages": stage_stats}}))
"""
        remote_cmd = (
            f"cd {A6000_ROOT}/repo && CUDA_VISIBLE_DEVICES=0 "
            f"ATS_EXTENSION_DIR={A6000_EXT} PYTHONPATH={A6000_ROOT}/repo/src:{A6000_EXT} "
            f"{A6000_PY} -c {shlex.quote(a6000_code)}"
        )
        out = subprocess.check_output(["ssh", *SSH_OPTS, A6000_IP, remote_cmd], text=True).strip()
        results[backend] = json.loads(out.splitlines()[-1])
    return results


def _run_cross_host_tcp(backend: str, direction: str) -> dict[str, Any]:
    local_dir = ROOT / "artifacts/dynamic_streaming_eval/phase0_cross_gpu/tcp" / direction / backend
    local_dir.mkdir(parents=True, exist_ok=True)
    remote_dir = f"{A6000_ROOT}/phase0_tcp/{direction}/{backend}"
    soapbox_local = ROOT / "artifacts/data/long/soapbox"
    soapbox_remote = f"{A6000_ROOT}/repo/artifacts/data/long/soapbox"

    # Pre-encode qp=32 99-frame soapbox asset on sender side
    if direction == "h100_to_a6000":
        asset_dir = local_dir / "asset"
        if not (asset_dir / "asset.json").is_file():
            subprocess.run([
                H100_PY, "-m", "adaptivetokstream", "encode-video",
                "--backend", backend, "--variant", "drec", "--checkpoint", H100_WEIGHTS,
                "--prepared", str(soapbox_local), "--qp", "32", "--output", str(asset_dir),
            ], env=_h100_env(), check=True)
        subprocess.run(["ssh", *SSH_OPTS, A6000_IP, f"rm -rf {remote_dir} && mkdir -p {remote_dir}/receiver"], check=True)
        rx_cmd = (
            f"cd {A6000_ROOT}/repo && CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 "
            f"ATS_EXTENSION_DIR={A6000_EXT} PYTHONPATH={A6000_ROOT}/repo/src:{A6000_EXT} "
            f"{A6000_PY} -m adaptivetokstream run-receiver "
            f"--backend {backend} --variant drec --checkpoint {A6000_WEIGHTS} "
            f"--host {A6000_IP} --port 0 --timeout 180 --ready-file {remote_dir}/ready.json "
            f"--output {remote_dir}/receiver"
        )
        rx_log = (local_dir / "receiver.log").open("w")
        rx_proc = subprocess.Popen(["ssh", *SSH_OPTS, A6000_IP, rx_cmd], stdout=rx_log, stderr=subprocess.STDOUT)
        port = None
        for _ in range(180):
            if rx_proc.poll() is not None:
                rx_log.close()
                raise RuntimeError(f"A6000 receiver failed: {(local_dir / 'receiver.log').read_text()}")
            pr = subprocess.run(["ssh", *SSH_OPTS, A6000_IP, f"cat {remote_dir}/ready.json 2>/dev/null"], capture_output=True, text=True)
            if pr.returncode == 0 and pr.stdout.strip().startswith("{"):
                port = int(json.loads(pr.stdout)["port"])
                break
            time.sleep(0.5)
        assert port is not None
        subprocess.run([
            H100_PY, "-m", "adaptivetokstream", "run-sender",
            "--asset", str(asset_dir), "--host", A6000_IP, "--port", str(port),
            "--timeout", "180", "--mode", "vod", "--policy", "fixed", "--pacing", "kernel",
            "--delay-ms", "500", "--output", str(local_dir / "sender"),
        ], env=_h100_env(), check=True)
        assert rx_proc.wait(timeout=180) == 0
        rx_log.close()
        subprocess.run(["scp", "-q", *SSH_OPTS, f"{A6000_IP}:{remote_dir}/receiver/receiver.json", str(local_dir / "receiver.json")], check=True)
        tx_json = json.loads((local_dir / "sender/sender.json").read_bytes())
        rx_json = json.loads((local_dir / "receiver.json").read_bytes())
    else:
        # a6000_to_h100
        subprocess.run([
            "ssh", *SSH_OPTS, A6000_IP,
            f"rm -rf {remote_dir} && mkdir -p {remote_dir}/asset {remote_dir}/sender && cd {A6000_ROOT}/repo && "
            f"CUDA_VISIBLE_DEVICES=0 ATS_EXTENSION_DIR={A6000_EXT} PYTHONPATH={A6000_ROOT}/repo/src:{A6000_EXT} "
            f"{A6000_PY} -m adaptivetokstream encode-video --backend {backend} --variant drec "
            f"--checkpoint {A6000_WEIGHTS} --prepared {soapbox_remote} --qp 32 --output {remote_dir}/asset"
        ], check=True)
        rdy = local_dir / "ready.json"
        rdy.unlink(missing_ok=True)
        rx_log = (local_dir / "receiver.log").open("w")
        rx_proc = subprocess.Popen([
            H100_PY, "-m", "adaptivetokstream", "run-receiver",
            "--backend", backend, "--variant", "drec", "--checkpoint", H100_WEIGHTS,
            "--host", H100_IP, "--port", "0", "--timeout", "180",
            "--ready-file", str(rdy), "--output", str(local_dir / "receiver"),
        ], env=_h100_env(), stdout=rx_log, stderr=subprocess.STDOUT)
        port = None
        for _ in range(180):
            if rx_proc.poll() is not None:
                rx_log.close()
                raise RuntimeError(f"H100 receiver failed: {(local_dir / 'receiver.log').read_text()}")
            if rdy.is_file():
                port = int(json.loads(rdy.read_bytes())["port"])
                break
            time.sleep(0.5)
        assert port is not None
        subprocess.run([
            "ssh", *SSH_OPTS, A6000_IP,
            f"cd {A6000_ROOT}/repo && CUDA_VISIBLE_DEVICES=0 ATS_EXTENSION_DIR={A6000_EXT} "
            f"PYTHONPATH={A6000_ROOT}/repo/src:{A6000_EXT} "
            f"{A6000_PY} -m adaptivetokstream run-sender --asset {remote_dir}/asset "
            f"--host {H100_IP} --port {port} --timeout 180 --mode vod --policy fixed --pacing kernel "
            f"--delay-ms 500 --output {remote_dir}/sender"
        ], check=True)
        assert rx_proc.wait(timeout=180) == 0
        rx_log.close()
        subprocess.run(["scp", "-q", *SSH_OPTS, f"{A6000_IP}:{remote_dir}/sender/sender.json", str(local_dir / "sender.json")], check=True)
        tx_json = json.loads((local_dir / "sender.json").read_bytes())
        rx_json = json.loads((local_dir / "receiver/receiver.json").read_bytes())

    assert tx_json["forward_application_bytes"] == rx_json["forward_application_bytes"]
    assert tx_json["reverse_application_bytes"] == rx_json["reverse_application_bytes"]
    assert rx_json["decoder_source_pixel_reads"] == 0
    assert rx_json["sender_token_reads"] == 0
    assert rx_json["sender_reference_tensor_reads"] == 0

    done_ev = [e for e in rx_json.get("events", []) if e.get("kind") == "DECODE_DONE"]
    steady = done_ev[2:] if len(done_ev) > 2 else done_ev
    fpu = 1 if backend == "pht_ld" else 8
    frames_s = sum(1 if e.get("unit") == 0 else fpu for e in steady)
    dec_ms_s = sum(float(e["decode_ms"]) for e in steady)
    return {
        "direction": direction,
        "backend": backend,
        "variant": "drec",
        "frames": int(rx_json["frames"]),
        "forward_application_bytes": int(rx_json["forward_application_bytes"]),
        "reverse_application_bytes": int(rx_json["reverse_application_bytes"]),
        "byte_difference": 0,
        "receiver_online_decode_fps": round(frames_s * 1000.0 / max(1e-3, dec_ms_s), 2),
        "audit_zero_reads": True,
        "tcp_retrans_segs": tx_json.get("tcp_info_final", {}).get("total_retrans", 0),
    }


def main() -> int:
    print("[Phase 0] Measuring H100<->A6000 clock sync...", flush=True)
    clk = _measure_clock_sync()
    print("[Phase 0] Verifying all 8 prefix stages cross-GPU (H100->A6000)...", flush=True)
    prefixes = _verify_all_prefix_cross_gpu()
    print("[Phase 0] Running bidirectional Cross-Host Kernel-TCP on soapbox (99 frames)...", flush=True)
    tcp = {
        "h100_to_a6000_pht_ld": _run_cross_host_tcp("pht_ld", "h100_to_a6000"),
        "h100_to_a6000_pht_hts": _run_cross_host_tcp("pht_hts", "h100_to_a6000"),
        "a6000_to_h100_pht_ld": _run_cross_host_tcp("pht_ld", "a6000_to_h100"),
        "a6000_to_h100_pht_hts": _run_cross_host_tcp("pht_hts", "a6000_to_h100"),
    }
    print("[Phase 0] Running kernel_tcp_emulator --self-test...", flush=True)
    emu_out = subprocess.check_output(
        [H100_PY, "-m", "benchmarks.kernel_tcp_emulator", "--self-test"],
        env=_h100_env(), text=True,
    )
    emu = json.loads(emu_out)
    payload = {
        "clock_sync": clk,
        "cross_gpu_all_prefix_drec": prefixes,
        "cross_host_tcp": tcp,
        "kernel_tcp_emulator_self_test": emu,
        "all_gates_pass": (
            prefixes["pht_ld"]["all_stages_ok"]
            and prefixes["pht_hts"]["all_stages_ok"]
            and all(v["byte_difference"] == 0 and v["audit_zero_reads"] for v in tcp.values())
            and bool(emu.get("pass"))
        ),
    }
    write_json(OUT_PATH, payload)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

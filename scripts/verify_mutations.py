"""Check concrete failures of the protocol, reference, and sequencing invariants."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "packet_crc": ("protocol.py", "!= checksum:", "== 2**40:"),
    "packet_offset": ("protocol.py", "MAX_UNIT_BYTES - len(self.payload)", "MAX_UNIT_BYTES + 1"),
    "ack_reference_flag": ("protocol.py", "flags not in (0, 1)", "False"),
    "truncated_frame": ("transport.py", "if self.buffer:", "if False:"),
    "prefix_endpoint": ("backends/contracts.py", "len(self.payload) != self.descriptor.full_size", "False"),
    "prefix_order": ("backends/contracts.py", "p.end_offset <= prior_offset", "p.end_offset < prior_offset"),
    "fake_contiguous_cut": ("buffer.py", "and self.ranges[0][0] == 0", ""),
    "conflicting_overlap": ("buffer.py", "prior[a:b] != source[a - offset:b - offset]", "False"),
    "accept_missing_reference": ("buffer.py", "return d.dependency == self.committed", "return True"),
    "ignore_exact_reference_stage": ("buffer.py", "0 < state.descriptor.reference_stage <= result.stage",
                                     "state.descriptor.reference_stage > 0"),
    "old_session_enhancement": ("buffer.py", "unit_id < self.last_started", "False"),
    "backfill_expired_frame": ("playback.py", "self.advance(nextafter(now, -inf))", "pass"),
    "drop_final_reference_expiry": ("playback.py", "return min(wakeup, self._reference_expiry(state))", "return wakeup"),
    "future_frames_into_encoder": ("media.py", "plan[1] > captured_frames", "False"),
    "decode_before_completion": ("simulator.py", "self.now + result.cost.elapsed_ms / 1000",
                                "self.now"),
    "read_future_trace_online": ("scheduler.py", "(policy is Policy.ORACLE) != (oracle_service is not None)",
                                  "False"),
    "anchor_horizon_to_a_sent_unit": ("scheduler.py", "first_pts = views[first_sendable].descriptor.pts_us[0]",
                                       "first_pts = views[0].descriptor.pts_us[0]"),
}
TESTS = ("tests/test_protocol.py", "tests/test_buffer.py", "tests/test_media.py", "tests/test_scheduler.py",
         "tests/test_simulator.py", "tests/test_playback.py", "tests/contracts", "tests/streaming")


def run(root, copied):
    env = dict(os.environ, PYTHONPATH=str(copied), PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", *TESTS],
                          check=False, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=60)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    results = []
    scratch = ROOT / "artifacts"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ats-mutations-", dir=scratch) as work:
        copied = Path(work) / "src"
        shutil.copytree(ROOT / "src", copied, ignore=shutil.ignore_patterns("__pycache__"))
        baseline = run(ROOT, copied)
        if baseline.returncode:
            raise RuntimeError(baseline.stdout)
        for case, (name, before, after) in CASES.items():
            path = copied / "adaptivetokstream" / name
            original = path.read_text()
            if before not in original:
                raise ValueError(f"mutation target not found: {case}")
            path.write_text(original.replace(before, after, 1))
            result = run(ROOT, copied)
            path.write_text(original)
            killed = result.returncode == 1
            results.append({"case": case, "status": "killed" if killed else "survived",
                            "returncode": result.returncode, "failure": result.stdout.splitlines()[-6:]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"targeted": len(results), "killed": sum(
        r["status"] == "killed" for r in results
    ), "results": results}, indent=2) + "\n")
    return int(any(r["status"] != "killed" for r in results))


if __name__ == "__main__":
    raise SystemExit(main())

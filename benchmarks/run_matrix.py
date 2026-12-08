"""Run frozen GPU experiments in the matching isolated backend environments."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import yaml

from adaptivetokstream.backends.registry import BackendConfig, capabilities
from adaptivetokstream.media import write_json
from adaptivetokstream.profiling import freeze_prior

ROOT = Path(__file__).resolve().parents[1]


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--environment", type=Path, required=True)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--plan", type=Path, default=ROOT / "configs/experiments/unified.yaml")
    p.add_argument("--phase", nargs="+", required=True,
                   choices=("calibration", "runtime", "historical", "frozen", "dynamic", "ablation", "socket"))
    p.add_argument("--case", nargs="+")
    p.add_argument("--video", nargs="+")
    p.add_argument("--psnr-only", action="store_true")
    p.add_argument("--skip-perceptual-calibration", action="store_true")
    return p.parse_args()


def gpu_run(env, command, log, lock):
    log.parent.mkdir(parents=True, exist_ok=True)
    with Path(lock).open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        while active_gpu_processes():
            time.sleep(5)
        began = time.time()
        print(f"[{log.parent.name}] {log.stem}", flush=True)
        with log.open("w") as out:
            subprocess.run(command, check=True, env=env, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
        elapsed = time.time() - began
        print(f"[{log.parent.name}] complete in {elapsed:.1f}s", flush=True)


def active_gpu_processes():
    result = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
    )
    return [line for line in result.splitlines() if line.strip().isdigit()]


class Matrix:
    def __init__(self, args):
        self.args = args
        self.plan = yaml.safe_load(args.plan.read_text())
        self.environment = yaml.safe_load(args.environment.read_text())
        self.cases = args.case or list(self.plan["cases"])
        if set(self.cases) - self.plan["cases"].keys():
            raise ValueError("unknown experiment case")
        self.lock = self.environment["gpu_lock"]
        self.priors = self.args.results / "manifests/calibration_priors"
        self.swift = ROOT / "third_party/swift"
        self.failures = []

    def environment_for(self, case):
        spec = self.plan["cases"][case]
        backend = spec["backend"]
        family = (
            "sf_adaptok" if backend == "sf_adaptok"
            else "adaptok" if backend in ("adaptok", "adaptok_budget")
            else "pht_tok" if backend.startswith("pht_")
            else "native"
        )
        runt = self.environment[family]
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4",
                   OMP_WAIT_POLICY="PASSIVE", PYTHONPATH=os.pathsep.join(
                       [str(ROOT / "src"), *runt["paths"]]
                   ))
        if "extensions" in runt:
            env["ATS_EXTENSION_DIR"] = runt["extensions"]
        weights = Path(runt["weights"])
        codec = {"backend": backend, "variant": spec.get("variant"), "layers": spec.get("layers"),
                 "checkpoint": str(weights)}
        return runt["python"], env, codec

    def call(self, case, command, directory, **options):
        python, env, codec = self.environment_for(case)
        flags = {**codec, "seed": self.plan["seed"], "output": directory, **options}
        cli = [python, "-m", "adaptivetokstream", command]
        for key, value in flags.items():
            if value is not None and value is not False:
                cli.append(f"--{key.replace('_', '-')}")
                if value is not True:
                    cli.append(str(value))
        gpu_run(env, cli, directory / "run.log", self.lock)

    def videos(self, cohort):
        return [self.args.sources / cohort["cohort"] / name for name in cohort["videos"]
                if self.args.video is None or name in self.args.video]

    def static(self, case, phase):
        cohort = self.plan[phase]
        profiles = []
        for source in self.videos(cohort):
            directory = self.args.artifacts / phase / case / source.name
            self.call(case, "experiments", directory, prepared=source, cohort=phase,
                      psnr_only=self.args.psnr_only or (
                          phase == "calibration" and self.args.skip_perceptual_calibration
                      ))
            for summary in directory.glob("*/rd/rd.json"):
                profiles.append(json.loads(summary.read_bytes()))
        if phase == "calibration" and profiles:
            freeze_prior(profiles, self.priors / f"{case}.json")

    def runtime(self, case):
        source = self.args.sources / "long" / self.plan["runtime"]["video"]
        for mode in ("direct", "incremental"):
            directory = self.args.results / "runtime" / case / mode
            if not (directory / "runtime.json").exists():
                self.call(case, "benchmark", directory, prepared=source,
                          repeats=self.plan["runtime"]["repetitions"], incremental=mode == "incremental")

    def socket(self, case):
        source = self.args.sources / "validation" / "blackswan"
        vod = self._vod_asset(case, source)
        caps = self._caps(case)
        for mode in ("vod", "live"):
            out = self.args.artifacts / "socket" / case / mode
            if not (out / "socket.json").exists():
                opts = {"asset": vod} if mode == "vod" else {"prepared": source}
                pol = "vod_waterfill" if (mode == "vod" and caps.supports_qp) else "fixed"
                self.call(case, "socket-demo", out, **opts, mode=mode, delay_ms=2000,
                          policy=pol, timeout=180, bandwidth_mbps=20)
            self._readback_result(case, source, out, mode, kind="socket")

    def _caps(self, case):
        spec = self.plan["cases"][case]
        return capabilities(BackendConfig(spec["backend"], variant=spec.get("variant"),
                                          layers=spec.get("layers")))

    def _vod_asset(self, case, source):
        caps = self._caps(case)
        if caps.supports_qp:
            asset = self.args.artifacts / "assets" / case / f"{source.name}_multi_qp"
            if not (asset / "ladder.json").exists():
                self.call(case, "encode-video", asset, prepared=source)
            return asset
        asset = self.args.artifacts / "historical" / case / source.name / "native_budget" / "asset"
        if not (asset / "asset.json").exists():
            asset = self.args.artifacts / "assets" / case / source.name
            if not (asset / "asset.json").exists():
                self.call(case, "encode-video", asset, prepared=source)
        return asset

    def compare(self, case, phase):
        if phase == "dynamic" and not self.plan["cases"][case].get("primary"):
            return
        prior = self.priors / f"{case}.json"
        if not prior.is_file():
            raise FileNotFoundError(f"freeze Calibration prior before dynamic evaluation: {prior}")
        for source in self.videos(self.plan["frozen"]):
            for mode in ("vod", "live"):
                plan = [p for p in self._scenarios(case, phase) if p[0] == mode]
                if plan:
                    self._replay_batch(case, phase, source, prior, mode, plan)

    def _replay_batch(self, case, phase, source, prior, mode, plan, *, warmup_train=None):
        python, env, codec = self.environment_for(case)
        root = self.args.artifacts / phase / case / source.name
        scenarios = []
        for _, policy, trace, seed, delay in plan:
            out = root / f"{mode}-{policy}-{trace}-{seed}-{delay}"
            scenarios.append({"mode": mode, "policy": policy,
                              "trace": str(self._trace(trace, seed)), "seed": seed,
                              "delay_ms": delay, "output": str(out)})
        asset = self._vod_asset(case, source) if mode == "vod" else None
        cfg = self.plan["dynamics"]
        report = root / f"{mode}-batch-result.json"
        request = {"prepared": str(source), "batch_result": str(report),
                   "asset": str(asset) if asset else None, "mode": mode, "codec": codec,
                   "prior": str(prior), "seed": self.plan["seed"], "scenarios": scenarios,
                   "network": {"initial_estimate_mbps": cfg["initial_estimate_mbps"],
                               "rtt_ms": cfg["rtt_ms"]},
                   "psnr_only": self.args.psnr_only,
                   "offline_rd": str(root / "_rd") if mode == "vod" and phase == "ablation" else None}
        if warmup_train is not None:
            request["warmup_train"] = str(warmup_train)
        package = root / f"{mode}-request.json"
        write_json(package, request)
        gpu_run(env, [python, "-m", "benchmarks", "replay", "--request", str(package)],
                root / f"{mode}-batch.log", self.lock)

    def _scenarios(self, case, phase):
        cfg = self.plan["dynamics"]
        caps = self._caps(case)
        if phase == "dynamic":
            policy = (
                "qp_only" if caps.layers == 1
                else "prefix_only" if not caps.supports_qp
                else "joint"
            )
            for mode in ("live", "vod"):
                for trace in cfg["traces"]:
                    for seed in cfg["random_seeds"] if trace == "random" else (self.plan["seed"],):
                        yield mode, policy, trace, seed, cfg["default_delay_ms"][mode]
                if case in ("pht-ld", "pht-hts", "sf-adaptok"):
                    for delay in cfg["delay_ms"]:
                        if delay != cfg["default_delay_ms"][mode]:
                            yield mode, policy, "stable", self.plan["seed"], delay
        elif caps.layers > 1:
            for trace in cfg["ablation_traces"]:
                vod_policies = (
                    ("fixed", "prefix_only", "joint", "content", "deadline_mpc", "oracle")
                    if caps.supports_qp
                    else ("fixed", "prefix_only", "content", "deadline_mpc", "oracle")
                )
                for policy in vod_policies:
                    yield "vod", policy, trace, self.plan["seed"], 1000
                live_policies = (
                    ("fixed", "qp_only", "joint", "prefix_only", "deadline_mpc")
                    if caps.supports_qp
                    else ("fixed", "prefix_only", "deadline_mpc")
                )
                for policy in live_policies:
                    yield "live", policy, trace, self.plan["seed"], 500

    def _simulate(self, case, source, directory, mode, policy, trace, seed, delay):
        opts = {"prepared": source} if mode == "live" else {"asset": self._vod_asset(case, source)}
        prior = self.priors / f"{case}.json"
        if not prior.is_file():
            raise FileNotFoundError(f"freeze Calibration prior before dynamic evaluation: {prior}")
        if mode == "vod" and policy in ("content", "deadline_mpc", "oracle"):
            asset = opts["asset"]
            table = directory.parent / "_rd/rd.json"
            if not table.is_file():
                self.call(case, "profile-codec", table.parent, prepared=source, asset=asset, psnr_only=True)
            opts["rd"] = table
        trace_path = self._trace(trace, seed)
        self.call(case, "simulate", directory, **opts, mode=mode, policy=policy, trace=trace_path,
                  prior=prior, delay_ms=delay, seed=seed, save_video=True,
                  rtt_ms=self.plan["dynamics"]["rtt_ms"],
                  initial_estimate_mbps=self.plan["dynamics"]["initial_estimate_mbps"])

    def _trace(self, trace, seed):
        if trace == "swift":
            return self.swift / "streamer/datasets/test/oboe_trace_2"
        folder = self.args.results / "manifests/traces"
        path = folder / f"{trace}-{seed}.txt"
        if path.exists():
            return path
        common = {
            "stable": [(0.0, 2.5)],
            "pre_encode_change": [(0.0, 7.0), (0.035, 0.8), (0.65, 5.0)],
            "post_encode_drop": [(0.0, 7.0), (0.28, 0.35), (0.57, 7.0)],
            "recovery": [(0.0, 0.4), (0.52, 9.0), (1.25, 2.4)],
        }
        knots = ([(i * 0.09, float(r)) for i, r in enumerate(np.random.default_rng(seed).uniform(0.25, 8.0, 25))]
                 if trace == "random" else common[trace])
        folder.mkdir(parents=True, exist_ok=True)
        rows = [(0.0, knots[0][1]), *[(t, r) for (_, r), (t, _) in pairwise(knots)],
                (120.0, knots[-1][1])]
        path.write_text("".join(f"{t:.9f} {rate:.9f}\n" for t, rate in rows))
        return path

    def _readback_result(self, case, source, directory, mode, *, kind):
        output = directory / "evaluation"
        if kind == "simulation":
            reconstruction = directory / "reconstruction.nut"
            log = directory / "simulation.json"
        else:
            reconstruction = directory / "receiver/reconstruction.nut"
            log = directory / "receiver/receiver.json"
        if not (output / "evaluation.json").exists():
            self.call(case, "evaluate", output, prepared=source, reconstruction=reconstruction,
                      log=log, psnr_only=self.args.psnr_only)
        if kind == "socket":
            final = self.args.results / "socket" / case / mode
            report = json.loads((directory / "socket.json").read_bytes())
            report["evaluation"] = json.loads((output / "evaluation.json").read_bytes())
            write_json(final / "socket.json", report)

    def run(self):
        for phase in self.args.phase:
            for case in self.cases:
                try:
                    if phase in ("calibration", "historical", "frozen"):
                        self.static(case, phase)
                    elif phase == "runtime":
                        self.runtime(case)
                    elif phase == "socket":
                        self.socket(case)
                    else:
                        self.compare(case, phase)
                except (ValueError, OSError, subprocess.CalledProcessError) as error:
                    self.failures.append({"phase": phase, "case": case, "error": str(error)})
                    print(f"[{phase}/{case}] {error}", flush=True)
        return self.failures


if __name__ == "__main__":
    args = arguments()
    matrix = Matrix(args)
    failures = matrix.run()
    phase_tag = "-".join(args.phase)
    write_json(args.results / "manifests" / f"matrix-{phase_tag}.json",
               {"phases": args.phase, "cases": matrix.cases, "videos": args.video, "failures": failures})
    raise SystemExit(bool(failures))

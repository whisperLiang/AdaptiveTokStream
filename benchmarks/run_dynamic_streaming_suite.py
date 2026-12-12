"""Step 4 Level 1 Large-Scale Dynamic Streaming Suite: E2, E3.1/E3.3, Group C, E5 Ablations, & SF-AdapTok/VOD."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from adaptivetokstream.asset import encode_video, load_vod_asset
from adaptivetokstream.backends.contracts import (
    CodecCapabilities,
    EncodedUnit,
    FrameBatch,
    PrefixPoint,
    ProgressiveBackend,
    UnitDescriptor,
)
from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.cli import _seed
from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
from adaptivetokstream.media import PreparedVideo, read_prepared, write_json
from adaptivetokstream.metrics import QualityMetrics
from adaptivetokstream.network import BandwidthTrace
from adaptivetokstream.profiling import write_csv
from adaptivetokstream.simulator import Simulation, make_hello, scheduler_for
from benchmarks.baselines.realtime_traditional import simulate_traditional_live
from benchmarks.dynamic_eval_common import (
    cached_ref_yuv,
    frozen_auxiliary_qoe,
    score_displayed_timeline,
)

ROOT = Path(__file__).resolve().parents[1]
COHORT_MANIFEST = ROOT / "artifacts/dynamic_streaming_eval/manifests/video_cohorts.json"
TRACE_MANIFEST = ROOT / "artifacts/dynamic_streaming_eval/manifests/trace_manifest.json"
CAL_DIR = ROOT / "artifacts/dynamic_streaming_eval/calibration"
OUT_DIR = ROOT / "artifacts/dynamic_streaming_eval/level1_streaming"
SWIFT_ROOT = ROOT / "third_party/swift"

NATIVE_PY = os.environ.get("ATS_NATIVE_PYTHON", sys.executable)
PHT_WEIGHTS = Path(os.environ.get("ATS_PHT_TOK_WEIGHTS", ROOT / "artifacts/weights/PHT-Tok"))
SF_WEIGHTS = Path(os.environ.get("ATS_SF_ADAPTOK_WEIGHTS", ROOT / "artifacts/weights/SF-AdapTok"))
ADAPTOK_WEIGHTS = Path(os.environ.get("ATS_ADAPTOK_WEIGHTS", ROOT / "artifacts/weights/AdapTok"))
NATIVE_WEIGHTS = Path(os.environ.get("ATS_OFFICIAL_WEIGHTS", Path.home() / "CP-AdapTok/checkpoints"))
ADAPTOK_PY = os.environ.get(
    "ATS_ADAPTOK_PYTHON",
    str(Path.home() / "CP-AdapTok/.venv-adaptok-official/bin/python"),
)


class FrameCollector:
    def __init__(self) -> None:
        self.frames: list[np.ndarray] = []

    def __call__(self, pixels: np.ndarray, pts_us: int) -> None:
        _ = pts_us
        self.frames.append(np.ascontiguousarray(pixels))


class LockedQPEncoder:
    """Force an encoder to replay exact pre-recorded per-unit QPs for paired E5.1 isolation."""

    def __init__(self, inner: Any, qp_by_unit: dict[int, int]):
        self.inner = inner
        self.qp_by_unit = qp_by_unit

    def encode(self, frames: FrameBatch, *, qp: int | None = None, force_intra: bool = False) -> EncodedUnit:
        uid = frames.frame_ids[0]
        forced_qp = self.qp_by_unit.get(uid, qp)
        return self.inner.encode(frames, qp=forced_qp, force_intra=force_intra)

    def reset(self) -> None:
        self.inner.reset()

    def close(self) -> None:
        self.inner.close()


class SubsampledPrefixBackend:
    """Wrap PHT-LD (8 layers) to expose 2 or 4 legal progressive prefixes for E5.2 sensitivity."""

    def __init__(self, inner: ProgressiveBackend, keep_stages: tuple[int, ...]):
        self.inner = inner
        self.keep_stages = keep_stages
        ref_phys = inner.capabilities.reference_stage
        assert ref_phys in keep_stages, f"reference_stage {ref_phys} must be kept in {keep_stages}"
        new_ref = keep_stages.index(ref_phys) + 1
        self._caps = CodecCapabilities(
            frames_per_unit=inner.capabilities.frames_per_unit,
            layers=len(keep_stages),
            reference_stage=new_ref,
            qp_candidates=inner.capabilities.qp_candidates,
            incremental_entropy_decode=inner.capabilities.incremental_entropy_decode,
            max_active_decode_sessions=inner.capabilities.max_active_decode_sessions,
            intra_frames_per_unit=inner.capabilities.intra_frames_per_unit,
            intra_layers=inner.capabilities.intra_layers,
            isolate_native_peers=inner.capabilities.isolate_native_peers,
        )
        self._stage_map = {i + 1: phys for i, phys in enumerate(keep_stages)}
        self._orig_descriptors: dict[int, UnitDescriptor] = {}

    @property
    def identity(self):
        return self.inner.identity

    @property
    def capabilities(self) -> CodecCapabilities:
        return self._caps

    def create_encoder(self):
        enc = self.inner.create_encoder()
        keep = self.keep_stages
        orig_map = self._orig_descriptors

        class _EncWrap:
            def encode(self, frames: FrameBatch, *, qp: int | None = None, force_intra: bool = False) -> EncodedUnit:
                u = enc.encode(frames, qp=qp, force_intra=force_intra)
                d = u.descriptor
                orig_map[d.unit_id] = d
                if d.is_intra:
                    return u
                new_prefixes = tuple(
                    PrefixPoint(i + 1, d.prefixes[phys - 1].end_offset, d.prefixes[phys - 1].container_bytes)
                    for i, phys in enumerate(keep)
                )
                new_ref = keep.index(d.reference_stage) + 1 if d.reference_stage else 0
                nd = UnitDescriptor(
                    d.unit_id, d.frame_ids, d.pts_us, d.width, d.height,
                    d.codec, new_prefixes, d.qp, d.reference_version, new_ref, d.is_intra, d.dependency,
                )
                return EncodedUnit(nd, u.payload)

            def reset(self) -> None:
                orig_map.clear()
                enc.reset()

            def close(self) -> None:
                orig_map.clear()
                enc.close()

        return _EncWrap()

    def create_decoder(self, *, isolated: bool = False):
        dec = self.inner.create_decoder(isolated=isolated)
        smap = self._stage_map
        orig_map = self._orig_descriptors

        class _DecWrap:
            def decode_fragment(self, descriptor: UnitDescriptor, offset: int, payload: bytes, stage: int, *, render: bool = True):
                orig_d = orig_map.get(descriptor.unit_id, descriptor)
                phys = stage if descriptor.is_intra else smap[stage]
                res = dec.decode_fragment(orig_d, offset, payload, phys, render=render)
                if not descriptor.is_intra:
                    rev = {v: k for k, v in smap.items()}
                    from dataclasses import replace as _rep
                    res = _rep(res, stage=rev.get(res.stage, stage))
                return res

            def retire(self, unit_id: int) -> None:
                orig_map.pop(unit_id, None)
                dec.retire(unit_id)

            def reset(self) -> None:
                orig_map.clear()
                dec.reset()

            def close(self) -> None:
                orig_map.clear()
                dec.close()

        return _DecWrap()


def _prior_path_for(tag: str) -> Path:
    mapping = {
        "pht_ld": CAL_DIR / "pht_ld_l8/stage-prior.json",
        "pht_ld_l16": CAL_DIR / "pht_ld_l16/stage-prior.json",
        "pht_hts": CAL_DIR / "pht_hts_l8/stage-prior.json",
        "pht_hts_l16": CAL_DIR / "pht_hts_l16/stage-prior.json",
        "native_ld": CAL_DIR / "native_ld/stage-prior.json",
        "native_hts": CAL_DIR / "native_hts/stage-prior.json",
        "sf_adaptive": CAL_DIR / "sf_adaptive/stage-prior.json",
        "sf_uniform": CAL_DIR / "sf_uniform/stage-prior.json",
        "adaptok_s128": CAL_DIR / "adaptok_s128/stage-prior.json",
    }
    return mapping[tag]


def _run_neural_sim(
    *,
    run_dir: Path,
    backend: ProgressiveBackend,
    backend_cfg: BackendConfig,
    prior_path: Path,
    cal_manifest: dict[str, Any],
    video: PreparedVideo,
    ref_yuv: Path,
    trace_rec: dict[str, Any],
    mode: str,
    policy: str,
    delay_ms: int,
    metrics: QualityMetrics,
    qp: int | None = None,
    bandwidth_bias: float = 0.0,
    encoder: Any = None,
    decoder: Any = None,
    vod_asset: Any = None,
    save_series: bool = False,
    dump_frames: list[int] | None = None,
    streaming_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sum_path = run_dir / "summary.json"
    if sum_path.is_file():
        return json.loads(sum_path.read_bytes())

    _seed(272026)
    tpath = Path(trace_rec["path"])
    rtt_ms = float(trace_rec.get("rtt_ms", 40.0))
    jitter_ms = float(trace_rec.get("jitter_ms", 6.0))
    cfg_policy = "deadline_mpc" if (policy == "oracle" and mode == "live") else policy
    s_extra = dict(streaming_extra or {})
    cfg = Config(
        codec=backend_cfg,
        network=NetworkConfig(
            rtt_ms=rtt_ms,
            jitter_ms=jitter_ms,
            trace_path=tpath,
            swift_path=SWIFT_ROOT,
            bandwidth_bias=bandwidth_bias,
        ),
        streaming=StreamingConfig(
            mode=mode,
            policy=cfg_policy,
            delay_ms=delay_ms,
            qp=qp,
            buffer_max_s=30.0 if mode == "vod" else None,
            **s_extra,
        ),
        seed=272026,
    ).validate()

    hello = make_hello(cfg, backend, vod_asset, None if mode == "vod" else video)
    trace = BandwidthTrace.from_swift(tpath, SWIFT_ROOT)
    future = trace.finish if policy == "oracle" else None
    rd_path = None
    if policy == "oracle" and vod_asset is not None:
        rd_path = vod_asset.path.parent / "rd/rd.json"
    # Note: for live oracle, allow trace.finish future service with prior quality
    if policy == "oracle" and mode == "live":
        from adaptivetokstream.estimator import StagePriorEstimator
        from adaptivetokstream.scheduler import AdaptiveScheduler, Policy as Pol
        prior_est = StagePriorEstimator.load(prior_path, hello.codec)
        scheduler = AdaptiveScheduler(Pol.ORACLE, prior_est, prior_est, horizon_ms=cfg.streaming.horizon_ms, vod=False, oracle_service=future)
    else:
        scheduler = scheduler_for(cfg, prior_path, rd_path, future, hello=hello, asset_key=vod_asset.metadata["cache_key"] if vod_asset is not None else None)

    collector = FrameCollector()
    sim = Simulation(
        cfg, hello, backend, scheduler, trace,
        vod_asset, None if mode == "vod" else video,
        sink=collector, encoder=encoder, decoder=decoder,
    )
    report = sim.run()
    row = score_displayed_timeline(
        video, collector.frames, report, metrics,
        ref_yuv=ref_yuv, compute_vmaf_flag=True, vmaf_threads=16, save_vmaf_series=save_series,
    )
    encoded_qps = {
        str(ev["unit"]): int(ev["qp"])
        for ev in report.get("events", [])
        if ev.get("kind") == "ENCODE_DONE" and ev.get("qp") is not None
    }
    if not encoded_qps:
        encoded_qps = {
            str(ev["unit"]): int(ev["qp"])
            for ev in report.get("sender_events", [])
            if ev.get("kind") == "PACKET_ENQUEUED" and ev.get("qp") is not None
        }
    row["encoded_qps"] = encoded_qps
    row["qoe_aux"] = frozen_auxiliary_qoe(row, cal_manifest)
    row["video"] = video.path.name
    row["trace"] = trace_rec["name"]
    row["scenario"] = trace_rec.get("scenario", "diagnostic")
    row["delay_ms"] = delay_ms
    row["mode"] = mode
    row["policy"] = policy

    if save_series:
        # Build 100ms time-series from sender events & trace
        row["sender_events"] = report.get("sender_events", [])
        row["trace_samples"] = [{"t": round(t, 3), "mbps": round(m, 4)} for t, m in zip(trace.times, trace.mbps, strict=True)]

    if dump_frames:
        fd = run_dir / "frame_dumps"
        fd.mkdir(parents=True, exist_ok=True)
        for fi in dump_frames:
            if 0 <= fi < len(collector.frames):
                bgr = cv2.cvtColor(collector.frames[fi], cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(fd / f"frame_{fi:04d}.png"), bgr)

    write_json(sum_path, row)
    return row


def _run_trad_sim(
    *,
    run_dir: Path,
    kind: str,
    cal_manifest: dict[str, Any],
    video: PreparedVideo,
    trace_rec: dict[str, Any],
    delay_ms: int,
    metrics: QualityMetrics,
    save_series: bool = False,
    dump_frames: list[int] | None = None,
) -> dict[str, Any]:
    sum_path = run_dir / "summary.json"
    if sum_path.is_file():
        return json.loads(sum_path.read_bytes())

    tpath = Path(trace_rec["path"])
    trace = BandwidthTrace.from_swift(tpath, SWIFT_ROOT)
    res = simulate_traditional_live(
        video, trace, kind=kind, delay_ms=delay_ms,
        rtt_ms=float(trace_rec.get("rtt_ms", 40.0)),
        jitter_ms=float(trace_rec.get("jitter_ms", 6.0)),
        initial_mbps=3.0, seed=272026, metrics=metrics, compute_vmaf_flag=True,
        dump_dir=(run_dir / "frame_dumps") if dump_frames else None,
        dump_frames=dump_frames,
    )
    if not save_series:
        res.pop("time_series", None)
        res.pop("vmaf_per_frame", None)
        res.pop("psnr_per_frame", None)
        res.pop("playback", None)
    else:
        res["trace_samples"] = [{"t": round(t, 3), "mbps": round(m, 4)} for t, m in zip(trace.times, trace.mbps, strict=True)]

    res["qoe_aux"] = frozen_auxiliary_qoe(res, cal_manifest)
    res["video"] = video.path.name
    res["trace"] = trace_rec["name"]
    res["scenario"] = trace_rec.get("scenario", "diagnostic")
    res["delay_ms"] = delay_ms
    res["mode"] = "live"
    res["policy"] = kind
    write_json(sum_path, res)
    return res


def _slice_prepared(v: PreparedVideo, max_frames: int) -> PreparedVideo:
    if len(v.pts_us) <= max_frames:
        return v
    return PreparedVideo(v.path, v.frames[:max_frames], v.pts_us[:max_frames], v.fps, v.metadata)


def _run_pht_worker(suite: str, device: str) -> None:
    _seed(272026)
    cohorts = json.loads(COHORT_MANIFEST.read_bytes())
    traces = json.loads(TRACE_MANIFEST.read_bytes())
    cal = json.loads((CAL_DIR / "frozen_calibration_manifest.json").read_bytes())
    metrics = QualityMetrics(device, perceptual=True, batch_size=24, include_dists=False)

    all_videos = {v["name"]: read_prepared(Path(v["path"])) for v in cohorts["streaming_test"]}
    all_refs = {vn: cached_ref_yuv(v, f"{vn}_{len(v.pts_us)}f") for vn, v in all_videos.items()}
    videos_150 = {vn: _slice_prepared(v, 150) for vn, v in all_videos.items()}
    refs_150 = {vn: cached_ref_yuv(v, f"{vn}_{len(v.pts_us)}f") for vn, v in videos_150.items()}

    # Build reusable backends
    cfg_pht_ld = BackendConfig("pht_ld", variant="drec", layers=8, checkpoint=PHT_WEIGHTS, device=device)
    b_pht_ld = build_backend(cfg_pht_ld)
    enc_ld = b_pht_ld.create_encoder()
    dec_ld = b_pht_ld.create_decoder()

    cfg_nat_ld = BackendConfig("native_ld", variant="drec", checkpoint=NATIVE_WEIGHTS, device=device)
    b_nat_ld = build_backend(cfg_nat_ld)
    enc_nat_ld = b_nat_ld.create_encoder()
    dec_nat_ld = b_nat_ld.create_decoder(isolated=True)

    def _run_pair(tag: str, vname: str, tr: dict[str, Any], delay_ms: int, policy: str, *,
                  b_obj=b_pht_ld, b_cfg=cfg_pht_ld, prior=_prior_path_for("pht_ld"),
                  enc=enc_ld, dec=dec_ld, qp=None, bias=0.0, save_series=False, dump_frames=None,
                  suite_dir="e2_400", use_150: bool = False):
        rdir = OUT_DIR / suite_dir / tag / f"{vname}__{tr['name']}__d{delay_ms}"
        v_use = videos_150[vname] if use_150 else all_videos[vname]
        r_use = refs_150[vname] if use_150 else all_refs[vname]
        row = _run_neural_sim(
            run_dir=rdir, backend=b_obj, backend_cfg=b_cfg, prior_path=prior, cal_manifest=cal,
            video=v_use, ref_yuv=r_use, trace_rec=tr,
            mode="live", policy=policy, delay_ms=delay_ms, metrics=metrics,
            qp=qp, bandwidth_bias=bias, encoder=enc, decoder=dec,
            save_series=save_series, dump_frames=dump_frames,
        )
        row["method"] = tag
        return row

    if suite in ("e2_400", "all"):
        rows: list[dict[str, Any]] = []
        # Full 300f/99f Panel A (12 videos x 8 stratified traces) + Panel B (4 anchors x 16 stratified traces)
        strat16 = traces["stratified_test_traces_16"]
        strat8 = strat16[:8]
        all_vnames = [v["name"] for v in cohorts["streaming_test"]]
        anchors4 = ["ReadySteadyGo", "mae_lecture", "soapbox", "dance-twirl"]
        raw_pairs = [(vn, tr) for vn in all_vnames for tr in strat8] + [
            (vn, tr) for vn in anchors4 for tr in strat16
        ]
        seen_pairs: set[tuple[str, str]] = set()
        pairs: list[tuple[str, dict[str, Any]]] = []
        for vn, tr in raw_pairs:
            key = (vn, tr["name"])
            if key not in seen_pairs:
                seen_pairs.add(key)
                pairs.append((vn, tr))
        for vn, tr in pairs:
            rows.append(_run_pair("ATS_PHT_LD", vn, tr, 400, "deadline_mpc"))
            rows.append(_run_pair("PHT_LD_Full_Only", vn, tr, 400, "full_only"))
            rows.append(_run_pair("PHT_LD_Atomic_Stage", vn, tr, 400, "atomic_stage"))
            rows.append(_run_pair(
                "Native_DCVC_LD", vn, tr, 400, "qp_only",
                b_obj=b_nat_ld, b_cfg=cfg_nat_ld, prior=_prior_path_for("native_ld"),
                enc=enc_nat_ld, dec=dec_nat_ld,
            ))
        write_csv(OUT_DIR / "e2_400_pht.csv", rows)

    if suite in ("e2_pareto", "all"):
        rows_p: list[dict[str, Any]] = []
        pareto_vids = ["ReadySteadyGo", "mae_lecture", "soapbox"]
        strat8 = traces["stratified_test_traces_16"][:8]
        for dms in (100, 200, 400, 500, 800):
            for vn in pareto_vids:
                for tr in strat8:
                    rows_p.append(_run_pair("ATS_PHT_LD", vn, tr, dms, "deadline_mpc", suite_dir="e2_pareto", use_150=True))
                    rows_p.append(_run_pair("PHT_LD_Full_Only", vn, tr, dms, "full_only", suite_dir="e2_pareto", use_150=True))
                    rows_p.append(_run_pair(
                        "Native_DCVC_LD", vn, tr, dms, "qp_only",
                        b_obj=b_nat_ld, b_cfg=cfg_nat_ld, prior=_prior_path_for("native_ld"),
                        enc=enc_nat_ld, dec=dec_nat_ld, suite_dir="e2_pareto", use_150=True,
                    ))
        write_csv(OUT_DIR / "e2_pareto_ld.csv", rows_p)

    if suite in ("e3_adaptation", "all"):
        rows_e3: list[dict[str, Any]] = []
        dumps = [170, 200, 230]
        for vn in ("ReadySteadyGo", "mae_lecture"):
            # Save ground truth PNGs for Figure 4
            gt_dir = OUT_DIR / "e3_adaptation/ground_truth" / vn
            gt_dir.mkdir(parents=True, exist_ok=True)
            vobj = all_videos[vn]
            for fi in dumps:
                bgr = cv2.cvtColor(np.ascontiguousarray(vobj.frames[fi].transpose(1, 2, 0)), cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(gt_dir / f"frame_{fi:04d}.png"), bgr)
            for tr in traces["diagnostic_traces"]:
                rows_e3.append(_run_pair("ATS_PHT_LD", vn, tr, 400, "deadline_mpc", save_series=True, dump_frames=dumps, suite_dir="e3_adaptation"))
                rows_e3.append(_run_pair("PHT_LD_Full_Only", vn, tr, 400, "full_only", save_series=True, dump_frames=dumps, suite_dir="e3_adaptation"))
                rows_e3.append(_run_pair(
                    "Native_DCVC_LD", vn, tr, 400, "qp_only",
                    b_obj=b_nat_ld, b_cfg=cfg_nat_ld, prior=_prior_path_for("native_ld"),
                    enc=enc_nat_ld, dec=dec_nat_ld, save_series=True, dump_frames=dumps, suite_dir="e3_adaptation",
                ))
        write_json(OUT_DIR / "e3_adaptation_pht.json", rows_e3)

    if suite in ("e3_group_c", "all"):
        rows_c: list[dict[str, Any]] = []
        vids_c = ["ReadySteadyGo", "mae_lecture", "soapbox"]
        keep_scen_c = {"N2_home_wifi", "N4_stationary_4g5g", "N5_walking_mobility", "N6_driving_handover"}
        for rho_key, trecs in cal["group_c_traces"].items():
            sub_trecs = [tr for tr in trecs if tr.get("scenario") in keep_scen_c]
            for vn in vids_c:
                for tr in sub_trecs:
                    r1 = _run_pair("ATS_PHT_LD", vn, tr, 400, "deadline_mpc", suite_dir=f"e3_group_c/{rho_key}", use_150=True)
                    r1["rho"] = tr["rho"]
                    r2 = _run_pair("PHT_LD_Full_Only", vn, tr, 400, "full_only", suite_dir=f"e3_group_c/{rho_key}", use_150=True)
                    r2["rho"] = tr["rho"]
                    r3 = _run_pair(
                        "Native_DCVC_LD", vn, tr, 400, "qp_only",
                        b_obj=b_nat_ld, b_cfg=cfg_nat_ld, prior=_prior_path_for("native_ld"),
                        enc=enc_nat_ld, dec=dec_nat_ld, suite_dir=f"e3_group_c/{rho_key}", use_150=True,
                    )
                    r3["rho"] = tr["rho"]
                    rows_c.extend([r1, r2, r3])
        write_csv(OUT_DIR / "e3_group_c_pht.csv", rows_c)

    if suite in ("e5_ablation", "all"):
        rows_a: list[dict[str, Any]] = []
        ab_vids = ["ReadySteadyGo", "ShakeNDry", "mae_lecture", "soapbox"]
        strat8 = traces["stratified_test_traces_16"][:8]
        for vn in ab_vids:
            for tr in strat8:
                rows_a.append(_run_pair("A0_Native_FixedQP", vn, tr, 400, "fixed", qp=32, b_obj=b_nat_ld, b_cfg=cfg_nat_ld, prior=_prior_path_for("native_ld"), enc=enc_nat_ld, dec=dec_nat_ld, suite_dir="e5_ablation", use_150=True))
                rows_a.append(_run_pair("A1_Native_DynQP_NoDL", vn, tr, 400, "no_deadline", b_obj=b_nat_ld, b_cfg=cfg_nat_ld, prior=_prior_path_for("native_ld"), enc=enc_nat_ld, dec=dec_nat_ld, suite_dir="e5_ablation", use_150=True))
                rows_a.append(_run_pair("A2_Native_DynQP_DL", vn, tr, 400, "qp_only", b_obj=b_nat_ld, b_cfg=cfg_nat_ld, prior=_prior_path_for("native_ld"), enc=enc_nat_ld, dec=dec_nat_ld, suite_dir="e5_ablation", use_150=True))
                r_a3 = _run_pair("A3_PHT_Full_Only", vn, tr, 400, "full_only", save_series=True, suite_dir="e5_ablation", use_150=True)
                rows_a.append(r_a3)
                rows_a.append(_run_pair("A3b_PHT_Atomic_Stage", vn, tr, 400, "atomic_stage", suite_dir="e5_ablation", use_150=True))
                rows_a.append(_run_pair("A4_PHT_FixedQP_Prog", vn, tr, 400, "prefix_only", qp=32, suite_dir="e5_ablation", use_150=True))
                rows_a.append(_run_pair("A4b_PHT_FixedQP_FullOnly", vn, tr, 400, "full_only", qp=32, suite_dir="e5_ablation", use_150=True))
                rows_a.append(_run_pair("A5_PHT_NoDeadline_Prog", vn, tr, 400, "no_deadline", suite_dir="e5_ablation", use_150=True))
                rows_a.append(_run_pair("A6_ATS_Full", vn, tr, 400, "deadline_mpc", suite_dir="e5_ablation", use_150=True))

                # Paired fixed-encoding-decision isolation (A6-paired vs A3-paired using identical unit QPs)
                raw_qps = r_a3.get("encoded_qps") or {
                    str(ev["unit"]): int(ev["qp"])
                    for ev in r_a3.get("sender_events", [])
                    if ev.get("kind") == "PACKET_ENQUEUED" and ev.get("qp") is not None
                }
                qp_map = {int(k): int(v) for k, v in raw_qps.items()}
                if qp_map:
                    locked_enc = LockedQPEncoder(enc_ld, qp_map)
                    rows_a.append(_run_pair("A6_Paired_LockedQP", vn, tr, 400, "deadline_mpc", enc=locked_enc, suite_dir="e5_ablation", use_150=True))
        write_csv(OUT_DIR / "e5_ablation.csv", rows_a)

    if suite in ("e5_bias", "all"):
        rows_b: list[dict[str, Any]] = []
        vids_b = ["ReadySteadyGo", "mae_lecture", "soapbox"]
        strat_b = [tr for tr in traces["stratified_test_traces_16"][:8] if tr["scenario"] in ("N2_home_wifi", "N4_stationary_4g5g", "N5_walking_mobility", "N8_shared_uplink")]
        for eps in (-0.30, -0.20, -0.10, 0.0, 0.10, 0.20, 0.30):
            etag = f"eps_{int(round(eps * 100)):+d}"
            for vn in vids_b:
                for tr in strat_b:
                    r1 = _run_pair(f"ATS_PHT_LD_{etag}", vn, tr, 400, "deadline_mpc", bias=eps, suite_dir=f"e5_bias/{etag}", use_150=True)
                    r1["eps"] = eps; r1["family"] = "ATS_PHT_LD"
                    r2 = _run_pair(f"PHT_LD_Full_{etag}", vn, tr, 400, "full_only", bias=eps, suite_dir=f"e5_bias/{etag}", use_150=True)
                    r2["eps"] = eps; r2["family"] = "PHT_LD_Full_Only"
                    r3 = _run_pair(f"Native_LD_{etag}", vn, tr, 400, "qp_only", bias=eps, b_obj=b_nat_ld, b_cfg=cfg_nat_ld, prior=_prior_path_for("native_ld"), enc=enc_nat_ld, dec=dec_nat_ld, suite_dir=f"e5_bias/{etag}", use_150=True)
                    r3["eps"] = eps; r3["family"] = "Native_DCVC_LD"
                    rows_b.extend([r1, r2, r3])
        # Oracle upper bound (eps=oracle)
        for vn in vids_b:
            for tr in strat_b:
                ro = _run_pair("ATS_PHT_LD_oracle", vn, tr, 400, "oracle", suite_dir="e5_bias/oracle", use_150=True)
                ro["eps"] = "oracle"; ro["family"] = "ATS_PHT_LD_Oracle"
                rows_b.append(ro)
        write_csv(OUT_DIR / "e5_bias.csv", rows_b)

    if suite in ("e5_prefixes", "all"):
        rows_k: list[dict[str, Any]] = []
        vids_k = ["ReadySteadyGo", "mae_lecture", "soapbox"]
        strat8 = traces["stratified_test_traces_16"][:8]
        for k_cnt, keep in [(2, (5, 8)), (4, (2, 4, 5, 8))]:
            b_sub = SubsampledPrefixBackend(b_pht_ld, keep)
            enc_sub = b_sub.create_encoder()
            dec_sub = b_sub.create_decoder()
            # Build matching subsampled prior
            raw_p = json.loads(_prior_path_for("pht_ld").read_bytes())
            rev = {p: i + 1 for i, p in enumerate(keep)}
            sub_rows = []
            for r in raw_p["rows"]:
                if r["intra"] or r["stage"] in keep:
                    nr = dict(r)
                    if not r["intra"]:
                        nr["stage"] = rev[r["stage"]]
                    sub_rows.append(nr)
            sub_prior = OUT_DIR / f"e5_prefixes/prior_k{k_cnt}.json"
            write_json(sub_prior, {**raw_p, "rows": sub_rows})
            for vn in vids_k:
                for tr in strat8:
                    rk = _run_pair(f"ATS_PHT_LD_K{k_cnt}", vn, tr, 400, "deadline_mpc", b_obj=b_sub, b_cfg=cfg_pht_ld, prior=sub_prior, enc=enc_sub, dec=dec_sub, suite_dir=f"e5_prefixes/k{k_cnt}", use_150=True)
                    rk["prefix_count"] = k_cnt
                    rows_k.append(rk)
            enc_sub.close(); dec_sub.close()
        for vn in vids_k:
            for tr in strat8:
                r8 = _run_pair("ATS_PHT_LD_K8", vn, tr, 400, "deadline_mpc", suite_dir="e5_prefixes/k8", use_150=True)
                r8["prefix_count"] = 8
                rows_k.append(r8)
        # K=16
        cfg_16 = BackendConfig("pht_ld", variant="drec", layers=16, checkpoint=PHT_WEIGHTS, device=device)
        b_16 = build_backend(cfg_16)
        enc_16 = b_16.create_encoder(); dec_16 = b_16.create_decoder()
        for vn in vids_k:
            for tr in strat8:
                r16 = _run_pair("ATS_PHT_LD_K16", vn, tr, 400, "deadline_mpc", b_obj=b_16, b_cfg=cfg_16, prior=_prior_path_for("pht_ld_l16"), enc=enc_16, dec=dec_16, suite_dir="e5_prefixes/k16", use_150=True)
                r16["prefix_count"] = 16
                rows_k.append(r16)
        enc_16.close(); dec_16.close(); del b_16
        write_csv(OUT_DIR / "e5_prefixes.csv", rows_k)

    # Run ATS_PHT_LD @ 500ms before tearing down LD models so e2_500 includes PHT-LD cross-architecture anchor
    rows_500_ld: list[dict[str, Any]] = []
    vids_500 = ["ReadySteadyGo", "ShakeNDry", "mae_lecture", "soapbox"]
    if suite in ("e2_500", "all"):
        strat8 = traces["stratified_test_traces_16"][:8]
        for vn in vids_500:
            for tr in strat8:
                rows_500_ld.append(_run_pair("ATS_PHT_LD", vn, tr, 500, "deadline_mpc", suite_dir="e2_500", use_150=True))

    # HT-S + 500ms & Pareto & 1500ms near-live + VOD
    enc_ld.close(); dec_ld.close()
    enc_nat_ld.close(); dec_nat_ld.close()
    del b_pht_ld, b_nat_ld
    torch.cuda.empty_cache()

    if suite in ("e2_500", "e2_pareto", "ext_sf_vod", "all"):
        cfg_hts = BackendConfig("pht_hts", variant="drec", layers=8, checkpoint=PHT_WEIGHTS, device=device)
        b_hts = build_backend(cfg_hts); enc_hts = b_hts.create_encoder(); dec_hts = b_hts.create_decoder()
        cfg_nat_hts = BackendConfig("native_hts", variant="drec", checkpoint=NATIVE_WEIGHTS, device=device)
        b_nat_hts = build_backend(cfg_nat_hts); enc_nat_hts = b_nat_hts.create_encoder(); dec_nat_hts = b_nat_hts.create_decoder(isolated=True)

        if suite in ("e2_500", "all"):
            rows_500: list[dict[str, Any]] = list(rows_500_ld)
            strat8 = traces["stratified_test_traces_16"][:8]
            for vn in vids_500:
                for tr in strat8:
                    rows_500.append(_run_pair("ATS_PHT_HTS", vn, tr, 500, "deadline_mpc", b_obj=b_hts, b_cfg=cfg_hts, prior=_prior_path_for("pht_hts"), enc=enc_hts, dec=dec_hts, suite_dir="e2_500", use_150=True))
                    rows_500.append(_run_pair("PHT_HTS_Full_Only", vn, tr, 500, "full_only", b_obj=b_hts, b_cfg=cfg_hts, prior=_prior_path_for("pht_hts"), enc=enc_hts, dec=dec_hts, suite_dir="e2_500", use_150=True))
                    rows_500.append(_run_pair("Native_DCVC_HTS", vn, tr, 500, "qp_only", b_obj=b_nat_hts, b_cfg=cfg_nat_hts, prior=_prior_path_for("native_hts"), enc=enc_nat_hts, dec=dec_nat_hts, suite_dir="e2_500", use_150=True))
            write_csv(OUT_DIR / "e2_500_hts.csv", rows_500)

        if suite in ("e2_pareto", "all"):
            rows_ph: list[dict[str, Any]] = []
            pareto_vids = ["ReadySteadyGo", "mae_lecture", "soapbox"]
            strat8 = traces["stratified_test_traces_16"][:8]
            for dms in (100, 200, 400, 500, 800):
                for vn in pareto_vids:
                    for tr in strat8:
                        rows_ph.append(_run_pair("ATS_PHT_HTS", vn, tr, dms, "deadline_mpc", b_obj=b_hts, b_cfg=cfg_hts, prior=_prior_path_for("pht_hts"), enc=enc_hts, dec=dec_hts, suite_dir="e2_pareto", use_150=True))
                        rows_ph.append(_run_pair("Native_DCVC_HTS", vn, tr, dms, "qp_only", b_obj=b_nat_hts, b_cfg=cfg_nat_hts, prior=_prior_path_for("native_hts"), enc=enc_nat_hts, dec=dec_nat_hts, suite_dir="e2_pareto", use_150=True))
            write_csv(OUT_DIR / "e2_pareto_hts.csv", rows_ph)

        if suite in ("ext_sf_vod", "all"):
            # Pre-encoded 1500ms near-live & VOD comparison for PHT-HTS & Native-HTS
            rows_nl: list[dict[str, Any]] = []
            uvg4 = ["Beauty", "ReadySteadyGo", "ShakeNDry", "YachtRide"]
            keep_scen_sf = {"N1_wired_office", "N2_home_wifi", "N3_congested_wifi", "N4_stationary_4g5g", "N5_walking_mobility", "N8_shared_uplink"}
            tr6 = [tr for tr in traces["stratified_test_traces_16"][:8] if tr["scenario"] in keep_scen_sf]
            for vn in uvg4:
                for tr in tr6:
                    rows_nl.append(_run_pair("ATS_PHT_HTS", vn, tr, 1500, "deadline_mpc", b_obj=b_hts, b_cfg=cfg_hts, prior=_prior_path_for("pht_hts"), enc=enc_hts, dec=dec_hts, suite_dir="ext_near_live_1500", use_150=True))
                    rows_nl.append(_run_pair("Native_DCVC_HTS", vn, tr, 1500, "qp_only", b_obj=b_nat_hts, b_cfg=cfg_nat_hts, prior=_prior_path_for("native_hts"), enc=enc_nat_hts, dec=dec_nat_hts, suite_dir="ext_near_live_1500", use_150=True))
            write_csv(OUT_DIR / "ext_near_live_hts.csv", rows_nl)

        enc_hts.close(); dec_hts.close()
        enc_nat_hts.close(); dec_nat_hts.close()


def _run_sf_worker(suite: str, device: str) -> None:
    if suite not in ("ext_sf_vod", "all"):
        return
    _seed(272026)
    cohorts = json.loads(COHORT_MANIFEST.read_bytes())
    traces = json.loads(TRACE_MANIFEST.read_bytes())
    cal = json.loads((CAL_DIR / "frozen_calibration_manifest.json").read_bytes())
    metrics = QualityMetrics(device, perceptual=True, batch_size=24, include_dists=False)
    uvg4 = ["Beauty", "ReadySteadyGo", "ShakeNDry", "YachtRide"]
    vids = {vn: _slice_prepared(read_prepared(Path(next(c["path"] for c in cohorts["streaming_test"] if c["name"] == vn))), 150) for vn in uvg4}
    refs = {vn: cached_ref_yuv(v, f"{vn}_{len(v.pts_us)}f") for vn, v in vids.items()}
    keep_scen_sf = {"N1_wired_office", "N2_home_wifi", "N3_congested_wifi", "N4_stationary_4g5g", "N5_walking_mobility", "N8_shared_uplink"}
    tr12 = [tr for tr in traces["stratified_test_traces_16"][:8] if tr["scenario"] in keep_scen_sf]

    rows: list[dict[str, Any]] = []
    for var, tag_base in [("adaptive", "SF_Adaptive"), ("uniform", "SF_Uniform")]:
        cfg_sf = BackendConfig("sf_adaptok", variant=var, checkpoint=SF_WEIGHTS, device=device)
        b_sf = build_backend(cfg_sf)
        enc_sf = b_sf.create_encoder(); dec_sf = b_sf.create_decoder()
        prior = _prior_path_for(f"sf_{var}")

        # VOD assets for vod_waterfill (150f slice)
        for vn in uvg4:
            asset_dir = OUT_DIR / "ext_vod_assets_150f" / f"{tag_base}_{vn}"
            if not (asset_dir / "asset.json").is_file():
                encode_video(vids[vn], b_sf, asset_dir, qp=None, gop_frames=129, effective={"backend": "sf_adaptok", "variant": var})
            vod_asset, _ = load_vod_asset(asset_dir)
            for tr in tr12:
                if var == "adaptive":
                    for pol, mtag in [("vod_waterfill", "ATS_SF_Adaptive_VOD"), ("full_only", "SF_Full_Only_VOD"), ("atomic_stage", "SF_Atomic_Stage_VOD")]:
                        r = _run_neural_sim(
                            run_dir=OUT_DIR / f"ext_vod/{mtag}/{vn}__{tr['name']}",
                            backend=b_sf, backend_cfg=cfg_sf, prior_path=prior, cal_manifest=cal,
                            video=vids[vn], ref_yuv=refs[vn], trace_rec=tr,
                            mode="vod", policy=pol, delay_ms=2000, metrics=metrics,
                            decoder=dec_sf, vod_asset=vod_asset,
                        )
                        r["method"] = mtag
                        rows.append(r)
                    # Near-live 1500ms & 500ms compute-boundary check
                    for dms, pol, mtag in [(1500, "prefix_only", "ATS_SF_Adaptive_1500"), (1500, "full_only", "SF_Full_Only_1500"), (1500, "atomic_stage", "SF_Atomic_1500")]:
                        r = _run_neural_sim(
                            run_dir=OUT_DIR / f"ext_near_live_1500/{mtag}/{vn}__{tr['name']}",
                            backend=b_sf, backend_cfg=cfg_sf, prior_path=prior, cal_manifest=cal,
                            video=vids[vn], ref_yuv=refs[vn], trace_rec=tr,
                            mode="live", policy=pol, delay_ms=dms, metrics=metrics,
                            encoder=enc_sf, decoder=dec_sf,
                        )
                        r["method"] = mtag
                        rows.append(r)
                else:
                    r = _run_neural_sim(
                        run_dir=OUT_DIR / f"ext_near_live_1500/SF_Uniform_1500/{vn}__{tr['name']}",
                        backend=b_sf, backend_cfg=cfg_sf, prior_path=prior, cal_manifest=cal,
                        video=vids[vn], ref_yuv=refs[vn], trace_rec=tr,
                        mode="live", policy="prefix_only", delay_ms=1500, metrics=metrics,
                        encoder=enc_sf, decoder=dec_sf,
                    )
                    r["method"] = "SF_Uniform_1500"
                    rows.append(r)
        # Single 500ms feasibility check on ReadySteadyGo to quantify compute bound honestly
        r_500 = _run_neural_sim(
            run_dir=OUT_DIR / f"ext_near_live_500/{tag_base}/ReadySteadyGo__{tr12[0]['name']}",
            backend=b_sf, backend_cfg=cfg_sf, prior_path=prior, cal_manifest=cal,
            video=vids["ReadySteadyGo"], ref_yuv=refs["ReadySteadyGo"], trace_rec=tr12[0],
            mode="live", policy="prefix_only", delay_ms=500, metrics=metrics,
            encoder=enc_sf, decoder=dec_sf,
        )
        r_500["method"] = f"{tag_base}_500ms_check"
        rows.append(r_500)
        enc_sf.close(); dec_sf.close(); del b_sf
    write_csv(OUT_DIR / "ext_sf_streaming.csv", rows)


def _run_adaptok_worker(suite: str, device: str) -> None:
    if suite not in ("ext_sf_vod", "all"):
        return
    _seed(272026)
    cohorts = json.loads(COHORT_MANIFEST.read_bytes())
    traces = json.loads(TRACE_MANIFEST.read_bytes())
    cal = json.loads((CAL_DIR / "frozen_calibration_manifest.json").read_bytes())
    metrics = QualityMetrics(device, perceptual=True, batch_size=24, include_dists=False)
    uvg4 = ["Beauty", "ReadySteadyGo", "ShakeNDry", "YachtRide"]
    vids = {vn: _slice_prepared(read_prepared(Path(next(c["path"] for c in cohorts["streaming_test"] if c["name"] == vn))), 150) for vn in uvg4}
    refs = {vn: cached_ref_yuv(v, f"{vn}_{len(v.pts_us)}f") for vn, v in vids.items()}
    keep_scen_sf = {"N1_wired_office", "N2_home_wifi", "N3_congested_wifi", "N4_stationary_4g5g", "N5_walking_mobility", "N8_shared_uplink"}
    tr12 = [tr for tr in traces["stratified_test_traces_16"][:8] if tr["scenario"] in keep_scen_sf]

    cfg_ad = BackendConfig("adaptok_budget", variant="s128", checkpoint=ADAPTOK_WEIGHTS, device=device)
    b_ad = build_backend(cfg_ad)
    enc_ad = b_ad.create_encoder(); dec_ad = b_ad.create_decoder()
    prior = _prior_path_for("adaptok_s128")
    rows: list[dict[str, Any]] = []
    for vn in uvg4:
        for tr in tr12:
            r = _run_neural_sim(
                run_dir=OUT_DIR / f"ext_near_live_1500/OrigAdapTok_S128/{vn}__{tr['name']}",
                backend=b_ad, backend_cfg=cfg_ad, prior_path=prior, cal_manifest=cal,
                video=vids[vn], ref_yuv=refs[vn], trace_rec=tr,
                mode="live", policy="qp_only", delay_ms=1500, metrics=metrics,
                encoder=enc_ad, decoder=dec_ad,
            )
            r["method"] = "OrigAdapTok_S128"
            rows.append(r)
    enc_ad.close(); dec_ad.close()
    write_csv(OUT_DIR / "ext_adaptok_streaming.csv", rows)


def _run_trad_worker(suite: str, device: str) -> None:
    _seed(272026)
    cohorts = json.loads(COHORT_MANIFEST.read_bytes())
    traces = json.loads(TRACE_MANIFEST.read_bytes())
    cal = json.loads((CAL_DIR / "frozen_calibration_manifest.json").read_bytes())
    metrics = QualityMetrics(device, perceptual=True, batch_size=24, include_dists=False)
    all_videos = {v["name"]: read_prepared(Path(v["path"])) for v in cohorts["streaming_test"]}
    videos_150 = {vn: _slice_prepared(v, 150) for vn, v in all_videos.items()}

    if suite in ("e2_400", "all"):
        rows: list[dict[str, Any]] = []
        strat16 = traces["stratified_test_traces_16"]
        strat8 = strat16[:8]
        all_vnames = [v["name"] for v in cohorts["streaming_test"]]
        anchors4 = ["ReadySteadyGo", "mae_lecture", "soapbox", "dance-twirl"]
        raw_pairs = [(vn, tr) for vn in all_vnames for tr in strat8] + [
            (vn, tr) for vn in anchors4 for tr in strat16
        ]
        seen_pairs: set[tuple[str, str]] = set()
        pairs: list[tuple[str, dict[str, Any]]] = []
        for vn, tr in raw_pairs:
            key = (vn, tr["name"])
            if key not in seen_pairs:
                seen_pairs.add(key)
                pairs.append((vn, tr))
        for vn, tr in pairs:
            for kind, mname in [("h264_mae", "H264_MAE_Style"), ("h265_ll", "H265_LL_Dynamic")]:
                r = _run_trad_sim(
                    run_dir=OUT_DIR / f"e2_400/{mname}/{vn}__{tr['name']}__d400",
                    kind=kind, cal_manifest=cal, video=all_videos[vn], trace_rec=tr, delay_ms=400, metrics=metrics,
                )
                r["method"] = mname
                rows.append(r)
        write_csv(OUT_DIR / "e2_400_trad.csv", rows)

    if suite in ("e2_500", "all"):
        rows5: list[dict[str, Any]] = []
        for vn in ("ReadySteadyGo", "ShakeNDry", "mae_lecture", "soapbox"):
            for tr in traces["stratified_test_traces_16"][:8]:
                for kind, mname in [("h264_mae", "H264_MAE_Style"), ("h265_ll", "H265_LL_Dynamic")]:
                    r = _run_trad_sim(
                        run_dir=OUT_DIR / f"e2_500/{mname}/{vn}__{tr['name']}__d500",
                        kind=kind, cal_manifest=cal, video=videos_150[vn], trace_rec=tr, delay_ms=500, metrics=metrics,
                    )
                    r["method"] = mname
                    rows5.append(r)
        write_csv(OUT_DIR / "e2_500_trad.csv", rows5)

    if suite in ("e2_pareto", "all"):
        rowsp: list[dict[str, Any]] = []
        for dms in (100, 200, 400, 500, 800):
            for vn in ("ReadySteadyGo", "mae_lecture", "soapbox"):
                for tr in traces["stratified_test_traces_16"][:8]:
                    for kind, mname in [("h264_mae", "H264_MAE_Style"), ("h265_ll", "H265_LL_Dynamic")]:
                        r = _run_trad_sim(
                            run_dir=OUT_DIR / f"e2_pareto/{mname}/{vn}__{tr['name']}__d{dms}",
                            kind=kind, cal_manifest=cal, video=videos_150[vn], trace_rec=tr, delay_ms=dms, metrics=metrics,
                        )
                        r["method"] = mname
                        rowsp.append(r)
        write_csv(OUT_DIR / "e2_pareto_trad.csv", rowsp)

    if suite in ("e3_adaptation", "all"):
        rows_e3: list[dict[str, Any]] = []
        dumps = [170, 200, 230]
        for vn in ("ReadySteadyGo", "mae_lecture"):
            for tr in traces["diagnostic_traces"]:
                for kind, mname in [("h264_mae", "H264_MAE_Style"), ("h265_ll", "H265_LL_Dynamic")]:
                    r = _run_trad_sim(
                        run_dir=OUT_DIR / f"e3_adaptation/{mname}/{vn}__{tr['name']}__d400",
                        kind=kind, cal_manifest=cal, video=all_videos[vn], trace_rec=tr, delay_ms=400,
                        metrics=metrics, save_series=True, dump_frames=dumps,
                    )
                    r["method"] = mname
                    rows_e3.append(r)
        write_json(OUT_DIR / "e3_adaptation_trad.json", rows_e3)

    if suite in ("e3_group_c", "all"):
        rows_c: list[dict[str, Any]] = []
        keep_scen_c = {"N2_home_wifi", "N4_stationary_4g5g", "N5_walking_mobility", "N6_driving_handover"}
        for rho_key, trecs in cal["group_c_traces"].items():
            sub_trecs = [tr for tr in trecs if tr.get("scenario") in keep_scen_c]
            for vn in ("ReadySteadyGo", "mae_lecture", "soapbox"):
                for tr in sub_trecs:
                    for kind, mname in [("h264_mae", "H264_MAE_Style"), ("h265_ll", "H265_LL_Dynamic")]:
                        r = _run_trad_sim(
                            run_dir=OUT_DIR / f"e3_group_c/{rho_key}/{mname}/{vn}__{tr['name']}__d400",
                            kind=kind, cal_manifest=cal, video=videos_150[vn], trace_rec=tr, delay_ms=400, metrics=metrics,
                        )
                        r["method"] = mname
                        r["rho"] = tr["rho"]
                        rows_c.append(r)
        write_csv(OUT_DIR / "e3_group_c_trad.csv", rows_c)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="all", choices=("e2_400", "e2_500", "e2_pareto", "e3_adaptation", "e3_group_c", "e5_ablation", "e5_prefixes", "e5_bias", "ext_sf_vod", "all"))
    parser.add_argument("--worker", choices=("pht", "sf", "adaptok", "trad"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.worker == "pht":
        _run_pht_worker(args.suite, args.device)
        return 0
    if args.worker == "sf":
        _run_sf_worker(args.suite, args.device)
        return 0
    if args.worker == "adaptok":
        _run_adaptok_worker(args.suite, args.device)
        return 0
    if args.worker == "trad":
        _run_trad_worker(args.suite, args.device)
        return 0

    base_env = os.environ.copy()
    ext_site = os.environ.get("ATS_EXTENSION_DIR", str(Path.home() / "CP-AdapTok/.build/pht-tok/dual/site"))
    pht_env = {**base_env, "ATS_EXTENSION_DIR": ext_site, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'artifacts/env/native'}:{ext_site}:{ROOT}"}
    sf_env = {**base_env, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'artifacts/env/native'}:{ROOT}"}
    ad_env = {**base_env, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'artifacts/env/adaptok'}:{ROOT}"}

    jobs = [("pht", NATIVE_PY, pht_env), ("trad", NATIVE_PY, sf_env)]
    if args.suite in ("ext_sf_vod", "all"):
        jobs.extend([("sf", NATIVE_PY, sf_env), ("adaptok", ADAPTOK_PY, ad_env)])
    for w, py, env in jobs:
        print(f"[Level 1 Suite={args.suite}] Running worker={w} ...", flush=True)
        subprocess.run(
            [py, "-u", "-m", "benchmarks.run_dynamic_streaming_suite", "--suite", args.suite, "--worker", w, "--device", args.device],
            cwd=str(ROOT), env=env, check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

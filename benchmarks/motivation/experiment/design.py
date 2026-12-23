"""Paired 8 Mbps control and independent single-drop schedules."""

import os
import random

from ..config import (
    AFTER_MBPS,
    DEADLINE,
    DROPS,
    FPS,
    FRAME_COUNT,
    METHODS,
    N_CAL,
    ORDER_SEED,
    PHASE_SEED,
    PULSE,
    REPEATS,
    TARGET_BPS,
    VIDEOS,
    capacity,
)
from ..records import digest, hashes, read, require
from ..runtime import frozen, source
from ..transport import network as net
from ..transport.network import NS, RATE


def steps(video, seed, drop):
    if video not in VIDEOS or seed not in range(REPEATS) or drop not in DROPS:
        raise ValueError("invalid paired condition")
    rng = random.Random(PHASE_SEED + 100 * VIDEOS.index(video) + seed)
    start = 2 * NS + seed * 600_000_000 + rng.randrange(600_000_000)
    return [[start, capacity(drop)], [start + PULSE, RATE]]


def blocks():
    order = random.Random(ORDER_SEED)
    jobs = [
        {
            "video": v,
            "drop": d,
            "after_mbps": capacity(d) // 1_000_000,
            "seed": s,
            "steps": steps(v, s, d),
            "order": order.sample(METHODS, len(METHODS)),
        }
        for v in VIDEOS
        for d in DROPS
        for s in range(REPEATS)
    ]
    order.shuffle(jobs)
    return jobs


def nominal_slots(steps, shift=0):
    left, right = (p[0] + shift for p in steps)
    ids = [i for i in range(FRAME_COUNT) if left <= round(i * NS / FPS) < right]
    require(len(ids) == 15, "incomplete outcome window")
    return ids


def check_path(raw, job):
    actual = raw["link"]["effective"]
    require([a[1] for a in actual] == [RATE, capacity(job["drop"]), RATE], "realized path")
    state = raw["link"]["events"]
    require(raw["link"]["erased"] is None and not raw["link"]["overflow"], "unexpected loss")
    require(len(actual) == 3 and len(state) == 2 and actual[0][1] == RATE, "single dip")
    require(all(a[0] < b[0] for a, b in zip(actual, actual[1:])), "collapsed step")
    require(
        [[s[0] - actual[0][0], a[1]] for s, a in zip(state, actual[1:], strict=True)]
        == job["steps"],
        "recorded step schedule",
    )
    require(len(raw["frames"]) == FRAME_COUNT, "capture slots")
    require(
        raw["frames"][0]["kind"] == "I"
        and raw["frames"][0]["target_bps"] == TARGET_BPS
        and raw["frames"][0]["feedback"] == -1
        and not raw["frames"][0]["pacer_B"],
        "fresh session",
    )
    require(
        not raw["resync"] and not any(f.get("partial") for f in raw["frames"]),
        "unexpected partial or resync",
    )
    if raw["method"] == "GRACE":
        ps = [f for f in raw["frames"] if f["kind"] == "P"]
        require(
            ps and all(f["reconstructions"] == 1 for f in ps),
            "GRACE single reconstruction",
        )
        require(ps[-1]["tx_fp16"] == ps[-1]["rx_fp16"], "terminal reference")


def protocol(root):
    q = root / "qualification"
    checked = frozen(q / "plan.json", root)
    proof = read(q / "done.json")
    sources = source()
    require(
        checked["source"] == sources
        and proof["plan"] == digest(q / "plan.json")
        and proof["files"] == hashes(q.glob("*.json.gz")),
        "qualification changed",
    )
    jobs = blocks()
    return dict(
        inputs=digest(root / "inputs.json"),
        source=sources,
        qualification_sha256=digest(q / "done.json"),
        qualification_strict=proof["pass_all"],
        jobs=jobs,
        after_mbps=list(AFTER_MBPS),
        expected_sessions=len(jobs) * len(METHODS),
        x_axis="Window bandwidth (Mbps), 8 unchanged, 4/2/1 followed by recovery to 8.",
        calibration_step="8 to 2 Mbps from 300 to 800 ms, on car-turn only",
        frames=FRAME_COUNT,
        fps=FPS,
        baseline=net.RATE,
        initial=TARGET_BPS,
        deadline_ns=DEADLINE,
        rtt_ns=2 * net.PROP,
        fifo_bytes=net.FIFO,
        mtu=1200,
        ipudp=net.IPUDP,
        header=net.HEADER.size,
        clock="CLOCK_MONOTONIC ns, true c from slot callback. D=c+150 ms.",
        units="bit/s, ns, bytes incl. IPv4/UDP and application headers. FIFO, no added losses, jitter or cross traffic.",
        methods="WebRTC and MAE as in step1. GRACE 11 official checkpoints, mixed FP16/FP32, torch.compile, deterministic eager grid priming, one on-wire reconstruction, real rANS, two processes on one H100.",
        setup="Fresh controller, x264, reference, FIFO and pacer per 10 s session. Same 6.4 Mbps initial target. Serial random order within and across blocks. Encoder feedback has no access to drops.",
        outcome_notes=(
            "Retain all earlier denominators, ACK and prefix byte conditions. "
            "For sensitivity, compare event counts under original packet ingress timestamps, "
            "common reserve and actual decode time. No pooling with older runs."
        ),
        profile=(
            "One 500 ms drop per session. 0% sham has two identical clock marks. "
            "Stratified onsets in [2,8) seconds, width 600 ms, independent phase per video and stratum. "
            "Same onset across methods and depths in a video x stratum pair. "
            "Random(20261223+100*video_index+stratum) for phase, Random(20261225) for ordering. "
            "Keep all blocks including no exposure, low pre-load, late and skipped slots."
        ),
        outcomes=dict(
            mismatch="B_path < S <= B_hold among all encoded P frames",
            window="Count current frame not ready by D among 15 nominal source slots at [scheduled start, scheduled end), including skips. Also audit actual capture window and paired delta vs 0%.",
            skips="All pre-encode skips among 300 source slots. Separately in 15-slot window. Report I/P late separately.",
            uncertainty="10000 paired draws of ten entire sessions within each fixed video, shared across arms and depths, numpy seed 724, sum counts before dividing, percentile CI",
            primary="Sessions with >=1 mismatched encoded P / all 30 sessions per method and depth, including no exposure. Sham at 0%. One event per session. Split into any M late vs all M on time, both divided by 30.",
            conditional="Sum M / sum P with e < actual downward step < u and S <= B_hold. No downward step at 0%. Undefined for zero denominator.",
            demand="Only M: (S - B_path) / S, exact byte fraction per frame, report count, median and Q1/Q3 per method and depth. Also ceil bytes to trim, incl headers. No imputation.",
            feedback="t_ack is the earliest sender ACK of a packet served at least partly during the drop, any frame. Optimistic signal, not detection. First controller sample at or after it, and first target decrease vs preceding sample thereafter. Missing feedback is no actionable response.",
            available="For each M, bytes with send timestamp strictly later than cutoff (actual step as oracle, t_ack, update, decrease). Also log bytes not yet at relay. Necessary condition: cutoff < u and already sent <= B_path. Stricter: retain >=1 whole packet prefix that fits. Neither proves decodability, quality or rescue.",
            sensitivity="Report alternative common reserve event counts, pre-drop on-wire load over 500 ms, per-video counts, window miss delta vs sham and all-P rates. No causal comparison across methods.",
        ),
        reserve=f"Pool all full P decode services over {N_CAL} fresh 32-slot car-turn runs per method following separate warmup. P95 ceil ns. No live checksum in reserve or formal timing.",
        retries="One retry at unchanged settings for technical failure. Keep failed attempts. Do not filter skip, timeout, speed or rate.",
        calibration_repeats=N_CAL,
        feedback="ns,seq,acked_bps,state,score,target_bps,rtt_ns",
        device="single H100, TX 40-43, RX 44-47, pacer 50, relay 52",
        compile=dict(
            cache=os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
            compiler_threads=2,
            env_threads=1,
            cudnn_deterministic=True,
            allow_tf32=False,
        ),
    )

"""One capacity change per session, with one matched, unchanged-link control."""

from pathlib import Path

BUILD = Path("artifacts/sumi_motivation/build").resolve()
VIDEOS = ("ReadySteadyGo", "Beauty", "mae_lecture")
CAL = "car-turn"
METHODS = ("WebRTC", "MAE", "GRACE")
FRAME_COUNT = 300
FPS = 30
PULSE = 500_000_000
REPEATS = 10
N_CAL = 10
DEADLINE = 150_000_000
BASE_BPS = 8_000_000
TARGET_BPS = 6_400_000
DROP_TO_MBPS = {0: 8, 50: 4, 75: 2, 87.5: 1}
DROPS = tuple(DROP_TO_MBPS)
AFTER_MBPS = tuple(DROP_TO_MBPS.values())
PHASE_SEED = 20261223
ORDER_SEED = 20261225
PROTECTED = frozenset(
    {
        "step1",
        "step2",
        "step3",
        "diagnosis-step1",
        "diagnosis-step2",
        "diagnosis-step3",
        "build",
    }
)


def capacity(drop):
    return DROP_TO_MBPS[drop] * 1_000_000


def validate_start(raw):
    frame = raw["frames"][0]
    x264 = frame["x264"]
    if not (
        raw["link"]["effective"][0][1] == BASE_BPS
        and frame["target_bps"] == TARGET_BPS
        and frame["feedback"] == -1
        and frame["pacer_B"] == 0
        and x264["requested_kbps"]
        == x264["maxrate_kbps"]
        == x264["bitrate_kbps"]
        == TARGET_BPS // 1000
    ):
        raise ValueError("initial path / media target / x264 state")
    if len(raw["link"]["effective"]) == 3:
        _, (_, low), (_, restored) = raw["link"]["effective"]
        if (low, restored) != (capacity(raw["drop"]), BASE_BPS):
            raise ValueError("incorrect effective bandwidth")
    elif len(raw["link"]["effective"]) != 1 or raw["drop"]:
        raise ValueError("expected one window or a constant calibration")

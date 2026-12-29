"""Line-for-line port of MAE-NSDI-26 (WebRTC GoogCC + 100 ms Trendline + ProbeController) rate control.

Matches ``third_party/mae/modules/congestion_controller/goog_cc/``
(``trendline_estimator.cc``, ``robust_throughput_estimator.cc``, ``delay_based_bwe.cc``,
``link_capacity_estimator.cc``, ``alr_detector.cc``, ``probe_controller.cc``,
``probe_bitrate_estimator.cc``), ``modules/pacing/{interval_budget,bitrate_prober}.cc``,
and ``modules/remote_bitrate_estimator/aimd_rate_control.cc`` so ``H264_MAE_Style``,
``Native-MAE``, and ``Sumi`` execute the exact same USENIX NSDI '26 MAE rate-control
and probing stack over live Linux Kernel-UDP.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from struct import Struct

MAE_FB_HDR = Struct(">1sBfd")  # b"M", bw_state (u8), aggressive_state (f32), short_bps (f64)
MAE_PROBE_FB_HDR = Struct(">1sBBBId")  # b"Q", probe_id (u8), num_probes (u8), flags (u8: bit0=saturated), probe_bytes (u32), probe_bps (f64)

BW_NORMAL = 0
BW_UNDERUSING = 1
BW_OVERUSING = 2

_RC_HOLD = 0
_RC_INCREASE = 1
_RC_DECREASE = 2


class MaeTrendlineEstimator:
    """MAE-NSDI-26 TrendlineEstimator (100 ms delay-gradient window + aggressive_state)."""

    def __init__(self) -> None:
        self.smoothing_coef = 0.9
        self.threshold_gain = 4.0
        self.max_duration_ms = 100.0
        self.k_up = 0.0087
        self.k_down = 0.039
        self.overusing_time_threshold_ms = 10.0
        self.threshold = 12.5
        self.k_max_adapt_offset_ms = 15.0
        self.k_min_num_deltas = 60
        self.k_delta_counter_max = 1000
        self.k_aggressive_ratio = 0.5
        self.group_length_ms = 5.0

        self.num_of_deltas = 0
        self.first_arrival_time_ms: float | None = None
        self.accumulated_delay = 0.0
        self.smoothed_delay = 0.0
        self.delay_hist: deque[tuple[float, float, float]] = deque()
        self.last_update_ms: float | None = None
        self.prev_trend = 0.0
        self.time_over_using = -1.0
        self.overuse_counter = 0
        self.hypothesis = BW_NORMAL
        self.hypothesis_aggressive = 1.0

        self._last_ts_us: int | None = None
        self._unwrapped_send_ms = 0.0
        self._cur_group: list[float] | None = None
        self._prev_group: tuple[float, float] | None = None

    def _unwrap_send_ms(self, ts_us: int) -> float | None:
        if ts_us == 0:
            return None
        if self._last_ts_us is None:
            self._last_ts_us = ts_us
            self._unwrapped_send_ms = 0.0
            return 0.0
        delta_us = (ts_us - self._last_ts_us) & 0xFFFFFFFF
        if delta_us >= 0x80000000:
            return None
        self._last_ts_us = ts_us
        self._unwrapped_send_ms += delta_us / 1000.0
        return self._unwrapped_send_ms

    def observe_packet(self, ts_us: int, arrival_s: float, *, is_probe: bool = False) -> float | None:
        send_ms = self._unwrap_send_ms(ts_us)
        if send_ms is None:
            return None
        if is_probe:
            # Intentional high-rate BitrateProber clusters are evaluated by ProbeBitrateEstimator;
            # skip updating TrendlineEstimator so a 15 ms probe burst never triggers false overuse.
            self._cur_group = None
            self._prev_group = None
            return send_ms
        arr_ms = arrival_s * 1000.0
        if self._cur_group is None:
            self._cur_group = [send_ms, send_ms, arr_ms]
            return send_ms
        if send_ms - self._cur_group[0] <= self.group_length_ms:
            self._cur_group[1] = max(self._cur_group[1], send_ms)
            self._cur_group[2] = max(self._cur_group[2], arr_ms)
            return send_ms
        completed = (self._cur_group[1], self._cur_group[2])
        self._cur_group = [send_ms, send_ms, arr_ms]
        if self._prev_group is not None:
            send_delta_ms = completed[0] - self._prev_group[0]
            recv_delta_ms = completed[1] - self._prev_group[1]
            if send_delta_ms > 0.0 and recv_delta_ms >= 0.0:
                self.update_trendline(recv_delta_ms, send_delta_ms, completed[1])
        self._prev_group = completed
        return send_ms

    @staticmethod
    def _linear_fit_slope(packets: deque[tuple[float, float, float]]) -> float | None:
        n = len(packets)
        if n < 2:
            return None
        x_avg = sum(p[0] for p in packets) / n
        y_avg = sum(p[1] for p in packets) / n
        num = sum((p[0] - x_avg) * (p[1] - y_avg) for p in packets)
        den = sum((p[0] - x_avg) * (p[0] - x_avg) for p in packets)
        return None if den == 0.0 else num / den

    def update_trendline(self, recv_delta_ms: float, send_delta_ms: float, arrival_time_ms: float) -> None:
        delta_ms = recv_delta_ms - send_delta_ms
        self.num_of_deltas = min(self.num_of_deltas + 1, self.k_delta_counter_max)
        if self.first_arrival_time_ms is None:
            self.first_arrival_time_ms = arrival_time_ms
        self.accumulated_delay += delta_ms
        self.smoothed_delay = (
            self.smoothing_coef * self.smoothed_delay
            + (1.0 - self.smoothing_coef) * self.accumulated_delay
        )
        rel_arr = arrival_time_ms - self.first_arrival_time_ms
        self.delay_hist.append((rel_arr, self.smoothed_delay, self.accumulated_delay))

        dofit = False
        while len(self.delay_hist) > 2 and (self.delay_hist[-1][0] - self.delay_hist[0][0]) > self.max_duration_ms:
            dofit = True
            self.delay_hist.popleft()

        trend = self.prev_trend
        if dofit:
            slope = self._linear_fit_slope(self.delay_hist)
            if slope is not None:
                trend = slope
        self._detect(trend, send_delta_ms, arrival_time_ms)

    def _detect(self, trend: float, ts_delta: float, now_ms: float) -> None:
        if self.num_of_deltas < 2:
            self.hypothesis = BW_NORMAL
            self.hypothesis_aggressive = 1.0
            return
        modified_trend = min(self.num_of_deltas, self.k_min_num_deltas) * trend * self.threshold_gain
        if modified_trend > self.threshold:
            if self.time_over_using == -1.0:
                self.time_over_using = ts_delta / 2.0
            else:
                self.time_over_using += ts_delta
            self.overuse_counter += 1
            if (
                self.time_over_using > self.overusing_time_threshold_ms
                and self.overuse_counter > 1
                and trend >= self.prev_trend
            ):
                self.time_over_using = 0.0
                self.overuse_counter = 0
                self.hypothesis = BW_OVERUSING
        elif modified_trend < -self.threshold:
            self.time_over_using = -1.0
            self.overuse_counter = 0
            self.hypothesis = BW_UNDERUSING
        else:
            self.time_over_using = -1.0
            self.overuse_counter = 0
            self.hypothesis = BW_NORMAL

        agg_thresh = self.threshold * self.k_aggressive_ratio
        if modified_trend > agg_thresh > 0.0:
            self.hypothesis_aggressive = modified_trend / agg_thresh
        else:
            self.hypothesis_aggressive = 1.0

        self.prev_trend = trend
        self._update_threshold(modified_trend, now_ms)

    def _update_threshold(self, modified_trend: float, now_ms: float) -> None:
        if self.last_update_ms is None:
            self.last_update_ms = now_ms
        if abs(modified_trend) > self.threshold + self.k_max_adapt_offset_ms:
            self.last_update_ms = now_ms
            return
        k = self.k_down if abs(modified_trend) < self.threshold else self.k_up
        time_delta_ms = max(0.0, min(now_ms - self.last_update_ms, 100.0))
        self.threshold += k * (abs(modified_trend) - self.threshold) * time_delta_ms
        self.threshold = max(6.0, min(600.0, self.threshold))
        self.last_update_ms = now_ms


class MaeShortWindowBitrateEstimator:
    """WebRTC/MAE RobustThroughputEstimator (10-20 packet window)."""

    def __init__(
        self,
        window_packets: int = 10,
        max_window_packets: int = 20,
        required_packets: int = 10,
        min_window_duration_s: float = 0.750,
        max_window_duration_s: float = 5.0,
    ) -> None:
        self.window_packets = window_packets
        self.max_window_packets = max_window_packets
        self.required_packets = required_packets
        self.min_window_duration_s = min_window_duration_s
        self.max_window_duration_s = max_window_duration_s
        self._window: deque[tuple[float, float, int]] = deque()
        self._latest_discarded_send_s = float("-inf")

    def _first_packet_outside_window(self) -> bool:
        if not self._window:
            return False
        if len(self._window) > self.max_window_packets:
            return True
        dur = self._window[-1][1] - self._window[0][1]
        if dur > self.max_window_duration_s:
            return True
        return len(self._window) > self.window_packets and dur > self.min_window_duration_s

    def observe(self, recv_s: float, wire_bytes: int, send_s: float | None = None) -> None:
        s_t = recv_s if send_s is None else send_s
        self._window.append((s_t, recv_s, wire_bytes))
        i = len(self._window) - 1
        while i > 0 and self._window[i][1] < self._window[i - 1][1]:
            self._window[i], self._window[i - 1] = self._window[i - 1], self._window[i]
            i -= 1
        if (self._window[-1][1] - recv_s) > 1.0:
            self._window.clear()
            self._latest_discarded_send_s = float("-inf")
            return
        while self._first_packet_outside_window():
            self._latest_discarded_send_s = max(self._latest_discarded_send_s, self._window[0][0])
            self._window.popleft()

    def bitrate_bps(self) -> float | None:
        if len(self._window) < self.required_packets:
            return None
        largest_gap = 0.0
        second_gap = 0.0
        for i in range(1, len(self._window)):
            gap = self._window[i][1] - self._window[i - 1][1]
            if gap > largest_gap:
                second_gap = largest_gap
                largest_gap = gap
            elif gap > second_gap:
                second_gap = gap

        first_recv_t = float("inf")
        last_recv_t = float("-inf")
        first_recv_b = 0
        recv_b = 0
        first_send_t = float("inf")
        last_send_t = float("-inf")
        last_send_b = 0
        send_b = 0
        num_sent = 0
        for s_t, r_t, b in self._window:
            if r_t < first_recv_t:
                first_recv_t = r_t
                first_recv_b = b
            last_recv_t = max(last_recv_t, r_t)
            recv_b += b
            if s_t < self._latest_discarded_send_s:
                continue
            if s_t > last_send_t:
                last_send_t = s_t
                last_send_b = b
            first_send_t = min(first_send_t, s_t)
            send_b += b
            num_sent += 1

        recv_b -= first_recv_b
        send_b -= last_send_b
        recv_dur = max(0.001, (last_recv_t - first_recv_t) - largest_gap + second_gap)
        recv_bps = (recv_b * 8.0) / recv_dur
        if num_sent < self.required_packets:
            return recv_bps
        send_dur = max(0.001, last_send_t - first_send_t)
        send_bps = (send_b * 8.0) / send_dur
        return min(send_bps, recv_bps)


class MaeAimdRateController:
    """WebRTC/MAE AimdRateControl + LinkCapacityEstimator + SendSideBWE loss cut."""

    def __init__(self, initial_bps: float, min_bps: float = 150_000.0, max_bps: float = 20_000_000.0) -> None:
        self.min_bps = min_bps
        self.max_bps = max_bps
        self.target_bps = max(min_bps, min(max_bps, initial_bps))
        self.latest_estimated_throughput = self.target_bps
        self.state = _RC_HOLD
        self.link_cap_kbps: float | None = None
        self.link_cap_dev_kbps = 0.4
        self.time_last_change: float | None = None
        self.last_loss_cut_t = -10.0
        self.overuse_events = 0

    def _link_cap_std_kbps(self) -> float:
        assert self.link_cap_kbps is not None
        return math.sqrt(max(0.0, self.link_cap_dev_kbps * self.link_cap_kbps))

    def _link_cap_upper_bps(self) -> float:
        if self.link_cap_kbps is None:
            return float("inf")
        return (self.link_cap_kbps + 3.0 * self._link_cap_std_kbps()) * 1000.0

    def _link_cap_lower_bps(self) -> float:
        if self.link_cap_kbps is None:
            return 0.0
        return max(0.0, self.link_cap_kbps - 3.0 * self._link_cap_std_kbps()) * 1000.0

    def _on_overuse_link_cap(self, acked_bps: float) -> None:
        sample_kbps = acked_bps / 1000.0
        alpha = 0.05
        if self.link_cap_kbps is None:
            self.link_cap_kbps = sample_kbps
        else:
            self.link_cap_kbps = (1.0 - alpha) * self.link_cap_kbps + alpha * sample_kbps
        norm = max(self.link_cap_kbps, 1.0)
        err = self.link_cap_kbps - sample_kbps
        self.link_cap_dev_kbps = (1.0 - alpha) * self.link_cap_dev_kbps + alpha * (err * err) / norm
        self.link_cap_dev_kbps = max(0.4, min(2.5, self.link_cap_dev_kbps))

    def _near_max_increase_bps_per_s(self, rtt_s: float) -> float:
        frame_bits = self.target_bps / 30.0
        pkts_per_frame = max(1.0, float(math.ceil(frame_bits / (1200.0 * 8.0))))
        avg_pkt_bits = frame_bits / pkts_per_frame
        response_s = 2.0 * (rtt_s + 0.100)
        return max(4_000.0, avg_pkt_bits / response_s)

    def _time_to_reduce_further(self, now: float, acked_bps: float, rtt_s: float) -> bool:
        interval = max(0.010, min(0.200, rtt_s))
        if self.time_last_change is None or (now - self.time_last_change) >= interval:
            return True
        return acked_bps < 0.5 * self.target_bps

    def update(
        self,
        now: float,
        bw_state: int,
        acked_bps: float | None,
        loss_ratio: float,
        rtt_s: float = 0.05,
    ) -> float:
        has_acked = acked_bps is not None and acked_bps > 0.0
        if has_acked:
            assert acked_bps is not None
            self.latest_estimated_throughput = acked_bps
        est_tput = acked_bps if has_acked else self.latest_estimated_throughput

        if bw_state == BW_OVERUSING:
            if has_acked and self._time_to_reduce_further(now, est_tput, rtt_s):
                decreased = max(0.0, 0.85 * est_tput - 5_000.0)
                if decreased > self.target_bps and self.link_cap_kbps is not None:
                    decreased = 0.85 * self.link_cap_kbps * 1000.0
                if decreased < self.target_bps:
                    self.target_bps = max(self.min_bps, decreased)
                    self.overuse_events += 1
                if est_tput < self._link_cap_lower_bps():
                    self.link_cap_kbps = None
                self._on_overuse_link_cap(est_tput)
                self.state = _RC_HOLD
                self.time_last_change = now
            elif not has_acked and self._time_to_reduce_further(now, 0.5 * self.target_bps - 1.0, rtt_s):
                self.target_bps = max(self.min_bps, 0.5 * self.target_bps)
                self.overuse_events += 1
                self.state = _RC_HOLD
                self.time_last_change = now
        else:
            if bw_state == BW_NORMAL:
                if self.state == _RC_HOLD:
                    self.time_last_change = now
                    self.state = _RC_INCREASE
            elif bw_state == BW_UNDERUSING:
                self.state = _RC_HOLD

            if self.state == _RC_INCREASE:
                if est_tput > self._link_cap_upper_bps():
                    self.link_cap_kbps = None
                increase_limit = 1.5 * est_tput + 10_000.0
                if self.target_bps < increase_limit:
                    dt = 0.03 if self.time_last_change is None else max(0.0, min(1.0, now - self.time_last_change))
                    if self.link_cap_kbps is not None:
                        increased = self.target_bps + self._near_max_increase_bps_per_s(rtt_s) * dt
                    else:
                        alpha = 1.08**dt
                        increased = self.target_bps + max(self.target_bps * (alpha - 1.0), 1_000.0)
                    self.target_bps = min(self.max_bps, min(increased, increase_limit))
                self.time_last_change = now

        if loss_ratio > 0.10 and (now - self.last_loss_cut_t >= 0.35):
            cut = self.target_bps * (1.0 - 0.5 * min(0.8, loss_ratio))
            if has_acked:
                cut = min(cut, max(self.min_bps, 0.90 * est_tput))
            self.target_bps = max(self.min_bps, cut)
            self.last_loss_cut_t = now
        return self.target_bps

    def set_estimate(self, bitrate_bps: float, now: float) -> float:
        """Apply a WebRTC ProbeBitrateEstimator result (AimdRateControl::SetEstimate)."""
        prev = self.target_bps
        self.target_bps = max(self.min_bps, min(self.max_bps, float(bitrate_bps)))
        self.time_last_change = now
        if self.target_bps > self._link_cap_upper_bps():
            self.link_cap_kbps = None
        if self.target_bps >= prev and self.state == _RC_HOLD:
            self.state = _RC_INCREASE
        return self.target_bps


class MaeAlrDetector:
    """WebRTC AlrDetector + IntervalBudget (alr_detector.cc + interval_budget.cc)."""

    def __init__(
        self,
        bandwidth_usage_ratio: float = 0.65,
        start_budget_level_ratio: float = 0.80,
        stop_budget_level_ratio: float = 0.50,
        window_s: float = 0.500,
    ) -> None:
        self.bandwidth_usage_ratio = bandwidth_usage_ratio
        self.start_budget_level_ratio = start_budget_level_ratio
        self.stop_budget_level_ratio = stop_budget_level_ratio
        self.window_s = window_s
        self._target_rate_Bps = 0.0
        self._max_bytes = 0.0
        self._bytes_remaining = 0.0
        self._last_send_s: float | None = None
        self.alr_start_s: float | None = None

    def set_estimated_bitrate(self, bitrate_bps: float) -> None:
        self._target_rate_Bps = max(0.0, float(bitrate_bps)) * self.bandwidth_usage_ratio / 8.0
        self._max_bytes = self.window_s * self._target_rate_Bps
        self._bytes_remaining = max(-self._max_bytes, min(self._max_bytes, self._bytes_remaining))

    def on_bytes_sent(self, bytes_sent: int, now_s: float) -> None:
        if self._last_send_s is None:
            self._last_send_s = now_s
            return
        dt = max(0.0, now_s - self._last_send_s)
        self._last_send_s = now_s
        if self._max_bytes <= 0.0:
            return
        self._bytes_remaining = max(-self._max_bytes, self._bytes_remaining - float(bytes_sent))
        self._bytes_remaining = min(self._max_bytes, self._bytes_remaining + self._target_rate_Bps * dt)
        ratio = self._bytes_remaining / self._max_bytes
        if ratio > self.start_budget_level_ratio and self.alr_start_s is None:
            self.alr_start_s = now_s
        elif ratio < self.stop_budget_level_ratio and self.alr_start_s is not None:
            self.alr_start_s = None


@dataclass(slots=True)
class MaeProbeCluster:
    cluster_id: int
    target_bps: float
    min_probes: int
    min_bytes: int
    created_at: float
    started_at: float | None = None
    sent_bytes: int = 0
    sent_probes: int = 0


class MaeProbeBitrateEstimator:
    """WebRTC ProbeBitrateEstimator (probe_bitrate_estimator.cc)."""

    MAX_VALID_RATIO = 2.0
    MIN_RATIO_UNSATURATED = 0.90
    TARGET_UTILIZATION = 0.95
    MAX_CLUSTER_HISTORY_S = 1.0
    MAX_PROBE_INTERVAL_S = 1.0

    def __init__(self) -> None:
        # cluster_id -> [first_send, last_send, size_last_send, first_recv, last_recv, size_first_recv, size_total, num_probes]
        self._clusters: dict[int, list[float]] = {}
        self._latest: tuple[int, int, bool, int, float] | None = None
        self._latest_repeats = 0

    def _erase_old(self, recv_s: float) -> None:
        stale = [cid for cid, st in self._clusters.items() if st[4] + self.MAX_CLUSTER_HISTORY_S < recv_s]
        for cid in stale:
            del self._clusters[cid]

    def handle_probe(self, cluster_id: int, send_s: float, recv_s: float, wire_bytes: int) -> float | None:
        if cluster_id <= 0 or wire_bytes <= 0:
            return None
        self._erase_old(recv_s)
        st = self._clusters.get(cluster_id)
        if st is None:
            st = [send_s, send_s, float(wire_bytes), recv_s, recv_s, float(wire_bytes), float(wire_bytes), 1.0]
            self._clusters[cluster_id] = st
            return None
        st[0] = min(st[0], send_s)
        if send_s > st[1]:
            st[1] = send_s
            st[2] = float(wire_bytes)
        if recv_s < st[3]:
            st[3] = recv_s
            st[5] = float(wire_bytes)
        st[4] = max(st[4], recv_s)
        st[6] += float(wire_bytes)
        st[7] += 1.0

        num_probes = int(st[7])
        if num_probes < 4:
            return None
        send_interval = st[1] - st[0]
        recv_interval = st[4] - st[3]
        if (
            send_interval <= 0.002
            or send_interval > self.MAX_PROBE_INTERVAL_S
            or recv_interval <= 0.002
            or recv_interval > self.MAX_PROBE_INTERVAL_S
        ):
            return None
        send_size = st[6] - st[2]
        recv_size = st[6] - st[5]
        if send_size <= 0.0 or recv_size <= 0.0:
            return None
        send_rate = (send_size * 8.0) / send_interval
        recv_rate = (recv_size * 8.0) / recv_interval
        if send_rate <= 0.0 or (recv_rate / send_rate) > self.MAX_VALID_RATIO:
            return None
        saturated = recv_rate < self.MIN_RATIO_UNSATURATED * send_rate
        res = self.TARGET_UTILIZATION * recv_rate if saturated else min(send_rate, recv_rate)
        self._latest = (cluster_id, num_probes, saturated, int(st[6]), res)
        self._latest_repeats = 2
        return res

    def fetch_latest(self) -> tuple[int, int, bool, int, float] | None:
        if self._latest is None or self._latest_repeats <= 0:
            self._latest = None
            return None
        out = self._latest
        self._latest_repeats -= 1
        if self._latest_repeats <= 0:
            self._latest = None
        return out


class MaeBitrateProber:
    """WebRTC BitrateProber (modules/pacing/bitrate_prober.cc)."""

    MIN_RECEIVED_PROBES_RATIO = 0.80
    MIN_RECEIVED_BYTES_RATIO = 0.80
    CLUSTER_TIMEOUT_S = 5.0
    MAX_PENDING = 5
    MAX_PROBE_DELAY_S = 0.015
    AUTO_ACTIVATE_WAIT_S = 0.050

    def __init__(self) -> None:
        self._clusters: deque[MaeProbeCluster] = deque()
        self._active = False
        self._next_probe_s = float("inf")
        # cluster_id -> (min_probes, min_bytes, target_bps, finish_s)
        self._recent: dict[int, tuple[int, int, float, float]] = {}
        self._consumed: set[int] = set()

    def create_cluster(self, cluster: MaeProbeCluster) -> None:
        while self._clusters and (
            cluster.created_at - self._clusters[0].created_at > self.CLUSTER_TIMEOUT_S
            or len(self._clusters) >= self.MAX_PENDING
        ):
            self._clusters.popleft()
        self._consumed.discard(cluster.cluster_id)
        self._clusters.append(cluster)

    def on_incoming_packet(self, packet_bytes: int, now: float) -> None:
        if not self._clusters or self._active:
            return
        if packet_bytes >= 200:
            self._active = True
            self._next_probe_s = now

    def current_cluster(self, now: float) -> MaeProbeCluster | None:
        if not self._clusters:
            self._active = False
            return None
        front = self._clusters[0]
        if not self._active:
            if now - front.created_at >= self.AUTO_ACTIVATE_WAIT_S:
                self._active = True
                self._next_probe_s = now
            else:
                return None
        if math.isfinite(self._next_probe_s) and (now - self._next_probe_s) > self.MAX_PROBE_DELAY_S:
            # Stalled cluster (e.g., long CPU/encode pause): discard cleanly like BitrateProber
            self._clusters.popleft()
            self._active = bool(self._clusters)
            self._next_probe_s = now if self._active else float("inf")
            if not self._clusters:
                return None
            front = self._clusters[0]
        return front

    def is_probing(self, now: float) -> bool:
        return self.current_cluster(now) is not None

    def next_probe_time(self, now: float) -> float:
        if not self.is_probing(now):
            return float("inf")
        return self._next_probe_s

    def pending_credit_bytes(self, now: float) -> int:
        """Bytes needed by the front pending/active probe cluster (for Suffix-as-a-Probe)."""
        if not self._clusters:
            return 0
        front = self._clusters[0]
        if now - front.created_at > self.CLUSTER_TIMEOUT_S:
            return 0
        rem = max(0, front.min_bytes - front.sent_bytes)
        if rem <= 0 and front.sent_probes < front.min_probes:
            rem = (front.min_probes - front.sent_probes) * 600
        return rem

    def recommended_pad_bytes(self, max_chunk_bytes: int = 1140) -> int:
        if not self._clusters:
            return 0
        front = self._clusters[0]
        rem_probes = max(1, front.min_probes - front.sent_probes)
        rem_bytes = max(0, front.min_bytes - front.sent_bytes)
        per_pkt = math.ceil(rem_bytes / rem_probes) if rem_bytes > 0 else 400
        return max(250, min(max_chunk_bytes, per_pkt))

    def probe_sent(self, now: float, wire_bytes: int) -> None:
        if not self._clusters or wire_bytes <= 0:
            return
        front = self._clusters[0]
        if front.started_at is None:
            front.started_at = now
        front.sent_bytes += int(wire_bytes)
        front.sent_probes += 1
        delta_s = (front.sent_bytes * 8.0) / max(1.0, front.target_bps)
        self._next_probe_s = front.started_at + delta_s
        if front.sent_bytes >= front.min_bytes and front.sent_probes >= front.min_probes:
            self._recent[front.cluster_id] = (front.min_probes, front.min_bytes, front.target_bps, now)
            self._clusters.popleft()
            self._active = False
            self._next_probe_s = float("inf")

    def validate_feedback(
        self, cluster_id: int, num_probes: int, probe_bytes: int, probe_bps: float, now: float
    ) -> float | None:
        if cluster_id <= 0 or cluster_id in self._consumed or probe_bps <= 0.0:
            return None
        # Purge stale completed cluster records (> 1.5 s old)
        stale = [cid for cid, rec in self._recent.items() if now - rec[3] > 1.5]
        for cid in stale:
            del self._recent[cid]
        spec = self._recent.get(cluster_id)
        if spec is None and self._clusters and self._clusters[0].cluster_id == cluster_id:
            c = self._clusters[0]
            spec = (c.min_probes, c.min_bytes, c.target_bps, now)
        if spec is None:
            return None
        min_probes, min_bytes, _target_bps, _ts = spec
        req_probes = max(4, math.ceil(min_probes * self.MIN_RECEIVED_PROBES_RATIO))
        req_bytes = int(min_bytes * self.MIN_RECEIVED_BYTES_RATIO)
        if num_probes < req_probes or probe_bytes < req_bytes:
            return None
        self._consumed.add(cluster_id)
        return float(probe_bps)


class MaeProbeController:
    """WebRTC ProbeController (probe_controller.cc) with Rapid Recovery + ALR/near-max probing."""

    _STATE_COMPLETE = 0
    _STATE_WAITING = 1

    def __init__(
        self,
        initial_bps: float,
        *,
        min_bps: float = 150_000.0,
        max_bps: float = 5_500_000.0,
        alr_probing_interval_s: float = 2.5,
        recovery_probe_interval_s: float = 1.5,
        alr_probe_scale: float = 1.75,
        further_exponential_probe_scale: float = 1.75,
        further_probe_threshold: float = 0.7,
        min_probe_packets: int = 5,
        min_probe_duration_s: float = 0.018,
    ) -> None:
        self.min_bps = min_bps
        self.max_bps = max(max_bps, 1.15 * initial_bps)
        self.alr_probing_interval_s = alr_probing_interval_s
        self.recovery_probe_interval_s = recovery_probe_interval_s
        self.alr_probe_scale = alr_probe_scale
        self.further_exponential_probe_scale = further_exponential_probe_scale
        self.further_probe_threshold = further_probe_threshold
        self.min_probe_packets = min_probe_packets
        self.min_probe_duration_s = min_probe_duration_s

        self._state = self._STATE_COMPLETE
        self._start_bps = max(min_bps, min(self.max_bps, initial_bps))
        self.estimated_bitrate = self._start_bps
        self._min_bitrate_to_probe_further = float("inf")
        self._last_probe_target_bps = 0.0
        self._consecutive_saturated_probes = 0
        self._chain_depth = 0
        self._time_last_probing_initiated = -10.0
        self._time_of_last_large_drop = -10.0
        self._bitrate_before_last_large_drop = 0.0
        self._last_drop_probe_time = -10.0
        self._alr_start_s: float | None = None
        self._alr_end_s: float | None = None
        self._next_cluster_id = 1
        self.clusters_created = 0

    def _alloc_cluster_id(self) -> int:
        cid = self._next_cluster_id
        self._next_cluster_id = 1 if cid >= 63 else cid + 1
        return cid

    def set_alr_state(self, alr_start_s: float | None, now: float) -> None:
        if self._alr_start_s is not None and alr_start_s is None:
            self._alr_end_s = now
        self._alr_start_s = alr_start_s

    def on_probe_ignored(self) -> None:
        """Complete waiting state cleanly when an unsaturated probe did not exceed current estimate."""
        if self._state == self._STATE_WAITING:
            self._state = self._STATE_COMPLETE
            self._min_bitrate_to_probe_further = float("inf")
            self._chain_depth = 0

    def set_estimated_bitrate(
        self,
        bitrate_bps: float,
        now: float,
        *,
        is_probe_result: bool = False,
        delay_increased: bool = False,
        loss_limited: bool = False,
        allow_chain: bool = True,
    ) -> list[MaeProbeCluster]:
        # Track pre-drop peak bitrate (kBitrateDropThreshold = 0.66, kBitrateDropTimeout = 5.0 s)
        if bitrate_bps < 0.66 * self.estimated_bitrate:
            if (now - self._time_of_last_large_drop) > 5.0:
                self._bitrate_before_last_large_drop = self.estimated_bitrate
            else:
                self._bitrate_before_last_large_drop = max(
                    self._bitrate_before_last_large_drop, self.estimated_bitrate
                )
            self._time_of_last_large_drop = now
            self._consecutive_saturated_probes = 0
        elif bitrate_bps >= 0.85 * self._bitrate_before_last_large_drop:
            self._bitrate_before_last_large_drop = 0.0
        self.estimated_bitrate = max(self.min_bps, min(self.max_bps, bitrate_bps))

        if is_probe_result:
            if self._last_probe_target_bps > 0.0 and self.estimated_bitrate < 0.75 * self._last_probe_target_bps:
                # Probe hit bottleneck saturation: back off periodic probing to avoid shallow-queue churn
                self._consecutive_saturated_probes = min(4, self._consecutive_saturated_probes + 1)
            else:
                self._consecutive_saturated_probes = 0

        if self._state == self._STATE_WAITING and is_probe_result:
            if (
                allow_chain
                and self._chain_depth < 2
                and not delay_increased
                and not loss_limited
                and self.estimated_bitrate > self._min_bitrate_to_probe_further
                and self.estimated_bitrate < 0.78 * self.max_bps
            ):
                self._chain_depth += 1
                return self._initiate_probing(
                    now,
                    [self.further_exponential_probe_scale * self.estimated_bitrate],
                    probe_further=True,
                )
            self._state = self._STATE_COMPLETE
            self._min_bitrate_to_probe_further = float("inf")
            self._chain_depth = 0
        return []

    def request_probe(
        self,
        now: float,
        *,
        delay_increased: bool = False,
        loss_limited: bool = False,
        loss_scale: float | None = None,
    ) -> list[MaeProbeCluster]:
        """Rapid recovery probe upon clearing overuse (probe_controller.cc RequestProbe)."""
        if self._state != self._STATE_COMPLETE or delay_increased or loss_limited:
            return []
        if self._bitrate_before_last_large_drop <= 0.0:
            return []
        if (now - self._time_of_last_large_drop) >= 5.0:
            return []
        cooldown = 2.5 if loss_scale is not None else 1.5
        if (now - self._last_drop_probe_time) < cooldown:
            return []
        step_cap = loss_scale if loss_scale is not None else 2.0
        # Bound single-step probe burst so a still-congested 60-80 ms buffer never overflows;
        # on clean links further_exponential_probe_scale chains up to 2 steps immediately.
        suggested = min(0.85 * self._bitrate_before_last_large_drop, step_cap * self.estimated_bitrate)
        if (1.0 - 0.05) * suggested > self.estimated_bitrate:
            self._last_drop_probe_time = now
            self._chain_depth = 0
            return self._initiate_probing(now, [suggested], probe_further=(loss_scale is None))
        return []

    def process(
        self,
        now: float,
        *,
        has_link_cap: bool,
        last_overuse_at: float,
        delay_increased: bool = False,
        loss_limited: bool = False,
        loss_scale: float | None = None,
    ) -> list[MaeProbeCluster]:
        if self._state == self._STATE_WAITING and (now - self._time_last_probing_initiated) > 1.0:
            self._state = self._STATE_COMPLETE
            self._min_bitrate_to_probe_further = float("inf")
            self._chain_depth = 0
        if self.estimated_bitrate <= 0.0 or self._state != self._STATE_COMPLETE:
            return []
        if delay_increased or loss_limited or self.estimated_bitrate >= 0.80 * self.max_bps:
            return []
        scale = self.alr_probe_scale if loss_scale is None else min(self.alr_probe_scale, loss_scale)
        loss_interval_mult = 2.0 if loss_scale is not None else 1.0
        backoff = (1.0 + float(self._consecutive_saturated_probes)) * loss_interval_mult
        # 1. Periodic ALR probing (only when BWE is actually depressed below start rate or link-capped)
        if self._alr_start_s is not None and (has_link_cap or self.estimated_bitrate < 0.75 * self._start_bps):
            next_alr = (
                max(self._alr_start_s, self._time_last_probing_initiated)
                + self.alr_probing_interval_s * backoff
            )
            if now >= next_alr and (now - last_overuse_at) >= 0.50:
                self._chain_depth = 0
                return self._initiate_probing(
                    now, [self.estimated_bitrate * scale], probe_further=(loss_scale is None)
                )
        # 2. Periodic near-max recovery probing when AIMD link_cap_kbps traps rate in additive crawl
        if (
            has_link_cap
            and (now - last_overuse_at) >= 0.55
            and (now - self._time_last_probing_initiated) >= self.recovery_probe_interval_s * backoff
        ):
            self._chain_depth = 0
            return self._initiate_probing(
                now, [self.estimated_bitrate * scale], probe_further=(loss_scale is None)
            )
        return []

    def _initiate_probing(
        self, now: float, bitrates_bps: list[float], *, probe_further: bool
    ) -> list[MaeProbeCluster]:
        clusters: list[MaeProbeCluster] = []
        last_rate = 0.0
        for rate in bitrates_bps:
            if rate <= 0.0:
                continue
            clamped = min(rate, self.max_bps)
            if rate >= self.max_bps:
                probe_further = False
            min_bytes = max(1_200, int(clamped * self.min_probe_duration_s / 8.0))
            clusters.append(
                MaeProbeCluster(
                    cluster_id=self._alloc_cluster_id(),
                    target_bps=clamped,
                    min_probes=self.min_probe_packets,
                    min_bytes=min_bytes,
                    created_at=now,
                )
            )
            self.clusters_created += 1
            last_rate = clamped
        if not clusters:
            return []
        self._time_last_probing_initiated = now
        self._last_probe_target_bps = last_rate
        if probe_further and last_rate < 0.85 * self.max_bps:
            self._state = self._STATE_WAITING
            self._min_bitrate_to_probe_further = last_rate * self.further_probe_threshold
        else:
            self._state = self._STATE_COMPLETE
            self._min_bitrate_to_probe_further = float("inf")
        return clusters

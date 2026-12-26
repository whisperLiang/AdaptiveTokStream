"""Line-for-line port of MAE-NSDI-26 (WebRTC GoogCC + 100 ms Trendline) rate control.

Matches ``third_party/mae/modules/congestion_controller/goog_cc/``
(``trendline_estimator.cc``, ``robust_throughput_estimator.cc``, ``delay_based_bwe.cc``,
``link_capacity_estimator.cc``) and ``modules/remote_bitrate_estimator/aimd_rate_control.cc``
so monolithic neural baselines (``Native-MAE``) can run the authentic USENIX NSDI '26 MAE
rate-control stack over live Linux Kernel-UDP without depending on benchmark modules.
"""

from __future__ import annotations

import math
from collections import deque
from struct import Struct

MAE_FB_HDR = Struct(">1sBfd")  # b"M", bw_state (u8), aggressive_state (f32), short_bps (f64)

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

    def observe_packet(self, ts_us: int, arrival_s: float) -> float | None:
        send_ms = self._unwrap_send_ms(ts_us)
        if send_ms is None:
            return None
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

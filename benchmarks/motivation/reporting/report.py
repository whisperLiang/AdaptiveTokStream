"""Read only verified 8/4/2/1 Mbps sweep data, never substitute a prior result."""

import sys
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from statistics import median

from ..config import AFTER_MBPS, BASE_BPS, DROP_TO_MBPS, METHODS, TARGET_BPS, VIDEOS
from ..records import EVENT_TABLE, FRAME_TABLE, digest, hashes, read, require, rows, table, write
from .details import details


def key(row):
    rate = int(row["after_mbps"])
    require(
        int(row["initial_mbps"]) == 8 and DROP_TO_MBPS[float(row["drop_pct"])] == rate,
        "bandwidth mismatch",
    )
    return rate, row["method"]


def index(records):
    out = {key(r): r for r in records}
    require(
        len(records) == len(out) == 12 and set(out) == set(product(AFTER_MBPS, METHODS)),
        "incomplete bandwidth table",
    )
    return out


def ratio(a, b, digits=1):
    n, d = int(a), int(b)
    return f"{100 * n / d:.{digits}f}% ({n}/{d})" if d else "—"


def pct(x, digits=1):
    return f"{float(x):.{digits}f}%" if x != "" else "—"


def quartiles(r):
    if not r["rho_pct_median"]:
        return "—"
    if int(r["M"]) == 1:
        return pct(r["rho_pct_median"]) + "（单帧）"
    q1, q2, q3 = (float(r["rho_pct_" + v]) for v in ("q1", "median", "q3"))
    return f"{q2:.1f}% [{q1:.1f}, {q3:.1f}]"


def summary(root):
    checked = read(root / "verified.json")
    cfg = read(root / "rtc/manifest.json")
    require(
        checked["plan"] == digest(root / "rtc/manifest.json")
        and cfg["baseline"] == BASE_BPS
        and cfg["initial"] == TARGET_BPS
        and cfg["after_mbps"] == list(AFTER_MBPS)
        and checked["sessions"] == cfg["expected_sessions"] == 360
        and checked["paired_blocks"] == 120
        and checked["total_slots"] == 108000,
        "measurement profile",
    )
    require(
        all(digest(p) == h for p, h in checked["tables"].items()),
        "changed derived tables",
    )
    a = index(rows(root / EVENT_TABLE))
    frame = index(rows(root / FRAME_TABLE))
    clock = index(rows(root / "capture-sensitivity.csv"))
    bounds = index(rows(root / "adjustability.csv"))
    clips = rows(root / "event_by_video.csv")
    by_clip = {(key(row), row["video"]): int(row["events"]) for row in clips}
    require(len(by_clip) == len(clips) == 36, "video strata")
    delta = index(
        [row for row in rows(root / "paired_metrics.csv") if row["metric"] == "window_timeout"]
    )
    cases = rows(root / "feedback_cases.csv") if checked["total_M"] else []
    require(len(cases) == checked["total_M"], "feedback events")
    points = list(product(AFTER_MBPS, METHODS))
    overview = []
    for k in points:
        r = a[k]
        f = frame[k]
        c = clock[k]
        require(
            int(c["post_capacity_Mbps"]) == k[0] and int(r["sessions"]) == 30,
            "capacity or count",
        )
        require(
            sum(by_clip[k, v] for v in VIDEOS) == int(r["events"]),
            "sum of video events",
        )
        require(int(r["M"]) == int(f["M"]) == int(bounds[k]["frames"]), "case count")
        require(
            int(f["window_misses"]) == int(f["window_skips"]) + int(f["window_late"]),
            "window partition",
        )
        overview.append(
            {
                "after_mbps": k[0],
                "method": k[1],
                "initial_mbps": 8,
                "drop_pct": r["drop_pct"],
                "events": r["events"],
                "sessions": r["sessions"],
                "event_pct": r["total_pct"],
                "event_lo95_pct": r["lo95_pct"],
                "event_hi95_pct": r["hi95_pct"],
                "eligible_exposed": r["feasible_exposed"],
                "exposure_pct": r["exposure_pct"],
                "P": r["N"],
                "M": r["M"],
                "M_ready": r["M_ready"],
                "all_P_mismatch_pct": r["budget_mismatch_pct"],
                "rho_median_pct": r["rho_pct_median"],
                "window_misses": f["window_misses"],
                "window_slots": f["window_slots"],
                "window_timeout_pct": f["window_timeout_pct"],
                "delta_vs_8_pp": delta[k]["delta_vs_zero_pp"],
                "window_skips": f["window_skips"],
                "window_late": f["window_late"],
                "skips": f["skips"],
                "slots": f["slots"],
                "skip_pct": f["skip_pct"],
                "pre_send_median_Mbps": r["pre_send_median_Mbps"],
                "pre_send_leq_window_capacity": c["pre_send_leq_capacity"],
                "sufficient_at_step": r["step_can_shrink_count"],
                "unsent_at_ack": r["ack_unsent_B_count"],
                "sufficient_at_ack": r["ack_can_shrink_count"],
                "paced_events": r["pacing_events"],
            }
        )
    table(root / "overview.csv", overview)
    timeline = details(root)
    date = datetime.fromtimestamp((root / "rtc/manifest.json").stat().st_mtime, UTC).date()
    label = f"SUMI-H100-{date:%y%m%d}-004" if root.name == "step4" else root.name
    risk = "、".join(f"{m} {a[1, m]['events']}/30" for m in METHODS)
    low = a[1, "GRACE"]
    exposure_note = (
        f"降到 1 Mbps 时，各方法出现失配的场次为 {risk}。GRACE 的降速前发包速率中位数为 "
        f"{float(low['pre_send_median_Mbps']):.2f} Mbps，{clock[1, 'GRACE']['pre_send_leq_capacity']}/30 场已不高于 1 Mbps。"
        f"固定实际发包时序重放后，GRACE 有 {low['pacing_events']}/30 场跨过最晚服务时刻。"
        "比较三种方法时需要同时考虑实际负载和发包节奏。"
    )
    feedback_note = ""
    if cases and all(r["ack_ms"] and int(r["ack_unsent_B"]) == 0 for r in cases):
        feedback_note = (
            f"全部 {len(cases)} 个失配帧中，{checked['total_sufficient_at_step']} 个在降速瞬间仍有足够未发字节覆盖预算缺口。"
            "在首个可能反映降速的 ACK 到达时，这些失配帧都已发完。"
            "实验支持编码后预算会随链路变化的动机，但尚无证据表明等待 ACK 再缩减同一帧可以挽回超时。"
        )
    text = [
        f"""---
exp_id: {label}
run_id: {root.name}
parent: SUMI-H100-261223-003
date_utc: {date}
sample_batch: {checked["inputs"]}
device: H100-PCIe
status: measured
raw: [qualification, rtc/sessions, session_index.csv]
---

# 图 2(a) · 从 8 Mbps 出发的独立带宽阶跃

所有场次均从 8 Mbps 链路和 6.4 Mbps 初始目标码率开始。8 Mbps 组保持不变，另三组各在单独会话中降至 4、2 或 1 Mbps，持续 500 ms 后恢复。360 场全部重新采集，横轴为窗口内的链路带宽。

**主指标为事件失配率**，即有至少一个已编码 P 帧出现预算失配的会话数除以 30。每场只记一次，分母包含没有合格暴露帧的场次。

![图 2(a) 四档带宽](fig2a_zh.proof.png)

{exposure_note}

{feedback_note}

在发生预算失配的会话中，实色表示所有失配帧按时重建，斜纹表示至少一个失配帧超时。空心圆为实测零值。误差线表示总高度的配对 bootstrap 95% 区间。8 Mbps 对照的容量预算始终相等，该组可以出现实际超时。

## 事件发生率与按帧口径

| 窗口 Mbps | 方法 | 失配场次 | 事件失配率 [95% 区间]，% | 暴露帧失配率 | 全部 P 帧失配率 | 失配帧中按时数 | 所需缩减比例中位数 [Q1, Q3]，% |
|---:|---|---:|---:|---:|---:|---:|---:|"""
    ]
    for k in points:
        r = a[k]
        interval = (
            f"{float(r['total_pct']):.1f} [{float(r['lo95_pct']):.1f}, {float(r['hi95_pct']):.1f}]"
        )
        ready = f"{r['M_ready']}/{r['M']}" if int(r["M"]) else "—"
        text.append(
            f"| {k[0]} | {k[1]} | {r['events']}/30 | {interval} | {ratio(r['M'], r['feasible_exposed'])} | {ratio(r['M'], r['N'], 3)} | {ready} | {quartiles(r)} |"
        )
    text.append("""
暴露帧需在编码结束后、最晚瓶颈服务时刻前遇到实际降速，且保持原容量时预算足够。整场 P 帧口径还包括未跨越降速的帧。分母为空或无样本时记作“—”。全部观测为零时，重采样区间也为零，不能排除未观测到的稀有事件。

## 窗口超时与跳帧

| 窗口 Mbps | 方法 | 窗口超时率 | 相对 8 Mbps 的变化 [95% 区间]，百分点 | 窗口跳过 | 已编码但迟到 | 整场跳帧率 | 降速前发包速率中位数，Mbps | 不高于窗口带宽的场次 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|""")
    for k in points:
        r, f, d = a[k], frame[k], delta[k]
        chg = (
            "对照"
            if k[0] == 8
            else f"{float(d['delta_vs_zero_pp']):+.1f} [{float(d['delta_lo95_pp']):+.1f}, {float(d['delta_hi95_pp']):+.1f}]"
        )
        text.append(
            f"| {k[0]} | {k[1]} | {ratio(r['window_misses'], r['window_slots'])} | {chg} | {f['window_skips']} | {f['window_late']} | {ratio(r['skips'], r['slots'], 2)} | {float(r['pre_send_median_Mbps']):.2f} | {clock[k]['pre_send_leq_capacity']}/30 |"
        )
    text.append(f"""
每行窗口含 450 个标称源帧槽位。超时已包含编码前跳过的槽位，与已编码但迟到的帧数相加等于窗口超时数。实际发送速率按窗口开始前 500 ms 内发出的包统计，包含所有包头。各方法的负载、跳帧选择和解码耗时不同，发生率不宜直接用于抗降速能力排名。

**样本重叠检查。** 预算失配的 {checked["total_M"]} 帧中，按源帧编号与窗口相交的有 {sum(int(x["window"]) for x in cases)} 帧。预算变化作用于降速前已完成编码的帧，窗口还包含降速后才采集的帧。窗口超时率不能直接解释为编码后预算失配率。

## 发送端能否及时减少数据量

下表只统计失配帧。降速瞬间作为可立即知晓链路变化的理想参照。ACK 为任意一帧的包在低速区间接受过瓶颈服务后返回发送端的最早确认。即使 ACK 到达时即可识别降速，先前已发的包仍无法撤回。保留正数个完整包的前缀仅检查字节条件，未验证可以解码。

| 窗口 Mbps | 方法 | 失配帧 | 降速时有未发包 | 当时可减够 | ACK 返回时有未发包 | ACK 时可减够 | 首次控制更新时可减够 | 首次下调目标时可减够 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|""")
    for k in points:
        if k[0] == 8:
            continue
        b = bounds[k]
        text.append(
            f"| {k[0]} | {k[1]} | {b['frames']} | {b['step_unsent_B_count']} | {b['step_can_shrink_count']} | {b['ack_unsent_B_count']} | {b['ack_can_shrink_count']} | {b['update_can_shrink_count']} | {b['decrease_can_shrink_count']} |"
        )
    if cases:
        seen = [x for x in cases if x["ack_ms"]]
        ontime = sum(int(x["ready"]) for x in cases)
        at_step = sum(int(x["step_unsent_B"]) > 0 for x in cases)
        text.append(f"""
合计 {len(cases)} 个失配帧，{ontime} 个按时重建，{at_step} 个在降速时仍有数据未发，其中 {checked["total_sufficient_at_step"]} 个尚有足够未发字节覆盖预算缺口。{len(seen)} 个有相关 ACK 记录，其中 {checked["total_with_unsent_at_ack"]} 个在该时刻仍有未发字节，{checked["total_sufficient_at_ack"]} 个满足覆盖缺口的必要条件。""")
        if seen:
            lag = median(float(x["ack_ms"]) for x in seen)
            margin = median(float(x["ack_margin_ms"]) for x in seen)
            earlier = sum(float(x["last_enter_ms"]) <= float(x["ack_ms"]) for x in seen)
            text.append(f"""
ACK 相对降速时刻的中位延迟为 {lag:.2f} ms。{earlier}/{len(seen)} 帧在 ACK 返回前已全部进入瓶颈。取本帧累计发送量首次超过新预算的发包时刻和最晚服务时刻中较早者，减去 ACK 时刻，中位差为 {margin:+.2f} ms。负值表示确认到达前已错过调整时机。""")
        text.append(
            "\n[逐帧反馈时序及字节缺口](feedback_cases.csv) · [失配帧独立重放](mismatch_cases.csv)"
        )
    text.append("""
## 敏感性核对

前三个视频列为原口径的失配场次，各 10 场。最后三列为独立替代算法的场次，各 30 场。它们分别使用统一的解码预留、每帧的实测解码耗时、以及保留实际入队时序的末包离开时间。最后一种能反映发包节奏造成的空闲时段，重放时不改变后续反馈决策。

| 窗口 Mbps | 方法 | ReadySteadyGo | Beauty | mae_lecture | 统一预留 | 实测解码耗时 | 固定入队时序 |
|---:|---|---:|---:|---:|---:|---:|---:|""")
    for k in points:
        r = a[k]
        counts = " | ".join(f"{by_clip[k, v]}/10" for v in VIDEOS)
        text.append(
            f"| {k[0]} | {k[1]} | {counts} | {r['common_reserve_events']}/30 | {r['actual_decode_events']}/30 | {r['pacing_events']}/30 |"
        )
    if timeline:
        text.append(
            "\n[被容量预算或末包时序标记的全部帧](timing_cases.csv)记录相对采集时刻。反馈表中的时刻相对降速起点，两表使用相同帧号。"
        )
        eligible = [x for x in timeline if x["ready"] and x["budget_M"]]
        if eligible:
            text.append("\n实际按时的失配帧均使用了完整包，下面列出实际解码耗时和预留的差异。")
        for x in eligible:
            text.append(
                f"\n- {x['method']}，{x['after_mbps']} Mbps，{x['video']}，时段 {x['seed']}，帧 {x['fid']}。"
                f"使用 {x['used']}/{x['packets']} 包，解码耗时 {x['actual_decode_ms']:.2f} ms，预留 {x['reserve_ms']:.2f} ms，重建于 {x['ready_ms']:.2f} ms。"
            )
    pre = rows(root / "qualification/qualification.csv")
    n = sum(int(x["encoded"]) for x in pre)
    ready = sum(int(x["ready"]) for x in pre)
    text.append(
        f"""
## 无降速的实时性

独立的 GRACE 初验共 900 个 1080p 输入槽位，编码 {n} 帧，{ready} 帧在 150 ms 内重建。正式 8 Mbps 对照组另行计数。严格达标需每帧都完成编码并从采集起 150 ms 内重建，包括初始 I 帧。

| 方法 | 编码 fps | 按时重建 fps | 跳过槽位 | I 帧迟到 | P 帧迟到 | 严格达标 |
|---|---:|---:|---:|---:|---:|---|
""".rstrip()
    )
    for m in METHODS:
        f = frame[8, m]
        ok = "是" if not int(f["slot_misses"]) else "否"
        text.append(
            f"| {m} | {float(f['encoded_per_s']):.2f} | {float(f['ready_per_s']):.2f} | {f['skips']}/9000 | {f['i_late_count']} | {f['p_late_count']} | {ok} |"
        )
    reserves = "、".join(f"{m} {cfg['decoder_p95_ns'][m] / 1e6:.3f} ms" for m in METHODS)
    text.append(f"""
## 方法与证据边界

- 同一张 H100 PCIe 上的三套移植版。WebRTC 和 MAE 使用相同的 GCC 反馈路径和 x264，保留各自码率控制。GRACE 沿用上一轮修复，使用 11 套官方权重、真实熵编码、单次发送端重建、收发同源预热网格。两端共享 GPU。校准时强制轮转全部档位并验证缺包重同步。正式场次未额外引入丢包。
- 每场 10 秒、300 个 1920 × 1080 槽位，30 fps。真实 UDP 经过隔离的前向 FIFO，容量 32 MiB，RTT 30 ms。无外加随机抖动、交叉流和随机丢包。每次会话重置控制器、编码器、队列和参考状态。每视频独立在 2 至 8 秒之间的十个 600 ms 时段各抽一个起点。与第三轮共用起点，四档和三方法严格配对，顺序重新打乱。每场只有一个窗口。三种方法初始目标相同，之后允许自然适应。
- 截止时刻 D 为实际采集时刻加 150 ms。最晚服务时刻 u = D − 15 ms − d，独立 car-turn 样本测得的完整 P 帧解码 P95 为 {reserves}。分别以编码结束时刻 e 的容量保持不变和实际链路积分计算 e 至 u 的可服务字节，扣除 e 时排在本帧之前的未服务字节 Q，预算下限为零。S 含完整帧首次发送所需的全部包头和载荷。仅在 B_path < S ≤ B_hold 时计入失配。实际按时需要当前帧在 D 前或恰好于 D 完成重建。
- 以实际带宽生效时刻判断暴露。窗口另用计划时刻所在的左闭右开区间选出 15 个同源采集槽位。使用实际窗口做敏感性核对。事件分母为全部 30 场，按帧的条件比例先加总分子和分母。置信区间按视频分层、按完整会话配对重采样 10,000 次，随机种子 724，各方法和带宽共享抽样索引。只反映这三段视频的重复运行差异。
- 所需缩减比例为 (S − B_path) / S。包的发送时间在调用 sendto 前记录，恰在观察时刻发出的包算作不可撤回。只有时刻早于 u 且已发字节不高于 B_path，才可能通过少发余下字节消除缺口。ACK 返回时未必已识别降速，实际控制动作可能更晚。此分析不检验任何更短前缀的解码质量，也不提供 Sumi 能挽回这些帧的实测证据。
- 共 {checked["total_P"]:,} 个已编码 P 帧、{checked["packets"]:,} 个媒体包、{checked["attempts"]} 次尝试、{checked["failures"]} 次技术失败、{checked["total_overflows"]} 次 FIFO 溢出。阶跃最大生效延迟 {checked["max_step_lag_ms"]:.3f} ms，采集偏差 P99 为 {checked["capture_lag_p99_ms"]:.3f} ms，最大 {checked["capture_lag_max_ms"]:.3f} ms。{checked["capture_lag_over_period"]} 个采集回调偏差超过一帧周期，其中 {sum(int(x["delayed_in_window"]) for x in clock.values())} 个位于窗口内。用标称采集时刻重算截止时，窗口超时率最大变化 {max(abs(float(x["window_delta_pp"])) for x in clock.values()):.3f} 个百分点。

[统计简表](overview.csv) · [事件与分母](fig2a_events.csv) · [逐视频](event_by_video.csv) · [全部 P 帧](fig2a_mismatch.csv) · [配对区间](paired_metrics.csv) · [未发送量](adjustability.csv) · [时钟敏感性](capture-sensitivity.csv) · [逐场记录](session_index.csv) · [初验](qualification/qualification.csv) · [正式无降速对照](zero_sessions.csv) · [校准](calibration-audit.json) · [冻结配置](rtc/manifest.json) · [完整性检查](verified.json) · [复跑说明](reproduction.md)

[中文图 2(a)](fig2a_zh.pdf) · [英文图 2(a)](fig2a_en.pdf) · [中文图 2](fig2_zh.pdf) · [英文图 2](fig2_en.pdf)。子图 (b) 沿用第一轮经哈希核验的[吞吐量表](fig2b_throughput.csv)。本轮未改动论文主稿或前三轮归档。
""")
    docs = [root / "overview.csv", root / "audit.md"]
    if timeline:
        docs.append(root / "timing_cases.csv")
    docs[1].write_text("\n".join(text))
    write(
        root / "report-audit.json",
        {
            "verified": digest(root / "verified.json"),
            "files": hashes(docs),
            "code": hashes([Path(__file__), Path(__file__).with_name("details.py")]),
            "matched_timing_cases": len(timeline),
        },
    )
    print(
        "Report verified",
        len(a),
        "method x bandwidth cells,",
        len(cases),
        "budget mismatches",
    )


if __name__ == "__main__":
    summary(Path(sys.argv[1]))

# Execution log

2026-11-15 (Asia/Shanghai)

- Read the complete task and ub-mode skill before implementation.
- Searched the workspace and /home, /srv, /tmp: no Swift/AdapTok/AdaptiveTokStream checkout or checkpoint found. Existing unrelated projects and data left intact.
- Checked hardware: two RTX A6000 48 GB, CUDA driver 580.126.09; system Python has no PyTorch. Created a project-local Python 3.10 virtual environment.
- Created an independent repository; cloned unmodified upstreams to third_party. Read actual codec, masks, bottleneck, configs, evaluation and Swift trace, simulator, config, training/testing modules.
- Fixed upstream revisions: AdapTok a72076cf6474f930a181aa78971de70d65289b49; Swift 622d125e0af04a45622312361a91ee79849d47c6. Official checkpoint revision c514b22615a140c06f4c9792e93cbef9e5c79f32.
- Confirmed encode(with_latent_mask=False) exposes bottleneck_rep; bottleneck.decode restores normalized codebook vectors then projects to decoder dimension; decode_with_mask takes [B,1024,D] and [B,1024] mask. decode_from_bottleneck uses with_drop, so it is excluded from the production path.
- Scorer selects positions 31::32, trained against normalized scores (default MSE), and has public weights. It is not a validated online quality estimator. Use measured VOD metadata only.
- Swift common.load_trace is dependency-free and will be imported directly. Preserve timestamp/Mbps columns and interval-end convention. Exclude its 2-second chunks, TensorFlow policy, synthetic sizes and SVC/payload overhead assumptions.
- Searched available tools and PATH for crapper/dryer/mutator: unavailable. Will use available complexity/coverage, duplicate-code and mutation tools, reporting actual checks and limitations.
- Begin protocol/buffer with failing behavioral tests (ub-mode).
- Protocol/buffer tests first failed on missing modules (artifacts/tdd_protocol_red.txt), then all 32 passed; added strict MSB-first 13-bit coding, CRC32 headers and receiver ownership, overlap checks, reordering, freeze/expiry and retirement.
- Important upstream mismatch: both public checkpoint revisions have 2048 IDs (512/group); public scorer step is 64. No public exact-1024 checkpoint found. Preserved weights/architecture, explicitly configured native width 512 and restricted transport to first 256/group in original native slots. Exact-1024 validation remains unfulfilled without compatible weights.
- Codec tests first failed on missing codec module; actual frozen official model passed 4 CUDA tests, including independent future-group perturbation and progressive/one-shot equality. Full suite at this stage: 36 passed, 5.18s.
- Cleared corrupt bytecode generated only in this task's newly created virtual environment after a NumPy upgrade; did not alter existing environments or user caches.
- Added PTS-preserving NUT/FFV1 output, source-FPS preparation, last-window padding and asset persistence; media roundtrip test passed for 19 frames with nonzero PTS origin.
- Began real RD profiling on 96 frames from the existing user video RECAP/video_data/road.mp4, resized/cropped to 128x128. Original file is read-only and retained.
- Real 96-frame profiling completed in 32.96 seconds (quality-model initialization included). Six fixed-budget videos and frames saved. CUDA-synchronized full-window P50 is about 89 ms across all budgets; low token count does not reduce mask-decoder compute. RD curves explicitly fix historical groups at 256; final playback is re-evaluated from displayed masks.
- Added direct Swift common.load_trace reuse via a temporary symlink to original samples, exact piecewise network integration, persistent pipelining and feedback-only EWMA. Seven network tests passed.
- Added FixedToken, GreedyToken and bounded-beam DeadlineAwareMPC with serialized sizes, deadline/decode constraints and explicit base recovery. Seven scheduler tests passed.
- Added shared playback state machine and event simulator: receipt, decode completion and display are separate; stale historical decodes are invalidated, displayed prefixes frozen, missed deadlines cause explicit stalls. Synthetic unit fixtures are used only for state/ordering tests, never as experimental quality. Six playback/simulator tests passed.
- Independent-process TCP integration passed with real official weights and real encoded video, exact forward/reverse application-byte equality, 128x128 frames and unchanged PTS. Added an explicit close/drain handshake so in-flight bytes cannot disappear from counters.
- Ran 27 real-content B/C experiments across original Swift trace, fixed bandwidth and a documented controlled drop/recovery trace; every policy used real serialized sizes and replayed actual displayed masks through the native decoder. The three 4000-byte-cap ablations each actually consumed 3978 bytes in the initial run.
- Full 96-frame D run generated the actual receiver FFV1/NUT file, not an offline sender reconstruction. Initial measured PSNR 20.628 dB, LPIPS 0.21125, DISTS 0.19772; 4576 video bytes matched at both endpoints, zero duplicated payload, about 0.239 seconds of measured stall. Final rerun follows feedback refinement.
- Found excessive periodic full-state feedback; replaced it with event-driven state deltas and added a merge regression test. Preserved one receiver-side writer and immutable decode-job snapshots.
- Confirmed persistent sender pacing can schedule a following packet during propagation of the previous one; added a dedicated regression test and reserved unsent queued bytes under the shared byte cap.
- Fixed CLI path normalization before writing subprocess configuration and made missing-trace diagnostics identify the original path. Added regression coverage.
- Refactored buffer mutation, configuration validation, MPC expansion, event simulation, offline profiling and both TCP runtimes into verifiable functions below complexity 10; shared quality aggregation removed duplication.
- Added real native Embedding restoration comparison and a 19-frame CLI preparation/encoding/profiling/simulation/evaluation test to verify final-window padding does not leak into output frame counts.
- Full test execution passed 82 tests in 35.45 seconds with no skips/failures; coverage 89%, including subprocesses. Protocol 100%, codec 92%, profiling 99%, scheduler/playback 98%, TCP runtime 93% at that stage. Final experiment invocations additionally collect execution coverage.
- Crapper/dryer/mutator names were unavailable, so used radon + coverage CRAP calculation, jscpd duplicate detection, and mutmut protocol mutation testing. Initial mutations: 173/231 killed. Added boundary tests and strict scalar validation; clean final mutation run: 198/239 killed, 41 survivors require equivalence/error-diagnostic audit. No fabricated perfect mutation score.
- Re-running B/C and D against final code under coverage, retaining actual JSON/CSV/video artifacts. No user source data, weights or prior experiment records removed.
- Final audit exposed an OS-wakeup edge case: if a base decode completed after its deadline before the receiver's timer callback ran, playback could omit that stall. Reproduced with a failing behavioral test, then added deadline checking at decode completion. Targeted playback/simulator/real-Socket regression passed; the final whole-suite run includes this case.
- Final measured D after delta feedback: forward application bytes 5527 and reverse 43641, matching both endpoints; video bytes 4576, 0 duplicated payload, PSNR 20.628 dB, LPIPS 0.21125, DISTS 0.19772, 0.2409 seconds stall. Feedback remains a documented bandwidth cost.
- Final clean protocol mutation execution: 200/239 killed; 36 remaining changes affect only exception text and three are equivalent rejection checks. Strengthened invalid-range tests so canonical payloads expose the actual header-boundary condition; no non-equivalent acceptance mutation remains.
- Added 18 invalid-configuration behavior checks. Quality audit covered 171 functions before the final deadline helper: maximum complexity 9, maximum CRAP 9.728, zero violations; duplication detector found zero clones at its stated 80-token threshold.
- Deadline-wakeup regression now passes; the complete suite passed 101 tests in 34.89 seconds. A final clean coverage/experiment collection is required because appending coverage across source-line changes can misattribute line hits; prior append-only percentages are not used as the final coverage claim.

- Final clean validation: 101 passed in 34.90s; tests + final real B/C/D execution coverage 95.39%. Complexity/CRAP audit: 172 functions, max CC 9, max CRAP 9.728, no violations. Ruff checks and formatting passed; final playback/network/simulator regression 14/14 passed.
- Final report records actual byte scopes, feedback costs, measured performance, limited validation scope and missing exact-1024 checkpoint. Git has no remote; local main commits retained, no push target invented.
- Cleanup removed only generated mutation/source bytecode caches: [{'path': 'mutants', 'bytes': 529737}, {'path': 'third_party/swift/streamer/__pycache__', 'bytes': 698}]. Models, source video, encoded assets, reconstruction files and all evidence logs retained.
- Follow-up user request: push the implementation to a remote. Created private GitHub repository https://github.com/whisperLiang/AdaptiveTokStream under the active account and configured origin. Pushed the five existing commits; main now tracks origin/main. Verified the remote main SHA equals local HEAD (469273e684b9afc6c774e2fc576ea728b6d88721) and GitHub reports the repository as private.
- Updated the delivery report for the remote status. This follow-up changes documentation only; the validated implementation, tests, model weights and local experimental artifacts are unchanged.

## 2026-11-30 至 2026-12-01（Asia/Shanghai）

- 从 `4ba56750e6209da1db800d4cbe11974828c9247e` 建立任务分支。固定两份 CP-AdapTok 源码、原版模型子模块、Swift Trace、模型与 CUDA 扩展哈希。
- 冻结上游原始数据身份，按 Train、已观测 174 帧和 189 帧长队列导出 RGB/PTS。给封存名单增加像素访问回归。用齐全旧素材在第二台工作站将指定基线复跑至 101 项全过。
- 先以 PCU、非法前缀、CRC、PTS 和 reference-stage 的失败用例固定行为，再把三个渐进后端和两个官方对照接入同一 CLI、字节缓冲、调度和播放。删除旧 Token 专用编解码入口。
- AdapTok 保留上游 Tile、官方 ID 与 Mask。用两种步长和 17 帧真 1080p 检查所有预算并保存差异。定位原始浮点前向的 straight-through 舍入，复跑确定性对照后记录实际误差。
- Ordered 复用真实增量 rANS。以动态 QP、缺失参考及后续独立 I 帧测试参考闭环。用同批数据和双实现实测 PHT 适配开销。
- 复现 Native LD 与 HT-S 同进程 TensorPool 交叉干扰。用独立工作进程隔离，随后把跨进程大像素移动到共享内存，再次通过原生接收端逐像素对照。
- 为播放定时器迟醒、迟到基档和迟到增强补充失败用例。修正逐帧截止时间和真实发送确认，追踪实际收包、解码提交、播放和恢复。
- 针对旧 96 帧反馈事件重做二进制序列化和账本。用独立进程、真实 `tc/netem` 命名空间与第二台工作站验证 TCP 的实际字节与重建。测量同步 FFV1 存档代价，改用 RGB24/NUT，并验证 RGB/PTS 等价。
- 补齐回放输入身份和落盘提交标识，避免半完成的缓存或变更网络、先验、模型后复用旧结果。量化 QP 与前缀决策的 CPU 耗时。统一以真实序列化字节和两次编码单元预热计算比较表。
- 保留历史单帧非单调、固定参考与闭环差异、独立显示时间轴与三种感知或像素指标。统一结果从真实观察重画并执行字体、面板对齐和碰撞审计。详细证据见 `results/unified/`。
- 异构硬件对照将同 SHA256 的 H100 资产直接交给 A6000 Ordered 解码器。首个 P 单元的索引与掩码出现差异。另用 A6000 预编码并经 H100 网络端转发，验证 LD 和 HT-S 的跨设备 TCP 账本。
- 同一 Live 回放批次的首个 GPU 图捕获影响 500 ms 截止时间。加入独立 Train 两单元预热并重置参考链，保留以前的冷启动实测。将首个可发送 PCU 用作 MPC 窗口起点，修复 HT-S VOD 提前 EOS。以失败用例、定向变异和真实 1080p 消融复跑验收。
- 在 H100 与 A6000 上用同一 Train 片段复核原版 AdapTok，两个步长各有两个 Token ID 在 GPU 间不同。正式 `dance-twirl` 四个 VOD 条件从 H100 重新预编码并评分，保留最初的 A6000 预编码对照。
- 用 `.venv/bin/pytest` 复现 Train 预热测试在控制台入口下找不到仓库脚本的问题。测试通过临时导入路径定位脚本，复跑 159 项 CPU 测试全部通过。
- 完成正式动态计划 64 个条件与修后消融 44 个条件。最终复核 47,676 个历史逐帧值、原生显示 PTS、6 份代表性码流、18 场 TCP 双向账本和 12 张 PDF。完整报告、原始表、哈希与复现命令集中在 `results/unified/`。

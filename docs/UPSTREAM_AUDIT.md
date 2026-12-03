# 固定上游审计

| 依赖 | 提交 |
| --- | --- |
| AdaptiveTokStream 原始基线 | `4ba56750e6209da1db800d4cbe11974828c9247e` |
| CP-AdapTok SF-AdapTok | `843faf8b7378488fda62232b4b377d6bf59bf357` |
| CP-AdapTok PHT-Tok | `d96b9f3248683ae7390ac275d7ec47caea28bc18` |
| CP-AdapTok main | `a1c1997c2117321d26ffbedcbe2d433d560904df` |
| CP-AdapTok 中 VisionXLab AdapTok | `a72076cf6474f930a181aa78971de70d65289b49` |
| 两个 CP-AdapTok 中微软 DCVC | `cbdae87a5445114cdc7f48816da63ea80bdeac40` |
| Swift 原始 Trace | `622d125e0af04a45622312361a91ee79849d47c6` |

SF-AdapTok v5.2（`sf-adaptok.pt` SHA256 `2cebc2f5afbb6a54eb995589a87cc08824ffe760ccf2b7612acb3ce08e0978ce`，配置 `sf_adaptok_1080p.yaml` SHA256 `4eb738b8a9abbd61565826b8b997ea1ea4d5d46f377e98016d0ceb1811469ac9`）通过独立生产包 `sf_adaptok` 加载四帧因果分词器。`WindowMarginScorer` 与 `allocate_window_slices` 在七档预算上满足逐窗口单调嵌套，`SFT1` 容器在 `adaptive` 与 `uniform` 两种变体下均与上游 `SFAdapTok` 原生重建逐元素一致，且 Stage-1 Base-Anchor 参考在跨档截断与多档重渲染下零漂移。原始 VisionXLab AdapTok 作为外部可变预算基线（`adaptok_budget`）按 16 帧窗口原子选定单预算，同时保留 `adaptok` 7 层容器用于静态率失真剖析与消融。AdapTok 的 `encode_eval` 同时返回 `bottleneck_rep` 和 `encoded`。前者是 4×512 原生 VQ ID，应用码流使用这些离散值。后者是浮点投影，正向量化经过 `z + (q - z)` 的直通表达式。ID 查表路径可从纯码流精确复现。校准上这两个官方路径的 FP32 舍入差异可测，17 帧证据同时保存了像素最大误差：S128 的历史预算最大约 1.13×10⁻⁵，S96 约 8.91×10⁻⁶。原生 ID 解码、Mask、尾窗口裁剪和拼接逐位通过。

PHT-Tok 通过 `pht_tok.PHTTok` 校验封板权重并创建独立渐进式收发端。LD 和 HT-S 均默认 8 档，参考位置分别为 5 和 4。16 档时分别为 10 和 8。推理精度由 `fp16` 或 `drec` 指定。Official Native FP16 使用 main 的原生网络和 NAL，Official Native DREC 与 Matched Native DREC 通过 `pht_tok.native` 加载相应权重。Native DREC 编码端在当前单元结束前计算下一单元的记忆，解码端在下一单元开始时计算相同记忆。参考摘要取当前单元的重建参考张量。同一进程交替运行多个官方 FP16 CUDA 图实例的 P 帧重建出现大幅偏差。原生扩展使用进程全局 TensorPool，因此双角色需要并存时启用了进程隔离，独立进程 LD 和 HT-S 与官方等价，IPC 实测开销另存。

AdapTok、PHT-Tok 与 Native 三种运行时启动前会核对源码根目录和权重哈希。两个 CUDA 扩展目录隔离加载，并记录实际二进制 SHA256、Python 扩展后缀、PyTorch C++11 ABI、CUDA 版本与驱动。上游原研究工作目录保留当时的未提交修改。校准与验证框架直接读取上游审计过的帧计划和图像哈希，Test 仅使用清单元数据核对隔离。

本次 PHT-Tok 接入在 H100 上使用冻结 Validation 的 19 帧原生 1080p 输入。12 项 CUDA 用例覆盖 LD 和 HT-S 的 8 档 FP16、16 档 FP16、8 档 DREC、解码工作进程及两种原生 DREC 权重。离线流程处理完整的 19 帧。双进程 TCP 的发送与接收应用字节均为 127,465，接收 19 帧，丢帧 0，接收端源像素读取 0。CPU 测试通过 208 项，历史资产夹具缺失的 2 项迁移测试跳过。

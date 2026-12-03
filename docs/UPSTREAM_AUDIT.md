# 固定上游审计

| 依赖 | 提交 |
| --- | --- |
| AdaptiveTokStream 原始基线 | `4ba56750e6209da1db800d4cbe11974828c9247e` |
| CP-AdapTok SF-AdapTok | `843faf8b7378488fda62232b4b377d6bf59bf357` |
| CP-AdapTok Ordered | `53a7a207705c54a4e087d1704cc12b58cb610b6f` |
| CP-AdapTok main | `a1c1997c2117321d26ffbedcbe2d433d560904df` |
| CP-AdapTok 中 VisionXLab AdapTok | `a72076cf6474f930a181aa78971de70d65289b49` |
| 两个 CP-AdapTok 中微软 DCVC | `cbdae87a5445114cdc7f48816da63ea80bdeac40` |
| Swift 原始 Trace | `622d125e0af04a45622312361a91ee79849d47c6` |

SF-AdapTok v5.2（`sf-adaptok.pt` SHA256 `2cebc2f5afbb6a54eb995589a87cc08824ffe760ccf2b7612acb3ce08e0978ce`，配置 `sf_adaptok_1080p.yaml` SHA256 `4eb738b8a9abbd61565826b8b997ea1ea4d5d46f377e98016d0ceb1811469ac9`）通过独立生产包 `sf_adaptok` 加载四帧因果分词器。`WindowMarginScorer` 与 `allocate_window_slices` 在七档预算上满足逐窗口单调嵌套，`SFT1` 容器在 `adaptive` 与 `uniform` 两种变体下均与上游 `SFAdapTok` 原生重建逐元素一致，且 Stage-1 Base-Anchor 参考在跨档截断与多档重渲染下零漂移。原始 VisionXLab AdapTok 作为外部可变预算基线（`adaptok_budget`）按 16 帧窗口原子选定单预算，同时保留 `adaptok` 7 层容器用于静态率失真剖析与消融。AdapTok 的 `encode_eval` 同时返回 `bottleneck_rep` 和 `encoded`。前者是 4×512 原生 VQ ID，应用码流使用这些离散值。后者是浮点投影，正向量化经过 `z + (q - z)` 的直通表达式。ID 查表路径可从纯码流精确复现。校准上这两个官方路径的 FP32 舍入差异可测，17 帧证据同时保存了像素最大误差：S128 的历史预算最大约 1.13×10⁻⁵，S96 约 8.91×10⁻⁶。原生 ID 解码、Mask、尾窗口裁剪和拼接逐位通过。

PHT 与 Matched Native DREC（`a3-drec`/`a4-drec`）通过 Ordered 生产包 `pht_tok.native.adapter`、`pht_tok.native.{wire,units}` 与 `pht_tok.config`（`pht_tok/profiles.json` 单遍扫描校验）加载原生模型与权重身份，使用 `PHTEncoder`、`PHTDecoder`、`ChunkHeader`、`Chunk.prefix_boundaries` 及原生增量会话。单双片输入均通过动态 QP、参考版本切换和独立 I 帧回归。Official Native DCVC（含 `drec`）继续采用 main 的 `NativeNetworks`、`NativeNAL` 和原生 YUV 转换。独立的接收端从同一官方 I 帧权重初始化 `DMCIProxy`。同一进程交替运行多个官方 CUDA 图实例的 P 帧重建出现大幅偏差。原生扩展使用进程全局 TensorPool，因此双角色需要并存时启用了进程隔离，独立进程 LD 和 HT-S 与官方等价，IPC 实测开销另存。

AdapTok、Ordered 与 Native 三种运行时启动前会核对源码根目录和权重哈希。两个 CUDA 扩展目录隔离加载，并记录实际二进制 SHA256、Python 扩展后缀、PyTorch C++11 ABI、CUDA 版本与驱动。上游原研究工作目录保留当时的未提交修改。校准与验证框架直接读取上游审计过的帧计划和图像哈希，Test 仅使用清单元数据核对隔离。

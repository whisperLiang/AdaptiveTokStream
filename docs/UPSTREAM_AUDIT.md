# 固定上游审计

| 依赖 | 提交 |
| --- | --- |
| AdaptiveTokStream 原始基线 | `4ba56750e6209da1db800d4cbe11974828c9247e` |
| CP-AdapTok main | `a1c1997c2117321d26ffbedcbe2d433d560904df` |
| CP-AdapTok Ordered | `73946752f8f8b6fe2c93a9954faa7140c1e3c458` |
| CP-AdapTok 中 VisionXLab AdapTok | `a72076cf6474f930a181aa78971de70d65289b49` |
| 两个 CP-AdapTok 中微软 DCVC | `cbdae87a5445114cdc7f48816da63ea80bdeac40` |
| Swift 原始 Trace | `622d125e0af04a45622312361a91ee79849d47c6` |

AdapTok 的 `encode_eval` 同时返回 `bottleneck_rep` 和 `encoded`。前者是 4×512 原生 VQ ID，应用码流使用这些离散值。后者是浮点投影，正向量化经过 `z + (q - z)` 的直通表达式。ID 查表路径可从纯码流精确复现。校准上这两个官方路径的 FP32 舍入差异可测，17 帧证据同时保存了像素最大误差：S128 的历史预算最大约 1.13×10⁻⁵，S96 约 8.91×10⁻⁶。原生 ID 解码、Mask、尾窗口裁剪和拼接逐位通过。

PHT 使用 Ordered 的 `PHTEncoder`、`PHTDecoder`、`ChunkHeader`、`Chunk.prefix_boundaries` 及原生增量会话。单双片输入均通过动态 QP、参考版本切换和独立 I 帧回归。Native DCVC 采用 main 的 `NativeNetworks`、`NativeNAL` 和原生 YUV 转换。独立的接收端从同一官方 I 帧权重初始化 `DMCIProxy`。同一进程交替运行多个官方 CUDA 图实例的 P 帧重建出现大幅偏差。原生扩展使用进程全局 TensorPool，因此双角色需要并存时启用了进程隔离，独立进程 LD 和 HT-S 与官方等价，IPC 实测开销另存。

AdapTok、Ordered 与 Native 三种运行时启动前会核对源码根目录和权重哈希。两个 CUDA 扩展目录隔离加载，并记录实际二进制 SHA256、Python 扩展后缀、PyTorch C++11 ABI、CUDA 版本与驱动。上游原研究工作目录保留当时的未提交修改。校准与验证框架直接读取上游审计过的帧计划和图像哈希，Test 仅使用清单元数据核对隔离。

# 渐进式传输契约

一个 PCU 携带原生大小的一组有效帧、一条不可变码流和有序合法截断点。Frame ID 连续，逐帧 PTS 严格递增。恢复时独立单元可从后续帧开始。所有前缀从同一个 `EncodedUnit.payload` 切片，最后一档结束位置与完整长度相等。接收端使用 `UnitDescriptor` 和已收到的连续字节。质量与开销先验由评价模块提供。

| 接口 | 作用 |
| --- | --- |
| `ProgressiveBackend` | 声明原生帧粒度、参考档、QP、增量熵解码、会话限制和模型身份 |
| `ProgressiveEncoder.encode` | 对一个 FrameBatch 生成一次原生码流 |
| `EncodedUnit.prefix / delta / stage_for_bytes` | 合法截断、真实增量和可用档位查找 |
| `ProgressiveReceiver.begin_unit / append_bytes` | 注册单位，对乱序、重复、缺口进行字节区间重组 |
| `prepare_decode / finish_decode` | 分离已收到、已提交 GPU 作业、已完成解码 |
| `freeze / retire` | 冻结显示，释放缓存，同时保留已经提交的参考身份 |

Reference Prefix 精确对应有状态后端的约定参考档位（PHT-Tok PHT 约定档或 SF-AdapTok 的 Stage-1 Base-Anchor）。第一个完整 Intra 单元开启新的参考版本（支持 PHT/Native 的单帧单档 I 单元与 SF-AdapTok 的四帧七档渐进 Intra Chunk），同版本后续单元依赖前一单元。更短的 Display Prefix 可以显示，超过 Reference Prefix 的增强只改变当前显示。PHT-Tok 单活动会话切换后，旧增强计作已作废字节；SF-AdapTok 解码端分离单元入口参考与已提交参考，支持同一四帧单元的多档无偏重渲染。每帧的显示是独立冻结的，单元尾帧仍可使用截止前到达的增强。Late Reference 在后续仍有依赖价值时可提交。

## TCP v2

所有消息使用 4 字节大端长度、1 字节类型和消息体。长度包含类型。单条上限 16 MiB，DATA 分片负载上限 65,536 字节。发送端区分已排队、已写 TCP、累计 ACK 三种偏移。已写入的数据不能撤回。

| 消息 | 编码 |
| --- | --- |
| HELLO | 4 字节 JSON 长度、一次性会话与权重身份、64 位有符号微秒 PTS 数组 |
| UNIT | 20 字节的单元头包含 Unit ID、起始帧、帧数、档数、QP、参考档、版本和父单元。普通索引每档 8 B，若档数字段设 0x80，则每档用 2 B 长度差和 1 B 累计容器开销。另设 0x40 表示直播 PHT-LD 紧凑格式，详见下文 |
| DATA | 26 字节 `ATSP`、版本、流 ID、Unit ID、字节偏移、长度、标记和 CRC32；后接真实字节 |
| ACK | 每单元 10 字节，包含收到的累计偏移、已解码档和参考提交标记 |
| STATUS | 32 字节缓冲状态、实测解码时长、播放帧/退休水位、goodput 与累计卡顿时间 |
| RECOVER | 4 字节缺失的父单元 ID |
| EOS | 空消息，用于结束并确认接收端排空 |

DATA 的 CRC32 覆盖 CRC 字段置零后的包头与负载。SF-AdapTok 使用 `SFT1` 容器：Stage 1 固定打包每窗口 16 个 Base-Anchor Stage-A Token（30fps 下约 0.21 Mbps），自适应变体在 Stage 2..6 附带 6-bit 窗口增量分配图（102 B/档，计入容器开销），Stage 7 确定性补满至 48 Slice；所有 Stage-A 与 Stage-B 13-bit ID 均以最高位先写并附逐层 CRC32。原始 AdapTok 外部基线（`adaptok_budget`）使用 `ATB1` 单档原子负载，静态 7 档剖析（`adaptok`）使用 `ATV1` 层优先容器。每档的 Layer Header 与分配图/码流容器开销分开写入账本。PHT 与 Native 默认复用原生容器和校验。

`max_units` 与 `max_bytes` 限制接收单元与预留字节。应用层报告的重复、迟到及完整前缀容器开销都基于实际接收。媒体 PTS 和事件日志可按会话规模增长。模拟器允许显式共享 GPU 队列，所有在线策略只读取到达的反馈。VOD restricted oracle 在筛选过的候选集中使用 Trace 未来服务率。

### PHT-LD L8 直播的紧凑传输

可选的 `streaming.compact_ld` 只处理 PHT2 LD_MASK 的 P 帧。发送端检查原生头部、每条熵记录的校验和以及层边界。第一档保留 17 字节的元数据，含 8 字节模型标记、1 字节模式及重置标记、4 字节首记录长度、4 字节索引校验和。首档含两条熵记录，其余档各含一条。索引校验覆盖原头部、首记录长度和八个结束位置。各 DATA 分片仍按原协议计算 CRC32。

UNIT 档数字段的 0x40 位标记此格式。若设置 0x80，每档只发送 2 字节长度差，否则使用 4 字节长度差。紧凑形式下每档累计容器开销均为 17 字节，传输、窗口、ACK 和统计统一使用紧凑偏移。解码作业在调用原生接口前恢复原始描述符、原始偏移、记录长度和校验字段。I 帧、VOD 资产及 Native 码流不变。

此扩展默认关闭。新接收端支持原始和紧凑两种 UNIT。旧接收端会拒绝带 0x40 的档数，发送端没有自动降级协商，需要两端均使用支持该扩展的版本。[配置和验证](LD_P1.md)

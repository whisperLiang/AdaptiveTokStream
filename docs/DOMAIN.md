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

Reference Prefix 精确对应 PHT 约定档位。第一个完整 I 单元开启新的参考版本，同版本 P 单元依赖前一单元。更短的 Display Prefix 可以显示，超过 Reference Prefix 的增强只改变当前显示。Ordered 单活动会话切换后，旧增强计作已作废字节。每帧的显示是独立冻结的，单元尾帧仍可使用截止前到达的增强。Late Reference 在后续仍有依赖价值时可提交。

## TCP v2

所有消息使用 4 字节大端长度、1 字节类型和消息体。长度包含类型。单条上限 16 MiB，DATA 分片负载上限 65,536 字节。发送端区分已排队、已写 TCP、累计 ACK 三种偏移。已写入的数据不能撤回。

| 消息 | 编码 |
| --- | --- |
| HELLO | 4 字节 JSON 长度、一次性会话与权重身份、64 位有符号微秒 PTS 数组 |
| UNIT | 20 字节 Unit ID、起始帧、帧数、档数、QP、参考档、版本和父单元；后接每档 8 字节结束位置及累计编解码容器开销 |
| DATA | 26 字节 `ATSP`、版本、流 ID、Unit ID、字节偏移、长度、标记和 CRC32；后接真实字节 |
| ACK | 每单元 10 字节，包含收到的累计偏移、已解码档和参考提交标记 |
| STATUS | 32 字节缓冲状态、实测解码时长、播放帧/退休水位、goodput 与累计卡顿时间 |
| RECOVER | 4 字节缺失的父单元 ID |
| EOS | 空消息，用于结束并确认接收端排空 |

DATA 的 CRC32 覆盖 CRC 字段置零后的包头与负载。AdapTok 层内另有长度与 CRC，字节顺序为质量层、行优先 Tile、原生时间组、原生组内索引。13-bit ID 以最高位先写。每档的 Layer Header 与固有码流容器开销分开写入账本。PHT 与 Native 复用原生容器和校验。

`max_units` 与 `max_bytes` 限制接收单元与预留字节。应用层报告的重复、迟到及完整前缀容器开销都基于实际接收。媒体 PTS 和事件日志可按会话规模增长。模拟器允许显式共享 GPU 队列，所有在线策略只读取到达的反馈。VOD restricted oracle 在筛选过的候选集中使用 Trace 未来服务率。

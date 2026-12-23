# 图 2 动机实验

在仓库根目录运行 [启动脚本](../../scripts/run_motivation_bandwidth.sh)。不带参数时只读校验第四轮结果。也可以运行 `python -m benchmarks motivation`。

| 任务 | 命令 |
|---|---|
| 只读校验第四轮结果 | `scripts/run_motivation_bandwidth.sh step4 verify` |
| 新目录实测图 2(a)，生成统计表和中英文图 | `scripts/run_motivation_bandwidth.sh step4_repeat all` |
| 新目录实测图 2(b) 的三种编码器 | `scripts/run_motivation_bandwidth.sh codec_repeat codec` |
| 续跑同一配置的编码实验 | `scripts/run_motivation_bandwidth.sh codec_repeat codec --resume` |

## 代码位置

| 目录 | 职责 |
|---|---|
| [experiment](experiment/) | 配对调度、GRACE 无降速初验、解码时间校准和正式测量 |
| [transport](transport/) | WebRTC、MAE、GRACE 收发，UDP 瓶颈模拟、反馈控制和逐包重放 |
| [codecs](codecs/) | SHVC、Swift、Kvazaar 编码计时，前缀验证和图 2(b) 的吞吐量统计 |
| [analysis](analysis/) | 会话核验、逐帧与事件统计、配对抽样和反馈时序 |
| [reporting](reporting/) | 从核验后的表生成图、计时明细和实验报告 |

[config.py](config.py) 定义初始带宽 8 Mbps、起始码率 6.4 Mbps 和 8、4、2、1 Mbps 四档窗口带宽。8 Mbps 为对照，其余每场降速一次，500 ms 后恢复。120 组配对任务各运行三种方法，共 360 场。

[records.py](records.py) 处理输入、会话记录和统计表。[runtime.py](runtime.py) 为新测量复制独立运行代码并检查源码指纹。[verify.py](verify.py) 独立复核归档数据、统计分母与图表。

## 复现与归档

每轮输出位于 `artifacts/sumi_motivation/<run-id>/`。图 2(a) 重跑时沿用已校验的首轮图 2(b) 吞吐量表。新测量请使用新目录名。程序核对源码和输入，一致时可以续跑未完成的任务。

首轮编码记录与第四轮带宽记录使用采集时的源码包核对历史路径。历史源码仅用于核对哈希。原复现说明中的旧 Python 模块命令可改用 `python -m benchmarks.motivation.verify artifacts/sumi_motivation/step4`。启动脚本额外核验完整的 `SHA256SUMS`。

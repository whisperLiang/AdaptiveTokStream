# PPS 校准图表

- [异构编解码矩阵和熵上下文差异](phase0_compatibility.pdf)。左图显示每个编码器／解码器方向返回的、可检查的帧数及 RGB 哈希结果。右图以编码设备自解为同流对照，显示首个 P 单元索引和 Keep mask 的元素差异比例。分母为实际张量元素，样本为一部 32 帧的 Train 片段。[矩阵数据](../phase0/cross_gpu_matrix.csv) · [熵上下文数据](../phase0/entropy_context_comparison.json)
- [合法前缀质量和实际字节](calibration_prefixes.pdf)。全部点来自 A6000 的原生 1080p Train 码流。菱形表示首个维持参考链的档位，实线为参考档及以上，虚线为短于参考档的显示探索。每幅图使用该粒度的独立坐标范围，线段连接实际可发档位。单片段描述统计使用原始计数和 pooled PSNR。[曲线数据](../static_rd/curves.csv)

PDF 和 SVG 保留可编辑文本，PNG 用于预览。两张图的最终布局对齐、PDF 文字大小和渲染碰撞检验通过。单视频确定性描述使用观测值，正式比较的置信区间待独立队列验收。

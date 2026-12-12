# PR 效果预览

仓库只保留带宽 CSV、两张预览图和本说明。完整 HTML、SVG、规格 JSON 由 Skill 运行时生成，不随示例重复提交。

## 实测带宽表

![单卡与全卡并发实测带宽](bandwidth.png)

这是经材料所有者授权公开的快速验收样本，保留实际 GB/s，不做归一化。[带宽 CSV](bandwidth.csv) 保留原数值，图片显示两位小数；机器标识替换为“示例机器A”，移除 IP、主机名、BDF、连接关系、I/O 归属与内部路径。原始样本、完整报告和验收证据保留私有。

每行是一组测试条件，每个 `cardN_GBs` 是对应 logical rank 的带宽。先对比相同内存、方向的 `solo` / `concurrent`，再比较 pinned/pageable。`H2D+D2H` 为双向合计；单卡逐测不同时发生，总计留空；并发总计按共同时间窗计算，不能直接相加各卡中位数。

本样本每方向缓冲区 64 MiB、循环 8 次、预热 1 次、重复 3 轮，Linux CPU performance 已核验。用于展示输出与比较方式，不作持续带宽定标，也不单凭此表判断 CPU 或 IOM 上限。公开预览将机器列改为 `machine_id`；实际交付保留授权机器标识，拓扑映射另存 `device-map.csv`。

## 白皮书规格示意

![公开白皮书能力示意](whitepaper/public-capability-preview.png)

依据[华为《昇腾950 NPU架构白皮书》](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf)第10、12–15页独立绘制，非实机拓扑。仅展示芯片能力；Host CPU、IOM/IIO、根总线和实际布线保持未知，不参照私有机器补齐。

图中的规格表对应白皮书第13–15页，常用信息摘录如下（查阅于 2026-12-12）：

| 项目 | 公开规格及口径 |
| --- | --- |
| 芯片组织 | 2 个 AI Die、2 个 IO Die、4 个内存模块；UMA |
| 设备内存与缓存 | 144 / 96 GB 容量选项，4 TB/s 内存带宽，128 MB L2；内存带宽不是 PCIe DMA 带宽 |
| PCIe | 芯片支持 PCIe 5.0 ×16、EP / RC；实机协商状态需另采 |
| UB / 网络 | UB 2.0；18 × x4 端口资源；2 × 400 Gbit/s UBoE 复用 UB 端口，启用情况与布线未知 |

两类图的来源分开：实测图不借用白皮书数值，白皮书图不引用私有采集。所有可见说明使用中文，专有名词保留原文。

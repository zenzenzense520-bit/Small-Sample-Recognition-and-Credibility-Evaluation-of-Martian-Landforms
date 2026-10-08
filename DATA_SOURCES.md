# 公开数据来源与首轮研究记录

核验日期：2026-10-08

## 主数据：DoMars16k

- 发布记录：[Zenodo 4291940](https://doi.org/10.5281/zenodo.4291940)
- 数据论文：Wilhelm et al., “DoMars16k: A Diverse Dataset for Weakly Supervised Geomorphologic Analysis on Mars,” *Remote Sensing*, 2020, 12(23), 3981. [DOI](https://doi.org/10.3390/rs12233981)
- 许可：Zenodo/DataCite 记录标为 Creative Commons Attribution 4.0 International (CC BY 4.0)；复用和再发布应保留署名与来源。
- 规模：16,150 个 200×200 像素样本，来自 163 个 CTX 影像源景，15 种地貌类别。Zenodo 记录描述的官方划分比例为训练 70%、验证 20%、测试 10%。
- 发布文件：`data.zip` 为 127,649,007 bytes，Zenodo 文件记录 MD5 为 `6457e1fa5a685af059ed939ee2ec3eea`；另有约 969 MB 的 `models.zip`。首轮下载只取数据包，未下载预训练模型包。
- 本地位置：`data/raw/domars16k_data.zip`，解压目录 `data/raw/domars16k/data/`。原始下载包位于 Git 忽略的 `data/raw/`，不应提交版本库。
- 已完成核验：本地下载大小和 MD5 与 Zenodo 文件记录一致。接下来以真实清单核验影像数、类别分布、原始划分、源景数和跨划分重叠。

### 研究切口

这是最适合作为主实验的可直接监督分类基准，无需先申请或整理 TB 级原始轨道影像。Patch 文件名带有 CTX 产品编号以及 `CX`/`CY` 坐标，因此可以按源影像分组。原始划分可作为基线，但不能自动视作“未见过空间区域”的泛化测试；必须实测 train/val/test 的 CTX 源景重叠，再构造源景隔离对照。DoMars16k 上的结论限于该数据集的类别体系和 CTX patch 分布。

## NASA/PDS 原始 CTX 档案

- NASA/JPL PDS Imaging Node 的 [MRO 在线数据卷目录](https://pds-imaging.jpl.nasa.gov/volumes/mro.html)列有 CTX、HiRISE 与 MARCI 数据卷。
- 一个可访问的 CTX EDR 卷目录为 [mrox_4133](https://pds-imaging.jpl.nasa.gov/data/mro/ctx/mrox_4133/)。该卷索引显示 `aareadme.txt`、`catalog/`、`data/`、`document/`、`index/`、`voldesc.cat` 等目录/文件；MRO Release 60 页面将其列为 2021 年 6—8 月采集期间的 CTX EDR 数据卷之一。
- CTX PDS EDR 是仪器级原始档案，和 DoMars16k 的已裁切、已标注分类 patch 不是同一数据产品。它适合后续按源产品号追溯影像、读取标签/索引并做定性案例核查；本轮不批量抓取整卷原始影像。

## 补充候选：HiRISE

- NASA/JPL MRO 数据卷目录链接到 [HiRISE PDS 归档](https://hirise-pds.lpl.arizona.edu/PDS/)。
- HiRISE 影像分辨率、标签/地标任务与 CTX 的 DoMars16k 分类体系不同。作为独立数据或跨仪器迁移研究候选，不与 DoMars16k 标签直接拼接，也不能把跨仪器差异简单解释成空间域偏移。
- 是否引入 HiRISE 作为本项目实验，需要先核对其具体数据集版本、原始地标划分、增强样本关系和许可；主线不依赖该补充数据。

## 可复现获取与首轮分析步骤

1. 从 Zenodo 原始记录获取 `data.zip`，对照上述文件大小与 MD5；勿下载无关的大型预训练权重作为启动条件。
2. 解压到 `data/raw/domars16k/`，运行 `marsfewshot index-domars` 生成包含影像路径、类别、CTX 源景和原始 split 的清单。
3. 运行 `audit-manifest` 统计每组样本数、源景数、类别数和原始划分的源景交集；核对文件名解析率与图像解码完整性。
4. 先冻结源景级 train/val/test 清单，再在 train 内生成 5/10/20-shot 子集；同一 CTX 源景及其增强样本不得跨组。
5. 以原始数据划分作为可复现基准，以源景隔离划分作为主要泛化实验；报告 Macro-F1、平衡准确率、逐类召回率及按验证集温度缩放后的校准指标。

## 校验来源

Zenodo 文件列表 API：[https://zenodo.org/api/records/4291940/files](https://zenodo.org/api/records/4291940/files)。公开记录返回 `data.zip` 大小与 MD5；本地下载校验值与发布记录一致。NASA PDS 是原始 CTX 产品的官方存档入口，不代表 DoMars16k patch 本身由 NASA 直接标注或发布。

# 火星地貌小样本识别与可信性评价

本项目以申请书《顾及空间域偏移的火星地貌小样本识别与可信性评价》为基准，逐步构建可复现的 DoMars16k 实验流程。首要约束是按 CTX 源景分组，避免同一源景同时进入训练集、验证集和测试集。

## 当前阶段

本仓库提供 DoMars16k 数据索引、清单校验和源景隔离划分。DoMars16k 数据包从公开 Zenodo 记录下载，保存在 Git 忽略的 `data/raw/`；NASA PDS CTX 原始产品与 HiRISE 补充候选的数据来源和边界见 [DATA_SOURCES.md](DATA_SOURCES.md)。不要将大体积数据或派生影像提交到版本库。

训练、温度缩放、评估和可视化模块将基于已核验的真实数据结构逐步补齐。DoMars16k 是主数据；HiRISE 仅作为独立补充，不与 DoMars16k 强行合并标签。

## 环境

建议使用 Python 3.11。基础 CLI 仅依赖 Python 标准库；后续实验依赖按需安装：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[data,ml]"
```

## 数据清单格式

源景划分命令读取 UTF-8 CSV，必须包含以下列：

| 列 | 含义 |
| --- | --- |
| `path` | 影像路径；相对路径按清单文件所在目录解析 |
| `label` | 类别标签 |
| `scene_id` | 从 CTX 产品编号解析得到的源景分组标识 |

每行代表一张影像。路径和标签不得为空，清单内影像路径必须唯一。

## 快速开始

```powershell
python -m marsfewshot.cli index-domars data\raw\domars16k\data `
  --output data\processed\domars16k_manifest.csv
python -m marsfewshot.cli validate-manifest data\processed\domars16k_manifest.csv
python -m marsfewshot.cli audit-manifest data\processed\domars16k_manifest.csv
python -m marsfewshot.cli split-scenes data\processed\domars16k_manifest.csv `
  --output data\processed\domars16k_scene_split.csv `
  --seed 20260913
```

`index-domars`按 Zenodo 原始包的 train/val/test 与类别目录生成清单，并从图像文件名解析 CTX 源景编号；官方划分保存在 `split` 列，用于基准对照。影像路径相对清单所在目录写入。

`split-scenes` 采用源景级分组，生成约 70%/15%/15% 的 train/val/test 清单。由于源景不可拆分，实际样本比例可能与目标比例略有差异；程序会校验三组源景互不重叠且每个类别均出现在三组中，不满足时明确报错。正式实验应保存并冻结生成的清单，不能依据测试结果反复调整划分。

数据来源、许可、校验值及 NASA PDS 原始 CTX 目录入口见 [DATA_SOURCES.md](DATA_SOURCES.md)。

运行测试（使用 Python 标准库，无需额外测试依赖）：

```powershell
python -m unittest discover -s tests -v
```

## 研究约束

- 先完成样本/源景划分，再仅对训练样本做数据增强。
- K-shot 抽样只从训练集进行；计划规模为 5、10、20-shot，至少使用 5 个随机种子。
- 模型选择与温度缩放参数只使用验证集；测试集只用于最终评价。
- 主指标包含 Macro-F1、平衡准确率、各类召回率、ECE、Brier、NLL，以及风险—覆盖率曲线。
- HiRISE 的地标增强样本不视为独立地标；不同数据集不直接混合标签。
- 研究结论应报告均值、标准差、失败条件和适用边界，不预先承诺准确率阈值。

## 参考开源实现

- [DoMars 原作者 `thowilh/geomars`](https://github.com/thowilh/geomars)（MIT）提供论文复现的训练、评估和 CTX 地图推理流程，可作为监督分类基线及结果对照。其训练入口用 `ImageFolder` 读取预先整理的 train/val/test 目录，并依赖较旧的 Lightning/CUDA 环境；当前项目保留清单驱动和源景隔离，不直接搬用该数据入口或环境锁定。
- [PyTorch ProtoNet 实现](https://github.com/orobix/Prototypical-Networks-for-Few-shot-Learning-PyTorch)（MIT）的类别索引及可复现 episode sampler 是 K-shot 采样的设计参考。本项目的固定支持集采样器为独立实现，不复用其 episode 训练代码。
- [Martian Landform CNN](https://github.com/Mehjabin08/martian_landform_classification)（MIT）提供 DoMars16k 的轻量 CNN notebook 和预处理思路，适合作为后续低复杂度基线的参考；正式实验仍需使用本项目的 scene-disjoint 划分与验证/测试边界。

## K-shot 支持集

从已完成 scene-disjoint 划分的清单生成每类 K 个训练样本的支持集：

```powershell
python -m marsfewshot.cli sample-kshot `
  data\processed\domars16k_candidate_scene_split.csv `
  --output data\processed\support_5shot_seed20260913.csv `
  --shots 5 --seed 20260913
```

该命令严格只抽取 `split=train` 的图像；每类样本不足 K 个时会报错，不会回退到验证集或测试集。输出清单可作为后续 few-shot 基线的固定支持样本集合。采样器结构借鉴了 MIT 许可的 [PyTorch ProtoNet 实现](https://github.com/orobix/Prototypical-Networks-for-Few-shot-Learning-PyTorch)，但本项目采用独立实现：按既有类别清单一次性抽 K 个支持样本，不复用其 episode 训练代码。

## 目录结构

```text
.
├── data/
│   ├── raw/          # 本地原始数据，不提交版本库
│   └── processed/    # 清单、划分等派生数据，不提交版本库
├── outputs/          # 实验报告和图表，不提交版本库
├── src/marsfewshot/  # 项目代码
└── tests/            # 自动化测试
```

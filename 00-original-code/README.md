# PAMol 原文公开代码归档

## 归档范围

`source/` 为用户上传包中 `00_official_pamol/` 的原始公开代码副本，保持原始文件内容和目录结构。`SOURCE_SHA256SUMS.txt` 提供41个源码文件的校验清单。

## 审计口径

本目录记录作者公开实现中的 P0/P1 问题及对应文件位置。原文问题只作来源记录，不在 `00` 中修改，也不计入01–05新编写代码的缺陷统计。对00的验收项目为：

1. 原始源码是否完整隔离并保持字节一致；
2. 问题清单是否覆盖已确认问题，文件位置和行为描述是否准确。



## 原始公开仓库中的关键问题

论文对应的原始公开代码仓库存在影响方法复现和评价可信度的硬性问题，包括：HGNN 在每个 pocket 中随机初始化且没有训练；条件判别器没有执行对应优化器更新；公开 MCF 路径存在结构特征覆盖错误，默认融合方式与论文公式不一致；评价代码依赖未随仓库提供的 `MolCleaner`，并存在受体路径与 docking 缓存错配风险。以下问题清单列出具体文件位置、实际行为和影响。

## 问题清单

详细条目见 [`ORIGINAL_CODE_ISSUES.md`](ORIGINAL_CODE_ISSUES.md)，覆盖生成器/判别器 checkpoint、HGNN训练、MCF特征覆盖、数据路径、DDC分子表示、采样、MolCleaner、QVina缓存、Lipinski和设备适配等问题。

## 关键方法差异

- 论文正文的分子表示为 Morgan Fingerprint 与 LogP、TPSA、MW、HBA、HBD 五项理化性质，经 MLP 得到512维 `F_m`；公开 `encode.py` 使用 ChEMBL DDC 512维 latent。
- 论文描述空间 CA 超边和两层 HGNN；公开 `ProteinDataset.py` 还加入序列窗口边和特征相似度边，并在每个 pocket 内新建随机 HGNN。
- 论文 MCF 输出512维；公开 `crossfusion.py` 的代码路径与论文公式存在实现差异。
- 论文框架图提及 decoder；公开 GitHub 提供的是 DDC latent decoder，没有提供 Morgan+physchem `F_m` 到 SMILES 的 decoder 结构、训练代码和权重。
- 公开训练循环创建条件判别器优化器，但没有执行对应的 `step()`。
- 公开评价脚本的 HighAffinity 计算处于注释状态；本包05按论文指标定义单独实现该指标。

## 校验

在 `00-original-code/` 目录执行：

```bash
sha256sum -c SOURCE_SHA256SUMS.txt
```

41个文件全部显示 `OK` 即表示原始源码与清单一致。

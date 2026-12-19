# PAMol 复现与模块替换实验代码包

## 项目目标

本代码包将 PAMol 原始公开源码、论文正文基线、公开实现对照、端到端模块替换、交叉组合和统一评价分成独立目录。实验以 IJCAI 2025 论文方法为主线，同时保留作者公开 GitHub 仓库的 DDC 分子表示与解码路径作为独立对照。

论文对应的原始公开代码仓库存在影响方法复现和评价可信度的硬性问题：HGNN 在每个口袋处理中重新随机初始化且没有训练；条件判别器虽计算损失，但训练循环没有执行对应优化器更新；MCF 公开实现存在结构特征覆盖和默认融合路径与论文公式不一致的问题；评价代码依赖仓库未提供的 MolCleaner，且受体路径和 docking 缓存处理存在错配风险。问题位置、实际行为及影响见 `00-original-code/ORIGINAL_CODE_ISSUES.md`。因此，本项目以论文正文可核实的方法为 Paper 主线，并将公开仓库实际采用的 DDC 表示/解码单独保留作对照。

`00-original-code/source/` 保存用户提供的原始公开源码，保持原样。原文已有问题集中记录在 `00-original-code/README.md` 和 `00-original-code/ORIGINAL_CODE_ISSUES.md`；这些问题只属于原文实现审计，不计入 01–05 新代码缺陷。

## 目录结构

| 目录 | 内容 | 主要产物 |
|---|---|---|
| `00-original-code/` | 原文公开代码原样归档、问题清单、SHA256 校验 | 官方源码参照 |
| `01-paper-baseline/` | B0/E0 基线；Paper Morgan+physchem 主分支与 DDC 公开实现对照分支 | B0/E0 checkpoint、E0 条件、生成特征和 SMILES |
| `02-encoder-tests/` | E1–E8 端到端编码器替换 | 编码器 checkpoint、dev 采样结果 |
| `03-generator-tests/` | 固定 E0 条件的 G1–G6 端到端生成器替换 | 生成器 checkpoint、dev 采样结果 |
| `04-cross-tests/` | dev 选择、编码器与生成器交叉组合训练、最终 test 采样 | selection manifest、cross checkpoint、test 结果 |
| `05-evaluation/` | SMILES 解码结果整理、MolCleaner、QVina2.1、分子指标和汇总 | per-pocket、molecule、summary 指标 |
| `99-research/` | BWM-PAMol、World Model/MPC、多目标扩展 | 独立研究扩展 |

## 两套分子表示基线

### Paper：论文正文主分支

分子表示遵循论文 Section 2.4：

1. RDKit 计算 Morgan Fingerprint；
2. RDKit 计算 LogP、TPSA、MW、HBA、HBD 五项理化性质；
3. 拼接后通过 MLP 映射为512维 `F_m`；
4. 条件生成器在512维分子表示空间生成 `M_f`；
5. 使用本代码包新增的 latent-conditioned GRU decoder 将 `F_m` 映射为 SMILES；
6. SMILES 进入统一评价流程。

论文未给出 Morgan radius、bit length 和512维投影 MLP 的具体层宽。本代码默认 radius=2、2048 bits、`MLP(2053→1024→512)`，配置写入 feature metadata 和训练记录。

论文与公开 GitHub 均未提供 Morgan+五项理化性质512维表示到 SMILES 的 decoder 结构、训练代码、目标函数细节或权重。本代码包补充 `train_paper_decoder.py`、GRU decoder 和解码工具，使 Paper 分支形成可执行的 SMILES 生成链。该 decoder 的架构与训练方案单独标记为补充工程实现，来源和训练细节见 `01-paper-baseline/PAPER_DECODER_NOT_IN_ORIGINAL.md`。

### DDC：公开 GitHub 实现对照分支

公开仓库实际使用预训练 ChEMBL DDC 将 SMILES 编码为512维 latent，生成后由 DDC decoder 还原 SMILES；论文 Section 2.4 描述的则是 Morgan Fingerprint 与 LogP、TPSA、MW、HBA、HBD 五项理化性质拼接后经 MLP 映射得到分子表示。两者在分子表示和解码路径上存在实质差异。与此同时，论文对应的原始公开代码仓库还存在 HGNN 未训练、条件判别器未执行优化更新、MCF 实现与论文公式不一致、评价依赖未随仓库提供的 MolCleaner 等硬性问题，具体位置和影响见 `00-original-code/ORIGINAL_CODE_ISSUES.md`。本项目将论文正文描述的 Morgan+physchem 作为 Paper 主分支，并将公开仓库实际使用的 DDC 表示与 DDC decoder 保留为独立对照。

Paper 与 DDC 的分子表示空间、decoder 和训练来源分别记录，实验结果按分支独立汇报。

## 蛋白质端主流程

Paper 基线按照论文方法组织蛋白质口袋表示：

1. 从 PDB/DSSP 提取残基节点特征、CA 坐标和氨基酸序列；
2. 依据 CA 原子距离 `D_ij < 5 Å` 构建空间超边，排除 `i=j`；
3. HGNN 进行两层超图卷积，保留残基级结构表示；
4. ProteinBERT 提取残基级768维序列表示；
5. MCF 对齐结构/序列残基表示，计算外积交叉矩阵、局部 CNN、全局线性映射和 Hadamard 分支；
6. 将融合特征映射为512维口袋条件 `F_p`。

34维残基属性采用公开 `ProteinDataset.py` 的字段构成：8维 DSSP 状态、RASA/Phi/Psi 三项数值、20维氨基酸 one-hot、3维氨基酸化学属性。论文未逐项列出该34维字段。论文未指定超边权重数值，本实现采用单位权重 `W=I`。公开代码额外的序列窗口边和特征相似度边保留在 `--hypergraph-mode public_code`，Paper 默认使用论文正文的空间超图。

ProteinBERT 使用 TAPE `ProteinBertModel.from_pretrained("bert-base")`，保留逐残基768维输出。论文未提供精确 checkpoint hash、tokenizer 版本及512隐藏维到768输出维的具体映射配置；相关实现信息写入特征 metadata。

## 四部分实验设计

### 第一部分：原始基线 B0/E0

- **B0**：三层条件 MLP 生成器，512维噪声与512维口袋条件拼接后生成512维分子特征。
- **E0**：HGNN + ProteinBERT + 论文公式版 MCF，输出512维口袋条件。
- **判别器**：无监督 D 与监督 SD；两套参数分别优化。
- **Paper 分支**：Morgan+五项理化性质作为真实分子特征，使用新增 Paper GRU decoder。
- **DDC 分支**：固定 ChEMBL DDC 512维 latent、公开 DDC decoder、数据划分和统一评价流程。
- **训练设置**：论文报告2000 epochs、batch size 64、learning rate 1e-4、Adam；未明确的优化器参数在配置文件中记录。

### 第二部分：编码器替换 E1–E8

| 编号 | 模块 | 替换分支 |
|---|---|---|
| E1 | GCN | HGNN结构分支 |
| E2 | GAT | HGNN结构分支 |
| E3 | GraphSAGE | HGNN结构分支 |
| E4 | EGNN | HGNN结构分支 |
| E5 | ESM-2 | ProteinBERT序列分支 |
| E6 | ProtT5 | ProteinBERT序列分支 |
| E7 | BiLSTM | ProteinBERT序列分支 |
| E8 | Transformer Encoder | ProteinBERT序列分支 |

E1–E8 固定 B0 生成器；替换编码器与 MCF 参与端到端训练；D/SD 继续训练。E1–E4 保持 ProteinBERT 序列特征固定，E5–E8 保持从 E0 初始化的 HGNN 结构分支固定。当前 E1–E8 完整 SMILES 评价链使用 DDC 分子表示分支。

### 第三部分：生成器替换 G1–G6

| 编号 | 模型 | 训练目标 |
|---|---|---|
| G1 | Deep MLP | WGAN-GP + D/SD |
| G2 | Residual MLP | WGAN-GP + D/SD |
| G3 | Transformer Generator | WGAN-GP + D/SD |
| G4 | Conditional VAE | Reconstruction + β·KL |
| G5 | Conditional DDPM | Noise-prediction MSE |
| G6 | Conditional Flow Matching | Velocity MSE |

G1–G6 固定 E0 的512维条件输入。G1–G3 采用 WGAN-GP 和 D/SD；G4–G6 采用各自生成范式对应的目标函数。不同生成目标的 loss 分别记录，不按 loss 数值直接排序。当前 G1–G6 完整 SMILES 评价链使用 DDC 分子表示分支。

### 第四部分：交叉组合

1. E1–E8、G1–G6 与 E0/B0 在同一 dev pocket 集合、attempt budget、seed 和评价协议下比较；
2. `select_dev.py` 只读取 dev 评价结果，选择编码器和生成器；
3. `train_cross.py` 对选定组合进行联合微调，默认使用 train+dev；
4. 固定最终 checkpoint 后，由 `sample_test.py` 读取 test split 进行最终评价。

当前交叉组合的运行配置使用 DDC 分支；Paper Morgan+physchem 分支使用 01 中新增的 GRU decoder。两套分子表示分别使用对应的解码器和评价配置，实验结果按分支独立汇报。

## 数据划分与控制变量

- B0/E0、E1–E8、G1–G6 的主实验共用 `coord_ok=True` 的 train/dev pocket 子集。
- E4 使用真实 CA 坐标；共同子集规则同时应用于所有主实验。
- 每个 dev 运行记录 `pdb_path`、`key`、`group`、`train_row_hash`、坐标子集和 pocket fingerprint。
- dev 选择脚本逐项核对 pocket 身份、attempts、seed、条件模式和数据版本。
- test 数据不参与编码器/生成器选择、超参数选择和 early stopping；交叉组合 checkpoint 固定后再进行最终 test 评价。

## 采样、解码与评价

DDC 官方协议：每个 pocket 每轮生成25,600个 latent，DDC `temp=0` 解码，保留 RDKit 可解析且 `20 < len(SMILES) < 120` 的结果；达到至少100个有效 SMILES 后保留完整最后一批，不做去重。

Paper 分支使用新增 GRU decoder 将512维 `F_m` 解码为 SMILES，再进入同一评价器。Paper decoder 的 dev token CE、valid rate、canonical exact-match 与后续分子评价分别记录。

统一评价包含：Validity、Uniqueness、QED、SA、LogP、Lipinski、Diversity、QVina2.1 Vina、HighAffinity 和生成时间。Validity 的分母统一为实际送入 decoder 的生成向量数：Paper 分支统计生成的512维 `F_m`，DDC 分支统计生成的512维 DDC latent；每次生成向量计一次尝试，decoder 未返回有效 SMILES 的尝试仍计入分母。分子有效性统一要求非空 SMILES 可被 RDKit 解析且满足 `20 < len(SMILES) < 120`。评价器优先从逐 pocket `sampling_manifest.json` 读取真实尝试数，没有 manifest 时必须显式提供固定预算 `--attempts-per-row`，不从 SMILES 文件条数反推。QVina 使用126 Å box、exhaustiveness=16；缓存键包含受体、canonical SMILES 和对接工具/参数信息；对接失败单独记录。Lipinski 同时报告公开实现值和修正值。HighAffinity 按生成分子 Vina 小于参考 pocket 配体 Vina 均值的比例计算。

## 运行顺序

1. 准备 CrossDocked train/dev/test CSV、PDB、DSSP、TAPE residue embeddings 和图缓存；
2. 编码分子，分别建立 `paper` 或 `ddc` 数据目录；
3. Paper 分支先运行 `train_paper_decoder.py`，再训练 B0/E0；DDC 分支直接训练 B0/E0；
4. 从 DDC B0/E0 导出 E0 条件，运行 E1–E8 和 G1–G6；
5. 对 E/G 的 dev 结果运行 `select_dev.py`，再运行 `train_cross.py`；
6. 固定模型后运行最终 test 采样和 `05-evaluation`。

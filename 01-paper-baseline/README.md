# 01 — PAMol B0/E0 基线：论文方法版与公开仓库版

本目录明确提供两条分子表示分支。**主方法分支默认按 IJCAI 2025 论文正文的 Morgan Fingerprint + 五项理化性质实现；DDC 分支单独对应公开 GitHub 仓库的实际实现。两者分别对应论文正文方法路径与公开仓库实现路径。**

论文：Lin et al., *PAMol: Pocket-Aware Drug Design Method with Hypergraph Representation of Protein Pocket Structure and Feature Fusion*, IJCAI 2025, Sections 2.1–2.5, https://www.ijcai.org/proceedings/2025/0839.pdf

## 1. 两套分子表示代码

### A. `paper`：论文正文分子表示（默认、主基线）

论文 Section 2.4 明确描述：

- Morgan Fingerprint：分子拓扑结构特征，记为 `M_s`。
- RDKit 五项理化性质：LogP、TPSA、MW、HBA、HBD，记为 `M_p`。
- 将 `M_s` 与 `M_p` 拼接，再经 MLP 映射得到 512 维 `F_m`。

代码位置：

- `encode_molecules_paper.py`
- `pamol_baseline/molecule_representations/paper_morgan_physchem.py`
- `pamol_baseline/models.py::PaperMoleculeProjector`

运行：

```bash
export PYTHONPATH="$PWD/01-paper-baseline:$PYTHONPATH"
python 01-paper-baseline/encode_molecules_paper.py \
  --csv /path/to/final_filtered_train.csv \
  --out /path/to/train_morgan_physchem.npy \
  --smiles-column smiles --radius 2 --n-bits 2048
```

编码器先输出原始拼接向量 `[N, 2048+5]`。`PaperMoleculeProjector` 按论文所述使用 MLP 投影到 512 维 `F_m`。本实现明确采用 `input→1024→512 + ReLU`；论文没有给出 MLP 的层数/隐藏宽度。该 projector 与补充 SMILES decoder 在第一阶段联合预训练：projector 将 Morgan+五项理化性质映射到512维 `F_m`，GRU decoder 以 teacher-forcing 自回归 token cross-entropy 重建对应 SMILES。第二阶段训练 B0/E0 时，从 decoder checkpoint 加载完全相同的 projector（包括描述符标准化统计量）并冻结其参数；真实分子特征经该冻结 projector 映射为 `F_m`，生成器直接在同一512维空间生成分子表示。GRU decoder 在 GAN 训练期间保持冻结且不参与对抗损失，只在采样推理时把生成的 `F_m` 解码为 SMILES。这样可避免 GAN 更新 projector 后，生成向量与 decoder 已学习的输入空间发生漂移。五项连续描述符使用 decoder 训练集统计量标准化，Morgan bits 保持0/1。

**论文没有给出 Morgan radius、bit length，也没有给出 MLP 的具体层数和隐藏维度。** 本代码采用 radius=2、n_bits=2048 和 `MLP(2053→1024→512)`，并将这些工程配置写入编码元数据和训练 `run_config.json`。

### B. `ddc`：公开 GitHub 仓库的分子表示对照

公开仓库实际使用 ChEMBL 预训练 DDC 的512维 latent，并通过 DDC decoder 将 latent 解码成 SMILES；论文 Section 2.4 描述的是 Morgan Fingerprint 与 LogP、TPSA、MW、HBA、HBD 五项理化性质拼接后经 MLP 映射得到分子表示，两者在分子表示和解码路径上存在实质差异。

论文对应的原始公开代码仓库还存在影响复现的硬性问题：HGNN 在每个 pocket 处理中重新随机初始化且没有训练；条件判别器的损失虽被计算，但训练循环没有执行对应优化器更新；公开 MCF 路径存在结构特征覆盖错误，默认融合方式也与论文公式不一致；评价代码依赖仓库未提供的 `MolCleaner`，并存在受体路径和 docking 缓存错配风险。具体文件位置、实际行为和影响见 `00-original-code/ORIGINAL_CODE_ISSUES.md`。本项目以论文正文描述的 Morgan+physchem 作为 Paper 主分支，同时将公开仓库实际采用的 DDC 表示与 DDC decoder 保留为独立对照；DDC 分支的蛋白质编码与融合模块按本项目的论文方法主线实现。

代码位置：

- `encode_molecules_ddc.py`
- `pamol_baseline/molecule_representations/ddc_latent.py`
- `encode_molecules.py` 作为 DDC 编码入口

运行：

```bash
export PYTHONPATH="$PWD/01-paper-baseline:$PYTHONPATH"
python 01-paper-baseline/encode_molecules_ddc.py \
  --csv /path/to/final_filtered_train.csv \
  --ddc-root ./00-original-code/source \
  --out /path/to/train_ddc_latents.npy --model-version chembl
```

DDC 分支使用 raw 512 维 latent，不做 z-score，并可继续使用公开 DDC decoder。它是**公开仓库实现对照**，不是论文正文分子表示分支。

### C. 两个分支如何装配数据

两种分支都使用 residue-level ProteinBERT 特征和相同的蛋白口袋图缓存。

先编码蛋白序列（每个氨基酸保留一个 768 维 token 表征）：

```bash
python -m pamol_baseline.encode_proteins \
  --csv /path/to/final_filtered_train.csv \
  --out /path/to/proteinbert_train_residue.npz \
  --sequence-column pdb_sequence --device cuda
```

`paper` 分支装配：

```bash
python -m pamol_baseline.assemble_rows \
  --split train --csv /path/to/final_filtered_train.csv \
  --molecule-representation paper \
  --mol-features /path/to/train_morgan_physchem.npy \
  --ps /path/to/proteinbert_train_residue.npz \
  --graph-root /path/to/GRAPH_ROOT --out /path/to/DATA_ROOT \
  --dev-groups-json /path/to/dev_split.json
```

`ddc` 分支装配：

```bash
python -m pamol_baseline.assemble_rows \
  --split train --csv /path/to/final_filtered_train.csv \
  --molecule-representation ddc --latent /path/to/train_ddc_latents.npy \
  --ps /path/to/proteinbert_train_residue.npz \
  --graph-root /path/to/GRAPH_ROOT --out /path/to/DATA_ROOT \
  --dev-groups-json /path/to/dev_split.json
```

最终测试集必须使用相同的 molecule representation、同样的编码配置和 residue-level ProteinBERT 编码；测试数据只在模型选择结束后装配。

## 2. 蛋白质编码与融合：按论文正文组织

### 2.1 超图

论文 Section 2.1 定义空间超边：每个残基 i 对应一个超边，CA 距离 `D_ij < 5 Å` 的其他残基 j 加入该超边，且 `i != j`。本目录预处理默认 `--hypergraph-mode paper`，只建立这组空间超边；对角权重矩阵 `W` 的具体数值未在论文中给出，因此使用单位权重 `W=I`。

```bash
python -m pamol_baseline.preprocess_pdb \
  --csv /path/to/final_filtered_train.csv --pdb-root /path/to/crossdock_root \
  --out-dir /path/to/GRAPH_ROOT/train --pdb-column pdb_path \
  --index-column feat_row --dssp-executable mkdssp --hypergraph-mode paper
```

`--hypergraph-mode public_code` 才会使用公开仓库额外的序列窗口边和特征相似度边。Paper 正文基线默认使用 `paper` 模式；`public_code` 模式用于公开实现对照。

### 2.2 HGNN、ProteinBERT 与 MCF

- HGNN：两层超图卷积，保留每个残基的 768 维结构表示。论文同时提到 average pooling，但又把 `P_h`、`P_s` 定义为按残基排列的矩阵，并在 MCF 中使用第 i 行交互；本实现为遵循残基级 MCF，保留节点输出，在 MCF 后对 residue-level fused features 做 masked mean。该池化位置属于对论文表述的明确解释。
- ProteinBERT：使用 TAPE `ProteinBertModel.from_pretrained('bert-base')` 和 IUPAC tokenizer，去除首尾特殊 token，保留每个残基的 768 维序列表示。
- MCF：结构/序列模态共享 Eq.(4)-(5) 的线性投影；对齐每个残基 i 的结构/序列表示，按 Eq.(6) 构造 `C_i = h_i ⊗ s_i`；局部分支为 Conv + Pooling，global 分支为 `Linear(flatten(C_i))`，scalar 分支为 Hadamard product + MLP；按 Eq.(9) 经两层 MLP 得到残基级融合表示，再 masked-mean 得到 pocket 的 512 维 `F_p`。

实现文件：`models.py::PaperHGNN`、`models.py::PaperMCF`。MCF 对 residue cross matrices 分块计算以限制临时显存，但仍保留完整 768×768 外积和 full-rank global Linear，不使用低秩近似。

## 3. B0、D/SD 与训练

Paper 分支采用两个连续阶段，projector 与 decoder 的训练边界固定如下：

- **阶段A：分子表示与 SMILES 解码预训练。** `train_paper_decoder.py` 联合优化 `PaperMoleculeProjector` 和两层 GRU decoder；输入为 Morgan+五项理化性质，目标为对应 SMILES token 序列，损失为 teacher-forced autoregressive cross-entropy。只使用与 B0/E0 完全相同的 `coord_ok=True` train/dev pocket 子集；dev 用于 decoder checkpoint 选择，test 不参与训练或选择。
- **阶段B：条件分子生成训练。** B0/E0 训练从阶段A checkpoint 加载 projector，并冻结其全部参数及标准化统计量。D/SD 的真实样本输入是冻结 projector 输出的真实分子 `F_m`；生成器输出同一512维空间中的 fake `F_m`。GRU decoder 不进入 GAN 计算图、不参与 GAN 优化，保持冻结，仅在生成后解码时使用。
- **一致性约束。** B0/E0 checkpoint 保存 projector state；采样时核对其与 decoder checkpoint 中的 projector state 完全一致。训练数据仅保留出现在 decoder train manifest 中的分子，确保 GAN 学到的真实 `F_m` 分布与 decoder 的训练输入空间一致。Decoder 预训练、B0/E0 训练和后续 E/G 主实验使用同一 `coord_ok=True` train/dev 口袋子集。

B0 使用三层条件 MLP：`Linear(1024,512) + LeakyReLU`、`Linear(512,256) + BatchNorm1d(eps=0.8) + LeakyReLU`、`Linear(256,512)`。首个隐藏块不含 BatchNorm，与公开 `C_Generator` 的首块 `normalize=False` 一致；512维噪声与512维口袋条件拼接后输入生成器。

无监督 D 的结构为 `512→512→256→1`；监督 SD 将512维分子特征与512维口袋条件拼接，结构为 `1024→512→256→1`。训练按论文 Eq.(13) 组合 D/SD 分数并加入 gradient penalty，D 与 SD 使用独立优化器；生成器更新阶段冻结 D/SD 参数。论文未完整给出各隐藏层宽度和所有优化器超参数，当前配置在 `run_config.json` 中记录。

Paper 分支先按第4节训练补充 SMILES decoder，再启动 B0/E0：

```bash
python train_paper_decoder.py \
  --data-root /path/to/DATA_ROOT_PAPER \
  --out ./runs/PaperMorganSmilesDecoder \
  --epochs 100 --batch-size 128 --lr 1e-3

python -m pamol_baseline.train \
  --data-root /path/to/DATA_ROOT_PAPER --graph-root /path/to/GRAPH_ROOT \
  --molecule-representation paper \
  --paper-decoder-checkpoint ./runs/PaperMorganSmilesDecoder/best_decoder.pt \
  --out ./runs/B0_E0_Paper --epochs 2000 --batch-size 64 --lr 1e-4
```

公开仓库 DDC 对照：

```bash
python -m pamol_baseline.train \
  --data-root /path/to/DATA_ROOT_DDC --graph-root /path/to/GRAPH_ROOT \
  --molecule-representation ddc --out ./runs/B0_E0_DDC \
  --epochs 2000 --batch-size 64 --lr 1e-4
```

两种数据目录中的 `rows_v2.npz` 必须与对应分支一致：`paper` 有 `mol_features`，`ddc` 有 `latent`；两者都有 object array `ps`，其中每一行是 `[L_i,768]` 的 residue-level ProteinBERT 特征。训练/验证 pocket 使用统一 `coord_ok=True` 子集。

## 4. Morgan+physchem 到 SMILES 的补充 Decoder（原文没有提供）

**重要来源说明：原始 PAMol 论文和公开 GitHub 仓库都没有提供 Morgan Fingerprint + 五项理化性质 512维表示到 SMILES 的 decoder 网络结构、训练代码、训练目标细节或对应权重。** 论文 Figure 1(d)/Section 2.5 只在整体流程中画出/提及 Decoder；公开仓库实际提供的是 DDC latent decoder。DDC decoder 的输入空间对应 DDC latent；Paper Morgan+physchem 分支使用本包新增的 GRU decoder。

为使论文正文的分子表示分支能够形成可评价的 SMILES，本整理包新增了一个**补充性工程 decoder**。该模块为本代码包新增实现，来源、结构和训练配置在 `PAPER_DECODER_NOT_IN_ORIGINAL.md` 中单独记录。详细来源边界见 `PAPER_DECODER_NOT_IN_ORIGINAL.md`。其训练代码为 `train_paper_decoder.py`，模型为 `pamol_baseline/molecule_decoding/smiles_decoder.py::MorganPhyschemSmilesDecoder`。

### 4.1 补充 Decoder 的实现

1. 输入：与论文分子表示相同的 Morgan Fingerprint + LogP、TPSA、MW、HBA、HBD。
2. 表示投影：`PaperMoleculeProjector` 将原始特征投影到512维 `F_m`。Morgan bits 保持0/1；五项连续描述符使用 decoder 训练分子拟合的均值/标准差标准化。
3. 序列解码器：两层 GRU；token embedding 256维、hidden 512维。512维 `F_m` 同时用于初始化 GRU hidden state，并在每个解码步与 token embedding 拼接。
4. 训练目标：teacher-forcing 自回归 SMILES token cross-entropy。
5. 训练数据：只读取 `rows_v2.npz` 的既有 train/dev 划分；训练集按 canonical SMILES 去重，dev 中与 train 完全相同的 canonical SMILES 从 decoder train 中剔除；test 数据完全不读取。train/dev 非重叠有效分子数量不足时，脚本会终止并报告数据划分问题；test 数据始终保留为最终评价集。
6. 验证：dev token cross-entropy、greedy decode valid rate、canonical exact-match。best checkpoint 按 dev token CE 保存。
7. 基线 GAN 训练：先完成 decoder 预训练，再加载其 projector 并冻结；GAN 训练只使用 decoder 训练清单中的分子，保证生成器学习的 `F_m` 空间与 decoder 输入空间一致。

以上网络结构、超参数（GRU层数、hidden/embedding维度、dropout、优化器、epoch等）、tokenizer、训练目标和训练流程均为本整理包的明确工程补充，不是论文或公开 GitHub 提供的原始配置。Morgan radius=2、2048 bits 等仍是论文未指定的实现选择。Morgan 指纹本身存在碰撞且默认不编码手性，因此该 decoder 是近似的条件生成/重建模型，不保证一一逆映射或完全恢复原始 SMILES。

### 4.2 训练命令

先准备 `rows_v2.npz`（`molecule_representation=paper`，含 `mol_features`、`smiles`、`is_dev` 和特征 metadata），然后在本目录执行：

```bash
python train_paper_decoder.py \
  --data-root /path/to/DATA_ROOT_PAPER \
  --out ./runs/PaperMorganSmilesDecoder \
  --epochs 100 --batch-size 128 --lr 1e-3 \
  --embedding-dim 256 --hidden-dim 512 --num-layers 2 \
  --max-length 160 --patience 12
```

输出 `best_decoder.pt`、`last_decoder.pt`、`decoder_config.json` 和 `history.json`。该训练会同时优化 `PaperMoleculeProjector` 与 GRU decoder。

随后训练 Paper B0/E0。**必须使用同一份 `rows_v2.npz`**：

```bash
python -m pamol_baseline.train \
  --data-root /path/to/DATA_ROOT_PAPER \
  --graph-root /path/to/GRAPH_ROOT \
  --molecule-representation paper \
  --paper-decoder-checkpoint ./runs/PaperMorganSmilesDecoder/best_decoder.pt \
  --out ./runs/B0_E0_Paper \
  --epochs 2000 --batch-size 64 --lr 1e-4
```

GAN 阶段会加载 decoder 训练好的 projector 并冻结它；训练集仅保留 decoder 训练清单中的分子。这样 GAN 生成的512维向量与后续 decoder 使用同一个固定映射。

### 4.3 Paper 分支采样与解码

```bash
python -m pamol_baseline.sample \
  --checkpoint ./runs/B0_E0_Paper/best.pt \
  --data-root /path/to/DATA_ROOT_PAPER \
  --graph-root /path/to/GRAPH_ROOT \
  --paper-decoder-checkpoint ./runs/PaperMorganSmilesDecoder/best_decoder.pt \
  --out ./runs/B0_E0_Paper_test \
  --batch-attempts 25600 --target-valid 100 --max-rounds 20
```

也可以单独解码已有的 `[N,512]` 生成特征：

```bash
python decode_paper_features.py \
  --decoder-checkpoint ./runs/PaperMorganSmilesDecoder/best_decoder.pt \
  --input ./generated_Fm.npy --out ./generated_smiles.json
```

`sample_fixed.py` 的 Paper 模式同样需要 `--paper-decoder-checkpoint`，并输出 `molecule_features_512d.npy` 与对齐的 `smiles.json`。

### 4.4 与 DDC 对照版的边界

- `paper` 分支：Morgan+五项理化性质 → 512维投影 → 条件 GAN → **本整理包新增的 GRU decoder** → SMILES。它是“按论文正文分子表示 + 补充 decoder”的可运行工程版本。
- `ddc` 分支：ChEMBL DDC 512维 latent → 条件 GAN → **公开仓库的 DDC decoder** → SMILES。它是公开 GitHub 实现对照，不是论文正文 Morgan 表示。
- 两个分支分别记录表示空间、decoder 来源和训练配置，结果按分支独立汇报。
- E1–E8、G1–G6 和交叉组合当前仍以 DDC 分支作为完整 SMILES 评价基线；这些替换结果对应 DDC 分支；Paper Morgan 分支当前覆盖 B0/E0 基线及补充 decoder。

## 5. 论文没有完整公开的细节及本代码采用的明确实现选择

以下列出论文明确给出的设置与本代码采用的补充实现选择：

| 项目 | 论文提供的信息 | 本代码的明确处理 |
|---|---|---|
| HGNN 隐藏维/激活/dropout | 给出两层超图卷积思想，未完整列出隐藏维和 dropout | 34→256→768，ReLU，第一层后 dropout=0.5 |
| 34维残基输入特征 | 说明 HGNN 输入节点特征矩阵，未列出34维字段 | 采用公开 `ProteinDataset.py` 的 8 DSSP + 3 数值 + 20 AA + 3 化学属性 |
| 超边权重 W | 只定义对角权重矩阵 | 单位权重 W=I |
| Morgan radius / bits | 未给具体数值 | radius=2、2048 bits，可由命令行修改并写入 metadata |
| 理化性质归一化 | 未说明是否归一化 | 补充 decoder 训练时仅对五项连续描述符做 train-only 标准化；Morgan bits 保持二值 |
| F_m 的512维映射 | 说明使用 MLP，未给层数和隐藏维度 | 两层 MLP：input→1024→512 + ReLU；1024为工程选择 |
| ProteinBERT 权重版本 | 指明预训练 ProteinBERT，并报告12层、隐藏层512、8头，最终表示768维 | 使用公开 TAPE `bert-base` checkpoint 输出残基级768维；论文没有给出具体 checkpoint/hash，且正文所列512隐藏维与768输出维的映射细节不完整 |
| MCF CNN/Pooling细节 | 给出 Conv、Pooling、Linear、MLP 关系 | 采用两层 kernel=5 Conv、MaxPool=2、8通道；Eq.(9)采用768→768→512两层MLP；具体通道和隐藏宽度属于工程选择 |
| 残基级 MCF 输出如何汇聚为 pocket F_p | 公式给出每行交互和最终512维，但未明确最后汇聚细节 | 对有效残基的512维 MCF 输出做 masked mean |
| Generator/D/SD 的隐藏层宽度 | 说明 Generator 为三层网络并给出双判别器损失，未完整列出全部隐藏层宽度 | Generator 与 D/SD 采用当前代码中明确列出的 MLP 宽度，记录为实现选择 |
| λ_gp、n_critic、Adam betas | 给出梯度惩罚项、Adam、lr=1e-4、batch=64、2000 epochs；未完整给出这些超参 | 当前默认 λ_gp=10、n_critic=5、betas=(0.5,0.999)，均在 config 中显式记录 |
| Decoder | 只说明存在 decoder | 原文没有提供 Morgan+physchem decoder 结构/训练/权重；本包新增 latent-conditioned GRU 作为补充工程实现，并标注为本代码包的补充工程实现 |
| Dev split / checkpoint 选择 | 论文报告 train/test，没有给 dev 选择协议 | 从训练集按 pocket group 另留 dev，用于模型选择，不使用 test 调参 |

## 6. 蛋白质序列编码器的版本说明

论文 Section 2.2 指定预训练 ProteinBERT，并写明12层、隐藏层512、8个注意力头，最终得到每残基768维特征；但论文没有给出具体预训练 checkpoint、tokenizer 版本、checkpoint hash，也没有解释512维隐藏表示到768维输出的具体投影。当前代码采用公开仓库使用的 TAPE `ProteinBertModel.from_pretrained("bert-base")`，保留每个残基的输出并去除首尾特殊 token。这一做法遵循“预训练 ProteinBERT + residue-level 768维特征”的方法要求，但具体 checkpoint 和未公开层配置作为本实现的来源信息记录在 metadata 中。

## 7. 评价

`05-evaluation` 的 SMILES 清洗、RDKit 性质、QVina2.1 等评价要求输入真实 SMILES。DDC 分支使用公开 DDC decoder；Paper 分支使用本包新增的 GRU decoder。`sample.py` 的 DDC 模式输出 `.latent`，Paper 模式输出 `.smiles.json`；05统一评价均可读取。两个 decoder 分别对应各自的表示空间；评价元数据记录 decoder 来源，结果按分支汇报。

## 8. MCF 资源开销说明

论文公式中的 `F_global = Linear(flatten(C_i))`，在 `d=768` 时对应 `Linear(768×768,768)`，约4.53亿权重参数（FP32权重约1.8 GB；训练梯度和 Adam 状态还会额外占用显存/内存）。本实现保留 full-rank 映射，没有用低秩近似替代。论文报告 batch size 64。实际训练时根据目标设备显存配置 batch size；若采用低秩映射，则作为独立模型变体记录其结构和结果。

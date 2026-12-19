# Paper Morgan+Physchem → SMILES Decoder：原文未提供的模块

## 来源核对

PAMol 论文 Figure 1(d) 和 Section 2.5 提及 Decoder，但没有公开 Morgan Fingerprint + 五项理化性质512维表示到 SMILES 的 decoder 网络结构、训练代码、训练目标细节或对应权重。作者公开 GitHub 仓库提供的是 DDC latent decoder，其输入空间为 ChEMBL DDC latent。

本代码包新增 Paper SMILES decoder，为论文正文分子表示增加可执行的 SMILES 输出链。该模块属于补充工程实现，模型结构、训练方案和权重均由本代码包独立提供。

## 本包新增实现

- `pamol_baseline/molecule_decoding/smiles_decoder.py`：Morgan+physchem 512维 latent 条件 GRU decoder。
- `train_paper_decoder.py`：projector 与 decoder 的 teacher-forcing 训练代码。
- `decode_paper_features.py`：对生成的 `[N,512]` `F_m` 特征进行 SMILES 解码。
- `pamol_baseline/molecule_decoding/checkpoint.py`：checkpoint 加载和 projector 一致性检查。

架构和训练配置采用以下工程设置：Morgan bits 保持二值；五项连续描述符按 decoder train molecules 的统计量标准化；两层 MLP（输入→1024→512，ReLU）投影到512维；两层 GRU、256维 token embedding、512维 hidden；latent 同时初始化 GRU hidden 并在每个 token 步拼接；训练目标为 teacher-forced token cross-entropy。训练数据使用与 B0/E0 相同的 `coord_ok=True` pocket train/dev 子集，按 canonical SMILES 去重，并从 decoder train 中移除 train/dev canonical SMILES 重叠；test split 不参与 decoder 训练和验证。

## 训练顺序

1. 使用 `encode_molecules_paper.py` 生成 Morgan+五项描述符。
2. 使用 `assemble_rows.py --molecule-representation paper` 构建 `rows_v2.npz`。
3. 运行 `python train_paper_decoder.py --data-root DATA_ROOT --out RUN_DIR`。
4. 使用 `RUN_DIR/best_decoder.pt` 训练 Paper B0/E0：`pamol_baseline.train --molecule-representation paper --paper-decoder-checkpoint RUN_DIR/best_decoder.pt`。
5. 使用同一 decoder checkpoint 运行 Paper 采样或 `decode_paper_features.py`。

GAN 阶段加载并冻结 decoder 训练得到的 projector，训练分子限定在 decoder train 清单中，使 GAN 输出的512维向量与 decoder 输入空间一致。

## 表示性质与评价记录

Morgan fingerprint 使用有限半径子结构，默认 `include_chirality=False`，因此同一分子特征可能对应多个 SMILES。该 decoder 学习的是 `F_m` 到 canonical SMILES 的近似映射。实验记录包括 dev token CE、valid rate、canonical exact-match，以及生成分子的有效率和药物评价指标。

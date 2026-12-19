# 02 — 编码器替换（E1–E8，端到端训练）

本目录实现 E1–E8 的端到端编码器替换。**B0 生成器固定**；替换编码器和 MCF 通过固定生成器接收下游对抗反馈，D/SD 继续训练。每个 E 实验都从同一个 B0/E0 基线 checkpoint 独立初始化：加载相同的 B0 生成器、D 判别器、SD 条件判别器和 E0 的 MCF 权重；B0 生成器在该实验中冻结，D/SD 分别复制后独立优化，MCF 与被替换编码器按各自实验设置训练。不同 E 实验之间不共享训练后的 D/SD 权重，避免实验顺序影响对照结果。

## 1. 编码器定义

| 编号 | 替换模块 | 替换位置 | 保持不变的另一模态 |
|---|---|---|---|
| E1 | GCN | HGNN结构分支 | TAPE ProteinBertModel序列特征 |
| E2 | GAT | HGNN结构分支 | TAPE ProteinBertModel序列特征 |
| E3 | GraphSAGE | HGNN结构分支 | TAPE ProteinBertModel序列特征 |
| E4 | EGNN | HGNN结构分支 | TAPE ProteinBertModel序列特征 |
| E5 | ESM-2 | 序列分支 | 从E0初始化并冻结的原始HGNN |
| E6 | ProtT5 | 序列分支 | 从E0初始化并冻结的原始HGNN |
| E7 | BiLSTM | 序列分支 | 从E0初始化并冻结的原始HGNN |
| E8 | Transformer Encoder | 序列分支 | 从E0初始化并冻结的原始HGNN |

## 2. 端到端训练边界

```text
E1-E4: replacement graph encoder (trainable) --+
                                               +-> trainable Paper MCF -> Fp(512)
         fixed TAPE ProteinBertModel feature ---+                         |
                                                                         v
                                                               frozen B0 Generator
                                                                         |
                                                               trainable D + SD

E5-E8: frozen original HGNN -------------------+
         replacement sequence encoder ----------+-> trainable Paper MCF -> Fp(512)
                                                                         |
                                                                         v
                                                               frozen B0 Generator
                                                                         |
                                                               trainable D + SD
```

- B0 Generator：从01的B0/E0 checkpoint加载，整个 E1–E8 训练期间冻结（包括BatchNorm统计）。
- MCF：从E0初始化，但参与训练；其输出仍为512维。
- D/SD：从E0初始化，继续训练。
- E1–E4：新结构编码器训练，ProteinBERT序列特征固定。
- E5–E8：新序列编码器训练，E0的HGNN结构分支加载后冻结。
- ESM-2/ProtT5 backbone 默认可全量微调；`--freeze-plm` 可冻结预训练backbone，仅训练投影和MCF。`--lora` 可使用 LoRA（ESM2 的 query/value、ProtT5 的 q/v），适合显存有限的ProtT5-XL；LoRA底座冻结、adapter与投影/MCF参与端到端训练。冻结/LoRA模式必须在结果中标注。
- 所有编码器由共享数据模块统一筛选共同 `coord_ok=True` train/dev 子集；该过滤已在 `PocketData.train_idx/dev_idx` 内完成，该共同子集作为所有主实验的统一数据配置。保证 E0、E1–E8、G1–G6 使用同一 train/dev 口袋集合。
- MCF使用论文完整版本。

## 3. 训练

先完成01的B0/E0训练，使用其主结果checkpoint（固定2000 epoch时用 `last.pt`）：

```bash
export PYTHONPATH="$PWD/01-paper-baseline:$PWD/02-encoder-tests:$PYTHONPATH"

python -m encoderlab.train_e2e \
  --name gcn \
  --baseline-checkpoint ./runs/B0_E0/last.pt \
  --data /path/to/DATA_ROOT --graph-root /path/to/GRAPH_ROOT \
  --out ./runs/encoder_e2e/E1 \
  --epochs 2000 --batch 16 --lr 1e-4 --n-critic 5 --seed 0

# ProtT5-XL建议用LoRA以降低训练显存：
python -m encoderlab.train_e2e --name prott5 --lora --baseline-checkpoint ./runs/B0_E0/last.pt \
  --data /path/to/DATA_ROOT --graph-root /path/to/GRAPH_ROOT --out ./runs/encoder_e2e/E6_lora \
  --epochs 2000 --batch 4 --lr 1e-4 --plm-lr 1e-4 --n-critic 5 --seed 0
```

`--name` 对应：`gcn/gat/sage/egnn/esm2/prott5/bilstm/transformer`，分别输出 E1–E8。每个实验应使用独立输出目录和相同随机种子/训练预算。主实验不提供 `--all-rows` 开关；若开展坐标回退敏感性分析，应另建独立实验组，坐标回退敏感性分析单独建组，并与主实验 dev selection 分开记录。

## 4. 验证集生成

每个E模型使用同一个冻结B0生成器，在相同dev pockets上固定尝试数：

```bash
python -m encoderlab.sample_encoder \
  --checkpoint ./runs/encoder_e2e/E1/E1_e2e.pt \
  --data /path/to/DATA_ROOT --graph-root /path/to/GRAPH_ROOT \
  --out ./runs/encoder_e2e/E1/dev_latents \
  --split dev --dev-groups 100 --attempts 1000 --seed 0

PYTHONPATH=05-evaluation:$PYTHONPATH python -m evaluation.decode_samples \
  --latents ./runs/encoder_e2e/E1/dev_latents/latents.npy \
  --attempts ./runs/encoder_e2e/E1/dev_latents/attempts.csv \
  --ddc-root ./00-original-code/source \
  --out ./runs/encoder_e2e/E1/dev_decoded
```

随后对dev CSV运行统一评价器：

```bash
PYTHONPATH=05-evaluation:$PYTHONPATH python -m evaluation.official_evaluate \
  --test-csv /path/to/final_filtered_dev.csv \
  --generated-dir ./runs/encoder_e2e/E1/dev_decoded/proteins \
  --official-data-root /path/to/DATA_ROOT --pocket-data-dir /path/to/dev_pocket_assets \
  --out ./runs/encoder_e2e/E1/eval/E1_dev --split dev --attempts-per-row 1000 --seed 0 \
  --sampling-manifest ./runs/encoder_e2e/E1/dev_decoded/sampling_manifest.json \
  --qvina-bin /path/to/qvina2.1 --adt-python /path/to/adt/python \
  --prepare-ligand /path/to/prepare_ligand4.py --fpscores /path/to/fpscores.pkl.gz
```

E1–E8必须使用完全相同的dev pockets、attempts、seed、DDC、cleaner、QVina参数和评价口径。

当前 `train_e2e.py` 使用 dev latent MMD 选择每个 E 分支的 epoch checkpoint；该指标只用于同一 E 分支内部的 epoch checkpoint 选择。E1–E8 之间的最终性能比较和编码器选择，应在固定的 dev pocket、attempt budget、seed、DDC decoder、MolCleaner 与 QVina 参数下，依据解码后的 Validity、QED、SA、Diversity、Vina、HighAffinity 等统一评价指标完成。报告中同时记录该分支的 best dev latent MMD epoch，避免把 latent MMD 与分子级评价指标混为一谈。

## 5. 端到端训练机制

每个 E 分支均独立执行以下初始化与更新：

1. 从同一个 B0/E0 checkpoint 加载 E0 的 MCF、B0 生成器、D 和 SD。
2. B0 生成器权重及 BatchNorm 运行统计保持固定，始终处于 `eval()`；不参与梯度更新。
3. D 和 SD 分别从 E0 checkpoint 初始化，但在当前 E 分支中各自拥有独立 optimizer，并按 WGAN-GP 目标继续更新。
4. 替换编码器与 MCF 参与端到端训练；未替换的蛋白质模态保持固定：E1–E4 使用固定的 residue-level ProteinBERT 特征，E5–E8 冻结 E0 HGNN。
5. 每个 E 分支的 D/SD 只在本分支内更新，不把训练后的判别器权重传递给其他 E 分支。

D/SD 继续训练的作用是使判别器适应当前替换编码器产生的条件分布，并为编码器/MCF提供对抗梯度；固定 B0 则保证不同 E 分支比较时生成器参数不变。


本目录采用端到端下游训练：B0生成器固定，D/SD按对应训练目标更新；被替换的编码器与MCF通过生成器接收下游梯度并参与优化。训练、验证和采样统一使用共同的pocket索引及数据版本。


## 与01双分子表示基线的关系

当前 E1–E8 的训练和 SMILES 评价使用 `ddc` 分支：真实分子目标是 ChEMBL DDC 512维 latent，B0/E0 checkpoint 必须来自 `--molecule-representation ddc`。本目录及其统一评价使用 DDC decoder；Paper Morgan+physchem 分支使用 01 中新增的 GRU decoder，相关实验结果按分子表示分支分别记录。

蛋白质特征接口已更新为残基级：结构编码器输出 `[B,N,768]`，序列编码器输出 `[B,N,768]`，共同送入逐残基 MCF。训练行的 ProteinBERT `ps` 必须是 object array，每个 pocket 对应 `[L_i,768]`，并与图节点数一致。

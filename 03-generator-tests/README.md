# 03 — 生成器替换（G1–G6，端到端训练）

本目录在**固定 E0 条件**下训练 G1–G6。固定 E0 是控制变量：E0 的 HGNN+MCF 不更新，训练数据中每一行都使用同一份 E0 512维 Fp。G1–G3 的 D/SD 从同一个 B0/E0 checkpoint 初始化后继续训练；G4–G6 使用各自的原生生成目标，不使用GAN判别器。生成器本身及可选条件接口端到端训练。

## 1. 生成器定义

| 编号 | 结构 | 训练目标 | 判别器 |
|---|---|---|---|
| B0 | 原版条件 MLP（在01基线） | WGAN-GP | D + SD |
| G1 | 深层 MLP | WGAN-GP | D + SD |
| G2 | Residual MLP | WGAN-GP | D + SD |
| G3 | Transformer Generator | WGAN-GP | D + SD |
| G4 | Conditional VAE | Reconstruction + β·KL | 无 GAN 判别器 |
| G5 | Conditional DDPM | Noise-prediction MSE | 无 GAN 判别器 |
| G6 | Conditional Flow Matching | Velocity MSE | 无 GAN 判别器 |

G4–G6 改变了生成模型范式与训练目标，不是简单替换一个 MLP 层。报告中必须明确它们与 B0/G1–G3 的目标函数不同。

## 2. 固定输入与控制变量

- E0 条件：`conditions_e0_train.npy`，形状 `[N,512]`。训练/选择阶段不导出或读取测试条件；最终 test 由 `04/sample_test.py` 从冻结的 E0 checkpoint 在线计算。
- 分子真实表示：raw ChEMBL DDC latent，512维，不做 z-score。
- DDC、数据行顺序、train/dev split、解码器和统一评价脚本固定。
- `--cond-kind concat` 是默认受控设置：生成器直接使用原始512维 E0 条件；`linear/mlp` 属于额外的条件接口容量变量，linear/mlp 条件接口作为独立容量变量单独汇报。
- G1–G3 的 D/SD 权重从 `--baseline-checkpoint` 载入并继续训练，避免每个生成器随机初始化不同判别器；G4–G6不使用D/SD。
- 所有生成器使用与 B0/E0、E1–E8 完全相同的 `coord_ok=True` train/dev 行、dev pocket representatives、seed、attempt budget 和评价协议。`GeneratorData` 在内部统一应用该过滤。

## 3. 训练

先在01基线训练 B0/E0，并导出条件：

```bash
export PYTHONPATH="$PWD/01-paper-baseline:$PWD/03-generator-tests:$PYTHONPATH"
python -m pamol_baseline.export_conditions \
  --checkpoint ./runs/B0_E0/last.pt \
  --data-root /path/to/DATA_ROOT --graph-root /path/to/GRAPH_ROOT \
  --out ./shared_conditions/E0
```

然后训练六个生成器：

```bash
python -m generatorlab.train_generator \
  --name g1 --cond-kind concat \
  --data /path/to/DATA_ROOT --conditions ./shared_conditions/E0 \
  --baseline-checkpoint ./runs/B0_E0/last.pt \
  --out ./runs/generators/G1 --epochs 2000 --batch 64 --lr 1e-4 --seed 0

# 对 G2-G6 将 --name 分别改为 g2/g3/g4/g5/g6，并使用独立输出目录。
```

每个 checkpoint 保存 raw/EMA 权重、训练配置、dev latent MMD、D/SD（适用时）和训练记录。`train_generator.py` 使用 dev latent MMD 选择每个 G 分支内部的 epoch checkpoint；G1–G6 之间的最终生成器比较，则使用固定 dev pocket、attempt budget、seed、DDC decoder、MolCleaner 与 QVina 参数下的 SMILES 级统一评价。两步均使用 dev，因此 dev 指标承担 checkpoint 与模型选择职责；test 仍只在最终组合固定后评价。最终比较默认使用 EMA 权重；如需 raw 权重，所有模型必须统一使用 `--use-raw`。

## 4. dev 生成、DDC 解码与评价

```bash
python -m generatorlab.sample \
  --checkpoint ./runs/generators/G1/G1_concat.pt \
  --data /path/to/DATA_ROOT --conditions ./shared_conditions/E0 \
  --out ./runs/generators/G1/dev_latents \
  --split dev --dev-groups 100 --attempts 1000 --seed 0

PYTHONPATH=05-evaluation:$PYTHONPATH python -m evaluation.decode_samples \
  --latents ./runs/generators/G1/dev_latents/latents.npy \
  --attempts ./runs/generators/G1/dev_latents/attempts.csv \
  --ddc-root ./00-original-code/source \
  --out ./runs/generators/G1/dev_decoded
```

随后用统一评价器对 dev pockets 评价：

```bash
PYTHONPATH=05-evaluation:$PYTHONPATH python -m evaluation.official_evaluate \
  --test-csv /path/to/final_filtered_dev.csv \
  --generated-dir ./runs/generators/G1/dev_decoded/proteins \
  --official-data-root /path/to/DATA_ROOT --pocket-data-dir /path/to/dev_pocket_assets \
  --out ./runs/generators/G1/eval/G1_dev --split dev --attempts-per-row 1000 --seed 0 \
  --sampling-manifest ./runs/generators/G1/dev_decoded/sampling_manifest.json \
  --qvina-bin /path/to/qvina2.1 --adt-python /path/to/adt/python \
  --prepare-ligand /path/to/prepare_ligand4.py --fpscores /path/to/fpscores.pkl.gz
```

G1–G6 的模型选择使用 dev 指标；test 在第四部分完成组合并固定最终 checkpoint 后统一评价。

## 5. 采样说明

`generatorlab.sample` 默认生成固定 `attempts` 个 latent，适合统一 dev 预算和比较。最终 test 评价若要严格遵循原文“每个 pocket 每轮25,600次、直到至少100个有效解码分子”的规则，请使用 `04-cross-tests/sample_test.py`，并将 E0 baseline checkpoint 与对应 G1–G6 checkpoint 组合传入。


## 与01双分子表示基线的关系

当前 G1–G6 端到端替换链使用 `ddc` 分支：E0 条件固定，真实分子目标为 raw ChEMBL DDC 512维 latent，采样后由公开 DDC decoder 解码。训练使用 `--molecule-representation ddc` 的 B0/E0 checkpoint。Paper Morgan+physchem 分支使用 01 中新增的 GRU decoder，相关实验结果按分子表示分支分别记录。

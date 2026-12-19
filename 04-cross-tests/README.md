# 04 Cross combinations

This stage uses **dev-only** results to select the encoder and generator arms. After the pair is selected and the selection manifest is fixed, the final cross model is refit jointly on train+dev by default, then evaluated on the held-out test set once. This is a final refit: dev is no longer used for early stopping, checkpoint selection, threshold tuning, or another model comparison during this stage.

## 1. Select on dev only

Each evaluation run directory must contain:

- `meta.json`: `split=dev`, `cond_mode=correct`, `coordinate_subset=coord_ok_true`, identical `attempts_per_row`, `seed`, and `train_row_hash`;
- `metrics/per_pocket.csv`: one row per dev pocket, with `pdb_path`, `key`, `group`, `n_attempts`, and the selected metric.

`select_dev.py` 会逐一核对标准化后的 PDB 路径、key、group 三元组，不再只比较 key/group；不同口袋或不同坐标子集会直接报错。

Example:

```bash
python select_dev.py \
  --baseline ../01-paper-baseline/eval/E0B0_dev \
  --encoder E1=../02-encoder-tests/eval/E1_dev \
  --encoder E2=../02-encoder-tests/eval/E2_dev \
  --encoder E3=../02-encoder-tests/eval/E3_dev \
  --generator G1=../03-generator-tests/eval/G1_dev \
  --generator g2=../03-generator-tests/eval/G2_dev \
  --generator G3=../03-generator-tests/eval/G3_dev \
  --attempts 1000 --seed 0 --metric high_affinity_rate \
  --out selected_from_dev.json
```

## 2. Jointly fine-tune a selected combination

```bash
PYTHONPATH=../01-paper-baseline:../02-encoder-tests:../03-generator-tests \
python train_cross.py \
  --selection-manifest ./selected_from_dev.json \
  --encoder-checkpoint ../02-encoder-tests/checkpoints/E1_e2e.pt \
  --generator g2 \
  --generator-checkpoint ../03-generator-tests/checkpoints/G2_concat.pt \
  --data /path/to/data --graph-root /path/to/hgnn_graphs \
  --out ./checkpoints/E1-G2 --epochs 50 --batch 8
```

By default, after dev has selected the encoder-generator pair, the final cross model is refit on the union of the shared `coord_ok=True` train and dev rows. This is the recommended final-model setting because the dev set has completed its model-selection role and can then contribute to parameter fitting. `train_cross.py` does not run dev-based early stopping or select a cross checkpoint by dev metrics; it trains for the fixed `--epochs` value and writes the final checkpoint. Therefore, decide `--epochs`, learning rate, batch size and other refit settings before starting this final run, and do not tune them by repeatedly checking test results. Use `--exclude-dev` only when you deliberately want to retain dev as an untouched post-refit validation set. The test split is not loaded by `PocketData` in this stage and is not used by the optimizer or checkpoint selection. Cross refit uses the same shared `coord_ok=True` rule as the baseline/encoder/generator main experiments.

### Cross-stage initialization and optimization

- The selected encoder checkpoint supplies the encoder/conditioner weights. For E5–E8, the unchanged E0 HGNN branch remains frozen; the selected replacement sequence encoder and MCF are carried into cross training.
- The selected generator checkpoint supplies G1–G6 weights (EMA weights are loaded when present); B0 is loaded from the encoder/B0-E0 checkpoint.
- For B0/G1–G3, D and SD are initialized from the selected encoder checkpoint (which has already adapted them to that encoder's condition distribution) and are optimized again during joint cross training. The critic weights stored with a G1–G3 generator checkpoint are not loaded in this stage. The generator and conditioner are jointly optimized. For G4–G6, the corresponding native VAE/DDPM/flow objective is used without D/SD.
- Each cross run is a new independent run from the selected checkpoints. The selection manifest fixes the chosen pair and the data fingerprint before train+dev refitting begins. The final cross checkpoint stores the jointly fine-tuned model weights; this stage does not maintain a separate EMA checkpoint.

## 3. Final test

Use the final cross checkpoint with the same DDC decoding and unified evaluation protocol in `05-evaluation`. 测试集指标用于最终报告；模型、阈值、选择结果和评价协议在 test 运行前锁定。

## 4. Final test sampling and evaluation

After the selected cross checkpoint is frozen, generate test molecules with the original stopping rule (25,600 latent draws per round until at least 100 valid decoded SMILES; keep the full final round). `sample_test.py` dispatches each generator through its own sampling API: G4 uses a 64-d latent prior, G5 uses the DDPM reverse sampler, G6 uses the flow ODE sampler, while B0/G1-G3 use direct forward generation:

```bash
python sample_test.py \
  --cross-checkpoint ./checkpoints/E1-G2/cross_final.pt \
  --data /path/to/DATA_ROOT --graph-root /path/to/GRAPH_ROOT \
  --ddc-root ../00-original-code/source \
  --out ./final_test/E1-G2 --seed 0
```

Then run the shared evaluator once:

```bash
PYTHONPATH=../05-evaluation:$PYTHONPATH \
python -m evaluation.official_evaluate \
  --test-csv /path/to/final_filtered_test.csv \
  --generated-dir ./final_test/E1-G2/proteins \
  --official-data-root /path/to/DATA_ROOT \
  --out ./final_test/E1-G2/metrics \
  --split test --sampling-manifest ./final_test/E1-G2/sampling_manifest.json \
  --qvina-bin /path/to/qvina2.1 --adt-python /path/to/adt/python \
  --prepare-ligand /path/to/prepare_ligand4.py --fpscores /path/to/fpscores.pkl.gz
```

The evaluator reads each pocket's actual attempt count from the sampling manifest. 测试集仅用于最终结果报告；encoder、generator、训练轮次、阈值和评价协议均由 train/dev 阶段确定。


## 分子表示限制

当前交叉组合训练、最终采样和统一 SMILES/QVina 评价使用 DDC 表示分支。选用的 B0/E0 checkpoint 或 E1–E8 checkpoint 必须来自 DDC latent 实验。论文 Morgan+physchem 分支的逆解码器没有在论文中公开，Paper Morgan+physchem 与 DDC latent 分别使用对应 decoder；当前交叉组合评价链对应 DDC 分支。

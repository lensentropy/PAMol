# 05 — 统一解码与评价

本目录供 B0/E0、E1–E8、G1–G6 和交叉组合共用。Paper Morgan+physchem 分支由01新增的补充 GRU decoder 产生 SMILES；DDC 分支由公开 DDC decoder 产生 SMILES。进入本目录后，两种分支使用相同的有效解码判定、MolCleaner、SA/QED/LogP/Lipinski、QVina2.1 参数和聚合口径，评价元数据记录各自 decoder 来源。Validity 的分母统一为实际送入 decoder 的生成向量数：Paper 分支是生成的512维 `F_m` 数量，DDC 分支是生成的512维 DDC latent 数量。两者均按一次生成向量计一次 attempt。

## 1. DDC 解码

对于 `latents.npy + attempts.csv`：

```bash
export PYTHONPATH="$PWD/05-evaluation:$PYTHONPATH"
python -m evaluation.decode_samples \
  --latents /path/to/run/latents.npy \
  --attempts /path/to/run/attempts.csv \
  --ddc-root ./00-original-code/source \
  --out /path/to/run/decoded
```

每个 pocket 输出 `decoded/proteins/<pdb_path without .pdb>.latent`，内容为 JSON SMILES 列表。解码规则与公开采样路径一致：DDC `temp=0`、batch=256、RDKit 可解析、`20 < len(SMILES) < 120`。

## 1.1 Paper Morgan+physchem 解码

Paper 分支在01中先训练补充 decoder，再由 `pamol_baseline.sample` 或 `sample_fixed.py` 直接输出每个 pocket 的 `proteins/<pdb_path without .pdb>.smiles.json`。它不经过 DDC decoder。decoder 结构、训练目标和权重不是原文提供，详见 `01-paper-baseline/PAPER_DECODER_NOT_IN_ORIGINAL.md`。

`official_evaluate.py` 可读取以下任一逐 pocket 文件后缀：`.latent`（DDC 分支输出后缀）、`.smiles.json`（Paper补充decoder输出）或 `.smiles`。评价时先统一执行 RDKit 与长度有效性判定，再执行 MolCleaner、长度筛选和后续指标计算。

## 2. 评价

`official_evaluate.py` 必须取得每个 pocket 的真实 `n_attempts`。优先读取 `sampling_manifest.json` 中按 `pdb_path` 记录的 `attempts`；若使用固定预算采样且没有逐 pocket manifest，必须显式传入 `--attempts-per-row`。如果两者都没有，评价器会报错，不会用生成文件中的 SMILES 数量推测分母。若 manifest 只覆盖部分 pocket，剩余 pocket 也必须由 `--attempts-per-row` 提供固定预算。


```bash
python -m evaluation.official_evaluate \
  --test-csv /path/to/final_filtered_test.csv \
  --generated-dir /path/to/run/decoded/proteins \
  --official-data-root /path/to/DATA_ROOT \
  --out /path/to/run/metrics \
  --split test --sampling-manifest /path/to/run/sampling_manifest.json \
  --seed 0 --cond-mode correct \
  --qvina-bin /path/to/qvina2.1 \
  --adt-python /path/to/adt/python \
  --prepare-ligand /path/to/prepare_ligand4.py \
  --fpscores /path/to/fpscores.pkl.gz
```

dev 评价使用相同命令，但 `--split dev`、dev CSV 和 dev 采样 manifest。固定预算采样若没有逐 pocket manifest，才使用 `--attempts-per-row` 作为分母回退值。dev 结果目录需要 `meta.json` 与 `metrics/per_pocket.csv`，供 `04-cross-tests/select_dev.py` 读取。

## 3. 指标定义

- `SA`：公开 `sascorer.compute_sa_score` 的第二个返回值（`round((10-raw_SA)/9,2)`）。必须提供 `fpscores.pkl.gz`。
- `QED`：RDKit QED。
- `LogP`：RDKit MolLogP。
- `Lipinski` / `Lipinski_Official`：保留公开代码真实执行的 walrus 优先级行为，供源码结果对照。
- `Lipinski_Corrected`：正确执行五规则，其中 `-2 <= LogP <= 5`。
- `Diversity`：每个 pocket 的 Morgan radius=2、nBits=1024 平均 pairwise `1-Tanimoto`，再跨 pocket 平均。
- `n_attempts`：实际由生成器产生并提交给对应 decoder 的向量总数。Paper 分支每个512维 `F_m` 计1次，DDC 分支每个512维 latent 计1次；不得用解码文件中的 SMILES 条数代替。
- `n_decoded_valid`：decoder 输出中同时满足“为非空字符串、RDKit 可解析、`20 < len(SMILES) < 120`”的数量。Paper 与 DDC 两条分支由评价器再次执行同一判定，避免上游解码脚本过滤程度不同造成口径偏差。
- `Validity`：`n_decoded_valid / n_attempts`，即有效解码分子数占全部生成向量尝试数的比例。decoder 返回空结果、无效 SMILES 或不满足长度限制的尝试仍计入分母。
- `n_cleaned`：通过 `MolCleaner` 处理后，仍满足长度限制且可被 RDKit 解析的分子数。
- `cleaned_validity`：`n_cleaned / n_attempts`；`cleaning_rate`：`n_cleaned / n_decoded_valid`。
- `Uniqueness`：清洗后唯一 canonical SMILES 数 / 清洗后有效分子数。
- `Vina`：成功评价分子中 Vina<0 的均值，与公开代码汇总方式保持一致。
- `HighAffinity`：生成分子 Vina 小于对应 pocket 参考配体 Vina 均值的比例。该指标按论文定义补充；公开 `evaluate.py` 中相应代码是注释状态。
- `Time`：从 `sampling_manifest.json` 读取每个 pocket 生成至少100个有效解码分子的平均时间；没有采样 manifest 时保持 null。

## 4. 对接修正

- 受体：每个分子明确使用当前 pocket 的 receptor PDBQT，不使用全局循环变量。
- 参数：box size 126Å，exhaustiveness=16。
- 缓存键：受体路径/文件版本 + canonical SMILES + 对接参数 + QVina 可执行文件，SHA256唯一标识。
- 失败：QVina 非零退出、PDBQT 生成失败或无法解析 affinity 均记录为失败，不返回0。
- `index` 参数仅为兼容旧接口保留，不参与缓存键。

## 5. MolCleaner 限制

公开 PAMol 源码导入 `utils.crossdock.clean.MolCleaner`，但该文件未随公开仓库发布。本目录的 `clean.py` 是标注的替代实现（RDKit normalization + largest fragment），不是官方原文件。所有实验必须统一使用本目录版本，并在论文方法中说明。

## 6. 结果文件

- `summary.json`：整体均值。
- `per_pocket.csv`：逐 pocket 统计；同时复制到 `metrics/per_pocket.csv` 以便 dev selection。
- `molecule_results.csv`：逐分子指标。
- `docking_failures.json`：对接失败原因。
- `meta.json`：split、attempts、seed、条件模式、checkpoint 元信息。


## 表示空间与来源限制

本评价包以 RDKit-valid SMILES 为输入，QVina、QED、SA、LogP、Lipinski 和 Diversity 均要求实际分子结构。DDC latent 必须使用公开 DDC decoder；Paper Morgan+physchem 的512维 `F_m` 必须使用01新增的补充 GRU decoder。DDC latent 对应公开 DDC decoder，Paper `F_m` 对应新增 GRU decoder。Paper GRU decoder 不是原文或公开 GitHub 提供的实现，评价报告必须单独标注这一工程补充，并报告其 decoder dev token CE、valid rate 和 canonical exact-match。

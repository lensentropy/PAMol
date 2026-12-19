# PAMol 原文代码问题

核对对象为 `00_original_official_code/source/` 和 IJCAI 2025 正式论文。归档中 41 个文件与作者公开提交 `d1df2bee25d791e57f32ca34607db92de806b169` 逐字节相符。上游还有两份数据 CSV 和六个 GAN `.pth`，归档范围是源码。 [作者公开提交](https://github.com/YICHUANSYQ/PAMol/tree/d1df2bee25d791e57f32ca34607db92de806b169) · [正式论文](https://www.ijcai.org/proceedings/2025/0839.pdf)

## 训练与编码

| 位置 | 原文代码行为 | 对结果的影响 |
|---|---|---|
| `source/models/Generator.py` 和 `source/models/Discriminator.py` 的条件模型 `save/load` | 只保存主网络 `self.model`，遗漏 `condition_MLE` | 恢复权重时重新初始化条件投影，发布权重无法恢复训练时完整的条件映射。 |
| `source/runners/TrainModelRunner.py:99–163` | 创建 `optimizer_c_D` 并清梯度，训练循环没有调用它的 `.step()` | 条件判别器没有按论文的双判别器设计更新。 |
| `source/HGNN/ProteinDataset.py:155–176` | 逐口袋构建随机 HGNN 后直接前向，输入拼入随口袋大小变化的矩阵 | 结构表示缺少共享训练权重，节点输入维数随口袋不同。 |
| `source/utils/crossfusion.py:150–179, 190–195` | 读入结构特征后，实际用 `seq.reshape(...)` 覆盖结构变量，默认融合为 `concat`，融合网络随机初始化后直接推理 | 训练输入失去独立结构模态，融合结果不对应论文 MCF。 |
| `source/HGNN/hgnn_model/HGNN.py` | 原实现用 Set2Set 池化 | 与论文描述的平均池化不同。 |
| `source/utils/proteins_seq_encode.py` | 模块导入时加载 TAPE 模型，推理入口没有显式设置 `eval()` 和 no-grad | 存在导入时加载权重副作用，实际推理状态需随 TAPE 版本核验。 |
| `source/utils/prepare_data_pair.py` | 用 CSV 文件路径拼接 PDB/NPZ 相对路径 | 需要另外提供正确的 PDB 根目录。 |
| `source/run.py` | `--lr` 实际默认 2e-4，帮助及论文写 1e-4 | 直接用 CLI 默认值与论文的学习率不同。 |

## 采样与评价

| 位置 | 原文代码行为 | 对结果的影响 |
|---|---|---|
| `source/autoencoder/autoencoder.py` | 导入时即加载默认 DDC 权重 | 缺少单独下载的 DDC ZIP 时，导入依赖模块也会失败。 |
| `source/decode.py:13, 29–75`、`source/evaluate.py:13` | 引用未发布的 `utils.crossdock.clean`，解码用整除遍历 256 大小的批次 | 缺失模块会阻断入口，非整批尾部会被跳过。DDC 的多样本解码器本身固定为 256。 |
| `source/runners/TrainModelRunner.py:210–251` | `test()` 使用 `G.eval()`，采样链缺少 no-grad 上下文。文件名使用 `rstrip('.pdb')`，设备操作多处固定 CUDA | 仍会构建不必要的梯度图，部分文件名会多删尾字符，CPU 环境无法直接运行。 |
| `source/evaluate.py:24–52, 84–123` | 用全局 `pdb_path` 构造受体路径。当前主循环同步更新该变量 | 评价函数单独调用或重排时有受体错配风险。源码主循环本身并不能证明实际发生了全量错配。 |
| `source/evaluate.py:49`、`source/evaluation/docking_2.py` | 缓存编号用 `n % 100`，解析不到分数时可产生 0 | 分子可能复用其他候选的缓存，失败值可污染 Vina 汇总。 |
| `source/evaluation/score_func.py:13` | walrus 将 LogP 下限比较结果存成布尔值 | LogP 上限判断失效，五规则计数偏高。 |
| `source/evaluate.py:56–58`、`source/evaluation/sascorer.py` | HighAffinity 逻辑是注释，SA 依赖额外片段分数文件 | 直接运行公开入口无法获得经实现和追溯的 HighAffinity，SA 也需要配齐资源。 |

## 论文与公开实现的口径差异

- 论文 §2.4 把真实分子表示定义为 Morgan 指纹与五种理化属性。公开 `encode.py` 产生预训练 ChEMBL DDC 的 512 维 latent，`decode.py` 将同一空间的 latent 解码为 SMILES。精确执行论文文字的表示还需要相应的解码定义和权重。 [论文 §2.4–2.5](https://www.ijcai.org/proceedings/2025/0839.pdf#page=4) · [作者编码代码](https://github.com/YICHUANSYQ/PAMol/blob/d1df2bee25d791e57f32ca34607db92de806b169/encode.py)
- 论文 MCF 输出 512 维。公开条件生成器从 768 维融合向量出发，先用 `condition_MLE` 投影到 512，再接到三层主干。公开 README 的默认流程没有提供可恢复的论文版 HGNN/MCF 训练权重。 [论文 §2.3](https://www.ijcai.org/proceedings/2025/0839.pdf#page=4) · [作者生成器](https://github.com/YICHUANSYQ/PAMol/blob/d1df2bee25d791e57f32ca34607db92de806b169/models/Generator.py#L54)

# Molecule representations

`paper` 使用 Morgan Fingerprint + LogP/TPSA/MW/HBA/HBD，经512维 MLP projector 映射为 `F_m`；`ddc` 使用公开 ChEMBL DDC 512维 latent。两种分支分别使用对应 decoder。Paper 分支的 GRU SMILES decoder 为本代码包新增模块，来源与训练说明见 `01-paper-baseline/PAPER_DECODER_NOT_IN_ORIGINAL.md`。

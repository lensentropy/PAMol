"""Compare condition representations on matched dev pockets only."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from .data import PocketData
from .joint_models import JointPocketConditioner, SEQ_ARMS, ARM_TO_ID, pad_sequence_ids


def compare(x, base):
    # Linear CKA is invariant to rotations of the feature axes.
    def gram(a):
        centered = a.astype(float) - a.mean(axis=0, dtype=float)
        return centered @ centered.T
    g, h = gram(x), gram(base)
    denom = np.linalg.norm(g) * np.linalg.norm(h)
    i, j = np.triu_indices(len(g), 1)
    norm = np.linalg.norm(x, axis=1)
    pairs = norm[i] * norm[j]
    good = pairs > 0
    cosine = (x @ x.T)[i, j][good] / pairs[good]
    return dict(mean_norm=float(norm.mean()), zero_vectors=int(sum(norm == 0)),
                mean_pair_cosine=float(cosine.mean()) if cosine.size else None,
                linear_cka_vs_E0=float((g*h).sum()/denom) if denom and len(g)>2 else None)


@torch.inference_mode()
def extract(path, data, indices, digest, device, baseline):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    fmt = "pamol-paper-method-baseline-v3" if baseline else "pamol-encoder-e2e-v1"
    if ck["format"] != fmt or ck.get("train_row_hash") != digest or cfg.get("coordinate_subset") != "coord_ok_true":
        raise ValueError(f"Wrong checkpoint or cohort: {path}")
    if cfg.get("molecule_representation", "ddc") != "ddc":
        raise ValueError("Expected DDC representation")
    name = "e0" if baseline else ck["name"]
    arm = "E0" if baseline else ARM_TO_ID[name]
    model = JointPocketConditioner(name, freeze_plm=cfg.get("freeze_plm", False),
                                   use_lora=cfg.get("lora", False))
    model.load_state_dict(ck["conditioner"])
    del ck
    model.to(device).eval()
    rows = []
    for i in indices:
        b = data.graph_batch([i], device=device)
        kwargs = {}
        if name in SEQ_ARMS:
            seqs = [data.train_seq[i]]
            ids, mask = pad_sequence_ids(seqs)
            kwargs = dict(seqs=seqs, ids=ids.to(device), mask=mask.to(device))
        ph, ps, fp = model(b, return_parts=True, **kwargs)
        rows.append([x[b["mask"]].mean(0).cpu().numpy() for x in (ph, ps)] + [fp[0].cpu().numpy()])
    features = dict(zip(("P_h","P_s","F_p"), map(np.stack, zip(*rows))))
    if not all(np.isfinite(v).all() for v in features.values()):
        raise ValueError(f"Non-finite representations: {arm}")
    return arm, features


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data","graph-root","baseline","out"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--encoder", type=Path, action="append", required=True)
    p.add_argument("--dev-groups", type=int, default=100)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    data = PocketData(args.data, args.graph_root, load_test=False)
    groups = {}
    for i in data.dev_idx:
        groups.setdefault(str(data.group[i]), int(i))
    indices = list(groups.values())[:args.dev_groups]
    if args.dev_groups < 1 or not indices:
        p.error("Require dev pockets")
    digest = data.train_row_hash
    pdb = np.asarray(data.tr["pdb_path"][indices], dtype=str)
    records, sources, arrays = [], {}, {}
    for k, path in enumerate([args.baseline]+args.encoder):
        arm, features = extract(path, data, indices, digest, args.device, k==0)
        if arm in sources:
            p.error("Duplicate arm "+arm)
        sources[arm] = str(path.resolve())
        if k == 0:
            base = features
        for key, x in features.items():
            arrays[arm+"_"+key] = x
            records.append(dict(arm=arm, feature=key, n=len(indices), **compare(x, base[key])))
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out/"conditions.npz", rows=indices, pdb_path=pdb, **arrays)
    with (args.out/"comparison.csv").open("w", newline="", encoding="utf8") as h:
        writer = csv.DictWriter(h, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    meta = dict(split="dev", checkpoints=sources, train_row_hash=digest,
                pocket_fingerprint=data.pocket_fingerprint(indices))
    (args.out/"conditions.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

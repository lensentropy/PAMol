from pathlib import Path
import json
import pandas as pd
import pytest
from rdkit import Chem

from evaluation.metrics import obey_lipinski_official, obey_lipinski_corrected
from evaluation.docking import _cache_key, get_center_from_pdbqt, _parse_score
import evaluation.official_evaluate as oe


def test_chemistry_survives_failure(tmp_path,monkeypatch):
    data_root=tmp_path/"data";test_data=data_root/"crossdock"/"test_data"
    generated=tmp_path/"generated";out=tmp_path/"eval"
    pocket="p1";d=test_data/pocket;d.mkdir(parents=True)
    (d/f"{pocket}_pocket10.pdbqt").write_text("dummy receptor")
    pd.DataFrame({"vina":[-7.0]}).to_csv(d/f"{pocket}.csv",index=False)
    gd=generated/pocket;gd.mkdir(parents=True)
    # Two decoder-valid molecules, one too short, and one RDKit-invalid string.
    smiles=["C"*23,"CC","C"*21+"(","C"*24]
    (gd/f"{pocket}_pocket10.smiles.json").write_text(json.dumps(smiles))
    csv=tmp_path/"test.csv"
    pd.DataFrame([{"pdb_path":f"{pocket}/{pocket}_pocket10.pdb","group":"g1","key":pocket}]).to_csv(csv,index=False)
    monkeypatch.setattr(oe,"compute_sa_score",lambda mol,fpscores=None:(5.0,0.55))
    def dock(receptor,smi,*args,**kwargs):
        if len(smi)==23: raise RuntimeError("mock")
        return [-7.5]
    monkeypatch.setattr(oe,"calculate_qvina2_score",dock)
    monkeypatch.setattr(oe,"qed_score",lambda mol: mol.GetNumAtoms()/100)
    manifest=tmp_path/"sampling_manifest.json"
    manifest.write_text(json.dumps({"targets":[{"pdb_path":f"{pocket}/{pocket}_pocket10.pdb","attempts":5,"seconds":1.0}]}))
    summary=oe.run_official_evaluation(csv,generated,data_root,out,split="test",sampling_manifest=manifest)
    per=pd.read_csv(out/"per_pocket.csv").iloc[0]
    assert per["n_attempts"]==5
    assert per["n_smiles_records"]==4
    assert per["n_decoded_valid"]==2
    assert per["validity"]==pytest.approx(2/5)
    assert per["cleaned_validity"]==pytest.approx(2/5)
    assert summary["Validity"]==pytest.approx(2/5)


    assert summary["QED"]==pytest.approx(.235)
    assert per["qed_mean"]==pytest.approx(.235)
    assert summary["HighAffinity"]==1 and summary["docking_coverage"]==.5
    assert summary["n_evaluated"]==1 and summary["n_chemistry"]==2
    assert len(pd.read_csv(out/"molecule_results.csv"))==2

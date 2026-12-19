import sys
import json
from pathlib import Path
import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import train_cross as tc
import sample_test as st


def checkpoint(base):
    return dict(format="pamol-paper-method-baseline-v3" if base else "pamol-encoder-e2e-v1",
                name="e0" if base else "gcn",arm="E0" if base else "E1",
                config=dict(molecule_representation="ddc",coordinate_subset="coord_ok_true"),
                generator={},conditioner={},train_row_hash="r")


@pytest.mark.parametrize("base,g",[(True,"g1"),(False,"b0"),(True,"b0")])
def test_old_manifest_cannot_refit_control(base,g,tmp_path,monkeypatch):
    ck=checkpoint(base)
    monkeypatch.setattr(torch,"load",lambda *a,**kw:ck)
    path=tmp_path/"selection.json"
    path.write_text(json.dumps(dict(selection_split="dev",coordinate_subset="coord_ok_true",
        cross_combinations=[dict(encoder=ck["arm"],generator=g.upper(),requires_joint_finetune=True)])))
    monkeypatch.setattr(sys,"argv",["train_cross","--selection-manifest",str(path),
        "--encoder-checkpoint","e","--generator",g,"--data",".","--graph-root",".","--out",str(tmp_path)])
    with pytest.raises(ValueError,match="Controls"):
        tc.main()


@pytest.mark.parametrize("options,expected",[([],False),(["--include-dev"],True),(["--exclude-dev"],False)])
def test_train_split_default(options,expected,monkeypatch):
    import argparse
    parse=argparse.ArgumentParser.parse_args
    class Done(Exception):pass
    def check(parser):
        args=parse(parser,["--selection-manifest","s","--encoder-checkpoint","e","--generator","g1",
                           "--data",".","--graph-root",".","--out","."]+options)
        assert args.include_dev is expected
        raise Done
    monkeypatch.setattr(argparse.ArgumentParser,"parse_args",check)
    with pytest.raises(Done):tc.main()


@pytest.mark.parametrize("g",["b0"]+["g"+str(i) for i in range(1,7)])
def test_e0_control_loading(g,tmp_path,monkeypatch):
    ck=checkpoint(True)
    gen=dict(format="pamol-generator-e2e-v1",name=g,cond_kind="mlp",model={"betas":torch.ones(3)},
             config=dict(train_row_hash="r",coordinate_subset="coord_ok_true"))
    monkeypatch.setattr(torch,"load",lambda path,**kw:ck if str(path)=="base" else gen)
    loaded=[]
    class Stub(torch.nn.Module):
        def load_state_dict(self,weights,strict=True):loaded.append(weights)
    for name in ("JointPocketConditioner","PaperGenerator","make_generator"):
        monkeypatch.setattr(st,name,lambda *a,**kw:Stub())
    class Ready(Exception):pass
    def reached_data(*a,**kw):raise Ready
    monkeypatch.setattr(st,"PocketData",reached_data)
    monkeypatch.setattr(sys,"argv",["sample_test","--encoder-checkpoint","base","--generator",g,
        "--data",".","--graph-root",".","--ddc-root",".","--device","cpu","--out",str(tmp_path)]
        +([] if g=="b0" else ["--generator-checkpoint","gen"]))
    with pytest.raises(Ready):st.main()
    assert loaded[0] is ck["conditioner"]
    assert loaded[1] is (ck["generator"] if g=="b0" else gen["model"])

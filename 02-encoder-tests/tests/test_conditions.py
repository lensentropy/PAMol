import numpy as np
import torch
from encoderlab.encoders import BiLSTMEncoder
from encoderlab.compare_conditions import compare
from encoderlab.data import PocketData

def test_padding():
    m=BiLSTMEncoder().eval()
    x=torch.tensor([[1,2,3,0,0],[1,2,3,4,5]])
    y=x[:1,:3]
    torch.testing.assert_close(m(ids=x,mask=x!=0)[:1,:3],m(ids=y,mask=y!=0))

def test_single_pocket(tmp_path):
    d=PocketData.__new__(PocketData)
    ps=np.empty(2,object)
    for i,n in enumerate([3,5]):
        ps[i]=np.zeros((n,768))
        np.savez(tmp_path/f"{i:06d}.npz",x=np.zeros((n,34)),g=np.eye(n))
    np.savez(tmp_path/"data.npz",ps=ps,graph_index=[0,1],latent=np.zeros((2,512)),pdb_path=["a","b"])
    d.te=np.load(tmp_path/"data.npz",allow_pickle=True)
    d.graph_root_test=tmp_path
    d.test_coord_ok=np.ones(2,bool)
    assert d.test_graph_batch("cpu")["mask"].shape==(2,5)
    assert d.test_graph_batch("cpu",[0])["mask"].shape==(1,3)

def test_cka():
    x=np.eye(4)
    assert np.isclose(compare(x[:,::-1],x)["linear_cka_vs_E0"],1)
    assert compare(x*0,x)["linear_cka_vs_E0"] is None


def test_compare_cli(tmp_path, monkeypatch):
    import sys
    from encoderlab import joint_models as jm, compare_conditions as cc
    class Small(torch.nn.Module):
        def forward(self,h,s,m):
            return (h+s).mean(1)[:,:512]
    monkeypatch.setattr(jm,"PaperMCF",Small)
    graph=tmp_path/"train"
    graph.mkdir()
    ps=np.empty(4,object)
    for i in range(4):
        ps[i]=np.full((3,768),i,dtype=np.float32)
        np.savez(graph/f"{i:06d}.npz",x=np.full((3,34),i),g=np.eye(3))
    np.savez(tmp_path/"rows_v2.npz",ps=ps,graph_index=np.arange(4),latent=np.zeros((4,512)),
             pdb_path=["a","b","c","d"],group=list("abcd"),smiles=["C"]*4,seq=["ACD"]*4,
             is_dev=[False,True,True,True],coord_ok=[True]*4)
    data=PocketData(tmp_path,tmp_path)
    for name,fmt in [("e0","pamol-paper-method-baseline-v3"),("bilstm","pamol-encoder-e2e-v1")]:
        torch.save(dict(name=name,format=fmt,config=dict(coordinate_subset="coord_ok_true"),
                   train_row_hash=data.train_row_hash,conditioner=jm.JointPocketConditioner(name).state_dict()),tmp_path/name)
    monkeypatch.setattr(sys,"argv",["compare","--baseline",str(tmp_path/"e0"),"--encoder",str(tmp_path/"bilstm"),
        "--graph-root",str(tmp_path),"--data",str(tmp_path),"--out",str(tmp_path),"--device","cpu"])
    cc.main()
    with np.load(tmp_path/"conditions.npz") as out:
        assert list(out["rows"])==[1,2,3]
        assert out["E7_F_p"].shape==(3,512)
        assert out["E0_P_h"].shape==(3,768)

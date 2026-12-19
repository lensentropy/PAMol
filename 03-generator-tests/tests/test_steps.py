import torch
from generatorlab.models import make_generator, restored_steps

def test_nondefault():
    g=make_generator("g5",diffusion_steps=7)
    assert g.steps==len(g.betas)==7
    x=torch.randn(2,512)
    g(x,x).backward()
    ck={"config":{"diffusion_steps":3},"model":g.state_dict()}
    assert restored_steps("g5",ck)==(7,3)
    assert restored_steps("g5",ck,2)==(7,2)
    assert restored_steps("g6",{"config":{"flow_sample_steps":17}})==(500,17)

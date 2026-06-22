import time, torch, torch.nn as nn, torch.nn.functional as F, sys
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tiny_reasoner.model.ssm import SSMRealizer, SSMLayer
dev="mps"; B=64; vocab=24; max_ctx=110; chunk=11
def make(): torch.manual_seed(0); return SSMRealizer(vocab,max_ctx,chunk,0,1,d_model=128,n_layers=4,R=1).to(dev)
def steps(m,n=10):
    opt=torch.optim.AdamW(m.parameters(),lr=3e-4); lf=nn.CrossEntropyLoss(ignore_index=0)
    inp=torch.randint(0,vocab,(B,max_ctx+chunk)).to(dev); attn=torch.ones(B,max_ctx+chunk,dtype=torch.bool).to(dev); tgt=torch.randint(0,vocab,(B,chunk)).to(dev)
    m(inp,attn); torch.mps.synchronize(); t0=time.time()
    for _ in range(n):
        loss=lf(m(inp,attn).reshape(-1,vocab),tgt.reshape(-1)); opt.zero_grad(); loss.backward(); opt.step()
    torch.mps.synchronize(); return (time.time()-t0)/n*1e3
orig=SSMLayer.forward
print(f"loop     {steps(make()):7.1f} ms/step (fwd+bwd)")
def par(self,x,attn_mask):
    res=x; xn=self.norm(x); v,z=self.in_proj(xn).chunk(2,dim=-1)
    dt=torch.sigmoid(self.dt_proj(xn)); m=attn_mask.unsqueeze(-1).to(v.dtype); dt=dt*m+(1.0-m)
    A=dt; H=(1-dt)*v; T=dt.size(1); d=1
    while d<T:
        A_prev=F.pad(A[:,:T-d],(0,0,d,0),value=1.0); H_prev=F.pad(H[:,:T-d],(0,0,d,0),value=0.0)
        H=A*H_prev+H; A=A*A_prev; d*=2
    return res+self.out_proj(H*torch.sigmoid(z))
SSMLayer.forward=par
print(f"parallel {steps(make()):7.1f} ms/step (fwd+bwd)")
SSMLayer.forward=orig

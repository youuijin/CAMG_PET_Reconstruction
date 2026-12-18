"""Time U-Net used by the original PET flow checkpoints."""
import math
import torch
from torch import nn
from torch.nn import functional as F

class Block(nn.Module):
    def __init__(self, inc, outc, emb):
        super().__init__()
        self.a=nn.Conv2d(inc,outc,3,padding=1); self.b=nn.Conv2d(outc,outc,3,padding=1)
        self.n1=nn.GroupNorm(min(8,outc),outc); self.n2=nn.GroupNorm(min(8,outc),outc)
        self.time=nn.Linear(emb,outc); self.skip=nn.Conv2d(inc,outc,1) if inc!=outc else nn.Identity()
    def forward(self,x,e):
        h=F.silu(self.n1(self.a(x)))+self.time(e)[:,:,None,None]
        return (self.skip(x)+self.n2(self.b(F.silu(h))))/math.sqrt(2)

class TimeUNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        emb=base*4
        self.temb=nn.Sequential(nn.Linear(base,emb),nn.SiLU(),nn.Linear(emb,emb))
        self.stem=nn.Conv2d(1,base,3,padding=1)
        self.down1=nn.ModuleList([Block(base,base,emb),Block(base,base,emb)])
        self.d1=nn.Conv2d(base,base*2,3,stride=2,padding=1)
        self.down2=nn.ModuleList([Block(base*2,base*2,emb),Block(base*2,base*2,emb)])
        self.d2=nn.Conv2d(base*2,base*4,3,stride=2,padding=1)
        self.mid=nn.ModuleList([Block(base*4,base*4,emb),Block(base*4,base*4,emb)])
        self.up2=nn.ModuleList([Block(base*6,base*2,emb),Block(base*2,base*2,emb)])
        self.up1=nn.ModuleList([Block(base*3,base,emb),Block(base,base,emb)])
        self.out=nn.Conv2d(base,1,3,padding=1)
    def forward(self,x,t):
        if t.ndim==0: t=t.expand(x.shape[0])
        freq=torch.exp(-math.log(10000)*torch.arange(self.stem.out_channels//2,device=x.device)/max(self.stem.out_channels//2-1,1))
        phase=t[:,None]*freq[None]*2*math.pi
        e=self.temb(torch.cat([phase.sin(),phase.cos()],dim=1))
        h=self.stem(x)
        for b in self.down1:h=b(h,e)
        s1=h; h=self.d1(h)
        for b in self.down2:h=b(h,e)
        s2=h; h=self.d2(h)
        for b in self.mid:h=b(h,e)
        h=torch.cat([F.interpolate(h,scale_factor=2,mode='nearest'),s2],dim=1)
        for b in self.up2:h=b(h,e)
        h=torch.cat([F.interpolate(h,scale_factor=2,mode='nearest'),s1],dim=1)
        for b in self.up1:h=b(h,e)
        return self.out(F.silu(h))

    def estimate_clean(self, xt, t):
        """Denoising-test estimate; xt must be built from a known clean PET image."""
        if t.ndim==0: t=t.expand(xt.shape[0])
        return xt+(1-t[:,None,None,None])*self(xt,t)

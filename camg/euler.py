"""Local Euler sampler and clean-estimate calculation for the PET Flow prior.

Uses standard Flow Matching equations; see docs/CODE_PROVENANCE.md.
"""
import torch

def estimate_clean(model, xt, t):
    if t.ndim==0: t=t.expand(xt.shape[0])
    return xt+(1-t[:,None,None,None])*model(xt,t)

@torch.no_grad()
def sample(model, noise, steps):
    x=noise.clone()
    for i in range(steps):
        t=torch.full((x.shape[0],),i/steps,device=x.device)
        x=x+model(x,t)/steps
    return x

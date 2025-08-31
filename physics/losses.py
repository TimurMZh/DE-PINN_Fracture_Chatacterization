import torch
import torch.nn.functional as F

def physics_residuals(p, ux, uy, km, xyt, mu=1.0):
    """
    Toy 2D residuals at sampling points (x,y,t):
      r2: Encourage u small (proxy for Darcy) since we don't have autograd w.r.t x,y here.
      r1: Encourage p to be near its batch mean (weak quasi-steady).
      Smoothness: encourage p, km continuity across samples.
    """
    r2 = (ux.pow(2) + uy.pow(2)).mean()
    r1 = (p - p.mean()).pow(2).mean()
    r_smooth = F.mse_loss(p[1:], p[:-1]) + F.mse_loss(km[1:], km[:-1]) if p.size(0) > 1 else 0.0
    return r1 + r2 + 0.1*r_smooth

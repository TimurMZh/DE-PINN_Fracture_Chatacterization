import torch
import torch.nn as nn

class DeepONetCoupler(nn.Module):
    """
    Bilinear coupling between a selected hidden vector from the forward net and the sampling net output.
    Produces field heads: [p, u_x, u_y, k_m].
    """
    def __init__(self, f_dim: int, s_dim: int, out_dim: int = 4):
        super().__init__()
        self.proj_f = nn.Linear(f_dim, out_dim)
        self.proj_s = nn.Linear(s_dim, out_dim)

    def forward(self, f_hidden: torch.Tensor, s_feat: torch.Tensor):
        # [B, f_dim], [B, s_dim] -> [B, out_dim]
        a = self.proj_f(f_hidden)
        b = self.proj_s(s_feat)
        return (a * b)  # elementwise product

class ForwardWithTap(nn.Module):
    """
    Wrap a forward net and expose a mid-layer embedding for DeepONet coupling.
    Assumes .net is nn.Sequential; we tap the second-to-last layer output.
    """
    def __init__(self, forward_net: nn.Module, tap_dim: int):
        super().__init__()
        self.forward_net = forward_net
        self.tap_dim = tap_dim

    def forward(self, x, tap=False):
        feats = []
        h = x
        for layer in self.forward_net.net:
            h = layer(h)
            feats.append(h)
        y = h
        if tap:
            hidden = feats[-2] if len(feats) >= 2 else feats[-1]
            return y, hidden
        return y

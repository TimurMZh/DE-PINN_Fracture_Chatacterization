import torch
import torch.nn as nn

def mlp(sizes, dropout=0.0, act=nn.LeakyReLU):
    layers = []
    for i in range(len(sizes)-1):
        layers += [nn.Linear(sizes[i], sizes[i+1])]
        if i < len(sizes)-2:
            layers += [act(0.2), nn.Dropout(dropout)]
    return nn.Sequential(*layers)

class ForwardNet(nn.Module):
    def __init__(self, in_dim, hidden=256, layers=5, dropout=0.2, out_dim=2):
        super().__init__()
        sizes = [in_dim] + [hidden]* (layers-1) + [out_dim]
        self.net = mlp(sizes, dropout=dropout)

    def forward(self, x):
        # x: [B, in_dim] -> [B, 2] for [PR, CP]
        return self.net(x)

class SamplingNet(nn.Module):
    def __init__(self, in_dim=3, hidden=128, layers=5, dropout=0.2, out_dim=64):
        super().__init__()
        sizes = [in_dim] + [hidden]* (layers-1) + [out_dim]
        self.net = mlp(sizes, dropout=dropout)

    def forward(self, x):
        return self.net(x)

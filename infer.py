import torch
from .config import TrainConfig
from .data.fractures import truncated_gaussian_indicator, random_geology
from .models.autoencoder import FractureAutoencoder
from .models.forward_net import ForwardNet
import numpy as np
import pandas as pd

def infer(device="cpu"):
    device = torch.device(device)
    cfg = TrainConfig(device=device.type)
    chk = torch.load("/mnt/data/depinn_geostat/checkpoint.pt", map_location=device)

    ae = FractureAutoencoder(in_ch=cfg.frac_channels, z_dim=cfg.z_dim).to(device)
    fnet = ForwardNet(in_dim=cfg.geo_dim + cfg.z_dim + 1, hidden=cfg.forward_hidden,
                      layers=cfg.forward_layers, dropout=cfg.dropout, out_dim=2).to(device)
    ae.load_state_dict(chk["ae"]); fnet.load_state_dict(chk["fnet"])
    ae.eval(); fnet.eval()

    ind = truncated_gaussian_indicator(1, cfg.grid_size, corr=6.0, device=device.type)
    geo = random_geology(1, device=device.type)
    z, _ = ae(ind)
    times = torch.linspace(1.0, 365.0, 12, device=device)
    pr_list, cp_list = [], []
    for t in times:
        finput = torch.cat([geo, z, t.view(1,1)], dim=1)
        y = fnet(finput)
        pr_list.append(y[:,0].item()); cp_list.append(y[:,1].item())

    df = pd.DataFrame({"t_day": times.cpu().numpy(), "PR_pred": pr_list, "CP_pred": cp_list})
    out_path = "/mnt/data/depinn_geostat/inference.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved predictions to {out_path}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="cpu")
    ns = ap.parse_args()
    infer(ns.device)

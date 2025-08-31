import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import TrainConfig
from .data.dataset import GeoStatDataset
from .models.autoencoder import FractureAutoencoder
from .models.forward_net import ForwardNet, SamplingNet
from .models.depinn import DeepONetCoupler, ForwardWithTap
from .physics.losses import physics_residuals

def train(args: TrainConfig):
    device = torch.device(args.device)
    ds = GeoStatDataset(n_cases=64, grid_size=args.grid_size, times_per_case=args.times_per_case, device=device.type)
    dl = DataLoader(ds, batch_size=args.batch_cases, shuffle=True)

    ae = FractureAutoencoder(in_ch=args.frac_channels, z_dim=args.z_dim).to(device)
    fnet = ForwardNet(in_dim=args.geo_dim + args.z_dim + 1, hidden=args.forward_hidden,
                      layers=args.forward_layers, dropout=args.dropout, out_dim=2).to(device)
    stap = ForwardWithTap(fnet, tap_dim=args.forward_hidden)
    snet = SamplingNet(in_dim=3, hidden=args.sampling_hidden, layers=args.sampling_layers,
                       dropout=args.dropout, out_dim=64).to(device)
    deep = DeepONetCoupler(f_dim=args.forward_hidden, s_dim=64, out_dim=args.deepout_dim).to(device)

    opt = torch.optim.Adam(list(ae.parameters()) + list(fnet.parameters()) + list(snet.parameters()) + list(deep.parameters()), lr=args.lr)
    rec_loss_fn = nn.MSELoss()
    data_loss_fn = nn.MSELoss()

    for epoch in range(args.epochs):
        pbar = tqdm(dl, desc=f"Epoch {epoch+1}/{args.epochs}")
        total = 0.0
        for ind, geo, t, pr_gt, cp_gt in pbar:
            ind = ind.to(device)           # [B,1,H,W]
            geo = geo.to(device)           # [B,4]
            t = t.to(device)               # [B,1]
            pr_gt = pr_gt.to(device)       # [B,1]
            cp_gt = cp_gt.to(device)       # [B,1]

            opt.zero_grad()

            # Encode fractures
            z, ind_rec = ae(ind)
            rec_loss = rec_loss_fn(ind_rec, ind)

            # Forward prediction (PR, CP)
            finput = torch.cat([geo, z, t], dim=1)
            y, fhidden = stap(finput, tap=True)
            pr_pred = y[:,0:1]; cp_pred = y[:,1:2]
            data_loss = data_loss_fn(pr_pred, pr_gt) + 0.1*data_loss_fn(cp_pred, cp_gt)

            # Physics sampling points (random)
            B = ind.size(0)
            Np = args.physics_points
            xyt = torch.rand(B*Np, 3, device=device)
            sfeat = snet(xyt)                    # [B*Np,64]
            fhid_rep = fhidden.repeat_interleave(Np, dim=0)
            fields = deep(fhid_rep, sfeat)       # [B*Np,4]
            p = fields[:,0:1]; ux = fields[:,1:2]; uy = fields[:,2:3]; km = torch.sigmoid(fields[:,3:4])

            phys = physics_residuals(p, ux, uy, km, xyt, mu=1.0)

            loss = rec_loss + data_loss + 0.1*phys
            loss.backward()
            opt.step()
            total += float(loss.item())
            pbar.set_postfix(loss=f"{total/((pbar.n+1)):.4f}")

    out = {"ae": ae.state_dict(), "fnet": fnet.state_dict(), "snet": snet.state_dict(), "deep": deep.state_dict()}
    torch.save(out, "/mnt/data/depinn_geostat/checkpoint.pt")
    print("Saved to /mnt/data/depinn_geostat/checkpoint.pt")

if __name__ == "__main__":
    cfg = TrainConfig()
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=cfg.epochs)
    ap.add_argument("--device", type=str, default=cfg.device)
    args_ns = ap.parse_args()
    cfg.epochs = args_ns.epochs
    cfg.device = args_ns.device
    train(cfg)

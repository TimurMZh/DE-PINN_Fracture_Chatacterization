import torch
from torch.utils.data import Dataset
from .fractures import truncated_gaussian_indicator, random_geology, synthetic_production_curves

class GeoStatDataset(Dataset):
    def __init__(self, n_cases=64, grid_size=64, times_per_case=16, device='cpu', seed=42):
        torch.manual_seed(seed)
        self.device = device
        self.grid_size = grid_size
        self.times_per_case = times_per_case
        # pre-generate cases
        self.indicators = truncated_gaussian_indicator(n_cases, grid_size, corr=6.0, device=device)
        self.geology = random_geology(n_cases, device=device)
        self.times = torch.linspace(1.0, 365.0, times_per_case, device=device)  # days
        PR, CP = synthetic_production_curves(self.geology, self.indicators, self.times)
        self.labels_pr = PR  # [B, T]
        self.labels_cp = CP  # [B, T]

    def __len__(self):
        return self.indicators.shape[0] * self.times_per_case

    def __getitem__(self, idx):
        case = idx // self.times_per_case
        t_idx = idx % self.times_per_case
        ind = self.indicators[case]          # [1,H,W]
        geo = self.geology[case]             # [4]
        t = self.times[t_idx:t_idx+1]        # [1]
        pr = self.labels_pr[case, t_idx:t_idx+1]
        cp = self.labels_cp[case, t_idx:t_idx+1]
        return ind, geo, t, pr, cp

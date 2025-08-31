import torch

def summarize_fracture(indicator: torch.Tensor):
    """Return simple stats for debugging (not used by the main pipeline)."""
    B = indicator.shape[0]
    frac_frac = indicator.view(B, -1).mean(dim=1, keepdim=True)
    return torch.cat([frac_frac], dim=1)

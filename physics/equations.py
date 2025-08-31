import torch

def blend_perm(k_matrix: torch.Tensor, k_fracture: torch.Tensor, indicator: torch.Tensor):
    return (1.0 - indicator)*k_matrix + indicator*k_fracture

def viscosity_const():
    return 1.0  # toy constant

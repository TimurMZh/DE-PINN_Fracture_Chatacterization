import torch
import torch.nn.functional as F
import math

def gaussian_kernel2d(kernel_size: int, sigma: float, device=None, dtype=torch.float32):
    ax = torch.arange(kernel_size, device=device, dtype=dtype) - (kernel_size-1)/2
    xx, yy = torch.meshgrid(ax, ax, indexing='ij')
    kernel = torch.exp(-(xx**2 + yy**2) / (2*sigma**2))
    kernel = kernel / kernel.sum()
    return kernel

def truncated_gaussian_indicator(batch: int, size: int, corr: float = 5.0, threshold: float = 0.0, device='cpu'):
    """
    Generate batch of binary fracture indicator fields via smoothing white noise then thresholding.
    corr: approximate correlation length in pixels (controls Gaussian blur sigma).
    """
    noise = torch.randn(batch, 1, size, size, device=device)
    ksz = max(3, int(2*corr) | 1)  # odd
    kernel = gaussian_kernel2d(ksz, sigma=corr/2.0, device=device).view(1,1,ksz,ksz)
    smooth = F.conv2d(noise, kernel, padding=ksz//2)
    # normalize
    smooth = (smooth - smooth.mean(dim=(2,3), keepdim=True)) / (smooth.std(dim=(2,3), keepdim=True) + 1e-6)
    indicator = (smooth > threshold).float()
    return indicator  # [B,1,H,W]

def equivalent_perm_tensor_from_indicator(indicator: torch.Tensor, k_matrix: float = 1e-15, k_fracture: float = 1e-12):
    """
    Very crude mixing: K = (1-M)*Km + M*Kf
    Returns scalar K_eq per cell (isotropic). Extend to tensors if needed.
    """
    return (1.0 - indicator) * k_matrix + indicator * k_fracture

def random_geology(batch: int, device='cpu'):
    """
    Return [um, k0, pw, Lnf] each normalized to ~[0,1] ranges for the toy example.
    """
    um = torch.rand(batch, 1, device=device) * 0.05 + 0.01
    k0 = 10**(torch.rand(batch, 1, device=device)*(-3) - 16)  # ~1e-16..1e-19
    pw = torch.rand(batch, 1, device=device)*3 + 3  # 3..6 MPa
    lnf = torch.rand(batch, 1, device=device)*20 + 5  # 5..25 m
    geo = torch.cat([um, k0, pw, lnf], dim=1)
    return geo

def synthetic_production_curves(geo: torch.Tensor, indicator: torch.Tensor, times: torch.Tensor):
    """
    Construct synthetic 'ground truth' PR(t), CP(t). Deterministic mapping based on simple summary stats:
    - more fracture area => larger initial PR, slower decline
    - higher matrix perm => larger contribution
    This is a placeholder you should replace with your simulator outputs.
    """
    B, _, H, W = indicator.shape
    area = indicator.view(B, -1).mean(dim=1, keepdim=True)  # fracture fraction
    um, k0, pw, lnf = geo[:,0:1], geo[:,1:2], geo[:,2:3], geo[:,3:4]
    # crude scales
    a0 = 1000.0 * (0.5*area + 0.5*(k0/1e-16).clamp(0,5)) * (pw/6.0) * (1.0 + 0.1*lnf/25.0)
    decline = 0.5 - 0.3*area.clamp(0,0.9)  # lower b with more fractures
    # PR(t) ~ a0 * exp(-b t_norm)
    t_norm = times.view(1,-1)/times.max().clamp(min=1.0)
    pr = a0 * torch.exp(-decline * t_norm)
    dt = (times[1]-times[0]).abs().clamp(min=1.0)
    cp = torch.cumsum(pr, dim=1) * dt  # simple integral
    return pr, cp

import torch


def normalized_laplacian(S: torch.Tensor, eps: float = 1e-8):
    degree = S.sum(dim=1) + eps
    D_inv_sqrt = torch.diag(degree.pow(-0.5))
    I = torch.eye(S.size(0), device=S.device, dtype=S.dtype)
    return I - D_inv_sqrt @ S @ D_inv_sqrt

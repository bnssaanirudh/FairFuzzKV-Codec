from typing import Optional

import torch

def k_means(data: torch.Tensor, codebook: torch.Tensor, max_iters: int = 100, tol: float = 1e-4, batch_size: Optional[int] = None) -> torch.Tensor:
    """
    Run k-means on the data with the given initial codebook.
    data: [N, D]
    codebook: [K, D]
    """
    N, D = data.shape
    K = codebook.shape[0]
    device = data.device
    
    for i in range(max_iters):
        prev_codebook = codebook.clone()
        
        counts = torch.zeros(K, device=device, dtype=torch.long)
        new_codebook = torch.zeros_like(codebook)
        
        chunk_size = batch_size if batch_size else N
        
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            batch = data[start:end]
            
            # Compute squared L2 distance: dist(x,y) = x^2 + y^2 - 2xy
            batch_sq = (batch ** 2).sum(dim=1, keepdim=True)
            cb_sq = (codebook ** 2).sum(dim=1).unsqueeze(0)
            dist = batch_sq + cb_sq - 2 * torch.matmul(batch, codebook.t())
            
            best_indices = torch.argmin(dist, dim=1)
            
            counts.scatter_add_(0, best_indices, torch.ones_like(best_indices))
            new_codebook.scatter_add_(0, best_indices.unsqueeze(1).expand(-1, D), batch)
            
        # Empty cluster recovery
        empty_mask = counts == 0
        if empty_mask.any():
            # Replace empty clusters with perturbed version of the most populated cluster
            most_populated = torch.argmax(counts)
            for k in range(K):
                if counts[k] == 0:
                    new_codebook[k] = codebook[most_populated] + torch.randn(D, device=device) * 1e-4
                    counts[k] = 1 # avoid division by zero
                    
        codebook = new_codebook / counts.unsqueeze(1).float()
        
        # Convergence check
        shift = torch.norm(codebook - prev_codebook, dim=1).max().item()
        if shift < tol:
            break
            
    return codebook

def train_lbg(data: torch.Tensor, num_clusters: int, vector_dim: int, seed: int, max_iters: int = 10, tol: float=1e-4, batch_size: Optional[int] = None) -> torch.Tensor:
    """
    Train a codebook using the Linde-Buzo-Gray (LBG) algorithm.
    """
    torch.manual_seed(seed)
    
    # Ensure data is 2D: [N, vector_dim]
    data = data.reshape(-1, vector_dim)
    
    # 1. Start with 1 centroid (the mean)
    codebook = data.mean(dim=0, keepdim=True)
    
    epsilon = 1e-4
    
    while codebook.shape[0] < num_clusters:
        # Split step
        perturbation = torch.randn_like(codebook) * epsilon
        cb_plus = codebook + perturbation
        cb_minus = codebook - perturbation
        codebook = torch.cat([cb_plus, cb_minus], dim=0)
        
        # If we exceeded num_clusters (e.g. if num_clusters is not a power of 2)
        if codebook.shape[0] > num_clusters:
            # We just take the first `num_clusters` to trim it exactly
            codebook = codebook[:num_clusters]
            
        # K-means refinement
        codebook = k_means(data, codebook, max_iters=max_iters, tol=tol, batch_size=batch_size)
        
    return codebook

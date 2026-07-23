import torch
import warnings

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False


class NearestCodewordEncoder:
    def __init__(self, codebook: torch.Tensor, use_faiss: bool = True):
        self.codebook = codebook.contiguous()
        self.K, self.D = self.codebook.shape
        self.device = self.codebook.device
        
        self.use_faiss = use_faiss and HAS_FAISS
        self.index = None
        
        if self.use_faiss:
            # faiss requires CPU numpy arrays
            cb_np = self.codebook.detach().cpu().numpy()
            self.index = faiss.IndexFlatL2(self.D)
            self.index.add(cb_np)

    def encode(self, data: torch.Tensor, chunk_size: int = 16384) -> torch.Tensor:
        """
        Encode data using the nearest codeword.
        data: [N, D]
        Returns:
        indices: [N] (torch.long)
        """
        original_shape = data.shape
        data = data.reshape(-1, self.D)
        N = data.shape[0]
        indices = torch.zeros(N, dtype=torch.long, device=data.device)
        
        if self.use_faiss:
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                batch = data[start:end].detach().cpu().numpy()
                _, I = self.index.search(batch, 1)
                indices[start:end] = torch.from_numpy(I[:, 0]).to(data.device)
        else:
            cb_sq = (self.codebook ** 2).sum(dim=1).unsqueeze(0) # [1, K]
            
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                batch = data[start:end]
                
                batch_sq = (batch ** 2).sum(dim=1, keepdim=True) # [B, 1]
                dist = batch_sq + cb_sq - 2 * torch.matmul(batch, self.codebook.t())
                indices[start:end] = torch.argmin(dist, dim=1)
                
        return indices.reshape(original_shape[:-1])

import torch
from fairfuzzkv_codec.quantization.lbg import train_lbg, k_means

def test_lbg_deterministic():
    data = torch.randn(100, 8)
    cb1 = train_lbg(data, num_clusters=4, vector_dim=8, seed=42, max_iters=5)
    cb2 = train_lbg(data, num_clusters=4, vector_dim=8, seed=42, max_iters=5)
    
    assert cb1.shape == (4, 8)
    assert torch.allclose(cb1, cb2)

def test_k_means_empty_cluster_recovery():
    # Provide an initial codebook with a completely out-of-bounds cluster
    data = torch.randn(100, 8)
    cb_init = data[:3].clone()
    cb_init = torch.cat([cb_init, torch.ones(1, 8) * 1000.0], dim=0) # 4th cluster is empty
    
    cb_out = k_means(data, cb_init, max_iters=5)
    
    # 4th cluster should have been moved towards data
    assert torch.norm(cb_out[3]) < 100.0

def test_lbg_non_power_of_two():
    data = torch.randn(100, 8)
    cb = train_lbg(data, num_clusters=3, vector_dim=8, seed=42, max_iters=5)
    assert cb.shape == (3, 8)

import torch
from fairfuzzkv_codec.quantization.nearest_codeword import NearestCodewordEncoder, HAS_FAISS
import pytest

def test_nearest_codeword_pytorch():
    data = torch.tensor([[1.0, 1.0], [5.0, 5.0], [-1.0, -1.0]])
    codebook = torch.tensor([[0.0, 0.0], [4.0, 4.0]])
    
    encoder = NearestCodewordEncoder(codebook, use_faiss=False)
    indices = encoder.encode(data)
    
    assert indices.tolist() == [0, 1, 0]

@pytest.mark.skipif(not HAS_FAISS, reason="faiss not installed")
def test_nearest_codeword_faiss_matches_pytorch():
    data = torch.randn(100, 8)
    codebook = torch.randn(16, 8)
    
    enc_torch = NearestCodewordEncoder(codebook, use_faiss=False)
    idx_torch = enc_torch.encode(data)
    
    enc_faiss = NearestCodewordEncoder(codebook, use_faiss=True)
    idx_faiss = enc_faiss.encode(data)
    
    assert torch.equal(idx_torch, idx_faiss)

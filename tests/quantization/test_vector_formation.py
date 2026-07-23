import torch
from fairfuzzkv_codec.quantization.vector_formation import VectorFormationPolicy, reshape_to_vectors, reshape_to_original

def test_contiguous_dim_roundtrip():
    # [layers, batch, heads, seq, head_dim]
    kv = torch.randn(2, 1, 4, 16, 32)
    vecs, orig_shape = reshape_to_vectors(kv, VectorFormationPolicy.CONTIGUOUS_DIM, 8)
    # 32 / 8 = 4 vectors per head_dim
    assert vecs.shape == (2, 1, 4, 16, 4, 8)
    
    recon = reshape_to_original(vecs, orig_shape, VectorFormationPolicy.CONTIGUOUS_DIM)
    assert recon.shape == kv.shape
    assert torch.equal(recon, kv)

def test_cross_token_roundtrip():
    # [layers, batch, heads, seq, head_dim]
    kv = torch.randn(2, 1, 4, 18, 32) # seq=18 not div by 8
    vecs, orig_shape = reshape_to_vectors(kv, VectorFormationPolicy.CROSS_TOKEN, 8)
    
    # seq=18 padded to 24 (next multiple of 8)
    # 24 / 8 = 3
    assert vecs.shape == (2, 1, 4, 3, 32, 8)
    
    recon = reshape_to_original(vecs, orig_shape, VectorFormationPolicy.CROSS_TOKEN)
    assert recon.shape == kv.shape
    assert torch.equal(recon, kv)

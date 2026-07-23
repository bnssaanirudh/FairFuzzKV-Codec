import pytest
import torch
import itertools

from fairfuzzkv_codec.codec.vector_quant import VectorQuantCodec, VectorGranularity
from fairfuzzkv_codec.quantization.vector_formation import VectorFormationPolicy

def _sample_kv():
    torch.manual_seed(0)
    return torch.randn(2, 1, 4, 16, 32) # [layers, batch, heads, seq, head_dim]

GRANULARITIES = [
    VectorGranularity.PER_TENSOR, 
    VectorGranularity.PER_LAYER, 
    VectorGranularity.PER_HEAD
    # COHORT_CONDITIONED is tested separately since it requires cohort_labels
]
POLICIES = [VectorFormationPolicy.CONTIGUOUS_DIM, VectorFormationPolicy.CROSS_TOKEN]
CLUSTERS = [16, 256]

@pytest.mark.parametrize(
    "granularity,policy,clusters", list(itertools.product(GRANULARITIES, POLICIES, CLUSTERS))
)
def test_vector_quant_round_trip(granularity, policy, clusters):
    K = _sample_kv()
    vector_dim = 8
    
    codec = VectorQuantCodec(
        "hash", tensor_name="k", vector_dim=vector_dim, num_clusters=clusters, 
        granularity=granularity, policy=policy, use_faiss=False
    )
    
    stream, meta = codec.encode_prefill(K)
    recon = codec.decode(stream, meta, tuple(meta["full_shape"]), torch.float32, "cpu")
    
    assert recon.shape == K.shape
    assert torch.isfinite(recon).all()

def test_codebook_overhead_accounting():
    K = _sample_kv()
    codec = VectorQuantCodec("hash", tensor_name="k", vector_dim=8, num_clusters=16, granularity=VectorGranularity.PER_TENSOR, use_faiss=False)
    
    stream, meta = codec.encode_prefill(K)
    report = meta["accountant_report"]
    
    # 16 clusters, dim 8, float32 = 16 * 8 * 4 = 512 bytes overhead for the codebook
    components = report["components"]
    assert "tensor_data_global_codebook" in components
    codebook_bytes = components["tensor_data_global_codebook"]
    assert codebook_bytes >= 512 # includes header overhead
    
    # Int4 indices for K.numel() / 8 elements
    num_vecs = K.numel() // 8
    expected_index_bytes = num_vecs // 2
    assert components["tensor_data_global_indices"] >= expected_index_bytes

def test_deterministic_byte_output():
    K = _sample_kv()
    codec1 = VectorQuantCodec("hash", tensor_name="k", vector_dim=8, num_clusters=16, use_faiss=False, seed=42)
    codec2 = VectorQuantCodec("hash", tensor_name="k", vector_dim=8, num_clusters=16, use_faiss=False, seed=42)
    
    stream1, _ = codec1.encode_prefill(K)
    stream2, _ = codec2.encode_prefill(K)
    
    assert stream1 == stream2

def test_cohort_conditioned():
    K = _sample_kv() # shape [2, 1, 4, 16, 32] -> seq_len is 16
    codec = VectorQuantCodec("hash", tensor_name="k", vector_dim=8, num_clusters=16, granularity=VectorGranularity.COHORT_CONDITIONED, use_faiss=False)
    
    # 2 cohorts
    cohort_labels = torch.tensor([0]*8 + [1]*8) 
    
    stream, meta = codec.encode_prefill(K, cohort_labels=cohort_labels)
    # decode for cohort_conditioned requires cohort_labels, which isn't currently supported by the decode API
    # so we just verify encode_prefill succeeds and produces the expected metadata
    assert "accountant_report" in meta
    components = meta["accountant_report"]["components"]
    assert "tensor_data_cohort_0_codebook" in components
    assert "tensor_data_cohort_1_codebook" in components

import torch
from typing import List, Tuple, Dict
from fairfuzzkv_codec.quantization.uniform import compute_scales_and_zeropoints, quantize_uniform, dequantize_uniform
from fairfuzzkv_codec.quantization.lbg import train_lbg
from fairfuzzkv_codec.quantization.nearest_codeword import NearestCodewordEncoder
from fairfuzzkv_codec.quantization.metrics import compute_distortion

def measure_scalar_rd(tensor: torch.Tensor, bit_options: List[int]) -> Tuple[List[float], List[float]]:
    """
    Measure rate-distortion for scalar quantization.
    Returns: (bits_per_element_list, mse_list)
    """
    rates = []
    distortions = []
    for b in sorted(bit_options):
        scale, zp = compute_scales_and_zeropoints(tensor, num_bits=b, symmetric=True, dim=None)
        q_tensor = quantize_uniform(tensor, num_bits=b, scale=scale, zero_point=zp, symmetric=True)
        recon = dequantize_uniform(q_tensor, scale=scale, zero_point=zp, dtype=tensor.dtype)
        
        mse = compute_distortion(tensor, recon).mse
        rates.append(float(b))
        distortions.append(mse)
    return rates, distortions

def measure_lbg_rd(tensor: torch.Tensor, bit_options: List[int], vector_dim: int = 64) -> Tuple[List[float], List[float]]:
    """
    Measure rate-distortion for LBG vector quantization.
    Here `bit_options` is the number of bits for the codebook index (e.g. 4, 8, 12).
    """
    rates = []
    distortions = []
    for b in sorted(bit_options):
        num_clusters = 2 ** b
        # Train LBG
        codebook = train_lbg(tensor, num_clusters=num_clusters, vector_dim=vector_dim, seed=42, max_iters=10)
        
        # Encode
        encoder = NearestCodewordEncoder(codebook)
        indices = encoder.encode(tensor)
        
        # Decode
        recon = codebook[indices].view(tensor.shape).to(tensor.dtype)
        
        mse = compute_distortion(tensor, recon).mse
        
        # Bits per element = b / vector_dim
        bpe = float(b) / vector_dim
        rates.append(bpe)
        distortions.append(mse)
    return rates, distortions

def measure_cohort_rd_curves(
    tensor: torch.Tensor, 
    cohort_mask: torch.Tensor, 
    bit_options: List[int], 
    method: str = "scalar",
    vector_dim: int = 64
) -> Tuple[List[float], List[float]]:
    """
    Measures the RD curve for a specific cohort (given by a boolean mask).
    """
    masked_tensor = tensor[cohort_mask]
    if masked_tensor.numel() == 0:
        return [], []
        
    if method == "scalar":
        return measure_scalar_rd(masked_tensor, bit_options)
    elif method == "lbg":
        return measure_lbg_rd(masked_tensor, bit_options, vector_dim=vector_dim)
    else:
        raise ValueError(f"Unknown quantization method: {method}")

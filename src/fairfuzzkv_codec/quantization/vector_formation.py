import enum
import torch
from typing import Tuple

class VectorFormationPolicy(enum.Enum):
    CONTIGUOUS_DIM = "contiguous_dim"
    CROSS_TOKEN = "cross_token"

def reshape_to_vectors(tensor: torch.Tensor, policy: VectorFormationPolicy, vector_dim: int) -> Tuple[torch.Tensor, Tuple[int, ...]]:
    """
    Reshapes the KV cache tensor into a batch of vectors for vector quantization.
    tensor: expected shape [layers, batch, heads, seq_len, head_dim]
    Returns:
        reshaped_tensor: tensor where the last dimension is vector_dim
        original_shape: the original shape to be used in reshape_to_original
    """
    orig_shape = tuple(tensor.shape)
    
    if policy == VectorFormationPolicy.CONTIGUOUS_DIM:
        if orig_shape[-1] % vector_dim != 0:
            raise ValueError(f"head_dim {orig_shape[-1]} must be divisible by vector_dim {vector_dim}")
        reshaped = tensor.view(*orig_shape[:-1], orig_shape[-1] // vector_dim, vector_dim)
        return reshaped, orig_shape

    elif policy == VectorFormationPolicy.CROSS_TOKEN:
        seq_len = orig_shape[3]
        pad_len = (vector_dim - (seq_len % vector_dim)) % vector_dim
        if pad_len > 0:
            tensor = torch.nn.functional.pad(tensor, (0, 0, 0, pad_len))
        
        padded_shape = tensor.shape
        # [layers, batch, heads, seq_len // vector_dim, vector_dim, head_dim]
        reshaped = tensor.view(*padded_shape[:3], padded_shape[3] // vector_dim, vector_dim, padded_shape[4])
        # [layers, batch, heads, seq_len // vector_dim, head_dim, vector_dim]
        reshaped = reshaped.transpose(-1, -2).contiguous()
        return reshaped, orig_shape
    
    else:
        raise ValueError(f"Unsupported policy {policy}")

def reshape_to_original(tensor: torch.Tensor, orig_shape: Tuple[int, ...], policy: VectorFormationPolicy) -> torch.Tensor:
    """
    Reconstructs the original KV cache shape from the vector representation.
    """
    if policy == VectorFormationPolicy.CONTIGUOUS_DIM:
        return tensor.view(orig_shape)
    
    elif policy == VectorFormationPolicy.CROSS_TOKEN:
        # tensor is [layers, batch, heads, padded_seq_len // vector_dim, head_dim, vector_dim]
        # transpose back to [..., vector_dim, head_dim]
        tensor = tensor.transpose(-1, -2).contiguous()
        # view as [layers, batch, heads, padded_seq_len, head_dim]
        padded_seq_len = tensor.shape[3] * tensor.shape[4]
        tensor = tensor.view(*orig_shape[:3], padded_seq_len, orig_shape[4])
        # truncate padding
        seq_len = orig_shape[3]
        if seq_len < padded_seq_len:
            tensor = tensor[:, :, :, :seq_len, :]
        return tensor

    else:
        raise ValueError(f"Unsupported policy {policy}")

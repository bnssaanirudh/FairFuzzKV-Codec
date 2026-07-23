import torch
from typing import Any, Dict, Optional, Tuple, List
import enum

from fairfuzzkv_codec.codec.base import BaseCodec
from fairfuzzkv_codec.codec.binary_serializer import BinarySerializer
from fairfuzzkv_codec.quantization.vector_formation import VectorFormationPolicy, reshape_to_vectors, reshape_to_original
from fairfuzzkv_codec.quantization.lbg import train_lbg
from fairfuzzkv_codec.quantization.nearest_codeword import NearestCodewordEncoder
from fairfuzzkv_codec.quantization.packing import pack_int4

# KV tensor shape convention: [layers, batch, heads, seq_len, head_dim].
LAYER_DIM = 0
HEAD_DIM = 2

class VectorGranularity(enum.Enum):
    PER_TENSOR = "per_tensor"
    PER_LAYER = "per_layer"
    PER_HEAD = "per_head"

class VectorQuantCodec(BaseCodec):
    def __init__(
        self,
        config_hash: str,
        tensor_name: str,
        vector_dim: int,
        num_clusters: int,
        granularity: VectorGranularity = VectorGranularity.PER_TENSOR,
        policy: VectorFormationPolicy = VectorFormationPolicy.CONTIGUOUS_DIM,
        seed: int = 42,
        use_faiss: bool = True
    ):
        if tensor_name not in ("k", "v"):
            raise ValueError(f"tensor_name must be 'k' or 'v', got {tensor_name!r}")
        self.config_hash = config_hash
        self.tensor_name = tensor_name
        self.vector_dim = vector_dim
        self.num_clusters = num_clusters
        self.granularity = granularity
        self.policy = policy
        self.seed = seed
        self.use_faiss = use_faiss

    def encode_prefill(self, kv_cache: torch.Tensor) -> Tuple[bytes, Dict[str, Any]]:
        if torch.isnan(kv_cache).any():
            raise ValueError("VectorQuantCodec cannot quantize a tensor containing NaN values")

        num_layers = kv_cache.size(LAYER_DIM)
        num_heads = kv_cache.size(HEAD_DIM)

        tensors: Dict[str, torch.Tensor] = {}
        metadata: Dict[str, Any] = {
            "tensor_name": self.tensor_name,
            "vector_dim": self.vector_dim,
            "num_clusters": self.num_clusters,
            "granularity": self.granularity.value,
            "policy": self.policy.value,
            "full_shape": list(kv_cache.shape),
            "group_keys": [],
        }
        
        vectors, original_vec_shape = reshape_to_vectors(kv_cache, self.policy, self.vector_dim)
        # vectors shape: [layers, batch, heads, seq, sub_dim, vector_dim] (if contiguous)
        
        # We need to iterate based on granularity
        if self.granularity == VectorGranularity.PER_TENSOR:
            groups = [("global", None)]
        elif self.granularity == VectorGranularity.PER_LAYER:
            groups = [(f"layer_{i}", (i, None)) for i in range(num_layers)]
        elif self.granularity == VectorGranularity.PER_HEAD:
            groups = [(f"layer_{i}_head_{j}", (i, j)) for i in range(num_layers) for j in range(num_heads)]
        else:
            raise ValueError(f"Unsupported granularity: {self.granularity}")

        # Ensure indices fit in 4-bit, 8-bit, or 16-bit
        bits_per_index = 4 if self.num_clusters <= 16 else 8 if self.num_clusters <= 256 else 16
        
        for key, loc in groups:
            metadata["group_keys"].append(key)
            
            # Slice vectors
            if loc is None:
                group_vecs = vectors
            elif loc[1] is None:
                layer_idx = loc[0]
                group_vecs = vectors.select(LAYER_DIM, layer_idx).unsqueeze(LAYER_DIM)
            else:
                layer_idx, head_idx = loc
                group_vecs = vectors.select(LAYER_DIM, layer_idx).unsqueeze(LAYER_DIM).select(HEAD_DIM, head_idx).unsqueeze(HEAD_DIM)
                
            group_vecs_flat = group_vecs.reshape(-1, self.vector_dim)
            if group_vecs_flat.shape[0] == 0:
                continue

            # Train codebook
            codebook = train_lbg(group_vecs_flat, self.num_clusters, self.vector_dim, self.seed)
            tensors[f"{key}_codebook"] = codebook.contiguous()
            metadata[f"{key}_codebook_dtype"] = "float32"
            metadata[f"{key}_codebook_shape"] = list(codebook.shape)
            
            # Encode
            encoder = NearestCodewordEncoder(codebook, use_faiss=self.use_faiss)
            indices = encoder.encode(group_vecs_flat) # [N]
            
            # Pack
            if bits_per_index == 4:
                packed = pack_int4(indices.to(torch.uint8), signed=False)
                tensors[f"{key}_indices"] = packed
                metadata[f"{key}_indices_dtype"] = "uint8"
                metadata[f"{key}_indices_shape"] = [packed.numel()]
                metadata[f"{key}_num_elements"] = indices.numel()
            elif bits_per_index == 8:
                packed = indices.to(torch.uint8)
                tensors[f"{key}_indices"] = packed
                metadata[f"{key}_indices_dtype"] = "uint8"
                metadata[f"{key}_indices_shape"] = [packed.numel()]
                metadata[f"{key}_num_elements"] = indices.numel()
            else:
                packed = indices.to(torch.int16) # we don't pack int16 specifically in packing.py
                tensors[f"{key}_indices"] = packed
                metadata[f"{key}_indices_dtype"] = "int16"
                metadata[f"{key}_indices_shape"] = [packed.numel()]
                metadata[f"{key}_num_elements"] = indices.numel()
                
            metadata[f"{key}_group_shape"] = list(group_vecs.shape)

        byte_stream, accountant = BinarySerializer.serialize(self.config_hash, tensors, metadata)
        
        # Adjust accountant logical bits: Codebook overhead must be explicitly amortized.
        # It's done natively because `accountant.report()` counts the bytes of `tensors`.
        # So codebook bytes will be counted as overhead correctly!
        
        metadata["accountant_report"] = accountant.report()
        # Override logical bits computation to consider indices logic bits.
        # By default the serializer assumes 8 bits per byte, but logical bit calculation in 
        # scalar codec overrides it for int4.
        
        # Actually accountant just reports `total_bytes * 8`. We'll compute bits_per_element at eval time.
        
        return byte_stream, metadata

    def decode(
        self, byte_stream: bytes, metadata: Dict[str, Any], shape: Tuple[int, ...], dtype: torch.dtype, device: str
    ) -> torch.Tensor:
        _config_hash, meta, tensors = BinarySerializer.deserialize(byte_stream)
        
        policy = VectorFormationPolicy(meta["policy"])
        vector_dim = meta["vector_dim"]
        num_clusters = meta["num_clusters"]
        
        # We need to reconstruct the `vectors` tensor first
        # But we need its shape. We can reconstruct piecemeal or allocate the full `vectors` buffer
        # Let's allocate a full zero tensor for vectors
        # What is the shape of `vectors`? We can just pass a zero tensor to `reshape_to_vectors` to get the shape!
        dummy_full = torch.zeros(tuple(meta["full_shape"]), dtype=dtype, device=device)
        dummy_vectors, orig_vec_shape = reshape_to_vectors(dummy_full, policy, vector_dim)
        reconstructed_vectors = torch.zeros_like(dummy_vectors)
        
        bits_per_index = 4 if num_clusters <= 16 else 8 if num_clusters <= 256 else 16

        for key in meta["group_keys"]:
            if f"{key}_indices" not in tensors:
                continue
                
            codebook = tensors[f"{key}_codebook"].to(device, dtype=dtype)
            packed_indices = tensors[f"{key}_indices"].to(device)
            num_elements = meta[f"{key}_num_elements"]
            group_shape = tuple(meta[f"{key}_group_shape"])
            
            if bits_per_index == 4:
                from fairfuzzkv_codec.quantization.packing import unpack_int4
                indices = unpack_int4(packed_indices, num_elements, signed=False).to(torch.long)
            else:
                indices = packed_indices.to(torch.long)
                
            group_recon = codebook[indices].reshape(group_shape)
            
            # place group_recon into reconstructed_vectors
            if "head" in key:
                # PER_HEAD: key format is layer_{i}_head_{j}
                parts = key.split("_")
                l = int(parts[1])
                h = int(parts[3])
                reconstructed_vectors.select(LAYER_DIM, l).select(HEAD_DIM-1, h).copy_(group_recon.squeeze(LAYER_DIM).squeeze(HEAD_DIM-1))
            elif "layer" in key:
                # PER_LAYER: key format is layer_{i}
                l = int(key.split("_")[1])
                reconstructed_vectors.select(LAYER_DIM, l).copy_(group_recon.squeeze(LAYER_DIM))
            else:
                # PER_TENSOR
                reconstructed_vectors.copy_(group_recon)

        output = reshape_to_original(reconstructed_vectors, tuple(meta["full_shape"]), policy)
        return output

    def encode_decode_step(self, new_token_kv: torch.Tensor, current_state: Any) -> Tuple[bytes, torch.Tensor, Any]:
        return b"", new_token_kv, current_state

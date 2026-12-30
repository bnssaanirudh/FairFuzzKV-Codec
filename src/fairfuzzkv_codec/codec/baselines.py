import torch
import json
from typing import Tuple, Dict, Any
from fairfuzzkv_codec.codec.base import BaseCodec
from fairfuzzkv_codec.codec.binary_serializer import BinarySerializer, ByteAccountant
from fairfuzzkv_codec.codec.format_v1 import FairFuzzKVWriter, FairFuzzKVReader
from fairfuzzkv_codec.metadata_coding.golomb_rice import GolombRiceEncoder
from fairfuzzkv_codec.quantization.uniform import compute_scales_and_zeropoints, quantize_uniform, dequantize_uniform
from fairfuzzkv_codec.pruning.topk import compute_topk_mask

class FullKVFP16Codec(BaseCodec):
    def __init__(self, config_hash: str):
        self.config_hash = config_hash

    def encode_prefill(self, kv_cache: torch.Tensor) -> Tuple[bytes, Dict[str, Any]]:
        tensor_fp16 = kv_cache.to(torch.float16)
        tensors = {"kv": tensor_fp16}
        metadata: Dict[str, Any] = {
            "kv_shape": list(tensor_fp16.shape),
            "kv_dtype": "float16",
        }
        
        byte_stream, accountant = BinarySerializer.serialize(self.config_hash, tensors, metadata)
        metadata["accountant_report"] = accountant.report()
        return byte_stream, metadata

    def decode(self, byte_stream: bytes, metadata: Dict[str, Any], shape: Tuple[int, ...], dtype: torch.dtype, device: str) -> torch.Tensor:
        config_hash, meta, tensors = BinarySerializer.deserialize(byte_stream)
        return tensors["kv"].to(device=device, dtype=dtype)

    def encode_decode_step(self, new_token_kv: torch.Tensor, current_state: Any) -> Tuple[bytes, torch.Tensor, Any]:
        return b"", new_token_kv, current_state


class UniformQuantCodec(BaseCodec):
    def __init__(self, config_hash: str, num_bits: int, symmetric: bool = True, per_channel: bool = True):
        self.config_hash = config_hash
        self.num_bits = num_bits
        self.symmetric = symmetric
        # If per_channel, we assume channel is the last dimension (head_dim)
        self.dim = -1 if per_channel else None

    def encode_prefill(self, kv_cache: torch.Tensor) -> Tuple[bytes, Dict[str, Any]]:
        scale, zp = compute_scales_and_zeropoints(kv_cache, self.num_bits, self.symmetric, self.dim)
        q_tensor = quantize_uniform(kv_cache, self.num_bits, scale, zp, self.symmetric)
        
        tensors = {
            "kv": q_tensor,
            "scale": scale.to(torch.float32),
            "zp": zp.to(torch.float32)
        }
        
        metadata: Dict[str, Any] = {
            "kv_shape": list(q_tensor.shape),
            "kv_dtype": "int8",
            "kv_logical_bits_per_element": self.num_bits,
            "scale_shape": list(scale.shape),
            "scale_dtype": "float32",
            "zp_shape": list(zp.shape),
            "zp_dtype": "float32",
            "symmetric": self.symmetric,
            "num_bits": self.num_bits
        }
        
        byte_stream, accountant = BinarySerializer.serialize(self.config_hash, tensors, metadata)
        metadata["accountant_report"] = accountant.report()
        return byte_stream, metadata

    def decode(self, byte_stream: bytes, metadata: Dict[str, Any], shape: Tuple[int, ...], dtype: torch.dtype, device: str) -> torch.Tensor:
        config_hash, meta, tensors = BinarySerializer.deserialize(byte_stream)
        
        q_tensor = tensors["kv"].to(device)
        scale = tensors["scale"].to(device)
        zp = tensors["zp"].to(device)
        
        deq_tensor = dequantize_uniform(q_tensor, scale, zp, dtype=dtype)
        return deq_tensor

    def encode_decode_step(self, new_token_kv: torch.Tensor, current_state: Any) -> Tuple[bytes, torch.Tensor, Any]:
        return b"", new_token_kv, current_state


class TopKCodec(BaseCodec):
    def __init__(self, config_hash: str, retention_ratio: float):
        self.config_hash = config_hash
        self.retention_ratio = retention_ratio

    def encode_prefill(self, kv_cache: torch.Tensor) -> Tuple[bytes, Dict[str, Any]]:
        mask = compute_topk_mask(kv_cache, self.retention_ratio)
        
        # We encode token indices, not element indices.
        # mask is [L, B, H, S, 1]. token_mask is [L, B, H, S]
        token_mask = mask.squeeze(-1)
        flat_token_mask = token_mask.flatten()
        
        retained_indices = torch.nonzero(flat_token_mask).squeeze(-1).tolist()
        # retained_values shape: [num_retained, head_dim]
        retained_values = kv_cache[token_mask].to(torch.float16)
        
        # Serialize with Format V1 natively
        accountant = ByteAccountant()
        writer = FairFuzzKVWriter(self.config_hash)
        
        # 1. Metadata
        metadata: Dict[str, Any] = {
            "kv_shape": list(kv_cache.shape),
            "kv_dtype": "float16",
            "retention_ratio": self.retention_ratio,
            "max_index": flat_token_mask.numel() - 1,
            "num_retained": len(retained_indices)
        }
        meta_bytes = json.dumps(metadata).encode("utf-8")
        writer.add_section(1, meta_bytes)
        
        header_overhead = 25 + len(self.config_hash.encode("utf-8")) + 22 * 3
        accountant.add_component("format_v1_overhead", header_overhead, header_overhead * 8)
        accountant.add_component("metadata", len(meta_bytes), len(meta_bytes) * 8)
        
        # 2. Golomb-Rice encoded mask
        encoded_mask = GolombRiceEncoder.encode(retained_indices, metadata["max_index"])
        writer.add_section(3, encoded_mask)  # Section 3 = Sparse Mask
        accountant.add_component("sparse_mask", len(encoded_mask), len(encoded_mask) * 8)
        
        # 3. Retained Values
        val_bytes = retained_values.cpu().numpy().tobytes()
        writer.add_section(2, val_bytes)  # Section 2 = Tensor Data
        accountant.add_component("tensor_data_retained", len(val_bytes), len(val_bytes) * 8)
        
        byte_stream = writer.finalize()
        # The writer above owns an in-memory stream, so finalize returns bytes.
        assert byte_stream is not None
        metadata["accountant_report"] = accountant.report()
        return byte_stream, metadata

    def decode(self, byte_stream: bytes, metadata: Dict[str, Any], shape: Tuple[int, ...], dtype: torch.dtype, device: str) -> torch.Tensor:
        reader = FairFuzzKVReader(byte_stream)
        
        meta_bytes = reader.get_sections(1)[0]
        meta = json.loads(meta_bytes.decode("utf-8"))
        
        encoded_mask = reader.get_sections(3)[0]
        retained_indices = GolombRiceEncoder.decode(encoded_mask)
        
        val_bytes = reader.get_sections(2)[0]
        import numpy as np
        np_vals = np.frombuffer(val_bytes, dtype=np.float16).reshape(meta["num_retained"], meta["kv_shape"][-1])
        torch_vals = torch.from_numpy(np_vals.copy()).to(device=device, dtype=dtype)
        
        # Reconstruct full tensor
        reconstructed = torch.zeros(meta["kv_shape"], dtype=dtype, device=device)
        reconstructed_view = reconstructed.view(-1, meta["kv_shape"][-1])
        if retained_indices:
            reconstructed_view[retained_indices] = torch_vals
            
        metadata["diagnostics"] = {
            "completeness_ratio": meta["num_retained"] / meta["max_index"] if meta["max_index"] > 0 else 1.0,
            "reconstructed_tokens": meta["num_retained"],
            "total_tokens": meta["max_index"] + 1
        }
        
        return reconstructed

    def encode_decode_step(self, new_token_kv: torch.Tensor, current_state: Any) -> Tuple[bytes, torch.Tensor, Any]:
        return b"", new_token_kv, current_state

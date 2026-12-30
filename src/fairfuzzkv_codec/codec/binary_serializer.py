import struct
import math
import json
import numpy as np
from typing import Dict, Any, Tuple
import torch
from fairfuzzkv_codec.codec.format_v1 import FairFuzzKVWriter, FairFuzzKVReader

class ByteAccountant:
    """Accounts for logical bits vs serialized size overhead."""
    def __init__(self):
        self.logical_bits = 0
        self.serialized_bytes = 0
        self.components: Dict[str, int] = {}
        
    def add_component(self, name: str, size_in_bytes: int, logical_bits: int):
        self.components[name] = size_in_bytes
        self.serialized_bytes += size_in_bytes
        self.logical_bits += logical_bits

    def add_logical_only_component(self, name: str, logical_bits: int):
        """Track a component that contributes to the theoretical logical
        bit-budget but was never actually written into the serialized byte
        stream (e.g. a baseline that stores pruned data densely instead of
        packing a real sparse mask/index list). Must never add to
        serialized_bytes, or the report would claim a file size larger than
        the actual returned bytes."""
        self.components[name] = 0
        self.logical_bits += logical_bits
        
    def report(self) -> Dict[str, Any]:
        return {
            "logical_bits": self.logical_bits,
            "serialized_bytes": self.serialized_bytes,
            "overhead_bytes": self.serialized_bytes - math.ceil(self.logical_bits / 8.0),
            "components": self.components
        }

class BinarySerializer:
    """Strict binary layout serializer for quantized/pruned KV tensors.
    Now wraps the robust Format V1 stream."""
    
    SECTION_METADATA = 1
    SECTION_TENSOR = 2

    @staticmethod
    def serialize(config_hash: str, tensors: Dict[str, torch.Tensor], metadata: Dict[str, Any]) -> Tuple[bytes, ByteAccountant]:
        """
        Serialize tensors and metadata to a binary format.
        """
        accountant = ByteAccountant()
        writer = FairFuzzKVWriter(config_hash)
        
        # 1. Metadata Section
        meta_bytes = json.dumps(metadata).encode("utf-8")
        writer.add_section(1, meta_bytes)
        
        # Calculate exactly the header overhead of Format V1
        # Magic(4) + Version(1) + Endian(4) + HashLen(4) + Hash(H) + NumSec(4) + DirOffset(8)
        # = 25 + H bytes. Plus 22 bytes per section.
        hash_bytes = config_hash.encode("utf-8")
        num_sections = 1 + len(tensors)
        header_overhead = 25 + len(hash_bytes) + 22 * num_sections
        accountant.add_component("format_v1_overhead", header_overhead, header_overhead * 8)
        accountant.add_component("metadata", len(meta_bytes), len(meta_bytes) * 8)
        
        # Tensors sections
        for name, tensor in tensors.items():
            name_bytes = name.encode("utf-8")
            t_bytes = tensor.cpu().numpy().tobytes()
            # We pack the name length and name string, then the raw bytes.
            payload = struct.pack(f"<B{len(name_bytes)}s", len(name_bytes), name_bytes) + t_bytes
            writer.add_section(BinarySerializer.SECTION_TENSOR, payload)
            
            logical_bits = tensor.numel() * (tensor.element_size() * 8)
            if metadata.get(f"{name}_logical_bits_per_element"):
                logical_bits = int(tensor.numel() * metadata[f"{name}_logical_bits_per_element"])
                
            # Previously this was `8 + len(t_bytes)`. Now the overhead inside the payload is the name string.
            accountant.add_component(f"tensor_data_{name}", len(payload), 8 + len(name_bytes)*8 + logical_bits)
            
        final_bytes = writer.finalize()
        # The writer above owns an in-memory stream, so finalize returns bytes.
        assert final_bytes is not None
        return final_bytes, accountant

    @staticmethod
    def deserialize(data: bytes) -> Tuple[str, Dict[str, Any], Dict[str, torch.Tensor]]:
        """Deserialize the binary format back into config hash, metadata, and tensors."""
        reader = FairFuzzKVReader(data)
        config_hash = reader.config_hash
        
        # Metadata
        meta_sections = reader.get_sections(BinarySerializer.SECTION_METADATA)
        if not meta_sections:
            raise ValueError("Missing metadata section")
        metadata = json.loads(meta_sections[0].decode("utf-8"))
        
        # Tensors
        tensors = {}
        for t_payload in reader.get_sections(BinarySerializer.SECTION_TENSOR):
            name_len = struct.unpack_from("<B", t_payload, 0)[0]
            name = struct.unpack_from(f"<{name_len}s", t_payload, 1)[0].decode("utf-8")
            t_bytes = t_payload[1 + name_len:]
            
            shape = metadata[f"{name}_shape"]
            dtype_str = metadata[f"{name}_dtype"]
            
            np_dtype: Any
            if dtype_str == "int8":
                np_dtype, torch_dtype = np.int8, torch.int8
            elif dtype_str == "uint8":
                np_dtype, torch_dtype = np.uint8, torch.uint8
            elif dtype_str == "float16":
                np_dtype, torch_dtype = np.float16, torch.float16
            elif dtype_str == "float32":
                np_dtype, torch_dtype = np.float32, torch.float32
            elif dtype_str == "int32":
                np_dtype, torch_dtype = np.int32, torch.int32
            elif dtype_str == "int64":
                np_dtype, torch_dtype = np.int64, torch.int64
            else:
                raise ValueError(f"Unsupported deserialization dtype: {dtype_str}")
                
            np_arr = np.frombuffer(t_bytes, dtype=np_dtype).reshape(shape)
            tensors[name] = torch.from_numpy(np_arr.copy()).to(torch_dtype)
            
        return config_hash, metadata, tensors

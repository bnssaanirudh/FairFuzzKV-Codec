import math
import struct
from typing import List, Tuple

class BitWriter:
    def __init__(self):
        self.buffer = bytearray()
        self.current_byte = 0
        self.bit_count = 0

    def write_bit(self, bit: int):
        self.current_byte = (self.current_byte << 1) | (bit & 1)
        self.bit_count += 1
        if self.bit_count == 8:
            self.buffer.append(self.current_byte)
            self.current_byte = 0
            self.bit_count = 0

    def write_bits(self, val: int, num_bits: int):
        for i in range(num_bits - 1, -1, -1):
            self.write_bit((val >> i) & 1)

    def flush(self) -> bytes:
        if self.bit_count > 0:
            self.buffer.append(self.current_byte << (8 - self.bit_count))
        res = bytes(self.buffer)
        self.buffer.clear()
        self.current_byte = 0
        self.bit_count = 0
        return res

class BitReader:
    def __init__(self, data: bytes):
        self.data = data
        self.byte_pos = 0
        self.bit_pos = 0

    def read_bit(self) -> int:
        if self.byte_pos >= len(self.data):
            raise EOFError("End of bit stream")
        bit = (self.data[self.byte_pos] >> (7 - self.bit_pos)) & 1
        self.bit_pos += 1
        if self.bit_pos == 8:
            self.bit_pos = 0
            self.byte_pos += 1
        return bit

    def read_bits(self, num_bits: int) -> int:
        val = 0
        for _ in range(num_bits):
            val = (val << 1) | self.read_bit()
        return val


class GolombRiceEncoder:
    """Encodes a sorted list of unique indices (e.g. retention positions)."""
    
    # Modes
    MODE_RICE = 0
    MODE_RLE = 1
    MODE_BITMAP = 2

    @staticmethod
    def encode(indices: List[int], max_index: int) -> bytes:
        if not indices:
            # Empty list
            return struct.pack("<BI", 3, max_index) # Mode 3 = empty
            
        # Compute gaps
        gaps = []
        last = -1
        for idx in indices:
            gaps.append(idx - last - 1)
            last = idx
            
        # 1. Evaluate Rice Coding
        mean_gap = sum(gaps) / len(gaps)
        k = max(0, int(math.ceil(math.log2(math.log(2) * mean_gap)))) if mean_gap > 0 else 0
        m = 1 << k
        
        # Estimate Rice bits
        rice_bits = 0
        for g in gaps:
            q = g >> k
            rice_bits += (q + 1) + k
            
        # 2. Evaluate RLE (run length encoding of the bitmap)
        # Assuming 16-bit run lengths for alternating 0s and 1s
        rle_bits = 0
        # Not perfectly optimal for highly sparse, but standard 16-bit counts
        runs = []
        current_bit = 0
        current_run = 0
        bitmap_len = max_index + 1
        bitmap = [0] * bitmap_len
        for idx in indices:
            bitmap[idx] = 1
            
        for b in bitmap:
            if b == current_bit:
                current_run += 1
            else:
                runs.append(current_run)
                current_bit = b
                current_run = 1
        runs.append(current_run)
        rle_bits = len(runs) * 16
        
        # 3. Evaluate Bitmap
        bitmap_bits = bitmap_len
        
        # Choose best mode
        # Account for headers
        # Rice header: mode(1 byte) + k(1 byte) + num_elements(4 bytes) + max_index(4 bytes) = 10 bytes = 80 bits
        # RLE header: mode(1 byte) + num_runs(4 bytes) = 5 bytes = 40 bits
        # Bitmap header: mode(1 byte) + length(4 bytes) = 5 bytes = 40 bits
        
        best_mode = GolombRiceEncoder.MODE_RICE
        best_bits = 80 + rice_bits
        
        if 40 + rle_bits < best_bits:
            best_mode = GolombRiceEncoder.MODE_RLE
            best_bits = 40 + rle_bits
            
        if 40 + bitmap_bits < best_bits:
            best_mode = GolombRiceEncoder.MODE_BITMAP
            best_bits = 40 + bitmap_bits
            
        writer = BitWriter()
        
        if best_mode == GolombRiceEncoder.MODE_RICE:
            header = struct.pack("<BBII", best_mode, k, len(indices), max_index)
            for g in gaps:
                q = g >> k
                r = g & ((1 << k) - 1)
                # Write q 1s followed by a 0
                for _ in range(q):
                    writer.write_bit(1)
                writer.write_bit(0)
                # Write r
                writer.write_bits(r, k)
            return header + writer.flush()
            
        elif best_mode == GolombRiceEncoder.MODE_RLE:
            header = struct.pack("<BI", best_mode, len(runs))
            # RLE packed as 16-bit integers
            for run in runs:
                writer.write_bits(run, 16)
            return header + writer.flush()
            
        else: # BITMAP
            header = struct.pack("<BI", best_mode, bitmap_len)
            for b in bitmap:
                writer.write_bit(b)
            return header + writer.flush()

    @staticmethod
    def decode(data: bytes) -> List[int]:
        if not data:
            return []
            
        mode = data[0]
        if mode == 3: # Empty
            return []
            
        if mode == GolombRiceEncoder.MODE_RICE:
            k, num_elements, max_index = struct.unpack_from("<BII", data, 1)
            reader = BitReader(data[10:])
            indices = []
            last = -1
            for _ in range(num_elements):
                q = 0
                while reader.read_bit() == 1:
                    q += 1
                r = reader.read_bits(k)
                g = (q << k) | r
                idx = last + 1 + g
                indices.append(idx)
                last = idx
            return indices
            
        elif mode == GolombRiceEncoder.MODE_RLE:
            num_runs = struct.unpack_from("<I", data, 1)[0]
            reader = BitReader(data[5:])
            indices = []
            current_bit = 0
            pos = 0
            for _ in range(num_runs):
                run = reader.read_bits(16)
                if current_bit == 1:
                    for i in range(run):
                        indices.append(pos + i)
                pos += run
                current_bit = 1 - current_bit
            return indices
            
        elif mode == GolombRiceEncoder.MODE_BITMAP:
            bitmap_len = struct.unpack_from("<I", data, 1)[0]
            reader = BitReader(data[5:])
            indices = []
            for i in range(bitmap_len):
                if reader.read_bit() == 1:
                    indices.append(i)
            return indices
            
        else:
            raise ValueError(f"Unknown Golomb-Rice mode: {mode}")

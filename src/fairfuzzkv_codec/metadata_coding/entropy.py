import struct
from collections import Counter
import heapq
from fairfuzzkv_codec.metadata_coding.golomb_rice import BitWriter, BitReader
from typing import List, Dict

class HuffmanNode:
    def __init__(self, symbol=None, freq=0, left=None, right=None):
        self.symbol = symbol
        self.freq = freq
        self.left = left
        self.right = right

    def __lt__(self, other):
        return self.freq < other.freq

class EntropyEncoder:
    """Provides generic entropy coding (Huffman) and fixed-bit packing."""
    
    @staticmethod
    def encode_huffman(symbols: List[int]) -> bytes:
        if not symbols:
            return struct.pack("<I", 0)
            
        freqs = Counter(symbols)
        heap = [HuffmanNode(sym, f) for sym, f in freqs.items()]
        heapq.heapify(heap)
        
        if len(heap) == 1:
            # Only one symbol
            node = heap[0]
            # Write num_symbols, num_unique(1), symbol
            return struct.pack("<III", len(symbols), 1, node.symbol)
            
        while len(heap) > 1:
            left = heapq.heappop(heap)
            right = heapq.heappop(heap)
            parent = HuffmanNode(freq=left.freq + right.freq, left=left, right=right)
            heapq.heappush(heap, parent)
            
        root = heap[0]
        code_map: Dict[int, str] = {}
        
        def build_map(node: HuffmanNode, path: str):
            if node.symbol is not None:
                code_map[node.symbol] = path
                return
            if node.left:
                build_map(node.left, path + "0")
            if node.right:
                build_map(node.right, path + "1")
                
        build_map(root, "")

        # shortcut: code_val is packed as a 4-byte int below, so a Huffman depth
        # past 32 cannot round-trip. Reachable only with Fibonacci-degenerate
        # frequencies over 34+ symbols, which the codebook indices this encodes
        # do not produce. Upgrade to canonical/length-limited Huffman if a caller
        # ever feeds genuinely skewed alphabets.
        max_depth = max(len(c) for c in code_map.values())
        assert max_depth <= 32, (
            f"Huffman depth {max_depth} exceeds the 32-bit code field; "
            "this alphabet needs length-limited Huffman"
        )
        
        writer = BitWriter()
        # Header: num_symbols, num_unique
        header = bytearray(struct.pack("<II", len(symbols), len(code_map)))
        
        # Write dictionary (symbol: 4 bytes, length of code: 1 byte, code bits)
        # Note: A real robust implementation might use canonical Huffman to avoid storing paths directly.
        # This is a simplified educational/research implementation.
        for sym, code_str in code_map.items():
            header.extend(struct.pack("<IB", sym, len(code_str)))
            # We pack the code bits into a 32-bit int since depth won't exceed 32 typically
            # for reasonable alphabet sizes.
            code_val = int(code_str, 2)
            header.extend(struct.pack("<I", code_val))
            
        for sym in symbols:
            code_str = code_map[sym]
            for bit_char in code_str:
                writer.write_bit(int(bit_char))
                
        return bytes(header) + writer.flush()

    @staticmethod
    def decode_huffman(data: bytes) -> List[int]:
        if len(data) < 4:
            return []
            
        num_symbols = struct.unpack_from("<I", data, 0)[0]
        if num_symbols == 0:
            return []
            
        num_unique = struct.unpack_from("<I", data, 4)[0]
        if num_unique == 1:
            sym = struct.unpack_from("<I", data, 8)[0]
            return [sym] * num_symbols
            
        offset = 8
        code_map: Dict[str, int] = {}
        for _ in range(num_unique):
            sym, length, code_val = struct.unpack_from("<IBI", data, offset)
            offset += 9
            # Reconstruct binary string with exact length (zfill)
            code_str = bin(code_val)[2:].zfill(length)
            code_map[code_str] = sym
            
        reader = BitReader(data[offset:])
        symbols = []
        current_code = ""
        for _ in range(num_symbols):
            while True:
                current_code += str(reader.read_bit())
                if current_code in code_map:
                    symbols.append(code_map[current_code])
                    current_code = ""
                    break
                    
        return symbols

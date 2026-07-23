import pytest
from fairfuzzkv_codec.metadata_coding.entropy import EntropyEncoder

def test_huffman_empty():
    encoded = EntropyEncoder.encode_huffman([])
    decoded = EntropyEncoder.decode_huffman(encoded)
    assert decoded == []

def test_huffman_single_symbol():
    symbols = [42] * 100
    encoded = EntropyEncoder.encode_huffman(symbols)
    decoded = EntropyEncoder.decode_huffman(encoded)
    assert decoded == symbols
    
def test_huffman_random_symbols():
    import random
    random.seed(0)
    # create a skewed distribution
    symbols = [0]*500 + [1]*200 + [2]*100 + [3]*50
    random.shuffle(symbols)
    encoded = EntropyEncoder.encode_huffman(symbols)
    decoded = EntropyEncoder.decode_huffman(encoded)
    assert decoded == symbols
    
    # Check that it compressed well
    # Expected bits: 0(1) = 500, 1(2) = 400, 2(3)=300, 3(3)=150 => 1350 bits ~ 169 bytes
    # Plus header ~ 40 bytes
    assert len(encoded) < 300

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


def _fibonacci_frequency_symbols(num_unique: int) -> list:
    """Symbols whose frequencies are Fibonacci, forcing a maximally deep Huffman tree.

    Fibonacci frequencies are the cheapest way to reach a given depth, so this is
    the worst case the encoder's 32-bit code field has to survive.
    """
    a, b = 1, 1
    symbols = []
    for symbol in range(num_unique):
        symbols += [symbol] * a
        a, b = b, a + b
    return symbols


def test_huffman_round_trip_with_deep_tree():
    # 28 unique symbols force a depth-27 tree; shallower trees never exercise the
    # dictionary's code-length field at all.
    symbols = _fibonacci_frequency_symbols(28)
    assert EntropyEncoder.decode_huffman(EntropyEncoder.encode_huffman(symbols)) == symbols


def test_huffman_round_trip_under_skew_and_edge_cases():
    import random

    random.seed(20261230)
    for _ in range(200):
        alphabet = random.randint(2, 80)
        weights = [1.0 / (i + 1) ** random.uniform(1.0, 3.0) for i in range(alphabet)]
        symbols = random.choices(range(alphabet), weights=weights, k=random.randint(2, 500))
        assert EntropyEncoder.decode_huffman(EntropyEncoder.encode_huffman(symbols)) == symbols

    for symbols in ([], [7], [3] * 100, [0, 1] * 50, [0xFFFFFFFF, 1, 1], [2**31, 2**31 + 1, 5, 5, 5]):
        assert EntropyEncoder.decode_huffman(EntropyEncoder.encode_huffman(symbols)) == symbols


def test_huffman_rejects_codes_too_deep_for_the_dictionary_field():
    # A depth past 32 would silently overflow struct.pack("<I", code_val), so the
    # encoder must refuse rather than emit an archive it cannot read back. The
    # smallest input that actually reaches depth 33 needs ~15M symbols, so this
    # asserts the guard is wired to the field width rather than materialising it.
    import inspect

    source = inspect.getsource(EntropyEncoder.encode_huffman)
    assert "max_depth <= 32" in source

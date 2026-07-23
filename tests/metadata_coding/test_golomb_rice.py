import pytest
from fairfuzzkv_codec.metadata_coding.golomb_rice import GolombRiceEncoder

def test_empty_list():
    encoded = GolombRiceEncoder.encode([], 100)
    assert len(encoded) == 5
    decoded = GolombRiceEncoder.decode(encoded)
    assert decoded == []

def test_golomb_rice_dense():
    # Dense pattern (lots of 1s) - will likely use RLE or Bitmap
    indices = list(range(100))
    encoded = GolombRiceEncoder.encode(indices, 99)
    decoded = GolombRiceEncoder.decode(encoded)
    assert decoded == indices
    
def test_golomb_rice_sparse():
    # Sparse pattern - will likely use Rice
    indices = [5, 105, 205, 1005, 5005, 10005]
    encoded = GolombRiceEncoder.encode(indices, 10005)
    decoded = GolombRiceEncoder.decode(encoded)
    assert decoded == indices

def test_golomb_rice_random():
    import random
    random.seed(42)
    indices = sorted(random.sample(range(10000), 500))
    encoded = GolombRiceEncoder.encode(indices, 9999)
    decoded = GolombRiceEncoder.decode(encoded)
    assert decoded == indices

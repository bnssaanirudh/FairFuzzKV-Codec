import pytest
import struct
import zlib
from fairfuzzkv_codec.codec.format_v1 import FairFuzzKVWriter, FairFuzzKVReader

def test_format_v1_valid_roundtrip():
    writer = FairFuzzKVWriter("my_hash")
    writer.add_section(1, b"hello")
    writer.add_section(2, b"world")
    data = writer.finalize()
    
    reader = FairFuzzKVReader(data)
    assert reader.config_hash == "my_hash"
    
    sec1 = reader.get_sections(1)
    assert len(sec1) == 1
    assert sec1[0] == b"hello"
    
    sec2 = reader.get_sections(2)
    assert len(sec2) == 1
    assert sec2[0] == b"world"
    
    assert len(reader.get_sections(999)) == 0

def test_format_v1_invalid_magic():
    writer = FairFuzzKVWriter("hash")
    data = bytearray(writer.finalize())
    data[0] = ord('X')
    
    with pytest.raises(ValueError, match="Invalid magic bytes"):
        FairFuzzKVReader(bytes(data))

def test_format_v1_invalid_checksum():
    writer = FairFuzzKVWriter("hash")
    writer.add_section(1, b"payload")
    data = bytearray(writer.finalize())
    
    # header is 25 bytes + 4 bytes for 'hash' = 29 bytes.
    # So payload starts exactly at index 29.
    # We corrupt a byte in the payload
    data[30] = ord('X')
    
    with pytest.raises(ValueError, match="Checksum mismatch"):
        FairFuzzKVReader(bytes(data))

def test_format_v1_truncated():
    writer = FairFuzzKVWriter("hash")
    writer.add_section(1, b"payload")
    data = writer.finalize()
    
    with pytest.raises(ValueError):
        FairFuzzKVReader(data[:len(data)-5])

from hypothesis import given, strategies as st
import io

@given(st.binary())
def test_fuzz_reader(data):
    # Fuzzing the reader with random bytes
    try:
        reader = FairFuzzKVReader(data)
        # If it miraculously parses, it shouldn't crash on reading sections
        reader.get_sections(1)
    except ValueError:
        # Expected to fail gracefully on garbage
        pass

def test_stream_writer_and_reader():
    stream = io.BytesIO()
    writer = FairFuzzKVWriter("streaming_hash", stream=stream)
    writer.add_section(1, b"stream_payload")
    writer.finalize()
    
    stream.seek(0)
    reader = FairFuzzKVReader(stream)
    assert reader.config_hash == "streaming_hash"
    assert reader.get_sections(1)[0] == b"stream_payload"

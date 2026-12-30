import struct
import io
import zlib
from typing import Dict, List, Tuple, Optional, BinaryIO

MAGIC_BYTES = b"FFKV"
VERSION = 1
ENDIAN_MARKER = 0x1234

class Section:
    def __init__(self, section_type: int, payload: bytes):
        self.section_type = section_type
        self.payload = payload
        self.offset = 0
        self.checksum = zlib.crc32(payload) & 0xFFFFFFFF

class FairFuzzKVWriter:
    """
    Writes FairFuzzKV Format V1. Supports streaming to a file-like object.
    """
    def __init__(self, config_hash: str, stream: Optional[BinaryIO] = None):
        self.config_hash = config_hash.encode("utf-8")
        self.sections: List[Section] = []
        self._stream = stream
        self._memory_stream: Optional[io.BytesIO] = None if stream else io.BytesIO()

    @property
    def output_stream(self) -> BinaryIO:
        stream = self._stream if self._stream else self._memory_stream
        assert stream is not None, "__init__ always sets one of the two streams"
        return stream

    def add_section(self, section_type: int, payload: bytes):
        self.sections.append(Section(section_type, payload))

    def finalize(self) -> Optional[bytes]:
        """
        Finalizes the stream by writing everything.
        Returns bytes if a memory stream was used, else None.
        """
        out = self.output_stream
        
        # 1. Magic + Version
        out.write(b"FFKV")
        out.write(struct.pack("<B", 1)) # Version 1
        
        # 2. Endianness
        out.write(struct.pack("<I", 0x12345678))
        
        # 3. Config Hash Length & Hash
        out.write(struct.pack("<I", len(self.config_hash)))
        out.write(self.config_hash)
        
        # We need to write sections and build the directory.
        # But we also need the directory offset. So we write a placeholder for directory offset.
        out.write(struct.pack("<I", len(self.sections)))
        
        dir_offset_pos = out.tell()
        out.write(struct.pack("<Q", 0)) # Placeholder
        
        directory = []
        for sec in self.sections:
            sec.offset = out.tell()
            out.write(sec.payload)
            directory.append((sec.section_type, sec.offset, len(sec.payload), sec.checksum))
            
        directory_offset = out.tell()
        for sec_type, offset, size, crc in directory:
            out.write(struct.pack("<H", sec_type))
            out.write(struct.pack("<Q", offset))
            out.write(struct.pack("<Q", size))
            out.write(struct.pack("<I", crc))
            
        out.seek(dir_offset_pos)
        out.write(struct.pack("<Q", directory_offset))
        
        if self._memory_stream:
            return self._memory_stream.getvalue()
        return None

class FairFuzzKVReader:
    def __init__(self, stream_or_bytes):
        if isinstance(stream_or_bytes, bytes):
            self.stream = io.BytesIO(stream_or_bytes)
            self.data_len = len(stream_or_bytes)
        else:
            self.stream = stream_or_bytes
            # Get length
            current = self.stream.tell()
            self.stream.seek(0, io.SEEK_END)
            self.data_len = self.stream.tell()
            self.stream.seek(current)
            
        if self.data_len < 25:
            raise ValueError("File too small to contain valid FairFuzzKV headers.")
            
        magic = self.stream.read(4)
        if magic != b"FFKV":
            raise ValueError(f"Invalid magic bytes: {magic}")
            
        version = struct.unpack("<B", self.stream.read(1))[0]
        if version != 1:
            raise ValueError(f"Unsupported format version: {version}")
            
        endian = struct.unpack("<I", self.stream.read(4))[0]
        if endian != 0x12345678:
            raise ValueError("Endianness mismatch or corruption.")
            
        hash_len = struct.unpack("<I", self.stream.read(4))[0]
        
        # Bounds checking on hash_len
        if self.stream.tell() + hash_len > self.data_len:
            raise ValueError("Truncated file in header.")
            
        self.config_hash = self.stream.read(hash_len).decode("utf-8")
        
        num_sections = struct.unpack("<I", self.stream.read(4))[0]
        dir_offset = struct.unpack("<Q", self.stream.read(8))[0]
        
        # Max size check: 1GB limit for headers/directory to prevent OOM DOS
        if dir_offset > self.data_len or dir_offset > 1024*1024*1024:
            raise ValueError("Invalid or malicious directory offset.")
            
        self.sections: Dict[int, List[Tuple[int, int]]] = {} # sec_type -> [(offset, size)]
        
        self.stream.seek(dir_offset)
        for _ in range(num_sections):
            if self.stream.tell() + 22 > self.data_len:
                raise ValueError("Truncated directory.")
                
            sec_type, offset, size, crc = struct.unpack("<HQQI", self.stream.read(22))
            if offset + size > self.data_len:
                raise ValueError("Section payload bounds exceed file size.")
                
            # Verify CRC
            current_pos = self.stream.tell()
            self.stream.seek(offset)
            payload = self.stream.read(size)
            actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
            if actual_crc != crc:
                raise ValueError(f"Checksum mismatch for section type {sec_type}. Expected {crc}, got {actual_crc}")
            self.stream.seek(current_pos)
            
            if sec_type not in self.sections:
                self.sections[sec_type] = []
            self.sections[sec_type].append((offset, size))
            
    def get_sections(self, sec_type: int) -> List[bytes]:
        if sec_type not in self.sections:
            return []
        
        ret = []
        for offset, size in self.sections[sec_type]:
            self.stream.seek(offset)
            ret.append(self.stream.read(size))
        return ret

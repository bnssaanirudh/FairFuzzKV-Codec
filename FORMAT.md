# FairFuzzKV Binary Format V1

This document specifies the V1 binary format for FairFuzzKV serialized caches. The format is designed for streaming, forward compatibility, and robustness.

## Global Header

The file begins with a global header.

| Offset | Size (Bytes) | Type | Description |
|--------|--------------|------|-------------|
| 0      | 4            | `char[4]`  | Magic bytes: `FFKV` |
| 4      | 1            | `uint8_t`  | Version: `1` |
| 5      | 4            | `uint32_t` | Endian Marker: `0x12345678` (Used to detect endianness) |
| 9      | 4            | `uint32_t` | Length of Config Hash (`H`) |
| 13     | `H`          | `char[H]`  | Config Hash (UTF-8 string) |
| 13+`H` | 4            | `uint32_t` | Number of Sections (`N`) |
| 17+`H` | 8            | `uint64_t` | Section Directory Offset |

## Payloads
Immediately following the header, the section payloads are written sequentially. Payload bytes are opaque to the format container.

## Section Directory
Located at `Section Directory Offset` (typically at the end of the file). Contains `N` entries of 22 bytes each.

| Size (Bytes) | Type | Description |
|--------------|------|-------------|
| 2            | `uint16_t` | Section Type ID (e.g. `1` for Metadata JSON, `2` for Tensor Data) |
| 8            | `uint64_t` | Absolute byte offset to start of payload |
| 8            | `uint64_t` | Length of payload in bytes |
| 4            | `uint32_t` | CRC32 Checksum of the payload |

## Forward Compatibility
Readers **must** ignore sections with an unrecognized `Section Type ID`. The directory allows a reader to skip to known sections or safely extract sections without understanding their payload contents.

## Integrity
Any section where the computed CRC32 does not match the directory's `CRC32 Checksum` must cause the reader to reject the file or section as corrupted.

## Golden Test Vectors

Below is a golden test vector created with config hash `"my_hash"` and a single Section Type `1` containing the payload `"test"`.

```hex
46 46 4b 56 01 78 56 34 12 07 00 00 00 6d 79 5f 
68 61 73 68 01 00 00 00 24 00 00 00 00 00 00 00 
74 65 73 74 01 00 20 00 00 00 00 00 00 00 04 00 
00 00 00 00 00 00 0c 7e 7f d8
```

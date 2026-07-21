# Claims Ledger

This ledger tracks the scientific and engineering hypotheses made by the FairFuzzKV-Codec platform, and points to the empirical evidence (benchmarks/tests) that support or refute them.

| Claim ID | Claim Description | Validation Path | Status |
|---|---|---|---|
| C-01 | The system tracks exact byte usage, never substituting sparsity ratios for true memory cost. | `tests/codec/test_accounting.py` | To Validate |
| C-02 | No-op codec round-trips FP16 KV-cache exactly (bit-identical). | `tests/codec/test_noop.py` | To Validate |
| C-03 | Prefill and Decode execution paths are strictly separated. | `fairfuzzkv_codec/codec/base.py` | Implemented |

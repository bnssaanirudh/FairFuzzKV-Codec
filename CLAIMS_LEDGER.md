# Claims Ledger

This ledger tracks the scientific and engineering hypotheses made by the FairFuzzKV-Codec platform, and points to the empirical evidence (benchmarks/tests) that support or refute them.

| Claim ID | Claim Description | Validation Path | Status |
|---|---|---|---|
| C-01 | The system tracks exact byte usage, never substituting sparsity ratios for true memory cost. | `tests/codec/test_accounting.py` | Validated |
| C-02 | No-op codec round-trips FP16 KV-cache exactly (bit-identical). | `tests/codec/test_noop.py` | Validated |
| C-03 | Prefill and Decode execution paths are strictly separated. | `fairfuzzkv_codec/codec/base.py` | Implemented |
| C-04 | Real Hugging Face model KV-cache capture round-trips through a codec and reproduces attention output within tolerance. | `tests/cache_capture/test_hf_capture.py` | Validated |
| C-05 | The matched-bit evaluator refuses to return a codec when the target bits/element cannot be reached within tolerance. | `tests/evaluation/test_budget.py` | Validated |

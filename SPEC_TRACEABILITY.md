# Specification Traceability

This document maps the frozen specification components to concrete code paths.

## Modules
1. **Cache Capture**: `fairfuzzkv_codec.cache_capture`
2. **Unicode Grouping**: `fairfuzzkv_codec.unicode_grouping`
3. **Fragility Estimation**: `fairfuzzkv_codec.fragility_estimation`
4. **Pruning**: `fairfuzzkv_codec.pruning`
5. **Quantization**: `fairfuzzkv_codec.quantization`
6. **Allocation**: `fairfuzzkv_codec.allocation`
7. **Metadata Coding**: `fairfuzzkv_codec.metadata_coding`
8. **Decoder/Reconstruction**: `fairfuzzkv_codec.decoder`

## Propositions
- **Proposition 1 (Fragility Distribution)**: Tested in `tests/eval/test_prop1_fragility.py` (Pending)
- **Proposition 2 (Allocation Optimality)**: Tested in `tests/eval/test_prop2_allocation.py` (Pending)

## Datasets
- **Dataset 1 (LongBench)**: Integrations in `fairfuzzkv_codec.benchmarks.longbench`
- **Dataset 2 (PG-19)**: Integrations in `fairfuzzkv_codec.benchmarks.pg19`

## Metric Families
- **Compression Efficiency**: Measured via exact byte accounting (not sparsity masks). Evaluated in `fairfuzzkv_codec.evaluation.compression`.
- **Reconstruction Error**: L2 distance, cosine similarity. Evaluated in `fairfuzzkv_codec.evaluation.reconstruction`.
- **Downstream Task Accuracy**: Exact match, F1. Evaluated in `fairfuzzkv_codec.evaluation.downstream`.
- **Throughput/Latency**: Prefill vs Decode speeds. Evaluated in `fairfuzzkv_codec.evaluation.performance`.

## Go/No-Go Gates
See `EXECUTION_GATES.md` for the gates and their corresponding validation scripts.

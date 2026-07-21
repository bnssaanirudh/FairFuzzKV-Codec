# Risk Register

This document tracks unresolved risks, technical debt, and potential failures in the FairFuzzKV-Codec implementation.

| Risk ID | Description | Impact | Mitigation Strategy | Status |
|---|---|---|---|---|
| R-01 | Overhead of exact byte accounting slows down the evaluation loop | Low | Implement fast C++/CUDA extensions for accounting if Python overhead becomes a bottleneck. Currently keeping it in Python for exactness. | Open |
| R-02 | Model architecture drift | Medium | The capture module must use stable hook points (e.g., HuggingFace `past_key_values` standard). Incident: transformers 5.x replaced `DynamicCache.key_cache`/`.value_cache` with `DynamicCache.layers[i].keys`/`.values`, which silently broke capture (caught only by manual demo run, not CI, since no test exercised a real model). Fixed in `hf_capture.py` with API-version fallback and covered by `tests/cache_capture/test_hf_capture.py`. Future transformers releases can still change this API again. | Open |

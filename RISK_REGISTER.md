# Risk Register

This document tracks unresolved risks, technical debt, and potential failures in the FairFuzzKV-Codec implementation.

| Risk ID | Description | Impact | Mitigation Strategy | Status |
|---|---|---|---|---|
| R-01 | Overhead of exact byte accounting slows down the evaluation loop | Low | Implement fast C++/CUDA extensions for accounting if Python overhead becomes a bottleneck. Currently keeping it in Python for exactness. | Open |
| R-02 | Model architecture drift | Medium | The capture module must use stable hook points (e.g., HuggingFace `past_key_values` standard). | Open |

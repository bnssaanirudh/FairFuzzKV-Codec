# FairFuzzKV-Codec

FairFuzzKV-Codec is a research project for memory-conscious compression of Key-Value (KV) caches in Large Language Models.

## Current Project Status: Grade-Floor Baseline Gate Complete

We are actively building the infrastructure and baseline evaluation pipeline. The current state of the repository has successfully completed the **Vertical Skeleton Initialization** and the **Grade-Floor Baseline Gate**.

### What has been implemented so far:

1. **Robust Execution & Configuration Infrastructure**
   - Deterministic execution management with robust seed tracking and JSON configuration hashing.
   - Traceable manifests generated for every run to prevent silent overwrites.
   - Command-Line Interface (CLI) built with `typer` for capturing, encoding, decoding, and evaluating.
   
2. **Model Integration & KV Capture**
   - Memory-conscious KV cache capture from real open-weight Hugging Face models (e.g., Qwen, TinyLlama).
   - Support for granular Layer and Head selection for focused testing.
   
3. **Strict Binary Serializer & Byte Accountant**
   - `BinarySerializer` for exact byte-aligned layout serialization (Magic Header, Config Hash, JSON Metadata, and Raw Tensors).
   - `ByteAccountant` to strictly track serialized file sizes and report exact storage overheads against theoretical logical bit-budgets, explicitly forbidding sparsity-mask substitutions.

4. **Foundational Baseline Codecs**
   - `FullKVFP16Codec`: Exact FP16 standard baseline.
   - `UniformQuantCodec`: Uniform quantization supporting INT8 and INT4 with per-channel scaling options and saturation handling.
   - `TopKCodec`: Top-K token magnitude pruning baseline.

5. **Evaluation, Profiling, and Telemetry**
   - `MatchedBitEvaluator`: Enforces strict total-bit budget limits (e.g., 4 bits/element) by binary-searching retention ratios or tuning bit-widths, refusing to compare out-of-tolerance codecs.
   - `AttentionVerificationHarness`: A standalone mathematical verification harness to test L2/MSE attention distortion directly without requiring version-sensitive HF replacement.
   - `TelemetryTracker`: Measures peak CPU/GPU memory usage, prefill latency, and encode/decode times across warm-up and repeated sampling steps.
   - Matplotlib Dashboarding: Plots KV Distortion vs Bit Budget and Byte-level Compression Ratios.

### Next Steps:
- **Fairness & Fragility Enhancements:** We are ready to implement the fairness-aware modules (e.g., Unicode Grouping or Fragility Estimation) to optimize the lossy quantization strategies dynamically.

## Usage

You can run the end-to-end baseline evaluation on CPU by executing the demo script:

```bash
# Ensure dependencies are installed (requires Python >= 3.12 and uv)
uv sync

# Run the Grade-Floor Demo
uv run python scripts/demo.py
```

This will run the capture, encode, decode, and evaluation loop and output artifacts (manifests and plots) to the `results/` directory.

# FairFuzzKV — Paper 1 consolidated CPU evidence audit (29 December 2026)

## Scope and reproducibility
Six original ZIPs cover seven phases A–G. All ZIP CRCs and all 166 listed SHA-256 member checks passed (see integrity.json). JSONL record IDs were checked for uniqueness within each table; D successful cases possess all 14 conditions. All evidence is from existing GPU runs, not new GPU execution. Successful records count 20,823 including 576 G calibration probes; 20,247 excluding G calibration. There are 324 unsupported-context conditions and 200 unavailable backend conditions. The separate B solver checks (48) are excluded. These counts are not independent samples.

Reproduce with Python 3.12, pandas >=2.2, NumPy, SciPy, Matplotlib and the six original ZIPs in one directory: `python audit.py --input-dir /path/to/archives --out /path/to/output`. The package includes per-case numeric exports but excludes prompts, answers, token IDs, and corpus text. Source dataset use and redistribution permissions still require review. The original archives stay with the research owner.

## Main external validation (P1D)
Frozen mixed65 (regret_tied_layers@6.5) versus native, sampled custom prompts, not official leaderboard results. 718 graded model-case pairs from 184 distinct case IDs across four models; 128 additional WikiText cases are evaluated by conditional perplexity. Accuracy is micro-averaged across available model-case pairs; unsupported contexts excluded from both sides, not silently counted as success. All 14 methods are available on each included D case.

| Model | Native | Mixed65 | Delta (pp) | 95% case bootstrap CI (pp) | Originally correct retained |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B | 114/184 | 111/184 | -1.63 | [-5.43, 2.17] | 106/114 |
| Qwen2.5-3B | 116/184 | 117/184 | +0.54 | [-1.09, 2.17] | 115/116 |
| SmolLM2-1.7B | 72/180 | 70/180 | -1.11 | [-2.78, 0.00] | 70/72 |
| TinyLlama-1.1B | 55/170 | 55/170 | 0.00 | [-1.76, 1.76] | 54/55 |
| Pooled | 357/718 | 353/718 | -0.56 | [-1.81, 0.69] | 345/357 |

Net accuracy ratio is 98.88%; actual native-correct retention is 96.64% (12 losses, eight gains). Uniform65 gets 346/718. The bootstrap resamples case IDs within task, sharing draws across models for the pooled estimate (10,000 draws, fixed seed). Model-level exact McNemar tests with Holm over 16 comparisons are exploratory, not preregistered; all mixed65 versus native Holm p=1. No pooled McNemar test because prompts recur across models. No equivalence or noninferiority conclusion; there is no prospectively chosen margin. Native accuracy is modest; SmolLM2 and TinyLlama have zero-success retrieval strata, and TinyLlama GSM8K has a floor effect.

Wiki conditional PPL native → mixed: Qwen 1.5B 11.38→11.44; Qwen 3B 10.36→10.38; SmolLM2 11.01→11.11; TinyLlama 11.61→11.65. Mixed serialized rates on Wiki span 6.16–6.29 bits/element, including metadata. This is task quality under reconstructed replay, not a throughput measurement.

![Paired accuracy](fig1_paired_accuracy.svg)

## Controlled asymmetry (P1C)
At equal actual serialized rate 6.677 bits/element, K8V4 scored 36/48 and K4V8 0/48. The original group-bootstrap gain CI is 60.42–87.50 pp, Holm p=0.0096. This is controlled synthetic evidence for the tested model and contexts, not a universal assertion about key/value sensitivity. Earlier causal fragmentation gate did not pass (A); B's allocator did not reliably recover low-bit accuracy. Best observed 4.5-cap result was selected post hoc; not pure INT4.

## Matched resident comparison and replication (P1G)
All 48 matched frozen-vs-HF HQQ4 group16 retrieval pairs lie within a 10% observed persistent-allocation gap. Frozen 48/48, HQQ 30/48, K8V4 48/48 overall. The HQQ difference is entirely concentrated in Qwen1.5B (18/18 vs 0/18); Qwen3B and SmolLM2 tie. Only three seed clusters per model/length, repeated synthetic contexts; descriptive, not a claim of universal superiority. Local calibration 36/48, uniform65 39/48, but differing actual memory budgets prevent an equal-rate superiority claim. Quanto was unavailable (import in E, CUDA extension build in F); no faithful KIVI/KVQuant/SnapKV comparison.

![Matched retrieval](fig2_matched_hqq.svg)

## Systems (P1E–G)
Streaming prefill packs each layer; layer-local dense reconstruction during attention, native suffix, initial attention FP16. No fused compressed attention or general throughput advantage.

At 15,872 prefix tokens (G; six runs/model/condition):

| Model | Persistent allocated MiB native → mixed | Peak incremental MiB native → mixed | Decode tokens/s native → mixed |
|---|---|---|---|
| Qwen1.5B | 437.75 → 168.95 | 1448.99 → 1180.19 | 11.78 → 6.73 |
| Qwen3B | 558.75 → 219.43 | 1816.99 → 1477.67 | 7.29 → 4.64 |

At 8,192 prefix tokens in F stress (three runs each), peak incremental MiB Qwen1.5B 744.12→605.90 and SmolLM2 2050.12→1233.15; corresponding decode throughput medians 19.59→11.88 and 19.82→3.60. Whole-cache reconstruction for SmolLM2 at this length has materially higher peak than layer-local streaming. Do not conflate peak incremental memory, persistent allocation, serialized bytes and total process memory. Timing is hardware/configuration-specific and synthetic retrieval is not production load.

![Systems tradeoff](fig3_long_context_tradeoff.svg)

## Paper positioning and remaining tasks
Proposed direction: *FairFuzzKV: A Rate-Aware Audit of KV Cache Precision and Layer-Local Reconstruction in Small Language Models*. Avoid implying demonstrated fairness, causal fragmentation, universally better allocation, or production acceleration. Main contributions: controlled equal-byte precision asymmetry, cross-model external-task validation of a frozen mixed-precision policy, matched observed GPU allocation and explicit memory/latency trade-off. Negative outcomes remain part of the paper.

Remaining: audit exact novelty against recent KV-cache quantization and serving research; ensure authoritative dataset/license provenance, verify fidelity of comparison implementations, manuscript methods/results/limitations and artifact instructions, citation audit, target venue and author approvals. A stronger systems venue would expect fused/compressed attention and larger-model evidence. A scoped empirical paper can be drafted from these results; no further GPU work required to draft it, but reviewers may request more. Do not claim paper is submission-ready yet.

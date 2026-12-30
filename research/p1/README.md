# Paper 1 validation — final CPU checkpoint, 2026-12-29

**Current report:** [Final consolidated audit](final_audit/README.md) supersedes the historical 28 December checkpoint below. All seven phases are recorded: 20,823 successful records including calibration, 324 unsupported-context conditions and 200 unavailable backend conditions; 48 B solver checks are separate. Six archives passed ZIP CRC and 166 SHA-256 member checks. D now has all 12,096 planned condition records; G has 648 plus 576 calibration records. Paired analysis: frozen mixed65 353/718 versus native 357/718, with 345/357 native-correct cases retained; pooled case-cluster bootstrap delta -0.56 pp (95% CI -1.81 to 0.69). HQQ memory-matched comparison 48/48 vs 30/48, concentrated in Qwen1.5B. Layer-local streaming reduces actual peak incremental allocation at long contexts while slowing decoding. No equivalence, universal superiority or fused-kernel claim.

- [Reproducible CPU analysis](final_audit/audit.py)
- [Coverage](final_audit/coverage.csv) · [Integrity](final_audit/integrity.json)
- [D paired results](final_audit/D_paired_accuracy.csv) · [D task results](final_audit/D_task_summary.csv)
- [G matched HQQ](final_audit/G_matched_summary.csv) · [Systems medians](final_audit/systems_medians.csv)
- [P1F source notebook](notebooks/FairFuzzKV_P1F_Layerwise_Optimization_Competitive_Benchmarks.ipynb)

The original private evidence contains external prompts and generation text, and is not redistributed here. Remaining: related-work novelty verification, licensing, manuscript, and final submission checks.

---

## Historical checkpoint (not current coverage)

# Paper 1 research validation — 2026-12-28 checkpoint

This is an additive research track. The notebooks are standalone prototypes, not changes to the existing package implementation. The original Gate 1 fragmentation finding remains WEAK_PASS, and P1A's native cohort gate did not pass. Do not present the project as establishing multilingual fairness or a causal fragmentation effect.

## Coverage

| Phase | Recorded successful conditions | Status |
|---|---:|---|
| P1A: scientific validation | 1,104 | Complete pilot; causal gate not passed |
| P1B: budgeted allocation | 1,953 | Complete pilot; 48 extra solver diagnostics excluded |
| P1C: asymmetric precision and outlier ablation | 3,648 | Complete |
| P1D: external benchmark replication | 5,983 / 12,096 | Partial; Qwen 1.5B complete, Qwen 3B 2,959/3,024, other models not started |
| P1E: device-resident systems reference | 450 / 550 | Core complete; 100 Quanto conditions unavailable |
| Total successful records | 13,138 | Includes calibration/probes/repeated conditions; not independent samples |

All five source archives pass ZIP CRC; their archive SHA-256 values and available checksum verification counts are in the phase snapshots. P1D is a Drive checkpoint without a final checksum manifest; counts were recomputed from valid unique JSONL IDs. No final P1D significance claims are made. P1E native replay controls reproduce native generation in all 50 paired cases. P1D and E reported zero byte-cap violations.

## Evidence and notebooks

- [P1A snapshot](evidence/P1A_snapshot.json) · [notebook](notebooks/FairFuzzKV_P1A_Scientific_Validation.ipynb)
- [P1B snapshot](evidence/P1B_snapshot.json) · [notebook](notebooks/FairFuzzKV_P1B_Allocation_LongContext.ipynb)
- [P1C snapshot](evidence/P1C_snapshot.json) · [notebook](notebooks/FairFuzzKV_P1C_Asymmetric_Outlier_Nonmonotonic.ipynb)
- [P1D snapshot](evidence/P1D_snapshot.json) · [notebook](notebooks/FairFuzzKV_P1D_Cross_Model_External_Benchmarks.ipynb)
- [P1E snapshot](evidence/P1E_snapshot.json) · [notebook](notebooks/FairFuzzKV_P1E_GPU_Resident_Systems_Benchmarks.ipynb)

Snapshots retain selected source aggregate CSV tables, frozen policies, pinned provenance, archive hashes, and computed D/E aggregates. Raw external corpus examples, prompts, and generated answers are deliberately omitted from this public checkpoint. Original evidence ZIPs remain with the research owner. P1D comparison aggregates include only cases with all 14 conditions completed. P1E timing and memory aggregates are medians per model/length/condition.

## Findings and claim boundaries

- P1A: native cohort accuracy differs by script; causal gate failed. Regret prediction is promising, but fragmentation features are not established as necessary.
- P1B: calibrated regret allocation did not reliably recover low-bit task performance. The later P1C policy is not a directly matched replication of P1B (different test and calibration setup).
- P1C: at the same actual serialized rate of about 6.677 bits/element, K8V4 achieved 36/48 versus K4V8 0/48 (group-bootstrap 95% CI on gain 60.42–87.50 percentage points; Holm p=0.0096). Best observed 4.5-cap allocation was 31/48 versus uniform 1/48, a post-selection descriptive result; it is mixed precision, not pure INT4. Sparse-outlier and nonmonotonic methods are not universally superior.
- P1D: frozen 6.5-cap policy shows conditional WikiText perplexity 11.44 vs native 11.38 on Qwen 1.5B, 10.38 vs 10.36 on Qwen 3B, with aggregate rate around 6.16 bits/element. These are sampled, custom prompt results, not leaderboard metrics. Finish the remaining 6,113 conditions before concluding generalization. Low-bit sensitivity differs across models.
- P1E: K8V4 and 6.5-cap policies each achieved retrieval success 50/50 across two model families, versus native 50/50 and K4V8 20/50. At 8,192 prefix tokens, mixed65 stored 85.78 MiB vs 224 MiB native (Qwen) and 600.02 MiB vs 1,536 MiB native (SmolLM2). This is resident prefix payload/storage, not total memory or peak savings. Median decoding throughput was 11.83 vs 20.34 tokens/s (Qwen) and 3.43 vs 20.54 (SmolLM2); SmolLM2 peak incremental allocation increased from 2,050.12 to 3,682.90 MiB. The implementation reconstructs dense cache each step, not fused attention.

## Remaining work

1. Resume P1D with unchanged configuration and model revisions. Finalize checksum, denominator, and paired statistical receipts.
2. Re-run only missing external competitor measurements under a verified dependency stack. Quanto 2/4 were unavailable due to a Hugging Face Hub import incompatibility; no KIVI or KVQuant comparison is established.
3. Investigate blockwise or fused compressed attention, measure actual peak memory and latency, and restrict performance claims until demonstrated.
4. Consolidate results with multiplicity-corrected paired inference and negative results; audit novelty, references, licensing and reproducibility before submission.

Notebook cells compile locally; original GPU evidence is from the recovered archives, not a new GPU execution of this commit. Run each notebook in a separate GPU runtime, keep its configuration fixed to resume, and preserve parity gates. The earlier package test suite was not rerun as no package implementation is changed.

### Complete P1A–H evidence (30 December 2026)

See [numeric_release/README.md](numeric_release/README.md) for all 21,395 numerical condition and diagnostic records, archive integrity receipts, reproducible CPU sensitivity analysis, and PNG figures. The [P1H protocol](FairFuzzKV_P1H_Official_Upstream_LongBench_Final.ipynb) now includes a standalone ZIP backup cell; P1H GPU execution is complete: 783/783 successful conditions; see [P1H audit](numeric_release/p1h_audit/README.md) and [evidence ZIP](numeric_release/P1H_a860de4a920bd8d4_evidence.zip). Across all eight phases there are 22,178 condition/diagnostic records, including 21,606 successful records. Earlier checkpoints above are historical; no additional planned GPU protocol remains outstanding. Raw source data, generated text, original checkpoint archives and the private draft manuscript are not part of the public release.

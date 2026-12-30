# P1H: held-out official-upstream backend comparison (30 December 2026)

The final T4 archive includes 648 test and 135 calibration rows, all successful, across three model revisions and sampled Qasper, MultiFieldQA and HotpotQA. ZIP CRC and all 20 SHA-256 member hashes pass. Native vs raw16 replay parity passed on all three models; upstream KVTuner import passed. The restricted calibration candidate selector and exact coverage were independently verified. This is a CPU audit of supplied receipts, not a GPU rerun.

| Method | Mean QA F1 (%) | EM /108 | Median decode tok/s |
|---|---:|---:|---:|
| Native | 22.78 | 8 | 20.20 |
| Frozen mixed65 | 22.70 | 8 | 9.88 |
| Axis K8V4 | 22.06 | 7 | 10.76 |
| Upstream HQQ4 | 14.94 | 4 | 12.72 |
| Upstream HQQ8/4 | 22.08 | 8 | 13.69 |
| Calibrated upstream | 21.84 | 8 | 13.66 |

Frozen mixed65 vs native: paired median persistent CUDA allocation reduction 61.21%, paired median peak incremental reduction 19.27%; mean F1 delta -0.081 pp (original receipt interval -1.854 to +1.807 pp). Exact match is low across methods; 61/108 native prompts were truncated. The 108 model-case pairs reuse 36 distinct test questions; the custom sampled benchmark is not the official LongBench leaderboard. Original receipt intervals are exploratory, not a prespecified noninferiority test.

HQQ4 yields lower resident allocation and worse F1; the methods are not rate matched. At 10% comparator-relative persistent allocation tolerance, only 13 HQQ8/4 and 8 calibrated-upstream pairs qualify; none qualify for HQQ4. No universal matched-memory superiority or speedup claim. The upstream backend is used with a restricted candidate search, not the full published KVTuner algorithm.

Reproduce the CPU audit from the numeric_release directory:
```bash
python p1h_audit/audit_p1h.py P1H_a860de4a920bd8d4_evidence.zip --out p1h_audit
```
See the audit receipt, pooled, model-task and memory tolerance tables. The ZIP retains only numerical metrics, short experimental identifiers, hashes, metadata and its F1 figure; no raw corpus prompts or generated answers. Across P1A–H, 22,178 records include 21,606 successful records, 324 unsupported, 200 unavailable and 48 solver diagnostics. These are condition records, not independent samples.

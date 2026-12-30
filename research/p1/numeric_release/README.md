# Final P1 numeric evidence release

Seven ZIP archives contain 21,395 condition-level records across P1A–G (20,823 successful records including calibration/probes; 324 unsupported, 200 unavailable, 48 B solver diagnostics). Each ZIP contains JSONL tables and is covered by SHA-256 receipts in numeric_release_manifest.json. All records are numerical or short experimental identifiers/labels. Raw dataset text, references, target answers, generated outputs, token IDs, and original checkpoint archives are not included. This is a sanitized evidence release, not a complete redistribution of original archives.

Run the post-hoc CPU sensitivity analysis:
```bash
python sensitivity.py --input-dir . --out sensitivity_results.csv
```

The equal-serialized-rate precision-swap difference remains positive after excluding each individual model (1.31–12.83 percentage points). The large drop when Qwen2.5-1.5B is removed highlights model dependence. At a stricter 5% persistent GPU allocation tolerance (gap divided by FairFuzzKV allocation, consistent with the original G receipt), mixed65 succeeds in 42/42 synthetic retrieval conditions and HQQ4 group16 in 24/42; at 2% only two pairs qualify and both methods succeed. These are descriptive sensitivity analyses, not preregistered confirmation or new inference runs.

The three PNG figures reproduce the previously released SVG figures. P1H is now complete: [P1H evidence ZIP](P1H_a860de4a920bd8d4_evidence.zip) and [independent CPU audit](p1h_audit/README.md). All 783 conditions (648 held-out test, 135 calibration) succeeded. The P1A–H combined record total is 22,178, including 21,606 successful, 324 unsupported, 200 unavailable and 48 solver diagnostics.

The manuscript remains a working private draft pending author approvals, provenance review, and editorial preparation. No claims of universal performance superiority or accelerated serving are warranted.

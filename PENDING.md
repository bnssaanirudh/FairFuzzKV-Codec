# Pending / Known Gaps

Status as of Prompt 5 completion. Everything below is either an environment
limitation, a deliberately-deferred scope item from a later prompt, or a
documented heuristic ceiling. Nothing here is a failing test or a broken
feature in the completed prompts (Prompts 1-5 all pass: 173/173 tests, ruff
clean, mypy clean).

## Gate 1 (Prompt 5) result: WEAK_PASS, not PASS - read before building Allocation

The real 200-group causal study (`gate1_study/GATE1_REPORT.md`) found only a
small (7.5-point), confound-entangled effect of evidence fragmentation on
compression-induced task failure - the lossless FullKV control itself
collapses 48%→0% between n_g=1 and n_g=8, so the study cannot cleanly
attribute that collapse to compression rather than the base model failing to
parse the (synthetic, zero-width-joiner-heavy) high-fragmentation renderings
at all. See RISK_REGISTER R-06. **Do not build an Allocation module premised
on "fragmentation causally requires protection" without first either (a)
re-running Gate 1 with more naturalistic high-fragmentation renderings and/or
a larger model, or (b) explicitly framing fragility-cohort-based allocation
as a heuristic choice, not an empirically validated one**, per the Prompt 5
non-negotiable instruction and `gate1_study/GATE1_REPORT.md`'s own next-steps
section.

## Environment-blocked (not code defects)

_(none currently)_

### Resolved: Docker build
`docker build -t fairfuzzkv-codec-test .` now **succeeds end-to-end**, and the
built image runs the CLI (`docker run --rm fairfuzzkv-codec-test inspect`
outputs a valid config). Earlier failures were sandbox container-registry
flakiness (pulls of `python:3.13-slim` / `ghcr.io/astral-sh/uv` timing out),
not a Dockerfile defect. Fixes applied: base image `python:3.10-slim` ->
`python:3.13-slim` (matches `requires-python >=3.12`), and `pip install uv`
instead of the `ghcr.io` image copy.

## Deliberate heuristic ceilings (documented in code with `ponytail:` comments)

- **INT4 quantization is not bit-packed** (`codec/baselines.py`). INT4 codes are
  stored in int8 containers, so the INT4 serialized file size equals INT8. The
  byte accountant honestly reports this (logical bits = 4, serialized bytes =
  int8-sized); no fake compression is claimed. True 4-bit packing is a later
  optimization.
- **`language_hint` is always `None`** (`unicode_grouping`). No language-ID model
  is wired in; the field exists in the schema but is never populated. It is also
  intentionally forbidden from entering fragility scoring (see leakage.py).
- **Number surface units do not merge across decimal separators**
  (`unicode_grouping/surface_units.py`). `"3.14"` becomes
  `NUMBER('3') PUNCTUATION('.') NUMBER('14')`. Round-trip coverage is still exact.
- **Slow (non-fast) tokenizers unsupported** (`unicode_grouping/aligner.py`).
  Raises explicitly rather than guessing offsets. Both required tokenizer
  families (byte-level BPE, SentencePiece) ship as fast tokenizers, so this is
  not a gap for the acceptance gates.
- **`rare_token_indicator` uses token-id rank as a rarity proxy**
  (`fragility_estimation/features.py`). No real corpus-frequency table.
- **`continuation_ratio` mis-labels the first token of a sequence** as a
  continuation (it never carries a leading-space marker even when word-initial).
  Affects at most one token per text.

## Pilot-scale validation (real numbers, too small to generalize) - see RISK_REGISTER R-03

- **Fragility calibration** (`fragility_estimation/calibrated_model.py`) is
  validated on ~100 surface units from a 7-sentence curated corpus. Held-out
  AUC/Brier are real and measured, never fabricated, but the sample is too small
  to claim the learned model generalizes. Re-run against a large multilingual
  corpus before relying on the calibrated model for allocation.

## Deferred to later prompts (out of scope for Prompts 1-4)

- **Datasets** LongBench (Dataset 1) and PG-19 (Dataset 2): not integrated.
  Marked `(Pending)` in SPEC_TRACEABILITY.md; planned paths
  `fairfuzzkv_codec.benchmarks.longbench` / `.pg19`.
- **Downstream Task Accuracy metric** (exact match, F1): not implemented -
  depends on the dataset integrations above.
- **Propositions 1 & 2** (`tests/eval/test_prop1_fragility.py`,
  `test_prop2_allocation.py`): pending, depend on Allocation module.
- **Remaining spec modules not yet built** (empty/partial stubs):
  - `pruning` - partial (top-k baseline exists; policy layer pending)
  - `quantization` - partial (uniform exists; VQ/k-means pending, Prompt 5+)
  - `allocation` - empty (Prompt 5+: consumes fragility cohorts)
  - `metadata_coding` - empty (Golomb-Rice / entropy coding, later prompt)
  - `decoder` - empty (full reconstruction path, later prompt)
  - `experiment_tracking` - empty

## Resolved this session (was pending, now done)

- transformers v5 `DynamicCache` capture break - fixed + tested (RISK R-02).
- Matched-bit evaluator unit bug - fixed + tested.
- TopK byte-accounting honesty bug - fixed + tested.
- Demo false-success message, CLI fake evaluate score - fixed.
- `code-review-graph` graph.db lock - resolved via MCP-server build tool
  (RISK R-05); graph clean at 67 files / 288 nodes / 1757 edges.

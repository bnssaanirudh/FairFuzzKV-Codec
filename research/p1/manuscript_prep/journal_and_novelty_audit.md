# FairFuzzKV — venue and novelty audit, 29 December 2026
## Decision
Target Journal of Systems Architecture (JSA), original research article, subscription route. Its architecture/software remit is directly aligned and it has published KVC-Q (2026), a closely relevant KV quantization paper. This is **ambitious**, not a safe acceptance. The present paper is an empirical audit of rate and memory accounting on small models, not a competitive new serving engine. A full implementation baseline and standard long-context workload would materially strengthen it.

| Venue | Publisher-reported IF | First decision | After review | Acceptance | Online after acceptance | Hybrid | Scope/risk |
|---|---:|---:|---:|---:|---:|---|---|
| Journal of Systems Architecture | 5.3 | 1 d | 43 d | 123 d | 11 d | Yes, subscription no publication fee | Primary; direct recent precedent, serious systems novelty bar |
| Computers and Electrical Engineering | 5.5 | 22 d | 71 d | 169 d | 13 d | Yes | Broader AI methods/applications; backup, scope needs practical framing |
| Neurocomputing | 6.7 | 8 d | 62 d | 139 d | 8 d | Yes | Direct topical publication but fundamental-method novelty bar; stretch |
| Future Generation Computer Systems | 5.9 | 3 d | 72 d | 183 d | 10 d | Yes | Strong systems/serving scale expectation; not recommended now |
| Computer Speech & Language | 3.0 | 3 d | 115 d | 226 d | 12 d | Yes | Speech-related scope weak; avoid |
| Pattern Recognition Letters | 3.5 | 17 d | 95 d | 196 d | 10 d | Yes | Concise recognition-focused article, weak fit; avoid |
| Journal of Parallel and Distributed Computing | 3.4 | 25 d | 162 d | 323 d | 6 d | Yes | Parallel/distributed evidence missing; avoid |

Times are publisher-reported journal-level metrics, not promises or acceptance probabilities. JSA roughly 134 days submission-to-online if simply adding the two reported intervals, not an individual prediction. First decisions include editorial screening. No dual submission. Lower impact factor does not imply better odds.

Sources: https://www.sciencedirect.com/journal/journal-of-systems-architecture/about/insights ; https://www.sciencedirect.com/journal/journal-of-systems-architecture/publish/guide-for-authors ; https://www.sciencedirect.com/journal/computers-and-electrical-engineering ; https://www.sciencedirect.com/journal/neurocomputing ; https://www.sciencedirect.com/journal/future-generation-computer-systems ; https://www.sciencedirect.com/journal/computer-speech-and-language/about/insights ; https://www.sciencedirect.com/journal/pattern-recognition-letters ; https://www.sciencedirect.com/journal/journal-of-parallel-and-distributed-computing

## Focused related-work comparison (not exhaustive systematic review)
| Prior work | Demonstrated concept already present | Consequence for FairFuzzKV |
|---|---|---|
| Liu et al., KIVI, ICML 2024, https://proceedings.mlr.press/v235/liu24bz.html | Asymmetric channel/token quantization and low-bit hardware-friendly inference | Cannot claim first K/V asymmetry or compare original KIVI without running it |
| Hooper et al., KVQuant, NeurIPS 2024, https://proceedings.neurips.cc/paper_files/paper/2024/hash/028fcbcf85435d39a40c4d61b42c99a4-Abstract-Conference.html | Layer sensitivity, pre-RoPE quantization, nonuniform and sparse outlier formats | No first sensitivity or outlier handling claim; model/hardware differences prevent head-to-head comparison |
| Li et al., KVTuner, ICML 2025, https://proceedings.mlr.press/v267/li25dd.html | Sensitivity-based mixed precision and constrained layer-level configuration search | Closest methodological prior; static mixed65 is not a novel general optimization technique |
| TailorKV, Findings ACL 2025, https://aclanthology.org/2025.findings-acl.1043/ | Quantization/offloading with tailored layer treatment | No claim of first layer-local memory management |
| Wu et al., KVC-Q, JSA 2026, https://doi.org/10.1016/j.sysarc.2026.103699 | Dynamic recency, token importance, head sensitivity, LongBench | Critical same-journal comparator; FairFuzzKV differs in paired equal-rate empirical audit, not superior compression |
| Chen et al., The Pitfalls of KV Cache Compression, ACL 2026, https://aclanthology.org/2026.acl-long.1926/ | Instruction-following failure modes under eviction | Negative-result auditing also has precedent; our focus is fixed-rate quantization / allocation vs decoded outcomes |
| Yao et al., VecInfer, ACL 2026, https://aclanthology.org/2026.acl-long.1454/ | Outlier-suppressed vector quantization with fused CUDA | Explicitly distinguish our dense reconstruction and slower decoding |
| Xie and Lin, Beyond, EMNLP 2026, https://aclanthology.org/2026.emnlp-main.526/ | Loss-aware nonuniform quantization | No first loss-aware approach claim |
| Teng et al., SlimKV, EMNLP 2026, https://aclanthology.org/2026.emnlp-main.983/ | Compression and reconstruction-free latent attention | Our packed cache does not remove reconstruction or demonstrate acceleration |
| Huang et al., CoMixKV, arXiv 2611.10096, https://arxiv.org/abs/2611.10096 | Multi-agent mixed precision under shared memory budget (preprint) | Context beyond single model; not directly evaluated, no superiority claim |

The contribution is an auditable accounting/evaluation protocol: exact equal-byte K/V-swapped comparison, frozen configuration across four checkpoints, case-clustered loss/gain breakdown, and separation of serialized bytes, allocated GPU memory and decode performance. This is a narrower novelty than a new quantization paradigm. The literature search is targeted, not exhaustive. Do not claim no other studies measure these aspects.

## Go/no-go and remaining
- Ready for internal manuscript review: yes. For JSA submission, strongly recommend a verified KVTuner or KIVI implementation plus a standard long-context evaluation, particularly against the KVC-Q paper. If compute is unavailable, disclose scope, consider broad CAEE only with practical rationale; do not advertise SOTA.
- Confirm published package license, D/G sanitized replay source, numerical export reproducibility with clean checkout, attribution and data availability.
- Confirm author list/order/affiliations, corresponding author, CRediT, funding, competing interests, approvals, AI-assisted preparation declaration. No declarations invented.
- JSA guide: original article, abstract max 250 words, 3–5 highlights max 85 characters, editable sources, research-data availability, figure preparation, single-anonymized peer review. Review live guide before submission.

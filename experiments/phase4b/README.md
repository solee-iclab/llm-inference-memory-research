# Phase 4-B — Real-document KV-cache optimization and QA validation

## Scope
Use the exact Phase 4 selection manifest (SHA-256 `5dae2a1f70fc72186488e6eecf118d222647a539dda068748f3029616cae93e3`). No new model/data downloads, no package installs. Natural document prompts and gold annotations are unchanged; only input IDs go to the model. The manifest, revision and all token ID hashes are checked and chat templates are re-tokenized before inference.

- **Prefix reuse:** both 8K-bin Qasper papers, 4 real questions each. Exact longest common token prefix (8191 and 8138 tokens) reused by independent copies of the cache. Both baseline and reuse process the same explicit prefix/suffix boundaries, batch 1. One prefix build per group; include build and per-request copy costs in group totals; 3 measured groups per mode and document, 48 measured requests total. This is sequential QA, not a concurrent or physical-block-sharing system. Common prefix includes chat format and possibly initial question tokens; no claim of real-world cache hit rate.
- **Offload:** all three 16K-bin documents (actual prompts approximately 13K–16.5K). Resident vs CPU-offloaded DynamicCache, batch 1, 1024-token chunks. First stored question per doc for fixed-output performance, 3 trials per mode, 18 measured requests. A smaller batch than Phase 2 deliberately tests a single actual QA request; do not directly compare percentages to synthetic Batch 4. All questions from these docs used for natural QA.
- **Quality:** all 27 original questions from the 9 selected documents in one baseline arm (resident or prefix baseline); compare an additional 17 optimized answers (8 prefix, 9 offload). Fixed-output performance and quality runs are separate; QA greedy, EOS termination or 128-token cap. Report answers, stop reasons, exact generated-token identity, max normalized whitespace-token F1 and exact match over reference strings. Same score as Phase 4-A; not official full Qasper or LongBench benchmark scores, and lexical metrics do not establish semantic correctness. Quality-only cases do not establish optimized-mode equivalence. No gold in prompts.

## Conditions and metrics
Qwen2.5-3B-Instruct revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`; PyTorch 2.8.0+cu128, Transformers 4.57.1, FP16, SDPA auto, DynamicCache, RTX 3060. One 8-output-token warmup per mode per doc, excluded. 32 output tokens in measured requests, ignore EOS. Alternate paired mode order. Each document runs in its own subprocess (1800s limit; failures/partial outputs recorded). No profiler during measurements. Model-side CUDA-synchronized TTFT, TPOT, total time, output tokens/s, maximum CUDA allocated/reserved bytes, process RSS, logical cache tensor bytes on CPU/GPU. Model loading, tokenization and input construction excluded. Prefix reuse TTFT includes copy, excludes initial build; cold-first TTFT and group totals include build. `processed_input_tokens` is algorithmic token count, not actual memory traffic. `paired_performance.csv` changes are (optimized - baseline)/baseline x 100; negative means reduction. Paired metrics only if both modes complete all 3 groups. No measured PCIe/DRAM bandwidth or physical VRAM claim. Do not generalize from small, preselected subset.

## Reference work
- Qasper: https://aclanthology.org/2021.naacl-main.365/
- LongBench: https://aclanthology.org/2024.acl-long.172/
- LongBench lexical QA scoring: https://github.com/THUDM/LongBench/blob/main/LongBench/metrics.py
- FlexGen (ICML 2023): https://proceedings.mlr.press/v202/sheng23a.html
- Prompt Cache (MLSys 2024): https://proceedings.mlsys.org/paper_files/paper/2024/hash/a66caa1703fe34705a4368c3014c1966-Abstract-Conference.html
- Transformers cache documentation: https://huggingface.co/docs/transformers/v4.57.1/kv_cache

## Run / output
Download the code ZIP and matching BAT to same folder; close GPU-heavy programs and double-click BAT. Existing project/environment and data unchanged. Check `status.json`, `summary.csv`, `paired_performance.csv`, `quality_results.csv`, `paired_quality.csv`, `paired_fixed_outputs.csv`, `case_status.json`, raw CSV/JSONL and logs. Source dataset text/IDs/answers should not be published without checking terms. Windows GPU execution requires target-PC verification.

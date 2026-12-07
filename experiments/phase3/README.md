# Phase 3: exact shared-prefix KV reuse

## Purpose
The previous Phase 1-B and Phase 2 used chunked prefill and cache offloading. The JD also names common-prefix multi-agent inference. This experiment models four sequential independent requests with a shared token-identical prefix and distinct suffixes. It is not a concurrent production server, vLLM PagedAttention, cache eviction, or multi-agent orchestration implementation.

## Prior work
- Gim et al., Prompt Cache (MLSys 2024), https://proceedings.mlsys.org/paper_files/paper/2024/hash/a66caa1703fe34705a4368c3014c1966-Abstract-Conference.html : precompute and reuse overlapping attention states.
- vLLM Automatic Prefix Caching, https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/ : reuse identical prefix blocks to avoid repeated prefill.
- Hugging Face Transformers 4.57.1 KV cache strategies, https://huggingface.co/docs/transformers/v4.57.1/en/kv_cache : prefill and reuse a cache, independently copy it for each request.
- Hugging Face cache explanation, https://huggingface.co/docs/transformers/v4.57.1/cache_explanation : absolute cache positions and combined attention mask.

## Controlled design
- Same model revision, FP16, SDPA auto, RTX 3060, DynamicCache, no offload. Existing environment only.
- Common prefix length 2048 or 8192, four distinct synthetic 128-token suffixes, 32 generated tokens per request, batch 1.
- Baseline recomputes prefix in 1024-token chunks then suffix each time. Reuse builds the same prefix once, makes an independent deep copy for each request, then runs identical suffix prefill and decode. All outputs paired by identical input hashes. No physical block sharing claim.
- 1 warmup group per mode and length, 3 measured paired groups each. Alternate mode order by trial. 48 measured requests total, 12 measured groups.
- TTFT excludes model load and input preparation; warm reuse includes cache copy and suffix prefill; group sum includes the initial cache build. All phase boundaries synchronized. Cold first TTFT = prefix build + first warm TTFT. Group total is sum of measured intervals, not wall-clock or server throughput. Explicitly report amortized costs, copy cost, persistent prefix memory, total processed input tokens (not FLOPs), peak PyTorch allocated and reserved bytes, TPOT and output-token equivalence.
- Hypothesis: skipping repeated prefix processing reduces warm TTFT; benefit grows with prefix length and number of requests, offset by cache creation, retained memory and copying. Output consistency is measured, not guaranteed; synthetic exact greedy matches are not a general accuracy evaluation.
- Raw rows are saved after each group and appended after each completed request. Errors/OOMs are recorded. No changes to global driver settings or packages.
- A full prefix hit is forced by construction, not an observed service hit rate. No data movement counters, no actual memory bandwidth, no concurrency or scheduling/eviction evaluation.

## Output
metadata.json, input_manifest.json, requests.jsonl, groups.jsonl, raw_requests.csv, raw_groups.csv, paired_outputs.csv, summary.csv, status.json, nvidia-smi snapshots, console/launcher logs, package versions, source and Phase 2 reference summary.

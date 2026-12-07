# Phase 1-B — Long-context prefill memory cliff

## Background and research question
Phase 1 (2026-12-03, Qwen2.5-3B-Instruct, FP16, RTX 3060 12 GiB, PyTorch 2.8.0+cu128, Transformers 4.57.1) completed 35 measured trials in seven conditions; two 8192-token conditions (batch 2/4) failed at warmup due to OOM. The archived original script is included as `baseline_reference.py`; `phase1_reference_summary.csv` is the original summary.

At 2048 tokens × batch 4 and 8192 × batch 1 the logical prefill KV payload was identical (288 MiB), but median TTFT was 3.956 s vs 44.718 s and peak allocator memory was 8.70 vs 15.69 GiB. The latter exceeds physical dedicated capacity; CUDA allocator statistics are not physical VRAM occupancy. Long prefill temporary attention tensors and Windows system memory fallback are hypotheses, not established causes. Original code already used `logits_to_keep=1`, so full-sequence logits are not the planned intervention.

## Literature and implementation references
- Dao et al., FlashAttention, NeurIPS 2022: https://proceedings.neurips.cc/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract.html — exact attention with tiling and reduced memory traffic; standard attention can materialize quadratic-size intermediates.
- Agrawal et al., Sarathi-Serve, OSDI 2024: https://www.usenix.org/conference/osdi24/presentation/agrawal — chunked prefills for serving schedules. Our sequential chunking ablation is inspired by the idea, not a reproduction of the scheduler or its serving results.
- PyTorch 2.8 SDPA: https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html and https://docs.pytorch.org/docs/2.8/generated/torch.nn.attention.sdpa_kernel.html — auto backend selection, forced backend testing, FP32 math intermediates for half inputs.
- Transformers v4.57.1 Qwen2: https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen2/modeling_qwen2.py — explicit cache positions, attention mask, past KV, logits_to_keep.
- NVIDIA system memory fallback: https://nvidia.custhelp.com/app/answers/detail/a_id/5490 — shared memory can allow work to continue after dedicated GPU memory is exhausted, with lower speeds; does not establish that fallback happened in our run.

## Protocol
Same pinned cached model revision, tokenizer, synthetic input generator, greedy decode, output length 32, dtype FP16, dynamic cache, SDPA auto unless forced, same timing definition as Phase 1. Fresh worker/model per condition to isolate failed allocations; model load not timed. One warmup (CPU-op profiler for prefill only, best effort), three unprofiled measurements. If a warmup/trial fails, record it and skip further repetitions for that condition. Per-condition timeout 900 s; other conditions continue. Fixed condition order. No internet, package changes, model downloads or global NVIDIA setting changes.

| condition | input per sequence | batch | prefill chunk | SDPA |
|---|---:|---:|---:|---|
| control | 2048 | 4 | full | auto |
| baseline | 8192 | 1 | full | auto |
| chunk2048 | 8192 | 1 | 2048 | auto |
| chunk1024 | 8192 | 1 | 1024 | auto |
| capacity | 8192 | 2 | 1024 | auto |
| fused | 8192 | 1 | full | first supported candidate of efficient/flash/cuDNN, short real-model probe; skip if none |

Chunks use causal attention with all previous cached tokens, positions and masks maintained, no context truncation. Intermediate chunk logits discarded; first generated token only after entire input. Chunking bounds the attention query dimension but re-reads cached K/V and can add overhead. If full-length score tensor is materialized, its shape scales as batch × query heads × query length × key length; the last chunk limits query length while retaining full key length. Chunking does not change final logical cache size. Backend auto selection can vary with shape/mask; profiler operator names indicate actual paths in profiled warmup, not necessarily every measured trial. The optional forced backend may be the same as auto, or may pass short probe but fail at long context; record rather than assume availability.

## Measurements and validity
- Exact logical KV payload against theoretical formula (36,864 bytes per token per sequence); first output uses full prompt, last generated output not fed back (cache length S+31).
- TTFT, TPOT, aggregate decode tokens/s, E2E output tokens/s, phase-specific peak allocated/reserved bytes. Wall clock with CUDA synchronization; warmup/profile and sampling overhead not included as separate components but monitoring may perturb runtime slightly.
- Short full/chunk reference against original manual loop, token IDs retained for all trials. Report exact greedy output match across comparable B=1 long cases; synthetic tokens do not measure broad answer quality. If outputs differ, report and investigate; do not claim quality preserved. No fixed expected speedup.
- `samples.jsonl`: device-wide NVIDIA-SMI snapshots (used memory, compute utilization, memory activity, temperature, power), process RSS and system RAM. Device metrics can include other processes. NVML memory utilization is activity, not bandwidth or capacity.
- `windows_gpu_memory.jsonl`: PID-filtered Windows WDDM performance counters per adapter instance, best effort. `dedicated_bytes` and `shared_bytes` sum all matching GPU instances; raw names retained, not attributed to one adapter unless validated. No instance / failed counters are missing data, not zero. Counters sample approximately once per second, may miss brief peaks and do not prove residency or migration. Time intervals in `events.jsonl` identify prefill/decode; sample maxima are not exact high-water marks. No hardware DRAM/PCIe byte counters here; do not claim measured bandwidth.
- Fresh worker and low repetition count reduce time, not all variance; compare medians and ranges, with output equivalence and same run's baseline. If WDDM evidence absent, fallback hypothesis remains unresolved. A later explicit driver-policy A/B test or hardware profiling would be needed for stronger causal attribution. No driver-policy changes in this run.

## Output
`protocol.json`, `worker_status.json`, `raw_trials.csv`, `summary.csv`, per-case metadata, preflight, trials/events/samples JSONL, Windows monitor logs and counter JSONL, source and original Phase 1 summary, launcher/console logs, environment freeze. In summary, reduction percentage uses current-run 8192 × batch 1 baseline only; all samples max includes model loading and warmup; measured prefill sample maxima are separately labelled. Failure/skips are valid diagnostic outcomes, not successes. Report exact trial counts. Original Phase 1 files are never overwritten.

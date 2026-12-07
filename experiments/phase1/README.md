# Phase 1 — LLM inference workload characterization

Status: experimental protocol, not experimental results.

## Research questions and references
- Splitwise (ISCA 2024): separate prefill and decode. https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/
- Roofline (CACM 2009): distinguish memory capacity, bandwidth and compute ceilings. https://doi.org/10.1145/1498765.1498785
- PagedAttention (SOSP 2023): KV-cache memory requirement and management. https://arxiv.org/abs/2309.06180
- Transformers 4.57.1 cache API: https://huggingface.co/docs/transformers/v4.57.1/kv_cache
- Qwen2 implementation (version-specific): https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen2/modeling_qwen2.py

This is a controlled single-GPU characterization inspired by prior work, not a reproduction of their clusters or inference engines.

## Design
- Qwen2.5-3B-Instruct, fixed revision aa8e72537993ba99e69dfaafa59ed015b17504d1, FP16, RTX 3060 12 GiB, SDPA, DynamicCache.
- 512/2048/8192 input tokens x static batch sizes 1/2/4; 32 outputs per sequence, greedy argmax, fixed output length even after EOS.
- Synthetic repeated tokenized passages, no padding. One condition warmup, five measured trials. Fixed ascending order; not a concurrent request arrival or production traffic benchmark.
- First output from prefill, then 31 decode forwards. The final KV length is input+31, not input+32.
- Timing: host wall clock with CUDA synchronization at phase boundaries; input preparation, inspection between phases, final CPU copy and model loading excluded. TTFT here is model-level first-token availability, not network/client latency. TPOT = total decode wall time / 31, per sequence; decode throughput = batch*31 / decode seconds. Total = prefill + decode (not service end-to-end).
- Theoretical KV tensor payload = 2 * layers * KV heads * head dim * 2 bytes * batch * cached tokens = 36,864 bytes per token per sequence. Actual payload sums tensor numel * element_size. Allocator peaks include other tensors and differ from physical VRAM or whole-GPU usage. CPU RSS snapshots are not CPU peaks. WDDM can use shared GPU memory; an allocation success does not prove all data resided in dedicated VRAM.
- OOM is retained as a result and the failing condition is stopped without silently reducing context/batch or switching precision. Unexpected errors stop the sweep to preserve usable data. Five repetitions support descriptive median/min/max, not reliable tail-latency estimation.
- No measured DRAM bandwidth or kernel-level FLOP data in this phase; neither a bandwidth bottleneck nor next-generation memory benefit can be proven by these timings alone. SDPA backend is auto-selected. Fixed ascending condition order and Windows background activity may confound timing. No quality assessment yet.

## Outputs
`metadata.json`, `preflight.json`, `raw_trials.csv`, `summary.csv`, `nvidia_smi_before.txt`, `nvidia_smi_after.txt`, run log and launcher log. Raw results are written after each trial. Inspect cache equality and compare success counts before using medians. Do not present experiment hypotheses as results.

## Re-run
Use the paired BAT file. It reuses the existing .conda and hf_cache; it does not install packages or download a model. Store independent timestamped run folders under results/phase1. Close GPU-heavy software before the run.

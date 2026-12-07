# Phase 2 — KV cache offloading and backend ablation

## Motivation and reference evidence
Phase 1-B (2026-12-03, RTX 3060 12 GiB, Qwen2.5-3B-Instruct revision aa8e72537993ba99e69dfaafa59ed015b17504d1, FP16, Transformers 4.57.1, PyTorch 2.8.0+cu128) achieved median TTFT 43.884 s -> 3.460 s, peak allocated 15.685 -> 6.248 GiB, E2E output throughput 0.686 -> 5.094 tokens/s, at 8192 input, batch 1, 32 output, chunk 1024. The identical logical KV payload (288 MiB) and profiled SDPA operator change (36 math -> 36 math + 252 efficient) suggest transient attention and backend selection contributed. WDDM counters were unavailable, so system-memory fallback remains an unconfirmed hypothesis. The original Phase 1-B summary is attached unchanged.

## Literature
- Sheng et al., FlexGen (ICML 2023), https://proceedings.mlr.press/v202/sheng23a.html — memory hierarchy placement and offloading for LLM inference. This experiment uses the Transformers cache mechanism, not FlexGen's optimizer or complete system.
- Transformers 4.57.1, DynamicCache API, https://huggingface.co/docs/transformers/v4.57.1/en/internal/generation_utils — offloading=True moves layer KV tensors to CPU and prefetches as needed.
- PyTorch 2.8 SDPA, https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html — backend selection and numerical/implementation differences. Math backend control isolates effects at fixed chunk size.

## Research questions
1. With chunk size held at 1024, does forcing the math backend in prefill increase peak allocation and TTFT relative to automatic selection? Decode always uses the default backend; this is not a direct proof of all causes of the original cliff.
2. With chunk size and backend fixed, how does explicit cache offloading change logical CPU/CUDA cache placement, peak CUDA tensor allocation, TTFT, TPOT and E2E output throughput? Does the trade-off become more pronounced when logical cache increases?

## Conditions
All conditions: 32 generated tokens, FP16, identical deterministic synthetic prompt, SDPA auto unless specified, chunk size 1024, one profiled warmup (fallback without profiler), three unprofiled measured trials, separate fresh model process per condition. No download, dependency changes, or global NVIDIA policy changes. Fixed condition order and 900s timeout per worker. Batch means concurrent sequences in a static batch, not a production serving load test.

| Input tokens | Batch | Logical prefill KV payload | Strategies |
|---:|---:|---:|---|
| 8192 | 1 | 288 MiB | Resident auto, resident math-only prefill, offloaded auto |
| 16384 | 2 | 1152 MiB | Resident auto, offloaded auto |
| 16384 | 4 | 2304 MiB | Resident auto, offloaded auto |

Expected logical cache payload: 36,864 bytes per token per sequence. Offloading changes device placement, not total logical bytes. The synchronized device snapshot at each phase boundary may include prefetched layer(s), and does not establish physical GPU residency. Explicit CPU tensor placement differs from Windows driver fallback. Measure all resident/offload pairs in the same run; use that run's resident median as baseline. Negative reduction means increase. Compare generated token sequences against first measured resident trial for each shape and report reference reproducibility; no broad model quality conclusion. Any error, OOM or timeout is not a successful run. A lack of benefit is a valid outcome.

## Metrics and limitations
- TTFT, TPOT, E2E throughput and phase-specific peak allocated/reserved memory. Same manual loop as Phase 1-B; timing excludes model load, prefill profile warmup and separate metadata checks. Phase timestamps and event writes have small overhead. CUDA allocator statistics are not physical dedicated VRAM.
- CPU/CUDA logical cache bytes at synchronized prefill and final decode boundaries. CPU process RSS and system RAM sampling; device-wide nvidia-smi samples may include other processes. WDDM counters best effort, with explicit startup, status and error log; missing results are not zeros. No physical DRAM bandwidth or PCIe byte measurement.
- Compare same shape, same prompt, same decode length, same chunk size, and only the chosen strategy changed. Kernel profile is from warmup; no assumption that each measured call has identical backend. Offloading can incur significant data movement and latency. No quantization applied; no model weights changed.

## Files
`protocol.json`, `worker_status.json`, `raw_trials.csv`, `summary.csv`, per-case metadata, preflight, trials/events/samples JSONL, WDDM logs/status, requirements, source, previous summary, launcher and console. ZIP preserved even if individual cases fail. Phase 1 and 1-B results are untouched.

# LLM Inference Workload Analysis and Memory Optimization

**Independent research project · December 2026**  
[한국어 요약](README.ko.md) · [Experimental protocols](experiments/) · [Measured results](results_reference/) · [Dataset selection](data_reference/)

This project investigates how long-context LLM inference consumes memory, how attention implementation and cache placement affect latency, and when prefix reuse is beneficial. It follows a baseline → diagnosis → optimization → real-document validation workflow on a single consumer GPU, rather than optimizing one metric in isolation.

## Key findings

| Study | Measured result | Conditions |
|---|---|---|
| KV-cache sizing | 35/35 successful trials matched theoretical tensor bytes | 512–8,192 input tokens, batch 1–4; two 8K batch conditions failed during warm-up |
| Chunked prefill | TTFT 43.884 → 3.460 s (−92.12%); peak CUDA allocated 15.685 → 6.248 GiB (−60.17%) | Synthetic, 8,192 tokens, batch 1, 1,024-token chunks |
| Real-document validation | Mean TTFT reduction 93.42%; peak CUDA allocated reduction up to 60.54% | Three matched 8K-class Qasper / LongBench documents, batch 1; three trials per arm |
| Cache offloading | Peak CUDA allocated 9.644 → 7.515 GiB (−22.08%); TPOT +19.06% | Synthetic, 16,384 tokens, batch 4, 1,024-token chunks |
| Prefix reuse | Warm TTFT −97.87%; total group time −41.06–41.09% including initial cache build and copies | Two real Qasper papers, four sequential questions per paper |
| Answer stability | 17/17 natural-answer pairs and 33/33 fixed-output pairs had identical generated token IDs | Phase 4-B; selected paired queries, not overall QA accuracy |

Peak CUDA allocated is PyTorch allocator accounting, **not physical dedicated VRAM occupancy**. TTFT is model-side first-token latency, not network/client latency. All improvements are relative to each study's own baseline; percentages from different conditions must not be combined.

## Research flow

| Phase | Question | Method |
|---|---|---|
| [1-A](experiments/phase1/README.md) | How do input length and batch size change memory and inference performance? | 3 × 3 sweep, theoretical and measured KV payload, TTFT/TPOT/throughput |
| [1-B](experiments/phase1b/README.md) | Why does long-context prefill slow down sharply? | Same total input tokens at different shapes; full vs chunked prefill; profiled attention operators |
| [2](experiments/phase2/README.md) | How much GPU allocation can offloading save, and at what cost? | Resident vs CPU-offloaded DynamicCache, attention backend ablation |
| [3](experiments/phase3/README.md) | Can repeated prefix computation be avoided? | Independent copies of a precomputed KV cache; include build/copy costs |
| [4 data](experiments/phase4_data/README.md) | Which real documents should be used before observing outcomes? | Prespecified length bins and question counts, 566 documents/samples inventoried, nine selected, 27 questions |
| [4-A](experiments/phase4a/README.md) | Did repeated synthetic input inflate the gains? | Replace only document-region tokens; match lengths, questions and chat-template tokens |
| [4-B](experiments/phase4b/README.md) | Do improvements persist with real QA workloads? | Offloading and exact-prefix reuse; separate fixed-length performance and natural QA runs |

### Why the results matter

At 2,048 tokens × batch 4 and 8,192 tokens × batch 1, the logical KV payload is identical (288 MiB), yet baseline TTFT differs greatly (3.956 vs 44.718 s). Chunking reduces temporary allocation pressure and changes the selected SDPA backend. With chunk size held constant, automatic backend selection reduced TTFT by 47.58% versus forced Math (Phase 2). This is evidence of a backend contribution, not a complete causal decomposition of the initial slowdown.

In the real-document control, average TTFT reduction was 93.42% for natural documents and 93.46% for matched repeated-token controls (difference approximately 0.04 percentage points). Peak allocator bytes also matched between paired input types at each setting. Thus these three cases do not support the hypothesis that repetition alone inflated the improvement.

Offloading reduces GPU-resident KV payload but increases decode latency. On real 13K–16.5K documents at batch 1, peak allocation fell 6.51–7.96%, while TPOT increased 17.78–18.06%. At the sampled post-prefill boundary, GPU KV tensor payload was 97.22% lower; total CPU+GPU logical payload was unchanged. Prefix reuse saves time for repeated requests but needs an additional cached copy; real-document peak allocation increased about 4.51%. The first cold request was slightly slower. Neither method is an unconditional speedup.

## Setup and reproducibility

Original environment: Windows 11, RTX 3060 12 GiB, Ryzen 5 7600, ~32 GB RAM; Python 3.11.18, PyTorch 2.8.0+cu128, Transformers 4.57.1, FP16, SDPA, greedy decoding. Model: `Qwen/Qwen2.5-3B-Instruct`, pinned revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`. See [original package freeze](requirements-reference.txt). Exact timings depend on the GPU, driver, OS, background load and chosen attention kernels. Windows WDDM monitoring is best effort; the original experiment was not validated on Linux.

### 1. Prepare an isolated environment (PowerShell)

From the repository root, using an installed Conda distribution:

```powershell
conda create -n llm-memory-research python=3.11 pip -y
conda activate llm-memory-research
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); assert torch.cuda.is_available()"
```

This pins the main dependencies; `requirements-reference.txt` records the complete package snapshot from the measured run. Do not reinstall if using the existing experiment environment. Install compatible NVIDIA drivers separately if needed. No model weights are included in this repository.

### 2. Prepare the model and run the benchmarks

```powershell
# Explicit download into local_workspace/hf_cache (several GB)
python run_experiment.py prepare_model
# Offline inference; separate output directory per run
python run_experiment.py phase1
python run_experiment.py phase1b
python run_experiment.py phase2
python run_experiment.py phase3
# Download official dataset archives and create exact selection manifest
python run_experiment.py phase4_data
```

Use the `selected_documents.json` path printed under the Phase 4 data output directory:

```powershell
$manifest = 'local_workspace/results/phase4_data/<RUN_ID>/selected_documents.json'
python run_experiment.py phase4a --manifest $manifest
python run_experiment.py phase4b --manifest $manifest
```

Replace `<RUN_ID>` with the actual directory name. Use `--workspace <path>` consistently to reuse a different model/data cache. For example, with an existing research environment, run the wrapper using that environment's Python and set `--workspace` to the original project directory. The original benchmark scripts are unchanged; their archived per-phase READMEs describe the initial private BAT workflow. The new wrapper provides the public workflow. The wrapper has been syntax- and argument-checked, not GPU-rerun. Long prefill conditions can run slowly or OOM; preserve these outcomes and check completion counts/status files rather than relying on process exit code alone.

Phase 4 uses the exact selection manifest SHA-256 `5dae2a1f70fc72186488e6eecf118d222647a539dda068748f3029616cae93e3`. The source archive URLs/hashes and selected document/question IDs are in [data_reference](data_reference/). Regeneration requires the same source archive bytes, tokenizer and selection logic. The LongBench URL is not revision-pinned upstream; compare the recorded hash. If manifest bytes differ, stop and investigate instead of silently bypassing the hash check. The original manifest can be used locally if available.

## Data and result availability

- Source datasets: [Qasper (NAACL 2021)](https://aclanthology.org/2021.naacl-main.365/) and [LongBench (ACL 2024)](https://aclanthology.org/2024.acl-long.172/), specifically MultiFieldQA-en. Obtain data through the official sources. Full document text, prompts, gold answers, original generated text and token arrays are intentionally not redistributed here.
- `results_reference/` contains measured aggregate CSVs and selected per-trial numeric/identifier columns from the original experiment ZIPs. Redacted columns are listed in `provenance.json`; summary files are unchanged. Raw private archives, dataset manifests and logs should be retained separately for audit and must not be committed. Code hashes and original archive hashes are recorded for provenance.
- The 27-question baseline subset achieved lexical F1 0.3388 and EM 0%; identical output IDs on the paired subset do not establish high QA accuracy or general quality preservation. This is not an official full Qasper/LongBench score.

## Limitations and future work

One model, one GPU, FP16 and small selected samples (3–5 repetitions per condition). Some Windows memory counters were unavailable. WDDM fallback is a hypothesis, not confirmed by the allocation statistics. No measured hardware DRAM/PCIe bandwidth, FLOP/s or real next-generation memory comparison. No production SLO, concurrent multi-agent serving, physical PagedAttention block sharing, cache hit-rate/eviction study or KV quantization implementation. Prefix reuse is exact-prefix cache copying with sequential requests. Future work: hardware-counter profiling and calibrated Roofline/sensitivity analysis; larger quality benchmarks and concurrency evaluation; additional models, memory tiers and quantization.

## References

- [Splitwise, ISCA 2024](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/)
- [Roofline, CACM 2009](https://doi.org/10.1145/1498765.1498785)
- [PagedAttention, SOSP 2023](https://arxiv.org/abs/2309.06180)
- [FlexGen, ICML 2023](https://proceedings.mlr.press/v202/sheng23a.html)
- [KIVI, ICML 2024](https://proceedings.mlr.press/v235/liu24bz.html) (reviewed, not implemented)
- [FlashAttention, NeurIPS 2022](https://proceedings.neurips.cc/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract.html)
- [Sarathi-Serve, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal)
- [Prompt Cache, MLSys 2024](https://proceedings.mlsys.org/paper_files/paper/2024/hash/a66caa1703fe34705a4368c3014c1966-Abstract-Conference.html)
- [Transformers v4.57.1 KV cache](https://huggingface.co/docs/transformers/v4.57.1/kv_cache), [PyTorch 2.8 SDPA](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html)

No software license has been selected for this package. Review rights, institutional obligations, and third-party terms before public release or choosing a license. Refer to the original sources for model and dataset terms.

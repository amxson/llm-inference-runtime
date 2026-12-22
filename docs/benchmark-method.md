# GPU benchmark methodology and parity notes

This document summarizes the Colab Tesla T4 setup, the FP16 parity investigation that motivated running both engines in FP32, and the measurement definitions behind [`benchmarks/results/gpu_final_comparison.json`](../benchmarks/results/gpu_final_comparison.json).

## Hardware and isolated environments

- **GPU:** Tesla T4 (15,360 MiB reported by `nvidia-smi`; 14.56 GiB Torch-visible), compute capability 7.5, NVIDIA driver 580.82.07.
- **Software stacks:** Isolated Python 3.13.15 venvs, both with `torch 2.10.0+cu129`.
  - Runtime venv: `transformers 5.17.0`
  - Baseline venv: unmodified `vllm 0.17.1`, `transformers 4.57.6`
- **Model:** `Qwen/Qwen2.5-0.5B`, pinned revision `060db6499f32faf8b98477b0a26969ef7d8b9987` (`Qwen2Tokenizer`, context capped at 2048 for serving).
- **Precision:** Native FP32 in both engines (original checkpoint loaded directly as FP32, not promoted FP16 weights).

## Why the comparison ran in FP32

Under FP16 on the T4, all 24 fixed prompts matched their independent cached reference at concurrency 1, but two prompts diverged at concurrency 2 (`request-01` at token 36 and `request-18` at token 29).

I ran a targeted offline parity diagnostic on the exact mismatch steps:
- All input ID, attention mask, and RoPE position-ID checks passed.
- K/V collation and splitting were bitwise exact across all 24 layers.
- Repeated forwards were deterministic within each batch shape, and swapping in the independent reference cache did not restore the unbatched token.
- The divergent steps occurred at tied or near-tied FP16 top-2 logits (margins around `0.015625`).

Follow-up FP16 numerical probes (disabling reduced-precision FP16 GEMM reductions, math-only SDPA, eager attention, and an FP32-only output-head hook) still produced 1–3 mismatches out of 24 requests at concurrency 2. I ran both engines in native FP32 after FP16 outputs diverged under batching. Under native FP32, the runtime passed 24/24 exact internal parity at capacities 1, 2, and 4, 8 manual greedy checks, zero-budget/forced-EOS checks, and 24 loopback SSE streams (1,760 token IDs).

## Workload and timing definitions

- **Workload:** 24 varied prompts with mixed 32/64/128-token output budgets at concurrencies 1, 2, and 4.
- **Session order:** Four sequential residency sessions in ABBA order (`runtime`, `vllm`, `vllm`, `runtime`), rotating concurrency order per session, one server resident at a time.
- **Warmups & repetitions:** 2 excluded warmup cohorts per session and concurrency (24 warmups total); 10 measured repetitions per engine and concurrency (60 cohorts, 1,440 requests total, 0 failures).
- **Engine flags:**
  - This runtime: math-only SDPA, cached continuous greedy batching over loopback HTTP/SSE.
  - Unmodified vLLM 0.17.1: `TRITON_ATTN`, `--enforce-eager`, prefix caching disabled, `max_model_len=2048`, `max_num_seqs=4`, `gpu_memory_utilization=0.70`. Because CUDA graphs and compilation were disabled, this is not a best-tuned vLLM deployment.
- **Metrics:**
  - Request latency and TTFT pool all 240 request observations per engine and concurrency. TTFT runs from immediately before HTTP send (after client semaphore admission) to the first nonempty token-ID SSE event.
  - Throughput is the median whole-cohort generated tokens/sec rate.
  - Peak allocated/reserved memory figures describe this runtime's PyTorch CUDA allocator only, not physical VRAM or equivalent vLLM memory.

## Measured results

| Capacity | Engine | Median latency (ms) | p95 (ms) | Median TTFT (ms) | Median tok/s | Median req/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | This runtime | 2,171.24 | 4,445.09 | 37.19 | 29.36 | 0.400 |
| 1 | vLLM | 1,679.99 | 3,411.81 | 54.74 | 38.03 | 0.519 |
| 2 | This runtime | 2,494.51 | 5,093.21 | 100.72 | 49.06 | 0.669 |
| 2 | vLLM | 1,723.22 | 3,460.31 | 76.81 | 70.94 | 0.967 |
| 4 | This runtime | 3,021.65 | 6,105.12 | 118.08 | 76.78 | 1.047 |
| 4 | vLLM | 1,741.34 | 3,493.94 | 78.18 | 126.97 | 1.731 |

- **vLLM / runtime throughput ratio:** `1.30×` (c=1), `1.45×` (c=2), `1.65×` (c=4).
- **Exact output parity:** 100% across all 720 paired cross-engine outputs and all internal runtime references on this workload.
- **Runtime PyTorch allocator peaks (allocated / reserved GiB):** `1.873 / 1.988` (c=1), `1.878 / 1.994` (c=2), `1.894 / 2.033` (c=4).
- **Raw artifact SHA-256:** `e609163efa26fdaaafd87895b1f2cffe66d276c462dd631c9507a393efd72a6d` (`benchmarks/results/gpu_final_comparison.json`, measured from source commit `14700d46569f2889d9b3ed110cbccf1b293c6c38`).

## Limitations

- vLLM ran with `--enforce-eager` and prefix caching disabled; I did not measure a tuned vLLM setup, which would likely be faster.
- Both engines shared `torch 2.10.0+cu129` but used different `transformers` versions (`5.17.0` vs `4.57.6`), and vLLM received pretokenized prompt IDs while this runtime's HTTP endpoint tokenized text.
- One small model (`0.5B`), one T4 GPU, and 240 correlated requests per level are exploratory measurements, not production capacity or tail-SLA guarantees.
- The public profiler at [llm.amarasfaw.com](https://llm.amarasfaw.com/#/runtime) runs `distilgpt2` on CPU; GPU measurements are separate recorded artifacts.

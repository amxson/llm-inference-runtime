# LLM Inference Runtime

I built a small Python runtime that generates text one token at a time using PyTorch and Hugging Face models. It queues requests, reuses each request's attention cache, and lets active requests share a model call. I built the profiler to show which requests ran, what each model call processed, and when the runtime released a cache.

[Open the live profiler](https://llm.amarasfaw.com/#/runtime) · [Run locally](#run-locally) · [GPU benchmark](#gpu-comparison)

## Run locally

Use Python 3.11+ and Node 22.12+ (24 recommended). On Linux/macOS, run these commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[server,test]"
export LLM_RUNTIME_CORS_ORIGINS="http://127.0.0.1:5173,http://localhost:5173"
python -m uvicorn llm_runtime.server:app --host 127.0.0.1 --port 8765
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[server,test]"
$env:LLM_RUNTIME_CORS_ORIGINS="http://127.0.0.1:5173,http://localhost:5173"
python -m uvicorn llm_runtime.server:app --host 127.0.0.1 --port 8765
```

From the repository root in another terminal, run `cd frontend`, `npm ci`, then `npm run dev`. Open [the local profiler](http://127.0.0.1:5173/#/runtime). First load downloads distilgpt2 into the normal Hugging Face cache.

## Demo

[Open the live profiler](https://llm.amarasfaw.com/#/runtime). In Playground, submit a prompt to stream tokens from distilgpt2 on CPU. In Runtime, select **Live** to inspect the model calls or **Replay** to step through a recorded trace. Replay and the benchmark views work without the API. Cold starts can take time, and live telemetry describes the responding server instance. Use non-sensitive prompts.

![Live profiler showing prompt prefill, one-token decode steps, and the released KV cache for a completed request](docs/images/final-runtime.jpg)

## What it does

- Wrote greedy decoding and a separate sampling path with temperature, top-k, and top-p.
- Built a FIFO scheduler that fills open batch slots as requests finish. For cached decoding, I pad histories of different lengths, mask the padding, and split the returned cache back into each request's state. Reusing K/V avoids replaying the full prompt on every step, at the cost of copying cache tensors to form each batch.
- Added a model-input adapter so GPT-2 and Qwen can use the same scheduler. I kept an uncached path to check generated token IDs against the cached path.
- Built an HTTP server that streams token events and publishes trace snapshots between model calls. A single worker owns the request and cache state, including disconnect cleanup.

## Architecture

[Execution paths and API reference](docs/architecture.md).

## GPU comparison

Both engines ran the same **Qwen2.5-0.5B** checkpoint in **FP32** on one **Tesla T4**. The workload used 24 prompts with 32/64/128-token budgets, two excluded warmup cohorts per session and capacity, and ten measured repetitions per engine and capacity across four sessions in ABBA order. Latency is median per-request time over loopback HTTP/SSE. Throughput is median whole-cohort generated tokens per second.

| Concurrency | Runtime latency (ms) | vLLM latency (ms) | Runtime tok/s | vLLM tok/s | vLLM / runtime |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,171.24 | 1,679.99 | 29.36 | 38.03 | 1.30× |
| 2 | 2,494.51 | 1,723.22 | 49.06 | 70.94 | 1.45× |
| 4 | 3,021.65 | 1,741.34 | 76.78 | 126.97 | 1.65× |

vLLM delivered higher throughput and lower median request latency at all three capacities. Increasing this runtime's capacity from 1 to 4 raised throughput from 29.36 to 76.78 tok/s and median request latency from 2.17 to 3.02 s. All 1,440 measured requests succeeded. The runtime matched its reference token IDs, and all 720 paired outputs matched across engines on this workload.

I investigated a failed FP16 parity check after changing batch shape altered greedy token choices. The mismatch reproduced with exact cache collation and splitting at the affected steps. Near-tied FP16 scores pointed to numerical sensitivity. I ran both engines in native FP32 for the published comparison. See [benchmark-method.md](docs/benchmark-method.md#why-the-comparison-ran-in-fp32) for the FP16 parity notes.

[Benchmark command](docs/phase3-colab.md#cell-6--final-benchmark-and-validation) · [Raw GPU results](benchmarks/results/gpu_final_comparison.json) · [Benchmark limitations](#benchmark-limitations) · [One-cell Colab setup](docs/phase3-colab-one-cell.md) · [Full method](docs/benchmark-method.md)

### Where the time goes

Profiling `CachedContinuousBatcher` on CPU (`distilgpt2`, 4 concurrent requests, 64 new tokens each, 3,449.7 ms decode wall time; see [profile_cpu.json](benchmarks/results/profile_cpu.json) and [scripts/profile_decode.py](scripts/profile_decode.py)) splits decode time across four phases. This is one run on a laptop CPU, so treat the shares as approximate:

| Decode phase | Wall time (ms) | Share of decode time |
| --- | ---: | ---: |
| Model forward | 2,595.28 | 75.23% |
| Cache collation (`collate_caches`) | 382.23 | 11.08% |
| Cache split (`split_cache`) | 365.12 | 10.58% |
| Sampling and scheduler overhead | 107.08 | 3.10% |

Copying and slicing K/V tensors into padded batch caches took 21.66% of CPU decode time in this run. vLLM's paged attention avoids that per-step copy. I have not profiled the T4 run, so this does not measure how much of the GPU gap comes from copying.

### Benchmark limitations

Unmodified vLLM 0.17.1 used Triton attention in eager mode with prefix caching, CUDA graphs, and compilation disabled. These settings limit what the comparison says about a tuned vLLM deployment. The engines used different Transformers versions, and vLLM received pretokenized prompt IDs while this runtime tokenized HTTP text. One small model, GPU, and workload give exploratory tail measurements. See [docs/benchmark-method.md](docs/benchmark-method.md#workload-and-timing-definitions) for timing and memory definitions.

The [CPU cache-length sweep](benchmarks/results/cache_length_sweep_cpu.json) and [CPU cached continuous-batching comparison](benchmarks/results/cached_continuous_batching_cpu.json) used separate workloads. The public profiler runs on CPU.

## Limits

- Cache collation copies K/V on each decode step. The runtime has no physical PagedAttention, custom CUDA kernels, tensor parallelism, a multi-GPU executor, or memory-aware eviction.
- The public demo has instance-local state, with no authentication or coordination across workers.
- In the CPU experiments, INT8 cut estimated weight size but changed the generated text. The tested speculative draft accepted zero proposals and made generation slower. Both results are in the [postmortem](docs/postmortem.md#what-did-not-improve-or-traded-away-something).

## Tests

[GitHub Actions](https://github.com/amxson/llm-inference-runtime/actions/workflows/runtime-tests.yml) runs the Python and frontend suites.

<details>
<summary>Local verification commands</summary>

```bash
python -m pytest -q
python -m compileall -q src benchmarks scripts tests
cd frontend
npm test
npm run typecheck
npm run audit:design
npm run build
```

</details>

## More detail

[Architecture](docs/architecture.md) · [Postmortem](docs/postmortem.md) · [GPU benchmark method](docs/benchmark-method.md) · [CPU methodology](docs/finalization.md)

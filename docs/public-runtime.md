# Public runtime deployment

## Routing and configuration

Canonical frontend: <https://llm.amarasfaw.com>.

Production API base: <https://llm.amarasfaw.com/api>.

Health: <https://llm.amarasfaw.com/api/health>.

The Vercel deployment serves `api/index.py` as a Python serverless function alongside the static Vite assets, with `/api/*` routed before the SPA fallback.

Vercel production variables:

```text
VITE_API_BASE_URL=https://llm.amarasfaw.com/api
LLM_RUNTIME_CORS_ORIGINS=https://llm.amarasfaw.com
VERCEL_SUPPORT_LARGE_FUNCTIONS=1
```

Preview deployments use `/api` as their same-origin base. CORS is configured as an exact allowlist, not authentication; untrusted-origin preflights do not receive an `Access-Control-Allow-Origin` header.

## Actual compute, not a proxy

`api/index.py` uses `load_model_and_tokenizer` and `create_app` directly. It loads `distilgpt2` FP32 weights on CPU and runs the cached continuous greedy engine by default (no provider API, fake stream, or `model.generate()`). `/api/health` and `/api/runtime/snapshot` report the active engine; `LLM_RUNTIME_ENGINE=continuous_uncached_greedy` selects the uncached reference path.

The public function uses one CPU thread and one active request row per instance to fit within hobby-plan memory and duration limits (300 s max duration). Model weights download into `/tmp/llm-runtime-hf` on cold start.

Each function instance owns its own worker and trace history; autoscaling does not share state across replicas. Replay and the benchmark views run purely from static JSON without waking the API. The API is public with no authentication, so use non-sensitive prompts only.

## Validation

Unit and HTTP contract tests verify the deployment prefix, `/health` and `/runtime/snapshot` schemas, SSE event ordering, and CORS rules. For a live smoke check against a deployed instance:

```bash
python scripts/check_public_runtime.py \
  --base-url https://llm.amarasfaw.com/api \
  --origin https://llm.amarasfaw.com \
  --output /tmp/public-runtime.json
```

The smoke script verifies JSON health, the expected engine/cache configuration, allowed-origin preflight, untrusted-origin rejection, eight contiguous token events, a single `done` event, zero error events, and matching token IDs.

Platform references: [Vercel Python runtime and streaming](https://vercel.com/docs/functions/runtimes/python), [large Python functions](https://vercel.com/changelog/vercel-functions-can-now-be-up-to-5-gb-in-package-size).

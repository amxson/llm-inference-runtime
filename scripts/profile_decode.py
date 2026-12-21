"""Profile where CPU wall time goes in CachedContinuousBatcher (c=4, 64 tokens)."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time

import torch
import transformers

import llm_runtime.cached_continuous_batcher as ccb_module
from llm_runtime.cached_continuous_batcher import CachedContinuousBatcher
from llm_runtime.model_loader import DEFAULT_MODEL_NAME, load_model_and_tokenizer
from llm_runtime.request import RequestState

DEFAULT_PROMPTS = [
    "The capital of France is",
    "An operating system manages memory and",
    "When sunlight passes through a glass prism, the colors",
    "The purpose of a scientific experiment is to test a hypothesis by",
]


def _phase_summary(total_ms: float, timings: dict[str, float]) -> dict[str, dict[str, float]]:
    accounted = timings["model_forward_ms"] + timings["cache_collation_ms"] + timings["cache_split_ms"]
    sampling_and_overhead = max(0.0, total_ms - accounted)
    phases = {
        "model_forward": timings["model_forward_ms"],
        "cache_collation": timings["cache_collation_ms"],
        "cache_split": timings["cache_split_ms"],
        "sampling_and_overhead": sampling_and_overhead,
    }
    return {
        name: {
            "ms": round(ms, 3),
            "share_pct": round((ms / total_ms) * 100.0, 2) if total_ms > 0 else 0.0,
        }
        for name, ms in phases.items()
    }


def profile_cached_decode(
    model,
    tokenizer,
    prompts: list[str] = DEFAULT_PROMPTS,
    max_new_tokens: int = 64,
    warmup_tokens: int = 8,
) -> dict:
    """Run CachedContinuousBatcher and measure phase wall times via perf_counter."""
    if warmup_tokens > 0:
        warmup_engine = CachedContinuousBatcher(model, tokenizer, max_active=len(prompts))
        for index, prompt in enumerate(prompts):
            warmup_engine.add_request(RequestState(prompt, warmup_tokens, f"w{index + 1}"))
        warmup_engine.run_until_complete()

    engine = CachedContinuousBatcher(model, tokenizer, max_active=len(prompts))
    for index, prompt in enumerate(prompts):
        engine.add_request(RequestState(prompt, max_new_tokens, f"r{index + 1}"))

    current_bucket = "prefill"
    timings = {
        "prefill": {"model_forward_ms": 0.0, "cache_collation_ms": 0.0, "cache_split_ms": 0.0},
        "decode": {"model_forward_ms": 0.0, "cache_collation_ms": 0.0, "cache_split_ms": 0.0},
    }
    wall_by_bucket = {"prefill": 0.0, "decode": 0.0}
    step_counts = {"prefill": 0, "decode": 0}

    orig_collate = ccb_module.collate_caches
    orig_split = ccb_module.split_cache
    orig_model_call = model.forward

    def timed_collate(*args, **kwargs):
        t0 = time.perf_counter()
        result = orig_collate(*args, **kwargs)
        timings[current_bucket]["cache_collation_ms"] += (time.perf_counter() - t0) * 1000.0
        return result

    def timed_split(*args, **kwargs):
        t0 = time.perf_counter()
        result = orig_split(*args, **kwargs)
        timings[current_bucket]["cache_split_ms"] += (time.perf_counter() - t0) * 1000.0
        return result

    def timed_forward(*args, **kwargs):
        t0 = time.perf_counter()
        result = orig_model_call(*args, **kwargs)
        timings[current_bucket]["model_forward_ms"] += (time.perf_counter() - t0) * 1000.0
        return result

    ccb_module.collate_caches = timed_collate
    ccb_module.split_cache = timed_split
    model.forward = timed_forward
    try:
        while engine.has_work:
            has_prefill = any(
                s.status.value in ("waiting", "prefill") for s in list(engine.waiting) + list(engine.active)
            )
            current_bucket = "prefill" if has_prefill else "decode"
            t0 = time.perf_counter()
            frame = engine.step()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if frame is not None:
                wall_by_bucket[current_bucket] += elapsed_ms
                step_counts[current_bucket] += 1
    finally:
        ccb_module.collate_caches = orig_collate
        ccb_module.split_cache = orig_split
        model.forward = orig_model_call

    total_generated = sum(s.generated_token_count for s in engine.requests.values())
    total_wall_ms = wall_by_bucket["prefill"] + wall_by_bucket["decode"]
    combined_timings = {
        key: timings["prefill"][key] + timings["decode"][key]
        for key in ("model_forward_ms", "cache_collation_ms", "cache_split_ms")
    }

    return {
        "benchmark": "cpu_decode_phase_profile",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "torch_num_threads": torch.get_num_threads(),
        },
        "config": {
            "model": getattr(model.config, "_name_or_path", DEFAULT_MODEL_NAME),
            "device": str(next(model.parameters()).device),
            "concurrency": len(prompts),
            "max_new_tokens": max_new_tokens,
            "warmup_tokens": warmup_tokens,
            "prompts": prompts,
        },
        "counts": {
            "prefill_steps": step_counts["prefill"],
            "decode_steps": step_counts["decode"],
            "total_model_forwards": engine.model_forward_count,
            "total_generated_tokens": total_generated,
        },
        "timing_ms": {
            "total_wall_ms": round(total_wall_ms, 3),
            "prefill_wall_ms": round(wall_by_bucket["prefill"], 3),
            "decode_wall_ms": round(wall_by_bucket["decode"], 3),
        },
        "decode_phases": _phase_summary(wall_by_bucket["decode"], timings["decode"]),
        "all_steps_phases": _phase_summary(total_wall_ms, combined_timings),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--warmup-tokens", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/profile_cpu.json"))
    args = parser.parse_args()

    model, tokenizer = load_model_and_tokenizer(args.model, device="cpu")
    result = profile_cached_decode(
        model,
        tokenizer,
        prompts=DEFAULT_PROMPTS,
        max_new_tokens=args.max_new_tokens,
        warmup_tokens=args.warmup_tokens,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(
        f"Profiled {result['config']['model']} on CPU (c={result['config']['concurrency']}, "
        f"{result['config']['max_new_tokens']} tokens/req, {result['counts']['total_generated_tokens']} total tokens)"
    )
    print(
        f"Total wall: {result['timing_ms']['total_wall_ms']:.1f} ms "
        f"(prefill: {result['timing_ms']['prefill_wall_ms']:.1f} ms, "
        f"decode: {result['timing_ms']['decode_wall_ms']:.1f} ms)"
    )
    print("\nDecode phase breakdown:")
    for phase, stats in result["decode_phases"].items():
        print(f"  {phase:24s} {stats['ms']:8.2f} ms ({stats['share_pct']:5.2f}%)")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()

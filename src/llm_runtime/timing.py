"""Wall-clock timing helpers shared by decoding paths and benchmark runners."""

import statistics
from typing import Any

import torch


def synchronize_device(device: torch.device) -> None:
    """Wait for CUDA work before reading a wall-clock timing boundary."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def calculate_timing_metrics(
    request_start: float, token_timestamps: list[float]
) -> dict[str, Any]:
    """Derive milliseconds and single-request throughput from selection timestamps."""
    if not token_timestamps:
        return {
            "total_latency_ms": 0.0,
            "ttft_ms": None,
            "inter_token_latencies_ms": [],
            "mean_itl_ms": None,
            "generated_tokens_per_second": 0.0,
            "token_availability_ms": [],
        }

    elapsed = token_timestamps[-1] - request_start
    itls = [
        (current - previous) * 1000
        for previous, current in zip(token_timestamps, token_timestamps[1:])
    ]
    return {
        "total_latency_ms": elapsed * 1000,
        "ttft_ms": (token_timestamps[0] - request_start) * 1000,
        "inter_token_latencies_ms": itls,
        "mean_itl_ms": statistics.mean(itls) if itls else None,
        "generated_tokens_per_second": len(token_timestamps) / elapsed if elapsed > 0 else 0.0,
        "token_availability_ms": [(stamp - request_start) * 1000 for stamp in token_timestamps],
    }

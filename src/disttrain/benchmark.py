"""Synchronized single GPU throughput benchmark."""
import csv
import json
import time

import torch

from .trainer import train_step


BENCHMARK_FIELDS = (
    "step", "loss", "lr", "step_wall_ms", "dataloader_wait_ms", "h2d_gpu_ms",
    "forward_gpu_ms", "backward_gpu_ms", "optimizer_gpu_ms", "input_tokens",
    "valid_tokens", "supervised_tokens", "valid_tokens_per_s",
    "supervised_tokens_per_s", "padding_ratio", "peak_alloc_gib", "peak_reserved_gib",
)


def signal_benchmark(model, optimizer, scheduler, dataloader, output_dir, device,
                     *, warmup_steps=5, bench_steps=50):
    if device.type != "cuda":
        raise ValueError("Benchmark requires CUDA")
    if warmup_steps < 0 or bench_steps < 1 or not len(dataloader):
        raise ValueError("Invalid benchmark steps or empty dataloader")
    output_dir.mkdir(parents=True, exist_ok=True)
    model.train()
    iterator = iter(dataloader)

    def next_batch():
        nonlocal iterator
        try:
            return next(iterator)
        except StopIteration:
            iterator = iter(dataloader)
            return next(iterator)

    for _ in range(warmup_steps):
        train_step(model, optimizer, scheduler, next_batch(), device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    rows = []
    with (output_dir / "steps.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=BENCHMARK_FIELDS)
        writer.writeheader()
        for step in range(bench_steps):
            started = time.perf_counter()
            batch = next_batch()
            wait_ms = (time.perf_counter() - started) * 1000

            #模型运行
            result = train_step(model, optimizer, scheduler, batch, device, timing=True)
            #只在最后同步一次
            torch.cuda.synchronize(device)
            wall_s = time.perf_counter() - started
            e = result.events
            row = {
                "step": step, "loss": result.loss.item(), "lr": result.lr,
                "step_wall_ms": wall_s * 1000, "dataloader_wait_ms": wait_ms,
                "h2d_gpu_ms": e["start"].elapsed_time(e["h2d"]),
                "forward_gpu_ms": e["forward_start"].elapsed_time(e["forward"]),
                "backward_gpu_ms": e["forward"].elapsed_time(e["backward"]),
                "optimizer_gpu_ms": e["backward"].elapsed_time(e["optimizer"]),
                "input_tokens": result.input_tokens, "valid_tokens": result.valid_tokens,
                "supervised_tokens": result.supervised_tokens,
                "valid_tokens_per_s": result.valid_tokens / wall_s,
                "supervised_tokens_per_s": result.supervised_tokens / wall_s,
                "padding_ratio": 1 - result.valid_tokens / result.input_tokens,
                "peak_alloc_gib": torch.cuda.max_memory_allocated(device) / 1024 ** 3,
                "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024 ** 3,
            }
            writer.writerow(row)
            rows.append(row)
    summary = {
        "warmup_steps": warmup_steps, "measured_steps": bench_steps,
        "mean_step_wall_ms": sum(r["step_wall_ms"] for r in rows) / bench_steps,
        "valid_tokens_per_s": sum(r["valid_tokens"] for r in rows) /
        (sum(r["step_wall_ms"] for r in rows) / 1000),
        "peak_alloc_gib": max(r["peak_alloc_gib"] for r in rows),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

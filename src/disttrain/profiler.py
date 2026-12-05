"""PyTorch profiler driver using the production training step."""
from torch.profiler import ProfilerActivity, profile, record_function, schedule

from .trainer import train_step


def my_profiler(model, optimizer, scheduler, dataloader, output_dir, device,
                *, wait_steps=1, warmup_steps=2, active_steps=5, step_fn=train_step):
    if min(wait_steps, warmup_steps) < 0 or active_steps < 1 or not len(dataloader):
        raise ValueError("Invalid profiler schedule or empty dataloader")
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

    def export(prof):
        prof.export_chrome_trace(str(output_dir / "trace.json"))
        averages = prof.key_averages()
        (output_dir / "cpu_ops.txt").write_text(
            averages.table(sort_by="cpu_time_total", row_limit=30), encoding="utf-8")
        if device.type == "cuda":
            (output_dir / "gpu_ops.txt").write_text(
                averages.table(sort_by="device_time_total", row_limit=30), encoding="utf-8")

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    total = wait_steps + warmup_steps + active_steps
    with profile(activities=activities,
                 schedule=schedule(wait=wait_steps, warmup=warmup_steps,
                                   active=active_steps, repeat=1),
                 on_trace_ready=export, record_shapes=False, profile_memory=True) as prof:
        for _ in range(total):
            with record_function("train/dataloader"):
                batch = next_batch()
            step_fn(model, optimizer, scheduler, batch, device, profiling=True)
            prof.step()

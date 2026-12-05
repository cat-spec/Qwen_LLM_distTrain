"""The single training step used by training and diagnostics."""
from contextlib import nullcontext
from dataclasses import dataclass
import time
import logging
import torch
from torch.profiler import record_function

from .checkpoint import save_model


@dataclass
class StepResult:
    loss: torch.Tensor
    input_tokens: int
    valid_tokens: int
    supervised_tokens: int
    lr: float
    events: dict | None = None


def train_step(model, optimizer, scheduler, batch, device, *, timing=False, profiling=False):
    """Update parameters once. Timing adds CUDA events but never synchronizes here."""
    if timing and device.type != "cuda":
        raise ValueError("CUDA event timing requires a CUDA device")
    input_tokens = batch["input_ids"].numel()
    valid_tokens = int(batch["attention_ids"].sum())
    supervised_tokens = int((batch["label_ids"][:, 1:] != -100).sum())
    events = {}

    def mark(name):
        if timing:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            events[name] = event

    def section(name):
        return record_function(name) if profiling else nullcontext()

    mark("start")
    with section("train/h2d"):
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
    mark("h2d")
    optimizer.zero_grad(set_to_none=True)
    lr = optimizer.param_groups[0]["lr"]
    mark("forward_start")
    with section("train/forward"):
        loss = model(input_ids=batch["input_ids"], attention_mask=batch["attention_ids"],
                     labels=batch["label_ids"]).loss
    mark("forward")
    with section("train/backward"):
        loss.backward()
    mark("backward")
    with section("train/optimizer"):
        optimizer.step()
    mark("optimizer")
    with section("train/scheduler"):
        scheduler.step()
    return StepResult(loss.detach(), input_tokens, valid_tokens, supervised_tokens, lr, events or None)


def signal_train(args, model, optimizer, scheduler, dataloader, writer, checkpoint_dir, device,
                 resume_epoch=0, metrics_file=None,rank=None):
    """Train full epochs; latest.pt always denotes a completed epoch."""
    model.train()
    logger=logging.getLogger(__name__)
    global_step = resume_epoch * len(dataloader)
    print('模型训练开始')
    for epoch in range(resume_epoch, args.epochs):
        # Reseeding the sampler at epoch boundaries makes resume order reproducible.
        if hasattr(dataloader.sampler, "generator"):
            dataloader.sampler.generator.manual_seed(args.seed + epoch)
        epoch_loss_sum = 0.0
        epoch_supervised_tokens = 0
        epoch_start = time.perf_counter()
        for batch in dataloader:
            started = time.perf_counter()
            result = train_step(model, optimizer, scheduler, batch, device)
            loss = float(result.loss.item())
            elapsed = time.perf_counter() - started
            epoch_loss_sum += loss * result.supervised_tokens
            epoch_supervised_tokens += result.supervised_tokens
            global_step += 1
            if writer is not None and global_step % getattr(args, "every_csv", 1) == 0:
                writer.writerow(dict(epoch=epoch, global_step=global_step, loss=loss,
                                     lr=result.lr, step_wall_ms=elapsed * 1000,
                                     input_tokens=result.input_tokens, valid_tokens=result.valid_tokens,
                                     supervised_tokens=result.supervised_tokens,
                                     valid_tokens_per_s=result.valid_tokens / elapsed))
        if epoch % getattr(args, "every_epoch", 1) == 0:
            print(f"epoch={epoch} token_weighted_loss="
                  f"{epoch_loss_sum / max(epoch_supervised_tokens, 1):.5f} "
                  f"wall_s={time.perf_counter() - epoch_start:.2f}")
            logger.info(f"epoch={epoch} token_weighted_loss="
                  f"{epoch_loss_sum / max(epoch_supervised_tokens, 1):.5f} "
                  f"wall_s={time.perf_counter() - epoch_start:.2f}")
        if metrics_file is not None:
            metrics_file.flush()
        if rank == 0 or not torch.distributed.is_initialized():
            save_model(model, optimizer, scheduler, checkpoint_dir / "latest.pt", epoch)

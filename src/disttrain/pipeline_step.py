"""One optimizer update for the 2 x 2 x 2 Qwen3 mesh."""
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.pipelining import ScheduleGPipe
from torch.profiler import record_function

from .trainer import StepResult


def causal_loss_sum(logits, labels):
    return F.cross_entropy(logits[:, :-1].flatten(0, 1).float(),
                           labels[:, 1:].reshape(-1), ignore_index=-100, reduction="sum")


class PipelineStep:
    def __init__(self, stage, dp, pp, tp, microbatches):
        self.dp, self.pp, self.tp = dp, pp, tp
        self.schedule = ScheduleGPipe(stage, microbatches, loss_fn=self.loss_fn,
                                      scale_grads=False)

    def loss_fn(self, logits, labels):
        return causal_loss_sum(logits, labels) * self.loss_scale

    def __call__(self, model, optimizer, scheduler, batch, device, *, profiling=False):
        def section(name):
            return record_function(name) if profiling else nullcontext()

        labels = batch["label_ids"]
        counts = torch.tensor([labels.numel(), int(batch["attention_ids"].sum()),
                               int((labels[:, 1:] != -100).sum())], device=device)
        dist.all_reduce(counts, group=self.dp.get_group())
        input_tokens, valid, supervised = counts.tolist()
        if not supervised:
            raise ValueError("Batch contains no supervised next-token targets")
        self.loss_scale = self.dp.size() / supervised
        optimizer.zero_grad(set_to_none=True)
        lr = optimizer.param_groups[0]["lr"]
        losses = []
        with section("train/pipeline"):
            if model.is_first:
                self.schedule.step(batch["input_ids"].to(device, non_blocking=True),
                                   return_outputs=False)
            else:
                self.schedule.step(target=labels.to(device, non_blocking=True),
                                   losses=losses, return_outputs=False)
        # TP partitions heads. Each replicated Q/K norm weight saw only local heads.
        with section("train/shared_gradients"):
            for layer in model.layers.values():
                for norm in (layer.self_attn.q_norm, layer.self_attn.k_norm):
                    dist.all_reduce(norm.weight.grad.to_local(), group=self.tp.get_group())
            if model.tied:
                weight = model.embed.weight if model.is_first else model.lm_head.weight
                dist.all_reduce(weight.grad.to_local(), group=self.pp.get_group())
        with section("train/optimizer"):
            optimizer.step()
            scheduler.step()

        loss = torch.zeros((), device=device)
        if model.is_last:
            loss = torch.stack(losses).detach().sum() / self.dp.size()
            dist.all_reduce(loss, group=self.dp.get_group())
        dist.broadcast(loss, group=self.pp.get_group(), group_src=self.pp.size() - 1)
        return StepResult(loss, input_tokens, valid, supervised, lr)

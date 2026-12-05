"""Qwen3 GPipe + FSDP2 + tensor parallel training on eight NCCL ranks."""
import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from datasets import load_dataset
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from src.disttrain import CollatorFn, Mydataset, init_dp_tp, init_model, my_profiler, pp_stage
from src.disttrain.args import parse_args
from src.disttrain.init_mesh import training_mesh
from src.disttrain.pipeline_step import PipelineStep


def benchmark(step, model, optimizer, scheduler, loader, device, directory, args):
    def batches():
        while True:
            yield from loader
    iterator = batches()
    for _ in range(args.warmup_steps):
        step(model, optimizer, scheduler, next(iterator), device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    rows = []
    for index in range(args.benchmark_steps):
        dist.barrier(device_ids=[device.index])
        start = time.perf_counter()
        result = step(model, optimizer, scheduler, next(iterator), device)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        maxima = torch.tensor([elapsed, torch.cuda.max_memory_allocated(device) / 2**30],
                              device=device, dtype=torch.float64)
        dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
        seconds, peak = maxima.tolist()
        rows.append(dict(step=index, wall_s=seconds, loss=result.loss.item(),
                         valid_tokens=result.valid_tokens, supervised_tokens=result.supervised_tokens,
                         valid_tokens_per_s=result.valid_tokens / seconds,
                         supervised_tokens_per_s=result.supervised_tokens / seconds,
                         max_rank_peak_alloc_gib=peak))
    if dist.get_rank() == 0:
        with (directory / "steps.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        total_time = sum(row["wall_s"] for row in rows)
        print(f'valid_tokens/s={sum(row["valid_tokens"] for row in rows) / total_time:.2f}')


def train(step, model, optimizer, scheduler, loader, device, directory, args, mesh):
    # DCP requires a common model key space within each checkpoint group.
    group = mesh["dp", "tp"]._flatten().get_group()
    stage_dir = directory / f"stage{mesh['pp'].get_local_rank()}"
    latest = directory / "latest.json"
    start_epoch = 0
    if args.resume:
        meta = json.loads(latest.read_text(encoding="utf-8"))
        fixed = ("model_path", "data_path", "samples", "batch_size", "max_length",
                 "min_prompt_length", "lr", "precision", "seed", "epochs")
        if any(meta["args"][key] != getattr(args, key) for key in fixed):
            raise ValueError("Training configuration differs from checkpoint")
        start_epoch = meta["epoch"] + 1
        optimizer.zero_grad(set_to_none=True)
        weights, opt = get_state_dict(model, optimizer)
        state = {"model": weights, "optimizer": opt}
        dcp.load(state, checkpoint_id=stage_dir / str(meta["epoch"]), process_group=group)
        set_state_dict(model, optimizer, model_state_dict=weights, optim_state_dict=opt)
        scheduler.load_state_dict(meta["scheduler"])
    for epoch in range(start_epoch, args.epochs):
        loader.sampler.set_epoch(epoch)
        loss_sum, token_count = 0.0, 0
        for batch in loader:
            result = step(model, optimizer, scheduler, batch, device)
            loss_sum += result.loss.item() * result.supervised_tokens
            token_count += result.supervised_tokens
        weights, opt = get_state_dict(model, optimizer)
        dcp.save({"model": weights, "optimizer": opt}, checkpoint_id=stage_dir / str(epoch),
                 process_group=group)
        dist.barrier()
        if dist.get_rank() == 0:
            tmp = latest.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(epoch=epoch, scheduler=scheduler.state_dict(),
                                           args=vars(args))), encoding="utf-8")
            tmp.replace(latest)
            print(f"epoch={epoch} token_weighted_loss={loss_sum / token_count:.6f}")


def run(args, device):
    mesh = training_mesh()
    dp, pp, tp = mesh["dp"], mesh["pp"], mesh["tp"]
    microbatches = 2
    if args.batch_size % microbatches:
        raise ValueError("batch-size per DP replica must be divisible by 2 for GPipe")
    torch.manual_seed(args.seed)
    name = [args.run_name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")]
    dist.broadcast_object_list(name, src=0, device=device)
    if Path(name[0]).name != name[0] or name[0] in (".", ".."):
        raise ValueError("run-name must be a directory name")
    directory = Path(args.output_dir) / "3d/v0" / args.mode / name[0]
    if not args.resume:
        if dist.get_rank() == 0:
            directory.mkdir(exist_ok=False, parents=True)
        dist.barrier()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    #全量模型到gpu上
    full_model = init_model(args.model_path, args)
    #划分不同流水线类
    stage = pp_stage(full_model, full_model.config, pp, pp.get_local_rank())
    del full_model
    model, stage_runtime = init_dp_tp(stage.to(device), dp, tp, pp, device)
    model.train()
    raw = load_dataset("json", data_files=args.data_path, split="train")
    dataset = Mydataset(tokenizer, min(args.samples, len(raw)), raw, args.max_length,
                        args.min_prompt_length)
    sampler = DistributedSampler(dataset, num_replicas=dp.size(), rank=dp.get_local_rank(),
                                 shuffle=args.mode == "train", seed=args.seed, drop_last=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, drop_last=True,
                        collate_fn=CollatorFn(tokenizer.pad_token_id, fixed_length=args.max_length),
                        num_workers=args.num_workers, pin_memory=True)
    if not len(loader):
        raise ValueError("Need at least dp_size * batch_size samples for a pipeline step")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, foreach=False)
    total = args.epochs * len(loader)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.03 * total), total)
    step = PipelineStep(stage_runtime, dp, pp, tp, microbatches)
    if args.mode == "train":
        train(step, model, optimizer, scheduler, loader, device, directory, args, mesh)
    elif args.mode == "benchmark":
        benchmark(step, model, optimizer, scheduler, loader, device, directory, args)
    else:
        my_profiler(model, optimizer, scheduler, loader, directory / f"rank{dist.get_rank()}",
                    device, wait_steps=args.profile_wait, warmup_steps=args.profile_warmup,
                    active_steps=args.profile_active, step_fn=step)


def main():
    args = parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

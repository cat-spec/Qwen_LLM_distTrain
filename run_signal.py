"""Entry point for one training, benchmark, or profiling run."""
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import sys

import torch
from torch.utils.data import DataLoader, RandomSampler
from transformers import AutoConfig, AutoTokenizer, get_cosine_schedule_with_warmup
from datasets import load_dataset

from src.disttrain import (CollatorFn, Myconfig, Mydataset, init_model, my_profiler,
                           signal_benchmark, signal_train)
from src.disttrain.args import parse_args
from src.disttrain.metrics import metrics


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        torch.cuda.set_device(device)
    elif args.mode == "benchmark":
        raise ValueError("Benchmark requires CUDA")
    if args.precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This CUDA device does not support bf16")

    run_name = args.run_name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_name):
        raise ValueError("run-name may contain only letters, numbers, underscore, dot and dash")
    run_dir = Path(args.output_dir) / args.mode / run_name
    if args.resume:
        if not (run_dir / "checkpoints" / "latest.pt").is_file():
            raise FileNotFoundError(f"No latest checkpoint in {run_dir}")
        saved_args = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["arguments"]
        fixed = ("model_path", "data_path", "samples", "max_length", "min_prompt_length",
                 "lr", "batch_size", "epochs", "seed", "device", "precision")
        changed = [key for key in fixed if saved_args[key] != getattr(args, key)]
        if changed:
            raise ValueError(f"Resume configuration changed: {', '.join(changed)}")
    elif run_dir.exists():
        raise FileExistsError(f"Run already exists: {run_dir}")
    #路径初始化
    run_dir.mkdir(parents=True, exist_ok=True)
    log_dir = run_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(filename=log_dir / "run.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", force=True)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model_config = AutoConfig.from_pretrained(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = init_model(args.model_path, args, device)
    raw_data = load_dataset("json", data_files=args.data_path, split="train")
    raw_data = raw_data.select(range(min(args.samples, len(raw_data))))
    if not raw_data:
        raise ValueError("Dataset is empty")
    dataset = Mydataset(tokenizer, len(raw_data), raw_data, args.max_length,
                        args.min_prompt_length)
    loader_options = dict(dataset=dataset, batch_size=args.batch_size,
                          collate_fn=CollatorFn(tokenizer.pad_token_id),
                          num_workers=args.num_workers, pin_memory=device.type == "cuda",
                          shuffle=False)
    if args.mode == "train":
        loader_options["sampler"] = RandomSampler(
            dataset, generator=torch.Generator().manual_seed(args.seed))
    if args.num_workers:
        loader_options.update(prefetch_factor=2, persistent_workers=True)
    dataloader = DataLoader(**loader_options)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  fused=device.type == "cuda")
    total_steps = len(dataloader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.03 * total_steps),
        num_training_steps=total_steps)

    config_values = asdict(Myconfig())
    config_values.update({key: value for key, value in model_config.to_dict().items()
                          if key in config_values})
    config_values.update(max_length=args.max_length,
                         min_prompt_length=args.min_prompt_length)
    metadata = {
        "arguments": vars(args), "model_config": asdict(Myconfig(**config_values)),
        "torch_version": torch.__version__, "python_version": sys.version,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    if not args.resume:
        (run_dir / "run.json").write_text(json.dumps(metadata, indent=2, default=str),
                                          encoding="utf-8")
    logging.info("mode=%s samples=%d steps_per_epoch=%d", args.mode, len(dataset), len(dataloader))

    if args.mode == "train":
        checkpoint_dir = run_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        resume_epoch = 0
        if args.resume:
            checkpoint = torch.load(checkpoint_dir / "latest.pt", map_location=device,
                                    weights_only=False)
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            resume_epoch = checkpoint["epoch"] + 1
            if "cpu_rng_state" in checkpoint:
                torch.set_rng_state(checkpoint["cpu_rng_state"].cpu())
            if device.type == "cuda" and "cuda_rng_states" in checkpoint:
                torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        writer, file = metrics(run_dir / "metrics" / "train_steps.csv", append=args.resume)
        try:
            signal_train(args, model, optimizer, scheduler, dataloader, writer,
                         checkpoint_dir, device, resume_epoch, file)
        finally:
            file.close()
    elif args.mode == "benchmark":
        summary = signal_benchmark(model, optimizer, scheduler, dataloader,
                                   run_dir / "metrics", device,
                                   warmup_steps=args.warmup_steps,
                                   bench_steps=args.benchmark_steps)
        print(summary)
    else:
        my_profiler(model, optimizer, scheduler, dataloader, run_dir / "traces", device,
                    wait_steps=args.profile_wait, warmup_steps=args.profile_warmup,
                    active_steps=args.profile_active)
        print(f"Profiler results: {run_dir / 'traces'}")

if __name__ == "__main__":
    main()

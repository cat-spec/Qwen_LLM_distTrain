import os
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import sys

import torch
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoConfig, AutoTokenizer, get_cosine_schedule_with_warmup
from datasets import load_dataset
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP,ShardingStrategy
import torch.distributed as dist

from src.disttrain import (CollatorFn, Myconfig, Mydataset, init_dpmodel, my_profiler,
                           signal_benchmark,init_logger, signal_train)
from src.disttrain.args import parse_args
from src.disttrain.metrics import metrics

def main():
    args=parse_args()

    #初始化路径
    #output/dp/v0
    output=Path(args.output_dir)
    #三种模式输出
    checkpoint=output/'checkpoint'
    profiler=output/'profile'
    benchmark=output/'benchmark'
    checkpoint.mkdir(exist_ok=True,parents=True)
    profiler.mkdir(exist_ok=True,parents=True)
    benchmark.mkdir(exist_ok=True,parents=True)

    #初始化通信
    dist.init_process_group(backend="nccl", init_method="env://")
    world_size=dist.get_world_size()
    if world_size <2:
        raise ValueError('此实验需要两种及以上卡')
    rank=dist.get_rank()
    local_rank=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    device=torch.device(f"cuda:{local_rank}")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    #日志初始化
    logger=init_logger(output,rank)

    # 模型初始化
    model_path = Path(args.model_path)
    data_path = Path(args.data_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model_config = AutoConfig.from_pretrained(model_path)
    model = init_dpmodel(model_path, args,device)
    model=FSDP(model,sharding_strategy=ShardingStrategy.SHARD_GRAD_OP,device_id=device)

    #数据初始化
    dataset=load_dataset('json',data_files=str(data_path),split='train')
    dataset=dataset.select(range(args.samples))
    dataset=Mydataset(tokenizer,args.samples,dataset,max_length=args.max_length,min_prompt_length=args.min_prompt_length)
    sampler=DistributedSampler(dataset,num_replicas=world_size,rank=rank,shuffle=False)
    loader_options = dict(dataset=dataset, batch_size=args.batch_size,
                          collate_fn=CollatorFn(tokenizer.pad_token_id),
                          num_workers=args.num_workers, pin_memory=device.type == "cuda",
                          shuffle=False,sampler=sampler)
    if args.num_workers:
        loader_options.update(prefetch_factor=2, persistent_workers=True)
    dataloader=DataLoader(**loader_options)
    #检查rank0-1是否获取不一样的样本
    # logger.info(f"{next(iter(dataloader))}")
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
    #记录元信息
    metadata = {
        "arguments": vars(args), "model_config": asdict(Myconfig(**config_values)),
        "torch_version": torch.__version__, "python_version": sys.version,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    if not args.resume and rank==0:
        (output / "run.json").write_text(json.dumps(metadata, indent=2, default=str),
                                          encoding="utf-8")
    #三种模式
    if args.mode=='train':
        #考虑续训练
        resume_epoch=0
        if args.resume:
            ckp=torch.load(checkpoint/'latest.pt',map_location='cpu')
            model.load_state_dict(ckp['model'])
            optimizer.load_state_dict(ckp['optimizer'])
            scheduler.load_state_dict(ckp['scheduler'])
            resume_epoch=ckp['epoch']
        signal_train(args,model,optimizer,scheduler,dataloader,checkpoint,device,resume_epoch)
    elif args.mode=='benchmark':
        summary = signal_benchmark(model, optimizer, scheduler, dataloader,
                                   benchmark / "metrics", device,
                                   warmup_steps=args.warmup_steps,
                                   bench_steps=args.benchmark_steps)
        if rank==0:
            print(summary)
    else:
        my_profiler(model, optimizer, scheduler, dataloader, output / "traces", device,
                    wait_steps=args.profile_wait, warmup_steps=args.profile_warmup,
                    active_steps=args.profile_active)
        print(f"Profiler results: {output / 'traces'}")
    dist.destroy_process_group()
if __name__ == "__main__":
    main()

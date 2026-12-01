import torch
import torch.nn as nn
from torch.profiler import profile,ProfilerActivity,schedule,record_function
from pathlib import Path
import csv

def prof_handler(prof):
    avg=prof.key_averages(group_by_overload_name=True).table(sort_by="cuda_time_total")
    path=Path(__file__).parent/'res.txt'
    path.write_text(avg,encoding='utf-8')

model=nn.Sequential(
    nn.Linear(4, 2),
    nn.ReLU(),
    nn.Linear(2, 4),
)
data=torch.randn(2,4,device='cuda')
model.train()
model.to(torch.device('cuda'))
prof=profile(
    activities=[
        ProfilerActivity.CPU,
        ProfilerActivity.CUDA,
    ],
    schedule=schedule(
        wait=1,
        warmup=1,
        active=2,
        repeat=1,
    ),
    on_trace_ready=prof_handler,
    profile_memory=True
)
optimizer=torch.optim.Adam(model.parameters())
with prof:
    for _ in range(10):
        with record_function("forward"):
            output = model(data)
        with record_function("backward"):
            loss = (output.sum()) / 8
            loss.backward()
        optimizer.step()
        prof.step()


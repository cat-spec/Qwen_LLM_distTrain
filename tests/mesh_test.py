from src.disttrain import *
import torch.distributed as dist

dist.init_process_group(backend="nccl")
world_size = dist.get_world_size()
rank = dist.get_rank()
if world_size < 8:
    raise ValueError("WORLD_SIZE < 8")
dp_mesh,pp_mesh,tp_mesh,dp_rank,pp_rank,tp_rank=init_mesh()
if rank == 4:
    print("dp_mesh:",dp_mesh)
    print("pp_mesh:",pp_mesh)
    print("tp_mesh:",tp_mesh)
    print("dp_rank:",dp_rank)
    print("pp_rank:",pp_rank)
    print("tp_rank:",tp_rank)
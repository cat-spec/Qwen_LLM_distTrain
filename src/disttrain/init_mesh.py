from torch.distributed import get_world_size, init_device_mesh


def training_mesh():
    if get_world_size() != 8:
        raise ValueError("The (dp=2, pp=2, tp=2) mesh requires 8 processes")
    return init_device_mesh("cuda", (2, 2, 2), mesh_dim_names=("dp", "pp", "tp"))


def init_mesh():
    mesh = training_mesh()
    dp, pp, tp = mesh["dp"], mesh["pp"], mesh["tp"]
    return dp, pp, tp, dp.get_local_rank(), pp.get_local_rank(), tp.get_local_rank()

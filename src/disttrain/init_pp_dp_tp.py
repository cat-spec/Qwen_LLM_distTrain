from torch.distributed.fsdp import fully_shard
from torch.distributed.pipelining import PipelineStage
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module


def init_dp_tp(model, dp_mesh, tp_mesh, pp_mesh, device):
    config = next(iter(model.layers.values())).self_attn.config
    if any(size % tp_mesh.size() for size in (config.num_attention_heads,
                                              config.num_key_value_heads,
                                              config.intermediate_size)):
        raise ValueError("TP requires divisible Q heads, KV heads and MLP width")
    plan = {
        "self_attn.q_proj": ColwiseParallel(),
        "self_attn.k_proj": ColwiseParallel(),
        "self_attn.v_proj": ColwiseParallel(),
        "self_attn.o_proj": RowwiseParallel(),
        "mlp.gate_proj": ColwiseParallel(),
        "mlp.up_proj": ColwiseParallel(),
        "mlp.down_proj": RowwiseParallel(),
    }
    for layer in model.layers.values():
        parallelize_module(layer, device_mesh=tp_mesh, parallelize_plan=plan)
        fully_shard(layer, mesh=dp_mesh, reshard_after_forward=True)
    fully_shard(model, mesh=dp_mesh, reshard_after_forward=False)
    stage = PipelineStage(model, stage_index=pp_mesh.get_local_rank(), num_stages=pp_mesh.size(),
                          device=device, group=pp_mesh.get_group())
    return model, stage

"""Tiny Qwen3 references. Run the optional eight-process check with torchrun."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from transformers import Qwen3Config, Qwen3ForCausalLM

from src.disttrain.init_pp_dp_tp import init_dp_tp
from src.disttrain.pipeline_step import PipelineStep, causal_loss_sum
from src.disttrain.pp_model import pp_stage


class TwoStages:
    def size(self):
        return 2


def tiny_model():
    torch.manual_seed(3)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=32, num_hidden_layers=3,
        hidden_size=16, intermediate_size=32, num_attention_heads=4,
        num_key_value_heads=2, head_dim=4, tie_word_embeddings=True))


def sample_batch():
    ids = torch.tensor([[1, 2, 3, 4], [2, 1, 0, 0], [3, 3, 1, 0], [4, 1, 2, 3]])
    labels = ids.masked_fill(ids == 0, -100)
    labels[:, 0] = -100
    labels[1] = -100
    return dict(input_ids=ids, attention_ids=(ids != 0).long(), label_ids=labels)


class PipelineTest(unittest.TestCase):
    def test_stage_logits_and_token_weighted_gradients(self):
        model = tiny_model()
        batch = sample_batch()
        ids, labels = batch["input_ids"], batch["label_ids"]
        reference = model(ids, attention_mask=batch["attention_ids"], labels=labels)
        reference.loss.backward()
        reference_grad = model.lm_head.weight.grad.clone()
        model.zero_grad()
        first, last = [pp_stage(model, model.config, TwoStages(), i) for i in range(2)]
        logits = last(first(ids))
        valid = batch["attention_ids"].bool()
        torch.testing.assert_close(logits[valid], reference.logits[valid])
        count = (labels[:, 1:] != -100).sum()
        loss = sum(causal_loss_sum(out, target) for out, target in
                   zip(logits.split(1), labels.split(1))) / count
        torch.testing.assert_close(loss, reference.loss)
        loss.backward()
        torch.testing.assert_close(model.lm_head.weight.grad, reference_grad)


def distributed_check(rank=None, store=None):
    """Compare one production optimizer step against one unsharded global batch."""
    device = (torch.device("cuda", int(os.environ["LOCAL_RANK"]))
              if store is None and dist.is_nccl_available() else torch.device("cpu"))
    if device.type == "cuda":
        torch.cuda.set_device(device)
    rendezvous = {} if store is None else dict(rank=rank, world_size=8, init_method=store)
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo", **rendezvous)
    try:
        mesh = init_device_mesh(device.type, (2, 2, 2), mesh_dim_names=("dp", "pp", "tp"))
        dp, pp, tp = mesh["dp"], mesh["pp"], mesh["tp"]
        model = tiny_model().to(device)
        stage = pp_stage(model, model.config, pp, pp.get_local_rank())
        stage, runtime = init_dp_tp(stage, dp, tp, pp, device)
        ref = tiny_model().to(device)
        batch = sample_batch()
        ref_loss = ref(batch["input_ids"].to(device), attention_mask=batch["attention_ids"].to(device),
                       labels=batch["label_ids"].to(device)).loss
        ref_loss.backward()
        torch.optim.SGD(ref.parameters(), lr=0.1).step()
        optimizer = torch.optim.SGD(stage.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        local = {key: value.chunk(2)[dp.get_local_rank()] for key, value in batch.items()}
        result = PipelineStep(runtime, dp, pp, tp, 2)(stage, optimizer, scheduler, local, device)
        torch.testing.assert_close(result.loss, ref_loss)
        ref_stage = pp_stage(ref, ref.config, pp, pp.get_local_rank())
        for name, param in stage.named_parameters():
            torch.testing.assert_close(param.full_tensor(), ref_stage.get_parameter(name),
                                       msg=lambda s: f"{name}: {s}")
        if store is not None:
            from dp_pp_tp import train
            with tempfile.TemporaryDirectory() as temp:
                path = [temp]
                dist.broadcast_object_list(path, src=0)
                samples = [{key: value[i] for key, value in batch.items()} for i in range(4)]
                sampler = torch.utils.data.DistributedSampler(samples, 2, dp.get_local_rank())
                loader = torch.utils.data.DataLoader(samples, batch_size=2, sampler=sampler)
                args = SimpleNamespace(epochs=1, resume=False, model_path="tiny", data_path="tiny",
                                       samples=4, batch_size=2, max_length=4, min_prompt_length=1,
                                       lr=0.01, precision="fp32", seed=3)
                step = PipelineStep(runtime, dp, pp, tp, 2)
                optimizer = torch.optim.AdamW(stage.parameters(), lr=args.lr, foreach=False)
                scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
                train(step, stage, optimizer, scheduler, loader, device, Path(path[0]), args, mesh)
                dist.barrier()
                expected = {name: p.to_local().detach().clone() for name, p in stage.named_parameters()}
                moments = {name: optimizer.state[p]["exp_avg"].to_local().clone()
                           for name, p in stage.named_parameters()}
                with torch.no_grad():
                    for p in stage.parameters():
                        p.zero_()
                optimizer = torch.optim.AdamW(stage.parameters(), lr=args.lr, foreach=False)
                scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
                args.resume = True
                train(step, stage, optimizer, scheduler, loader, device, Path(path[0]), args, mesh)
                for name, p in stage.named_parameters():
                    torch.testing.assert_close(p.to_local(), expected[name])
                    torch.testing.assert_close(optimizer.state[p]["exp_avg"].to_local(), moments[name])
                    assert optimizer.state[p]["step"].item() == 1
                assert scheduler.last_epoch == 1
                from src.disttrain.profiler import my_profiler
                trace_dir = Path(path[0]) / f"rank{rank}"
                my_profiler(stage, optimizer, scheduler, loader, trace_dir, device, step_fn=step,
                            wait_steps=0, warmup_steps=1, active_steps=1)
                assert (trace_dir / "trace.json").is_file()
                dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if "--gloo" in sys.argv:
        with tempfile.TemporaryDirectory() as directory:
            store = (Path(directory) / "store").as_uri()
            torch.multiprocessing.spawn(distributed_check, args=(store,), nprocs=8)
    elif "WORLD_SIZE" in os.environ:
        distributed_check()
    else:
        unittest.main()

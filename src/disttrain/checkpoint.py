"""Epoch boundary checkpoint helpers."""
import os
import torch


def save_model(model, optimizer, scheduler, checkpoint_file, epoch):
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint_file.with_name(checkpoint_file.name + ".tmp")
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "cpu_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda_rng_states"] = torch.cuda.get_rng_state_all()
    torch.save(state, temporary)
    os.replace(temporary, checkpoint_file)

#多卡保存，多卡加载
def save_dp_models(model, optimizer, scheduler, checkpoint_file, epoch,rank):
    pass
def load_dp_models(model, optimizer, scheduler, checkpoint_file, epoch,rank):
    pass
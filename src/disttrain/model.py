from transformers import AutoModelForCausalLM
import torch


def init_model(model_path, args, device=None):
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype)
    return model if device is None else model.to(device)

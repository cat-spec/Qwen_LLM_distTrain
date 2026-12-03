from transformers import AutoModelForCausalLM
import torch

def init_model(model_path,args,device=None):
    if args.precision=='bf16':
        dtype=torch.bfloat16
    else:
        dtype=torch.float32
    #多卡
    if device is not None:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=dtype,device_map=device)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=dtype)
    return model

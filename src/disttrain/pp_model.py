import torch
from torch import nn


class pp_stage(nn.Module):
    """Contiguous Qwen3 full-attention blocks owned by one pipeline stage."""

    def __init__(self, model, model_config, pp_mesh, pp_rank):
        super().__init__()
        stages = pp_mesh.size()
        depth = model_config.num_hidden_layers
        if not 1 <= stages <= depth or getattr(model_config, "sliding_window", None):
            raise ValueError("Expected nonempty, full-attention Qwen3 stages")
        #多个流水线只识别开头与结尾
        self.is_first = pp_rank == 0
        self.is_last = pp_rank == stages - 1

        self.tied = model_config.tie_word_embeddings
        self.embed = model.model.embed_tokens if self.is_first else None
        self.norm = model.model.norm if self.is_last else None
        self.lm_head = model.lm_head if self.is_last else None

        self.rotary = model.model.rotary_emb
        start, end = depth * pp_rank // stages, depth * (pp_rank + 1) // stages
        self.layers = nn.ModuleDict({str(i): model.model.layers[i] for i in range(start, end)})

    def forward(self, x):
        if self.is_first:
            x = self.embed(x)
        length = x.size(1)
        positions = torch.arange(length, device=x.device).unsqueeze(0)
        rotary = self.rotary(x, positions)
        # With right padding, all pad keys are in the future of every valid query.
        mask = x.new_full((length, length), torch.finfo(x.dtype).min).triu_(1)[None, None]
        for layer in self.layers.values():
            x = layer(x, attention_mask=mask, position_ids=positions,
                      position_embeddings=rotary, use_cache=False)
            if isinstance(x, tuple):
                x = x[0]
        return self.lm_head(self.norm(x)) if self.is_last else x

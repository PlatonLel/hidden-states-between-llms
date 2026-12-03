from contextlib import contextmanager
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(root: Path, name: str, dtype: torch.dtype):
    return AutoModelForCausalLM.from_pretrained(
        root / "models" / name,
        torch_dtype=dtype,
        device_map={"": 0},
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="sdpa",
    ).eval().requires_grad_(False)


def load_tokenizer(root: Path, name: str):
    return AutoTokenizer.from_pretrained(root / "models" / name, local_files_only=True)


def load_lora(receiver, rank: int, alpha: int, checkpoint: Path | None):
    if checkpoint is not None:
        return PeftModel.from_pretrained(receiver, checkpoint).eval()
    return get_peft_model(
        receiver,
        LoraConfig(
            r=rank,
            lora_alpha=alpha,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )


class Bridge(nn.Module):
    def __init__(self, sender, receiver, layer: int, *, sender_layer: int | None = None):
        super().__init__()
        self.sender = sender
        self.receiver = receiver
        self.layer = layer
        self.sender_layer = layer if sender_layer is None else sender_layer
        self.projection = nn.Linear(
            sender.config.hidden_size,
            receiver.config.hidden_size,
            bias=False,
            device="cuda",
            dtype=torch.float32,
        )
        nn.init.zeros_(self.projection.weight)

    @torch.no_grad()
    def sender_features(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
        result = self.sender.model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            use_cache=False,
            output_hidden_states=True,
        )
        return result.hidden_states[self.sender_layer]

    @contextmanager
    def inject(self, features: torch.Tensor, mask: torch.Tensor, ratios=None):
        # Match PLatour's prefix boundary. The last prompt token is processed
        # by the receiver normally, with access to the modified prefix.
        before_last = mask.bool() & (mask.flip(dims=(1,)).cumsum(dim=1).flip(dims=(1,)) > 1)
        delta = self.projection(features.float()).masked_fill(~before_last.unsqueeze(-1), 0)
        called = False

        def inject_once(_module, args):
            nonlocal called
            if called:
                return None
            called = True
            hidden = args[0]
            prefix_width = delta.shape[1]
            if ratios is not None:
                numerator = delta.norm(dim=-1)
                denominator = hidden[:, :prefix_width].float().norm(dim=-1).clamp_min(1e-12)
                ratios.append((numerator / denominator)[before_last])
            if hidden.shape[:2] == delta.shape[:2]:
                return (hidden + delta.to(hidden.dtype), *args[1:])
            prefix = hidden[:, :prefix_width] + delta.to(hidden.dtype)
            return (torch.cat((prefix, hidden[:, prefix_width:]), dim=1), *args[1:])

        handle = self.receiver.model.layers[self.layer].register_forward_pre_hook(inject_once)
        try:
            yield
        finally:
            handle.remove()

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base_layer, r=16, alpha=16):
        super().__init__()
        self.base = base_layer
        self.r = r
        self.alpha = alpha

        self.A = nn.Parameter(torch.randn(base_layer.in_features, r) * 0.01)
        self.B = nn.Parameter(torch.zeros(r, base_layer.out_features))

        self.scaling = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A @ self.B) * self.scaling


def apply_lora_to_decoder(model, r=16):
    """
    Safely inject LoRA into Whisper decoder attention layers
    """

    # 1️⃣ Collect target modules FIRST
    lora_targets = []

    for name, module in model.decoder.named_modules():
        if isinstance(module, nn.Linear) and (
            "attn" in name or "attention" in name
        ):
            lora_targets.append((name, module))

    # 2️⃣ Replace modules SAFELY
    for name, module in lora_targets:
        parent = model.decoder
        path = name.split(".")

        for p in path[:-1]:
            parent = getattr(parent, p)

        setattr(
            parent,
            path[-1],
            LoRALinear(module, r=r)
        )

    print(f"✅ LoRA injected into {len(lora_targets)} decoder layers")

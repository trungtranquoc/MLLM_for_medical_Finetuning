from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


_PROJECTION_NAMES = frozenset(
    {"q_proj", "k_proj", "v_proj", "query", "key", "value", "qkv"}
)
_ENCODER_NAMES = {
    "vision": ("vision_model", "vision_encoder", "image_encoder", "visual"),
    "text": ("text_model", "text_encoder", "language_model", "bert"),
}


class LoRALinear(nn.Module):
    """A frozen linear layer with a trainable low-rank update."""

    def __init__(
        self,
        linear: nn.Linear,
        r: int,
        *,
        alpha: float | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if r < 1:
            raise ValueError("LoRA rank r must be at least 1.")
        if not 0 <= dropout < 1:
            raise ValueError("LoRA dropout must be in the range [0, 1).")

        self.base = linear
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scaling = (alpha if alpha is not None else r) / r
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(
            linear.weight.new_empty((r, linear.in_features))
        )
        self.lora_B = nn.Parameter(
            linear.weight.new_zeros((linear.out_features, r))
        )
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base(inputs)
        update = F.linear(F.linear(self.dropout(inputs), self.lora_A), self.lora_B)
        return base_output + update * self.scaling


def _selected_encoders(
    model: nn.Module,
    *,
    vision: bool,
    text: bool,
) -> list[tuple[str, nn.Module]]:
    if not vision and not text:
        raise ValueError("At least one of vision or text must be enabled.")

    encoders = []
    for encoder_type, enabled in (("vision", vision), ("text", text)):
        if not enabled:
            continue
        encoder = next(
            (
                getattr(model, name)
                for name in _ENCODER_NAMES[encoder_type]
                if isinstance(getattr(model, name, None), nn.Module)
            ),
            None,
        )
        if encoder is None:
            raise AttributeError(
                f"Model does not expose a supported {encoder_type} encoder "
                f"({', '.join(_ENCODER_NAMES[encoder_type])})."
            )
        encoders.append((encoder_type, encoder))
    return encoders


def _replace_projections(module: nn.Module, r: int, alpha: float | None, dropout: float) -> int:
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in _PROJECTION_NAMES:
            setattr(
                module,
                name,
                LoRALinear(child, r, alpha=alpha, dropout=dropout),
            )
            replaced += 1
        else:
            replaced += _replace_projections(child, r, alpha, dropout)
    return replaced


def apply_lora(
    model: nn.Module,
    r: int,
    *,
    vision: bool = False,
    text: bool = True,
    alpha: float | None = None,
    dropout: float = 0.0,
) -> int:
    """Inject LoRA into every Q, K, and V projection in selected encoders.

    The original model parameters are frozen. The returned count is the
    number of attention projection layers that received adapters.
    """
    if r < 1:
        raise ValueError("LoRA rank r must be at least 1.")
    encoders = _selected_encoders(model, vision=vision, text=text)
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    counts = [
        (encoder_type, _replace_projections(encoder, r, alpha, dropout))
        for encoder_type, encoder in encoders
    ]
    missing = [encoder_type for encoder_type, count in counts if count == 0]
    if missing:
        raise ValueError(
            "No Q, K, or V linear projections were found in the selected "
            f"{', '.join(missing)} encoder(s)."
        )
    replaced = sum(count for _, count in counts)

    for _, encoder in encoders:
        for module in encoder.modules():
            if isinstance(module, LoRALinear):
                module.lora_A.requires_grad_(True)
                module.lora_B.requires_grad_(True)
    return replaced


def lora(
    model: nn.Module, r: int,
    *, vision: bool = False,
    text: bool = True, alpha: float | None = None,
    dropout: float = 0.0,
) -> nn.Module:
    """Apply LoRA and return ``model`` for convenient model-building chains."""
    apply_lora(
        model, r, vision=vision, text=text,
        alpha=alpha, dropout=dropout,
    )
    return model
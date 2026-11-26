"""Autoregressive text generation helpers."""

from __future__ import annotations

import torch

from .model import GPTModel
from .tokenizer import CharTokenizer


def generate_text(
    model: GPTModel,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int = 80,
    temperature: float = 1.0,
    top_k: int | None = None,
    device: torch.device | str = "cpu",
) -> str:
    if not prompt:
        raise ValueError("prompt must not be empty")
    model.to(device)
    input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    generated = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    return tokenizer.decode(generated[0].tolist(), skip_special_tokens=True)

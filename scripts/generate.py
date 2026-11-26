#!/usr/bin/env python3
"""Generate text from a saved educational GPT checkpoint."""

from __future__ import annotations

import argparse

import torch

from edu_gpt2.generate import generate_text
from edu_gpt2.train import load_checkpoint, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    seed_everything(args.seed)
    model, tokenizer, metadata = load_checkpoint(args.checkpoint, device=args.device)
    output = generate_text(
        model,
        tokenizer,
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        device=args.device,
    )
    print(output)
    print(f"\n[checkpoint step: {metadata['step']}]" )


if __name__ == "__main__":
    main()

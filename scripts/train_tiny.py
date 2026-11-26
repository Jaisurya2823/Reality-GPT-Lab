#!/usr/bin/env python3
"""Train the compact model on a small built-in or user-supplied text corpus."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from edu_gpt2.data import NextTokenDataset, split_token_ids
from edu_gpt2.model import GPTConfig, GPTModel
from edu_gpt2.tokenizer import CharTokenizer
from edu_gpt2.train import save_checkpoint, seed_everything, train_model

DEMO_TEXT = (
    "A small language model learns by reading one token at a time. "
    "The model sees a context, predicts the next character, and compares its prediction with the target. "
    "Repeated examples teach the model simple patterns.\n"
) * 80


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-file", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/tiny.pt"))
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-embd", type=int, default=64)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-layer", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    text = args.text_file.read_text(encoding="utf-8") if args.text_file else DEMO_TEXT
    tokenizer = CharTokenizer.from_text(text)
    split = split_token_ids(tokenizer.encode(text), validation_fraction=0.1)
    train_data = NextTokenDataset(split.train, args.block_size)
    validation_data = NextTokenDataset(split.validation, args.block_size)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(validation_data, batch_size=args.batch_size, shuffle=False)

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=0.0,
    )
    model = GPTModel(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    history = train_model(
        model,
        train_loader,
        optimizer,
        steps=args.steps,
        device=args.device,
        eval_loader=validation_loader,
        eval_interval=max(1, args.steps // 5),
    )
    save_checkpoint(args.checkpoint, model, tokenizer, optimizer=optimizer, step=args.steps)
    last = history[-1]
    print(f"trained_steps={args.steps}")
    print(f"train_loss={last['train_loss']:.4f}")
    if "validation_loss" in last:
        print(f"validation_loss={last['validation_loss']:.4f}")
    print(f"checkpoint={args.checkpoint}")


if __name__ == "__main__":
    main()

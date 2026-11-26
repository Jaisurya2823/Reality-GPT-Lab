"""Training and checkpoint utilities."""

from __future__ import annotations

import random
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import torch
from torch import nn
from torch.utils.data import DataLoader

from .model import GPTConfig, GPTModel
from .tokenizer import CharTokenizer


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: GPTModel, loader: DataLoader, device: torch.device | str) -> float:
    model.eval()
    losses: list[float] = []
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        _, loss = model(inputs, targets)
        if loss is not None:
            losses.append(float(loss.item()))
    if not losses:
        raise ValueError("Evaluation loader produced no batches")
    return sum(losses) / len(losses)


def train_model(
    model: GPTModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    steps: int,
    device: torch.device | str = "cpu",
    grad_clip: float | None = 1.0,
    eval_loader: DataLoader | None = None,
    eval_interval: int = 0,
) -> list[dict[str, float]]:
    """Train for a fixed number of optimizer updates and return metrics."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    if grad_clip is not None and grad_clip <= 0:
        raise ValueError("grad_clip must be positive when provided")
    if eval_interval < 0:
        raise ValueError("eval_interval cannot be negative")

    model.to(device)
    model.train()
    iterator = iter(loader)
    history: list[dict[str, float]] = []
    for step in range(1, steps + 1):
        try:
            inputs, targets = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            inputs, targets = next(iterator)
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(inputs, targets)
        if loss is None:
            raise RuntimeError("Model did not return a training loss")
        loss.backward()
        if grad_clip is not None:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        metrics = {"step": float(step), "train_loss": float(loss.item())}
        if eval_loader is not None and eval_interval and step % eval_interval == 0:
            metrics["validation_loss"] = evaluate(model, eval_loader, device)
            model.train()
        history.append(metrics)
    return history


def save_checkpoint(
    path: str | Path,
    model: GPTModel,
    tokenizer: CharTokenizer,
    optimizer: torch.optim.Optimizer | None = None,
    step: int = 0,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "tokenizer": tokenizer.to_dict(),
        "step": int(step),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, destination)


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[GPTModel, CharTokenizer, dict[str, int]]:
    payload = torch.load(path, map_location=device, weights_only=True)
    config = GPTConfig(**payload["model_config"])
    model = GPTModel(config)
    model.load_state_dict(payload["model_state"])
    model.to(device)
    tokenizer = CharTokenizer.from_dict(payload["tokenizer"])
    if optimizer is not None and "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])
    return model, tokenizer, {"step": int(payload.get("step", 0))}

"""Reality GPT Lab: an educational GPT-2-style Transformer package."""

from .data import NextTokenDataset, TokenSplit, split_token_ids
from .generate import generate_text
from .model import GPTConfig, GPTModel, TransformerBlock
from .tokenizer import CharTokenizer
from .train import evaluate, load_checkpoint, save_checkpoint, seed_everything, train_model

__all__ = [
    "CharTokenizer",
    "GPTConfig",
    "GPTModel",
    "TransformerBlock",
    "NextTokenDataset",
    "TokenSplit",
    "split_token_ids",
    "generate_text",
    "evaluate",
    "load_checkpoint",
    "save_checkpoint",
    "seed_everything",
    "train_model",
]

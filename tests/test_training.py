import pickle
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from edu_gpt2.data import NextTokenDataset
from edu_gpt2.model import GPTConfig, GPTModel
from edu_gpt2.tokenizer import CharTokenizer
from edu_gpt2.train import load_checkpoint, save_checkpoint, seed_everything, train_model


class TrainingTests(unittest.TestCase):
    def test_checkpoint_loader_rejects_pickled_objects(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "untrusted.pt"
            torch.save({"unexpected": object()}, path)
            with self.assertRaises(pickle.UnpicklingError):
                load_checkpoint(path)

    def test_checkpoint_round_trip(self):
        tokenizer = CharTokenizer.from_text("abcd")
        config = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=4, n_embd=16, n_head=4, n_layer=1)
        model = GPTModel(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_checkpoint(path, model, tokenizer, optimizer=optimizer, step=12)
            restored, restored_tokenizer, metadata = load_checkpoint(path)
        self.assertEqual(restored.config, config)
        self.assertEqual(restored_tokenizer.to_dict(), tokenizer.to_dict())
        self.assertEqual(metadata["step"], 12)
        for left, right in zip(model.parameters(), restored.parameters()):
            self.assertTrue(torch.equal(left, right))

    def test_training_reduces_loss_on_repetitive_data(self):
        seed_everything(3)
        tokenizer = CharTokenizer.from_text("abababababababababab")
        ids = tokenizer.encode("abababababababababab")
        dataset = NextTokenDataset(ids, block_size=4)
        loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)
        config = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=4, n_embd=24, n_head=4, n_layer=1)
        model = GPTModel(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.03)
        with torch.no_grad():
            _, initial_loss = model(*next(iter(loader)))
        history = train_model(model, loader, optimizer, steps=35)
        self.assertLess(history[-1]["train_loss"], float(initial_loss.item()))


if __name__ == "__main__":
    unittest.main()

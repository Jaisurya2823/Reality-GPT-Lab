import unittest

import torch

from edu_gpt2.model import CausalSelfAttention, GPTConfig, GPTModel


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.config = GPTConfig(vocab_size=17, block_size=8, n_embd=16, n_head=4, n_layer=2)
        self.model = GPTModel(self.config)

    def test_logits_and_loss_shapes(self):
        inputs = torch.randint(0, self.config.vocab_size, (3, self.config.block_size))
        logits, loss = self.model(inputs, inputs)
        self.assertEqual(logits.shape, (3, self.config.block_size, self.config.vocab_size))
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss))

    def test_causal_mask_is_lower_triangular(self):
        attention = CausalSelfAttention(self.config)
        mask = attention.causal_mask[0, 0]
        self.assertTrue(torch.equal(mask, torch.tril(mask)))
        self.assertFalse(bool(mask[0, 1]))
        self.assertTrue(bool(mask[1, 0]))

    def test_future_tokens_do_not_change_earlier_logits(self):
        self.model.eval()
        prefix = torch.tensor([[1, 2, 3, 4]])
        extended = torch.tensor([[1, 2, 3, 4, 5, 6]])
        prefix_logits, _ = self.model(prefix)
        extended_logits, _ = self.model(extended)
        self.assertTrue(torch.allclose(prefix_logits, extended_logits[:, :4], atol=1e-5, rtol=1e-5))

    def test_output_head_is_tied_to_token_embedding(self):
        self.assertIs(self.model.lm_head.weight, self.model.token_embedding.weight)

    def test_sequence_too_long_is_rejected(self):
        inputs = torch.zeros((1, self.config.block_size + 1), dtype=torch.long)
        with self.assertRaises(ValueError):
            self.model(inputs)


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

from edu_gpt2.tokenizer import CharTokenizer


class TokenizerTests(unittest.TestCase):
    def test_encode_decode_round_trip(self):
        tokenizer = CharTokenizer.from_text("I love cats")
        ids = tokenizer.encode("I love cats")
        self.assertEqual(tokenizer.decode(ids), "I love cats")

    def test_unknown_character_maps_to_unknown_id(self):
        tokenizer = CharTokenizer.from_text("abc")
        ids = tokenizer.encode("az")
        self.assertEqual(ids[1], tokenizer.unk_id)
        self.assertEqual(tokenizer.decode(ids), "a?")

    def test_eos_is_optional_and_skipped_by_default(self):
        tokenizer = CharTokenizer.from_text("abc")
        ids = tokenizer.encode("abc", add_eos=True)
        self.assertEqual(ids[-1], tokenizer.eos_id)
        self.assertEqual(tokenizer.decode(ids), "abc")
        self.assertIn("<eos>", tokenizer.decode(ids, skip_special_tokens=False))

    def test_save_load_preserves_mapping(self):
        tokenizer = CharTokenizer.from_text("cab")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save(path)
            restored = CharTokenizer.load(path)
        self.assertEqual(tokenizer.to_dict(), restored.to_dict())
        self.assertEqual(tokenizer.encode("cab"), restored.encode("cab"))


if __name__ == "__main__":
    unittest.main()

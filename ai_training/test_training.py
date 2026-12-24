import math
import tempfile
import unittest
from pathlib import Path

from neural_chatbot import (
    BOS,
    EOS,
    NeuralLM,
    ScratchChatbot,
    TfidfIndex,
    build_vocab,
    chunk_text,
    make_token_map,
    parse_conversations,
    text_to_ids,
    tokenize,
)


class ScratchChatbotTests(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(tokenize("Hello, world!"), ["hello", ",", "world", "!"])

    def test_parse_conversations(self):
        pairs = parse_conversations("User: hello\nBot: Hi there")
        self.assertEqual(pairs, [{"user": "hello", "bot": "Hi there"}])
        json_pairs = parse_conversations('[{"user":"hi","bot":"hello"}]')
        self.assertEqual(json_pairs, [{"user": "hi", "bot": "hello"}])

    def test_chunk_text(self):
        chunks = chunk_text(" ".join(["word"] * 150), max_words=70)
        self.assertGreaterEqual(len(chunks), 2)

    def test_neural_training(self):
        corpus = "user hello bot hi user bye bot goodbye"
        vocab = build_vocab([corpus], max_vocab=50)
        token_map = make_token_map(vocab)
        ids = text_to_ids(corpus, token_map)
        sequence = [BOS] + ids + [EOS]
        examples = [
            {"context": sequence[max(0, index - 4):index], "target": sequence[index]}
            for index in range(1, len(sequence))
        ]
        model = NeuralLM(len(vocab), embed_dim=4, hidden_dim=6, seed=1)
        loss = model.train(examples, epochs=1)
        self.assertTrue(math.isfinite(loss))
        self.assertIsInstance(model.generate("bot hello", vocab, token_map, max_tokens=8), str)

    def test_retrieval(self):
        index = TfidfIndex()
        index.build([
            {"text": "hello there", "response": "hi"},
            {"text": "browser training", "response": None},
        ])
        results = index.search("hello")
        self.assertEqual(results[0]["passage"]["response"], "hi")
        self.assertGreater(results[0]["score"], 0)

    def test_chatbot_train_save_and_load(self):
        bot = ScratchChatbot()
        bot.train(
            [{"user": "hello", "bot": "Hi there"}],
            ["Scratch Chat runs locally in your browser."],
            epochs=1,
            max_tokens=100,
            max_vocab=50,
        )
        self.assertTrue(bot.trained)
        self.assertIn("Hello", bot.respond("hello"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            bot.save(path)
            loaded = ScratchChatbot.load(path)
            self.assertTrue(loaded.trained)
            self.assertEqual(loaded.respond("hello"), bot.respond("hello"))


if __name__ == "__main__":
    unittest.main()

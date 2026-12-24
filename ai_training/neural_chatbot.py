import json
import math
import random
import re
from pathlib import Path

PAD, BOS, EOS, UNK = 0, 1, 2, 3
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\s]")

SAMPLE_CONVERSATIONS = """User: hello
Bot: Hello! I'm Scratch Chat, built from scratch in your browser.
User: how are you
Bot: I'm doing well, thanks for asking!
User: what can you do
Bot: I can chat, retrieve answers from your documents, and generate text with a neural model trained on your data.
User: who made you
Bot: I was built from scratch with HTML, CSS, and JavaScript.
User: how do I train you
Bot: Paste conversation pairs and documents in the training panel, then press Train."""

SAMPLE_DOCUMENTS = """Scratch Chat is a browser-based chatbot built without external AI APIs.
It uses a tokenizer, a neural language model, and TF-IDF retrieval.
You can train it by pasting conversation pairs and documents in the training panel.
Everything runs locally in your browser."""


def tokenize(text):
    return TOKEN_PATTERN.findall(str(text).lower())


def normalize(text):
    cleaned = re.sub(r"[^a-z0-9\s]", " ", str(text).lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_conversations(text):
    stripped = str(text).strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, list):
            pairs = []
            for item in data:
                if not isinstance(item, dict):
                    continue
                user = item.get("user") or item.get("input") or item.get("human") or ""
                bot = item.get("bot") or item.get("output") or item.get("assistant") or ""
                user = str(user).strip()
                bot = str(bot).strip()
                if user and bot:
                    pairs.append({"user": user, "bot": bot})
            return pairs
    pairs = []
    user = None
    for raw_line in stripped.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        user_match = re.match(r"^(?:user|human|u)\s*:\s*(.*)$", line, re.IGNORECASE)
        bot_match = re.match(r"^(?:bot|assistant|b)\s*:\s*(.*)$", line, re.IGNORECASE)
        if user_match:
            user = user_match.group(1).strip()
            continue
        if bot_match and user is not None:
            bot = bot_match.group(1).strip()
            if bot:
                pairs.append({"user": user, "bot": bot})
            user = None
    return pairs


def chunk_text(text, max_words=70):
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", str(text)) if part.strip()]
    chunks = []
    for paragraph in paragraphs:
        words = paragraph.split()
        for index in range(0, len(words), max_words):
            chunks.append(" ".join(words[index:index + max_words]))
    return chunks


def build_vocab(texts, max_vocab=500):
    if max_vocab < 4:
        raise ValueError("max_vocab must be at least 4")
    counts = {}
    for text in texts:
        for token in tokenize(text):
            counts[token] = counts.get(token, 0) + 1
    tokens = sorted(counts, key=lambda token: (-counts[token], token))[:max_vocab - 4]
    return ["<pad>", "<bos>", "<eos>", "<unk>"] + tokens


def make_token_map(vocab):
    return {token: index for index, token in enumerate(vocab)}


def text_to_ids(text, token_map):
    return [token_map.get(token, UNK) for token in tokenize(text)]


def ids_to_text(ids, vocab):
    text = ""
    for token_id in ids:
        token = vocab[token_id] if token_id < len(vocab) else ""
        if re.fullmatch(r"[.,!?;:]", token):
            text = text.rstrip() + token + " "
        else:
            text += token + " "
    return text.strip()


def sample_token(probs, temperature=0.9):
    weights = [max(prob, 1e-12) ** (1.0 / temperature) for prob in probs]
    total = sum(weights)
    roll = random.random() * total
    for index, weight in enumerate(weights):
        roll -= weight
        if roll <= 0:
            return index
    return len(probs) - 1


class NeuralLM:
    def __init__(self, vocab_size, embed_dim=8, hidden_dim=12, seed=None):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.rng = random.Random(seed)
        self.embeddings = [
            [(self.rng.random() - 0.5) * 0.2 for _ in range(embed_dim)]
            for _ in range(vocab_size)
        ]
        self.W1 = [
            [(self.rng.random() - 0.5) * 0.2 for _ in range(embed_dim)]
            for _ in range(hidden_dim)
        ]
        self.b1 = [0.0 for _ in range(hidden_dim)]
        self.W2 = [
            [(self.rng.random() - 0.5) * 0.2 for _ in range(hidden_dim)]
            for _ in range(vocab_size)
        ]
        self.b2 = [0.0 for _ in range(vocab_size)]

    def forward(self, context_ids):
        avg = [0.0 for _ in range(self.embed_dim)]
        for token_id in context_ids:
            embedding = self.embeddings[token_id]
            for j in range(self.embed_dim):
                avg[j] += embedding[j]
        if context_ids:
            avg = [value / len(context_ids) for value in avg]
        hidden = []
        for h in range(self.hidden_dim):
            total = self.b1[h]
            row = self.W1[h]
            for j in range(self.embed_dim):
                total += row[j] * avg[j]
            hidden.append(math.tanh(total))
        logits = []
        max_logit = float("-inf")
        for v in range(self.vocab_size):
            total = self.b2[v]
            row = self.W2[v]
            for h in range(self.hidden_dim):
                total += row[h] * hidden[h]
            logits.append(total)
            max_logit = max(max_logit, total)
        probs = [math.exp(logit - max_logit) for logit in logits]
        total = sum(probs)
        probs = [prob / total for prob in probs]
        return avg, hidden, probs

    def train_example(self, context_ids, target_id, learning_rate):
        avg, hidden, probs = self.forward(context_ids)
        dlogits = probs[:]
        dlogits[target_id] -= 1.0
        dlogits = [max(-5.0, min(5.0, gradient)) for gradient in dlogits]
        dh = [0.0 for _ in range(self.hidden_dim)]
        for v, gradient in enumerate(dlogits):
            if gradient == 0:
                continue
            row = self.W2[v]
            for h in range(self.hidden_dim):
                dh[h] += row[h] * gradient
        for v, gradient in enumerate(dlogits):
            if gradient == 0:
                continue
            row = self.W2[v]
            for h in range(self.hidden_dim):
                row[h] -= learning_rate * gradient * hidden[h]
            self.b2[v] -= learning_rate * gradient
        dz = [
            max(-5.0, min(5.0, dh[h] * (1.0 - hidden[h] * hidden[h])))
            for h in range(self.hidden_dim)
        ]
        d_avg = [0.0 for _ in range(self.embed_dim)]
        for h in range(self.hidden_dim):
            row = self.W1[h]
            for j in range(self.embed_dim):
                d_avg[j] += row[j] * dz[h]
        for h in range(self.hidden_dim):
            row = self.W1[h]
            for j in range(self.embed_dim):
                row[j] -= learning_rate * dz[h] * avg[j]
            self.b1[h] -= learning_rate * dz[h]
        if context_ids:
            scale = learning_rate / len(context_ids)
            for token_id in context_ids:
                embedding = self.embeddings[token_id]
                for j in range(self.embed_dim):
                    gradient = max(-5.0, min(5.0, d_avg[j]))
                    embedding[j] -= scale * gradient
        return -math.log(max(probs[target_id], 1e-9))

    def train(self, examples, epochs=3, on_epoch=None):
        last_loss = 0.0
        for epoch in range(epochs):
            self.rng.shuffle(examples)
            total_loss = 0.0
            learning_rate = 0.08 / (1 + epoch * 0.15)
            for example in examples:
                total_loss += self.train_example(
                    example["context"], example["target"], learning_rate
                )
            last_loss = total_loss / max(1, len(examples))
            if on_epoch:
                on_epoch(epoch + 1, last_loss)
        return last_loss

    def generate(self, seed_text, vocab, token_map, max_tokens=20):
        context = [token_id for token_id in text_to_ids(seed_text, token_map) if token_id != PAD][-4:]
        if not context:
            context = [BOS]
        output = []
        for _ in range(max_tokens):
            _, _, probs = self.forward(context)
            token_id = sample_token(probs)
            if token_id == EOS:
                break
            if token_id in (PAD, BOS, UNK):
                continue
            output.append(token_id)
            context.append(token_id)
            if len(context) > 4:
                context.pop(0)
        return ids_to_text(output, vocab)

    def to_dict(self):
        return {
            "vocab_size": self.vocab_size,
            "embed_dim": self.embed_dim,
            "hidden_dim": self.hidden_dim,
            "embeddings": self.embeddings,
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "b2": self.b2,
        }

    @classmethod
    def from_dict(cls, data):
        model = cls(data["vocab_size"], data["embed_dim"], data["hidden_dim"])
        model.embeddings = data["embeddings"]
        model.W1 = data["W1"]
        model.b1 = data["b1"]
        model.W2 = data["W2"]
        model.b2 = data["b2"]
        return model


class TfidfIndex:
    def __init__(self):
        self.passages = []
        self.vectors = []
        self.idf = {}

    def build(self, passages):
        self.passages = passages
        self.vectors = []
        self.idf = {}
        if not passages:
            return
        tokenized = [tokenize(passage["text"]) for passage in passages]
        document_frequency = {}
        for tokens in tokenized:
            for token in set(tokens):
                document_frequency[token] = document_frequency.get(token, 0) + 1
        count = len(passages)
        self.idf = {
            token: math.log((1 + count) / (1 + frequency)) + 1
            for token, frequency in document_frequency.items()
        }
        default_idf = math.log(1 + count) + 1
        self.vectors = [self._vectorize(tokens, default_idf) for tokens in tokenized]

    def _vectorize(self, tokens, default_idf):
        frequencies = {}
        for token in tokens:
            frequencies[token] = frequencies.get(token, 0) + 1
        vector = {}
        norm = 0.0
        for token, frequency in frequencies.items():
            weight = (frequency / max(1, len(tokens))) * self.idf.get(token, default_idf)
            vector[token] = weight
            norm += weight * weight
        norm = math.sqrt(norm) or 1.0
        return {token: weight / norm for token, weight in vector.items()}

    def search(self, query, top_k=3):
        tokens = tokenize(query)
        if not tokens or not self.vectors:
            return []
        default_idf = math.log(1 + len(self.passages)) + 1
        vector = self._vectorize(tokens, default_idf)
        results = []
        for passage, passage_vector in zip(self.passages, self.vectors):
            if len(vector) < len(passage_vector):
                smaller, larger = vector, passage_vector
            else:
                smaller, larger = passage_vector, vector
            score = sum(
                weight * larger.get(token, 0.0) for token, weight in smaller.items()
            )
            results.append({"passage": passage, "score": score})
        results.sort(key=lambda result: result["score"], reverse=True)
        return results[:top_k]


def rule_response(input_text):
    text = normalize(input_text)
    if re.match(r"^(hi|hello|hey|good morning|good afternoon|good evening)\b", text):
        return "Hello! I’m Scratch Chat. Train me with your own conversations and documents in the panel."
    if "how are you" in text:
        return "I’m doing well, thanks for asking!"
    if re.match(r"^(thanks|thank you)\b", text):
        return "You’re welcome!"
    if re.match(r"^(bye|goodbye|see you)\b", text):
        return "Goodbye! Come back and train me anytime."
    if "what can you do" in text:
        return "I can retrieve answers from your documents and generate text with a neural model trained on your data."
    return None


class ScratchChatbot:
    def __init__(self):
        self.conversations = []
        self.documents = []
        self.vocab = []
        self.token_map = {}
        self.model = None
        self.index = None
        self.trained = False

    def train(self, conversations, documents, epochs=3, max_tokens=1200, max_vocab=300, on_epoch=None):
        conversations = [dict(pair) for pair in conversations]
        documents = [str(document) for document in documents]
        corpus_parts = [
            f"user {pair['user']} bot {pair['bot']}" for pair in conversations
        ]
        corpus_parts.extend(documents)
        corpus = " . ".join(corpus_parts)
        if not corpus.strip():
            raise ValueError("No training data provided")
        vocab = build_vocab([corpus], max_vocab)
        token_map = make_token_map(vocab)
        ids = text_to_ids(corpus, token_map)[:max_tokens]
        sequence = [BOS] + ids + [EOS]
        examples = [
            {"context": sequence[max(0, index - 4):index], "target": sequence[index]}
            for index in range(1, len(sequence))
        ]
        model = NeuralLM(len(vocab))
        loss = model.train(examples, epochs, on_epoch)
        passages = [
            {"text": pair["user"], "response": pair["bot"], "kind": "conversation"}
            for pair in conversations
        ]
        passages.extend(
            {"text": text, "response": None, "kind": "document"}
            for text in documents
        )
        index = TfidfIndex()
        index.build(passages)
        self.conversations = conversations
        self.documents = documents
        self.vocab = vocab
        self.token_map = token_map
        self.model = model
        self.index = index
        self.trained = True
        return loss

    def respond(self, input_text):
        rule = rule_response(input_text)
        if rule:
            return rule
        normalized = normalize(input_text)
        for pair in self.conversations:
            if normalize(pair["user"]) == normalized:
                return pair["bot"]
        if self.index:
            results = self.index.search(input_text, 3)
            if results and results[0]["score"] > 0.3:
                best = results[0]["passage"]
                if best["response"]:
                    return best["response"]
                return f"Relevant passage:\n{best['text']}"
        if self.model and self.trained:
            generated = self.model.generate(
                f"bot {input_text}", self.vocab, self.token_map
            )
            if len(generated.split()) >= 3:
                return generated
        return "I don’t have enough training data for that yet. Add conversation pairs or documents in the training panel, then train again."

    def to_dict(self):
        return {
            "vocab": self.vocab,
            "conversations": self.conversations,
            "documents": self.documents,
            "model": self.model.to_dict() if self.model else None,
        }

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        bot = cls()
        bot.vocab = data.get("vocab", [])
        bot.token_map = make_token_map(bot.vocab)
        bot.conversations = data.get("conversations", [])
        bot.documents = data.get("documents", [])
        model_data = data.get("model")
        bot.model = NeuralLM.from_dict(model_data) if model_data else None
        passages = [
            {"text": pair["user"], "response": pair["bot"], "kind": "conversation"}
            for pair in bot.conversations
        ]
        passages.extend(
            {"text": text, "response": None, "kind": "document"}
            for text in bot.documents
        )
        bot.index = TfidfIndex()
        bot.index.build(passages)
        bot.trained = bot.model is not None
        return bot

from collections import Counter

import torch
from nltk.tokenize import word_tokenize
from nltk.corpus import gutenberg, words, wordnet
from pygments.lexers.asn1 import word_sequences

UNK_TOKEN = "<UNK>"

class CBOW(torch.nn.Module):
    def __init__(self, vocab_size=5000, embedding_dim=100):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dima = embedding_dim

    def forward(self, contexts):
        pass

class CBOWTrainer:
    def __init__(self, vocab_size=5000, window_size=2):
        self.vocab_size = vocab_size
        self.window_size = window_size
        self.training_samples: list[tuple[set[str], str]] = []
        pass

    def prepare_data(self, text):
        #tokenize

        tokens = word_tokenize(text.lower())
        counter = Counter(tokens)
        vocab_set = {token for token, _ in counter.most_common(self.vocab_size)}

        #create training samples
        self.training_samples = []
        for i in range(self.window_size, len(tokens) - self.window_size):
            # context (set) - > target word (str)
            # context: set, target word

            window_words = set(tokens[i - self.window_size:i] + tokens[i + 1 : i + self.window_size + 1])
            context = {word if word in vocab_set else UNK_TOKEN for word in window_words}
            target = tokens[i] if tokens[i] in vocab_set else UNK_TOKEN
            self.training_samples.append((context, target))


def main() -> None:
    text = gutenberg.raw("carroll-alice.txt")
    text = "a b c d e f"

    trainer = CBOWTrainer()
    trainer.prepare_data(text)
    pass


if __name__ == "__main__":
    main()

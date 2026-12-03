from collections import Counter

import torch
from nltk.tokenize import word_tokenize
from nltk.corpus import gutenberg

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
        self.training_samples = []
        pass

    def prepare_data(self, text):
        #tokenize

        tokens = word_tokenize(text.lower())
        counter = Counter(tokens)
        vocab = counter.most_common(self.vocab_size - 1)    # -1 to leave room for UNK_TOKEN
        vocab.append(UNK_TOKEN)

        #create training samples
        self.training_samples = []
        for i in range(self.window_size, len(tokens) - self.window_size):
            # context (set) - > target word (str)
            # context: set, target word
            current_set = set(tokens[i - self.window_size:i] + tokens[i + 1 : i + self.window_size + 1])
            target_set = set()
            for word in current_set:
                if vocab.count(word) > 0:
                # if word in vocab:
                    target_set.add(word)
                else:
                    target_set.add(UNK_TOKEN)
            if vocab.count(tokens[i]) > 0:
            # if tokens[i] in vocab:
                target_word = tokens[i]
            else:
                target_word = UNK_TOKEN

            current_tuple = (target_set, target_word)
            self.training_samples.append(current_tuple)


def main() -> None:
    text = gutenberg.raw("carroll-alice.txt")
    text = "a b c d e f"

    trainer = CBOWTrainer()
    trainer.prepare_data(text)
    pass


if __name__ == "__main__":
    main()

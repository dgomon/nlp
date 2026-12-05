from collections import Counter
from itertools import chain

import torch
from nltk.corpus import gutenberg
from nltk.tokenize import word_tokenize
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

UNK_TOKEN = "<UNK>"

class CBOW(torch.nn.Module):
    def __init__(self, vocab_size: int = 5000, embedding_dim: int = 100) -> None:
        super().__init__()
        self.embeddings = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
        )
        self.linear = nn.Linear(
            in_features=embedding_dim,
            out_features=vocab_size,
            bias=False,
        )

    def forward(self, contexts: torch.Tensor) -> torch.Tensor:
        # contexts shape: (batch_size, context_size)
        embedded = self.embeddings(contexts)       # (batch_size, context_size, embedding_dim)
        hidden = embedded.mean(dim=1)              # (batch_size, embedding_dim)
        logits = self.linear(hidden)               # (batch_size, vocab_size)
        return logits


class CBOWTrainer:
    def __init__(self, vocab_size=5000, window_size=2):
        self.vocab_size = vocab_size
        self.window_size = window_size
        self.training_samples: list[tuple[list[str], str]] = []
        self.word_to_idx: dict[str, int] = {}
        self.model: nn.Module | None = None
        pass

    def prepare_data(self, text):
        tokens = word_tokenize(text.lower())
        counter = Counter(tokens)

        vocab_list = [token for token, _ in counter.most_common(self.vocab_size - 1)]
        vocab_list.append(UNK_TOKEN)

        for index, token in enumerate(vocab_list):
            self.word_to_idx[token] = index

        vocab_set = set(vocab_list)

        #create training samples
        self.training_samples = []
        for i in range(self.window_size, len(tokens) - self.window_size):
            window_tokens = chain(tokens[i - self.window_size:i], tokens[i + 1 : i + self.window_size + 1])
            # Using list rather than set for context to avoid ragged list if words duplicate in context
            context = [word if word in vocab_set else UNK_TOKEN for word in window_tokens]
            target = tokens[i] if tokens[i] in vocab_set else UNK_TOKEN
            self.training_samples.append((context, target))


    def fit(self, model: nn.Module, n_epochs: int = 5) -> list[float]:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        context_indices = torch.tensor(
            [[self.word_to_idx[w] for w in context] for context, _ in self.training_samples],
            dtype=torch.long,
        )
        target_indices = torch.tensor(
            [self.word_to_idx[target] for _, target in self.training_samples],
            dtype=torch.long,
        )

        loader = DataLoader(
            TensorDataset(context_indices, target_indices),
            batch_size=10,
            shuffle=True,
        )

        epoch_losses: list[float] = []
        model.to(device)
        self.model = model
        model.train()

        for _ in range(n_epochs):
            total_loss = 0.0
            for batch_contexts, batch_targets in loader:
                batch_contexts = batch_contexts.to(device)
                batch_targets = batch_targets.to(device)

                optimizer.zero_grad()
                logits = model(batch_contexts)
                loss = criterion(logits, batch_targets)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * batch_contexts.size(0)

            avg_loss = total_loss / len(target_indices)
            epoch_losses.append(avg_loss)

        return epoch_losses


    # def most_similar(self, word, k=5):


def main() -> None:
    text = gutenberg.raw("carroll-alice.txt")
    # text = "a b c d e f"

    trainer = CBOWTrainer()
    trainer.prepare_data(text)

    model = CBOW()
    trainer.fit(model)

    pass


if __name__ == "__main__":
    main()

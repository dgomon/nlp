import heapq
from collections import Counter
from itertools import chain
from datasets import load_dataset

import torch
from nltk.corpus import gutenberg
from nltk.tokenize import word_tokenize
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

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


def plot_loss_history(epoch_losses: list[float]) -> None:
    epochs = range(1, len(epoch_losses) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, epoch_losses, marker="o", linewidth=2, label="Average Training Loss")
    plt.title("CBOW Training Loss per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Average Loss (Cross-Entropy)")
    plt.xticks(list(epochs))
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    plt.show(block=False)


class CBOWTrainer:
    def __init__(self, vocab_size=5000, window_size=2):
        self.vocab_size = vocab_size
        self.window_size = window_size
        self.training_samples: list[tuple[list[str], str]] = []
        self.word_to_idx: dict[str, int] = {}
        self.context_indices: torch.Tensor | None = None
        self.target_indices: torch.Tensor | None = None
        self.loader: DataLoader | None = None
        self.model: nn.Module | None = None
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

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

        self.context_indices = torch.tensor(
            [[self.word_to_idx[w] for w in context] for context, _ in self.training_samples],
            dtype=torch.long,
        )

        self.target_indices = torch.tensor(
            [self.word_to_idx[target] for _, target in self.training_samples],
            dtype=torch.long,
        )

        self.loader = DataLoader(
            TensorDataset(self.context_indices, self.target_indices),
            batch_size=512,
            shuffle=True,
        )


    def fit(self, model: nn.Module, n_epochs: int = 10) -> list[float]:
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        epoch_losses: list[float] = []
        model.to(self.device)
        self.model = model
        model.train()

        for epoch in range(n_epochs):
            print("epoch: ", epoch)
            total_loss = 0.0
            for batch_contexts, batch_targets in self.loader:
                batch_contexts = batch_contexts.to(self.device)
                batch_targets = batch_targets.to(self.device)

                optimizer.zero_grad()
                logits = model(batch_contexts)
                loss = criterion(logits, batch_targets)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * batch_contexts.size(0)

            avg_loss = total_loss / len(self.target_indices)
            epoch_losses.append(avg_loss)

        return epoch_losses


    def similarity(self, word1: str, word2: str) -> float:
        if self.model is None:
            raise RuntimeError("Model must be trained before computing similarity.")

        w1 = word1.lower()
        w2 = word2.lower()

        if w1 not in self.word_to_idx or w2 not in self.word_to_idx:
            raise ValueError(f"Word(s) not in vocabulary")

        idx1 = torch.tensor([self.word_to_idx[w1]], dtype=torch.long, device=self.device)
        idx2 = torch.tensor([self.word_to_idx[w2]], dtype=torch.long, device=self.device)

        self.model.eval()
        with torch.no_grad():
            emb1 = self.model.embeddings(idx1)  # (1, embedding_dim)
            emb2 = self.model.embeddings(idx2)  # (1, embedding_dim)
            score = F.cosine_similarity(emb1, emb2, dim=1).item()

        return float(score)


    def most_similar(self, word: str, k: int = 5):
        target = word.lower()
        if target not in self.word_to_idx:
            raise ValueError(f"Word '{word}' not in vocabulary.")

        candidates = [
            w for w in self.word_to_idx.keys()
            if w != target and w != UNK_TOKEN
        ]

        if k <= 0:
            return []

        heap: list[tuple[float, str]] = []

        # Seed the min-heap with the first k candidates
        for candidate in candidates[:k]:
            sim = self.similarity(target, candidate)
            heapq.heappush(heap, (sim, candidate))

        # Keep only the top k highest similarities
        for candidate in candidates[k:]:
            sim = self.similarity(target, candidate)
            if sim > heap[0][0]:
                heapq.heapreplace(heap, (sim, candidate))

        return [word for _, word in heap]


    def visualize_embeddings(self, n_words: int = 200) -> None:
        if self.model is None:
            raise RuntimeError("Model must be trained before visualizing embeddings.")

        items = list(self.word_to_idx.items())[:n_words]

        indices = [idx for _, idx in items]
        embeddings = self.model.embeddings.weight.detach().cpu().numpy()

        perplexity = min(30, max(1, len(indices) - 1))
        Y = TSNE(n_components=2, perplexity=perplexity, random_state=42).fit_transform(embeddings)

        points = Y[indices, :]
        plt.figure(figsize=(10, 8))
        plt.scatter(points[:, 0], points[:, 1])

        for i, (word, _) in enumerate(items):
            plt.annotate(word, (points[i, 0], points[i, 1]), fontsize=8)

        plt.tight_layout()
        plt.show()


def main() -> None:
    # text = gutenberg.raw("carroll-alice.txt")

    dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-2-raw-v1",
    split="train"
    )
    text = "\n".join(dataset["text"])

    trainer = CBOWTrainer()
    print("preparing data")
    trainer.prepare_data(text)

    # 7.
    print("training model")
    model = CBOW(embedding_dim=100)
    loss_history = trainer.fit(model)
    plot_loss_history(loss_history)

    # 8.
    # word_list = ['she', 'said', 'alice']
    word_list = ['song','season','year','city','series','world','being','years','film','album']
    for word in word_list:
        similar_words = trainer.most_similar(word, k=5)
        print(f"{word}: {similar_words}")

    # 9.
    trainer.visualize_embeddings(n_words=100)

    # 10. todo: wording

    # 11.


if __name__ == "__main__":
    main()

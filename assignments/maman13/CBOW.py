import torch

class CBOW(torch.nn.Module):
    def __init__(self, vocab_size=5000, embedding_dim=100):
        pass

    def forward(self, contexts):
        pass


class CBOWTrainer:
    def __init__(self, vocab_size=5000, window_size=2):
        pass

    def prepare_data(self, text):
        #tokenize

        #convert to lower case

        #build dictionary at most vocab_size large

        #create window_size training samples
        pass

def main() -> None:
    print("hello world")
    pass


if __name__ == "__main__":
    main()

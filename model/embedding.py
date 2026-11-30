
import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):

    def __init__(self, vocab_size, embedding_dim):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

    def forward(self, input_ids):
        return self.embedding(input_ids)


if __name__ == "__main__":

    vocabulary = {
        "I": 0,
        "love": 1,
        "Artificial": 2,
        "Intelligence": 3
    }

    sentence = "I love Artificial Intelligence"

    tokens = sentence.split()

    input_ids = [
        vocabulary[word] for word in tokens
    ]

    input_tensor = torch.tensor([input_ids])

    embedding_layer = TokenEmbedding(
        vocab_size=4,
        embedding_dim=8
    )

    output = embedding_layer(input_tensor)

    print("Input Sentence:", sentence)
    print("Tokens:", tokens)
    print("Token IDs:", input_ids)

    print("\nEmbedding Output:")
    print(output)

    print("\nOutput Shape:", output.shape)

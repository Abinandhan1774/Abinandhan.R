
import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):

    def __init__(self, embedding_dim, max_length=100):

        super().__init__()

        positional_encoding = torch.zeros(
            max_length,
            embedding_dim
        )

        positions = torch.arange(
            0, max_length
        ).unsqueeze(1)

        division_term = torch.exp(
            torch.arange(0, embedding_dim, 2)
            * (-math.log(10000.0) / embedding_dim)
        )

        positional_encoding[:, 0::2] = torch.sin(
            positions * division_term
        )

        positional_encoding[:, 1::2] = torch.cos(
            positions * division_term
        )

        positional_encoding = positional_encoding.unsqueeze(0)

        self.register_buffer(
            "positional_encoding",
            positional_encoding
        )

    def forward(self, embeddings):

        sequence_length = embeddings.size(1)

        return embeddings + self.positional_encoding[
            :, :sequence_length, :
        ]


if __name__ == "__main__":

    embedding_dim = 8

    embeddings = torch.rand(1, 4, embedding_dim)

    positional_layer = PositionalEncoding(
        embedding_dim=embedding_dim
    )

    output = positional_layer(embeddings)

    print("Original Embeddings:")
    print(embeddings)

    print("\nPositional Encoding Output:")
    print(output)

    print("\nOutput Shape:")
    print(output.shape)

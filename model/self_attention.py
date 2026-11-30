
import torch
import torch.nn as nn
import math


class SelfAttention(nn.Module):

    def __init__(self, embedding_dim):

        super().__init__()

        self.query = nn.Linear(
            embedding_dim, embedding_dim
        )

        self.key = nn.Linear(
            embedding_dim, embedding_dim
        )

        self.value = nn.Linear(
            embedding_dim, embedding_dim
        )

    def forward(self, x):

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        attention_scores = torch.matmul(
            Q, K.transpose(-2, -1)
        )

        attention_scores = attention_scores / math.sqrt(
            K.size(-1)
        )

        attention_weights = torch.softmax(
            attention_scores, dim=-1
        )

        output = torch.matmul(
            attention_weights, V
        )

        return output, attention_weights


if __name__ == "__main__":

    embedding_dim = 8

    input_tensor = torch.rand(1, 4, embedding_dim)

    attention_layer = SelfAttention(
        embedding_dim
    )

    output, weights = attention_layer(input_tensor)

    print("Input Shape:")
    print(input_tensor.shape)

    print("\nAttention Output:")
    print(output)

    print("\nAttention Weights:")
    print(weights)

    print("\nOutput Shape:")
    print(output.shape)

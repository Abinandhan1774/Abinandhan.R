
import torch
import torch.nn as nn


class FeedForward(nn.Module):

    def __init__(self, embedding_dim, hidden_dim):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                embedding_dim,
                hidden_dim
            ),

            nn.ReLU(),

            nn.Linear(
                hidden_dim,
                embedding_dim
            )

        )

    def forward(self, x):

        return self.network(x)


if __name__ == "__main__":

    embedding_dim = 8
    hidden_dim = 32

    input_tensor = torch.rand(1, 4, embedding_dim)

    feed_forward_layer = FeedForward(
        embedding_dim,
        hidden_dim
    )

    output = feed_forward_layer(input_tensor)

    print("Input Shape:")
    print(input_tensor.shape)

    print("\nFeed Forward Output:")
    print(output)

    print("\nOutput Shape:")
    print(output.shape)

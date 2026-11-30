
import torch
import torch.nn as nn

from model.multi_head_attention import MultiHeadAttention
from model.feed_forward import FeedForward


class TransformerEncoder(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads,
        hidden_dim
    ):

        super().__init__()

        self.attention = MultiHeadAttention(
            embedding_dim,
            num_heads
        )

        self.norm1 = nn.LayerNorm(embedding_dim)

        self.feed_forward = FeedForward(
            embedding_dim,
            hidden_dim
        )

        self.norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):

        attention_output = self.attention(x)

        x = self.norm1(x + attention_output)

        feed_forward_output = self.feed_forward(x)

        x = self.norm2(x + feed_forward_output)

        return x


if __name__ == "__main__":

    embedding_dim = 8
    num_heads = 2
    hidden_dim = 32

    input_tensor = torch.rand(1, 4, embedding_dim)

    encoder = TransformerEncoder(
        embedding_dim,
        num_heads,
        hidden_dim
    )

    output = encoder(input_tensor)

    print("Input Shape:")
    print(input_tensor.shape)

    print("\nTransformer Encoder Output:")
    print(output)

    print("\nOutput Shape:")
    print(output.shape)

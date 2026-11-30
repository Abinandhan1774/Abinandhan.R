
import torch
import torch.nn as nn
import math

from model.multi_head_attention import MultiHeadAttention
from model.feed_forward import FeedForward


class TransformerDecoder(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads,
        hidden_dim
    ):

        super().__init__()

        self.self_attention = MultiHeadAttention(
            embedding_dim,
            num_heads
        )

        self.cross_query = nn.Linear(
            embedding_dim, embedding_dim
        )

        self.cross_key = nn.Linear(
            embedding_dim, embedding_dim
        )

        self.cross_value = nn.Linear(
            embedding_dim, embedding_dim
        )

        self.cross_output = nn.Linear(
            embedding_dim, embedding_dim
        )

        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

        self.feed_forward = FeedForward(
            embedding_dim,
            hidden_dim
        )

        self.norm3 = nn.LayerNorm(embedding_dim)

    def forward(self, x, encoder_output):

        seq_length = x.size(1)

        # Causal mask: prevent looking at future tokens
        causal_mask = torch.triu(
            torch.ones(
                seq_length, seq_length,
                device=x.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        # Masked self-attention
        # Using the existing attention implementation
        # with an explicit causal mask
        batch_size = x.size(0)

        Q = self.self_attention.query(x)
        K = self.self_attention.key(x)
        V = self.self_attention.value(x)

        heads = self.self_attention.num_heads
        head_dim = self.self_attention.head_dim

        Q = Q.view(batch_size, seq_length, heads, head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_length, heads, head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_length, heads, head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1))
        scores = scores / math.sqrt(head_dim)

        scores = scores.masked_fill(
            causal_mask.unsqueeze(0).unsqueeze(0),
            float("-inf")
        )

        weights = torch.softmax(scores, dim=-1)
        self_output = torch.matmul(weights, V)

        self_output = self_output.transpose(1, 2).contiguous().view(
            batch_size, seq_length, -1
        )

        self_output = self.self_attention.output(self_output)

        x = self.norm1(x + self_output)

        # Encoder-decoder cross-attention
        Q = self.cross_query(x)
        K = self.cross_key(encoder_output)
        V = self.cross_value(encoder_output)

        scores = torch.matmul(
            Q, K.transpose(-2, -1)
        )

        scores = scores / math.sqrt(
            K.size(-1)
        )

        weights = torch.softmax(
            scores, dim=-1
        )

        cross_output = torch.matmul(
            weights, V
        )

        cross_output = self.cross_output(cross_output)

        x = self.norm2(x + cross_output)

        # Feed Forward Network
        ff_output = self.feed_forward(x)

        x = self.norm3(x + ff_output)

        return x


if __name__ == "__main__":

    embedding_dim = 8
    num_heads = 2
    hidden_dim = 32

    decoder_input = torch.rand(1, 4, embedding_dim)

    encoder_output = torch.rand(1, 4, embedding_dim)

    decoder = TransformerDecoder(
        embedding_dim,
        num_heads,
        hidden_dim
    )

    output = decoder(
        decoder_input,
        encoder_output
    )

    print("Decoder Input Shape:")
    print(decoder_input.shape)

    print("\nEncoder Output Shape:")
    print(encoder_output.shape)

    print("\nTransformer Decoder Output:")
    print(output)

    print("\nOutput Shape:")
    print(output.shape)

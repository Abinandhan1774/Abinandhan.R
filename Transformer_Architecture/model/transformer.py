
import torch
import torch.nn as nn

from model.embedding import TokenEmbedding
from model.positional_encoding import PositionalEncoding
from model.transformer_encoder import TransformerEncoder
from model.transformer_decoder import TransformerDecoder


class Transformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        num_heads,
        hidden_dim,
        max_length=100
    ):

        super().__init__()

        # Input and output embeddings
        self.encoder_embedding = TokenEmbedding(
            vocab_size, embedding_dim
        )

        self.decoder_embedding = TokenEmbedding(
            vocab_size, embedding_dim
        )

        # Positional Encoding
        self.positional_encoding = PositionalEncoding(
            embedding_dim, max_length
        )

        # Transformer Encoder
        self.encoder = TransformerEncoder(
            embedding_dim,
            num_heads,
            hidden_dim
        )

        # Transformer Decoder
        self.decoder = TransformerDecoder(
            embedding_dim,
            num_heads,
            hidden_dim
        )

        # Final output layer
        self.output_layer = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(self, source, target):

        # Convert token IDs into embeddings
        source_embeddings = self.encoder_embedding(source)

        target_embeddings = self.decoder_embedding(target)

        # Add positional information
        source_embeddings = self.positional_encoding(
            source_embeddings
        )

        target_embeddings = self.positional_encoding(
            target_embeddings
        )

        # Encoder processing
        encoder_output = self.encoder(
            source_embeddings
        )

        # Decoder processing
        decoder_output = self.decoder(
            target_embeddings,
            encoder_output
        )

        # Predict vocabulary scores
        output = self.output_layer(
            decoder_output
        )

        return output


if __name__ == "__main__":

    vocab_size = 20
    embedding_dim = 8
    num_heads = 2
    hidden_dim = 32

    # Example source and target token IDs
    source = torch.tensor([
        [1, 2, 3, 4]
    ])

    target = torch.tensor([
        [5, 6, 7, 8]
    ])

    model = Transformer(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        num_heads=num_heads,
        hidden_dim=hidden_dim
    )

    output = model(source, target)

    print("Source Input:")
    print(source)

    print("\nTarget Input:")
    print(target)

    print("\nTransformer Output:")
    print(output)

    print("\nOutput Shape:")
    print(output.shape)
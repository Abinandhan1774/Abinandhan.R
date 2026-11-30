import os

import torch

from model.transformer import Transformer


if __name__ == "__main__":
    source = torch.tensor([[3, 5, 4, 6]])
    target = torch.tensor([[1, 3, 5, 4]])

    model = Transformer(
        vocab_size=10,
        embedding_dim=32,
        num_heads=4,
        hidden_dim=64,
    )
    model.eval()

    with torch.no_grad():
        output = model(source, target)

    print("Source:", source.tolist()[0])
    print("Target:", target.tolist()[0])
    print("\nEmbedding Output:")
    print(output)
    print("\nOutput Shape:", output.shape)

    os.makedirs("outputs", exist_ok=True)
    torch.save(
        model.state_dict(),
        "outputs/transformer_model.pth",
    )

    print("\nModel saved successfully!")

from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from model.transformer import Transformer


if __name__ == "__main__":

    # 1. Project directory
    project_root = Path(__file__).resolve().parent

    # 2. Training data
    source = torch.tensor([[3, 5, 4, 6]])
    target = torch.tensor([[1, 3, 5, 4]])

    # 3. Create Transformer model
    model = Transformer(
        vocab_size=10,
        embedding_dim=32,
        num_heads=4,
        hidden_dim=64,
    )

    # 4. Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001
    )

    # 5. Training
    epochs = 100

    print("Starting Transformer Training...")

    for epoch in range(epochs):

        model.train()
        optimizer.zero_grad()

        output = model(source, target)

        loss = criterion(
            output.reshape(-1, 10),
            target.reshape(-1)
        )

        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch [{epoch + 1}/{epochs}], "
                f"Loss: {loss.item():.4f}"
            )

    # 6. Save trained model
    output_dir = project_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        model.state_dict(),
        output_dir / "transformer_model.pth"
    )

    print("\nTraining completed!")
    print("Trained model saved successfully!")

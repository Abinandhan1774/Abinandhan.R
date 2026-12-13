
from pathlib import Path

import torch

from model.transformer import Transformer


# Load trained model
project_root = Path(__file__).resolve().parent
model_path = project_root / "outputs" / "transformer_model.pth"

if not model_path.is_file():
    raise FileNotFoundError(
        f"Model not found at {model_path}. "
        "Run main.py first to create outputs/transformer_model.pth."
    )

model = Transformer(
    vocab_size=10,
    embedding_dim=32,
    num_heads=4,
    hidden_dim=64
)

model.load_state_dict(
    torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# Input tokens
source = torch.tensor([[7, 4, 8, 5]])

# Prepare decoder input
bos = torch.ones(1, 1, dtype=torch.long)

decoder_input = torch.cat(
    [bos, source[:, :-1]], dim=1
)

# Generate prediction
with torch.no_grad():
    output = model(source, decoder_input)
    prediction = torch.argmax(output, dim=-1)

print("Transformer Prediction")
print("----------------------")
print("Input:", source.tolist()[0])
print("Output:", prediction.tolist()[0])

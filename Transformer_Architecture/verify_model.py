
import torch
from pathlib import Path

project_root = Path(__file__).resolve().parent
model_path = project_root / "outputs" / "transformer_model.pth"

if not model_path.is_file():
    raise FileNotFoundError(
        f"Model not found at {model_path}. "
        "Run main.py first to create outputs/transformer_model.pth."
    )

state_dict = torch.load(model_path, map_location="cpu", weights_only=True)

print("TRANSFORMER MODEL VERIFICATION")
print("--------------------------------")

total_params = sum(
    tensor.numel() for tensor in state_dict.values()
)

print("Total parameters:", total_params)

print("\nParameter shapes:")

for name, tensor in state_dict.items():
    print(name, tensor.shape)

print("\nModel verification completed!")

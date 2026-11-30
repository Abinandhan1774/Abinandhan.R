
import torch
import matplotlib.pyplot as plt

from model.self_attention import SelfAttention


# Create sample input
torch.manual_seed(42)

x = torch.randn(1, 4, 8)

# Create self-attention model
attention = SelfAttention(embedding_dim=8)

# Calculate attention output and weights
with torch.no_grad():
    output, attention_weights = attention(x)

# Convert attention weights to NumPy
weights = attention_weights.squeeze(0).numpy()

# Plot attention heatmap
plt.figure(figsize=(7, 5))

plt.imshow(weights, cmap="viridis")

plt.colorbar(label="Attention Score")

plt.xticks(range(4), ["Token 1", "Token 2", "Token 3", "Token 4"])
plt.yticks(range(4), ["Token 1", "Token 2", "Token 3", "Token 4"])

plt.xlabel("Tokens Being Attended To")
plt.ylabel("Query Tokens")

plt.title("Transformer Self-Attention Heatmap")

plt.tight_layout()

plt.savefig("outputs/attention_heatmap.png")

plt.show()

print("Attention visualization completed!")
print("Image saved in outputs/attention_heatmap.png")

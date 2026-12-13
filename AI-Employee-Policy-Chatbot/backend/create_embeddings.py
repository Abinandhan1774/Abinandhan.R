
from sentence_transformers import SentenceTransformer
import numpy as np

# Step 1: Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 2: Sample policy sentences
sentences = [
    "Employees are eligible for 12 casual leave days per year.",
    "Employees are eligible for 10 sick leave days per year.",
    "Employees are eligible for 15 annual leave days per year."
]

# Step 3: Generate embeddings
embeddings = model.encode(sentences)

# Step 4: Save embeddings
np.save("embeddings/policy_embeddings.npy", embeddings)

# Step 5: Save original sentences
np.save("embeddings/policy_sentences.npy", sentences)

print("Embeddings saved successfully!")
print("Embedding shape:", embeddings.shape)
print("Total sentences:", len(sentences))



from sentence_transformers import SentenceTransformer
import numpy as np

# Step 1: Load the AI model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 2: Load saved embeddings
embeddings = np.load("embeddings/policy_embeddings.npy")

# Step 3: Load policy sentences
sentences = np.load(
    "embeddings/policy_sentences.npy",
    allow_pickle=True
)

print("\n================================")
print("   AI EMPLOYEE POLICY CHATBOT")
print("================================")
print("Ask your policy questions.")
print("Type 'exit' to stop.\n")

# Step 4: Keep asking questions
while True:

    question = input("You: ")

    if question.lower() == "exit":
        print("Chatbot: Thank you! Goodbye.")
        break

    if not question.strip():
        print("Chatbot: Please enter a question.\n")
        continue

    # Step 5: Convert question into embedding
    question_embedding = model.encode([question])

    # Step 6: Calculate similarity
    similarities = model.similarity(
        question_embedding,
        embeddings
    )

    # Step 7: Find the best matching sentence
    best_match_index = np.argmax(similarities[0])

    answer = sentences[best_match_index]

    # Step 8: Display answer
    print("\nChatbot:", answer)
    print()


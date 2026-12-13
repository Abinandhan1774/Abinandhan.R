
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np

# Step 1: Read the PDF
reader = PdfReader("documents/Leave_Policy.pdf")

document_text = ""

for page in reader.pages:
    document_text += page.extract_text() or ""

if not document_text.strip():
    raise ValueError("No text found in the PDF!")

print("PDF read successfully!")

# Step 2: Split PDF text into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

chunks = text_splitter.split_text(document_text)

print("Total chunks:", len(chunks))

# Step 3: Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 4: Generate embeddings
embeddings = model.encode(chunks)

# Step 5: Save chunks and embeddings
np.save("embeddings/policy_embeddings.npy", embeddings)
np.save("embeddings/policy_sentences.npy", chunks)

print("\nPolicy data saved successfully!")
print("Embedding shape:", embeddings.shape)
print("Total chunks saved:", len(chunks))

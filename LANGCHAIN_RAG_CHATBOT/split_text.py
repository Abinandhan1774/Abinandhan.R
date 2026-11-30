
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Step 1: Load PDF
file_path = Path(__file__).resolve().parent / "documents" / "sample.pdf"

if not file_path.is_file():
    raise FileNotFoundError(f"PDF file not found: {file_path}")

loader = PyPDFLoader(str(file_path))
documents = loader.load()

# Step 2: Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# Step 3: Split documents
chunks = text_splitter.split_documents(documents)

if not chunks:
    raise ValueError(f"No text chunks were created from the PDF: {file_path}")

# Step 4: Display results
print("PDF loaded successfully!")
print("Total pages:", len(documents))
print("Total chunks:", len(chunks))

# Step 5: Display first chunk
print("\nFirst chunk content:\n")
print(chunks[0].page_content)

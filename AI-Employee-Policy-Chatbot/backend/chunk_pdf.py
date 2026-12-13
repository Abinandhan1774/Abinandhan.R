from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Read PDF
reader = PdfReader("documents/Leave_Policy.pdf")

document_text = ""

for page in reader.pages:
    document_text += page.extract_text() or ""

# Check extracted text
if not document_text.strip():
    print("No text found in PDF!")
    exit()

# Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

# Split document
chunks = text_splitter.split_text(document_text)

print("Total chunks:", len(chunks))

for number, chunk in enumerate(chunks, start=1):
    print(f"\n--- Chunk {number} ---")
    print(chunk)

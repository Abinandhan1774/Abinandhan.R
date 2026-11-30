from pathlib import Path

try:
    from langchain_community.document_loaders import PyPDFLoader
except ImportError as exc:
    raise ImportError(
        "Missing LangChain dependencies. Run: pip install -r requirements.txt"
    ) from exc

project_root = Path(__file__).resolve().parent.parent
file_path = project_root / "documents" / "sample.pdf"

if not file_path.exists():
    raise FileNotFoundError(f"PDF file not found: {file_path}")

loader = PyPDFLoader(str(file_path))
documents = loader.load()

if not documents:
    raise ValueError(f"No pages were loaded from the PDF: {file_path}")

print("PDF loaded successfully!")
print("File path:", file_path)
print("Total pages:", len(documents))
print("\nFirst page content:\n")
print(documents[0].page_content)

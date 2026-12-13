
from pypdf import PdfReader

pdf_path = "documents/Leave_Policy.pdf"

reader = PdfReader(pdf_path)

print("Number of pages:", len(reader.pages))

for i, page in enumerate(reader.pages):
    text = page.extract_text()

    if text:
        print("\nPDF TEXT FOUND:")
        print(text)
    else:
        print("\nERROR: No text extracted from page", i + 1)

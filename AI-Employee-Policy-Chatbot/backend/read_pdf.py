
from pypdf import PdfReader

# Step 1: Set PDF location
pdf_path = "documents/Leave_Policy.pdf"

# Step 2: Open PDF
reader = PdfReader(pdf_path)

# Step 3: Display total pages
print("Total pages:", len(reader.pages))

# Step 4: Extract text from PDF
print("\nReading Employee Leave Policy...\n")

for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text()

    print(f"\n--- Page {page_number} ---")
    print(text)

print("\nPDF reading completed successfully!")

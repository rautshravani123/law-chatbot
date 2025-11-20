from PyPDF2 import PdfReader
import os

def pdf_to_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

folder = "static_data"
output_folder = "texts"
os.makedirs(output_folder, exist_ok=True)

for file in os.listdir(folder):
    if file.endswith(".pdf"):
        text = pdf_to_text(os.path.join(folder, file))
        with open(os.path.join(output_folder, file.replace(".pdf", ".txt")), "w", encoding="utf-8") as f:
            f.write(text)

print("✅ All PDFs converted to text successfully!")

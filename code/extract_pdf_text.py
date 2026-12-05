from pathlib import Path
import fitz
from tqdm import tqdm

PDF_DIR = Path("pdfs")
TEXT_DIR = Path("output/text")
TEXT_DIR.mkdir(parents=True, exist_ok=True)

pdf_files = list(PDF_DIR.glob("*.pdf"))

print(f"Found {len(pdf_files)} PDFs")

for pdf_path in tqdm(pdf_files):
    doc = fitz.open(pdf_path)
    text = ""

    for page in doc:
        text += page.get_text() + "\n"

    output_file = TEXT_DIR / f"{pdf_path.stem}.txt"
    output_file.write_text(text, encoding="utf-8")

print("Done extracting text!")

import re
import sys
import unicodedata

from app.ingestion.pdf_loader import load_pdf


def clean_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)
    text = re.sub(r"(?<!\n)\n(?=[a-z])", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


if __name__ == "__main__":
    for page in load_pdf(sys.argv[1]):
        print(f"\n--- page {page['page']} ---")
        print(clean_text(page["text"]))
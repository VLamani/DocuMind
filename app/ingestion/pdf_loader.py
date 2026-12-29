import sys
from pathlib import Path

import pymupdf


def load_pdf(path):
    pages = []
    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise ValueError("PDF is password-protected")

        for number, page in enumerate(doc, start=1):
            pages.append({
                "document": Path(path).name,
                "page": number,
                "text": page.get_text(),
            })
    return pages


if __name__ == "__main__":
    try:
        pages = load_pdf(sys.argv[1])
    except Exception as error:
        sys.exit(f"Could not read PDF: {error}")

    print("Pages:", len(pages))
    for p in pages[:2]:
        print(f"\n--- page {p['page']} ({len(p['text'])} characters) ---")
        print(p["text"][:500])
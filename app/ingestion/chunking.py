import sys

from app.ingestion.pdf_loader import load_pdf
from app.ingestion.text_cleaner import clean_text


def chunk_text(text, size=800, overlap=150):
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind(" ", start, end + 1),
                      text.rfind("\n", start, end + 1))
            if cut > start + overlap:
                end = cut

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break

        start = end - overlap
        while start < end and start > 0 and not text[start - 1].isspace():
            start += 1
    return chunks


def build_chunks(pages, size=800, overlap=150):
    results = []
    for page in pages:
        for text in chunk_text(clean_text(page["text"]), size, overlap):
            results.append({
                "id": len(results),
                "document": page["document"],
                "page": page["page"],
                "text": text,
            })
    return results


if __name__ == "__main__":
    chunks = build_chunks(load_pdf(sys.argv[1]))
    print("Chunks:", len(chunks))
    for c in chunks[:3]:
        print(f"\n--- id {c['id']}, page {c['page']}, {len(c['text'])} chars ---")
        print(c["text"])
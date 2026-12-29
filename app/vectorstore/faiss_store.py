import json
import sys

import faiss

from app.embeddings.embedding_model import embed
from app.ingestion.pdf_loader import load_pdf
from app.ingestion.chunking import build_chunks

INDEX_PATH = "data/indexes/docs.faiss"
CHUNKS_PATH = "data/indexes/chunks.json"


def build_index(pdf_path):
    chunks = build_chunks(load_pdf(pdf_path))
    if not chunks:
        raise ValueError("No text found in this PDF")

    vectors = embed([c["text"] for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    faiss.write_index(index, INDEX_PATH)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)
    return len(chunks)


def search(question, k=3):
    index = faiss.read_index(INDEX_PATH)
    with open(CHUNKS_PATH, encoding="utf-8") as file:
        chunks = json.load(file)

    scores, ids = index.search(embed([question]), k)
    return [
        {**chunks[i], "score": float(score)}
        for score, i in zip(scores[0], ids[0])
        if i != -1
    ]


if __name__ == "__main__":
    command, value = sys.argv[1], sys.argv[2]
    if command == "build":
        print("Indexed chunks:", build_index(value))
    elif command == "search":
        for r in search(value):
            print(f"\n--- score {r['score']:.3f}, page {r['page']} ---")
            print(r["text"])
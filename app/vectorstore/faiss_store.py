import hashlib
import json
import os
import re
import sys
from pathlib import Path

import faiss
from rank_bm25 import BM25Okapi

from app.embeddings.embedding_model import embed
from app.ingestion.chunking import build_chunks
from app.ingestion.pdf_loader import load_pdf

INDEX_PATH = "data/indexes/docs.faiss"
CHUNKS_PATH = "data/indexes/chunks.json"


def load_store():
    """Read the saved index and chunks. Return (None, []) if nothing is saved."""
    if not os.path.exists(INDEX_PATH):
        return None, []
    with open(CHUNKS_PATH, encoding="utf-8") as file:
        return faiss.read_index(INDEX_PATH), json.load(file)


def save_store(index, chunks):
    """Save both together: vector number i belongs to chunk number i."""
    faiss.write_index(index, INDEX_PATH)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)


def add_document(pdf_path):
    """Add one PDF to the index. Return the number of chunks added."""
    # The hash is a fingerprint of the file's contents
    file_hash = hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest()
    name = Path(pdf_path).name
    index, chunks = load_store()

    if any(c["hash"] == file_hash for c in chunks):
        return 0  # already indexed
    if any(c["document"] == name for c in chunks):
        raise ValueError("A different file with this name is already indexed")

    new_chunks = build_chunks(load_pdf(pdf_path))
    if not new_chunks:
        raise ValueError("No text found in this PDF")

    vectors = embed([c["text"] for c in new_chunks])
    if index is None:
        index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    for c in new_chunks:
        c["hash"] = file_hash
    save_store(index, chunks + new_chunks)
    return len(new_chunks)


def delete_document(name):
    """Remove one PDF. Return False if it was not in the index."""
    index, chunks = load_store()
    keep = [i for i, c in enumerate(chunks) if c["document"] != name]
    if len(keep) == len(chunks):
        return False

    # Rebuild from the stored vectors, so nothing is embedded again
    new_index = faiss.IndexFlatIP(index.d)
    if keep:
        new_index.add(index.reconstruct_n(0, index.ntotal)[keep])
    save_store(new_index, [chunks[i] for i in keep])
    return True


STOPWORDS = {"a", "an", "and", "are", "for", "in", "is", "it", "of", "on",
             "or", "the", "to", "was", "what", "when", "who", "with"}


def tokenize(text):
    """Split text into lowercase words, dropping very common ones."""
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


def search(question, k=5):
    """Hybrid search: combine meaning (FAISS) with exact words (BM25)."""
    index, chunks = load_store()
    if not chunks:
        return []

    # Ranking 1: every chunk, ordered by closeness in meaning
    scores, ids = index.search(embed([question]), len(chunks))
    semantic = [int(i) for i in ids[0] if i != -1]
    similarity = {int(i): float(s) for s, i in zip(scores[0], ids[0])}

    # Ranking 2: only chunks that share a word with the question
    documents = [tokenize(c["text"]) for c in chunks]
    words = tokenize(question)
    keyword_scores = BM25Okapi(documents).get_scores(words)
    matches = [i for i, d in enumerate(documents) if set(words) & set(d)]
    keyword = sorted(matches, key=lambda i: keyword_scores[i], reverse=True)

    # Reciprocal rank fusion: a high place in either list earns points
    points = {}
    for ranking in (semantic, keyword):
        for place, i in enumerate(ranking, start=1):
            points[i] = points.get(i, 0) + 1 / (60 + place)

    best = sorted(points, key=points.get, reverse=True)[:k]
    return [{**chunks[i], "score": similarity[i]} for i in best]


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "add":
        print("Chunks added:", add_document(sys.argv[2]))
    elif command == "delete":
        print("Deleted:", delete_document(sys.argv[2]))
    elif command == "list":
        print(sorted({c["document"] for c in load_store()[1]}))
    elif command == "search":
        for r in search(sys.argv[2]):
            print(f"\n--- score {r['score']:.3f}, {r['document']}, page {r['page']} ---")
            print(r["text"])
    else:
        print("Use: add <path> | delete <name> | list | search <question>")
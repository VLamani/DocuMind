import json

from app.embeddings.embedding_model import embed
from app.vectorstore.faiss_store import load_store, search

QUESTIONS_PATH = "tests/questions.json"


def semantic_only(question, k):
    index, chunks = load_store()
    _, ids = index.search(embed([question]), k)
    return [chunks[i] for i in ids[0] if i != -1]


def normalize(text):
    return " ".join(text.lower().split())


def is_relevant(chunk, item):
    """A chunk is relevant if it is from the right file and holds the evidence."""
    return (chunk["document"] == item["document"]
            and normalize(item["evidence"]) in normalize(chunk["text"]))


def evaluate(retrieve, items, chunks, k):
    hits, precision, recall, rank = 0, 0, 0, 0
    misses = []
    for item in items:
        total = sum(is_relevant(c, item) for c in chunks)
        found = [is_relevant(c, item) for c in retrieve(item["question"], k)]
        if any(found):
            hits += 1
            rank += 1 / (found.index(True) + 1)
        else:
            misses.append(item["question"])
        precision += sum(found) / k
        recall += sum(found) / total
    n = len(items)
    return hits / n, precision / n, recall / n, rank / n, misses


if __name__ == "__main__":
    with open(QUESTIONS_PATH, encoding="utf-8-sig") as file:
        items = json.load(file)
    chunks = load_store()[1]

    # Skip questions whose evidence is not in the index at all
    usable = []
    for item in items:
        if any(is_relevant(c, item) for c in chunks):
            usable.append(item)
        else:
            print("Skipped, evidence not found:", item["question"])
    if not usable:
        raise SystemExit("No usable questions. Check tests/questions.json")

    print(f"Questions: {len(usable)}")
    for k in (1, 3, 5):
        for name, retrieve in (("semantic", semantic_only), ("hybrid", search)):
            hit, precision, recall, mrr, misses = evaluate(retrieve, usable, chunks, k)
            print(f"k={k} {name:8}  hit={hit:.2f}  precision={precision:.2f}  "
                  f"recall={recall:.2f}  mrr={mrr:.2f}")
    print("\nMissed by hybrid at k=5:", misses or "none")
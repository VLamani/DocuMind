import sys

from sentence_transformers import SentenceTransformer

from app.ingestion.pdf_loader import load_pdf
from app.ingestion.chunking import build_chunks

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)


def embed(texts):
    return model.encode(texts, normalize_embeddings=True)


if __name__ == "__main__":
    chunks = build_chunks(load_pdf(sys.argv[1]))
    question = sys.argv[2]

    chunk_vectors = embed([c["text"] for c in chunks])
    question_vector = embed([question])[0]
    print("Shape:", chunk_vectors.shape)

    scores = chunk_vectors @ question_vector
    for i in scores.argsort()[::-1][:3]:
        print(f"\n--- score {scores[i]:.3f}, page {chunks[i]['page']} ---")
        print(chunks[i]["text"][:300])
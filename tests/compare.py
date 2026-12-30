import csv
import json
import time

from app.llm.hosted_llm import generate as gemini
from app.llm.ollama_llm import generate as ollama
from app.rag.rag_pipeline import SYSTEM
from app.vectorstore.faiss_store import search

with open("tests/questions.json", encoding="utf-8-sig") as file:
    items = json.load(file)

rows = []
for item in items:
    question = item["question"]
    context = "\n\n".join(
        f"[{c['document']}, page {c['page']}]\n{c['text']}" for c in search(question)
    )
    prompt = f"Context:\n{context}\n\nQuestion: {question}"

    for name, generate in (("gemini", gemini), ("ollama", ollama)):
        start = time.perf_counter()
        try:
            text, tokens = generate(SYSTEM, prompt)
        except RuntimeError as error:
            text, tokens = f"ERROR: {error}", {}
        seconds = round(time.perf_counter() - start, 1)
        rows.append([question, name, seconds, tokens.get("input"),
                     tokens.get("output"), text])
        print(f"{name:7} {seconds:6}s  {question[:50]}")
    time.sleep(5)  # stay within the hosted API's rate limit

with open("tests/results.csv", "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.writer(file)
    writer.writerow(["question", "model", "seconds", "input", "output", "answer"])
    writer.writerows(rows)

for name in ("gemini", "ollama"):
    times = [r[2] for r in rows if r[1] == name and not r[5].startswith("ERROR")]
    if times:
        print(f"{name}: average {sum(times) / len(times):.1f}s over {len(times)} answers")
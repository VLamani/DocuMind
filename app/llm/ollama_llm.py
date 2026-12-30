import os

import requests

MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")


def generate(system, user):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "options": {"temperature": 0, "num_ctx": 4096},
    }
    try:
        response = requests.post(URL, json=payload, timeout=280)
        response.raise_for_status()
    except requests.RequestException as error:
        raise RuntimeError(f"Ollama request failed: {error}")

    data = response.json()
    tokens = {"input": data.get("prompt_eval_count"),
              "output": data.get("eval_count")}
    return data["message"]["content"], tokens
# DocuMind

Ask questions about your PDF documents and get answers with page references.

DocuMind is a retrieval-augmented generation (RAG) application. It can use a hosted model (Gemini) or a local model (llama3.2:3b through Ollama).

## Features

- Upload, list and delete multiple PDFs; duplicate files are skipped
- Page-aware text extraction, cleaning and chunking (500 characters, 150 overlap)
- Hybrid search: FAISS (meaning) and BM25 (exact words), merged with reciprocal rank fusion
- Answers limited to retrieved context, with source passages
- FastAPI backend and Streamlit chat interface

## Architecture

    PDF -> extract -> clean -> chunk -> embed -> FAISS + metadata (JSON)
    Question -> hybrid search -> prompt -> LLM -> answer + sources
    Streamlit -> FastAPI -> pipeline

## Tech stack

Python, PyMuPDF, Sentence Transformers (all-MiniLM-L6-v2), FAISS, rank-bm25, Gemini API, Ollama, FastAPI, Streamlit, Docker

## Setup

Create a `.env` file:

    GEMINI_API_KEY=your_key_here
    GEMINI_MODEL=gemini-3.5-flash-lite
    LLM_PROVIDER=gemini

Set `LLM_PROVIDER=ollama` to use the local model (first run `ollama pull llama3.2:3b`).

### Run with Docker

    docker compose up --build

Open http://localhost:8501

### Run without Docker (Windows PowerShell)

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python -m uvicorn app.main:app --port 8001

In a second terminal:

    python -m streamlit run frontend\streamlit_app.py --server.address localhost

## Evaluation

Tested on a small set of 10 questions, so treat the figures as indicative.

Retrieval (hybrid search):

| Chunk size | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---|---|---|---|
| 800 | 0.40 | 0.90 | 0.90 | 0.63 |
| 500 | 0.80 | 0.80 | 0.90 | 0.82 |

At 500 characters, semantic-only search reached a Hit@5 of 0.70.

Models (same retrieved context):

| Measure | Gemini | llama3.2:3b (local) |
|---|---|---|
| Answered when the answer was retrieved | 9 of 9 | 8 of 9 |
| Answers that included citations | 9 of 9 | 4 of 8 |
| Average response time | 3.8 s | 20.8 s |

## Limitations

- Scanned PDFs are not supported (no OCR)
- Tables are extracted as plain lines, which can hurt retrieval
- Each question is answered on its own, without conversation memory
- No login, so run it only on your own computer
- With Gemini, retrieved text is sent to Google

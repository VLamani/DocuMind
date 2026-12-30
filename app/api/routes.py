import tempfile
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.rag.rag_pipeline import NOT_FOUND, answer
from app.vectorstore.faiss_store import add_document, delete_document, load_store

UPLOAD_DIR = Path("data/uploads")
MAX_BYTES = 20 * 1024 * 1024  # 20 MB

router = APIRouter()
index_lock = threading.Lock()  # only one change to the index at a time


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@router.get("/documents")
def list_documents():
    with index_lock:
        chunks = load_store()[1]
    return {"documents": sorted({c["document"] for c in chunks})}


@router.post("/documents")
def upload_document(file: UploadFile):
    name = Path(file.filename).name
    data = file.file.read(MAX_BYTES + 1)

    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 20 MB")
    if not name.lower().endswith(".pdf") or not data.startswith(b"%PDF"):
        raise HTTPException(400, "Only PDF files are accepted")

    with index_lock, tempfile.TemporaryDirectory() as folder:
        temp_path = Path(folder) / name
        temp_path.write_bytes(data)
        try:
            added = add_document(temp_path)
        except Exception as error:
            raise HTTPException(400, str(error))
        if added:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            (UPLOAD_DIR / name).write_bytes(data)

    return {"document": name, "chunks_added": added}


@router.delete("/documents/{name}")
def remove_document(name: str):
    with index_lock:
        if not delete_document(name):
            raise HTTPException(404, "Document not found")
        (UPLOAD_DIR / Path(name).name).unlink(missing_ok=True)
    return {"deleted": name}


@router.post("/ask")
def ask(body: Question):
    try:
        text, chunks, tokens = answer(body.question)
    except RuntimeError as error:
        raise HTTPException(502, str(error))

        sources = [] if "I could not find" in text else [
        {"document": c["document"], "page": c["page"], "text": c["text"]}
        for c in chunks
    ]
    return {"answer": text, "sources": sources, "tokens": tokens}
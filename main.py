import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

import rag
from parsers import parse_document

app = FastAPI()
documents = {}


@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.post("/upload")
def upload(file: UploadFile):
    try:
        text = parse_document(file.filename, file.file.read()).text
    except Exception as exc:
        raise HTTPException(
            400, "Use a readable TXT, Markdown, PDF or DOCX file."
        ) from exc
    if not text:
        raise HTTPException(400, "No readable text found.")
    documents[file.filename] = text
    return {"files": list(documents)}


class Query(BaseModel):
    question: str


@app.post("/ask")
def ask(query: Query):
    question = query.question.strip()
    if not question or not documents:
        raise HTTPException(400, "Upload a document and enter a question.")
    hits = rag.search(documents.copy(), question)
    if hits and not os.getenv("GEMINI_API_KEY"):
        result = "Search only. Set GEMINI_API_KEY to generate answers."
    else:
        try:
            result = rag.answer(question, hits)
        except Exception as exc:
            raise HTTPException(
                502, "Gemini failed. Check your key, model and connection."
            ) from exc
    return {"answer": result, "passages": hits}

import os
import shutil

from fastapi import FastAPI, UploadFile

from app.classifier import classify_complexity
from app.config import settings
from app.retrieval import get_store
from app.schemas import AskRequest, AskResponse, UploadResponse
from app.tier1_factual import answer_factual
from app.tier2_multihop import answer_multihop
from app.tier3_synthesis import answer_synthesis

app = FastAPI(title="Adaptive Multi-Agent Doc Analysis")

_TIERS = {1: answer_factual, 2: answer_multihop, 3: answer_synthesis}


@app.post("/documents/upload", response_model=UploadResponse)
def upload_document(file: UploadFile) -> UploadResponse:
    os.makedirs(settings.upload_dir, exist_ok=True)
    dest = os.path.join(settings.upload_dir, file.filename)
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)
    chunks = get_store().ingest(dest)
    return UploadResponse(filename=file.filename, chunks_indexed=chunks)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    tier = classify_complexity(req.question)
    result = _TIERS[tier](req.question)
    return AskResponse(tier=tier, **result)

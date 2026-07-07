from pydantic import BaseModel


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    tier: int
    sources: list[str]
    llm_calls: int


class UploadResponse(BaseModel):
    filename: str
    chunks_indexed: int

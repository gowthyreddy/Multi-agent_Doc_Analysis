"""FAISS-backed document store: ingest files, retrieve relevant chunks."""
import os

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings

def _text_loader(path: str) -> TextLoader:
    return TextLoader(path, encoding="utf-8")


_LOADERS = {".pdf": PyPDFLoader, ".txt": _text_loader, ".md": _text_loader}


class DocStore:
    def __init__(self, index_dir: str = settings.faiss_index_dir):
        self.index_dir = index_dir
        self.embeddings = OllamaEmbeddings(
            model=settings.ollama_embed_model, base_url=settings.ollama_base_url
        )
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        self._store: FAISS | None = None
        if os.path.exists(os.path.join(index_dir, "index.faiss")):
            self._store = FAISS.load_local(
                index_dir, self.embeddings, allow_dangerous_deserialization=True
            )

    def ingest(self, file_path: str, batch_size: int = 64) -> int:
        ext = os.path.splitext(file_path)[1].lower()
        loader_cls = _LOADERS.get(ext, _text_loader)
        docs = loader_cls(file_path).load()
        chunks = self.splitter.split_documents(docs)
        # Ollama's embed endpoint fails on very large single batches
        # (its tokenizer subprocess dies) — feed it in small batches instead.
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            if self._store is None:
                self._store = FAISS.from_documents(batch, self.embeddings)
            else:
                self._store.add_documents(batch)
        os.makedirs(self.index_dir, exist_ok=True)
        self._store.save_local(self.index_dir)
        return len(chunks)

    def retrieve(self, query: str, k: int = 4) -> list[Document]:
        if self._store is None:
            return []
        return self._store.similarity_search(query, k=k)


_store: DocStore | None = None


def get_store() -> DocStore:
    global _store
    if _store is None:
        _store = DocStore()
    return _store

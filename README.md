# Multi-Agent Document Analysis

An **adaptive-cost** document question-answering system. Instead of running every
question through the same expensive LLM pipeline, it first estimates the
question's complexity and routes it to the cheapest pipeline that can answer it —
saving cost on easy questions while keeping full reasoning power for hard ones.

Runs fully local on [Ollama](https://ollama.com/) — no external API keys required.

## How it works

```
question ──► complexity classifier ──► tier 1 / tier 2 / tier 3 ──► answer
                (one embedding,          (adaptive cost)
                 no LLM call)
```

### 1. Complexity classifier (`app/classifier.py`)

A logistic-regression model over question embeddings predicts the tier. It needs
only a single embedding lookup — no LLM call — so routing is nearly free. If no
trained model is present it falls back to nearest-anchor cosine similarity, so the
system works with zero training.

### 2. Three answer tiers

| Tier | Question type | Pipeline | LLM calls |
|------|---------------|----------|-----------|
| **1 — Factual** | "What is X?", single-fact lookup | FAISS retrieval → answer | 1 |
| **2 — Multi-hop** | "How does X relate to Y?" | ReAct agent (reason + retrieve, iterative) | 2–4 |
| **3 — Synthesis** | "Compare / critique / summarize across the document" | planner → retrieval → draft → critic/refine | 3 |

### 3. Retrieval (`app/retrieval.py`)

Documents (PDF / TXT / MD) are chunked, embedded, and stored in a
[FAISS](https://github.com/facebookresearch/faiss) index for similarity search.

### 4. Evaluation (`app/evaluation.py`)

Answer quality is scored offline with [DeepEval](https://github.com/confident-ai/deepeval)
— faithfulness, answer relevancy, and contextual precision — using the same local
model as judge.

## Stack

- **FastAPI** + **Pydantic** — API and structured I/O
- **LangChain** / **LangGraph** — retrieval and the ReAct agent
- **FAISS** — vector store
- **Ollama** — local chat + embedding models
- **scikit-learn** — the complexity classifier
- **DeepEval** — answer-quality metrics
- **LangSmith** — request tracing (optional)

## Setup

### 1. Install Ollama and pull the models

```bash
ollama pull qwen2.5:7b-instruct   # chat model
ollama pull nomic-embed-text      # embedding model
```

### 2. Install Python dependencies

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on Unix)
pip install -r requirements.txt
```

### 3. Configure

```bash
cp .env.example .env              # defaults point at a local Ollama instance
```

## Usage

### Run the API

```bash
uvicorn app.main:app --reload
```

Interactive docs at `http://localhost:8000/docs`.

**Upload a document:**

```bash
curl -X POST http://localhost:8000/documents/upload -F "file=@your_doc.pdf"
```

**Ask a question** (the tier is chosen automatically):

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Summarize the key arguments in the document."}'
```

Response:

```json
{
  "answer": "...",
  "tier": 3,
  "sources": ["your_doc.pdf"],
  "llm_calls": 3
}
```

## Training the classifier

The classifier ships with an anchor-based fallback, but a trained model routes
more accurately. To train one:

```bash
python scripts/generate_classifier_data.py 50   # generate labeled questions
python scripts/train_classifier.py              # fit + save data/classifier.joblib
```

## Evaluation

```bash
python scripts/generate_eval_set.py 10          # build a Q/A eval set from ingested docs
python scripts/run_eval.py                       # run pipeline + score with DeepEval
```

## Project layout

```
app/
  main.py            FastAPI app — /documents/upload, /ask
  classifier.py      complexity classifier (trained model + anchor fallback)
  retrieval.py       FAISS document store
  tier1_factual.py   single retrieval + one LLM call
  tier2_multihop.py  ReAct retrieval agent
  tier3_synthesis.py planner → retrieval → draft → critic
  evaluation.py      DeepEval scoring
  llm.py / config.py / schemas.py
scripts/
  generate_classifier_data.py / train_classifier.py
  generate_eval_set.py / run_eval.py
tests/
```

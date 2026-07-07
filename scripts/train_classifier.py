"""Train the complexity classifier: logistic regression on question embeddings.

Reads data/classifier_train.jsonl, embeds each question with the same Ollama
model used at inference, fits a LogisticRegression, and saves it to
data/classifier.joblib. Reports held-out accuracy.

Usage: python scripts/train_classifier.py
"""
import json

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from app.classifier import MODEL_PATH, _get_embeddings

TRAIN_PATH = "data/classifier_train.jsonl"


def main() -> None:
    with open(TRAIN_PATH, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    questions = [r["question"] for r in rows]
    tiers = np.array([r["tier"] for r in rows])

    print(f"Embedding {len(questions)} questions...")
    X = np.array(_get_embeddings().embed_documents(questions))

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, tiers, test_size=0.25, random_state=0, stratify=tiers
    )
    clf = LogisticRegression(max_iter=1000, C=10.0)
    clf.fit(X_tr, y_tr)
    print(f"held-out accuracy: {clf.score(X_te, y_te):.3f}")

    # refit on all data before saving — no reason to waste the held-out rows
    clf.fit(X, tiers)
    joblib.dump(clf, MODEL_PATH)
    print(f"saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()

import re
import unicodedata
import json
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

# ─── Pré-processamento (mesmo do notebook) ────────────────────────────────────

def preprocess(text: str) -> str:
    text = str(text).upper()
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", errors="ignore").decode("ascii")
    text = re.sub(r"[*_/\\|]", " ", text)
    text = re.sub(r"\b\d{3,}\b", "", text)
    text = re.sub(r"[^A-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ─── Modelos globais (carregados uma vez no startup) ──────────────────────────

models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carrega os modelos ao iniciar e liberta memória ao encerrar."""
    print("Carregando modelos...")

    # TF-IDF
    try:
        models["tfidf"] = joblib.load("models/tfidf_classifier.joblib")
        print("  TF-IDF carregado")
    except FileNotFoundError:
        print("  AVISO: models/tfidf_classifier.joblib não encontrado")

    # Embeddings (sentence-transformers + anchors)
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity

        with open("models/anchor_embeddings.json") as f:
            anchor_data = json.load(f)

        models["embedder"] = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        models["anchor_labels"] = anchor_data["labels"]
        models["anchor_matrix"] = np.array(anchor_data["embeddings"])
        models["cosine_similarity"] = cosine_similarity
        print("  Embeddings carregados")
    except Exception as e:
        print(f"  AVISO: embeddings não carregados — {e}")

    print("Pronto!")
    yield
    models.clear()


# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Expense Categorization API",
    description=(
        "Classifica descrições de transações bancárias em categorias de despesa.\n\n"
        "**Categorias:** Alimentação, Transporte, Moradia, Saúde, Lazer, Compras, Serviços, Outros\n\n"
        "**Modelos disponíveis:**\n"
        "- `tfidf` — TF-IDF + Logistic Regression (rápido, F1=0.83)\n"
        "- `embeddings` — Sentence Embeddings + Cosine Similarity (zero-shot, F1=0.51)"
    ),
    version="1.0.0",
    lifespan=lifespan,
)

CONFIDENCE_THRESHOLD = 0.35


# ─── Schemas ──────────────────────────────────────────────────────────────────

class TransactionIn(BaseModel):
    description: str = Field(
        ...,
        min_length=2,
        max_length=200,
        examples=["UBER*EATS SAO PAULO 1234"],
        description="Descrição da transação (tal como aparece no extrato bancário)"
    )

class TransactionOut(BaseModel):
    description: str
    description_clean: str
    category: str
    confidence: float
    low_confidence: bool
    model: str

class BatchIn(BaseModel):
    transactions: list[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        examples=[["PINGO DOCE ALMADA", "NETFLIX PORTUGAL", "HOSPITAL CUF"]],
        description="Lista de descrições (máx. 100 por pedido)"
    )

class BatchOut(BaseModel):
    total: int
    model: str
    results: list[TransactionOut]


# ─── Lógica de classificação ──────────────────────────────────────────────────

def classify_tfidf(description: str) -> TransactionOut:
    if "tfidf" not in models:
        raise HTTPException(status_code=503, detail="Modelo TF-IDF não disponível.")

    pipeline = models["tfidf"]
    clean = preprocess(description)
    category = pipeline.predict([clean])[0]
    proba = pipeline.predict_proba([clean])[0]
    confidence = float(proba.max())

    return TransactionOut(
        description=description,
        description_clean=clean,
        category=category,
        confidence=round(confidence, 4),
        low_confidence=confidence < CONFIDENCE_THRESHOLD,
        model="tfidf",
    )


def classify_embeddings(description: str) -> TransactionOut:
    if "embedder" not in models:
        raise HTTPException(status_code=503, detail="Modelo de embeddings não disponível.")

    clean = preprocess(description)
    emb = models["embedder"].encode([clean], normalize_embeddings=True)
    sims = models["cosine_similarity"](emb, models["anchor_matrix"])[0]
    idx = int(sims.argmax())
    category = models["anchor_labels"][idx]
    confidence = float(sims[idx])

    return TransactionOut(
        description=description,
        description_clean=clean,
        category=category,
        confidence=round(confidence, 4),
        low_confidence=confidence < CONFIDENCE_THRESHOLD,
        model="embeddings",
    )


def classify_one(description: str, model: str) -> TransactionOut:
    if model == "tfidf":
        return classify_tfidf(description)
    return classify_embeddings(description)


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/", tags=["Info"])
def root():
    """Verifica se a API está online e que modelos estão carregados."""
    return {
        "status": "online",
        "models_loaded": {
            "tfidf": "tfidf" in models,
            "embeddings": "embedder" in models,
        },
    }


@app.get("/health", tags=["Info"])
def health():
    return {"status": "ok"}


@app.post("/classify", response_model=TransactionOut, tags=["Classificação"])
def classify(
    body: TransactionIn,
    model: Literal["tfidf", "embeddings"] = Query(
        default="tfidf",
        description="Modelo a usar para classificação"
    ),
):
    """
    Classifica **uma** transação bancária.

    - `model=tfidf` (padrão) — mais rápido e preciso para este domínio
    - `model=embeddings` — zero-shot, multilingual nativo
    """
    return classify_one(body.description, model)


@app.post("/classify-batch", response_model=BatchOut, tags=["Classificação"])
def classify_batch(
    body: BatchIn,
    model: Literal["tfidf", "embeddings"] = Query(
        default="tfidf",
        description="Modelo a usar para classificação"
    ),
):
    """
    Classifica uma **lista** de transações de uma vez (máx. 100).

    Útil para processar um extrato bancário completo.
    """
    results = [classify_one(desc, model) for desc in body.transactions]
    return BatchOut(
        total=len(results),
        model=model,
        results=results,
    )
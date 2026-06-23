"""API de analise de sentimento PT-BR (FastAPI).

Subir local:
    uvicorn app:app --reload
Docs interativas em http://127.0.0.1:8000/docs
"""
from pathlib import Path

from fastapi import FastAPI, HTTPException
from joblib import load
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent / "models" / "sentimento.joblib"

app = FastAPI(
    title="Sentimento PT-BR",
    description="Classifica o sentimento (positivo/negativo) de textos em portugues.",
    version="1.0.0",
)

_modelo = None


def get_modelo():
    global _modelo
    if _modelo is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=503, detail="Modelo nao treinado. Rode 'python train.py'.")
        _modelo = load(MODEL_PATH)
    return _modelo


class Entrada(BaseModel):
    texto: str = Field(..., min_length=1, examples=["O atendimento foi excelente!"])


class Saida(BaseModel):
    sentimento: str
    confianca: float
    probabilidades: dict[str, float]


@app.get("/")
def raiz():
    return {
        "servico": "Sentimento PT-BR",
        "versao": "1.0.0",
        "uso": 'POST /prever  {"texto": "..."}',
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "ok", "modelo_carregado": MODEL_PATH.exists()}


@app.post("/prever", response_model=Saida)
def prever(entrada: Entrada):
    modelo = get_modelo()
    classes = list(modelo.classes_)
    probs = modelo.predict_proba([entrada.texto])[0]
    idx = int(probs.argmax())
    return Saida(
        sentimento=classes[idx],
        confianca=round(float(probs[idx]), 4),
        probabilidades={c: round(float(p), 4) for c, p in zip(classes, probs)},
    )

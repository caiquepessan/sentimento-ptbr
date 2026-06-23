"""Classifica o sentimento de um texto pela linha de comando.

Uso:
    python predict.py "esse produto e otimo, recomendo"
"""
import sys
from pathlib import Path

from joblib import load

# Console do Windows costuma ser cp1252 e quebra com emoji/acentos; forca UTF-8.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

MODEL_PATH = Path(__file__).resolve().parent / "models" / "sentimento.joblib"


def prever(texto: str) -> dict:
    if not MODEL_PATH.exists():
        raise SystemExit("Modelo nao encontrado. Rode 'python train.py' primeiro.")
    modelo = load(MODEL_PATH)
    classes = list(modelo.classes_)
    probs = modelo.predict_proba([texto])[0]
    idx = int(probs.argmax())
    return {
        "sentimento": classes[idx],
        "confianca": round(float(probs[idx]), 4),
        "probabilidades": {c: round(float(p), 4) for c, p in zip(classes, probs)},
    }


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('Uso: python predict.py "seu texto aqui"')
    r = prever(" ".join(sys.argv[1:]))
    emoji = "😊" if r["sentimento"] == "positivo" else "☹️"
    print(f'{emoji}  {r["sentimento"].upper()}  ({r["confianca"] * 100:.1f}%)')
    print(r["probabilidades"])


if __name__ == "__main__":
    main()

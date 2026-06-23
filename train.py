"""Treina o classificador de sentimento PT-BR e salva o modelo + as metricas.

Pipeline: TF-IDF de palavras (1-2 grams) + de caracteres (3-5) -> Regressao Logistica.
Os n-grams de caractere ajudam com giria e erro de digitacao, comuns em PT-BR.

Uso:
    python train.py
"""
import json
from pathlib import Path

import pandas as pd
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "reviews.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "sentimento.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

RANDOM_STATE = 42


def carregar_dados(caminho: Path) -> pd.DataFrame:
    df = pd.read_csv(caminho)
    df = df.dropna(subset=["texto", "sentimento"])
    df["texto"] = df["texto"].astype(str).str.strip()
    return df[df["texto"].str.len() > 0]


def construir_pipeline() -> Pipeline:
    return Pipeline([
        ("features", FeatureUnion([
            ("palavras", TfidfVectorizer(
                strip_accents="unicode", ngram_range=(1, 2),
                sublinear_tf=True, min_df=1,
            )),
            ("chars", TfidfVectorizer(
                strip_accents="unicode", analyzer="char_wb", ngram_range=(3, 5),
                sublinear_tf=True, min_df=2,
            )),
        ])),
        ("clf", LogisticRegression(
            max_iter=1000, C=8.0, class_weight="balanced", random_state=RANDOM_STATE,
        )),
    ])


def main() -> None:
    df = carregar_dados(DATA)
    labels = sorted(df["sentimento"].unique())

    # 1) Validacao cruzada (5-fold) -> estimativa robusta para dataset pequeno
    cv_acc = cross_val_score(construir_pipeline(), df["texto"], df["sentimento"], cv=5, scoring="accuracy")
    cv_f1 = cross_val_score(construir_pipeline(), df["texto"], df["sentimento"], cv=5, scoring="f1_macro")

    # 2) Split de validacao -> relatorio detalhado por classe
    X_train, X_test, y_train, y_test = train_test_split(
        df["texto"], df["sentimento"],
        test_size=0.2, stratify=df["sentimento"], random_state=RANDOM_STATE,
    )
    pipe = construir_pipeline().fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, pos_label="positivo")

    print(f"\nExemplos: {len(df)}  ({labels})")
    print(f"Validacao cruzada 5-fold:  acuracia={cv_acc.mean():.3f} +/- {cv_acc.std():.3f}   f1_macro={cv_f1.mean():.3f}")
    print(f"Holdout (20%):             acuracia={acc:.3f}   f1_positivo={f1:.3f}\n")
    print(classification_report(y_test, y_pred, digits=3))
    print(f"Matriz de confusao (linhas=real, colunas=previsto) {labels}:")
    print(confusion_matrix(y_test, y_pred, labels=labels))

    # 3) Modelo final treinado em TODOS os dados (para producao/API)
    modelo_final = construir_pipeline().fit(df["texto"], df["sentimento"])
    MODEL_DIR.mkdir(exist_ok=True)
    dump(modelo_final, MODEL_PATH)
    METRICS_PATH.write_text(
        json.dumps({
            "exemplos": int(len(df)),
            "cv_acuracia": round(float(cv_acc.mean()), 4),
            "cv_acuracia_std": round(float(cv_acc.std()), 4),
            "cv_f1_macro": round(float(cv_f1.mean()), 4),
            "holdout_acuracia": round(float(acc), 4),
            "holdout_f1_positivo": round(float(f1), 4),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nModelo salvo em {MODEL_PATH}")


if __name__ == "__main__":
    main()

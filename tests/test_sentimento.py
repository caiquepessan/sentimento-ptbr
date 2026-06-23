"""Testes do classificador e da API. Requer o modelo treinado (python train.py)."""
import pytest
from fastapi.testclient import TestClient

import app as app_module
import predict

CASOS_POSITIVOS = [
    "Adorei esse produto, recomendo demais!",
    "Atendimento excelente e entrega super rapida.",
    "Simplesmente maravilhoso, melhor compra do ano.",
]
CASOS_NEGATIVOS = [
    "Pessimo, quebrou no primeiro dia de uso.",
    "Nao gostei, veio com defeito e demorou pra chegar.",
    "Horrivel, dinheiro jogado fora, nao recomendo.",
]


@pytest.mark.parametrize("texto", CASOS_POSITIVOS)
def test_positivos(texto):
    assert predict.prever(texto)["sentimento"] == "positivo"


@pytest.mark.parametrize("texto", CASOS_NEGATIVOS)
def test_negativos(texto):
    assert predict.prever(texto)["sentimento"] == "negativo"


def test_probabilidades_somam_um():
    r = predict.prever("produto muito bom")
    assert abs(sum(r["probabilidades"].values()) - 1.0) < 1e-6
    assert 0.0 <= r["confianca"] <= 1.0


def test_api_prever_positivo():
    client = TestClient(app_module.app)
    resp = client.post("/prever", json={"texto": "Simplesmente maravilhoso, amei!"})
    assert resp.status_code == 200
    assert resp.json()["sentimento"] == "positivo"


def test_api_validacao_texto_vazio():
    client = TestClient(app_module.app)
    assert client.post("/prever", json={"texto": ""}).status_code == 422


def test_api_health():
    client = TestClient(app_module.app)
    assert client.get("/health").status_code == 200

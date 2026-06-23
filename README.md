# Sentimento PT-BR

Análise de sentimento (positivo/negativo) para textos em **português do Brasil**.
Treinado do zero com scikit-learn e servido por uma API FastAPI. Tudo local, sem chamar API de terceiros.

[![CI](https://github.com/caiquepessan/sentimento-ptbr/actions/workflows/ci.yml/badge.svg)](https://github.com/caiquepessan/sentimento-ptbr/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

## Resultados

Modelo: TF-IDF de palavras (1-2 grams) **+** de caracteres (3-5) alimentando uma Regressão Logística.
Os n-grams de caractere ajudam com gírias e erros de digitação, comuns em avaliações reais.

| Métrica | Valor |
|---|---|
| Acurácia (validação cruzada 5-fold) | **86,0% ± 2,4%** |
| F1-macro (5-fold) | 0,860 |
| Acurácia (holdout 20%) | 84,8% |

> As métricas saem do próprio `train.py` e ficam salvas em `models/metrics.json`.

## Sumário

- [Instalação](#instalação)
- [Como usar](#como-usar)
- [Exemplos](#exemplos)
- [Dataset](#dataset)
- [Como funciona](#como-funciona)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Limitações](#limitações)
- [Próximos passos](#próximos-passos)
- [Licença](#licença)

## Instalação

Requer Python 3.10+ (testado no 3.12 e 3.14).

```bash
git clone https://github.com/caiquepessan/sentimento-ptbr.git
cd sentimento-ptbr

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

pip install -r requirements.txt
```

## Como usar

### 1. Treinar o modelo

```bash
python train.py
```

Mostra as métricas (validação cruzada + holdout + matriz de confusão) e salva o modelo em `models/sentimento.joblib`.

### 2. Prever pela linha de comando

```bash
python predict.py "o atendimento foi excelente, recomendo demais"
```

### 3. Subir a API

```bash
uvicorn app:app --reload
```

Documentação interativa (Swagger) em `http://127.0.0.1:8000/docs`.

Exemplo de chamada:

```bash
curl -X POST http://127.0.0.1:8000/prever \
  -H "Content-Type: application/json" \
  -d "{\"texto\": \"o produto chegou rápido e funciona muito bem\"}"
```

Resposta:

```json
{
  "sentimento": "positivo",
  "confianca": 0.94,
  "probabilidades": { "negativo": 0.06, "positivo": 0.94 }
}
```

| Rota | Método | Descrição |
|---|---|---|
| `/` | GET | Info do serviço |
| `/health` | GET | Status e se o modelo está carregado |
| `/prever` | POST | Recebe `{"texto": "..."}` e devolve o sentimento |

## Exemplos

Saída real do `predict.py`:

```
"esse filme é simplesmente incrível, melhor do ano!"   ->  POSITIVO (96,7%)
"não gostei nem um pouco, veio com defeito"             ->  NEGATIVO (97,5%)
"demorou mas no fim valeu a pena"                       ->  POSITIVO (64,2%)
```

## Dataset

`data/reviews.csv` traz **394 avaliações** rotuladas (198 positivas, 196 negativas), curadas em 8 domínios para dar variedade: e-commerce, comida/delivery, apps e jogos, atendimento, entretenimento, viagens, beleza/saúde e cotidiano (bem informal, com gírias). Inclui casos difíceis de propósito: negação, intensificadores e ironia leve.

É um dataset inicial pensado para o MVP rodar offline e de forma reprodutível. Para produção, vale trocar por um corpus maior (por exemplo reviews da Olist ou da B2W).

## Como funciona

```
texto  ->  TF-IDF (palavras 1-2 + caracteres 3-5)  ->  Regressão Logística  ->  positivo / negativo + probabilidade
```

- **Sem remover a negação**: uso bigramas de palavra, então "não gostei" vira um sinal próprio, em vez de jogar fora o "não".
- `strip_accents="unicode"`: "ótimo" e "otimo" contam como a mesma coisa.
- `class_weight="balanced"`: robusto a pequenas diferenças entre as classes.
- O modelo final é treinado em **todos** os dados; as métricas vêm de validação cruzada e de um holdout de 20%.

## Estrutura do projeto

```
sentimento-ptbr/
├── data/
│   └── reviews.csv          # dataset rotulado (394 exemplos)
├── models/                  # modelo treinado, gerado por train.py (gitignored)
├── tests/
│   └── test_sentimento.py   # testes do modelo e da API
├── train.py                 # treina, avalia e salva o modelo
├── predict.py               # predição pela linha de comando
├── app.py                   # API FastAPI
├── requirements.txt
└── .github/workflows/ci.yml # treina e roda os testes a cada push
```

## Limitações

- **Dataset pequeno** (394 exemplos): acerta bem casos claros, mas pode errar em frases ambíguas.
- **Dupla negação e ironia**: um modelo TF-IDF não entende contexto profundo. Frase como "não é ruim não" pode confundir.
- **Binário**: só positivo/negativo, sem a classe "neutro".

## Próximos passos

- [ ] Adicionar a classe **neutro** (3 classes).
- [ ] Treinar com um dataset maior e real (Olist, B2W).
- [ ] Versão com **DistilBERT** (transformer) para comparar com o baseline.
- [ ] `Dockerfile` e deploy da API.

## Licença

[MIT](LICENSE) © 2026 Caique Pessan

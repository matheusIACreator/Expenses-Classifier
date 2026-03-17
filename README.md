# 💳 Expense Categorization — Automatic Transaction Classifier

Classifica descrições de transações bancárias em 8 categorias de despesa, usando duas abordagens de NLP: **TF-IDF + Logistic Regression** e **Sentence Embeddings + Cosine Similarity**.

> Projeto desenvolvido como demonstração prática de NLP aplicado a dados financeiros — diretamente relevante para produtos de *AI accounting* e gestão de despesas pessoais.

---

## 🎯 Demo ao vivo

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://huggingface.co/spaces/mathmasago/expense-categorization)

---

## 📊 Resultados

| Modelo | Accuracy | F1 (weighted) | Requer treino | Multilingual |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | **0.84** | **0.83** | Sim | Não |
| Embeddings supervisionados | 0.76 | 0.76 | Sim | Sim |
| Embeddings zero-shot (anchors) | 0.51 | 0.51 | Não | Sim |

**Conclusão:** O TF-IDF vence neste domínio porque aprende tokens altamente discriminativos ("NETFLIX", "GALP", "PINGO DOCE"). Os embeddings semânticos são superiores em generalização cross-domain, mas num vocabulário tão específico como nomes de comerciantes, o TF-IDF é mais eficiente.

### Cross-validation (5-fold) — TF-IDF
```
F1 médio: 0.8311 ± 0.0293
Scores: [0.8204, 0.8435, 0.8728, 0.8355, 0.7833]
```

---

## 🗂️ Categorias

| Categoria | Exemplos de transações |
|---|---|
| 🍽️ Alimentação | PINGO DOCE, UBER EATS, MCDONALDS |
| 🚗 Transporte | UBER, GALP, METRO DE LISBOA, CP COMBOIOS |
| 🏠 Moradia | EDP COMERCIAL, AGUAS DE LISBOA, MEO RESIDENCIAL |
| 🏥 Saúde | FARMACIA WELLS, HOSPITAL CUF, DR CONSULTAS |
| 🎬 Lazer | NETFLIX, SPOTIFY, NOS CINEMAS, HOLMES PLACE |
| 🛍️ Compras | AMAZON, ZARA, FNAC, MERCADO LIVRE |
| 📱 Serviços | VODAFONE, GOOGLE ONE, MICROSOFT 365, DHL |
| 💼 Outros | MB WAY, PIX, TRANSFERENCIA BANCARIA |

---

## 🏗️ Arquitectura

```
Expenses-Categorization/
├── app.py                      # Demo Streamlit
├── main.py                     # API REST (FastAPI)
├── train.ipynb                 # Notebook de treino e análise
├── generate_dataset.py         # Gerador de dataset sintético
├── models/
│   ├── tfidf_classifier.joblib # Pipeline TF-IDF treinado
│   └── anchor_embeddings.json  # Embeddings dos anchors
├── figures/
│   ├── eda_overview.png
│   ├── cm_tfidf.png
│   ├── cm_embeddings.png
│   └── comparison.png
├── Dockerfile
├── requirements.txt
├── requirements-api.txt
└── .gitignore
```

---

## 🚀 Como correr localmente

### Pré-requisitos
- Python 3.12+
- Git

### Setup
```bash
git clone https://github.com/mathmasago/expense-categorization
cd expense-categorization

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac

pip install -r requirements.txt
```

### 1. Gerar o dataset
```bash
# Modo offline (sem LLM, instantâneo)
python generate_dataset.py --offline --samples 100

# Modo com API Anthropic (requer ANTHROPIC_API_KEY)
python generate_dataset.py --anthropic --samples 100

# Modo com Ollama local
python generate_dataset.py --ollama --model llama3.2
```

### 2. Treinar os modelos
```bash
jupyter notebook train.ipynb
# Corre todas as células — gera models/ e figures/
```

### 3. Demo Streamlit
```bash
streamlit run app.py
# Abre em http://localhost:8501
```

### 4. API REST
```bash
uvicorn main:app --reload
# Documentação em http://localhost:8000/docs
```

---

## 🔌 API

### `POST /classify`
Classifica uma transação.

```bash
curl -X POST "http://localhost:8000/classify?model=tfidf" \
  -H "Content-Type: application/json" \
  -d '{"description": "NETFLIX PORTUGAL 1234"}'
```

```json
{
  "description": "NETFLIX PORTUGAL 1234",
  "description_clean": "NETFLIX PORTUGAL",
  "category": "Lazer",
  "confidence": 0.7606,
  "low_confidence": false,
  "model": "tfidf"
}
```

### `POST /classify-batch`
Classifica um extrato completo (máx. 100 transações).

```bash
curl -X POST "http://localhost:8000/classify-batch" \
  -H "Content-Type: application/json" \
  -d '{"transactions": ["PINGO DOCE ALMADA", "UBER LISBOA", "SPOTIFY PREMIUM"]}'
```

**Query params:** `?model=tfidf` (padrão) ou `?model=embeddings`

---

## 🐳 Docker

```bash
docker build -t expense-categorization .
docker run -p 8000:8000 expense-categorization
```

---

## 🧠 Stack técnica

| Componente | Tecnologia |
|---|---|
| Classificação (principal) | scikit-learn — TF-IDF + Logistic Regression |
| Embeddings semânticos | sentence-transformers — `paraphrase-multilingual-MiniLM-L12-v2` |
| API REST | FastAPI + Pydantic |
| Demo | Streamlit |
| Dataset | Sintético — gerado via API Anthropic / Ollama / templates |
| Containerização | Docker |

---

## 📈 Análise dos resultados

### Onde o TF-IDF acerta bem
Categorias com vocabulário específico e consistente — **Lazer** (Netflix, Spotify), **Compras** (Amazon, Zara), **Transporte** (Uber, Galp) atingem F1 acima de 0.85.

### Onde o modelo tem mais dificuldade
**Outros** e **Serviços** têm F1 mais baixo (~0.50–0.60) porque as descrições são vagas ("MB WAY PAGAMENTO", "TRANSFERENCIA") e partilham vocabulário entre si.

### Trade-off TF-IDF vs Embeddings
- **TF-IDF** é ~100x mais rápido na inferência e superior neste domínio
- **Embeddings** generalizam melhor para descrições não vistas e suportam múltiplos idiomas nativamente — mais adequados com datasets maiores (500+ amostras/categoria)

---

## 🔮 Melhorias futuras

- [ ] Fine-tuning de um modelo de embeddings com dados reais de transações
- [ ] Interface de feedback para o utilizador corrigir classificações erradas (active learning)
- [ ] Suporte a mais idiomas (ES, FR)
- [ ] Endpoint de explicabilidade — quais tokens influenciaram a decisão

---

## 👤 Autor

**Matheus Masago** — AI/ML Engineer  
[LinkedIn](https://linkedin.com/in/mathmasago) · [GitHub](https://github.com/mathmasago) · [HuggingFace](https://huggingface.co/mathmasago)

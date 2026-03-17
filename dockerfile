FROM python:3.12-slim

# Metadados
LABEL maintainer="Matheus Masago"
LABEL description="Expense Categorization API — TF-IDF + Sentence Embeddings"

# Evita ficheiros .pyc e output buffering no log
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Pasta de trabalho
WORKDIR /app

# Instala dependências do sistema necessárias para sentence-transformers
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copia e instala dependências Python primeiro (aproveita cache do Docker)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Pré-download do modelo de embeddings durante o build
# Evita download na primeira chamada à API em produção
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')"

# Copia o código e os modelos treinados
COPY main.py .
COPY models/ ./models/

# Porta exposta
EXPOSE 8000

# Health check — o Docker verifica se a API está a responder
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# Arranca a API
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
import re
import unicodedata
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from io import StringIO

# ─── Configuração da página ───────────────────────────────────────────────────

st.set_page_config(
    page_title="Expense Categorizer",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Pré-processamento ────────────────────────────────────────────────────────

def preprocess(text: str) -> str:
    text = str(text).upper()
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", errors="ignore").decode("ascii")
    text = re.sub(r"[*_/\\|]", " ", text)
    text = re.sub(r"\b\d{3,}\b", "", text)
    text = re.sub(r"[^A-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ─── Carregamento de modelos (cache para não recarregar a cada interação) ─────

@st.cache_resource(show_spinner="A carregar modelos...")
def load_models():
    models = {}

    # TF-IDF
    try:
        models["tfidf"] = joblib.load("models/tfidf_classifier.joblib")
    except Exception as e:
        st.warning(f"TF-IDF não carregado: {e}")

    # Embeddings
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity

        with open("models/anchor_embeddings.json") as f:
            anchor_data = json.load(f)

        models["embedder"] = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        models["anchor_labels"] = anchor_data["labels"]
        models["anchor_matrix"] = np.array(anchor_data["embeddings"])
        models["cosine_similarity"] = cosine_similarity
    except Exception as e:
        st.warning(f"Embeddings não carregados: {e}")

    return models

models = load_models()

CONFIDENCE_THRESHOLD = 0.35

CATEGORY_EMOJI = {
    "Alimentação": "🍽️",
    "Transporte":  "🚗",
    "Moradia":     "🏠",
    "Saúde":       "🏥",
    "Lazer":       "🎬",
    "Compras":     "🛍️",
    "Serviços":    "📱",
    "Outros":      "💼",
}

CATEGORY_COLOR = {
    "Alimentação": "#FF6B6B",
    "Transporte":  "#4ECDC4",
    "Moradia":     "#45B7D1",
    "Saúde":       "#96CEB4",
    "Lazer":       "#FFEAA7",
    "Compras":     "#DDA0DD",
    "Serviços":    "#98D8C8",
    "Outros":      "#B0B0B0",
}

# ─── Funções de classificação ─────────────────────────────────────────────────

def classify_tfidf(description: str) -> dict:
    pipeline = models["tfidf"]
    clean = preprocess(description)
    category = pipeline.predict([clean])[0]
    proba = pipeline.predict_proba([clean])[0]
    confidence = float(proba.max())
    return {
        "category": category,
        "confidence": confidence,
        "low_confidence": confidence < CONFIDENCE_THRESHOLD,
    }

def classify_embeddings(description: str) -> dict:
    clean = preprocess(description)
    emb = models["embedder"].encode([clean], normalize_embeddings=True)
    sims = models["cosine_similarity"](emb, models["anchor_matrix"])[0]
    idx = int(sims.argmax())
    confidence = float(sims[idx])
    return {
        "category": models["anchor_labels"][idx],
        "confidence": confidence,
        "low_confidence": confidence < CONFIDENCE_THRESHOLD,
    }

def classify(description: str, model: str) -> dict:
    if model == "TF-IDF + Logistic Regression":
        return classify_tfidf(description)
    return classify_embeddings(description)

# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Configurações")

    model_choice = st.radio(
        "Modelo",
        ["TF-IDF + Logistic Regression", "Sentence Embeddings"],
        help=(
            "**TF-IDF:** mais rápido e preciso para este domínio (F1=0.83)\n\n"
            "**Embeddings:** zero-shot, multilingual nativo (F1=0.51)"
        )
    )

    st.divider()

    st.markdown("### 📊 Sobre o projeto")
    st.markdown(
        "Classifica descrições de transações bancárias em 8 categorias de despesa, "
        "usando duas abordagens de NLP distintas.\n\n"
        "**Dataset:** 800 transações sintéticas PT/PT + PT/BR\n\n"
        "**Categorias:**"
    )
    for cat, emoji in CATEGORY_EMOJI.items():
        st.markdown(f"- {emoji} {cat}")

    st.divider()
    st.markdown(
        "🔗 [GitHub](https://github.com/matheusIACreator) · "
        "Built with FastAPI + scikit-learn + sentence-transformers"
    )

# ─── Conteúdo principal ───────────────────────────────────────────────────────

st.title("💳 Expense Categorizer")
st.caption("Classifica descrições de transações bancárias automaticamente")

tab1, tab2 = st.tabs(["🔍 Transação única", "📂 Carregar extrato (CSV)"])

# ── Tab 1: Transação única ────────────────────────────────────────────────────

with tab1:
    st.markdown("#### Insere a descrição da transação")

    examples = [
        "PINGO DOCE ALMADA 2341",
        "UBER*TRIP LISBOA 8821",
        "NETFLIX PORTUGAL 5678",
        "HOSPITAL CUF SINTRA",
        "AMAZON EU SARL 7723",
        "SPOTIFY PREMIUM 9901",
        "MB WAY PAGAMENTO 4432",
        "SMART FIT PORTO ALEGRE",
    ]

    col1, col2 = st.columns([3, 1])
    with col1:
        description = st.text_input(
            "Descrição",
            placeholder="ex: UBER*EATS SAO PAULO 1234",
            label_visibility="collapsed"
        )
    with col2:
        example = st.selectbox(
            "Exemplos",
            ["Escolhe um exemplo..."] + examples,
            label_visibility="collapsed"
        )

    if example != "Escolhe um exemplo...":
        description = example

    if st.button("Classificar", type="primary", use_container_width=True):
        if not description.strip():
            st.warning("Insere uma descrição primeiro.")
        else:
            result = classify(description, model_choice)
            cat = result["category"]
            conf = result["confidence"]
            emoji = CATEGORY_EMOJI.get(cat, "💼")
            color = CATEGORY_COLOR.get(cat, "#B0B0B0")

            st.divider()
            col_a, col_b, col_c = st.columns(3)

            with col_a:
                st.metric("Categoria", f"{emoji} {cat}")
            with col_b:
                st.metric("Confiança", f"{conf:.1%}")
            with col_c:
                st.metric("Modelo", model_choice.split()[0])

            if result["low_confidence"]:
                st.warning(
                    "⚠️ Confiança baixa — o modelo não tem certeza desta classificação. "
                    "Verifica manualmente."
                )

            # Barra de confiança colorida
            st.markdown(f"""
            <div style="
                background: linear-gradient(90deg, {color} {conf*100:.0f}%, #e0e0e0 {conf*100:.0f}%);
                border-radius: 8px; height: 12px; margin-top: 8px;
            "></div>
            <p style="color: #888; font-size: 12px; margin-top: 4px;">
                Confiança: {conf:.1%}
            </p>
            """, unsafe_allow_html=True)

# ── Tab 2: Upload CSV ─────────────────────────────────────────────────────────

with tab2:
    st.markdown("#### Carrega um extrato bancário em CSV")
    st.caption("O ficheiro deve ter uma coluna com as descrições das transações.")

    uploaded = st.file_uploader("Escolhe um ficheiro CSV", type=["csv"])

    if uploaded:
        df_raw = pd.read_csv(uploaded)
        st.markdown(f"**{len(df_raw)} linhas carregadas.** Escolhe a coluna com as descrições:")

        col_name = st.selectbox("Coluna de descrições", df_raw.columns.tolist())

        if st.button("Classificar tudo", type="primary"):
            with st.spinner(f"A classificar {len(df_raw)} transações..."):
                results = []
                for desc in df_raw[col_name].astype(str):
                    r = classify(desc, model_choice)
                    results.append({
                        "description": desc,
                        "category": r["category"],
                        "confidence": f"{r['confidence']:.1%}",
                        "low_confidence": "⚠️" if r["low_confidence"] else "✓",
                    })

                df_result = pd.DataFrame(results)

            st.success(f"✓ {len(df_result)} transações classificadas!")

            # Distribuição por categoria
            st.markdown("#### Distribuição por categoria")
            cat_counts = df_result["category"].value_counts().reset_index()
            cat_counts.columns = ["Categoria", "Total"]
            cat_counts["Emoji"] = cat_counts["Categoria"].map(CATEGORY_EMOJI)
            cat_counts["Label"] = cat_counts["Emoji"] + " " + cat_counts["Categoria"]

            st.bar_chart(cat_counts.set_index("Label")["Total"])

            # Tabela de resultados
            st.markdown("#### Resultados completos")
            st.dataframe(df_result, use_container_width=True)

            # Download
            csv_out = df_result.to_csv(index=False)
            st.download_button(
                label="⬇️ Descarregar resultados CSV",
                data=csv_out,
                file_name="transactions_categorized.csv",
                mime="text/csv",
                use_container_width=True,
            )
    else:
        # Mostra exemplo do formato esperado
        st.markdown("**Formato esperado do CSV:**")
        sample = pd.DataFrame({
            "description": [
                "PINGO DOCE ALMADA 2341",
                "NETFLIX PORTUGAL 5678",
                "HOSPITAL CUF SINTRA",
            ]
        })
        st.dataframe(sample, use_container_width=True)
        st.caption("A coluna pode ter qualquer nome — escolhes qual usar depois de carregar.")
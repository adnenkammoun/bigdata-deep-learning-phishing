import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from models import PhishingModel

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data/processed"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

# Configuration de la page
st.set_page_config(
    page_title="PhishGuard",
    page_icon="🛡️",
    layout="wide"
)


# 1. Chargement du modèle
@st.cache_resource
def load_model():

    with open(
        DATA_DIR / "url_vocab.json",
        encoding="utf-8"
    ) as f:
        url_vocab = json.load(f)

    with open(
        DATA_DIR / "text_vocab.json",
        encoding="utf-8"
    ) as f:
        text_vocab = json.load(f)

    model = PhishingModel(
        len(url_vocab),
        len(text_vocab),
        mode="fusion"
    )

    model.load_state_dict(
        torch.load(
            MODEL_DIR / "fusion_model.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    return model, url_vocab, text_vocab


model, url_vocab, text_vocab = load_model()


# 2. Encodage
def encode(tokens, vocab, max_length):

    tokens = tokens[:max_length]

    ids = [
        vocab.get(token, 1)
        for token in tokens
    ]

    length = max(1, len(ids))

    ids += [0] * (max_length - len(ids))

    return torch.tensor([ids]), length


# 3. Prédiction
def predict(url, text):

    url_tensor, _ = encode(
        list(url),
        url_vocab,
        200
    )

    text_tokens = re.findall(
        r"\w+|[^\w\s]",
        text.lower()
    )

    text_tensor, length = encode(
        text_tokens,
        text_vocab,
        256
    )

    with torch.no_grad():

        logits = model(
            url_tensor,
            text_tensor,
            torch.tensor([length])
        )

        score = torch.sigmoid(logits).item()

    return score


# 4. Chargement des données de test
@st.cache_data
def load_test():

    return pd.read_parquet(
        DATA_DIR / "test.parquet",
        columns=["url", "text", "label"]
    )


test = load_test()


# 5. Interface
st.title("🛡️ PhishGuard")

st.subtitle = None

st.markdown(
    "### Détection multimodale du phishing"
)

st.caption(
    "Adnen Kammoun | TEK-UP | Deep Learning & Big Data"
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", "94.46%")
col2.metric("Precision", "93.25%")
col3.metric("Recall", "90.73%")
col4.metric("F1-score", "91.98%")

st.divider()

tab1, tab2, tab3 = st.tabs([
    "🔍 Détection",
    "📊 Résultats",
    "🧠 Architecture"
])


# 6. Page de démonstration
with tab1:

    st.subheader("Analyser une page web")

    st.info(
        "Analyse hors ligne : aucun site web "
        "n'est visité et aucun HTML n'est exécuté."
    )

    mode = st.radio(
        "Source des données",
        ["Échantillon de test", "Saisie manuelle"]
    )

    actual_label = None

    if mode == "Échantillon de test":

        index = st.number_input(
            "Numéro de l'échantillon",
            min_value=0,
            max_value=len(test) - 1,
            value=0,
            step=1
        )

        sample = test.iloc[int(index)]

        url = str(sample["url"])
        text = str(sample["text"])
        actual_label = int(sample["label"])

        st.text_area(
            "URL",
            value=url,
            disabled=True
        )

        st.text_area(
            "Contenu de la page",
            value=text[:4000],
            height=150,
            disabled=True
        )

    else:

        url = st.text_input("URL")

        text = st.text_area(
            "Contenu textuel de la page",
            height=150
        )

    if st.button("Analyser le site", type="primary"):

        if not url.strip() or not text.strip():

            st.warning(
                "Renseignez l'URL et le contenu textuel."
            )

        else:

            score = predict(url.strip(), text.strip())

            label = int(score >= 0.5)

            if label == 1:

                st.error("⚠️ PHISHING DÉTECTÉ")

            else:

                st.success("✅ SITE CLASSÉ LÉGITIME")

            st.metric(
                "Score de phishing",
                f"{score * 100:.2f}%"
            )

            st.progress(score)

            if actual_label is not None:

                st.write(
                    "Classe réelle :",
                    "Phishing" if actual_label else "Legit"
                )

                if actual_label == label:
                    st.success("Prédiction correcte")
                else:
                    st.warning("Prédiction incorrecte")

            st.caption(
                "Le score du modèle n'est pas une "
                "probabilité calibrée ni une garantie "
                "de sécurité."
            )


# 7. Page des résultats
with tab2:

    st.subheader("Comparaison des modèles")

    results = pd.read_csv(
        RESULT_DIR / "model_comparison.csv"
    )

    st.dataframe(
        results[
            ["model", "accuracy", "precision", "recall", "f1"]
        ],
        hide_index=True
    )

    st.image(str(RESULT_DIR / "model_comparison.png"))

    st.image(str(RESULT_DIR / "training_curves.png"))

    st.image(str(RESULT_DIR / "confusion_matrices.png"))


# 8. Page architecture
with tab3:

    st.subheader("Architecture Deep Learning")

    st.graphviz_chart("""
    digraph {
        rankdir=TB;

        URL -> Embedding_URL;
        Embedding_URL -> CNN1D;

        Texte -> Embedding_Texte;
        Embedding_Texte -> LSTM;

        CNN1D -> Fusion;
        LSTM -> Fusion;

        Fusion -> Dense;
        Dense -> Classification;

        Classification -> Legitimate;
        Classification -> Phishing;
    }
    """)

    st.markdown("""
    - **Dataset :** Phish360
    - **Framework :** PyTorch
    - **URL :** Character-level CNN 1D
    - **Texte :** Word-level LSTM
    - **Fusion :** Concaténation des caractéristiques
    - **Optimiseur :** Adam
    - **Loss :** BCEWithLogitsLoss
    - **Entraînement :** 3 epochs
    """)
    
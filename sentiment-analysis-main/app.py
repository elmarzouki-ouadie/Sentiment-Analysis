from pathlib import Path
import streamlit as st
import torch
from sentiment_lstm import SentimentPredictor

st.set_page_config(page_title="Analyse de sentiments", page_icon="🎬", layout="centered")

st.title("🎬 Analyse de sentiments des avis de films")
st.write("Ce modèle BiLSTM classe un avis en français comme positif ou négatif.")

MODEL_PATH = Path("/content/drive/MyDrive/Projet_Sentiment/outputs/sentiment_lstm_fast.pt")

@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = SentimentPredictor.from_checkpoint(MODEL_PATH, device)
    return predictor

if not MODEL_PATH.exists():
    st.error(f"Modèle introuvable : {MODEL_PATH}")
    st.info("Vérifiez que le dossier outputs contient sentiment_lstm_fast.pt.")
    st.stop()

try:
    predictor = load_model()
except Exception as exc:
    st.error("Impossible de charger le modèle.")
    st.code(str(exc))
    st.stop()

avis = st.text_area(
    "Écrivez votre avis en français :",
    placeholder="Ex. : Ce film est excellent, j'ai adoré l'histoire et les acteurs !",
    height=150,
)

if st.button("Analyser l'avis", type="primary", use_container_width=True):
    if not avis.strip():
        st.warning("Veuillez écrire un avis avant de lancer l'analyse.")
    else:
        label, confiance = predictor.predict(avis.strip())
        st.subheader("Résultat")
        if "Positif" in label:
            st.success(f"Sentiment : {label}")
        else:
            st.error(f"Sentiment : {label}")
        st.metric("Confiance du modèle", f"{confiance * 100:.2f}%")
        st.caption("La confiance est une estimation du modèle, pas une garantie que la prédiction est correcte.")

with st.expander("Exemples pour tester"):
    st.write("**Positif :** Ce film est excellent, j'ai adoré.")
    st.write("**Négatif :** Ce film est nul et très ennuyeux.")
    st.write("**Avis nuancé :** L'histoire est intéressante mais la fin est décevante.")

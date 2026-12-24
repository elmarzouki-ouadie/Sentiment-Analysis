from pathlib import Path
from datetime import datetime
import html
import json

import altair as alt
import pandas as pd
import streamlit as st
import torch
from sentiment_cnn import SentimentPredictor


BASE = Path(__file__).resolve().parent
MODEL = BASE / "outputs" / "sentiment_cnn.pt"
RESULTS = BASE / "outputs" / "results.json"
CONFUSION = BASE / "outputs" / "confusion_matrix.png"
CURVES = BASE / "outputs" / "final_curves.png"

# Palette
C_POS = "#2dd4bf"
C_NEG = "#fb7185"
C_PURPLE = "#8b5cf6"
C_LILAC = "#c4b5fd"
C_ORANGE = "#fb923c"
C_BLUE = "#60a5fa"


st.set_page_config(
    page_title="CinéSentiment Pro",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    :root {
        --bg: #0b0920;
        --panel: rgba(24, 19, 58, .92);
        --border: rgba(139, 120, 255, .18);
        --text: #f1eeff;
        --muted: #9d97c9;
        --purple: #8b5cf6;
        --lilac: #c4b5fd;
        --green: #2dd4bf;
        --red: #fb7185;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 10% 5%, rgba(124, 58, 237, .22), transparent 35%),
            radial-gradient(ellipse at 92% 10%, rgba(59, 130, 246, .13), transparent 30%),
            linear-gradient(135deg, #0a0820 0%, #0e0b2b 55%, #120d33 100%);
        color: var(--text);
    }

    [data-testid="stHeader"] { background: rgba(10, 8, 32, .55); }

    /* ---------- Sidebar ---------- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #14103a 0%, #0c0925 100%);
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] * { color: #e9e5ff; }

    [data-testid="stSidebar"] [role="radiogroup"] { gap: .25rem; }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        padding: .62rem .85rem;
        border-radius: 11px;
        border: 1px solid transparent;
        transition: all .15s ease;
        width: 100%;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(139, 92, 246, .14);
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(90deg, #7c3aed, #8b5cf6);
        box-shadow: 0 6px 18px rgba(124, 58, 237, .35);
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {
        color: #fff !important;
        font-weight: 700;
    }

    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1500px;
    }

    /* ---------- Hero ---------- */
    .hero {
        position: relative;
        overflow: hidden;
        padding: 1.6rem 1.8rem;
        margin-bottom: 1.3rem;
        border: 1px solid rgba(167, 139, 250, .28);
        border-radius: 22px;
        background:
            radial-gradient(circle at 90% 20%, rgba(167, 139, 250, .30), transparent 28%),
            linear-gradient(115deg, rgba(38, 26, 94, .97), rgba(60, 31, 124, .93) 60%, rgba(30, 41, 110, .9));
        box-shadow: 0 18px 55px rgba(0, 0, 0, .28);
    }
    .hero h1 { color: #fff !important; font-size: 2.1rem; margin: 0 0 .3rem 0; }
    .hero p { color: #d8d0ff !important; margin: 0; font-size: 1rem; }
    .eyebrow {
        color: #c4b5fd;
        text-transform: uppercase;
        letter-spacing: .16em;
        font-size: .72rem;
        font-weight: 800;
        margin-bottom: .5rem;
    }
    .section-kicker {
        color: #a78bfa;
        text-transform: uppercase;
        letter-spacing: .13em;
        font-size: .72rem;
        font-weight: 800;
        margin: .25rem 0 .3rem;
    }

    /* ---------- Metrics ---------- */
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(31, 24, 76, .96), rgba(19, 15, 48, .96));
        border: 1px solid var(--border);
        border-radius: 17px;
        padding: 1rem 1.1rem;
        box-shadow: 0 10px 28px rgba(0, 0, 0, .18);
    }
    div[data-testid="stMetricLabel"] { color: #b3acdf !important; }
    div[data-testid="stMetricValue"] { color: #fff !important; }

    /* ---------- Cartes (st.container(border=True)) ---------- */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(145deg, rgba(26, 20, 64, .94), rgba(15, 12, 40, .94));
        border: 1px solid var(--border) !important;
        border-radius: 18px !important;
        box-shadow: 0 12px 30px rgba(0, 0, 0, .18);
    }
    .card-title {
        color: #fff;
        font-weight: 800;
        font-size: 1rem;
        margin: 0 0 .1rem 0;
    }
    .card-sub {
        color: var(--muted);
        font-size: .78rem;
        margin-bottom: .5rem;
    }

    /* ---------- Liste analyses récentes ---------- */
    .recent-item {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: .7rem;
        padding: .7rem .85rem;
        margin-bottom: .55rem;
        border-radius: 13px;
        background: rgba(139, 120, 255, .10);
        border: 1px solid rgba(139, 120, 255, .18);
    }
    .recent-text { color: #f1eeff; font-size: .85rem; font-weight: 600; line-height: 1.25; }
    .recent-date { color: #8f89c0; font-size: .7rem; margin-top: .15rem; }
    .badge {
        padding: .22rem .6rem;
        border-radius: 999px;
        font-size: .7rem;
        font-weight: 800;
        white-space: nowrap;
    }
    .badge-pos { color: #5eead4; background: rgba(45, 212, 191, .14); border: 1px solid rgba(45, 212, 191, .4); }
    .badge-neg { color: #fda4af; background: rgba(251, 113, 133, .13); border: 1px solid rgba(251, 113, 133, .4); }
    .conf { color: #fff; font-weight: 800; font-size: .85rem; text-align: right; }

    /* ---------- Résultats ---------- */
    .result-positive, .result-negative {
        padding: 1.1rem 1.25rem;
        border-radius: 16px;
        font-weight: 700;
        font-size: 1.15rem;
        margin: .7rem 0;
    }
    .result-positive {
        color: #7ff5e2;
        background: rgba(45, 212, 191, .12);
        border: 1px solid rgba(45, 212, 191, .4);
    }
    .result-negative {
        color: #fda4af;
        background: rgba(251, 113, 133, .11);
        border: 1px solid rgba(251, 113, 133, .4);
    }

    /* ---------- Champs de saisie ---------- */
    .stTextArea textarea,
    .stTextInput input,
    [data-baseweb="textarea"] textarea,
    [data-baseweb="input"] input {
        color: #f8f6ff !important;
        -webkit-text-fill-color: #f8f6ff !important;
        caret-color: #a78bfa !important;
        background-color: #15103a !important;
        border-color: rgba(139, 120, 255, .38) !important;
        opacity: 1 !important;
        font-size: 1rem !important;
    }
    .stTextArea textarea::placeholder,
    .stTextInput input::placeholder {
        color: #8a84b8 !important;
        -webkit-text-fill-color: #8a84b8 !important;
        opacity: 1 !important;
    }
    .stTextArea textarea:focus,
    .stTextInput input:focus,
    [data-baseweb="textarea"]:focus-within,
    [data-baseweb="input"]:focus-within {
        border-color: #a78bfa !important;
        box-shadow: 0 0 0 1px rgba(167, 139, 250, .4) !important;
    }

    [data-baseweb="select"] > div {
        background-color: #15103a !important;
        border-color: rgba(139, 120, 255, .30) !important;
        border-radius: 11px !important;
    }

    [data-testid="stWidgetLabel"] p,
    .stMarkdown, .stMarkdown p, label { color: #e7e3ff; }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 12px;
    }

    /* ---------- Boutons ---------- */
    div.stButton > button,
    div.stDownloadButton > button {
        border-radius: 11px;
        border: 1px solid rgba(167, 139, 250, .4);
        font-weight: 700;
        min-height: 2.7rem;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #7c3aed, #9d6bff);
        color: white;
        border: 0;
    }
    div.stButton > button:hover,
    div.stDownloadButton > button:hover {
        border-color: #c4b5fd;
        color: #c4b5fd;
    }

    hr { border-color: rgba(148, 140, 220, .18); }
    [data-testid="stCaptionContainer"] { color: #9a94c9; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Fonctions utilitaires
# --------------------------------------------------------------------------
@st.cache_resource
def load_predictor(path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return SentimentPredictor.from_checkpoint(Path(path), device)


def predict(predictor, text):
    label, confidence = predictor.predict(str(text).strip())
    normalized_label = "Positif" if "Positif" in str(label) else "Négatif"
    return normalized_label, float(confidence)


def read_results():
    try:
        return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    except (OSError, json.JSONDecodeError):
        return {}


def add_history(text, label, confidence, timestamp=None):
    st.session_state.history.append(
        {
            "Date": timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Critique": str(text).strip(),
            "Sentiment": label,
            "Confiance": f"{confidence * 100:.2f}%",
            "Confiance_num": confidence,
        }
    )


def show_metrics(metrics):
    cols = st.columns(4)
    cols[0].metric("Accuracy", f'{metrics.get("accuracy", 0) * 100:.2f}%')
    cols[1].metric("Precision", f'{metrics.get("precision", 0) * 100:.2f}%')
    cols[2].metric("Recall", f'{metrics.get("recall", 0) * 100:.2f}%')
    cols[3].metric("F1-score", f'{metrics.get("f1", 0) * 100:.2f}%')


def history_dataframe():
    """DataFrame numérique de l'historique, utilisé par les diagrammes."""
    hist = st.session_state.history
    if not hist:
        return pd.DataFrame()

    df = pd.DataFrame(hist).copy()
    df["N"] = range(1, len(df) + 1)
    df["Confiance (%)"] = (df["Confiance_num"] * 100).round(2)
    df["Part positive (%)"] = (
        (df["Sentiment"] == "Positif").cumsum() / df["N"] * 100
    ).round(2)
    df["Extrait"] = df["Critique"].apply(
        lambda t: t if len(t) <= 70 else t[:67] + "…"
    )
    return df


def style_chart(chart, height=260):
    """Applique le thème sombre/violet aux graphiques Altair."""
    return (
        chart.properties(height=height, background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor="#9d97c9",
            titleColor="#9d97c9",
            gridColor="rgba(148,140,220,.12)",
            domainColor="rgba(148,140,220,.25)",
            tickColor="rgba(148,140,220,.25)",
            labelFontSize=11,
        )
        .configure_legend(
            labelColor="#d8d3ff",
            titleColor="#d8d3ff",
            orient="bottom",
            symbolType="circle",
        )
    )


def purple_gradient():
    return alt.Gradient(
        gradient="linear",
        stops=[
            alt.GradientStop(color="rgba(124,58,237,0.04)", offset=0),
            alt.GradientStop(color="rgba(139,92,246,0.85)", offset=1),
        ],
        x1=1, x2=1, y1=1, y2=0,
    )


def card_header(title, subtitle=""):
    st.markdown(f'<div class="card-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="card-sub">{subtitle}</div>', unsafe_allow_html=True)


def trend_chart(df):
    base = alt.Chart(df).encode(
        x=alt.X("N:Q", title="N° de l'analyse", axis=alt.Axis(tickMinStep=1, format="d"))
    )
    area = base.mark_area(
        line={"color": C_LILAC, "strokeWidth": 2},
        color=purple_gradient(),
        interpolate="monotone",
    ).encode(
        y=alt.Y("Confiance (%):Q", scale=alt.Scale(domain=[0, 100]), title="%"),
        tooltip=["N", "Sentiment", "Confiance (%)", "Extrait"],
    )
    line = base.mark_line(
        color=C_ORANGE, strokeWidth=2.5, interpolate="monotone",
        point=alt.OverlayMarkDef(color=C_ORANGE, size=45),
    ).encode(
        y="Part positive (%):Q",
        tooltip=["N", "Part positive (%)"],
    )
    return style_chart(alt.layer(area, line), height=250)


def donut_chart(df):
    counts = (
        df["Sentiment"]
        .value_counts()
        .reindex(["Positif", "Négatif"], fill_value=0)
        .rename_axis("Sentiment")
        .reset_index(name="Nombre")
    )
    chart = alt.Chart(counts).mark_arc(
        innerRadius=58, outerRadius=100, cornerRadius=7, padAngle=0.03
    ).encode(
        theta=alt.Theta("Nombre:Q"),
        color=alt.Color(
            "Sentiment:N",
            scale=alt.Scale(domain=["Positif", "Négatif"], range=[C_POS, C_NEG]),
            legend=alt.Legend(title=None),
        ),
        tooltip=["Sentiment", "Nombre"],
    )
    return style_chart(chart, height=250)


def confidence_bins_chart(df):
    labels = ["< 60", "60-70", "70-80", "80-90", "90-100"]
    bins = pd.cut(
        df["Confiance (%)"],
        bins=[0, 60, 70, 80, 90, 100.0001],
        labels=labels,
        right=False,
    )
    counts = (
        bins.value_counts()
        .reindex(labels, fill_value=0)
        .rename_axis("Tranche")
        .reset_index(name="Avis")
    )
    chart = alt.Chart(counts).mark_bar(
        cornerRadiusTopLeft=7, cornerRadiusTopRight=7, color=C_PURPLE, size=30
    ).encode(
        x=alt.X("Tranche:N", sort=labels, title="Confiance (%)", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Avis:Q", title="Avis", axis=alt.Axis(tickMinStep=1, format="d")),
        tooltip=["Tranche", "Avis"],
    )
    return style_chart(chart, height=250)


def recent_chart(df):
    area = alt.Chart(df).mark_area(
        line={"color": C_LILAC, "strokeWidth": 2},
        color=purple_gradient(),
        interpolate="monotone",
    ).encode(
        x=alt.X("N:Q", title="N° de l'analyse", axis=alt.Axis(tickMinStep=1, format="d")),
        y=alt.Y("Confiance (%):Q", scale=alt.Scale(domain=[0, 100]), title="Confiance (%)"),
    )
    points = alt.Chart(df).mark_circle(size=130, opacity=1, stroke="#0b0920", strokeWidth=2).encode(
        x="N:Q",
        y="Confiance (%):Q",
        color=alt.Color(
            "Sentiment:N",
            scale=alt.Scale(domain=["Positif", "Négatif"], range=[C_POS, C_NEG]),
            legend=alt.Legend(title=None),
        ),
        tooltip=["N", "Date", "Sentiment", "Confiance (%)", "Extrait"],
    )
    return style_chart(alt.layer(area, points), height=290)


def recent_list_html(df):
    rows = []
    for _, r in df.iloc[::-1].iterrows():
        is_pos = r["Sentiment"] == "Positif"
        badge = "badge-pos" if is_pos else "badge-neg"
        rows.append(
            f"""
            <div class="recent-item">
              <div style="flex:1;min-width:0">
                <div class="recent-text">{html.escape(r["Extrait"])}</div>
                <div class="recent-date">{html.escape(str(r["Date"]))}</div>
              </div>
              <div style="text-align:right">
                <span class="badge {badge}">{html.escape(r["Sentiment"])}</span>
                <div class="conf">{r["Confiance (%)"]:.1f}%</div>
              </div>
            </div>
            """
        )
    return "".join(rows)


# --------------------------------------------------------------------------
# État de session
# --------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

if "csv_result" not in st.session_state:
    st.session_state.csv_result = None

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.markdown(
    """
    <div style="padding:.6rem 0 1.2rem">
      <div style="display:flex;align-items:center;gap:.6rem">
        <div style="width:34px;height:34px;border-radius:10px;background:linear-gradient(135deg,#7c3aed,#a78bfa);
                    display:flex;align-items:center;justify-content:center;font-size:1.1rem">🎬</div>
        <div>
          <div style="font-size:1.25rem;font-weight:850;color:#ffffff;line-height:1.1">CinéSentiment</div>
          <div style="font-size:.7rem;color:#9d97c9;letter-spacing:.1em">AI ANALYTICS PLATFORM</div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

MENU_ICONS = {
    "Dashboard": "▦",
    "Analyse de texte": "✎",
    "Analyse CSV": "▤",
    "Historique": "◷",
    "Architecture IA": "⬡",
    "Évaluation du modèle": "◎",
}

page = st.sidebar.radio(
    "MENU PRINCIPAL",
    list(MENU_ICONS.keys()),
    format_func=lambda k: f"{MENU_ICONS[k]}   {k}",
)

st.sidebar.markdown("---")
st.sidebar.caption("PYTORCH  ·  CNN  ·  ALLOCINÉ")
st.sidebar.caption("Classification des critiques de films en français")


# --------------------------------------------------------------------------
# Chargement du modèle
# --------------------------------------------------------------------------
if not MODEL.exists():
    st.error(f"Modèle introuvable : {MODEL}")
    st.info("Vérifie que le fichier outputs/sentiment_cnn.pt existe dans le dossier du projet.")
    st.stop()

try:
    predictor = load_predictor(str(MODEL))
except Exception as exc:
    st.error("Impossible de charger le modèle CNN.")
    st.exception(exc)
    st.stop()


results = read_results()
metrics = results.get("test_metrics", {})


# --------------------------------------------------------------------------
# En-tête
# --------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Plateforme d'analyse intelligente</div>
      <h1>🎬 CinéSentiment Pro</h1>
      <p>Comprendre automatiquement les avis sur les films grâce à l'intelligence artificielle.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
if page == "Dashboard":
    st.markdown('<div class="section-kicker">Vue d’ensemble</div>', unsafe_allow_html=True)
    st.subheader("Platform Overview")

    hist = st.session_state.history
    df_hist = history_dataframe()
    total = len(hist)
    pos = sum(row["Sentiment"] == "Positif" for row in hist)
    neg = total - pos
    positive_share = (pos / total * 100) if total else 0
    avg_conf = (df_hist["Confiance (%)"].mean() if total else 0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avis analysés", f"{total:,}".replace(",", " "))
    c2.metric("Sentiments positifs", f"{pos:,}".replace(",", " "))
    c3.metric("Sentiments négatifs", f"{neg:,}".replace(",", " "))
    c4.metric("Part positive", f"{positive_share:.1f}%" if total else "—")

    st.markdown("")

    # ----- Ligne 1 : tendance / répartition / confiance -----
    col_a, col_b, col_c = st.columns([1.4, 1, 1.05])

    with col_a:
        with st.container(border=True):
            card_header("Tendance des analyses", "Confiance (violet) et part positive cumulée (orange)")
            if total:
                st.altair_chart(trend_chart(df_hist), use_container_width=True)
            else:
                st.info("Lance quelques analyses pour afficher la tendance.")

    with col_b:
        with st.container(border=True):
            card_header("Répartition des sentiments", f"{total} avis au total")
            if total:
                st.altair_chart(donut_chart(df_hist), use_container_width=True)
            else:
                st.info("Aucune donnée pour le moment.")

    with col_c:
        with st.container(border=True):
            card_header("Distribution de la confiance", f"Confiance moyenne : {avg_conf:.1f}%" if total else "")
            if total:
                st.altair_chart(confidence_bins_chart(df_hist), use_container_width=True)
            else:
                st.info("Aucune donnée pour le moment.")

    st.markdown("")

    # ----- Ligne 2 : Analyses récentes (diagramme + liste) -----
    st.markdown('<div class="section-kicker">Activité</div>', unsafe_allow_html=True)
    st.subheader("Analyses récentes")

    f1, f2, _ = st.columns([1, 1, 2])
    nb_recent = f1.selectbox("Nombre d'analyses affichées", [5, 10, 20, 50], index=1)
    sentiment_filter = f2.selectbox("Filtrer par sentiment", ["Tous", "Positif", "Négatif"])

    if total:
        recent_df = df_hist.copy()
        if sentiment_filter != "Tous":
            recent_df = recent_df[recent_df["Sentiment"] == sentiment_filter]
        recent_df = recent_df.tail(nb_recent)
    else:
        recent_df = pd.DataFrame()

    left, right = st.columns([1.7, 1])

    with left:
        with st.container(border=True):
            card_header(
                "Diagramme des analyses récentes",
                "Chaque point est une critique analysée ; survole-le pour voir le texte",
            )
            if not recent_df.empty:
                st.altair_chart(recent_chart(recent_df), use_container_width=True)
            else:
                st.info("Aucune analyse à afficher avec ce filtre.")

    with right:
        with st.container(border=True):
            card_header("Dernières critiques", "Les plus récentes en premier")
            if not recent_df.empty:
                st.markdown(recent_list_html(recent_df.tail(5)), unsafe_allow_html=True)
            else:
                st.info("Aucune analyse pour le moment.")

    st.markdown("")
    st.markdown('<div class="section-kicker">Performance du modèle</div>', unsafe_allow_html=True)
    st.subheader("Indicateurs d'évaluation")

    if metrics:
        show_metrics(metrics)
    else:
        st.info("Le fichier outputs/results.json ne contient pas encore les métriques de test.")


elif page == "Analyse de texte":
    st.markdown('<div class="section-kicker">Analyse individuelle</div>', unsafe_allow_html=True)
    st.subheader("Analyser une critique de film")
    st.write("Saisis une critique en français pour identifier son sentiment.")

    review = st.text_area(
        "Texte de la critique",
        height=190,
        placeholder="Ex. : Ce film est excellent, j'ai adoré l'histoire et les acteurs !",
        key="review_input",
    )

    if st.button("✦  Analyser la critique", type="primary", use_container_width=True):
        if not review.strip():
            st.warning("Écris une critique avant de lancer l'analyse.")
        else:
            try:
                label, confidence = predict(predictor, review)
                add_history(review, label, confidence)

                st.session_state.last_prediction = {
                    "text": review.strip(),
                    "label": label,
                    "confidence": confidence,
                }

            except Exception as exc:
                st.error("Une erreur est survenue pendant l'analyse.")
                st.exception(exc)

    last = st.session_state.last_prediction

    if last:
        st.markdown("### Résultat de l'analyse")

        if last["label"] == "Positif":
            st.markdown(
                '<div class="result-positive">● Sentiment détecté : POSITIF</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="result-negative">● Sentiment détecté : NÉGATIF</div>',
                unsafe_allow_html=True,
            )

        x, y = st.columns(2)
        x.metric("Confiance du modèle", f'{last["confidence"] * 100:.2f}%')
        y.metric("Nombre de mots", len(last["text"].split()))

        st.progress(max(0.0, min(1.0, last["confidence"])))
        st.caption("La confiance est une estimation du modèle, pas une garantie de justesse.")

    with st.expander("Exemples de critiques pour tester"):
        st.markdown("**Positif :** Ce film est excellent, j'ai adoré.")
        st.markdown("**Négatif :** Ce film est nul et très ennuyeux.")
        st.markdown("**Nuancé :** L'histoire est intéressante mais la fin est décevante.")


elif page == "Analyse CSV":
    st.markdown('<div class="section-kicker">Traitement en lot</div>', unsafe_allow_html=True)
    st.subheader("Analyser plusieurs critiques")
    st.write("Importe un fichier CSV et sélectionne la colonne contenant les avis.")

    uploaded = st.file_uploader("Importer un fichier CSV", type=["csv"])

    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)

            if df.empty:
                st.warning("Le fichier ne contient aucune ligne.")

            else:
                st.markdown("#### Aperçu du fichier")
                st.dataframe(df.head(10), use_container_width=True)

                column = st.selectbox(
                    "Colonne contenant les critiques",
                    list(df.columns),
                )

                if st.button("✦  Analyser le fichier CSV", type="primary"):
                    texts = df[column].fillna("").astype(str)
                    valid = texts.str.strip().ne("")
                    output = df.loc[valid].copy()

                    results_list = [
                        predict(predictor, text)
                        for text in texts[valid]
                    ]

                    output["Sentiment prédit"] = [item[0] for item in results_list]
                    output["Confiance (%)"] = [
                        round(item[1] * 100, 2) for item in results_list
                    ]

                    st.session_state.csv_result = output

                    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                    for text, (label, confidence) in zip(texts[valid], results_list):
                        add_history(text, label, confidence, timestamp=now)

                if st.session_state.csv_result is not None:
                    st.markdown("#### Résultats")
                    st.dataframe(
                        st.session_state.csv_result,
                        use_container_width=True,
                    )

                    st.download_button(
                        "Télécharger les résultats CSV",
                        st.session_state.csv_result.to_csv(index=False).encode("utf-8-sig"),
                        "resultats_sentiment.csv",
                        "text/csv",
                    )

        except Exception as exc:
            st.error("Impossible de lire le CSV. Vérifie son format.")
            st.caption(str(exc))


elif page == "Historique":
    st.markdown('<div class="section-kicker">Suivi des analyses</div>', unsafe_allow_html=True)
    st.subheader("Historique de cette session")

    hist = st.session_state.history

    if hist:
        df = pd.DataFrame(hist).drop(columns=["Confiance_num"], errors="ignore")

        query = st.text_input(
            "Rechercher dans les critiques",
            placeholder="Saisir un mot ou une expression...",
        )

        if query:
            df = df[df["Critique"].str.contains(query, case=False, na=False)]

        st.dataframe(df.iloc[::-1], use_container_width=True, hide_index=True)

        full_history = pd.DataFrame(hist).drop(columns=["Confiance_num"], errors="ignore")

        st.download_button(
            "Exporter l'historique en CSV",
            full_history.to_csv(index=False).encode("utf-8-sig"),
            "historique_sentiment.csv",
            "text/csv",
        )

        if st.button("Effacer l'historique"):
            st.session_state.history = []
            st.session_state.last_prediction = None
            st.rerun()

    else:
        st.info("L'historique s'affichera après les premières analyses. Il est conservé durant la session.")


elif page == "Architecture IA":
    st.markdown('<div class="section-kicker">Fonctionnement du système</div>', unsafe_allow_html=True)
    st.subheader("Architecture du modèle CNN")
    st.write("Pipeline général de classification des critiques de films :")

    box = "background:#1c1550;border:1px solid #6d5bd0;color:#f1eeff;padding:1rem;border-radius:13px;text-align:center;min-width:135px;font-weight:700"
    box_cnn = "background:#2b1c6e;border:1px solid #a78bfa;color:#f1eeff;padding:1rem;border-radius:13px;text-align:center;min-width:135px;font-weight:700"
    box_out = "background:#10403f;border:1px solid #2dd4bf;color:#f1eeff;padding:1rem;border-radius:13px;text-align:center;min-width:135px;font-weight:700"
    arrow = "color:#a78bfa;font-size:1.5rem"

    st.markdown(
        f"""
        <div style="display:flex;align-items:center;justify-content:center;gap:.55rem;flex-wrap:wrap;margin:1.4rem 0">
          <div style="{box}">Critique en français</div>
          <div style="{arrow}">→</div>
          <div style="{box}">Prétraitement<br><small>Tokenisation</small></div>
          <div style="{arrow}">→</div>
          <div style="{box}">Embedding</div>
          <div style="{arrow}">→</div>
          <div style="{box_cnn}">CNN<br><small>Convolutions 1D</small></div>
          <div style="{arrow}">→</div>
          <div style="{box_out}">Positif / Négatif</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Rôle des composants")

    st.markdown(
        """
        - **Prétraitement et tokenisation :** préparent le texte et le représentent sous forme de séquence de tokens.
        - **Embedding :** transforme les tokens en vecteurs numériques.
        - **CNN 1D :** extrait des motifs locaux dans la séquence de texte.
        - **Classification :** utilise les caractéristiques extraites pour prédire le sentiment.
        """
    )

    st.info("Le modèle chargé par l'application est le checkpoint outputs/sentiment_cnn.pt.")


elif page == "Évaluation du modèle":
    st.markdown('<div class="section-kicker">Résultats expérimentaux</div>', unsafe_allow_html=True)
    st.subheader("Évaluation du modèle CNN")

    if metrics:
        show_metrics(metrics)
    else:
        st.warning("Fichier outputs/results.json absent ou métriques de test indisponibles.")

    left, right = st.columns(2)

    with left:
        with st.container(border=True):
            card_header("Matrice de confusion")
            if CONFUSION.exists():
                st.image(str(CONFUSION), use_container_width=True)
            else:
                st.info("Image outputs/confusion_matrix.png introuvable.")

    with right:
        with st.container(border=True):
            card_header("Courbes d'apprentissage")
            if CURVES.exists():
                st.image(str(CURVES), use_container_width=True)
            else:
                st.info("Image outputs/final_curves.png introuvable.")

    st.caption("Les graphiques et métriques sont lus depuis les fichiers existants ; aucune valeur n'est inventée.")


st.divider()
st.caption("Projet académique · Classification binaire des critiques de films · PyTorch + CNN")
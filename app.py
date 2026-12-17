"""Tableau de bord Streamlit : prédiction de la condition d'un logement (ANN TensorFlow).

Lancement :  streamlit run app.py
"""
import inspect
import io
import json
import platform
from importlib import metadata as importlib_metadata
from datetime import datetime, timezone

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.explain import local_effects
from src.features import RACINE, RAW_FEATURES
from src.predict import PROBA_COLS, load_artifacts, predict, validate, warnings_for

st.set_page_config(page_title="Condition des logements", page_icon="🏠", layout="wide")

RESULTS = RACINE / "results"

# Survol de la souris : tout texte coupé par « … » affiche son contenu complet (attribut title du navigateur).
import streamlit.components.v1 as components

components.html(r"""<script>
const doc = window.parent.document;
const SEL = ['[data-testid="stMetricLabel"]', '[data-testid="stMetricValue"]', '[data-testid="stMetricDelta"]',
             'button[role="tab"]', '[data-testid="stSidebar"] a', '[data-testid="stExpander"] summary',
             'label', '[data-testid="stCaptionContainer"]', '.stButton button', '.stDownloadButton button'];
function fill() {
  doc.querySelectorAll(SEL.join(',')).forEach(function (el) {
    const t = (el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim();
    if (t && el.getAttribute('title') !== t) el.setAttribute('title', t);
  });
}
fill();
if (!window.parent.__titresActifs) {
  window.parent.__titresActifs = true;
  new MutationObserver(fill).observe(doc.body, {childList: true, subtree: true, characterData: true});
}
</script>""", height=0)
LIBELLES = {1: "Vétuste", 2: "Très usé", 3: "Moyen", 4: "Bon", 5: "Très bon"}
# Une couleur par classe, du rouge (mauvais état) au bleu-vert (très bon état)
COLORS = ["#d64550", "#f08a4b", "#f2c14e", "#4fb286", "#1f7a8c"]
TEAL, RED = "#1f7a8c", "#d64550"

from streamlit.delta_generator import DeltaGenerator

_metric = DeltaGenerator.metric
_ACCEPTS_BORDER = "border" in inspect.signature(st.metric).parameters


def _metric_lisible(self, label, value, *args, help=None, border=None, **kwargs):
    """Carte de chiffre : un « ? » ouvre le texte complet (clic ou survol)."""
    if help is None:
        delta = kwargs.get("delta")
        help = f"{label} : {value}" + (f" ({delta})" if delta not in (None, "") else "")
    if _ACCEPTS_BORDER:
        return _metric(self, label, value, *args, help=help, border=border, **kwargs)
    return _metric(self, label, value, *args, help=help, **kwargs)           # anciennes versions de Streamlit


DeltaGenerator.metric = _metric_lisible


def is_mobile() -> bool:
    """Téléphone ou tablette, d'après l'en-tête User-Agent de la requête."""
    try:
        ua = st.context.headers.get("User-Agent", "")
    except Exception:
        return False
    return any(k in ua for k in ("Mobile", "Android", "iPhone", "iPad"))


MOBILE = is_mobile()


def roc_curve_points(y_true, score):
    """Courbe ROC et AUC en NumPy pur (une classe contre les autres)."""
    order = np.argsort(-score, kind="stable")
    y, sc = np.asarray(y_true, dtype=bool)[order], score[order]
    tps, fps = np.cumsum(y), np.cumsum(~y)
    keep = np.r_[np.where(np.diff(sc))[0], len(sc) - 1]
    tpr, fpr = np.r_[0, tps[keep] / tps[-1]], np.r_[0, fps[keep] / fps[-1]]
    return fpr, tpr, float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def package_version(name):
    try:
        return importlib_metadata.version(name)
    except Exception:
        return "non installé"


# ----------------------------------------------------------------- utilitaires
@st.cache_resource(show_spinner="Chargement du modèle TensorFlow…")
def artifacts():
    return load_artifacts()


@st.cache_data
def dataset():
    return pd.read_csv(RACINE / "data" / "kc_house_data.csv")


@st.cache_data
def experiences():
    return pd.read_csv(RESULTS / "experiences.csv")


def read_json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def add_history(rows: pd.DataFrame, source: str):
    """Historique en mémoire, propre à chaque session : aucun fichier partagé sur le serveur."""
    rows = rows.copy()
    rows.insert(0, "source", source)
    rows.insert(0, "horodatage", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
    previous = st.session_state.get("historique")
    st.session_state["historique"] = (rows if previous is None
                                      else pd.concat([previous, rows], ignore_index=True))


def csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


def hero(title, subtitle):
    st.markdown(
        f"""<div style="background:linear-gradient(120deg,#1f7a8c,#4fb286);padding:1.3rem 1.6rem;
        border-radius:14px;margin-bottom:1rem">
        <div style="font-size:clamp(1.3rem,5vw,2rem);font-weight:700;color:white">{title}</div>
        <div style="color:white;opacity:.92">{subtitle}</div></div>""",
        unsafe_allow_html=True)


def cc(field="condition", title="Condition", legend=True):
    """Encodage couleur commun à tous les graphiques : une couleur fixe par classe."""
    return alt.Color(f"{field}:N", title=title,
                     scale=alt.Scale(domain=[1, 2, 3, 4, 5], range=COLORS),
                     legend=alt.Legend(orient="bottom") if legend else None)


def show(chart, height=320):
    """Tous les graphiques : 25 % plus hauts, polices agrandies pour une meilleure lisibilité."""
    size = 11 if MOBILE else 13
    chart = (chart.properties(height=int(height * (1.0 if MOBILE else 1.25))).configure_view(strokeWidth=0)
             .configure_axis(labelFontSize=size, titleFontSize=size + 1)
             .configure_legend(labelFontSize=size, titleFontSize=size + 1, symbolSize=110 if MOBILE else 140))
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:                                              # anciennes versions de Streamlit
        st.altair_chart(chart, use_container_width=True)


def note(text):
    """Explication courte sous un graphique."""
    st.markdown(f"""<div style="border-left:4px solid {TEAL};background:#1f7a8c14;padding:.55rem .9rem;
        border-radius:6px;margin:.2rem 0 1.2rem;font-size:.95rem">💡 {text}</div>""",
                unsafe_allow_html=True)


def donut(counts: pd.DataFrame, field: str):
    return (alt.Chart(counts).mark_arc(innerRadius=55, outerRadius=105, stroke="white")
            .encode(theta="n:Q", color=cc(field),
                    tooltip=[alt.Tooltip(f"{field}:N", title="condition"),
                             alt.Tooltip("n:Q", title="logements")]))


def axis_format(col):
    """Les années ne prennent pas de séparateur de milliers."""
    return "d" if col.startswith("yr_") else ",.0f"


def hist_by_condition(df, col):
    """Histogramme empilé : la couleur donne la part de chaque classe dans chaque intervalle."""
    s = df[col]
    if s.nunique() <= 15:
        d = df.groupby([col, "condition"]).size().reset_index(name="n")
        return (alt.Chart(d).mark_bar().encode(
            x=alt.X(f"{col}:O", title=col), y=alt.Y("n:Q", title="logements"),
            color=cc(), tooltip=[col, "condition", "n"]))
    lo, hi = s.quantile([0.005, 0.995])
    edges = np.linspace(lo, hi, 41)
    bins = pd.cut(s.clip(lo, hi), edges, include_lowest=True, labels=False)
    d = (pd.DataFrame({"bin": bins, "condition": df["condition"]})
         .groupby(["bin", "condition"]).size().reset_index(name="n"))
    d["x0"] = edges[d["bin"].astype(int)]
    d["x1"] = edges[d["bin"].astype(int) + 1]
    return (alt.Chart(d).mark_bar().encode(
        alt.X("x0:Q", bin="binned", title=col, scale=alt.Scale(zero=False), axis=alt.Axis(format=axis_format(col))),
        alt.X2("x1:Q"), y=alt.Y("n:Q", title="logements"),
        color=cc(), tooltip=[alt.Tooltip("x0:Q", title="de", format=axis_format(col)),
                             alt.Tooltip("x1:Q", title="à", format=axis_format(col)), "condition", "n"]))


def box_by_condition(df, col):
    g = df.groupby("condition")[col]
    q = pd.DataFrame({"p5": g.quantile(.05), "q1": g.quantile(.25), "med": g.median(),
                      "q3": g.quantile(.75), "p95": g.quantile(.95)}).reset_index()
    base = alt.Chart(q).encode(x=alt.X("condition:N", title="condition", axis=alt.Axis(labelAngle=0)))
    scale = alt.Scale(zero=False)
    rule = base.mark_rule(strokeWidth=2).encode(
        y=alt.Y("p5:Q", title=col, scale=scale, axis=alt.Axis(format=axis_format(col))),
        y2="p95:Q", color=cc(legend=False))
    bar = base.mark_bar(size=34).encode(y=alt.Y("q1:Q", scale=scale), y2="q3:Q",
                                        color=cc(legend=False),
                                        tooltip=["condition", "q1", "med", "q3"])
    med = base.mark_tick(color="white", size=34, thickness=3).encode(y=alt.Y("med:Q", scale=scale))
    return rule + bar + med


# --------------------------------------------------------------------- accueil
def page_accueil():
    hero("🏠 Prédiction de la condition des logements",
         "Réseau de neurones artificiels (TensorFlow/Keras) · Projet Master 2 IA et Big Data")
    meta = artifacts()[2]
    final = read_json("metriques_finales.json")
    exp = experiences()
    k = st.columns(5)
    k[0].metric("F1 macro (test)", f"{final['test']['f1_macro']:.3f}", border=True)
    k[1].metric("Accuracy (test)", f"{final['test']['accuracy']:.1%}", border=True)
    k[2].metric("ROC-AUC (test)", f"{final['test']['roc_auc_ovr']:.3f}", border=True)
    k[3].metric("Expériences", len(exp), border=True)
    k[4].metric("Modèle retenu", meta["nom"].replace("ANN_Model_", "ANN n°"), border=True)

    a, b = st.columns([1, 1.4])
    with a:
        st.subheader("Répartition de la cible")
        df = dataset()
        counts = df.condition.value_counts().sort_index().rename_axis("condition").reset_index(name="n")
        show(donut(counts, "condition"), 300)
        note("La classe 3 domine (65 %). Répondre toujours « 3 » donnerait déjà 65 % d'accuracy : "
             "c'est pourquoi la métrique principale est le F1 macro.")
    with b:
        st.subheader("Les 10 meilleures expériences (F1 macro, validation)")
        top = exp.sort_values("val_f1_macro", ascending=False).head(10)
        show(alt.Chart(top).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("val_f1_macro:Q", title="F1 macro"),
            y=alt.Y("modele:N", sort="-x", title=None),
            color=alt.Color("famille:N", title="Famille", scale=alt.Scale(scheme="tableau10")),
            tooltip=["modele", "changement", alt.Tooltip("val_f1_macro:Q", format=".3f")]), 300)
        note("Plus la barre est longue, meilleur est le F1 macro. La couleur indique le type de réglage modifié.")

    st.subheader("Démarche")
    steps = [("1. Analyse", "21 613 ventes, 5 classes ordonnées et très déséquilibrées."),
             ("2. Prétraitement", "Découpage 70/15/15 sans fuite, log, standardisation, one-hot."),
             ("3. Expériences", "30 réseaux comparés : couches, activations, optimiseurs, régularisation."),
             ("4. Test final", "Évaluation unique sur des logements jamais vus."),
             ("5. Application", "Prédiction individuelle, en lot et suivi des résultats.")]
    for col, (t, d) in zip(st.columns(5), steps):
        col.markdown(f"""<div style="border-left:5px solid {TEAL};background:#1f7a8c14;
            padding:.7rem .9rem;border-radius:8px;height:100%"><b>{t}</b><br>
            <span style="font-size:.9rem">{d}</span></div>""", unsafe_allow_html=True)
    st.write("")
    with st.expander("Lexique des métriques (en bref)"):
        st.markdown(
            "- **Accuracy** : part des prédictions exactes.\n"
            "- **F1 macro** : moyenne du F1 de chaque classe, toutes comptant autant. Métrique principale.\n"
            "- **Précision** : parmi les logements annoncés « classe k », part qui l'est vraiment.\n"
            "- **Rappel** : parmi les vrais « classe k », part retrouvée par le modèle.\n"
            "- **ROC-AUC** : capacité à séparer une classe des autres (0,5 = hasard, 1 = parfait).\n"
            "- **Kappa quadratique** : accord avec la réalité en tenant compte de l'ordre (0 = hasard, 1 = parfait).\n"
            "- **MAE ordinale** : écart moyen, en niveaux, entre condition prédite et réelle.")
    with st.expander("Comment fonctionne le réseau de neurones ?"):
        st.write("Chaque couche calcule une somme pondérée de ses entrées puis applique une fonction "
                 "d'activation. TensorFlow ajuste les poids par rétropropagation pour réduire "
                 "l'erreur. La sortie (Softmax) donne une probabilité pour chacune des cinq classes.")
    st.warning("Outil pédagogique : les classes rares (1 et 2) sont mal reconnues. "
               "Il ne remplace pas une inspection du logement.")


# ----------------------------------------------------------------- exploration
def page_exploration():
    hero("📊 Exploration des données", "Filtrez le jeu de données et explorez la variable cible")
    full = dataset()
    with st.expander("Filtres", expanded=True):
        a, b, c = st.columns(3)
        grade = a.slider("Grade", 1, 13, (1, 13))
        years = b.slider("Année de construction", 1900, 2015, (1900, 2015))
        conds = c.multiselect("Condition", [1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5])
    df = full[full.grade.between(*grade) & full.yr_built.between(*years) & full.condition.isin(conds)]
    if df.empty:
        st.warning("Aucun logement ne correspond à ces filtres.")
        return
    k = st.columns(5)
    k[0].metric("Logements", f"{len(df):,}".replace(",", " "), border=True)
    k[1].metric("Condition moyenne", f"{df.condition.mean():.2f}", border=True)
    k[2].metric("Année médiane", int(df.yr_built.median()), border=True)
    k[3].metric("Surface médiane (pieds²)", int(df.sqft_living.median()), border=True)
    k[4].metric("Rénovés", f"{(df.yr_renovated > 0).mean():.1%}", border=True)

    t1, t2, t3, t4, t5, t6 = st.tabs(["🗂️ Données", "📈 Distributions", "🔗 Relations",
                                       "🔥 Corrélations", "🎯 Cible", "🗺️ Carte"])
    with t1:
        q = st.columns(4)
        q[0].metric("Valeurs manquantes", int(full.isna().sum().sum()), border=True)
        q[1].metric("Lignes dupliquées", int(full.duplicated().sum()), border=True)
        q[2].metric("Identifiants répétés", int(full.id.duplicated().sum()), border=True)
        q[3].metric("Variables", full.shape[1] - 1, border=True)
        st.dataframe(df.head(500), hide_index=True)
        st.caption("500 premières lignes.")
        st.subheader("Statistiques descriptives")
        st.dataframe(df.drop(columns="id").describe().T.round(2))
    with t2:
        col = st.selectbox("Variable", [c for c in full.columns if c not in ("id", "date", "condition")],
                           index=full.columns.drop(["id", "date", "condition"]).get_loc("yr_built"))
        a, b = st.columns(2)
        with a:
            st.caption("Distribution, colorée par condition")
            show(hist_by_condition(df, col), 300)
        with b:
            st.caption("Médiane, quartiles et 5e-95e percentiles par condition")
            show(box_by_condition(df, col), 300)
        note("Gauche : nombre de logements par valeur, coloré par condition. Droite : la boîte contient la "
             "moitié centrale des logements de chaque condition, le trait blanc est la médiane, "
             "les traits fins vont du 5e au 95e centile.")
    with t3:
        num = [c for c in full.columns if c not in ("id", "date", "condition")]
        a, b = st.columns(2)
        xv = a.selectbox("Axe horizontal", num, index=num.index("sqft_living"))
        yv = b.selectbox("Axe vertical", num, index=num.index("grade"))
        sample = df.sample(min(len(df), 3000), random_state=0)
        show(alt.Chart(sample).mark_circle(size=40, opacity=.6).encode(
            x=alt.X(f"{xv}:Q", scale=alt.Scale(zero=False)), y=alt.Y(f"{yv}:Q", scale=alt.Scale(zero=False)),
            color=cc(), tooltip=["condition", xv, yv]), 380)
        note("Chaque point est un logement (3 000 au plus). Si les couleurs se mélangent partout, "
             "ces deux variables ne séparent pas bien les conditions.")
        st.subheader("Profil moyen de chaque condition")
        pv = ["yr_built", "grade", "sqft_living", "sqft_lot", "floors", "bathrooms", "bedrooms", "view",
              "waterfront", "price"]
        z = (df.groupby("condition")[pv].mean() - full[pv].mean()) / full[pv].std()
        zl = z.reset_index().melt("condition", var_name="variable", value_name="ecart")
        base = alt.Chart(zl).encode(x=alt.X("condition:O", title="condition", axis=alt.Axis(labelAngle=0)),
                                    y=alt.Y("variable:N", sort=pv, title=None))
        heat = base.mark_rect().encode(color=alt.Color(
            "ecart:Q", title="écart (σ)", scale=alt.Scale(scheme="redblue", domain=[-1, 1], clamp=True)),
            tooltip=["condition", "variable", alt.Tooltip("ecart:Q", format="+.2f")])
        txt = base.mark_text(fontSize=13, fontWeight="bold").encode(
            text=alt.Text("ecart:Q", format="+.2f"),
            color=alt.condition((alt.datum.ecart > 0.6) | (alt.datum.ecart < -0.6),
                                alt.value("white"), alt.value("#222")))
        show(heat + txt, 330)
        note("Chaque case compare la moyenne d'une variable, pour une condition, à la moyenne générale "
             "(en écarts-types). Bleu = au-dessus, rouge = en dessous. Ex. : les logements de condition 5 "
             "sont-ils plus récents ou plus grands ?")
    with t4:
        corr = df.drop(columns=["id"]).corr(numeric_only=True, method="spearman")
        long = corr.reset_index().melt("index", var_name="v2", value_name="rho").rename(columns={"index": "v1"})
        base = alt.Chart(long).encode(x=alt.X("v1:N", title=None, sort=list(corr.columns)),
                                      y=alt.Y("v2:N", title=None, sort=list(corr.columns)))
        heat = base.mark_rect().encode(color=alt.Color(
            "rho:Q", title="Spearman", scale=alt.Scale(scheme="redblue", domain=[-1, 1])),
            tooltip=["v1", "v2", alt.Tooltip("rho:Q", format=".2f")])
        text = base.mark_text(fontSize=11).encode(
            text=alt.Text("rho:Q", format=".2f"),
            color=alt.condition((alt.datum.rho > 0.6) | (alt.datum.rho < -0.6),
                                alt.value("white"), alt.value("#333")))
        st.subheader("Matrice de corrélation")
        show(heat if MOBILE else heat + text, 560)
        note("Chaque case donne le lien entre deux variables, de -1 à +1. <b>Bleu</b> : elles augmentent ensemble. "
             "<b>Rouge</b> : l'une augmente quand l'autre diminue. <b>Blanc</b> : pas de lien. "
             "La diagonale vaut 1 (une variable avec elle-même).")
        st.subheader("Variables les plus liées à la condition")
        sc = corr["condition"].drop("condition").sort_values().rename("rho").reset_index()
        show(alt.Chart(sc).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("rho:Q", title="corrélation de Spearman avec la condition"),
            y=alt.Y("index:N", sort=None, title=None),
            color=alt.condition(alt.datum.rho > 0, alt.value(TEAL), alt.value(RED)),
            tooltip=["index", alt.Tooltip("rho:Q", format=".3f")]), 420)
        note("Bleu-vert : la variable augmente avec la condition. Rouge : elle diminue. Les liens restent faibles "
             "(moins de 0,4 en valeur absolue) : la condition est difficile à prédire.")
    with t5:
        counts = df.condition.value_counts().sort_index().rename_axis("condition").reset_index(name="n")
        counts["%"] = (100 * counts.n / counts.n.sum()).round(2)
        a, b = st.columns([1, 1.3])
        with a:
            st.caption("Effectifs par classe")
            show(alt.Chart(counts).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("condition:N", axis=alt.Axis(labelAngle=0)), y=alt.Y("n:Q", title="logements"),
                color=cc(legend=False), tooltip=["condition", "n", "%"]), 300)
            st.dataframe(counts, hide_index=True)
        with b:
            st.caption("Part de chaque condition selon l'époque de construction")
            d = df.assign(epoque=(df.yr_built // 10 * 10)).groupby(["epoque", "condition"]).size() \
                  .reset_index(name="n")
            show(alt.Chart(d).mark_area().encode(
                x=alt.X("epoque:Q", title="décennie de construction", axis=alt.Axis(format="d")),
                y=alt.Y("n:Q", stack="normalize", title="part"), color=cc(),
                tooltip=["epoque", "condition", "n"]), 300)
        note("Gauche : très peu de logements en classes 1 et 2. Droite : les logements anciens "
             "ont plus souvent une condition basse ou haute que les récents, qui sont presque tous notés 3.")
        st.caption("Condition selon le grade (nombre de logements)")
        d = df.groupby(["grade", "condition"]).size().reset_index(name="n")
        show(alt.Chart(d).mark_rect().encode(
            x=alt.X("grade:O"), y=alt.Y("condition:O", sort="descending"),
            color=alt.Color("n:Q", scale=alt.Scale(scheme="tealblues", type="sqrt"), title="logements"),
            tooltip=["grade", "condition", "n"]), 240)
        note("Plus la case est foncée, plus il y a de logements. On voit où se concentrent les classes selon la qualité de construction.")
        st.caption("Condition selon la rénovation")
        rr = df.assign(renove=np.where(df.yr_renovated > 0, "Rénové", "Jamais rénové")) \
               .groupby(["renove", "condition"]).size().reset_index(name="n")
        show(alt.Chart(rr).mark_bar().encode(
            y=alt.Y("renove:N", title=None), x=alt.X("n:Q", stack="normalize", title="part", axis=alt.Axis(format="%")),
            color=cc(), tooltip=["renove", "condition", "n"]), 140)
        note("Compare la répartition des conditions entre logements rénovés et jamais rénovés.")
    with t6:
        st.caption("Chaque point est un logement (échantillon de 4 500 au plus), coloré par condition.")
        sample = df.sample(min(len(df), 4500), random_state=0)
        show(alt.Chart(sample).mark_circle(size=22, opacity=.65).encode(
            x=alt.X("long:Q", scale=alt.Scale(zero=False), title="longitude"),
            y=alt.Y("lat:Q", scale=alt.Scale(zero=False), title="latitude"),
            color=cc(), tooltip=["condition", "grade", "yr_built", "zipcode"]), 560)
        note("Chaque point est un logement du comté de King. Les couleurs permettent de repérer des quartiers "
             "où certaines conditions dominent.")


# ------------------------------------------------------------------ prédiction
def page_prediction():
    hero("🔮 Prédiction individuelle", "Décrivez un logement : le réseau estime sa condition de 1 à 5")
    model, prep, meta = artifacts()
    d = meta["defaults"]
    zipcode = st.selectbox("Code postal (zipcode)", sorted(meta["zipcodes"], key=int))
    lat0, long0 = meta["zipcodes"][zipcode]
    with st.form("formulaire"):
        a, b, c = st.columns(3)
        row = {
            "bedrooms": a.number_input("Chambres", 0, 20, int(d["bedrooms"])),
            "bathrooms": a.number_input("Salles de bain", 0.0, 10.0, float(d["bathrooms"]), 0.25),
            "floors": a.number_input("Étages", 1.0, 4.0, float(d["floors"]), 0.5),
            "grade": a.slider("Grade (qualité de construction)", 1, 13, int(d["grade"])),
            "view": a.slider("Vue", 0, 4, 0),
            "waterfront": int(a.checkbox("En bord de l'eau")),
            "sqft_above": b.number_input("Surface hors sous-sol (pieds²)", 200, 15000,
                                         int(d["sqft_above"])),
            "sqft_basement": b.number_input("Surface du sous-sol (pieds²)", 0, 6000, 0),
            "sqft_lot": b.number_input("Surface du terrain (pieds²)", 300, 2_000_000,
                                       int(d["sqft_lot"])),
            "sqft_living15": b.number_input("Surface habitable des 15 voisins", 200, 8000,
                                            int(d["sqft_living15"])),
            "sqft_lot15": b.number_input("Terrain des 15 voisins", 300, 1_000_000,
                                         int(d["sqft_lot15"])),
            "yr_built": c.number_input("Année de construction", 1900, 2015, int(d["yr_built"])),
            "yr_renovated": c.number_input("Année de rénovation (0 = jamais)", 0, 2015, 0),
            "lat": c.number_input("Latitude", 47.0, 48.0, lat0, format="%.4f", key=f"lat_{zipcode}"),
            "long": c.number_input("Longitude", -123.0, -121.0, long0, format="%.4f",
                                   key=f"long_{zipcode}"),
        }
        c.caption("La surface habitable = hors sous-sol + sous-sol.")
        submitted = st.form_submit_button("Prédire la condition", type="primary")
    if not submitted:
        return
    row["sqft_living"] = row["sqft_above"] + row["sqft_basement"]
    row["zipcode"] = int(zipcode)
    X = pd.DataFrame([row])[RAW_FEATURES]
    errors = validate(X)
    if errors:
        for e in errors:
            st.error(e)
        return
    for w in warnings_for(X, meta):
        st.warning(w)
    result = predict(X, model, prep, meta)
    k = int(result.condition_predite.iloc[0])
    p = result[PROBA_COLS].iloc[0].to_numpy()
    st.markdown(f"""<div style="background:{COLORS[k-1]};color:{'#222' if k == 3 else 'white'};
        padding:1rem 1.4rem;border-radius:14px;margin:.6rem 0">
        <span style="font-size:.95rem">Condition prédite</span><br>
        <span style="font-size:2.2rem;font-weight:700">{k} / 5 · {LIBELLES[k]}</span></div>""",
                unsafe_allow_html=True)
    m = st.columns(3)
    m[0].metric("Confiance (probabilité la plus haute)", f"{p.max():.1%}", border=True)
    m[1].metric("Condition attendue (moyenne pondérée)", f"{(p * np.arange(1, 6)).sum():.2f}", border=True)
    full = dataset()
    near = full[(full.yr_built - row["yr_built"]).abs() <= 5]
    m[2].metric("Condition moyenne, logements construits à ±5 ans", f"{near.condition.mean():.2f}",
                border=True)

    a, b = st.columns(2)
    with a:
        st.subheader("Probabilité par classe")
        pr = pd.DataFrame({"condition": range(1, 6), "libelle": [LIBELLES[i] for i in range(1, 6)],
                           "probabilite": p})
        show(alt.Chart(pr).mark_bar(cornerRadiusEnd=5).encode(
            x=alt.X("probabilite:Q", title="probabilité", axis=alt.Axis(format="%")),
            y=alt.Y("libelle:N", sort=[LIBELLES[i] for i in range(1, 6)], title=None),
            color=cc(legend=False),
            tooltip=["condition", "libelle", alt.Tooltip("probabilite:Q", format=".2%")]), 280)
    with b:
        st.subheader("Où se situe ce logement ?")
        labels = {"grade": "Grade", "sqft_living": "Surface habitable", "sqft_lot": "Terrain",
                  "bedrooms": "Chambres", "bathrooms": "Salles de bain", "floors": "Étages",
                  "yr_built": "Année"}
        pct = pd.DataFrame({"variable": list(labels.values()),
                            "centile": [100 * (full[c] <= row[c]).mean() for c in labels]})
        show(alt.Chart(pct).mark_bar(cornerRadiusEnd=5).encode(
            x=alt.X("centile:Q", title="centile parmi les 21 613 ventes",
                    scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("variable:N", sort=None, title=None),
            color=alt.Color("centile:Q", scale=alt.Scale(scheme="tealblues"), legend=None),
            tooltip=["variable", alt.Tooltip("centile:Q", format=".0f")]), 280)
    note("Gauche : probabilité estimée par le réseau pour chaque condition (la plus longue barre est la prédiction). "
         "Droite : position du logement parmi toutes les ventes (100 = plus grand que tous les autres).")
    st.caption("Condition réelle des logements construits à ±5 ans de cette année")
    dist = near.condition.value_counts(normalize=True).sort_index().rename_axis("condition") \
               .reset_index(name="part")
    show(alt.Chart(dist).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("condition:N", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("part:Q", axis=alt.Axis(format="%")), color=cc(legend=False),
        tooltip=["condition", alt.Tooltip("part:Q", format=".1%")]), 200)
    st.subheader("Pourquoi cette prédiction ?")
    eff = local_effects(X, model, prep, meta).head(10)
    show(alt.Chart(eff).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("effet:Q", title=f"effet sur la probabilité de la condition {k}", axis=alt.Axis(format="+.0%")),
        y=alt.Y("variable:N", sort=None, title=None),
        color=alt.condition(alt.datum.effet > 0, alt.value(TEAL), alt.value(RED)),
        tooltip=["variable", "valeur", "valeur_typique", alt.Tooltip("effet:Q", format="+.1%")]), 320)
    note(f"Pour chaque variable, on la remplace par une valeur typique (médiane) et on mesure le changement de "
         f"probabilité de la condition {k}. Bleu-vert : la valeur saisie renforce cette prédiction. Rouge : elle "
         f"l'affaiblit. C'est une association observée par le modèle, pas une relation de cause à effet.")
    st.subheader("Et si on changeait un paramètre ?")

    def sweep(col, values):
        grid = pd.concat([X] * len(values), ignore_index=True)
        grid[col] = values
        pr = predict(grid, model, prep, meta)[PROBA_COLS]
        pr.columns = range(1, 6)
        pr[col] = values
        return pr.melt(col, var_name="condition", value_name="probabilite")

    def curves(col, values, title):
        line = alt.Chart(sweep(col, values)).mark_line(point=True, strokeWidth=2.5).encode(
            x=alt.X(f"{col}:Q", title=title, axis=alt.Axis(format="d")),
            y=alt.Y("probabilite:Q", title="probabilité", axis=alt.Axis(format="%")), color=cc(),
            tooltip=[col, "condition", alt.Tooltip("probabilite:Q", format=".1%")])
        rule = alt.Chart(pd.DataFrame({"x": [row[col]]})).mark_rule(strokeDash=[5, 4], color="#888").encode(x="x:Q")
        return line + rule

    top = int(row["yr_renovated"]) if row["yr_renovated"] > 0 else 2015
    a, b = st.columns(2)
    with a:
        st.caption("Année de construction")
        show(curves("yr_built", list(range(1900, max(top, 1900) + 1, 5)), "année de construction"), 300)
    with b:
        st.caption("Grade (qualité de construction)")
        show(curves("grade", list(range(1, 14)), "grade"), 300)
    note("Chaque courbe montre comment la probabilité de chaque condition change si on modifie seulement cette "
         "variable. Le trait pointillé marque la valeur saisie.")
    add_history(pd.concat([X, result], axis=1), "individuelle")


# ------------------------------------------------------------------------- lot
def page_lot():
    hero("📦 Prédiction en lot", "Importez un CSV : le prétraitement et la prédiction sont automatiques")
    model, prep, meta = artifacts()
    st.write("Colonnes nécessaires : " + ", ".join(f"`{c}`" for c in RAW_FEATURES))
    example = RACINE / "data" / "exemple_lot.csv"
    st.download_button("Télécharger un fichier d'exemple", example.read_bytes(), "exemple_lot.csv")
    file = st.file_uploader("Fichier CSV", type="csv")
    if file is None:
        return
    try:
        df = pd.read_csv(io.BytesIO(file.getvalue()))
    except Exception as exc:
        st.error(f"Lecture impossible : {exc}")
        return
    errors = validate(df)
    if errors:
        for e in errors:
            st.error(e)
        return
    for w in warnings_for(df[RAW_FEATURES].apply(pd.to_numeric), meta):
        st.warning(w)
    if st.button("Lancer les prédictions", type="primary"):
        result = predict(df, model, prep, meta)
        output = pd.concat([df.drop(columns=result.columns, errors="ignore"), result], axis=1)
        st.session_state["lot"] = (file.file_id, output)
        add_history(pd.concat([df[RAW_FEATURES], result], axis=1), "lot")
    saved = st.session_state.get("lot")
    if not (saved and saved[0] == file.file_id):
        return
    output = saved[1]
    conf = output[PROBA_COLS].max(axis=1)
    k = st.columns(4)
    k[0].metric("Logements traités", len(output), border=True)
    k[1].metric("Classe la plus fréquente", int(output.condition_predite.mode().iloc[0]), border=True)
    k[2].metric("Confiance moyenne", f"{conf.mean():.1%}", border=True)
    k[3].metric("Prédictions peu sûres (< 50 %)", int((conf < .5).sum()), border=True)
    a, b = st.columns(2)
    with a:
        st.subheader("Classes prédites")
        counts = output.condition_predite.value_counts().sort_index() \
                       .rename_axis("condition").reset_index(name="n")
        show(donut(counts.rename(columns={"condition": "condition_predite"}), "condition_predite"), 280)
    with b:
        st.subheader("Confiance des prédictions")
        d = pd.DataFrame({"debut": np.minimum(np.floor(conf * 10) / 10, 0.9),
                          "condition": output.condition_predite})
        g = d.groupby(["debut", "condition"]).size().reset_index(name="n")
        g["fin"] = g.debut + 0.1
        show(alt.Chart(g).mark_bar().encode(
            x=alt.X("debut:Q", bin="binned", title="confiance", axis=alt.Axis(format="%"),
                     scale=alt.Scale(domain=[0, 1])),
            x2="fin:Q", y=alt.Y("n:Q", title="logements"), color=cc(),
            tooltip=[alt.Tooltip("debut:Q", title="de", format=".0%"),
                     alt.Tooltip("fin:Q", title="à", format=".0%"), "condition", "n"]), 280)
    note("Gauche : répartition des classes prédites sur le fichier. Droite : confiance de chaque prédiction "
         "(les confiances basses signalent les logements incertains).")
    if {"lat", "long"} <= set(output.columns):
        st.subheader("Carte des logements, colorés par condition prédite")
        show(alt.Chart(output.head(4500)).mark_circle(size=60, opacity=.8).encode(
            x=alt.X("long:Q", scale=alt.Scale(zero=False), title="longitude"),
            y=alt.Y("lat:Q", scale=alt.Scale(zero=False), title="latitude"),
            color=cc("condition_predite"), tooltip=["condition_predite", "grade", "yr_built"]), 380)
    st.subheader("Résultats détaillés")
    st.dataframe(output, column_config={c: st.column_config.ProgressColumn(
        c.replace("proba_condition_", "P(")+")", min_value=0, max_value=1, format="%.2f")
        for c in PROBA_COLS})
    st.download_button("Télécharger les prédictions", csv_bytes(output), "predictions.csv",
                       type="primary")


# ----------------------------------------------------------------- performances
def page_performances():
    hero("🏆 Performances du modèle", "Réseau retenu, résultats sur validation et test, courbes d'apprentissage")
    model, _, meta = artifacts()
    final = read_json("metriques_finales.json")
    exp = experiences()
    st.subheader(f"Modèle retenu : {meta['nom']}")
    k = st.columns(4)
    for col, (name, key) in zip(k, [("F1 macro", "f1_macro"), ("Accuracy", "accuracy"),
                                    ("Kappa quadratique", "kappa_quadratique"), ("ROC-AUC", "roc_auc_ovr")]):
        col.metric(f"{name} (test)", f"{final['test'][key]:.3f}",
                   f"{final['test'][key] - final['val'][key]:+.3f} vs validation", border=True)

    t1, t2, t3, t4, t5 = st.tabs(["🧠 Modèle", "📉 Apprentissage", "🎯 Test", "🧪 Expériences",
                                   "🔁 Robustesse"])
    with t1:
        lines = []
        model.summary(print_fn=lambda s, **_: lines.append(s))
        a, b = st.columns([1.6, 1])
        a.write("**Architecture**")
        a.code("\n".join(lines), language=None)
        b.write("**Hyperparamètres**")
        b.json(meta["config"])
        note("Chaque couche Dense calcule des sommes pondérées puis applique ReLU. La dernière couche (Softmax) "
             "donne 5 probabilités de somme 1. Le nombre de paramètres est le nombre de poids appris.")
    with t2:
        h = pd.DataFrame(read_json("historique_meilleur.json"))
        h["epoque"] = np.arange(1, len(h) + 1)
        best = int(h.val_f1_macro.idxmax()) + 1
        rule = alt.Chart(pd.DataFrame({"x": [best]})).mark_rule(strokeDash=[5, 4], color="#888").encode(x="x:Q")

        def curves(cols, title, names):
            d = h.melt("epoque", cols, var_name="courbe", value_name="valeur")
            d["courbe"] = d.courbe.map(names)
            line = alt.Chart(d).mark_line(strokeWidth=2.5).encode(
                x=alt.X("epoque:Q", title="époque"), y=alt.Y("valeur:Q", title=title, scale=alt.Scale(zero=False)),
                color=alt.Color("courbe:N", title=None, scale=alt.Scale(range=[TEAL, RED]),
                                legend=alt.Legend(orient="bottom")),
                tooltip=["courbe", "epoque", alt.Tooltip("valeur:Q", format=".4f")])
            return line + rule
        a, b, c = st.columns(3)
        with a:
            st.caption("Perte")
            show(curves(["loss", "val_loss"], "perte", {"loss": "train", "val_loss": "validation"}), 300)
        with b:
            st.caption("Accuracy")
            show(curves(["accuracy", "val_accuracy"], "accuracy",
                        {"accuracy": "train", "val_accuracy": "validation"}), 300)
        with c:
            st.caption("F1 macro (validation)")
            d = h[["epoque", "val_f1_macro"]]
            show(alt.Chart(d).mark_area(line={"color": TEAL}, color=alt.Gradient(
                gradient="linear", stops=[alt.GradientStop(color="#1f7a8c11", offset=0),
                                          alt.GradientStop(color="#1f7a8c88", offset=1)],
                x1=1, x2=1, y1=1, y2=0)).encode(
                x=alt.X("epoque:Q", title="époque"), y=alt.Y("val_f1_macro:Q", title="F1 macro",
                                                              scale=alt.Scale(zero=False))) + rule, 300)
        note(f"Perte : erreur du réseau (plus bas = mieux). Si la courbe de validation remonte alors que celle du train "
             f"descend, c'est du surapprentissage. Trait pointillé : meilleure époque ({best}), dont les poids sont conservés.")
    with t3:
        a, b = st.columns(2)
        with a:
            st.caption("Train, validation et test")
            names = {"f1_macro": "F1 macro", "accuracy": "Accuracy", "balanced_accuracy": "Accuracy équilibrée",
                     "kappa_quadratique": "Kappa quad.", "roc_auc_ovr": "ROC-AUC"}
            rows = [{"metrique": v, "ensemble": s, "valeur": final[s][k_]}
                    for s in ("train", "val", "test") for k_, v in names.items()]
            show(alt.Chart(pd.DataFrame(rows)).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X("metrique:N", title=None, sort=list(names.values()), axis=alt.Axis(labelAngle=-30, labelOverlap=False)),
                xOffset="ensemble:N", y=alt.Y("valeur:Q", title=None),
                color=alt.Color("ensemble:N", title=None, sort=["train", "val", "test"],
                                scale=alt.Scale(domain=["train", "val", "test"],
                                                range=["#8d99ae", "#f2c14e", TEAL]),
                                legend=alt.Legend(orient="bottom")),
                tooltip=["metrique", "ensemble", alt.Tooltip("valeur:Q", format=".3f")]), 320)
        with b:
            st.caption("Matrice de confusion (test)")
            mode = st.radio("Affichage", ["Effectifs", "% par classe réelle"], horizontal=True,
                            label_visibility="collapsed")
            cm = pd.read_csv(RESULTS / "matrice_confusion_test.csv", index_col=0)
            cm.index = cm.columns = range(1, 6)
            long = cm.rename_axis("reel").reset_index().melt("reel", var_name="predit", value_name="n")
            long["pct"] = long.n / long.groupby("reel").n.transform("sum")
            f, fmt, thr = ("n", "d", long.n.max() / 2) if mode == "Effectifs" else ("pct", ".0%", .5)
            base = alt.Chart(long).encode(x=alt.X("predit:O", title="prédit", axis=alt.Axis(labelAngle=0)),
                                          y=alt.Y("reel:O", title="réel", sort="descending"))
            rect = base.mark_rect().encode(color=alt.Color(f"{f}:Q", scale=alt.Scale(scheme="teals"), legend=None),
                                           tooltip=["reel", "predit", "n", alt.Tooltip("pct:Q", format=".1%")])
            text = base.mark_text(fontSize=13).encode(
                text=alt.Text(f"{f}:Q", format=fmt),
                color=alt.condition(alt.datum[f] > thr, alt.value("white"), alt.value("#222")))
            show(rect + text, 320)
        note("Gauche : le train dépasse la validation, signe d'un léger surapprentissage. "
             "Droite : chaque ligne est la vraie condition, chaque colonne la condition prédite ; "
             "la diagonale contient les bonnes réponses.")
        a, b = st.columns(2)
        with a:
            st.caption("Précision, rappel et F1 par classe (test)")
            rep = pd.read_csv(RESULTS / "rapport_classification_test.csv", index_col=0).iloc[:5]
            rep.index = range(1, 6)
            d = rep.rename_axis("condition").reset_index().melt(
                "condition", ["precision", "recall", "f1-score"], var_name="metrique", value_name="valeur")
            show(alt.Chart(d).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X("condition:N", axis=alt.Axis(labelAngle=0)), xOffset="metrique:N",
                y=alt.Y("valeur:Q", title=None, scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("metrique:N", title=None, scale=alt.Scale(scheme="set2"),
                                legend=alt.Legend(orient="bottom")),
                tooltip=["condition", "metrique", alt.Tooltip("valeur:Q", format=".2f")]), 300)
            st.caption("Effectifs de test : " + " · ".join(
                f"classe {i} : {int(n)}" for i, n in rep.support.items()))
        with b:
            st.caption("Courbes ROC, une classe contre les autres (test)")
            t = pd.read_csv(RESULTS / "predictions_test.csv")
            parts = []
            for c in range(1, 6):
                fpr, tpr, area = roc_curve_points(t.condition_reelle == c, t[f"proba_condition_{c}"].to_numpy())
                parts.append(pd.DataFrame({"fpr": fpr, "tpr": tpr, "classe": f"{c} (AUC {area:.2f})"}))
            roc = pd.concat(parts)
            labels = roc.classe.unique().tolist()
            lines = alt.Chart(roc).mark_line(strokeWidth=2.2).encode(
                x=alt.X("fpr:Q", title="faux positifs"), y=alt.Y("tpr:Q", title="vrais positifs"),
                color=alt.Color("classe:N", title="Condition", scale=alt.Scale(domain=labels, range=COLORS),
                                legend=alt.Legend(orient="bottom", columns=3)))
            diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
                strokeDash=[5, 4], color="#888").encode(x="x:Q", y="y:Q")
            show(lines + diag, 300)
        note("Précision : parmi les logements annoncés « classe k », la part qui l'est vraiment. Rappel : parmi les "
             "vrais « classe k », la part retrouvée. ROC : plus la courbe approche le coin haut-gauche, mieux la "
             "classe est séparée des autres (diagonale = hasard).")
        conf = t[PROBA_COLS].max(axis=1)
        a, b = st.columns(2)
        with a:
            st.caption("Confiance : bonnes et mauvaises réponses")
            d = pd.DataFrame({"debut": np.minimum(np.floor(conf * 10) / 10, 0.9), "resultat": t.resultat})
            g = d.groupby(["debut", "resultat"]).size().reset_index(name="n")
            g["fin"] = g.debut + 0.1
            show(alt.Chart(g).mark_bar(opacity=.9).encode(
                x=alt.X("debut:Q", bin="binned", title="confiance", axis=alt.Axis(format="%"),
                        scale=alt.Scale(domain=[0, 1])), x2="fin:Q", y=alt.Y("n:Q", title="logements"),
                color=alt.Color("resultat:N", title=None, scale=alt.Scale(
                    domain=["correct", "incorrect"], range=[TEAL, RED]), legend=alt.Legend(orient="bottom")),
                tooltip=["resultat", "n"]), 300)
        with b:
            st.caption("Gravité des erreurs")
            gap = (t.condition_reelle - t.condition_predite).abs().value_counts().sort_index() \
                    .rename_axis("ecart").reset_index(name="n")
            gap["part"] = gap.n / gap.n.sum()
            gap["type"] = gap.ecart.map(lambda e: "exact" if e == 0 else ("1 niveau" if e == 1 else "2 niveaux ou plus"))
            show(alt.Chart(gap).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("ecart:O", title="écart entre condition réelle et prédite (niveaux)",
                        axis=alt.Axis(labelAngle=0)),
                y=alt.Y("part:Q", title="part des logements", axis=alt.Axis(format="%")),
                color=alt.Color("type:N", title=None, scale=alt.Scale(
                    domain=["exact", "1 niveau", "2 niveaux ou plus"], range=[TEAL, "#f2c14e", RED]),
                    legend=alt.Legend(orient="bottom")),
                tooltip=["ecart", "n", alt.Tooltip("part:Q", format=".1%")]), 300)
        err = gap[gap.ecart > 0]
        un = err.loc[err.ecart == 1, "n"].sum() / err.n.sum()
        note(f"Droite : {un:.0%} des erreurs ne dépassent pas un niveau d'écart. Gauche : en rouge, les réponses fausses ; "
             f"leur confiance montre si le modèle hésite quand il se trompe.")
        low, high = final["intervalle_95_f1_macro_test"]
        st.info(f"F1 macro test : {final['test']['f1_macro']:.3f}, intervalle à 95 % [{low:.3f} ; {high:.3f}]. "
                f"Référence « toujours 3 » : {final['reference_toujours_3_test']['f1_macro']:.3f}.")
        with st.expander("Rapport de classification complet"):
            st.dataframe(pd.read_csv(RESULTS / "rapport_classification_test.csv", index_col=0).round(3))
    with t4:
        ref = float(exp.loc[exp.modele == "ANN_Model_01", "val_f1_macro"].iloc[0])
        a, b = st.columns(2)
        with a:
            st.caption("F1 macro de validation, toutes les expériences (pointillés : référence)")
            bars = alt.Chart(exp).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X("val_f1_macro:Q", title="F1 macro", scale=alt.Scale(zero=False)),
                y=alt.Y("modele:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelFontSize=10)),
                color=alt.Color("famille:N", title="Famille", scale=alt.Scale(scheme="tableau20"),
                                legend=alt.Legend(columns=2, orient="bottom")),
                tooltip=["modele", "changement", alt.Tooltip("val_f1_macro:Q", format=".3f")])
            line = alt.Chart(pd.DataFrame({"x": [ref]})).mark_rule(strokeDash=[5, 4], color="#888").encode(x="x:Q")
            show(bars + line, 620)
        with b:
            st.caption("Surapprentissage : F1 train contre F1 validation")
            pts = alt.Chart(exp).mark_circle(size=90, opacity=.85).encode(
                x=alt.X("train_f1_macro:Q", title="F1 macro train", scale=alt.Scale(zero=False)),
                y=alt.Y("val_f1_macro:Q", title="F1 macro validation", scale=alt.Scale(zero=False)),
                color=alt.Color("famille:N", legend=None, scale=alt.Scale(scheme="tableau20")),
                tooltip=["modele", "changement", alt.Tooltip("train_f1_macro:Q", format=".3f"),
                         alt.Tooltip("val_f1_macro:Q", format=".3f")])
            lo = float(min(exp.train_f1_macro.min(), exp.val_f1_macro.min()))
            hi = float(max(exp.train_f1_macro.max(), exp.val_f1_macro.max()))
            diag = alt.Chart(pd.DataFrame({"x": [lo, hi], "y": [lo, hi]})).mark_line(
                strokeDash=[5, 4], color="#888").encode(x="x:Q", y="y:Q")
            show(pts + diag, 360)
            st.caption("Plus un point est sous la diagonale, plus le train dépasse la validation.")
            st.caption("Durée d'entraînement (s) et nombre de paramètres")
            show(alt.Chart(exp).mark_circle(opacity=.8).encode(
                x=alt.X("duree_s:Q", title="durée (s)"), y=alt.Y("val_f1_macro:Q", title="F1 validation",
                                                                  scale=alt.Scale(zero=False)),
                size=alt.Size("parametres:Q", title="paramètres"),
                color=alt.Color("famille:N", legend=None, scale=alt.Scale(scheme="tableau20")),
                tooltip=["modele", "duree_s", "parametres"]), 240)
        st.subheader("Effet de chaque réglage sur le F1 macro")
        dd = exp[exp.modele != "ANN_Model_01"].assign(ecart=lambda x: x.val_f1_macro - ref)
        show(alt.Chart(dd).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("ecart:Q", title="écart de F1 macro par rapport à la référence"),
            y=alt.Y("modele:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelFontSize=11)),
            color=alt.condition(alt.datum.ecart > 0, alt.value(TEAL), alt.value(RED)),
            tooltip=["modele", "changement", alt.Tooltip("ecart:Q", format="+.3f")]), 560)
        note("Bleu-vert : le réglage améliore la référence ANN_Model_01. Rouge : il la dégrade. "
             "Avec une seule graine, les petits écarts (moins de 0,01) sont surtout du bruit.")
        cols = ["modele", "changement", "val_f1_macro", "val_accuracy", "val_mae_ordinal", "duree_s"]
        st.dataframe(exp[cols].sort_values("val_f1_macro", ascending=False), hide_index=True,
                     column_config={"val_f1_macro": st.column_config.ProgressColumn(
                         "F1 macro val.", min_value=0, max_value=0.5, format="%.3f")})
    with t5:
        path = RESULTS / "cv_resultats.csv"
        if not path.exists():
            st.info("Validation croisée non disponible. Lancez : python -m src.cross_validation")
        else:
            cv = pd.read_csv(path)
            summ = cv.groupby("modele").f1_macro.agg(["mean", "std"]).sort_values("mean", ascending=False)
            order = summ.index.tolist()
            sm = summ.reset_index().assign(bas=lambda d: d["mean"] - d["std"], haut=lambda d: d["mean"] + d["std"])
            y = alt.Y("modele:N", sort=order, title=None)
            folds = alt.Chart(cv).mark_circle(size=110, opacity=.7, color=TEAL).encode(
                x=alt.X("f1_macro:Q", title="F1 macro (un point par pli)", scale=alt.Scale(zero=False)), y=y,
                tooltip=["modele", "pli", alt.Tooltip("f1_macro:Q", format=".3f")])
            band = alt.Chart(sm).mark_rule(strokeWidth=4, color=RED, opacity=.6).encode(x="bas:Q", x2="haut:Q", y=y)
            mean = alt.Chart(sm).mark_tick(color=RED, thickness=4, size=28).encode(
                x="mean:Q", y=y, tooltip=["modele", alt.Tooltip("mean:Q", format=".3f")])
            show(band + folds + mean, 330)
            best = summ.iloc[0]
            close = int((summ["mean"] >= best["mean"] - best["std"]).sum())
            chosen = meta["nom"]
            rank = order.index(chosen) + 1 if chosen in order else None
            note(f"Chaque point est le score d'un pli (5 plis, train + validation, jamais le test). Trait rouge : "
                 f"moyenne et écart-type. Meilleure moyenne : {order[0]} ({best['mean']:.3f} ± {best['std']:.3f}). "
                 f"{close} modèle(s) sur {len(summ)} sont à moins d'un écart-type de lui : leurs différences ne sont "
                 f"pas démontrées." + (f" Le modèle retenu ({chosen}) est {rank}e sur {len(summ)}." if rank else ""))
            res = pd.read_csv(RESULTS / "cv_resume.csv") if (RESULTS / "cv_resume.csv").exists() else None
            if res is not None:
                st.dataframe(res.round(3), hide_index=True)


# ------------------------------------------------------------------ historique
def page_historique():
    hero("🕘 Historique des prédictions", "Visible uniquement par vous, pendant cette visite")
    st.caption("Il est effacé si vous rechargez ou fermez la page : exportez-le pour le conserver.")
    history = st.session_state.get("historique")
    if history is None:
        st.info("Aucune prédiction pour le moment.")
        return
    k = st.columns(3)
    k[0].metric("Prédictions", len(history), border=True)
    k[1].metric("Individuelles", int((history.source == "individuelle").sum()), border=True)
    k[2].metric("En lot", int((history.source == "lot").sum()), border=True)
    counts = history.condition_predite.value_counts().sort_index() \
                    .rename_axis("condition_predite").reset_index(name="n")
    show(alt.Chart(counts).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("condition_predite:N", title="condition prédite", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("n:Q", title="prédictions"), color=cc("condition_predite", legend=False),
        tooltip=["condition_predite", "n"]), 220)
    st.dataframe(history.iloc[::-1], hide_index=True)
    st.download_button("Exporter en CSV", csv_bytes(history), "historique_predictions.csv", type="primary")
    if st.checkbox("Je confirme vouloir effacer l'historique") and st.button("Effacer"):
        del st.session_state["historique"]
        st.rerun()


def page_explicabilite():
    hero("🔍 Explicabilité", "Sur quelles variables le réseau s'appuie-t-il ?")
    groupes = pd.read_csv(RESULTS / "importance_groupes.csv")
    variables = pd.read_csv(RESULTS / "importance_variables.csv")
    k = st.columns(3)
    k[0].metric("Groupe le plus important", groupes.iloc[0]["groupe"], border=True)
    k[1].metric("Variable la plus importante", variables.iloc[0]["variable"], border=True)
    k[2].metric("Variables sans effet mesurable",
                int((variables["hausse_log_loss"] < 0.005).sum()), border=True)
    st.subheader("Importance par groupe de variables")
    show(alt.Chart(groupes).mark_bar(cornerRadiusEnd=5).encode(
        x=alt.X("hausse_log_loss:Q", title="hausse de l'erreur quand le groupe est mélangé"),
        y=alt.Y("groupe:N", sort="-x", title=None),
        color=alt.Color("hausse_log_loss:Q", scale=alt.Scale(scheme="tealblues"), legend=None),
        tooltip=["groupe", "variables", alt.Tooltip("hausse_log_loss:Q", format=".3f"),
                 alt.Tooltip("baisse_f1_macro:Q", format=".3f")]), 300)
    note("On mélange au hasard les valeurs d'un groupe de variables sur les données de validation, puis on mesure "
         "de combien le réseau se dégrade. Plus la barre est longue, plus le réseau dépend de ce groupe. "
         f"Ici, « {groupes.iloc[0]['groupe']} » domine.")
    st.subheader("Importance par variable")
    metric = st.radio("Mesure", ["Hausse de l'erreur (log-loss)", "Baisse du F1 macro"], horizontal=True)
    col, err = (("hausse_log_loss", "ecart_type_log_loss") if metric.startswith("Hausse")
                else ("baisse_f1_macro", "ecart_type_f1"))
    v = variables.assign(bas=lambda d: d[col] - d[err], haut=lambda d: d[col] + d[err])
    base = alt.Chart(v).encode(y=alt.Y("variable:N", sort="-x", title=None))
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X(f"{col}:Q", title=metric), color=alt.condition(alt.datum[col] > 0, alt.value(TEAL), alt.value(RED)),
        tooltip=["variable", alt.Tooltip(f"{col}:Q", format=".4f")])
    bars_err = base.mark_rule(color="#888").encode(x="bas:Q", x2="haut:Q")
    show(bars + bars_err, 460)
    useless = variables[variables["hausse_log_loss"] < 0.005]["variable"].tolist()
    note("Trait gris : variabilité sur 10 mélanges. Une barre rouge ou proche de zéro signifie que mélanger la variable "
         "ne dégrade pas le réseau"
         + (f" ({', '.join(useless)})." if useless else ".")
         + " Les variables corrélées entre elles (code postal, latitude, longitude) se partagent l'importance.")
    st.info("L'importance mesure ce dont dépend le modèle, pas ce qui cause réellement l'état d'un logement. "
            "Les mesures sont faites sur la validation, jamais sur le test.")


def page_methodologie():
    hero("📘 Méthodologie", "Comment le modèle a été construit, et ses limites")
    meta = artifacts()[2]
    final = read_json("metriques_finales.json")
    sizes = json.loads((RACINE / "models" / "preprocessing_metadata.json").read_text(encoding="utf-8"))["sizes"]
    with st.expander("1. Données et cible", expanded=True):
        st.markdown(
            "- **Jeu de données** : `kc_house_data`, 21 613 ventes (comté de King, mai 2014 à mai 2015).\n"
            "- **Cible** : `condition`, note de 1 à 5 de l'état du logement. Classification à 5 classes **ordonnées** "
            "et très déséquilibrées (classe 3 : 65 %, classe 1 : 0,14 %).\n"
            "- **Métrique principale** : F1 macro, car l'accuracy est gonflée par la classe majoritaire.")
    with st.expander("2. Prétraitement"):
        st.markdown(
            "- Retrait de `id`, `date` et `price` (le prix n'est pas connu au moment de la prédiction).\n"
            "- Variables créées : âge du bâtiment, rénovation oui/non, années depuis la rénovation.\n"
            "- Surfaces : logarithme puis standardisation. Code postal : encodage one-hot (87 entrées au total).\n"
            "- Paramètres calculés **sur le train uniquement**, puis appliqués à la validation et au test "
            "(pas de fuite de données).")
    with st.expander("3. Découpage"):
        st.markdown(
            f"- Train {sizes['train']:,} · validation {sizes['val']:,} · test {sizes['test']:,} ventes (70/15/15).\n"
            "- Découpage stratifié **par logement** : toutes les ventes d'un même logement restent dans le même ensemble.\n"
            "- Le test n'a servi qu'à l'évaluation finale.".replace(",", " "))
    with st.expander("4. Modèle et expériences"):
        st.markdown(
            f"- Réseau de neurones (TensorFlow/Keras) : **{meta['nom']}**, couches {meta['config']['units']}, "
            f"activation {meta['config']['activation']}, sortie Softmax, optimiseur {meta['config']['optimizer']}.\n"
            "- 30 expériences contrôlées (architecture, activation, optimiseur, learning rate, batch, epochs, dropout, "
            "L1/L2, BatchNorm, initialisation, poids de classes, sortie ordinale, combinaisons).\n"
            "- Sélection sur le **F1 macro moyen de validation**, avec 3 graines pour les 6 meilleurs.\n"
            "- Une validation croisée à 5 plis complète l'évaluation (onglet Robustesse).")
    with st.expander("5. Résultats"):
        st.markdown(
            f"- Test : F1 macro **{final['test']['f1_macro']:.3f}**, accuracy **{final['test']['accuracy']:.1%}**, "
            f"ROC-AUC **{final['test']['roc_auc_ovr']:.3f}**. Référence « toujours 3 » : F1 macro "
            f"{final['reference_toujours_3_test']['f1_macro']:.3f}.\n"
            "- Le modèle apprend un signal réel (surtout l'âge du bâtiment) mais reste limité.")
    with st.expander("6. Limites"):
        st.markdown(
            "- Les classes 1 et 2 (très rares) sont mal reconnues : ne pas utiliser pour repérer les logements vétustes.\n"
            "- Les meilleures configurations sont statistiquement proches.\n"
            "- L'exploration a porté sur tout le fichier avant le découpage.\n"
            "- Domaine : comté de King, 2014-2015. Le test a été consulté : toute amélioration ultérieure doit être "
            "évaluée sur de nouvelles données.")
    st.subheader("Environnement")
    rows = [("Python", platform.python_version())] + [
        (p, package_version(p)) for p in ["tensorflow", "keras", "numpy", "pandas", "streamlit", "altair"]]
    a, b = st.columns([1, 2])
    a.dataframe(pd.DataFrame(rows, columns=["composant", "version"]), hide_index=True)
    b.caption(f"Modèle chargé depuis : {meta['_model_source']}.")
    b.caption("Le préprocesseur est lu depuis un fichier JSON : l'application ne dépend pas de scikit-learn.")


navigation = st.navigation([
    st.Page(page_accueil, title="Accueil", icon="🏠", url_path="accueil", default=True),
    st.Page(page_exploration, title="Exploration des données", icon="📊", url_path="exploration"),
    st.Page(page_prediction, title="Prédiction individuelle", icon="🔮", url_path="prediction"),
    st.Page(page_lot, title="Prédiction en lot", icon="📦", url_path="lot"),
    st.Page(page_explicabilite, title="Explicabilité", icon="🔍", url_path="explicabilite"),
    st.Page(page_performances, title="Performances du modèle", icon="🏆", url_path="performances"),
    st.Page(page_historique, title="Historique", icon="🕘", url_path="historique"),
    st.Page(page_methodologie, title="Méthodologie", icon="📘", url_path="methodologie"),
])


_PALETTES = {
    "light": {"backgroundColor": "#ffffff", "secondaryBackgroundColor": "#f3f1ec", "textColor": "#262730",
              "primaryColor": "#1f6f78"},
    "dark": {"backgroundColor": "#171614", "secondaryBackgroundColor": "#262522", "textColor": "#f2efe9",
             "primaryColor": "#4fb7c4"},
}


def _set_theme(mode):
    """mode = None (suivre l'appareil), 'light' ou 'dark'. Impose la palette aux deux sections du thème."""
    for section, own in (("light", "light"), ("dark", "dark")):
        palette = _PALETTES[mode or own]
        for key, value in palette.items():
            st._config.set_option(f"theme.{section}.{key}", value)


def apply_theme_choice():
    """Sélecteur de mode. « Automatique » suit le réglage de l'appareil (clair ou sombre).

    Le réglage est appliqué par le serveur : plusieurs visiteurs simultanés avec des modes
    différents peuvent se gêner. Le menu ⋮ > Settings de Streamlit reste propre à chaque visiteur.
    """
    choice = st.radio("Mode d'affichage", ["Automatique", "Clair", "Sombre"], horizontal=True,
                      key="mode_affichage", help="Automatique : suit le réglage de votre appareil.")
    wanted = {"Clair": "light", "Sombre": "dark"}.get(choice)
    try:
        current = (st._config.get_option("theme.light.backgroundColor"),
                   st._config.get_option("theme.dark.backgroundColor"))
        target = (_PALETTES[wanted or "light"]["backgroundColor"], _PALETTES[wanted or "dark"]["backgroundColor"])
        tries = st.session_state.get("_theme_tries", 0)
        if current != target and tries < 2:
            st.session_state["_theme_tries"] = tries + 1
            _set_theme(wanted)
            st.rerun()
        if current == target:
            st.session_state["_theme_tries"] = 0
    except AttributeError:
        st.caption("Pour changer de mode : menu ⋮ > Settings > Theme.")


with st.sidebar:
    apply_theme_choice()
    st.caption("Légende des couleurs")
    for i, c in enumerate(COLORS, start=1):
        st.markdown(f"<span style='color:{c};font-size:1.1rem'>●</span> {i} · {LIBELLES[i]}",
                    unsafe_allow_html=True)
navigation.run()

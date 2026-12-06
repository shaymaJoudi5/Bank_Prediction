# ============================================================
# BANK MARKETING ANALYTICS
# Application de démonstration - Projet Machine Learning
# Compatible avec le notebook corrigé (modèle = Pipeline complet)
# ============================================================

import inspect
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(page_title="Bank Marketing Analytics", page_icon="🏦",
                   layout="wide", initial_sidebar_state="expanded")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modele_bank_marketing.joblib"

# Compatibilité : use_container_width est déprécié dans les versions récentes de Streamlit (remplacé par width="stretch")
_NOUVELLE_API = "width" in inspect.signature(st.button).parameters
STRETCH = {"width": "stretch"} if _NOUVELLE_API else {"use_container_width": True}

PRIMARY, ACCENT, ACCENT_LIGHT = "#1E3A5F", "#3B6FD1", "#9CC3E6"
SUCCESS, WARNING, DANGER = "#0F766E", "#D97706", "#B91C1C"
CARD_BG, MUTED, GRID = "#FFFFFF", "#64748B", "#E2E8F0"

# Colonnes brutes attendues (jeu d'origine sans duration, sans la cible)
COLONNES_BRUTES = ["age", "job", "marital", "education", "default", "balance", "housing", "loan",
                   "contact", "day", "month", "campaign", "pdays", "previous", "poutcome"]
COLONNES_NUM = ["age", "balance", "day", "campaign", "pdays", "previous"]
COLONNES_CAT = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]

# ------------------------------------------------------------
# 2. STYLE
# ------------------------------------------------------------

st.markdown(
    f"""
<style>
    .stApp {{ background: linear-gradient(180deg, #F4F7FB 0%, #EEF3FA 100%); }}
    .block-container {{ padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1200px; }}

    /* Barre latérale sombre : texte clair, y compris dans les cartes st.metric */
    [data-testid="stSidebar"] {{ background: linear-gradient(180deg, #0F1C2E 0%, #1E3A5F 100%); }}
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span, [data-testid="stSidebar"] li,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{ color: #E8EEF7; }}
    [data-testid="stSidebar"] div[data-testid="stMetric"] {{
        background: rgba(255, 255, 255, 0.10); border: 1px solid rgba(255, 255, 255, 0.25); box-shadow: none; }}
    [data-testid="stSidebar"] div[data-testid="stMetricLabel"],
    [data-testid="stSidebar"] div[data-testid="stMetricLabel"] * {{ color: #C9D6EA; }}
    [data-testid="stSidebar"] div[data-testid="stMetricValue"],
    [data-testid="stSidebar"] div[data-testid="stMetricValue"] * {{ color: #FFFFFF; }}

    .main-title {{ font-size: 2.15rem; font-weight: 800; color: {PRIMARY}; margin-bottom: 0.15rem; letter-spacing: -0.02em; }}
    .subtitle {{ color: {MUTED}; font-size: 1.02rem; margin-bottom: 1.4rem; }}

    div[data-testid="stMetric"] {{ background: {CARD_BG}; border: 1px solid {GRID}; border-radius: 14px;
        padding: 14px 16px; box-shadow: 0 1px 3px rgba(15, 28, 46, 0.04); }}
    div[data-testid="stMetricLabel"] {{ color: {MUTED}; font-size: 0.85rem; }}
    div[data-testid="stMetricValue"] {{ color: {PRIMARY}; font-weight: 700; }}

    .info-card {{ background: {CARD_BG}; border: 1px solid {GRID}; border-radius: 14px; padding: 18px 20px;
        box-shadow: 0 1px 3px rgba(15, 28, 46, 0.04); color: {PRIMARY}; }}
    .callout {{ background: linear-gradient(135deg, #EEF4FF 0%, #F8FAFF 100%); border-left: 4px solid {ACCENT};
        border-radius: 0 12px 12px 0; padding: 14px 18px; margin: 0.6rem 0 1rem 0; color: {PRIMARY}; }}
    .callout-success {{ background: linear-gradient(135deg, #ECFDF5 0%, #F0FDFA 100%); border-left: 4px solid {SUCCESS};
        border-radius: 0 12px 12px 0; padding: 14px 18px; margin: 0.6rem 0 1rem 0; color: {PRIMARY}; }}
    .callout-warn {{ background: linear-gradient(135deg, #FFFBEB 0%, #FFF7ED 100%); border-left: 4px solid {WARNING};
        border-radius: 0 12px 12px 0; padding: 14px 18px; margin: 0.6rem 0 1rem 0; color: {PRIMARY}; }}
    h1, h2, h3 {{ color: {PRIMARY}; }}
    .stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
    .stTabs [data-baseweb="tab"] {{ border-radius: 10px 10px 0 0; padding: 10px 16px; font-weight: 600; }}
</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# 3. CHARGEMENT DU MODELE (avec messages d'erreur clairs)
# ------------------------------------------------------------

if not MODEL_PATH.exists():
    st.error(f"Fichier du modèle introuvable : `{MODEL_PATH.name}`. Placez `modele_bank_marketing.joblib` "
             "(exporté par le notebook) dans le même dossier que `app.py`.")
    st.stop()


@st.cache_resource
def charger_modele():
    return joblib.load(MODEL_PATH)


try:
    paquet = charger_modele()
except Exception as e:  # version de scikit-learn différente, fichier corrompu, etc.
    st.error(
        "Impossible de charger le modèle. Cause la plus fréquente : la version de scikit-learn installée "
        "n'est pas celle utilisée pour entraîner le modèle (voir `requirements.txt`, scikit-learn doit être "
        f"identique).\n\nDétail technique : `{type(e).__name__}: {e}`")
    st.stop()

versions = paquet.get("versions", {})
try:
    import sklearn
    if versions.get("scikit-learn") and versions["scikit-learn"] != sklearn.__version__:
        st.warning(f"Version de scikit-learn différente : modèle entraîné avec {versions['scikit-learn']}, "
                   f"application lancée avec {sklearn.__version__}. Les prédictions peuvent être faussées.")
except Exception:
    pass

nom_modele = paquet.get("nom_modele", "Gradient Boosting")
seuil_f1 = float(paquet["seuil"])
seuil_rentable = float(paquet.get("seuil_rentable", seuil_f1))
colonnes_modele = paquet["colonnes_modele"]
modalites = paquet["modalites"]
bornes = paquet["bornes"]  # [min, max, médiane]
n_test = int(paquet.get("n_test", 9043))
n_test_pos = int(paquet.get("n_test_positifs", 1058))
gain_defaut = float(paquet.get("gain_defaut", 10))
cout_defaut = float(paquet.get("cout_defaut", 1))

# Les deux modèles disponibles : principal, et variante sans month / day (campagne future)
MODELES = {
    f"Modèle principal ({nom_modele})": {"pipeline": paquet["pipeline"], "seuil": seuil_f1,
                                         "calibrateur": paquet.get("calibrateur"), "sans_calendrier": False},
}
if "variante_sans_calendrier" in paquet:
    v = paquet["variante_sans_calendrier"]
    MODELES["Variante sans mois ni jour (campagne future)"] = {
        "pipeline": v["pipeline"], "seuil": float(v["seuil"]), "calibrateur": v.get("calibrateur"), "sans_calendrier": True}


# ------------------------------------------------------------
# 4. FONCTIONS UTILITAIRES
# ------------------------------------------------------------

def lire_csv(nom):
    chemin = BASE_DIR / nom
    if chemin.exists():
        try:
            return pd.read_csv(chemin)
        except Exception as e:
            st.warning(f"Impossible de lire {nom} : {e}")
    return None


def format_nombre(x):
    try:
        return f"{int(x):,}".replace(",", " ")
    except Exception:
        return str(x)


def style_axes(ax, title=None, xlabel=None, ylabel=None):
    if title:
        ax.set_title(title, color=PRIMARY, fontweight="700", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, alpha=0.7, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)


def en_pourcentage(serie):
    """Les fichiers eda_taux_*.csv du notebook sont DÉJÀ en pourcentage ; on ne multiplie par 100 que si ce sont des proportions."""
    serie = pd.to_numeric(serie, errors="coerce")
    return serie * 100 if serie.max() <= 1.0 else serie


def ajouter_variables(clients_bruts):
    """Mêmes transformations ligne par ligne que le notebook (sections 3.1 et 3.3)."""
    c = clients_bruts.copy()
    c["jamais_contacte"] = (c["pdays"] == -1).astype(int)
    c.loc[c["pdays"] == -1, "pdays"] = 0
    c["solde_negatif"] = (c["balance"] < 0).astype(int)
    c["nb_prets"] = (c["housing"] == "yes").astype(int) + (c["loan"] == "yes").astype(int)
    c["groupe_age"] = pd.cut(c["age"], bins=[0, 25, 35, 45, 60, 120],
                             labels=["18-25", "26-35", "36-45", "46-60", "60+"]).astype(str)
    return c[colonnes_modele]


def predire(clients_bruts, nom_choisi, seuil=None):
    """Renvoie (score brut, décision, taux de souscription estimé) ; le Pipeline fait l'encodage et la standardisation."""
    m = MODELES[nom_choisi]
    seuil = m["seuil"] if seuil is None else seuil
    score = m["pipeline"].predict_proba(ajouter_variables(clients_bruts))[:, 1]
    decision = np.where(score >= seuil, "À appeler", "Ne pas appeler")
    taux = m["calibrateur"].predict(score) if m["calibrateur"] is not None else None
    return score, decision, taux


def taux_estime_depuis_table(score):
    """Secours si le calibrateur est absent : interpolation de la table de calibration (calibration.csv)."""
    cal = lire_csv("calibration.csv")
    if cal is None or cal.shape[1] < 2:
        return None
    cal = cal.sort_values(cal.columns[0])
    return float(np.interp(score, cal.iloc[:, 0], cal.iloc[:, 1]))


def borne(var, idx):
    try:
        return int(bornes[var][idx])
    except Exception:
        defaults = {"age": (18, 95, 39), "balance": (-8000, 100000, 450), "day": (1, 31, 16),
                    "campaign": (1, 50, 2), "pdays": (0, 900, 0), "previous": (0, 50, 0)}
        return defaults.get(var, (0, 100, 1))[idx]


def valider_fichier_lot(clients):
    """Contrôles du CSV importé. Renvoie (clients_propres, erreurs, avertissements)."""
    erreurs, avertissements = [], []
    clients = clients.copy()
    clients.columns = [str(c).strip() for c in clients.columns]

    manquantes = [c for c in COLONNES_BRUTES if c not in clients.columns]
    if manquantes:
        erreurs.append("Colonnes manquantes : " + ", ".join(f"`{c}`" for c in manquantes)
                       + ". Colonnes attendues : " + ", ".join(COLONNES_BRUTES) + ".")
        return clients, erreurs, avertissements

    if "duration" in clients.columns:
        avertissements.append("La colonne `duration` est ignorée (elle n'est connue qu'après l'appel).")

    for c in COLONNES_NUM:
        clients[c] = pd.to_numeric(clients[c], errors="coerce")
    for c in COLONNES_CAT:
        clients[c] = clients[c].astype("string").str.strip()

    vides = clients[COLONNES_BRUTES].isna()
    if vides.any().any():
        detail = ", ".join(f"`{c}` ({int(n)})" for c, n in vides.sum().items() if n > 0)
        lignes = (vides.any(axis=1)[vides.any(axis=1)].index[:10] + 2).tolist()  # +2 : en-tête + numérotation à partir de 1
        erreurs.append(f"Valeurs manquantes ou non numériques dans : {detail}. Premières lignes concernées (numéro de ligne du fichier) : {lignes}.")

    if not erreurs:
        for c in COLONNES_CAT:
            inconnues = sorted(set(clients[c].dropna()) - set(modalites.get(c, [])))
            if inconnues:
                avertissements.append(f"`{c}` contient des modalités absentes de l'entraînement ({', '.join(inconnues[:5])}) : "
                                      "elles sont traitées comme « inconnues » par le modèle.")
        if (clients["age"] < 18).any():
            avertissements.append("Certains âges sont inférieurs à 18 ans (hors du domaine d'entraînement).")
        if ((clients["pdays"] == -1) & (clients["poutcome"] != "unknown")).any():
            avertissements.append("Profils incohérents : `pdays = -1` (jamais contacté) avec un `poutcome` autre que « unknown ».")
        clients[COLONNES_NUM] = clients[COLONNES_NUM].astype(float)
    return clients, erreurs, avertissements


# ------------------------------------------------------------
# 5. SIDEBAR
# ------------------------------------------------------------

with st.sidebar:
    st.markdown("## 🏦 Bank Marketing")
    st.caption("Aide à la décision pour campagnes de dépôts à terme")
    st.divider()
    st.markdown("### Projet")
    st.write("**Problème** · Classification binaire")
    st.write("**Cible** · Souscription (yes / no)")
    st.write(f"**Modèle** · {nom_modele}")
    st.write("**Données** · UCI Bank Marketing (2008–2010)")
    st.divider()
    st.markdown("### Seuils enregistrés")
    s1, s2 = st.columns(2)
    s1.metric("Seuil F1", f"{seuil_f1:.2f}")
    s2.metric("Seuil rentable", f"{seuil_rentable:.2f}")
    st.caption("Le score brut classe les clients ; ce n'est pas une probabilité. "
               "Un taux estimé (score calibré) est affiché à part.")
    if versions:
        st.divider()
        st.markdown("### Versions")
        for k, v in versions.items():
            st.caption(f"{k}: {v}")
    st.divider()
    st.caption("Projet académique · ISG Bizerte · 2026–2027")

# ------------------------------------------------------------
# 6. EN-TETE ET ONGLETS
# ------------------------------------------------------------

st.markdown('<p class="main-title">Bank Marketing Analytics</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Explorer les données, comparer les modèles, analyser le seuil '
            'et prioriser les clients à contacter.</p>', unsafe_allow_html=True)

onglets = st.tabs(["🏠 Vue d'ensemble", "🔎 Exploration", "🧠 Performance",
                   "⚖️ Seuil & profit", "🎯 Prédiction", "📘 Méthode & limites"])

# ============================================================
# ONGLET 1 : VUE D'ENSEMBLE
# ============================================================
with onglets[0]:
    st.markdown("### Vue générale du projet")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clients", "45 211")
    c2.metric("Variables", "17")
    c3.metric("Taux de souscription", "11,7 %")
    c4.metric("Modèle retenu", str(nom_modele))
    st.divider()

    gauche, droite = st.columns([1.25, 1])
    with gauche:
        st.markdown("#### Objectif métier")
        st.markdown(
            """
            Les campagnes d'appels sont **coûteuses** et peu efficaces :
            seulement **11,7 %** des clients contactés souscrivent.

            Le modèle estime un **score de souscription** à partir des
            informations disponibles **avant** l'appel, afin de :

            - prioriser les clients les plus susceptibles d'accepter ;
            - réduire les appels inutiles ;
            - améliorer le taux de conversion de la campagne.
            """)
        st.markdown('<div class="callout"><b>Variable exclue :</b> <code>duration</code> (durée de l\'appel) '
                    "n'est connue qu'après le contact. Elle n'est pas utilisée pour décider qui appeler.</div>",
                    unsafe_allow_html=True)
    with droite:
        st.markdown("#### Configuration active")
        st.markdown(
            f"""<div class="info-card">
                <b>Algorithme</b><br>{nom_modele}<br><br>
                <b>Seuil F1 (défaut)</b><br>{seuil_f1:.3f}<br><br>
                <b>Seuil rentable (hypothèses du notebook)</b><br>{seuil_rentable:.3f}<br><br>
                <b>Modèles disponibles</b><br>{len(MODELES)} (principal + variante sans calendrier)<br><br>
                <b>Apprentissage</b><br>Supervisé · classes déséquilibrées
            </div>""", unsafe_allow_html=True)

    st.divider()
    st.markdown("#### Comparaison des modèles (jeu de test)")
    comparaison = lire_csv("comparaison_modeles_test.csv")
    if comparaison is not None:
        st.dataframe(comparaison.round(3), hide_index=True, **STRETCH)
    else:
        st.info("Fichier `comparaison_modeles_test.csv` non trouvé.")
    st.caption("Le score sert à **classer** les clients. Il ne garantit pas la décision individuelle d'un client.")

# ============================================================
# ONGLET 2 : EXPLORATION
# ============================================================
with onglets[1]:
    st.markdown("### Exploration des données")
    tab_age, tab_mois, tab_cramer, tab_raw = st.tabs(["Taux par âge", "Taux par mois", "Liens (V de Cramér)", "Dataset brut"])

    with tab_age:
        par_age = lire_csv("eda_taux_age.csv")
        if par_age is not None and not par_age.empty:
            xcol = par_age.columns[0]
            ycol = "taux_pct" if "taux_pct" in par_age.columns else ("taux" if "taux" in par_age.columns else par_age.columns[1])
            valeurs = en_pourcentage(par_age[ycol])          # CORRECTION : pas de seconde multiplication par 100
            fig, ax = plt.subplots(figsize=(9, 4.2))
            ax.bar(par_age[xcol].astype(str), valeurs, color=ACCENT, edgecolor="white")
            ax.axhline(11.7, color=DANGER, linestyle="--", linewidth=1.5, label="Moyenne (11,7 %)")
            style_axes(ax, "Taux de souscription par groupe d'âge", "Groupe d'âge", "Taux (%)")
            ax.legend(frameon=False)
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)
            st.dataframe(par_age, hide_index=True, **STRETCH)
            st.markdown('<div class="callout">La relation est <b>en U</b> : les jeunes et surtout les seniors (60+) souscrivent plus '
                        "que les 36-55 ans. Cela guide le ciblage, sans exclure automatiquement les autres tranches.</div>",
                        unsafe_allow_html=True)
        else:
            st.info("`eda_taux_age.csv` introuvable.")

    with tab_mois:
        par_mois = lire_csv("eda_taux_mois.csv")
        if par_mois is not None and not par_mois.empty:
            xcol = par_mois.columns[0]
            ycol = "taux_pct" if "taux_pct" in par_mois.columns else ("taux" if "taux" in par_mois.columns else par_mois.columns[1])
            valeurs = en_pourcentage(par_mois[ycol])         # CORRECTION : pas de seconde multiplication par 100
            fig, ax = plt.subplots(figsize=(9, 4.2))
            ax.bar(par_mois[xcol].astype(str), valeurs, color=ACCENT_LIGHT, edgecolor="white")
            ax.axhline(11.7, color=DANGER, linestyle="--", linewidth=1.5, label="Moyenne (11,7 %)")
            style_axes(ax, "Taux de souscription par mois de contact", "Mois", "Taux (%)")
            ax.legend(frameon=False)
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)
            st.dataframe(par_mois, hide_index=True, **STRETCH)
            st.caption("Le mois est informatif dans ces données, mais reflète en partie l'organisation des campagnes "
                       "(certains mois ont très peu de contacts, donc des taux peu fiables).")
        else:
            st.info("`eda_taux_mois.csv` introuvable.")

    with tab_cramer:
        cramer = lire_csv("eda_cramer.csv")
        if cramer is not None and not cramer.empty:
            st.dataframe(cramer.round(3), hide_index=True, **STRETCH)
            st.caption("Le V de Cramér mesure l'intensité du lien entre une variable catégorielle et la souscription "
                       "(0 = aucun lien, 1 = lien parfait).")
        else:
            st.info("`eda_cramer.csv` introuvable.")

    with tab_raw:
        dataset_local = BASE_DIR / "bank-full.csv"
        df_brut = None
        if dataset_local.exists():
            try:
                df_brut = pd.read_csv(dataset_local, sep=";")
            except Exception:
                df_brut = pd.read_csv(dataset_local)
        upload = st.file_uploader("Importer un CSV pour exploration", type=["csv"], key="eda_up")
        if upload is not None:
            try:
                df_brut = pd.read_csv(upload, sep=None, engine="python")
            except Exception:
                upload.seek(0)
                df_brut = pd.read_csv(upload, sep=";")
        if df_brut is None:
            st.warning("Ajoutez `bank-full.csv` dans le dossier ou importez un fichier.")
        else:
            a, b, c, d = st.columns(4)
            a.metric("Lignes", format_nombre(df_brut.shape[0]))
            b.metric("Colonnes", df_brut.shape[1])
            c.metric("Manquants", format_nombre(df_brut.isna().sum().sum()))
            d.metric("Doublons", format_nombre(df_brut.duplicated().sum()))
            st.dataframe(df_brut.head(25), **STRETCH)

# ============================================================
# ONGLET 3 : PERFORMANCE
# ============================================================
with onglets[2]:
    st.markdown("### Performance et comparaison des modèles")
    tab1, tab2, tab3, tab4 = st.tabs(["Comparaison", "Importance", "Courbe de gains", "Intervalles de confiance"])

    with tab1:
        st.subheader("Résultats sur le jeu de test")
        test = lire_csv("comparaison_modeles_test.csv")
        if test is not None:
            st.dataframe(test.round(4), hide_index=True, **STRETCH)
        else:
            st.warning("`comparaison_modeles_test.csv` introuvable.")
        st.subheader("Validation croisée")
        cv_df = lire_csv("comparaison_validation_croisee.csv")
        if cv_df is not None:
            st.dataframe(cv_df.round(4), hide_index=True, **STRETCH)
        st.subheader("Modèle principal et variante sans mois ni jour")
        var_df = lire_csv("comparaison_variante.csv")
        if var_df is not None:
            st.dataframe(var_df.round(3), hide_index=True, **STRETCH)
            st.caption("La variante est à privilégier pour une campagne future : elle ne dépend pas du calendrier des campagnes passées.")
        st.markdown("<div class=\"callout\">On privilégie le <b>PR-AUC</b> (aire sous la courbe précision-rappel) car les classes sont "
                    "déséquilibrées. L'accuracy seule est trompeuse (prédire toujours « no » donne ~88 %).</div>",
                    unsafe_allow_html=True)

    with tab2:
        st.subheader("Importance des variables")
        imp = lire_csv("importance_variables.csv")
        if imp is not None and not imp.empty:
            num_cols = imp.select_dtypes(include=np.number).columns.tolist()
            name_col = imp.columns[0]
            if num_cols:
                score_col = num_cols[0]
                top = imp.nlargest(min(15, len(imp)), score_col).sort_values(score_col)
                fig, ax = plt.subplots(figsize=(9, 5.5))
                ax.barh(top[name_col].astype(str), top[score_col], color=ACCENT)
                style_axes(ax, "Importance par permutation (baisse du PR-AUC)", "Importance", None)
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True)
            st.dataframe(imp.round(4), hide_index=True, **STRETCH)
            st.caption("L'importance mesure une contribution au modèle, pas une causalité.")
        else:
            st.info("`importance_variables.csv` introuvable.")
        imp_col = lire_csv("importance_colonnes.csv")
        if imp_col is not None:
            with st.expander("Détail par colonne (après encodage)"):
                st.dataframe(imp_col.round(4), **STRETCH)

    with tab3:
        st.subheader("Courbe de gains")
        gains = lire_csv("courbe_gains.csv")
        if gains is not None and gains.shape[1] >= 2:
            fig, ax = plt.subplots(figsize=(8, 5))
            x, y = gains.iloc[:, 0] * 100, gains.iloc[:, 1] * 100
            ax.plot(x, y, color=ACCENT, linewidth=2.4, label="Avec le modèle")
            ax.plot([0, 100], [0, 100], "--", color=MUTED, label="Au hasard")
            ax.fill_between(x, y, x, alpha=0.12, color=ACCENT)
            style_axes(ax, "Courbe de gains cumulés", "% de clients appelés (du mieux classé au moins bien)", "% des souscripteurs trouvés")
            ax.legend(frameon=False)
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)
            st.markdown('<div class="callout-success">Plus la courbe s\'éloigne au-dessus de la diagonale, plus le classement concentre '
                        "les vrais souscripteurs en tête de liste : c'est la valeur pour prioriser les appels.</div>",
                        unsafe_allow_html=True)
        else:
            st.info("`courbe_gains.csv` introuvable.")
        deciles = lire_csv("taux_par_decile.csv")
        if deciles is not None:
            st.subheader("Taux de souscription par décile de score")
            st.dataframe(deciles.round(2), hide_index=True, **STRETCH)
            try:
                fig, ax = plt.subplots(figsize=(8, 4))
                vals = deciles.iloc[:, -1]
                ax.bar(range(1, len(vals) + 1), vals, color=ACCENT, edgecolor="white")
                ax.axhline(11.7, color=DANGER, linestyle="--", label="Moyenne")
                style_axes(ax, "Taux par décile (1 = meilleurs scores)", "Décile", "Taux (%)")
                ax.legend(frameon=False)
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True)
            except Exception:
                pass

    with tab4:
        st.subheader("Intervalles de confiance (bootstrap)")
        ic = lire_csv("intervalles_confiance_test.csv")
        if ic is not None:
            st.dataframe(ic.round(4), **STRETCH)
            st.caption("Si les intervalles de deux modèles se chevauchent largement, leur différence n'est pas nette sur ce test.")
        else:
            st.info("Fichier d'intervalles de confiance introuvable.")
        diff = lire_csv("differences_modeles.csv")
        if diff is not None:
            st.markdown("**Différences appariées entre modèles** (si l'intervalle contient 0, les modèles sont statistiquement à égalité) :")
            st.dataframe(diff.round(4), **STRETCH)

# ============================================================
# ONGLET 4 : SEUIL & PROFIT (recalcul interactif)
# ============================================================
with onglets[3]:
    st.markdown("### Analyse du seuil de décision")
    st.markdown("Le modèle produit un **score**. Le **seuil** le transforme en décision : "
                "score ≥ seuil → client **à appeler** ; score < seuil → client **non prioritaire**.")

    courbe = lire_csv("courbe_seuils.csv")
    table_s = lire_csv("comparaison_seuils.csv")

    if courbe is not None and not courbe.empty and {"seuil", "appeles", "trouves"}.issubset(courbe.columns):
        st.markdown("#### Profit selon vos coûts")
        k1, k2 = st.columns(2)
        gain = k1.number_input("Gain d'un dépôt souscrit", min_value=0.0, value=gain_defaut, step=1.0,
                               help="Unité libre (euros, points...). Hypothèse du notebook : 10.")
        cout = k2.number_input("Coût d'un appel", min_value=0.0, value=cout_defaut, step=0.5,
                               help="Même unité que le gain. Hypothèse du notebook : 1.")

        # Profit par client sur le jeu de test : (souscripteurs trouvés × gain − appels × coût) / nombre de clients
        courbe = courbe.copy()
        courbe["profit_recalcule"] = (courbe["trouves"] * gain - courbe["appeles"] * cout) / n_test
        profit_tous = (n_test_pos * gain - n_test * cout) / n_test          # appeler tout le monde
        i_best = int(courbe["profit_recalcule"].idxmax())
        seuil_best = float(courbe.loc[i_best, "seuil"])
        profit_best = float(courbe.loc[i_best, "profit_recalcule"])
        profit_f1 = float(np.interp(seuil_f1, courbe["seuil"], courbe["profit_recalcule"]))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Seuil le plus rentable", f"{seuil_best:.2f}")
        m2.metric("Profit / client à ce seuil", f"{profit_best:.3f}")
        m3.metric(f"Profit au seuil F1 ({seuil_f1:.2f})", f"{profit_f1:.3f}")
        m4.metric("Appeler tout le monde", f"{profit_tous:.3f}")

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for col, label, color in [("precision", "Précision", ACCENT), ("rappel", "Rappel", SUCCESS), ("f1", "F1", WARNING)]:
            if col in courbe.columns:
                axes[0].plot(courbe["seuil"], courbe[col], linewidth=2, label=label, color=color)
        axes[0].axvline(seuil_f1, linestyle="--", color=PRIMARY, linewidth=1.5, label=f"Seuil F1 ({seuil_f1:.2f})")
        style_axes(axes[0], "Précision / Rappel / F1 selon le seuil", "Seuil", "Score")
        axes[0].legend(frameon=False, fontsize=8)
        axes[0].set_ylim(0, 1.05)

        axes[1].plot(courbe["seuil"], courbe["profit_recalcule"], color=ACCENT, linewidth=2.2)
        axes[1].axvline(seuil_best, linestyle="--", color=DANGER, label=f"Seuil rentable ({seuil_best:.2f})")
        axes[1].axvline(seuil_f1, linestyle=":", color=PRIMARY, label=f"Seuil F1 ({seuil_f1:.2f})")
        axes[1].axhline(profit_tous, color=MUTED, linestyle=":", label="Appeler tout le monde")
        axes[1].axhline(0, color=MUTED, linewidth=1)
        style_axes(axes[1], f"Profit moyen par client (gain {gain:g}, coût {cout:g})", "Seuil", "Profit / client")
        axes[1].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)

        st.markdown(
            f'<div class="callout"><b>Lecture :</b> avec un gain de {gain:g} et un coût d\'appel de {cout:g}, le seuil le plus rentable '
            f"est <b>{seuil_best:.2f}</b> (profit {profit_best:.3f} par client), contre {profit_f1:.3f} au seuil F1. "
            "Un gain élevé par rapport au coût pousse le seuil vers le bas (on appelle plus de clients) ; un coût élevé le pousse vers le haut. "
            "Ces profits sont calculés sur le <b>jeu de test</b> : ils illustrent le principe, les valeurs réelles sont à fournir par la banque.</div>",
            unsafe_allow_html=True)
        with st.expander("Tableau détaillé des seuils"):
            st.dataframe(courbe.round(3), hide_index=True, **STRETCH)
    else:
        st.warning("`courbe_seuils.csv` introuvable ou incomplet (colonnes attendues : seuil, appeles, trouves).")

    if table_s is not None:
        with st.expander("Tableau comparatif de seuils"):
            st.dataframe(table_s.round(3), hide_index=True, **STRETCH)

    cal = lire_csv("calibration.csv")
    if cal is not None and cal.shape[1] >= 2:
        st.subheader("Calibration des scores")
        fig, ax = plt.subplots(figsize=(6.5, 5))
        ax.plot(cal.iloc[:, 0], cal.iloc[:, 1], "o-", color=ACCENT, label="Score brut")
        ax.plot([0, 1], [0, 1], "--", color=MUTED, label="Calibration parfaite")
        style_axes(ax, "Courbe de calibration (score brut)", "Score moyen prédit", "Fréquence réelle")
        ax.legend(frameon=False)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)
        st.caption("Le score brut classe bien mais surestime les probabilités (effet de `class_weight`). "
                   "L'onglet Prédiction affiche donc un **indice de score (0–100)** et, séparément, un **taux estimé** obtenu par calibrage.")

# ============================================================
# ONGLET 5 : PREDICTION
# ============================================================
with onglets[4]:
    st.markdown("### Prédiction de souscription")

    nom_choisi = st.selectbox("Modèle utilisé", list(MODELES.keys()),
                              help="La variante sans mois ni jour est recommandée pour une campagne future.")
    sans_cal = MODELES[nom_choisi]["sans_calendrier"]
    seuil_defaut = MODELES[nom_choisi]["seuil"]
    if sans_cal:
        st.caption("Cette variante n'utilise ni le mois ni le jour du contact : ces champs sont masqués.")

    choix = st.radio("Mode", ["Client individuel", "Prédiction en lot"], horizontal=True)

    if choix == "Client individuel":
        st.subheader("Profil du client")

        # CORRECTION : la case est HORS du formulaire, donc elle agit tout de suite sur les champs affichés
        jamais = st.checkbox("Jamais contacté auparavant", value=True,
                             help="Si coché : pas de jours depuis le dernier contact ni de contacts précédents, "
                                  "et le résultat de la campagne précédente est forcément « unknown ».")

        with st.form("form_prediction"):
            c1, c2, c3 = st.columns(3)
            v = {}
            with c1:
                v["age"] = st.number_input("Âge", min_value=18, max_value=100, value=borne("age", 2))
                v["balance"] = st.number_input("Solde annuel moyen", min_value=borne("balance", 0),
                                               max_value=max(borne("balance", 1), 1000), value=borne("balance", 2))
                v["job"] = st.selectbox("Métier", modalites["job"])
                v["marital"] = st.selectbox("Situation familiale", modalites["marital"])
                v["education"] = st.selectbox("Niveau d'éducation", modalites["education"])
            with c2:
                v["default"] = st.selectbox("Défaut de crédit", modalites["default"])
                v["housing"] = st.selectbox("Prêt immobilier", modalites["housing"])
                v["loan"] = st.selectbox("Prêt personnel", modalites["loan"])
                v["contact"] = st.selectbox("Type de contact", modalites["contact"])
                if sans_cal:
                    v["month"], v["day"] = "may", 15       # valeurs factices : ignorées par la variante
                else:
                    v["month"] = st.selectbox("Mois du contact", modalites["month"])
            with c3:
                if not sans_cal:
                    v["day"] = st.number_input("Jour du mois", min_value=1, max_value=31, value=borne("day", 2))
                v["campaign"] = st.number_input("Contacts (campagne en cours)", min_value=1, max_value=100,
                                                value=max(1, borne("campaign", 2)))
                if jamais:
                    v["pdays"], v["previous"] = -1, 0
                    # CORRECTION : « jamais contacté » impose poutcome = unknown (profil sinon impossible)
                    st.selectbox("Résultat campagne précédente", ["unknown"], disabled=True)
                    v["poutcome"] = "unknown"
                else:
                    v["pdays"] = st.number_input("Jours depuis dernier contact", min_value=0, max_value=900, value=90)
                    v["previous"] = st.number_input("Contacts avant cette campagne", min_value=1, max_value=100, value=1)
                    v["poutcome"] = st.selectbox("Résultat campagne précédente", modalites["poutcome"])

            seuil = st.slider("Seuil de décision", min_value=0.05, max_value=0.95,
                              value=float(np.clip(seuil_defaut, 0.05, 0.95)), step=0.01,
                              help=f"Défaut F1 = {seuil_defaut:.2f}")
            lancer = st.form_submit_button("🚀 Lancer la prédiction", **STRETCH)

        if lancer:
            client = pd.DataFrame([v])
            try:
                scores, decisions, taux = predire(client, nom_choisi, seuil=seuil)
                score, decision = float(scores[0]), decisions[0]
                taux_est = float(taux[0]) if taux is not None else taux_estime_depuis_table(score)

                st.divider()
                st.subheader("Résultat")
                a, b, c, d = st.columns(4)
                # CORRECTION : le score brut est présenté comme un INDICE 0–100, pas comme un pourcentage de chances
                a.metric("Indice de score (0–100)", f"{score * 100:.0f}",
                         help="Sert à classer les clients. Ce n'est PAS une probabilité (voir le taux estimé à droite).")
                b.metric("Taux de souscription estimé", f"{taux_est * 100:.0f} %" if taux_est is not None else "n.d.",
                         help="Part de clients ayant réellement souscrit parmi ceux qui ont ce score (calibrage isotonique).")
                c.metric("Seuil utilisé", f"{seuil:.2f}")
                d.metric("Décision", decision)
                st.progress(float(np.clip(score, 0, 1)))

                if decision == "À appeler":
                    st.markdown(f'<div class="callout-success"><b>Client prioritaire.</b> Le score ({score:.3f}) atteint ou dépasse le seuil ({seuil:.2f}).</div>',
                                unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="callout-warn"><b>Client non prioritaire</b> selon ce seuil. Score = {score:.3f} &lt; {seuil:.2f}.</div>',
                                unsafe_allow_html=True)
                st.caption("Le taux estimé est une moyenne observée sur des clients au score comparable : ce n'est pas une garantie individuelle.")
                with st.expander("Données envoyées au modèle"):
                    st.dataframe(client, **STRETCH)
            except Exception as e:
                st.error(f"Erreur pendant la prédiction : {e}")

    else:
        st.subheader("Prédiction en lot")
        st.markdown("Importez un CSV avec les colonnes du jeu d'origine : " + ", ".join(f"`{c}`" for c in COLONNES_BRUTES)
                    + ". **Ne pas fournir `duration`** (elle sera ignorée).")
        fichier = st.file_uploader("Fichier clients", type=["csv"], key="batch_up")
        seuil_lot = st.slider("Seuil pour le lot", 0.05, 0.95, float(np.clip(seuil_defaut, 0.05, 0.95)), 0.01)

        if fichier is not None:
            try:
                clients_bruts = pd.read_csv(fichier, sep=None, engine="python")
            except Exception:
                fichier.seek(0)
                clients_bruts = pd.read_csv(fichier, sep=";")

            st.write("Aperçu")
            st.dataframe(clients_bruts.head(), **STRETCH)

            # CORRECTION : validation du fichier avant le calcul
            clients_ok, erreurs, avertissements = valider_fichier_lot(clients_bruts)
            for msg in avertissements:
                st.warning(msg)
            for msg in erreurs:
                st.error(msg)

            if not erreurs and st.button("Calculer les scores", **STRETCH):
                try:
                    scores, decisions, taux = predire(clients_ok[COLONNES_BRUTES], nom_choisi, seuil=seuil_lot)
                    out = clients_bruts.copy()
                    out["indice_score_0_100"] = np.round(scores * 100, 1)
                    if taux is not None:
                        out["taux_estime"] = np.round(taux, 3)
                    out["decision"] = decisions
                    out = out.sort_values("indice_score_0_100", ascending=False)
                    n_call = int((out["decision"] == "À appeler").sum())
                    st.success(f"{len(out)} clients scorés · {n_call} à appeler (seuil {seuil_lot:.2f})")
                    st.dataframe(out, **STRETCH)
                    st.download_button("⬇️ Télécharger les résultats", data=out.to_csv(index=False).encode("utf-8"),
                                       file_name="predictions_bank_marketing.csv", mime="text/csv", **STRETCH)
                except Exception as e:
                    st.error(f"Erreur : {e}")

# ============================================================
# ONGLET 6 : METHODE & LIMITES
# ============================================================
with onglets[5]:
    st.markdown("### Méthodologie et limites")
    t1, t2, t3 = st.tabs(["Pipeline", "Segments", "Limites"])

    with t1:
        st.subheader("Chaîne de traitement")
        st.markdown(
            """
            1. Réception des variables brutes (sans `duration`)
            2. Feature engineering ligne à ligne : `jamais_contacte`, `solde_negatif`, `nb_prets`, `groupe_age`
            3. **Pipeline scikit-learn** (sauvegardé avec le modèle) :
               standardisation des numériques, encodage one-hot des catégorielles, (sélection éventuelle)
            4. Score via le classifieur entraîné
            5. Comparaison au seuil → décision d'appel
            6. Calibrage isotonique → taux de souscription estimé (affiché à part)
            """)
        infos = pd.DataFrame({
            "Élément": ["Type de problème", "Modèle", "Seuil F1", "Seuil rentable (hypothèses notebook)", "Classes"],
            "Valeur": ["Classification binaire supervisée", str(nom_modele), f"{seuil_f1:.3f}",
                       f"{seuil_rentable:.3f}", "yes ≈ 11,7 % · no ≈ 88,3 %"]})
        st.dataframe(infos, hide_index=True, **STRETCH)
        est = paquet["pipeline"]
        try:
            estimateur = est.named_steps["modele"]
            with st.expander("Hyperparamètres du modèle"):
                params = estimateur.get_params(deep=False)
                st.dataframe(pd.DataFrame([(k, str(val)) for k, val in params.items()], columns=["Paramètre", "Valeur"]),
                             hide_index=True, **STRETCH)
        except Exception:
            pass

    with t2:
        st.subheader("Performance par segment")
        seg = lire_csv("performance_par_segment.csv")
        if seg is not None:
            st.dataframe(seg.round(3), hide_index=True, **STRETCH)
            st.caption("Vérifie si le modèle se comporte de façon homogène sur différents profils de clients.")
        else:
            st.info("`performance_par_segment.csv` introuvable.")

    with t3:
        st.subheader("Limites à communiquer")
        st.markdown(
            """
            **Données**
            - Campagnes d'une banque portugaise (2008–2010) ; comportements pouvant différer aujourd'hui ou ailleurs
            - Le mois / jour de contact reflètent aussi l'organisation des campagnes : pour une campagne future, utiliser la **variante sans mois ni jour**

            **Modèle**
            - Outil d'**aide à la décision**, pas un oracle ; une part importante des souscripteurs échappe au ciblage
            - Le score brut **classe** ; le taux estimé vient d'un calibrage moyen, pas d'une garantie individuelle
            - `duration` est volontairement exclue (connue seulement après l'appel)

            **Éthique & usage**
            - L'âge entre dans le modèle : éviter tout usage discriminatoire
            - Un conseiller doit garder la main sur la décision finale
            - Ré-entraîner régulièrement avec de nouvelles campagnes
            """)
        st.markdown('<div class="callout-warn">Adapter le seuil aux <b>coûts réels</b> d\'un appel et au <b>gain moyen</b> '
                    "d'un dépôt à terme (onglet Seuil &amp; profit) avant tout usage opérationnel.</div>", unsafe_allow_html=True)

st.divider()
st.caption("Bank Marketing Analytics · Projet Machine Learning · ISG Bizerte, Université de Carthage · 2026–2027 · Prototype de démonstration")

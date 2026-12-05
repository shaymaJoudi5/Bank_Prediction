# ============================================================
# BANK MARKETING ANALYTICS
# Application de démonstration - Projet Machine Learning
# Compatible avec : Bank_Marketing_ML_complet_corrige_(1).ipynb
# ============================================================

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="Bank Marketing Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------
# 3. CHARGEMENT DU MODELE
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modele_bank_marketing.joblib"

# --- Temporary debug (remove later) ---
st.write("### Debug model loading")
st.write("Looking for file at:", str(MODEL_PATH))
st.write("File exists?", MODEL_PATH.exists())

if MODEL_PATH.exists():
    st.write("File size (bytes):", MODEL_PATH.stat().st_size)
    
    try:
        paquet = joblib.load(MODEL_PATH)
        st.write("Type of loaded object:", type(paquet))
        
        if isinstance(paquet, dict):
            st.write("Keys found:", list(paquet.keys()))
        else:
            st.write("Content preview:", str(paquet)[:500])
    except Exception as e:
        st.error(f"Error while loading: {e}")
else:
    st.error("Model file not found!")

st.stop()   # stop here so we can see the debug info

# Palette
PRIMARY = "#1E3A5F"
ACCENT = "#3B6FD1"
ACCENT_LIGHT = "#9CC3E6"
SUCCESS = "#0F766E"
WARNING = "#D97706"
DANGER = "#B91C1C"
BG = "#F4F7FB"
CARD_BG = "#FFFFFF"
MUTED = "#64748B"
GRID = "#E2E8F0"

# ------------------------------------------------------------
# 2. STYLE
# ------------------------------------------------------------

st.markdown(
    f"""
<style>
    .stApp {{
        background: linear-gradient(180deg, #F4F7FB 0%, #EEF3FA 100%);
    }}

    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #0F1C2E 0%, #1E3A5F 100%);
    }}

    [data-testid="stSidebar"] * {{
        color: #E8EEF7 !important;
    }}

    [data-testid="stSidebar"] .stMarkdown h1,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3 {{
        color: #FFFFFF !important;
    }}

    .block-container {{
        padding-top: 1.6rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }}

    .main-title {{
        font-size: 2.15rem;
        font-weight: 800;
        color: {PRIMARY};
        margin-bottom: 0.15rem;
        letter-spacing: -0.02em;
    }}

    .subtitle {{
        color: {MUTED};
        font-size: 1.02rem;
        margin-bottom: 1.4rem;
    }}

    div[data-testid="stMetric"] {{
        background: {CARD_BG};
        border: 1px solid {GRID};
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 1px 3px rgba(15, 28, 46, 0.04);
    }}

    div[data-testid="stMetricLabel"] {{
        color: {MUTED};
        font-size: 0.85rem;
    }}

    div[data-testid="stMetricValue"] {{
        color: {PRIMARY};
        font-weight: 700;
    }}

    .info-card {{
        background: {CARD_BG};
        border: 1px solid {GRID};
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 1px 3px rgba(15, 28, 46, 0.04);
    }}

    .callout {{
        background: linear-gradient(135deg, #EEF4FF 0%, #F8FAFF 100%);
        border-left: 4px solid {ACCENT};
        border-radius: 0 12px 12px 0;
        padding: 14px 18px;
        margin: 0.6rem 0 1rem 0;
        color: {PRIMARY};
    }}

    .callout-success {{
        background: linear-gradient(135deg, #ECFDF5 0%, #F0FDFA 100%);
        border-left: 4px solid {SUCCESS};
    }}

    .callout-warn {{
        background: linear-gradient(135deg, #FFFBEB 0%, #FFF7ED 100%);
        border-left: 4px solid {WARNING};
    }}

    .small-note {{
        color: {MUTED};
        font-size: 0.86rem;
    }}

    h1, h2, h3 {{
        color: {PRIMARY};
    }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px;
    }}

    .stTabs [data-baseweb="tab"] {{
        border-radius: 10px 10px 0 0;
        padding: 10px 16px;
        font-weight: 600;
    }}

    div[data-testid="stDataFrame"] {{
        border: 1px solid {GRID};
        border-radius: 12px;
        overflow: hidden;
    }}
</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# 3. CHARGEMENT DU MODELE
# ------------------------------------------------------------

if not MODEL_PATH.exists():
    st.error(
        f"Fichier du modèle introuvable : `{MODEL_PATH.name}`. "
        "Placez `modele_bank_marketing.joblib` (exporté par le notebook) "
        "dans le même dossier que `app.py`."
    )
    st.stop()


@st.cache_resource
def charger_modele():
    return joblib.load(MODEL_PATH)


paquet = charger_modele()

# Structure COMPLET notebook
encodeur = paquet["encodeur"]
scaler = paquet["scaler"]
modele = paquet["modele"]
nom_modele = paquet.get("nom_modele", "Gradient Boosting")
seuil_f1 = float(paquet["seuil"])
seuil_rentable = float(paquet.get("seuil_rentable", seuil_f1))
colonnes_numeriques = paquet["colonnes_numeriques"]
colonnes_binaires = paquet["colonnes_binaires"]
colonnes_categorielles = paquet["colonnes_categorielles"]
colonnes_modele = paquet["colonnes_modele"]
variables_utilisees = paquet["variables_utilisees"]
modalites = paquet["modalites"]
bornes = paquet["bornes"]  # [min, max, median]
versions = paquet.get("versions", {})

paquet = charger_modele()

st.write("Keys found in the joblib file:")
st.write(list(paquet.keys()) if isinstance(paquet, dict) else type(paquet))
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


def predire(clients_bruts, seuil=None):
    """Même logique que predire_depuis_fichier du notebook COMPLET."""
    seuil = seuil_f1 if seuil is None else seuil
    c = clients_bruts.copy()

    c["jamais_contacte"] = (c["pdays"] == -1).astype(int)
    c.loc[c["pdays"] == -1, "pdays"] = 0
    c["solde_negatif"] = (c["balance"] < 0).astype(int)
    c["nb_prets"] = (c["housing"] == "yes").astype(int) + (c["loan"] == "yes").astype(int)
    c["groupe_age"] = pd.cut(
        c["age"],
        bins=[0, 25, 35, 45, 60, 120],
        labels=["18-25", "26-35", "36-45", "46-60", "60+"],
    ).astype(str)

    c = c[colonnes_modele]

    num = pd.DataFrame(
        scaler.transform(c[colonnes_numeriques]),
        columns=colonnes_numeriques,
        index=c.index,
    )
    cat = pd.DataFrame(
        encodeur.transform(c[colonnes_categorielles]),
        columns=encodeur.get_feature_names_out(colonnes_categorielles),
        index=c.index,
    )
    prep = pd.concat([num, c[colonnes_binaires], cat], axis=1)[variables_utilisees]
    score = modele.predict_proba(prep)[:, 1]
    decision = np.where(score >= seuil, "À appeler", "Ne pas appeler")
    return score, decision


def borne(var, idx):
    """bornes[var] = [min, max, median]"""
    try:
        return int(bornes[var][idx])
    except Exception:
        defaults = {"age": (18, 95, 39), "balance": (-8000, 100000, 450),
                    "day": (1, 31, 16), "campaign": (1, 50, 2),
                    "pdays": (0, 900, 0), "previous": (0, 50, 0)}
        return defaults.get(var, (0, 100, 1))[idx]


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

    st.caption(
        "Le score classe les clients. "
        "Il n'est pas une probabilité parfaitement calibrée."
    )

    if versions:
        st.divider()
        st.markdown("### Versions")
        for k, v in versions.items():
            st.caption(f"{k}: {v}")

    st.divider()
    st.caption("Projet académique · ISG Bizerte · 2026–2027")


# ------------------------------------------------------------
# 6. EN-TETE
# ------------------------------------------------------------

st.markdown(
    '<p class="main-title">Bank Marketing Analytics</p>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="subtitle">'
    "Explorer les données, comparer les modèles, analyser le seuil "
    "et prioriser les clients à contacter."
    "</p>",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# 7. ONGLETS
# ------------------------------------------------------------

onglets = st.tabs(
    [
        "🏠 Vue d'ensemble",
        "🔎 Exploration",
        "🧠 Performance",
        "⚖️ Seuil & profit",
        "🎯 Prédiction",
        "📘 Méthode & limites",
    ]
)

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
            """
        )
        st.markdown(
            f"""
            <div class="callout">
            <b>Variable exclue :</b> <code>duration</code> (durée de l'appel)
            n'est connue qu'après le contact. Elle n'est pas utilisée pour
            décider qui appeler.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with droite:
        st.markdown("#### Configuration active")
        st.markdown(
            f"""
            <div class="info-card">
                <b>Algorithme</b><br>{nom_modele}<br><br>
                <b>Seuil F1 (défaut)</b><br>{seuil_f1:.3f}<br><br>
                <b>Seuil rentable</b><br>{seuil_rentable:.3f}<br><br>
                <b>Variables en entrée</b><br>{len(variables_utilisees)} colonnes finales<br><br>
                <b>Apprentissage</b><br>Supervisé · classes déséquilibrées
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("#### Comparaison des modèles (jeu de test)")

    comparaison = lire_csv("comparaison_modeles_test.csv")
    if comparaison is not None:
        st.dataframe(comparaison.round(3), use_container_width=True, hide_index=True)
    else:
        st.info("Fichier `comparaison_modeles_test.csv` non trouvé.")

    st.caption(
        "Le score sert à **classer** les clients. Il ne garantit pas la "
        "décision individuelle d'un client."
    )


# ============================================================
# ONGLET 2 : EXPLORATION
# ============================================================

with onglets[1]:
    st.markdown("### Exploration des données")

    tab_age, tab_mois, tab_cramer, tab_raw = st.tabs(
        ["Taux par âge", "Taux par mois", "Liens (V de Cramér)", "Dataset brut"]
    )

    with tab_age:
        par_age = lire_csv("eda_taux_age.csv")
        if par_age is not None and not par_age.empty:
            fig, ax = plt.subplots(figsize=(9, 4.2))
            xcol = par_age.columns[0]
            ycol = "taux" if "taux" in par_age.columns else par_age.columns[1]
            ax.bar(par_age[xcol].astype(str), par_age[ycol] * 100, color=ACCENT, edgecolor="white")
            ax.axhline(11.7, color=DANGER, linestyle="--", linewidth=1.5, label="Moyenne (11,7 %)")
            style_axes(ax, "Taux de souscription par groupe d'âge", "Groupe d'âge", "Taux (%)")
            ax.legend(frameon=False)
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)
            st.dataframe(par_age, use_container_width=True, hide_index=True)
            st.markdown(
                """
                <div class="callout">
                Les clients plus âgés (notamment 60+) affichent souvent un taux
                de souscription plus élevé. Cela guide le ciblage, sans exclure
                les autres tranches de façon automatique.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("`eda_taux_age.csv` introuvable.")

    with tab_mois:
        par_mois = lire_csv("eda_taux_mois.csv")
        if par_mois is not None and not par_mois.empty:
            fig, ax = plt.subplots(figsize=(9, 4.2))
            xcol = par_mois.columns[0]
            ycol = "taux" if "taux" in par_mois.columns else par_mois.columns[1]
            ax.bar(par_mois[xcol].astype(str), par_mois[ycol] * 100, color=ACCENT_LIGHT, edgecolor="white")
            ax.axhline(11.7, color=DANGER, linestyle="--", linewidth=1.5, label="Moyenne (11,7 %)")
            style_axes(ax, "Taux de souscription par mois de contact", "Mois", "Taux (%)")
            ax.legend(frameon=False)
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)
            st.dataframe(par_mois, use_container_width=True, hide_index=True)
            st.caption(
                "Le mois du contact est informatif dans ces données, "
                "mais peut refléter en partie l'organisation des campagnes."
            )
        else:
            st.info("`eda_taux_mois.csv` introuvable.")

    with tab_cramer:
        cramer = lire_csv("eda_cramer.csv")
        if cramer is not None and not cramer.empty:
            st.dataframe(cramer.round(3), use_container_width=True, hide_index=True)
            st.caption(
                "Le V de Cramér mesure l'intensité du lien entre une variable "
                "catégorielle et la souscription (0 = aucun lien, 1 = lien parfait)."
            )
        else:
            st.info("`eda_cramer.csv` introuvable.")

    with tab_raw:
        dataset_local = BASE_DIR / "bank-full.csv"
        df = None
        if dataset_local.exists():
            try:
                df = pd.read_csv(dataset_local, sep=";")
            except Exception:
                df = pd.read_csv(dataset_local)

        upload = st.file_uploader("Importer un CSV pour exploration", type=["csv"], key="eda_up")
        if upload is not None:
            try:
                df = pd.read_csv(upload, sep=None, engine="python")
            except Exception:
                upload.seek(0)
                df = pd.read_csv(upload, sep=";")

        if df is None:
            st.warning("Ajoutez `bank-full.csv` dans le dossier ou importez un fichier.")
        else:
            a, b, c, d = st.columns(4)
            a.metric("Lignes", format_nombre(df.shape[0]))
            b.metric("Colonnes", df.shape[1])
            c.metric("Manquants", format_nombre(df.isna().sum().sum()))
            d.metric("Doublons", format_nombre(df.duplicated().sum()))
            st.dataframe(df.head(25), use_container_width=True)


# ============================================================
# ONGLET 3 : PERFORMANCE
# ============================================================

with onglets[2]:
    st.markdown("### Performance et comparaison des modèles")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Comparaison", "Importance", "Courbe de gains", "Intervalles de confiance"]
    )

    with tab1:
        st.subheader("Résultats sur le jeu de test")
        test = lire_csv("comparaison_modeles_test.csv")
        if test is not None:
            st.dataframe(test.round(4), use_container_width=True, hide_index=True)
        else:
            st.warning("`comparaison_modeles_test.csv` introuvable.")

        st.subheader("Validation croisée")
        cv = lire_csv("comparaison_validation_croisee.csv")
        if cv is not None:
            st.dataframe(cv.round(4), use_container_width=True, hide_index=True)
        else:
            st.info("`comparaison_validation_croisee.csv` introuvable.")

        st.markdown(
            """
            <div class="callout">
            On privilégie le <b>PR-AUC</b> (aire sous la courbe précision-rappel)
            car les classes sont déséquilibrées. L'accuracy seule est trompeuse
            (prédire toujours « no » donne ~88 %).
            </div>
            """,
            unsafe_allow_html=True,
        )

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
                style_axes(ax, "Top variables (importance groupée)", "Importance", None)
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True)
            st.dataframe(imp.round(4), use_container_width=True, hide_index=True)
            st.caption(
                "L'importance mesure une contribution au modèle, "
                "pas une causalité."
            )
        else:
            st.info("`importance_variables.csv` introuvable.")

        imp_col = lire_csv("importance_colonnes.csv")
        if imp_col is not None:
            with st.expander("Détail par colonne (après encodage)"):
                st.dataframe(imp_col.round(4), use_container_width=True)

    with tab3:
        st.subheader("Courbe de gains")
        gains = lire_csv("courbe_gains.csv")
        if gains is not None and gains.shape[1] >= 2:
            fig, ax = plt.subplots(figsize=(8, 5))
            x = gains.iloc[:, 0] * 100
            y = gains.iloc[:, 1] * 100
            ax.plot(x, y, color=ACCENT, linewidth=2.4, label="Avec le modèle")
            ax.plot([0, 100], [0, 100], "--", color=MUTED, label="Au hasard")
            ax.fill_between(x, y, x, alpha=0.12, color=ACCENT)
            style_axes(
                ax,
                "Courbe de gains cumulés",
                "% de clients appelés (du mieux classé au moins bien)",
                "% des souscripteurs trouvés",
            )
            ax.legend(frameon=False)
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)
            st.markdown(
                """
                <div class="callout-success">
                Plus la courbe s'éloigne au-dessus de la diagonale, plus le
                classement du modèle concentre les vrais souscripteurs en tête
                de liste — c'est la valeur pour prioriser les appels.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("`courbe_gains.csv` introuvable.")

        deciles = lire_csv("taux_par_decile.csv")
        if deciles is not None:
            st.subheader("Taux de souscription par décile de score")
            st.dataframe(deciles.round(2), use_container_width=True, hide_index=True)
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
        if ic is None:
            ic = lire_csv("intervalles_confiance.csv")
        if ic is not None:
            st.dataframe(ic.round(4), use_container_width=True)
            st.caption(
                "Si les intervalles de deux modèles se chevauchent largement, "
                "leur différence n'est pas statistiquement nette sur ce test."
            )
        else:
            st.info("Fichier d'intervalles de confiance introuvable.")

        diff = lire_csv("differences_modeles.csv")
        if diff is not None:
            with st.expander("Différences entre modèles"):
                st.dataframe(diff.round(4), use_container_width=True)


# ============================================================
# ONGLET 4 : SEUIL & PROFIT
# ============================================================

with onglets[3]:
    st.markdown("### Analyse du seuil de décision")

    st.markdown(
        """
        Le modèle produit un **score**. Le **seuil** transforme ce score en décision :
        - score ≥ seuil → client **à appeler**
        - score < seuil → client **non prioritaire**
        """
    )

    courbe = lire_csv("courbe_seuils.csv")
    table_s = lire_csv("comparaison_seuils.csv")

    if courbe is not None and not courbe.empty:
        col_map = {c.lower(): c for c in courbe.columns}
        col_seuil = col_map.get("seuil", courbe.columns[0])

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        # Métriques
        for col, label, color in [
            ("precision", "Précision", ACCENT),
            ("rappel", "Rappel", SUCCESS),
            ("f1", "F1", WARNING),
        ]:
            if col in courbe.columns:
                axes[0].plot(courbe[col_seuil], courbe[col], marker="o", markersize=3,
                             linewidth=2, label=label, color=color)

        axes[0].axvline(seuil_f1, linestyle="--", color=PRIMARY, linewidth=1.5,
                        label=f"Seuil F1 ({seuil_f1:.2f})")
        if abs(seuil_rentable - seuil_f1) > 0.01:
            axes[0].axvline(seuil_rentable, linestyle=":", color=DANGER, linewidth=1.5,
                            label=f"Seuil rentable ({seuil_rentable:.2f})")
        style_axes(axes[0], "Précision / Rappel / F1 selon le seuil", "Seuil", "Score")
        axes[0].legend(frameon=False, fontsize=8)
        axes[0].set_ylim(0, 1.05)

        # Profit si disponible
        if "profit_par_client" in courbe.columns:
            axes[1].plot(
                courbe[col_seuil],
                courbe["profit_par_client"],
                color=ACCENT,
                linewidth=2.2,
            )
            axes[1].axvline(seuil_rentable, linestyle="--", color=DANGER,
                            label=f"Seuil rentable ({seuil_rentable:.2f})")
            axes[1].axhline(0, color=MUTED, linewidth=1)
            style_axes(axes[1], "Profit moyen par client (hypothèses notebook)",
                       "Seuil", "Profit / client")
            axes[1].legend(frameon=False, fontsize=8)
        else:
            if "appeles" in courbe.columns and "trouves" in courbe.columns:
                axes[1].plot(courbe[col_seuil], courbe["appeles"], label="Appelés", color=ACCENT)
                axes[1].plot(courbe[col_seuil], courbe["trouves"], label="Souscripteurs trouvés",
                             color=SUCCESS)
                style_axes(axes[1], "Volume d'appels vs souscripteurs trouvés", "Seuil", "Effectif")
                axes[1].legend(frameon=False, fontsize=8)

        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)

        st.dataframe(courbe.round(3), use_container_width=True, hide_index=True)

        st.markdown(
            f"""
            <div class="callout">
            <b>Seuil F1 = {seuil_f1:.2f}</b> : compromis statistique précision / rappel.<br>
            <b>Seuil rentable = {seuil_rentable:.2f}</b> : maximise le profit sous les
            hypothèses de coût d'appel et de gain d'un dépôt définies dans le notebook.
            À adapter aux vrais coûts de la banque.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.warning("`courbe_seuils.csv` introuvable.")

    if table_s is not None:
        with st.expander("Tableau comparatif de seuils"):
            st.dataframe(table_s.round(3), use_container_width=True, hide_index=True)

    # Calibration
    cal = lire_csv("calibration.csv")
    if cal is not None and not cal.empty:
        st.subheader("Calibration des scores")
        fig, ax = plt.subplots(figsize=(6.5, 5))
        cols = cal.columns.tolist()
        if len(cols) >= 2:
            ax.plot(cal.iloc[:, 0], cal.iloc[:, 1], "o-", color=ACCENT, label="Modèle")
            ax.plot([0, 1], [0, 1], "--", color=MUTED, label="Calibration parfaite")
            style_axes(ax, "Courbe de calibration", "Score moyen prédit", "Fréquence réelle")
            ax.legend(frameon=False)
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)
            st.caption(
                "Si la courbe s'écarte de la diagonale, le score classe bien "
                "mais n'est pas une probabilité bien calibrée."
            )


# ============================================================
# ONGLET 5 : PREDICTION
# ============================================================

with onglets[4]:
    st.markdown("### Prédiction de souscription")

    choix = st.radio(
        "Mode",
        ["Client individuel", "Prédiction en lot"],
        horizontal=True,
    )

    if choix == "Client individuel":
        st.subheader("Profil du client")

        with st.form("form_prediction"):
            c1, c2, c3 = st.columns(3)
            v = {}

            with c1:
                v["age"] = st.number_input(
                    "Âge", min_value=18, max_value=100, value=borne("age", 2)
                )
                v["balance"] = st.number_input(
                    "Solde annuel moyen",
                    min_value=borne("balance", 0),
                    max_value=max(borne("balance", 1), 1000),
                    value=borne("balance", 2),
                )
                v["job"] = st.selectbox("Métier", modalites["job"])
                v["marital"] = st.selectbox("Situation familiale", modalites["marital"])
                v["education"] = st.selectbox("Niveau d'éducation", modalites["education"])

            with c2:
                v["default"] = st.selectbox("Défaut de crédit", modalites["default"])
                v["housing"] = st.selectbox("Prêt immobilier", modalites["housing"])
                v["loan"] = st.selectbox("Prêt personnel", modalites["loan"])
                v["contact"] = st.selectbox("Type de contact", modalites["contact"])
                v["month"] = st.selectbox("Mois du contact", modalites["month"])

            with c3:
                v["day"] = st.number_input(
                    "Jour du mois", min_value=1, max_value=31, value=borne("day", 2)
                )
                v["campaign"] = st.number_input(
                    "Contacts (campagne en cours)",
                    min_value=1,
                    max_value=100,
                    value=max(1, borne("campaign", 2)),
                )
                jamais = st.checkbox("Jamais contacté auparavant", value=True)
                if jamais:
                    v["pdays"] = -1
                    v["previous"] = 0
                else:
                    v["pdays"] = st.number_input(
                        "Jours depuis dernier contact",
                        min_value=0,
                        max_value=900,
                        value=90,
                    )
                    v["previous"] = st.number_input(
                        "Contacts avant cette campagne",
                        min_value=0,
                        max_value=100,
                        value=1,
                    )
                v["poutcome"] = st.selectbox(
                    "Résultat campagne précédente", modalites["poutcome"]
                )

            seuil = st.slider(
                "Seuil de décision",
                min_value=0.05,
                max_value=0.95,
                value=float(np.clip(seuil_f1, 0.05, 0.95)),
                step=0.01,
                help=f"Défaut F1 = {seuil_f1:.2f} · Rentable = {seuil_rentable:.2f}",
            )

            lancer = st.form_submit_button("🚀 Lancer la prédiction", use_container_width=True)

        if lancer:
            client = pd.DataFrame([v])
            try:
                scores, decisions = predire(client, seuil=seuil)
                score = float(scores[0])
                decision = decisions[0]

                st.divider()
                st.subheader("Résultat")

                a, b, c = st.columns(3)
                a.metric("Score de souscription", f"{score * 100:.1f} %")
                b.metric("Seuil utilisé", f"{seuil:.2f}")
                c.metric("Décision", decision)

                st.progress(float(np.clip(score, 0, 1)))

                if decision == "À appeler":
                    st.markdown(
                        f"""
                        <div class="callout-success">
                        <b>Client prioritaire.</b> Le score ({score:.3f}) atteint
                        ou dépasse le seuil ({seuil:.2f}).
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="callout-warn">
                        <b>Client non prioritaire</b> selon ce seuil.
                        Score = {score:.3f} &lt; {seuil:.2f}.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.caption(
                    "Le score classe les clients ; ce n'est pas une garantie "
                    "de souscription, ni forcément une probabilité calibrée."
                )
                with st.expander("Données envoyées au modèle"):
                    st.dataframe(client, use_container_width=True)

            except Exception as e:
                st.error(f"Erreur pendant la prédiction : {e}")

    else:
        st.subheader("Prédiction en lot")
        st.markdown(
            "Importez un CSV avec les variables du jeu d'origine. "
            "**Ne pas fournir `duration`** (non utilisée)."
        )

        fichier = st.file_uploader("Fichier clients", type=["csv"], key="batch_up")
        seuil_lot = st.slider(
            "Seuil pour le lot",
            0.05,
            0.95,
            float(np.clip(seuil_f1, 0.05, 0.95)),
            0.01,
        )

        if fichier is not None:
            try:
                clients = pd.read_csv(fichier, sep=None, engine="python")
            except Exception:
                fichier.seek(0)
                clients = pd.read_csv(fichier, sep=";")

            st.write("Aperçu")
            st.dataframe(clients.head(), use_container_width=True)

            if st.button("Calculer les scores", use_container_width=True):
                try:
                    scores, decisions = predire(clients, seuil=seuil_lot)
                    out = clients.copy()
                    out["score_souscription"] = scores
                    out["decision"] = decisions
                    out = out.sort_values("score_souscription", ascending=False)

                    n_call = int((out["decision"] == "À appeler").sum())
                    st.success(
                        f"{len(out)} clients scorés · {n_call} à appeler "
                        f"(seuil {seuil_lot:.2f})"
                    )
                    st.dataframe(out, use_container_width=True)

                    csv = out.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Télécharger les résultats",
                        data=csv,
                        file_name="predictions_bank_marketing.csv",
                        mime="text/csv",
                    )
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
            2. Feature engineering ligne à ligne :
               `jamais_contacte`, `solde_negatif`, `nb_prets`, `groupe_age`
            3. Encodage one-hot des catégorielles
            4. Standardisation des numériques
            5. Sélection des colonnes retenues par le modèle
            6. Score via le classifieur entraîné
            7. Comparaison au seuil → décision d'appel
            """
        )

        infos = pd.DataFrame(
            {
                "Élément": [
                    "Type de problème",
                    "Modèle",
                    "Seuil F1",
                    "Seuil rentable",
                    "Variables finales",
                    "Classes",
                ],
                "Valeur": [
                    "Classification binaire supervisée",
                    str(nom_modele),
                    f"{seuil_f1:.3f}",
                    f"{seuil_rentable:.3f}",
                    str(len(variables_utilisees)),
                    "yes ≈ 11,7 % · no ≈ 88,3 %",
                ],
            }
        )
        st.dataframe(infos, use_container_width=True, hide_index=True)

        if hasattr(modele, "get_params"):
            with st.expander("Hyperparamètres du modèle de l'estimateur"):
                params = modele.get_params(deep=False)
                st.dataframe(
                    pd.DataFrame(list(params.items()), columns=["Paramètre", "Valeur"]),
                    use_container_width=True,
                    hide_index=True,
                )

    with t2:
        st.subheader("Performance par segment")
        seg = lire_csv("performance_par_segment.csv")
        if seg is not None:
            st.dataframe(seg.round(3), use_container_width=True, hide_index=True)
            st.caption(
                "Vérifie si le modèle se comporte de façon homogène "
                "sur différents profils de clients."
            )
        else:
            st.info("`performance_par_segment.csv` introuvable.")

    with t3:
        st.subheader("Limites à communiquer")
        st.markdown(
            """
            **Données**
            - Campagnes d'une banque portugaise (2008–2010)
            - Comportements pouvant différer aujourd'hui ou ailleurs
            - Le mois / jour de contact reflètent aussi l'organisation des campagnes

            **Modèle**
            - Outil d'**aide à la décision**, pas un oracle
            - Environ la moitié des souscripteurs peut échapper au ciblage
            - Le score **classe** ; ce n'est pas toujours une vraie probabilité
            - `duration` est volontairement exclue (connue seulement après l'appel)

            **Éthique & usage**
            - L'âge entre dans le modèle : éviter tout usage discriminatoire
            - Un conseiller doit garder la main sur la décision finale
            - Ré-entraîner régulièrement avec de nouvelles campagnes
            """
        )
        st.markdown(
            """
            <div class="callout-warn">
            Adapter le seuil aux <b>coûts réels</b> d'un appel et au
            <b>gain moyen</b> d'un dépôt à terme avant tout usage opérationnel.
            </div>
            """,
            unsafe_allow_html=True,
        )




# ------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------

st.divider()
st.caption(
    "Bank Marketing Analytics · Projet Machine Learning · "
    "ISG Bizerte, Université de Carthage · 2026–2027 · Prototype de démonstration"
)

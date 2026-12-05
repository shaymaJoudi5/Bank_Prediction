
# ============================================================
# BANK MARKETING ANALYTICS
# Application de démonstration - Projet Machine Learning
# ============================================================

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="Bank Marketing Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modele_bank_marketing.joblib"

# ------------------------------------------------------------
# 2. STYLE
# ------------------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #F7F9FC;
    }

    [data-testid="stSidebar"] {
        background-color: #10243A;
    }

    [data-testid="stSidebar"] * {
        color: white;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .main-title {
        font-size: 2.1rem;
        font-weight: 750;
        color: #142D4E;
        margin-bottom: 0;
    }

    .subtitle {
        color: #64748B;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }

    .section-title {
        color: #142D4E;
        font-weight: 700;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #E2E8F0;
        padding: 15px;
        border-radius: 12px;
    }

    div[data-testid="stMetricLabel"] {
        color: #64748B;
    }

    div[data-testid="stMetricValue"] {
        color: #142D4E;
    }

    .info-card {
        background-color: white;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 10px;
    }

    .small-note {
        color: #64748B;
        font-size: 0.85rem;
    }

    h1, h2, h3 {
        color: #142D4E;
    }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------
# 3. CHARGEMENT DU MODELE
# ------------------------------------------------------------

if not MODEL_PATH.exists():
    st.error(f"Fichier du modèle introuvable : {MODEL_PATH.name}")
    st.stop()


@st.cache_resource
def charger_modele():
    return joblib.load(MODEL_PATH)


paquet = charger_modele()

modele = paquet["pipeline"]
seuil_defaut = float(paquet["seuil"])
cols = paquet["colonnes_modele"]
modalites = paquet["modalites"]
plages = paquet["plages"]
nom_modele = paquet.get("nom_modele", "Modèle de classification")


# ------------------------------------------------------------
# 4. FONCTIONS UTILITAIRES
# ------------------------------------------------------------

def lire_csv(nom):
    """Charge un fichier CSV du dossier du projet."""
    chemin = BASE_DIR / nom

    if chemin.exists():
        try:
            return pd.read_csv(chemin)
        except Exception as e:
            st.warning(f"Impossible de lire {nom} : {e}")

    return None


def format_nombre(x):
    return f"{x:,.0f}".replace(",", " ")


def afficher_titre(titre, description=None):
    st.markdown(f"## {titre}")

    if description:
        st.caption(description)


def afficher_tableau(df):
    if df is not None and not df.empty:
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("Aucune donnée disponible pour cette section.")


def graphique_distribution(df, colonne):
    fig, ax = plt.subplots(figsize=(8, 4))

    if pd.api.types.is_numeric_dtype(df[colonne]):
        ax.hist(
            df[colonne].dropna(),
            bins=30,
            edgecolor="white"
        )
        ax.set_ylabel("Fréquence")
    else:
        df[colonne].astype(str).value_counts().head(15).plot(
            kind="bar",
            ax=ax
        )
        ax.set_ylabel("Nombre d'observations")
        ax.tick_params(axis="x", rotation=45)

    ax.set_title(f"Distribution de {colonne}")
    ax.set_xlabel(colonne)
    fig.tight_layout()

    return fig


def obtenir_dataset(fichier):
    """Lecture d'un dataset CSV, y compris les fichiers séparés par ;."""
    try:
        return pd.read_csv(fichier, sep=None, engine="python")
    except Exception:
        fichier.seek(0)
        return pd.read_csv(fichier, sep=";")


def obtenir_modele_final():
    """Récupère le dernier estimateur d'un éventuel Pipeline."""
    if hasattr(modele, "named_steps"):
        return list(modele.named_steps.values())[-1]

    return modele


# ------------------------------------------------------------
# 5. SIDEBAR
# ------------------------------------------------------------

with st.sidebar:
    st.markdown("# 🏦 Bank Marketing")
    st.caption("Machine Learning Analytics Platform")

    st.divider()

    st.markdown("### Informations du projet")
    st.write("**Problème :** Classification binaire")
    st.write("**Objectif :** Prédire la souscription à un dépôt à terme")
    st.write("**Modèle :** " + str(nom_modele))

    st.divider()

    st.markdown("### Paramètres du modèle")
    st.metric("Seuil par défaut", f"{seuil_defaut:.2f}")

    st.caption(
        "Le modèle estime le score de souscription "
        "à partir des informations disponibles avant l'appel."
    )

    st.divider()
    st.caption("Projet académique - Machine Learning")


# ------------------------------------------------------------
# 6. EN-TETE
# ------------------------------------------------------------

st.markdown(
    '<p class="main-title">Bank Marketing Analytics Dashboard</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Analyse des données, évaluation du modèle et '
    'prédiction de la souscription à un dépôt à terme.</p>',
    unsafe_allow_html=True
)


# ------------------------------------------------------------
# 7. ONGLETS
# ------------------------------------------------------------

onglets = st.tabs([
    "🏠 Dashboard",
    "🔎 Exploration & EDA",
    "🧠 Performance des modèles",
    "⚖️ Analyse du seuil",
    "🎯 Prédiction",
    "⚙️ Méthodologie & limites"
])


# ============================================================
# ONGLET 1 : DASHBOARD
# ============================================================

with onglets[0]:

    afficher_titre(
        "Vue générale du projet",
        "Présentation synthétique du problème et des résultats."
    )

    comparaison = lire_csv("comparaison_modeles_test.csv")
    gains = lire_csv("tableau_gains.csv")

    # Valeurs du dataset connues à partir de l'analyse exploratoire
    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Observations", "45 211")
    c2.metric("Variables initiales", "17")
    c3.metric("Souscriptions positives", "11,7 %")
    c4.metric("Type de problème", "Classification")

    st.divider()

    gauche, droite = st.columns([1.2, 1])

    with gauche:
        st.subheader("Objectif métier")

        st.markdown("""
        L'objectif est d'aider une banque à identifier les clients
        ayant une plus forte tendance à souscrire à un dépôt à terme.

        Le modèle permet de :

        - Estimer un score de souscription.
        - Classer les clients selon leur score.
        - Prioriser les campagnes téléphoniques.
        - Réduire les contacts moins susceptibles d'aboutir.
        """)

    with droite:
        st.subheader("Configuration du modèle")

        st.markdown(f"""
        <div class="info-card">
            <b>Algorithme sélectionné</b><br>
            {nom_modele}<br><br>
            <b>Seuil par défaut</b><br>
            {seuil_defaut:.2f}<br><br>
            <b>Variable cible</b><br>
            y : souscription (yes / no)<br><br>
            <b>Type d'apprentissage</b><br>
            Apprentissage supervisé
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.subheader("Comparaison des modèles sur le test")

    if comparaison is not None:
        afficher_tableau(comparaison.round(3))

    else:
        st.info("Le fichier comparaison_modeles_test.csv est indisponible.")

    st.info(
        "Important : le score produit par le modèle sert à classer les clients. "
        "Il ne garantit pas leur décision réelle de souscription."
    )


# ============================================================
# ONGLET 2 : EXPLORATION ET EDA
# ============================================================

with onglets[1]:

    afficher_titre(
        "Exploration des données",
        "Analyse descriptive, distributions et relations entre variables."
    )

    st.markdown("### Source des données")

    dataset_local = BASE_DIR / "bank-full.csv"

    df = None

    if dataset_local.exists():
        try:
            df = pd.read_csv(dataset_local, sep=";")
            st.success("Dataset bank-full.csv chargé depuis le projet.")
        except Exception:
            df = pd.read_csv(dataset_local)

    fichier_upload = st.file_uploader(
        "Ou importer un dataset CSV pour l'exploration",
        type=["csv"],
        key="eda_upload"
    )

    if fichier_upload is not None:
        df = obtenir_dataset(fichier_upload)

    if df is None:
        st.warning(
            "Pour utiliser cette section, ajoutez bank-full.csv "
            "dans le dossier BankMKT ou importez votre dataset ici."
        )

    else:
        # Indicateurs généraux
        a, b, c, d = st.columns(4)

        a.metric("Lignes", format_nombre(df.shape[0]))
        b.metric("Colonnes", df.shape[1])
        c.metric("Valeurs manquantes", format_nombre(df.isna().sum().sum()))
        d.metric("Doublons", format_nombre(df.duplicated().sum()))

        st.divider()

        tab_data, tab_stats, tab_graph, tab_corr = st.tabs([
            "Aperçu des données",
            "Statistiques descriptives",
            "Distributions",
            "Corrélations"
        ])

        with tab_data:
            st.subheader("Aperçu du dataset")
            st.dataframe(df.head(20), use_container_width=True)

            st.subheader("Types des variables")

            types_df = pd.DataFrame({
                "Variable": df.columns,
                "Type": df.dtypes.astype(str).values,
                "Valeurs manquantes": df.isna().sum().values,
                "Valeurs uniques": df.nunique().values
            })

            st.dataframe(types_df, use_container_width=True, hide_index=True)

        with tab_stats:
            st.subheader("Statistiques descriptives")

            st.dataframe(
                df.describe(include="all").T,
                use_container_width=True
            )

            st.subheader("Qualité des données")

            qualite = pd.DataFrame({
                "Valeurs manquantes": df.isna().sum(),
                "Pourcentage manquant (%)": (
                    df.isna().mean() * 100
                ).round(2),
                "Valeurs uniques": df.nunique()
            })

            st.dataframe(qualite, use_container_width=True)

        with tab_graph:
            st.subheader("Analyse univariée")

            colonnes = st.multiselect(
                "Choisir les variables à analyser",
                options=list(df.columns),
                default=list(df.columns[:2])
            )

            for col in colonnes:
                st.pyplot(
                    graphique_distribution(df, col),
                    clear_figure=True
                )

            if "y" in df.columns:
                st.subheader("Distribution de la variable cible")

                cible = df["y"].astype(str).value_counts()

                fig, ax = plt.subplots(figsize=(6, 4))
                cible.plot(kind="bar", ax=ax)
                ax.set_title("Répartition des souscriptions")
                ax.set_xlabel("Souscription")
                ax.set_ylabel("Nombre de clients")
                ax.tick_params(axis="x", rotation=0)
                fig.tight_layout()

                st.pyplot(fig, clear_figure=True)

        with tab_corr:
            st.subheader("Matrice de corrélation")

            numeriques = df.select_dtypes(include=np.number)

            if numeriques.shape[1] >= 2:
                corr = numeriques.corr()

                fig, ax = plt.subplots(figsize=(10, 7))
                image = ax.imshow(corr, aspect="auto", cmap="coolwarm",
                                  vmin=-1, vmax=1)

                ax.set_xticks(range(len(corr.columns)))
                ax.set_yticks(range(len(corr.columns)))

                ax.set_xticklabels(
                    corr.columns,
                    rotation=90
                )
                ax.set_yticklabels(corr.columns)

                fig.colorbar(image, ax=ax, label="Corrélation")
                ax.set_title("Matrice de corrélation de Pearson")
                fig.tight_layout()

                st.pyplot(fig, clear_figure=True)

                st.caption(
                    "La corrélation mesure une relation linéaire entre "
                    "variables numériques. Elle ne prouve pas une causalité."
                )
            else:
                st.info("Pas assez de variables numériques.")


# ============================================================
# ONGLET 3 : PERFORMANCE DES MODELES
# ============================================================

with onglets[2]:

    afficher_titre(
        "Évaluation et comparaison des modèles",
        "Analyse des performances sur les données de test et validation croisée."
    )

    comparaison_test = lire_csv("comparaison_modeles_test.csv")
    comparaison_cv = lire_csv("comparaison_validation_croisee.csv")
    importance = lire_csv("importance_variables.csv")
    gains = lire_csv("courbe_gains.csv")
    deciles = lire_csv("taux_par_decile.csv")
    intervalles = lire_csv("intervalles_confiance.csv")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Comparaison",
        "Importance des variables",
        "Courbe de gains",
        "Intervalles de confiance"
    ])

    with tab1:
        st.subheader("Résultats sur le jeu de test")

        if comparaison_test is not None:
            afficher_tableau(comparaison_test.round(4))
        else:
            st.warning("comparaison_modeles_test.csv introuvable.")

        st.subheader("Validation croisée")

        if comparaison_cv is not None:
            afficher_tableau(comparaison_cv.round(4))
        else:
            st.info("comparaison_validation_croisee.csv introuvable.")

        st.caption(
            "La validation croisée permet d'étudier la stabilité des "
            "performances sur plusieurs partitions des données."
        )

    with tab2:
        st.subheader("Importance des variables")

        if importance is not None and not importance.empty:
            colonne_variable = importance.columns[0]
            colonnes_valeurs = importance.select_dtypes(
                include=np.number
            ).columns.tolist()

            if colonnes_valeurs:
                colonne_score = colonnes_valeurs[0]

                top = importance.nlargest(15, colonne_score)
                top = top.sort_values(colonne_score)

                fig, ax = plt.subplots(figsize=(9, 6))

                ax.barh(
                    top[colonne_variable].astype(str),
                    top[colonne_score]
                )

                ax.set_title("Top 15 des variables importantes")
                ax.set_xlabel(colonne_score)
                fig.tight_layout()

                st.pyplot(fig, clear_figure=True)

                afficher_tableau(importance)

            else:
                afficher_tableau(importance)
        else:
            st.info("Fichier importance_variables.csv indisponible.")

        st.caption(
            "L'importance d'une variable indique sa contribution selon "
            "la méthode utilisée. Elle ne signifie pas nécessairement "
            "qu'elle cause la souscription."
        )

    with tab3:
        st.subheader("Courbe de gains cumulés")

        if gains is not None and gains.shape[1] >= 2:
            fig, ax = plt.subplots(figsize=(8, 5))

            x = gains.iloc[:, 0]
            y = gains.iloc[:, 1]

            ax.plot(x * 100, y * 100, marker="o", label="Modèle")
            ax.plot([0, 100], [0, 100], "--", label="Sélection aléatoire")

            ax.set_xlabel("Pourcentage de clients ciblés")
            ax.set_ylabel("Pourcentage de souscripteurs identifiés")
            ax.set_title("Courbe de gains cumulés")
            ax.legend()
            ax.grid(alpha=0.25)

            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)

            st.caption(
                "Une courbe située au-dessus de la diagonale indique "
                "que le classement du modèle est meilleur qu'une sélection "
                "aléatoire."
            )
        else:
            st.info("courbe_gains.csv indisponible.")

        if deciles is not None:
            st.subheader("Taux de souscription par décile")
            afficher_tableau(deciles.round(3))

            st.bar_chart(deciles.set_index(deciles.columns[0]))

    with tab4:
        st.subheader("Intervalles de confiance")

        if intervalles is not None:
            afficher_tableau(intervalles.round(4))
        else:
            st.info("intervalles_confidence.csv indisponible.")


# ============================================================
# ONGLET 4 : ANALYSE DU SEUIL
# ============================================================

with onglets[3]:

    afficher_titre(
        "Analyse du seuil de décision",
        "Étudier le compromis entre précision, rappel et F1-score."
    )

    seuils = lire_csv("compromis_seuils.csv")

    if seuils is not None and not seuils.empty:

        st.markdown("""
        Le seuil transforme le score du modèle en décision :

        - Score supérieur ou égal au seuil : client à cibler.
        - Score inférieur au seuil : client non prioritaire.

        Augmenter le seuil réduit généralement le nombre de clients ciblés,
        mais peut aussi faire manquer davantage de souscripteurs.
        """)

        st.subheader("Résultats selon le seuil")

        afficher_tableau(seuils.round(3))

        # Repérage des colonnes même si leur nom varie légèrement
        colonnes = {str(c).lower(): c for c in seuils.columns}

        col_seuil = next(
            (v for k, v in colonnes.items() if "seuil" in k),
            None
        )
        col_precision = next(
            (v for k, v in colonnes.items()
             if "précision" in k or "precision" in k),
            None
        )
        col_rappel = next(
            (v for k, v in colonnes.items()
             if "rappel" in k or "recall" in k),
            None
        )
        col_f1 = next(
            (v for k, v in colonnes.items() if k == "f1" or "f1" in k),
            None
        )

        if col_seuil and (col_precision or col_rappel or col_f1):
            fig, ax = plt.subplots(figsize=(9, 5))

            for col, label in [
                (col_precision, "Précision"),
                (col_rappel, "Rappel"),
                (col_f1, "F1-score")
            ]:
                if col:
                    ax.plot(
                        seuils[col_seuil],
                        seuils[col],
                        marker="o",
                        label=label
                    )

            ax.axvline(
                seuil_defaut,
                linestyle="--",
                label=f"Seuil par défaut ({seuil_defaut:.2f})"
            )

            ax.set_xlabel("Seuil de décision")
            ax.set_ylabel("Score")
            ax.set_title("Évolution des métriques selon le seuil")
            ax.legend()
            ax.grid(alpha=0.25)
            fig.tight_layout()

            st.pyplot(fig, clear_figure=True)

        st.divider()

        st.subheader("Interprétation métier")

        st.markdown("""
        Le choix du seuil dépend de l'objectif de la campagne :

        | Priorité | Conséquence |
        |---|---|
        | Rappel élevé | Identifier davantage de souscripteurs potentiels |
        | Précision élevée | Réduire les appels vers des clients non intéressés |
        | F1-score | Chercher un compromis entre précision et rappel |

        Le meilleur seuil mathématique n'est pas automatiquement le meilleur
        choix métier. Le coût des appels et la capacité des conseillers doivent
        également être pris en compte.
        """)

    else:
        st.warning("Le fichier compromis_seuils.csv est introuvable.")


# ============================================================
# ONGLET 5 : PREDICTION
# ============================================================

with onglets[4]:

    afficher_titre(
        "Prédiction de souscription",
        "Évaluer un client ou importer plusieurs clients pour obtenir leurs scores."
    )

    choix = st.radio(
        "Type de prédiction",
        ["Client individuel", "Prédiction en lot"],
        horizontal=True
    )

    if choix == "Client individuel":

        st.subheader("Informations du client")

        with st.form("form_prediction"):

            c1, c2, c3 = st.columns(3)
            v = {}

            with c1:
                v["age"] = st.number_input(
                    "Âge",
                    min_value=18,
                    max_value=100,
                    value=int(plages["age"]["mediane"])
                )

                v["balance"] = st.number_input(
                    "Solde annuel moyen",
                    min_value=int(plages["balance"]["min"]),
                    max_value=int(plages["balance"]["max"]),
                    value=int(plages["balance"]["mediane"])
                )

                v["job"] = st.selectbox("Métier", modalites["job"])
                v["marital"] = st.selectbox(
                    "Situation familiale",
                    modalites["marital"]
                )
                v["education"] = st.selectbox(
                    "Niveau d'éducation",
                    modalites["education"]
                )

            with c2:
                v["default"] = st.selectbox(
                    "Défaut de crédit",
                    modalites["default"]
                )
                v["housing"] = st.selectbox(
                    "Prêt immobilier",
                    modalites["housing"]
                )
                v["loan"] = st.selectbox(
                    "Prêt personnel",
                    modalites["loan"]
                )
                v["contact"] = st.selectbox(
                    "Type de contact",
                    modalites["contact"]
                )
                v["month"] = st.selectbox(
                    "Mois du contact",
                    modalites["month"]
                )

            with c3:
                v["day"] = st.number_input(
                    "Jour du mois",
                    min_value=1,
                    max_value=31,
                    value=int(plages["day"]["mediane"])
                )

                v["campaign"] = st.number_input(
                    "Contacts durant cette campagne",
                    min_value=1,
                    max_value=100,
                    value=int(plages["campaign"]["mediane"])
                )

                jamais = st.checkbox(
                    "Client jamais contacté auparavant",
                    value=True
                )

                if jamais:
                    v["pdays"] = -1
                    v["previous"] = 0
                else:
                    v["pdays"] = st.number_input(
                        "Jours depuis le dernier contact",
                        min_value=0,
                        max_value=900,
                        value=90
                    )

                    v["previous"] = st.number_input(
                        "Contacts avant cette campagne",
                        min_value=0,
                        max_value=100,
                        value=1
                    )

                v["poutcome"] = st.selectbox(
                    "Résultat de la campagne précédente",
                    modalites["poutcome"]
                )

            seuil = st.slider(
                "Seuil de décision",
                min_value=0.05,
                max_value=0.95,
                value=float(np.clip(seuil_defaut, 0.05, 0.95)),
                step=0.01
            )

            lancer = st.form_submit_button(
                "🚀 Lancer la prédiction",
                use_container_width=True
            )

        if lancer:

            client = pd.DataFrame([v])

            # Même transformation que dans le notebook
            client["jamais_contacte"] = (
                client["pdays"] == -1
            ).astype(int)

            client.loc[
                client["pdays"] == -1,
                "pdays"
            ] = 0

            try:
                client = client.reindex(columns=cols)

                score = float(
                    modele.predict_proba(client)[:, 1][0]
                )

                decision = score >= seuil

                st.divider()
                st.subheader("Résultat de la prédiction")

                a, b, c = st.columns(3)

                a.metric(
                    "Score de souscription",
                    f"{score * 100:.2f} %"
                )

                b.metric(
                    "Seuil choisi",
                    f"{seuil:.2f}"
                )

                binaire = "Oui" if decision else "Non"
                c.metric("Décision du modèle", binaire)

                st.progress(float(np.clip(score, 0, 1)))

                if decision:
                    st.success(
                        "Client prioritaire : le score atteint "
                        "ou dépasse le seuil."
                    )
                else:
                    st.warning(
                        "Client non prioritaire selon le seuil sélectionné."
                    )

                st.caption(
                    "Le score est une sortie du modèle. Il ne représente "
                    "pas nécessairement une probabilité parfaitement calibrée."
                )

                with st.expander("Voir les données utilisées"):
                    st.dataframe(client, use_container_width=True)

            except Exception as e:
                st.error(f"Erreur pendant la prédiction : {e}")

    else:

        st.subheader("Prédiction sur plusieurs clients")

        st.markdown("""
        Importez un fichier CSV contenant les variables explicatives
        nécessaires au modèle. La variable `duration` n'est pas utilisée.
        """)

        fichier_clients = st.file_uploader(
            "Importer un fichier de clients",
            type=["csv"],
            key="batch_upload"
        )

        if fichier_clients is not None:

            try:
                clients = obtenir_dataset(fichier_clients)

                st.write("Aperçu des données importées")
                st.dataframe(clients.head(), use_container_width=True)

                if st.button("Calculer les prédictions"):

                    clients_prediction = clients.copy()

                    if "pdays" in clients_prediction.columns:
                        if "jamais_contacte" not in clients_prediction.columns:
                            clients_prediction["jamais_contacte"] = (
                                clients_prediction["pdays"] == -1
                            ).astype(int)

                        clients_prediction.loc[
                            clients_prediction["pdays"] == -1,
                            "pdays"
                        ] = 0

                    manquantes = [
                        col for col in cols
                        if col not in clients_prediction.columns
                    ]

                    if manquantes:
                        st.error(
                            "Colonnes manquantes : "
                            + ", ".join(manquantes)
                        )
                    else:
                        X_clients = clients_prediction[cols]

                        scores = modele.predict_proba(X_clients)[:, 1]

                        resultat = clients.copy()
                        resultat["score_souscription"] = scores
                        resultat["decision"] = np.where(
                            scores >= seuil_defaut,
                            "A appeler",
                            "Non prioritaire"
                        )

                        resultat = resultat.sort_values(
                            "score_souscription",
                            ascending=False
                        )

                        st.success(
                            f"{len(resultat)} prédictions réalisées."
                        )

                        st.dataframe(
                            resultat,
                            use_container_width=True
                        )

                        csv = resultat.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            "⬇️ Télécharger les résultats",
                            data=csv,
                            file_name="predictions_bank_marketing.csv",
                            mime="text/csv"
                        )

            except Exception as e:
                st.error(f"Erreur de lecture du fichier : {e}")

# Évaluation indépendante sur le jeu de test

test = lire_csv("predictions_test.csv")

if test is not None:

    st.subheader("Évaluation sur le jeu de test indépendant")

    y_true = test["y_reel"]
    y_pred = test["prediction"]
    scores = test["score_souscription"]

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        average_precision_score,
        confusion_matrix
    )

    a, b, c, d = st.columns(4)

    a.metric("Accuracy", f"{accuracy_score(y_true, y_pred):.2%}")
    b.metric("Precision", f"{precision_score(y_true, y_pred):.2%}")
    c.metric("Recall", f"{recall_score(y_true, y_pred):.2%}")
    d.metric("F1-score", f"{f1_score(y_true, y_pred):.2%}")

    st.metric(
        "PR-AUC",
        f"{average_precision_score(y_true, scores):.3f}"
    )

    st.subheader("Matrice de confusion")

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(6, 4))

    from sklearn.metrics import ConfusionMatrixDisplay

    ConfusionMatrixDisplay(
        cm,
        display_labels=["No", "Yes"]
    ).plot(ax=ax, cmap="Blues", colorbar=False)

    st.pyplot(fig)

else:
    st.warning("Fichier predictions_test.csv introuvable.")



# ============================================================
# ONGLET 6 : METHODOLOGIE ET LIMITES
# ============================================================

with onglets[5]:

    afficher_titre(
        "Méthodologie, paramètres et limites",
        "Informations techniques sur le modèle et son utilisation."
    )

    tab_methode, tab_params, tab_limites = st.tabs([
        "Pipeline ML",
        "Hyperparamètres",
        "Limites"
    ])

    with tab_methode:

        st.subheader("Étapes de préparation")

        st.markdown("""
        Le pipeline de prédiction suit les principales étapes suivantes :

        1. Réception des informations du client.
        2. Création de la variable `jamais_contacte`.
        3. Encodage des variables catégorielles.
        4. Standardisation des variables numériques.
        5. Sélection des variables selon la préparation du projet.
        6. Application du modèle de classification.
        7. Calcul du score et comparaison avec le seuil.
        """)

        st.subheader("Configuration générale")

        infos = pd.DataFrame({
            "Élément": [
                "Type de problème",
                "Apprentissage",
                "Variable cible",
                "Modèle",
                "Seuil par défaut",
                "Nombre de variables en entrée"
            ],
            "Valeur": [
                "Classification binaire",
                "Supervisé",
                "y",
                str(nom_modele),
                round(seuil_defaut, 3),
                len(cols)
            ]
        })

        afficher_tableau(infos)

    with tab_params:

        st.subheader("Hyperparamètres du modèle")

        estimateur = obtenir_modele_final()

        if hasattr(estimateur, "get_params"):
            params = estimateur.get_params(deep=False)

            params_df = pd.DataFrame(
                list(params.items()),
                columns=["Hyperparamètre", "Valeur"]
            )

            afficher_tableau(params_df)

        else:
            st.info(
                "Les hyperparamètres ne sont pas accessibles "
                "directement pour cet estimateur."
            )

        st.caption(
            "Les paramètres affichés sont ceux de l'estimateur chargé "
            "depuis le fichier joblib. Ils correspondent à la configuration "
            "enregistrée, et non à toutes les configurations testées."
        )

    with tab_limites:

        st.subheader("Limites et précautions d'utilisation")

        st.markdown("""
        **1. Limites des données**

        - Les données proviennent d'une campagne bancaire portugaise
          réalisée entre 2008 et 2010.
        - Les comportements des clients peuvent évoluer avec le temps.
        - Les résultats ne sont pas automatiquement généralisables
          à une autre banque ou à un autre pays.

        **2. Limites du modèle**

        - Une prédiction reste une estimation statistique.
        - Un client classé comme prioritaire peut refuser l'offre.
        - Un client classé comme non prioritaire peut tout de même souscrire.
        - Les performances dépendent de la qualité des données en entrée.

        **3. Choix de la variable duration**

        La durée de l'appel est exclue car elle n'est connue qu'après
        le contact téléphonique. Elle ne peut donc pas être utilisée
        pour sélectionner les clients avant l'appel.

        **4. Utilisation responsable**

        Le modèle est un outil d'aide à la décision. Il ne doit pas remplacer
        le jugement humain ni être utilisé comme unique critère de décision.
        """)

        st.info(
            "Une surveillance régulière des performances et un "
            "réentraînement peuvent être nécessaires lorsque les données "
            "ou le contexte métier évoluent."
        )


# ------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------

st.divider()

st.caption(
    "Bank Marketing Analytics | Projet académique de Machine Learning "
    "| Prototype de démonstration"
)

# Application Streamlit : démonstration du modèle Bank Marketing
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title="Bank Marketing", layout="wide")


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modele_bank_marketing.joblib"

@st.cache_resource
def charger():
    return joblib.load(MODEL_PATH)

paquet = charger()

modele, seuil_defaut = paquet["pipeline"], paquet["seuil"]
cols, modalites, plages = paquet["colonnes_modele"], paquet["modalites"], paquet["plages"]

def lire(nom):
    try:
        return pd.read_csv(nom)
    except FileNotFoundError:
        return None

st.title("Prédiction de souscription à un dépôt à terme")
st.caption(f"Modèle : {paquet['nom_modele']} | Projet ML, ISG Bizerte | prototype de démonstration")
onglet1, onglet2, onglet3, onglet4 = st.tabs(["Prédire un client", "Compromis du seuil", "Résultats du projet", "Limites"])

with onglet1:
    st.subheader("Informations du client (sans la durée de l'appel)")
    c1, c2, c3 = st.columns(3)
    v = {}
    with c1:
        v["age"] = st.number_input("Âge", 18, 100, int(plages["age"]["mediane"]))
        v["balance"] = st.number_input("Solde annuel moyen (€)", int(plages["balance"]["min"]), int(plages["balance"]["max"]), int(plages["balance"]["mediane"]))
        v["job"] = st.selectbox("Métier", modalites["job"])
        v["marital"] = st.selectbox("Situation familiale", modalites["marital"])
        v["education"] = st.selectbox("Éducation", modalites["education"])
    with c2:
        v["default"] = st.selectbox("Défaut de crédit", modalites["default"])
        v["housing"] = st.selectbox("Prêt immobilier", modalites["housing"])
        v["loan"] = st.selectbox("Prêt personnel", modalites["loan"])
        v["contact"] = st.selectbox("Type de contact", modalites["contact"])
        v["month"] = st.selectbox("Mois du contact", modalites["month"])
    with c3:
        v["day"] = st.number_input("Jour du mois", 1, 31, int(plages["day"]["mediane"]))
        v["campaign"] = st.number_input("Contacts durant cette campagne", 1, 100, int(plages["campaign"]["mediane"]))
        jamais = st.checkbox("Jamais contacté auparavant", value=True)
        v["pdays"] = -1 if jamais else st.number_input("Jours depuis le dernier contact", 0, 900, 90)
        v["previous"] = 0 if jamais else st.number_input("Contacts avant cette campagne", 0, 100, 1)
        v["poutcome"] = st.selectbox("Résultat de la campagne précédente", modalites["poutcome"])

    seuil = st.slider("Seuil de décision", 0.05, 0.95, float(round(seuil_defaut, 2)), 0.01)
    client = pd.DataFrame([v])
    client["jamais_contacte"] = (client["pdays"] == -1).astype(int)
    client.loc[client["pdays"] == -1, "pdays"] = 0
    score = float(modele.predict_proba(client[cols])[:, 1][0])
    st.metric("Score de souscription", f"{score:.2f}")
    st.success("À appeler") if score >= seuil else st.warning("Ne pas appeler")
    st.caption("Le score classe les clients ; ce n'est pas une probabilité exacte.")

with onglet2:
    t = lire("compromis_seuils.csv")
    if t is not None:
        st.write("Plus le seuil monte, moins on appelle de clients, la précision monte et le rappel baisse.")
        st.dataframe(t.round(3))
        fig, ax = plt.subplots(figsize=(7, 4))
        t.set_index("Seuil")[["Précision", "Rappel", "F1"]].plot(marker="o", ax=ax)
        st.pyplot(fig)

with onglet3:
    for nom, titre in [("comparaison_modeles_test.csv", "Comparaison des modèles (test)"),
                       ("intervalles_confiance.csv", "PR-AUC avec intervalle de confiance"),
                       ("tableau_gains.csv", "Appeler seulement les mieux classés")]:
        d = lire(nom)
        if d is not None:
            st.subheader(titre)
            st.dataframe(d.round(3))
    g = lire("courbe_gains.csv")
    dec = lire("taux_par_decile.csv")
    imp = lire("importance_variables.csv")
    a, b = st.columns(2)
    if g is not None:
        fig, ax = plt.subplots()
        ax.plot(g["part_clients"] * 100, g["part_souscripteurs"] * 100, label="Modèle")
        ax.plot([0, 100], [0, 100], "k--", label="Hasard")
        ax.set_xlabel("% de clients appelés"); ax.set_ylabel("% de souscripteurs trouvés"); ax.legend()
        a.pyplot(fig)
    if imp is not None:
        fig, ax = plt.subplots()
        imp.set_index(imp.columns[0]).iloc[:, 0].head(10).sort_values().plot(kind="barh", ax=ax)
        ax.set_title("Variables importantes")
        b.pyplot(fig)
    if dec is not None:
        st.bar_chart(dec.set_index(dec.columns[0]))

with onglet4:
    st.markdown("""
- Le modèle aide à **classer** les clients, il ne prédit pas avec certitude une décision individuelle.
- La sortie est un **score**, pas une probabilité.
- `duration` est exclue (inconnue avant l'appel).
- Données portugaises 2008-2010 : ré-entraînement nécessaire dans un autre contexte.
- Aide à la décision : le conseiller garde la main.
""")

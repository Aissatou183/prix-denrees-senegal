"""Application Streamlit : prix attendu d'une denrée sur un marché du Sénégal.
Charge le Pipeline complet (préparation + forêt aléatoire) sauvegardé avec joblib ; ne réentraîne rien."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ICI = Path(__file__).parent
SEUIL_ALERTE = 0.25          # écart relatif au-delà duquel on recommande une vérification (2 x l'erreur relative médiane)
ERREUR_REL_MEDIANE = 0.121   # erreur relative médiane du modèle sur le test 2025-2026

DENREES_FR = {
    "Millet": "Mil",
    "Rice (imported)": "Riz importé",
    "Maize (local)": "Maïs local",
    "Sorghum": "Sorgho",
    "Maize (imported)": "Maïs importé",
    "Rice (local)": "Riz local",
    "Beans (niebe)": "Niébé",
    "Rice (ordinary, first quality)": "Riz ordinaire (1re qualité)",
    "Groundnuts (shelled)": "Arachide décortiquée",
    "Groundnuts (unshelled)": "Arachide non décortiquée",
    "Sorghum (imported)": "Sorgho importé",
}
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre"]


@st.cache_resource
def charger():
    modele = joblib.load(ICI / "modele_prix.joblib")
    marches = pd.read_csv(ICI / "marches.csv").set_index("market")
    denrees = json.load(open(ICI / "denrees.json", encoding="utf-8"))
    return modele, marches, denrees


def predire(modele, marches, denree, marche, annee, mois):
    """Même construction des variables que le carnet (sections 7 et 9)."""
    m = marches.loc[marche]
    X = pd.DataFrame([{
        "annee": annee, "latitude": m["latitude"], "longitude": m["longitude"],
        "mois_sin": np.sin(2 * np.pi * mois / 12), "mois_cos": np.cos(2 * np.pi * mois / 12),
        "admin1": m["admin1"], "admin2": m["admin2"], "market": marche, "commodity": denree,
    }])
    return float(modele.predict(X)[0])


st.set_page_config(page_title="Prix des denrées au Sénégal", page_icon="🌾")
modele, marches, denrees = charger()

st.title("🌾 Prix attendu d'une denrée au Sénégal")
st.write("Estimez le prix « normal » (en FCFA par kg) d'une denrée sur un marché et un mois donnés, "
         "pour repérer les hausses anormales. Données : Programme alimentaire mondial (PAM), prix de détail.")

col1, col2 = st.columns(2)
with col1:
    denree = st.selectbox("Denrée", [d for d in DENREES_FR if d in denrees], format_func=lambda d: DENREES_FR[d])
    marche = st.selectbox("Marché", sorted(marches.index))
    st.caption(f"Région : {marches.loc[marche, 'admin1']} · Département : {marches.loc[marche, 'admin2']}")
with col2:
    annee = st.number_input("Année", min_value=2000, max_value=2030, value=2026, step=1)
    mois = st.selectbox("Mois", range(1, 13), index=5, format_func=lambda i: MOIS[i - 1])
    observe = st.number_input("Prix observé (FCFA/kg), facultatif (0 = aucun)", min_value=0.0, max_value=5000.0, value=0.0, step=10.0)

if annee > 2026:
    st.warning("Le modèle a été entraîné sur les relevés jusqu'en 2024 (test 2025-2026) : une année plus lointaine est une extrapolation peu fiable.")

if st.button("Prédire", type="primary"):
    p = predire(modele, marches, denree, marche, int(annee), int(mois))
    st.metric("Prix attendu", f"{p:,.0f} FCFA/kg".replace(",", " "))
    st.write(f"Écart typique : entre **{p*(1-ERREUR_REL_MEDIANE):,.0f}** et **{p*(1+ERREUR_REL_MEDIANE):,.0f}** FCFA/kg "
             f"(erreur relative médiane du modèle sur le test : {ERREUR_REL_MEDIANE:.1%}).".replace(",", " "))
    st.caption(f"Valeur exacte du modèle : {p:.2f} FCFA/kg")
    if observe > 0:
        ecart = observe / p - 1
        if abs(ecart) > SEUIL_ALERTE:
            st.error(f"Prix observé {observe:,.0f} FCFA/kg : écart de {ecart:+.0%} avec le prix attendu. "
                     "À vérifier : c'est un signal, pas une preuve (vraie flambée ou erreur de saisie).".replace(",", " "))
        else:
            st.success(f"Prix observé {observe:,.0f} FCFA/kg : écart de {ecart:+.0%}, dans la zone normale (seuil d'alerte : ±25 %).".replace(",", " "))

with st.expander("Ce que fait ce modèle, sa performance et ses limites", expanded=True):
    st.markdown("""
**Ce qu'il fait.** Une forêt aléatoire (200 arbres) prédit le prix au kg à partir de la denrée, du marché (avec sa région et ses coordonnées), de l'année et du mois. Le modèle a été entraîné sur les relevés de 2000 à 2024 ; l'application ne réentraîne rien.

**Performance (test 2025-2026, 7 131 relevés).** Erreur moyenne (MAE) de **69,3 FCFA/kg**, R² de 0,81, erreur relative médiane de 12,1 %. C'est 24,8 % mieux que la meilleure règle simple (médiane par marché × denrée : 92,1).

**Limites.**
- Il surestime en moyenne de 24 FCFA/kg sur 2025-2026 (les prix ont baissé après le pic de 2023) et sous-estime les flambées (arachide, niébé).
- Il ne couvre que 11 denrées (céréales, arachides, niébé) et des prix de détail nominaux (sans correction de l'inflation).
- Les marchés mal couverts (par exemple Sédhiou) sont moins bien prédits.
- Quand un relevé du mois précédent existe, la règle « même prix que le mois d'avant » est plus précise (MAE 32,5) : utilisez ce modèle surtout sans relevé récent.
- Un écart avec le prix attendu est un signal à vérifier, jamais une preuve : ne pas s'en servir pour fixer les prix ni accuser un commerçant.
""")

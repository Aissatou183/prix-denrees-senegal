# Application : prix attendu d'une denrée au Sénégal (bonus du projet)

Application Streamlit qui charge le Pipeline complet (préparation + forêt aléatoire) sauvegardé dans `modele_prix.joblib` et prédit le prix (FCFA/kg) d'une denrée sur un marché et un mois donnés. Elle ne réentraîne rien.

**Lien en ligne : https://prix-denrees-senegal.streamlit.app**

Code source : https://github.com/Aissatou183/prix-denrees-senegal

## Lancement en local
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Contenu du dépôt
- `app.py` : l'application (formulaire à listes déroulantes, prédiction, écart typique, texte sur les limites)
- `modele_prix.joblib` : Pipeline complet (ColumnTransformer + RandomForestRegressor, 200 arbres, `min_samples_leaf=5`, graine 42), entraîné sur 2000-2024
- `marches.csv` : région, département, latitude, longitude de chacun des 67 marchés
- `denrees.json` : les 11 denrées du modèle
- `requirements.txt` : versions des bibliothèques (celles avec lesquelles le modèle a été sauvegardé ; le fichier `.joblib` doit être rechargé avec la même version de scikit-learn)

## Déploiement (Streamlit Community Cloud)
Dépôt GitHub public, branche `main`, fichier principal `app.py`, Python 3.12 (réglage « Advanced settings »).

## Vérification : même prédiction que le carnet
Exemple : denrée « Rice (ordinary, first quality) », marché Ourossogui, janvier 2025 → **519,07 FCFA/kg** (valeur affichée en « valeur exacte du modèle »). Dans le carnet, la même ligne est `X_test.iloc[[0]]` : `final.predict(X_test.iloc[[0]])` donne la même valeur.

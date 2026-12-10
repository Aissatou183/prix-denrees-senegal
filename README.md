# Application : prix attendu d'une denrée au Sénégal (bonus du projet)

Petite application Streamlit qui charge le Pipeline complet (préparation + forêt aléatoire) sauvegardé dans `modele_prix.joblib` et prédit le prix (FCFA/kg) d'une denrée sur un marché et un mois donnés. Elle ne réentraîne rien.

**Lien en ligne : (à compléter après le déploiement)**

## Lancement en local
```bash
cd app
pip install -r requirements.txt
streamlit run app.py
```

## Contenu du dossier
- `app.py` : l'application (formulaire à listes déroulantes, prédiction, écart typique, texte sur les limites)
- `modele_prix.joblib` : Pipeline complet (ColumnTransformer + RandomForestRegressor, 200 arbres, `min_samples_leaf=5`, graine 42), entraîné sur 2000-2024
- `marches.csv` : région, département, latitude, longitude de chacun des 67 marchés
- `denrees.json` : les 11 denrées du modèle
- `requirements.txt` : versions des bibliothèques (celles avec lesquelles le modèle a été sauvegardé ; le fichier `.joblib` doit être rechargé avec la même version de scikit-learn)

## Déploiement (Streamlit Community Cloud)
1. Mettre ce dossier dans un dépôt GitHub public.
2. Sur https://share.streamlit.io : « New app », choisir le dépôt, le fichier `app/app.py`.
3. Copier le lien public ici et en première page du rapport.

## Vérification : même prédiction que le carnet
Exemple : denrée « Rice (ordinary, first quality) », marché Ourossogui, janvier 2025 → **519,07 FCFA/kg** (valeur affichée en « valeur exacte du modèle »). Dans le carnet, la même ligne est `X_test.iloc[[0]]` : `final.predict(X_test.iloc[[0]])` doit donner la même valeur (à quelques centimes près si la version de scikit-learn de Colab diffère).

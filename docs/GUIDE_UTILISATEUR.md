# Guide utilisateur

## Lancer
```powershell
cd projet
.\.venv\Scripts\Activate.ps1
python check_env.py
streamlit run app.py
```
Ouvrir http://localhost:8501.

## Pages
- **Accueil** : chiffres clés et résumé.
- **Exploration** : filtres, distributions, relations, corrélations, cible, carte.
- **Prédiction individuelle** : saisir un logement ; probabilités des 5 classes, explication, scénario « et si ».
- **Prédiction en lot** : charger un CSV (modèle : `data/exemple_lot.csv`), télécharger les résultats.
- **Explicabilité** : variables dont dépend le modèle.
- **Performances** : résultats validation/test, courbes, expériences, validation croisée.
- **Historique** : vos prédictions de la session.
- **Méthodologie** : méthode, limites, versions.

## Mode sombre
Barre latérale > « Mode d'affichage » (Automatique suit l'appareil). Sur téléphone, ouvrir le menu « >> » en haut à gauche.

## Problèmes fréquents
| Message | Solution |
|---|---|
| `No module named 'src'` | Se placer dans le dossier `projet` (celui qui contient `app.py`). |
| `File does not exist: app.py` | Idem : `cd projet`. |
| `No matching distribution` | Python 64 bits 3.12 requis ; vérifier la connexion ; `python -m pip install --upgrade pip`. |
| Erreur au chargement du modèle | `python check_env.py` ; l'application bascule seule sur `best_model_weights.npz`. |
| Colonnes manquantes (lot) | Utiliser les colonnes de `data/exemple_lot.csv`. |

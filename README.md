# Prédiction de la condition des logements (ANN, TensorFlow, Streamlit)

## Contexte et objectif
Projet de Master 2 IA et Big Data. Prédire la variable `condition` (1 à 5) de `kc_house_data`
(21 613 ventes, comté de King, mai 2014 à mai 2015) avec un réseau de neurones artificiels,
puis l'exploiter dans une application Streamlit.

## Technologies
Python 3.12, TensorFlow/Keras, pandas, NumPy, Streamlit, Altair. scikit-learn, Matplotlib, Seaborn et
TensorBoard servent uniquement à l'entraînement et aux notebooks (`requirements-dev.txt`) :
**l'application n'a pas besoin de scikit-learn** (le prétraitement est lu depuis un JSON et appliqué en NumPy).

## Organisation
| Élément | Contenu |
|---|---|
| `data/` | CSV d'origine, jeux découpés (`processed/`), exemple de lot |
| `notebooks/01` | analyse exploratoire |
| `notebooks/02` | découpage et prétraitement |
| `notebooks/03` | réseau de référence expliqué |
| `notebooks/04` | expérimentations, comparaison, sélection, TensorBoard |
| `notebooks/05` | rechargement, test final, analyse des erreurs |
| `src/preprocessing.py` | découpage et transformations |
| `src/models.py` | construction des ANN |
| `src/train.py` | entraînement et suivi |
| `src/experiments.py` | plan d'expériences et sélection |
| `src/evaluate.py` | métriques |
| `src/finalize.py` | sauvegarde et test |
| `src/predict.py` | inférence (partagée avec l'application) |
| `models/` | `best_model.keras`, préprocesseur, métadonnées |
| `results/` | tableaux et métriques |
| `logs/` | TensorBoard |
| `src/features.py` | variables dérivées et prétraitement NumPy (sans scikit-learn) |
| `src/explain.py` | importance par permutation, effets locaux |
| `src/cross_validation.py` | validation croisée 5 plis (train + validation, jamais le test) |
| `notebooks/06`, `07` | validation croisée, explicabilité |
| `tests/` | tests pytest (`pytest -q`) |
| `docs/` | rapport, déploiement, guide utilisateur, soutenance |
| `check_env.py` | diagnostic de l'installation |
| `Dockerfile`, `.github/workflows/ci.yml` | conteneur et intégration continue |
| `app.py` | tableau de bord Streamlit (8 pages, mode clair/sombre/automatique, adapté au téléphone) |

## Installation (terminal PowerShell de VS Code, à la racine du projet)
```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process RemoteSigned
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python check_env.py          # vérifie versions, fichiers et prédictions
```
Pour les notebooks et le réentraînement : `pip install -r requirements-dev.txt`.

## Exécution
Le modèle est **déjà entraîné** ; l'application se lance directement :
```powershell
streamlit run app.py
```
Pages : Accueil, Exploration, Prédiction individuelle (avec « Pourquoi cette prédiction ? »), Prédiction en lot,
Explicabilité, Performances (dont validation croisée), Historique, Méthodologie.
Mode d'affichage : sélecteur Automatique / Clair / Sombre dans la barre latérale (Automatique suit le téléphone
ou l'ordinateur). Le menu ⋮ > Settings > Theme de Streamlit reste disponible.
**Limite** : le sélecteur modifie un réglage du serveur ; si deux visiteurs choisissent des modes différents
en même temps, l'affichage peut basculer. Le menu ⋮ est, lui, propre à chaque visiteur.

Pour tout reproduire :
```powershell
python -m src.preprocessing   # découpage + préprocesseur
python -m src.experiments     # toutes les expériences (20 à 30 min sur CPU)
python -m src.finalize        # modèle final + évaluation test
tensorboard --logdir logs     # http://localhost:6006
```
python -m src.explain         # importance des variables
python -m src.cross_validation  # validation croisée (reprend où elle s'était arrêtée)
python -m pytest -q           # tests
Notebooks : ouvrir dans VS Code, noyau `.venv`, « Run All », dans l'ordre 01 à 07.
`src.experiments` efface et recrée `logs/`.

## Méthode
1. Classification multiclasse ordinale ; métrique principale : F1 macro.
2. Découpage 70/15/15 stratifié et groupé par `id` (un logement vendu deux fois reste dans un seul ensemble).
3. `price`, `id` et `date` retirés ; âges calculés par rapport à 2015 ; log + standardisation des surfaces ;
   one-hot du code postal. Ajustement sur le train uniquement.
4. 30 expériences : architectures, activations, optimiseurs, learning rate, batch, epochs, dropout,
   L1, L2, BatchNorm, initialisation, ReduceLROnPlateau, poids de classes, sortie ordinale, combinaisons.
5. Les 6 meilleures confirmées sur 3 graines ; sélection sur la validation seule.

## Résultats
Modèle retenu : **ANN_Model_26** (64-32, ReLU, Softmax, Adam 0,001, batch 64, early stopping,
poids de classes en racine carrée).

| Métrique | Train | Validation | Test | Test, « toujours 3 » |
|---|---|---|---|---|
| F1 macro | 0,465 | 0,342 | 0,365 | 0,158 |
| Accuracy | 0,706 | 0,677 | 0,681 | 0,650 |
| Accuracy équilibrée | 0,626 | 0,348 | 0,387 | 0,200 |
| MAE ordinale | 0,343 | 0,378 | 0,373 | 0,430 |
| ROC-AUC (OvR) | 0,902 | 0,832 | 0,858 | |

Validation croisée 5 plis (train + validation), F1 macro : ANN_Model_26 **0,348 ± 0,021**, ANN_Model_25
0,332 ± 0,026, ANN_Model_30 0,313 ± 0,033, les autres 0,298 à 0,307. Le modèle retenu est aussi premier ici, mais
ANN_Model_25 est à moins d'un écart-type : la différence n'est pas démontrée.

Variables importantes (permutation, validation) : l'âge du bâtiment domine (`yr_built`), puis le code postal,
les salles de bain et la surface ; `grade`, `view`, `waterfront` et `bedrooms` n'ont pas d'effet mesurable.

(La validation correspond au modèle sauvegardé, graine 42 ; la moyenne sur 3 graines est 0,340.)

## Limites
- Les classes 1 et 2 sont mal reconnues (test : 0/4 et 5/25). Ne pas utiliser pour détecter les logements vétustes.
- Les meilleures configurations sont très proches : leur classement est peu robuste.
- L'exploration a porté sur tout le fichier, avant découpage.
- Domaine appris : comté de King, 2014-2015.
- Des résultats réentraînés sur une autre machine peuvent différer légèrement.
- Le test a été consulté : toute nouvelle amélioration devra être évaluée sur de nouvelles données.

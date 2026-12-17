# Déploiement sur Streamlit Community Cloud (gratuit)

## Avant de commencer
1. Dans le dossier du projet : `python check_env.py` doit finir par « TOUT EST OK ».
2. `streamlit run app.py` doit fonctionner en local.

## Étape 1 : mettre le projet sur GitHub
1. Créer un compte sur github.com, puis un dépôt **public** vide (ex. `condition-logements`).
2. Dans PowerShell, à la racine du projet :
```powershell
git init
git add .
git commit -m "Projet ANN condition des logements"
git branch -M main
git remote add origin https://github.com/VOTRE_NOM/condition-logements.git
git push -u origin main
```
Le fichier `.gitignore` exclut `.venv`, `logs/` et l'historique local. Le dossier `models/` **doit** partir sur GitHub
(c'est le modèle). Si GitHub refuse un fichier de plus de 100 Mo : ce n'est pas le cas ici (le CSV fait 2,5 Mo).

## Étape 2 : déployer
1. Aller sur share.streamlit.io, se connecter avec GitHub.
2. « Create app » > choisir le dépôt, la branche `main`, le fichier principal `app.py`.
3. « Advanced settings » > **Python 3.12**.
4. « Deploy ». Le premier démarrage installe TensorFlow : compter quelques minutes.

## Points d'attention
- `requirements.txt` est volontairement léger (sans scikit-learn ni Jupyter).
- Mémoire : TensorFlow consomme environ 800 Mo ; la limite gratuite est autour de 1 Go. Si l'application plante
  par manque de mémoire, relancer, ou déployer avec Docker (ci-dessous) sur un hébergeur payant.
- L'application s'endort après une période d'inactivité : le premier visiteur attend le réveil.
- Historique de prédictions : propre à chaque visiteur (session), non conservé.
- Mode sombre : le sélecteur est global au serveur (voir README) ; le menu ⋮ > Settings reste individuel.

## Alternative : Docker
```bash
docker build -t condition-logements .
docker run -p 8501:8501 condition-logements
```
Puis http://localhost:8501. Le même conteneur peut être déployé sur Render, Railway, Fly.io, Google Cloud Run, etc.

## Après mise à jour
`git add . ; git commit -m "..." ; git push` : Streamlit Cloud redéploie automatiquement.

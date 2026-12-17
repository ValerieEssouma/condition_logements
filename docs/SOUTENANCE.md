# Préparation de la soutenance

## Résumé en 30 secondes
Prédire l'état (1 à 5) de logements avec un réseau de neurones. Données très déséquilibrées (65 % de classe 3),
donc F1 macro. Test : F1 macro 0,365 contre 0,158 pour « toujours 3 ». Signal réel, surtout l'âge du bâtiment, mais limité.

## Questions probables
- **Pourquoi pas l'accuracy ?** 65 % en répondant toujours 3. Le F1 macro pèse chaque classe pareil.
- **Pourquoi retirer le prix ?** Il ne sera pas connu à l'usage ; l'inclure serait de la fuite de contexte.
- **Fuite de données ?** Préprocesseur ajusté sur le train ; découpage groupé par logement ; test utilisé une fois.
- **Pourquoi ANN_Model_26 ?** Meilleur F1 macro de validation (3 graines) ; confirmé 1er en validation croisée (0,348 ± 0,021),
  mais ANN_Model_25 est dans l'écart-type.
- **Pourquoi le score est-il modeste ?** Variable subjective, classes 1 et 2 quasi absentes (30 et 172 lignes), variables peu liées à la cible.
- **Qu'est-ce qui compte pour le modèle ?** Âge/rénovation, puis localisation, pièces, surfaces (permutation sur validation).
- **Limites honnêtes ?** Classes rares mal reconnues (0/4 et 5/25), exploration avant découpage, domaine King County 2014-2015, test déjà consulté.
- **85 % des erreurs sont à un niveau d'écart** : le modèle se trompe « de peu ».
- **Améliorations possibles** : plus de données rares, régularisation ordinale, ensembles, nouvelles variables d'état.

# API MLOps de prédiction du risque de retard de paiement

## Présentation du projet

Ce projet a pour objectif de créer une petite API de machine learning permettant d'estimer le risque de retard de paiement d'un client.
L'idée est de reproduire une situation simple : une entreprise souhaite repérer les clients qui présentent un risque de retard de paiement afin de mieux suivre les dossiers sensibles.

Le projet contient deux parties :
- un script d'entraînement du modèle 
- une API FastAPI permettant d'utiliser le modèle sur de nouvelles données.

## Objectif

L'objectif est de prédire la variable `retard_paiement`.

Cette variable vaut :

- `1` si le client présente un risque de retard de paiement 
- `0` sinon

Le modèle renvoie aussi une probabilité estimée de retard.

## Variables utilisées

La base simulée contient plusieurs variables :

- `age` : âge du client 
- `revenu_mensuel` : revenu mensuel du client 
- `anciennete_client` : ancienneté du client en mois 
- `nombre_factures_impayees` : nombre de factures déjà impayées 
- `montant_facture` : montant de la facture 
- `score_satisfaction` : score de satisfaction du client 
- `frequence_utilisation` : fréquence d'utilisation du service 
- `type_contrat` : type de contrat du client

## Fonctionnement du projet

Le fichier `entrainement.py` permet de :

1. créer une base de données simulée 
2. préparer les variables du modèle 
3. entraîner un modèle Random Forest 
4. évaluer les performances du modèle 
5. sauvegarder le modèle entraîné dans le dossier `modele`
6. 
Le fichier `api.py` permet de :

charger le modèle sauvegardé 
recevoir les informations d'un client 
calculer la probabilité de retard 
renvoyer une prédiction sous forme de réponse JSON

## Modèle utilisé

Le modèle utilisé est un Random Forest Classifier.
Ce modèle est utilisé pour prédire si un client présente un risque de retard de paiement ou non.
Le seuil de décision utilisé est fixé à `0.30`.  
Cela permet de détecter davantage de clients à risque, même si cela peut créer plus de faux positifs.
Dans un contexte de risque, ce choix peut être utile car il vaut mieux repérer un maximum de clients sensibles plutôt que de manquer trop de vrais retards.

## Résultats du modèle

La base simulée contient 2 000 clients.

La variable `retard_paiement` est déséquilibrée : environ 9,6 % des clients sont en situation de retard.

Après ajustement du seuil de décision, le modèle obtient notamment :

- Accuracy : environ 0,73 ;
- Precision : environ 0,17 ;
- Recall : environ 0,48 ;
- F1-score : environ 0,25 ;
- ROC-AUC : environ 0,69.

Le recall est important dans ce projet, car l'objectif est surtout de repérer les clients qui risquent réellement d'avoir un retard de paiement.

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix


# Création d'une base simulée


np.random.seed(42)

n = 2000

df = pd.DataFrame({
    "age": np.random.randint(18, 75, n),
    "revenu_mensuel": np.random.normal(2600, 900, n),
    "anciennete_client": np.random.randint(1, 120, n),
    "nombre_factures_impayees": np.random.poisson(0.7, n),
    "montant_facture": np.random.normal(120, 45, n),
    "score_satisfaction": np.random.randint(1, 11, n),
    "frequence_utilisation": np.random.randint(1, 31, n),
    "type_contrat": np.random.choice(
        ["mensuel", "annuel", "deux_ans"],
        n,
        p=[0.55, 0.30, 0.15]
    )
})

df["revenu_mensuel"] = df["revenu_mensuel"].clip(900, 6000)
df["montant_facture"] = df["montant_facture"].clip(30, 300)

df["contrat_mensuel"] = (df["type_contrat"] == "mensuel").astype(int)
df["contrat_annuel"] = (df["type_contrat"] == "annuel").astype(int)
df["contrat_deux_ans"] = (df["type_contrat"] == "deux_ans").astype(int)



# Construction du risque
score = (
    -1.2
    - 0.0003 * df["revenu_mensuel"]
    - 0.015 * df["anciennete_client"]
    + 0.75 * df["nombre_factures_impayees"]
    + 0.006 * df["montant_facture"]
    - 0.18 * df["score_satisfaction"]
    - 0.02 * df["frequence_utilisation"]
    + 0.55 * df["contrat_mensuel"]
    - 0.35 * df["contrat_deux_ans"]
    + np.random.normal(0, 0.7, n)
)

proba_retard = 1 / (1 + np.exp(-score))
df["retard_paiement"] = (proba_retard > np.random.uniform(0, 1, n)).astype(int)
df.to_csv("donnees/clients_paiement.csv", index=False)
print("Aperçu de la base :")
print(df.head())
print("Répartition de la variable retard_paiement :")
print(df["retard_paiement"].value_counts(normalize=True))


# Préparation du modèle

variables = [
    "age",
    "revenu_mensuel",
    "anciennete_client",
    "nombre_factures_impayees",
    "montant_facture",
    "score_satisfaction",
    "frequence_utilisation",
    "contrat_mensuel",
    "contrat_annuel",
    "contrat_deux_ans"
]
X = df[variables]
y = df["retard_paiement"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Entraînement du modèle

modele = RandomForestClassifier(
    n_estimators=200,
    max_depth=7,
    random_state=42,
    class_weight="balanced"
)
modele.fit(X_train, y_train)

# Évaluation

probabilites = modele.predict_proba(X_test)[:, 1]
seuil = 0.30
predictions = (probabilites >= seuil).astype(int)
print("Performance du modèle :")
print("Accuracy :", round(accuracy_score(y_test, predictions), 3))
print("Precision :", round(precision_score(y_test, predictions), 3))
print("Recall :", round(recall_score(y_test, predictions), 3))
print("F1-score :", round(f1_score(y_test, predictions), 3))
print("ROC-AUC :", round(roc_auc_score(y_test, probabilites), 3))
print("Matrice de confusion :")
print(confusion_matrix(y_test, predictions))

# Sauvegarde du modèle

joblib.dump(modele, "modele/modele_retard_paiement.pkl")
joblib.dump(variables, "modele/variables_modele.pkl")

print("Modèle sauvegardé dans le dossier modele")
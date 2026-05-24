import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel


# Chargement du modèle et des variables
modele = joblib.load("modele/modele_retard_paiement.pkl")
variables = joblib.load("modele/variables_modele.pkl")


app = FastAPI(
    title="API de prédiction du risque de retard de paiement",
    description="API simple qui estime le risque de retard de paiement d'un client.",
    version="1.0"
)
class Client(BaseModel):
    age: int
    revenu_mensuel: float
    anciennete_client: int
    nombre_factures_impayees: int
    montant_facture: float
    score_satisfaction: int
    frequence_utilisation: int
    type_contrat: str


@app.get("/")
def accueil():
    return {
        "message": "API de prédiction du risque de retard de paiement",
        "utilisation": "Envoyer les informations d'un client sur /prediction"
    }


@app.post("/prediction")
def prediction(client: Client):

    contrat_mensuel = 1 if client.type_contrat == "mensuel" else 0
    contrat_annuel = 1 if client.type_contrat == "annuel" else 0
    contrat_deux_ans = 1 if client.type_contrat == "deux_ans" else 0

    donnees_client = pd.DataFrame([{
        "age": client.age,
        "revenu_mensuel": client.revenu_mensuel,
        "anciennete_client": client.anciennete_client,
        "nombre_factures_impayees": client.nombre_factures_impayees,
        "montant_facture": client.montant_facture,
        "score_satisfaction": client.score_satisfaction,
        "frequence_utilisation": client.frequence_utilisation,
        "contrat_mensuel": contrat_mensuel,
        "contrat_annuel": contrat_annuel,
        "contrat_deux_ans": contrat_deux_ans
    }])

    donnees_client = donnees_client[variables]

    probabilite = modele.predict_proba(donnees_client)[0][1]

    seuil = 0.30
    risque_retard = 1 if probabilite >= seuil else 0

    if risque_retard == 1:
        interpretation = "Client avec risque de retard de paiement"
    else:
        interpretation = "Client avec risque faible de retard de paiement"

    return {
        "risque_retard": risque_retard,
        "probabilite_retard": round(float(probabilite), 3),
        "interpretation": interpretation
    }
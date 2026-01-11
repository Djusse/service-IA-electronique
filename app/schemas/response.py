"""
Schémas Pydantic pour les réponses API
"""
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
from datetime import datetime


class ParametreInfluent(BaseModel):
    """Paramètre ayant influencé la décision"""
    nom: str = Field(..., description="Nom du paramètre")
    valeur: float = Field(..., description="Valeur du paramètre")
    shap_value: float = Field(..., description="Contribution SHAP (importance)")
    impact: str = Field(..., description="'positif' ou 'negatif'")


class Explication(BaseModel):
    """Explication de la décision IA"""
    parametres_influents: List[ParametreInfluent] = Field(..., description="Top paramètres ayant influencé")
    methode: str = Field(default="SHAP", description="Méthode d'explication utilisée")
    base_value: float = Field(..., description="Valeur de base du modèle")


class Recommandation(BaseModel):
    """Recommandation clinique"""
    categorie: str = Field(..., description="Catégorie de recommandation")
    description: str = Field(..., description="Description détaillée")
    priorite: str = Field(..., description="'haute', 'moyenne', 'basse'")


class DiagnosticResponse(BaseModel):
    """Réponse du diagnostic IA"""
    classe_predite: str = Field(..., description="Classe diagnostiquée")
    score_confiance: float = Field(..., ge=0.0, le=1.0, description="Score de confiance (0-1)")
    probabilites: Dict[str, float] = Field(..., description="Probabilités pour toutes les classes")
    explication: Optional[Explication] = Field(default=None, description="Explication SHAP")
    recommandations: List[Recommandation] = Field(..., description="Recommandations cliniques")
    timestamp: datetime = Field(default_factory=datetime.now, description="Date/heure de la prédiction")
    
    class Config:
        json_schema_extra = {
            "example": {
                "classe_predite": "normal",
                "score_confiance": 0.92,
                "probabilites": {
                    "normal": 0.92,
                    "pre_eclampsie": 0.03,
                    "diabete_gestationnel": 0.02,
                    "infection": 0.01,
                    "souffrance_foetale": 0.01,
                    "travail_premature": 0.01
                },
                "recommandations": [
                    {
                        "categorie": "Suivi",
                        "description": "Continuer le suivi prénatal régulier",
                        "priorite": "moyenne"
                    }
                ]
            }
        }


class HealthCheckResponse(BaseModel):
    """Réponse du health check"""
    status: str = Field(..., description="'healthy' ou 'unhealthy'")
    model_loaded: bool = Field(..., description="Modèle chargé en mémoire")
    version: str = Field(..., description="Version du service")

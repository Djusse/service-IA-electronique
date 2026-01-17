"""
Schémas Pydantic pour les requêtes API
"""
from pydantic import BaseModel, Field
from typing import Optional


class ParametresMedicaux(BaseModel):
    """Paramètres médicaux d'une patiente enceinte"""
    age_patient: int = Field(..., ge=12, le=60, description="Âge de la patiente en années")
    poids_patient: float = Field(..., gt=0, lt=300, description="Poids en kg")
    temperature: float = Field(..., ge=30.0, le=45.0, description="Température en °C")
    pression_arterielle_systolique: int = Field(..., ge=40, le=300, description="PA systolique en mmHg")
    pression_arterielle_diastolique: int = Field(..., ge=20, le=200, description="PA diastolique en mmHg")
    frequence_foetale: int = Field(..., ge=50, le=220, description="Fréquence cardiaque fœtale en bpm")
    glycemie: float = Field(..., ge=0, le=30, description="Glycémie en mmol/L")
    
    class Config:
        json_schema_extra = {
            "example": {
                "age_patient": 28,
                "poids_patient": 68.5,
                "temperature": 37.1,
                "pression_arterielle_systolique": 118,
                "pression_arterielle_diastolique": 75,
                "frequence_foetale": 145,
                "glycemie": 5.5
            }
        }


class DiagnosticRequest(BaseModel):
    """Requête pour générer un diagnostic"""
    parametres: ParametresMedicaux
    include_explanation: bool = Field(default=True, description="Inclure l'explication SHAP")
    patient_id: Optional[str] = Field(default=None, description="ID du patient pour l'historique")

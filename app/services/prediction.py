"""
Service de prédiction - Orchestre le modèle, l'explainer et les règles cliniques
"""
from typing import Dict, Optional
import logging
from app.models.cnn_model import PregnancyCNNModel
from app.models.explainer import SHAPExplainer
from app.services.clinical_rules import ClinicalRulesEngine
from app.schemas.response import DiagnosticResponse, Explication, ParametreInfluent, Recommandation

logger = logging.getLogger(__name__)


class PredictionService:
    """
    Service principal pour générer des diagnostics IA avec explications
    """
    
    def __init__(self, model_path: str = None, scaler_path: str = None):
        """
        Initialise le service de prédiction
        
        Args:
            model_path: Chemin vers le modèle CNN
            scaler_path: Chemin vers le scaler
        """
        # Charger le modèle CNN
        self.model = PregnancyCNNModel(model_path, scaler_path)
        
        # Initialiser l'explainer SHAP
        self.explainer = None
        if self.model.model is not None:
            try:
                self.explainer = SHAPExplainer(self.model.model)
                logger.info("SHAP Explainer initialisé")
            except Exception as e:
                logger.warning(f"Impossible d'initialiser SHAP: {e}")
        
        # Initialiser le moteur de règles cliniques
        self.rules_engine = ClinicalRulesEngine()
        logger.info("Service de prédiction initialisé")
    
    def predict(
        self,
        parametres: Dict[str, float],
        include_explanation: bool = True
    ) -> DiagnosticResponse:
        """
        Génère un diagnostic complet avec explication
        
        Args:
            parametres: Paramètres médicaux
            include_explanation: Inclure l'explication SHAP
            
        Returns:
            DiagnosticResponse avec prédiction et explications
        """
        # 1. Prédiction du modèle
        predicted_class, confidence, probabilities = self.model.predict(parametres)
        logger.info(f"Prédiction: {predicted_class} (confiance: {confidence:.2%})")
        
        # 2. Validation avec règles cliniques
        is_valid, warnings = self.rules_engine.validate_prediction(
            parametres, predicted_class, confidence
        )
        
        if warnings:
            for warning in warnings:
                logger.warning(warning)
        
        # 3. Génération des recommandations
        recommandations = self.rules_engine.generate_recommendations(
            parametres, predicted_class, confidence
        )
        
        # 4. Explication SHAP (optionnel)
        explication = None
        if include_explanation and self.explainer is not None:
            try:
                # Obtenir l'index de la classe prédite
                predicted_class_idx = self.model.CLASSES.index(predicted_class)
                
                # Générer l'explication
                parametres_influents_raw, base_value = self.explainer.explain_prediction(
                    parametres, predicted_class_idx
                )
                
                # Convertir en objets Pydantic
                parametres_influents = [
                    ParametreInfluent(**param) for param in parametres_influents_raw
                ]
                
                explication = Explication(
                    parametres_influents=parametres_influents,
                    methode="SHAP",
                    base_value=base_value
                )
                logger.info("Explication SHAP générée")
            except Exception as e:
                logger.error(f"Erreur lors de la génération de l'explication: {e}")
        
        # 5. Construire la réponse
        recommandations_obj = [Recommandation(**rec) for rec in recommandations]
        
        response = DiagnosticResponse(
            classe_predite=predicted_class,
            score_confiance=confidence,
            probabilites=probabilities,
            explication=explication,
            recommandations=recommandations_obj
        )
        
        return response
    
    def get_model_info(self) -> Dict:
        """Retourne les informations du modèle"""
        return self.model.get_model_info()
    
    def is_ready(self) -> bool:
        """Vérifie si le service est prêt"""
        return self.model.model is not None

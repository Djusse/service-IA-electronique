"""
Module d'explicabilité utilisant SHAP (SHapley Additive exPlanations)
"""
import numpy as np
import shap
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """
    Explique les prédictions du modèle CNN en utilisant SHAP
    """
    
    FEATURE_NAMES = [
        "age_patient",
        "poids_patient",
        "temperature",
        "pression_arterielle_systolique",
        "pression_arterielle_diastolique",
        "frequence_foetale",
        "glycemie"
    ]
    
    def __init__(self, model, background_data: np.ndarray = None):
        """
        Initialise l'explainer SHAP
        
        Args:
            model: Modèle Keras à expliquer
            background_data: Données de référence pour SHAP (optionnel)
        """
        self.model = model
        self.explainer = None
        
        # Créer des données de fond si non fournies (valeurs moyennes normales)
        if background_data is None:
            # Valeurs moyennes pour une grossesse normale (7 features)
            background_data = np.array([
                [28.0, 68.0, 37.0, 120, 80, 140, 5.0],  # Normal
                [30.0, 70.0, 36.8, 115, 75, 145, 4.8],  # Normal variant
                [25.0, 65.0, 37.2, 118, 78, 142, 5.2],  # Normal variant
            ])
        
        # Reshape pour le modèle CNN
        background_data = background_data.reshape(-1, 7, 1)
        
        try:
            # Utiliser DeepExplainer pour les réseaux de neurones
            self.explainer = shap.DeepExplainer(model, background_data)
            logger.info("SHAP DeepExplainer initialisé avec succès")
        except Exception as e:
            logger.warning(f"Impossible d'utiliser DeepExplainer: {e}")
            logger.info("Utilisation de KernelExplainer comme fallback")
            
            # Fallback: KernelExplainer (plus lent mais fonctionne toujours)
            def model_predict(x):
                return model.predict(x.reshape(-1, 7, 1), verbose=0)
            
            self.explainer = shap.KernelExplainer(
                model_predict,
                background_data.reshape(-1, 7)
            )
    
    def explain_prediction(
        self,
        parametres: Dict[str, float],
        predicted_class_idx: int
    ) -> Tuple[List[Dict], float]:
        """
        Génère l'explication SHAP pour une prédiction
        
        Args:
            parametres: Dictionnaire des paramètres médicaux
            predicted_class_idx: Index de la classe prédite
            
        Returns:
            Tuple (liste des paramètres influents, base_value)
        """
        if self.explainer is None:
            logger.warning("Explainer non initialisé")
            return [], 0.0
        
        # Préparer l'entrée
        features = np.array([
            parametres["age_patient"],
            parametres["poids_patient"],
            parametres["temperature"],
            parametres["pression_arterielle_systolique"],
            parametres["pression_arterielle_diastolique"],
            parametres["frequence_foetale"],
            parametres.get("glycemie", 5.0)
        ])
        
        try:
            # Calculer les SHAP values
            if isinstance(self.explainer, shap.DeepExplainer):
                features_reshaped = features.reshape(1, 7, 1)
                shap_values = self.explainer.shap_values(features_reshaped)
                
                # shap_values est une liste (une par classe)
                # On prend les valeurs pour la classe prédite
                shap_vals_for_class = shap_values[predicted_class_idx][0].flatten()
                base_value = self.explainer.expected_value[predicted_class_idx]
            else:
                # KernelExplainer
                features_reshaped = features.reshape(1, -1)
                shap_values = self.explainer.shap_values(features_reshaped)
                shap_vals_for_class = shap_values[predicted_class_idx][0]
                base_value = self.explainer.expected_value[predicted_class_idx]
            
            # Créer la liste des paramètres influents
            parametres_influents = []
            
            for i, (feature_name, shap_val) in enumerate(zip(self.FEATURE_NAMES, shap_vals_for_class)):
                parametres_influents.append({
                    "nom": feature_name,
                    "valeur": float(features[i]),
                    "shap_value": float(shap_val),
                    "impact": "positif" if shap_val > 0 else "negatif"
                })
            
            # Trier par importance absolue (décroissant)
            parametres_influents.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
            
            logger.info(f"Explication SHAP générée: {len(parametres_influents)} features")
            return parametres_influents, float(base_value)
            
        except Exception as e:
            logger.error(f"Erreur lors du calcul SHAP: {e}")
            # Retourner une explication par défaut basée sur les valeurs
            return self._fallback_explanation(parametres), 0.5
    
    def _fallback_explanation(self, parametres: Dict[str, float]) -> List[Dict]:
        """
        Explication de secours basée sur des règles simples
        
        Args:
            parametres: Dictionnaire des paramètres
            
        Returns:
            Liste des paramètres avec importance estimée
        """
        logger.warning("Utilisation de l'explication de secours")
        
        # Valeurs normales de référence
        normal_ranges = {
            "age_patient": (18, 40),
            "poids_patient": (50, 90),
            "temperature": (36.5, 37.5),
            "pression_arterielle_systolique": (90, 140),
            "pression_arterielle_diastolique": (60, 90),
            "frequence_foetale": (110, 160),
            "glycemie": (4.0, 6.5)
        }
        
        parametres_influents = []
        
        for feature_name in self.FEATURE_NAMES:
            valeur = parametres[feature_name]
            min_normal, max_normal = normal_ranges[feature_name]
            
            # Calculer la déviation par rapport à la normale
            if valeur < min_normal:
                deviation = (min_normal - valeur) / min_normal
                impact = "negatif"
            elif valeur > max_normal:
                deviation = (valeur - max_normal) / max_normal
                impact = "negatif"
            else:
                deviation = 0
                impact = "positif"
            
            parametres_influents.append({
                "nom": feature_name,
                "valeur": float(valeur),
                "shap_value": float(deviation),
                "impact": impact
            })
        
        parametres_influents.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        return parametres_influents

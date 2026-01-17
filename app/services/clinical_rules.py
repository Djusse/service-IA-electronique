"""
Base de connaissances médicales - Règles cliniques
"""
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


class ClinicalRulesEngine:
    """
    Moteur de règles cliniques pour valider et enrichir les prédictions IA
    """
    
    # Plages normales de référence
    NORMAL_RANGES = {
        "age_patient": (18, 35),
        "poids_patient": (50, 90),
        "temperature": (36.5, 37.5),
        "pression_arterielle_systolique": (90, 140),
        "pression_arterielle_diastolique": (60, 90),
        "pression_arterielle_diastolique": (60, 90),
        "frequence_foetale": (110, 160),
        "glycemie": (4.0, 7.0)  # mmol/L
    }
    
    def __init__(self):
        """Initialise le moteur de règles"""
        self.rules = self._load_clinical_rules()
    
    def _load_clinical_rules(self) -> Dict:
        """
        Charge les règles cliniques codées
        
        Returns:
            Dictionnaire des règles par condition
        """
        return {
            "pre_eclampsie": {
                "conditions": [
                    lambda p: p["pression_arterielle_systolique"] >= 140,
                    lambda p: p["pression_arterielle_diastolique"] >= 90,
                    lambda p: p["age_patient"] > 35,  # Risque accru après 35 ans
                ],
                "description": "Hypertension artérielle (PA ≥ 140/90 mmHg) ou âge maternel > 35 ans"
            },
            "diabete_gestationnel": {
                "conditions": [
                    lambda p: p.get("glycemie", 0) > 7.0,  # Glycémie élevée > 7.0 mmol/L
                    lambda p: p["poids_patient"] > 90,
                    lambda p: p["age_patient"] > 35,
                ],
                "description": "Hyperglycémie (> 7.0 mmol/L) ou combinaison surpoids/âge"
            },
            "infection": {
                "conditions": [
                    lambda p: p["temperature"] >= 38.0,
                ],
                "description": "Fièvre (température ≥ 38°C)"
            },
            "souffrance_foetale": {
                "conditions": [
                    lambda p: p["frequence_foetale"] < 110,
                    lambda p: p["frequence_foetale"] > 160,
                    lambda p: p["age_patient"] > 40,  # Risque accru après 40 ans
                ],
                "description": "Fréquence cardiaque fœtale anormale ou âge maternel > 40 ans"
            },
            "travail_premature": {
                "conditions": [
                    # Combinaison de facteurs
                    lambda p: p["pression_arterielle_systolique"] < 90,
                    lambda p: p["age_patient"] < 18,  # Risque accru chez les adolescentes
                    lambda p: p["age_patient"] > 40,  # Risque accru après 40 ans
                ],
                "description": "Hypotension ou âge maternel < 18 ans ou > 40 ans"
            }
        }
    
    def validate_prediction(
        self,
        parametres: Dict[str, float],
        predicted_class: str,
        confidence: float
    ) -> Tuple[bool, List[str]]:
        """
        Valide la prédiction IA avec les règles cliniques
        
        Args:
            parametres: Paramètres médicaux
            predicted_class: Classe prédite par l'IA
            confidence: Score de confiance
            
        Returns:
            Tuple (is_valid, warnings)
        """
        warnings = []
        
        # Vérifier si les règles cliniques supportent la prédiction
        if predicted_class in self.rules:
            rule = self.rules[predicted_class]
            matches = sum(1 for cond in rule["conditions"] if cond(parametres))
            
            if matches == 0 and confidence > 0.7:
                warnings.append(
                    f"⚠️ Prédiction '{predicted_class}' avec confiance élevée "
                    f"mais aucune règle clinique ne correspond"
                )
        
        # Vérifier les contradictions
        for condition_name, rule in self.rules.items():
            if condition_name != predicted_class:
                matches = sum(1 for cond in rule["conditions"] if cond(parametres))
                if matches >= len(rule["conditions"]):
                    warnings.append(
                        f"⚠️ Les paramètres correspondent aussi à: {condition_name} "
                        f"({rule['description']})"
                    )
        
        is_valid = len(warnings) == 0 or confidence > 0.8
        return is_valid, warnings
    
    def generate_recommendations(
        self,
        parametres: Dict[str, float],
        predicted_class: str,
        confidence: float
    ) -> List[Dict]:
        """
        Génère des recommandations cliniques basées sur la prédiction
        
        Args:
            parametres: Paramètres médicaux
            predicted_class: Classe prédite
            confidence: Score de confiance
            
        Returns:
            Liste de recommandations
        """
        recommendations = []
        
        # Recommandations spécifiques par classe
        class_recommendations = {
            "normal": [
                {
                    "categorie": "Suivi",
                    "description": "Continuer le suivi prénatal régulier",
                    "priorite": "moyenne"
                },
                {
                    "categorie": "Hygiène de vie",
                    "description": "Maintenir une alimentation équilibrée et une activité physique adaptée",
                    "priorite": "basse"
                }
            ],
            "pre_eclampsie": [
                {
                    "categorie": "Urgence",
                    "description": "Surveillance rapprochée de la pression artérielle",
                    "priorite": "haute"
                },
                {
                    "categorie": "Examens",
                    "description": "Bilan rénal et hépatique recommandé",
                    "priorite": "haute"
                },
                {
                    "categorie": "Traitement",
                    "description": "Envisager un traitement antihypertenseur",
                    "priorite": "haute"
                }
            ],
            "diabete_gestationnel": [
                {
                    "categorie": "Examens",
                    "description": "Test de glycémie à jeun et HGPO recommandés",
                    "priorite": "haute"
                },
                {
                    "categorie": "Nutrition",
                    "description": "Consultation diététique pour régime adapté",
                    "priorite": "haute"
                },
                {
                    "categorie": "Suivi",
                    "description": "Surveillance glycémique régulière",
                    "priorite": "moyenne"
                }
            ],
            "infection": [
                {
                    "categorie": "Urgence",
                    "description": "Consultation médicale immédiate recommandée",
                    "priorite": "haute"
                },
                {
                    "categorie": "Examens",
                    "description": "Bilan infectieux complet (NFS, CRP, ECBU)",
                    "priorite": "haute"
                },
                {
                    "categorie": "Traitement",
                    "description": "Antibiothérapie si infection confirmée",
                    "priorite": "haute"
                }
            ],
            "souffrance_foetale": [
                {
                    "categorie": "Urgence",
                    "description": "Monitoring fœtal continu requis",
                    "priorite": "haute"
                },
                {
                    "categorie": "Examens",
                    "description": "Échographie Doppler et cardiotocographie",
                    "priorite": "haute"
                },
                {
                    "categorie": "Hospitalisation",
                    "description": "Envisager une hospitalisation pour surveillance",
                    "priorite": "haute"
                }
            ],
            "travail_premature": [
                {
                    "categorie": "Urgence",
                    "description": "Évaluation obstétricale immédiate",
                    "priorite": "haute"
                },
                {
                    "categorie": "Traitement",
                    "description": "Tocolyse et corticothérapie si nécessaire",
                    "priorite": "haute"
                },
                {
                    "categorie": "Hospitalisation",
                    "description": "Hospitalisation recommandée",
                    "priorite": "haute"
                }
            ]
        }
        
        # Ajouter les recommandations de base
        if predicted_class in class_recommendations:
            recommendations.extend(class_recommendations[predicted_class])
        
        # Ajouter des recommandations basées sur les paramètres anormaux
        if parametres["temperature"] >= 38.0:
            recommendations.append({
                "categorie": "Symptôme",
                "description": f"Fièvre détectée ({parametres['temperature']}°C) - Antipyrétiques si nécessaire",
                "priorite": "haute"
            })
        
        if parametres["pression_arterielle_systolique"] >= 160 or parametres["pression_arterielle_diastolique"] >= 110:
            recommendations.append({
                "categorie": "Urgence",
                "description": "Hypertension sévère - Prise en charge urgente requise",
                "priorite": "haute"
            })
        
        # Recommandations basées sur la glycémie
        glycemie = parametres.get("glycemie", 5.0)
        if glycemie > 7.0:
            recommendations.append({
                "categorie": "Urgence",
                "description": f"Hyperglycémie détectée ({glycemie} mmol/L) - Consultation diabétologue requise",
                "priorite": "haute"
            })
            recommendations.append({
                "categorie": "Nutrition",
                "description": "Régime pauvre en sucres immédiat en attendant consultation",
                "priorite": "haute"
            })
        elif glycemie < 3.5:
            recommendations.append({
                "categorie": "Urgence",
                "description": f"Hypoglycémie détectée ({glycemie} mmol/L) - Resucrage immédiat nécessaire",
                "priorite": "haute"
            })
        

        
        # Recommandations basées sur l'âge maternel
        age = parametres.get("age_patient", 25)
        if age < 18:
            recommendations.append({
                "categorie": "Suivi spécialisé",
                "description": f"Grossesse adolescente ({age} ans) - Suivi obstétrical renforcé recommandé",
                "priorite": "haute"
            })
            recommendations.append({
                "categorie": "Accompagnement",
                "description": "Soutien psychologique et social recommandé pour grossesse précoce",
                "priorite": "moyenne"
            })
        elif age > 40:
            recommendations.append({
                "categorie": "Suivi spécialisé",
                "description": f"Grossesse tardive ({age} ans) - Surveillance prénatale renforcée obligatoire",
                "priorite": "haute"
            })
            recommendations.append({
                "categorie": "Examens",
                "description": "Dépistage prénatal approfondi recommandé (amniocentèse, échographies supplémentaires)",
                "priorite": "haute"
            })
        elif age > 35:
            recommendations.append({
                "categorie": "Suivi",
                "description": f"Âge maternel avancé ({age} ans) - Surveillance accrue du diabète gestationnel et de la pré-éclampsie",
                "priorite": "moyenne"
            })
        
        # Ajouter un avertissement si confiance faible
        if confidence < 0.7:
            recommendations.append({
                "categorie": "Validation",
                "description": f"Confiance du modèle modérée ({confidence:.0%}) - Validation médicale essentielle",
                "priorite": "haute"
            })
        
        return recommendations
    
    def check_parameter_anomalies(self, parametres: Dict[str, float]) -> List[str]:
        """
        Vérifie les anomalies dans les paramètres
        
        Args:
            parametres: Paramètres médicaux
            
        Returns:
            Liste des anomalies détectées
        """
        anomalies = []
        
        for param_name, (min_val, max_val) in self.NORMAL_RANGES.items():
            value = parametres[param_name]
            
            if value < min_val:
                anomalies.append(
                    f"{param_name}: {value} (en dessous de la normale: {min_val}-{max_val})"
                )
            elif value > max_val:
                anomalies.append(
                    f"{param_name}: {value} (au-dessus de la normale: {min_val}-{max_val})"
                )
        
        return anomalies

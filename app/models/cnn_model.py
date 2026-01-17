"""
Modèle CNN 1D pour la classification des états de grossesse
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pickle
import os
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)


class PregnancyCNNModel:
    """
    Modèle CNN 1D pour classifier l'état de la grossesse
    
    Classes:
        0: normal
        1: pré-éclampsie
        2: diabète gestationnel
        3: infection
        4: souffrance fœtale
        5: travail prématuré
    """
    
    CLASSES = [
        "normal",
        "pre_eclampsie",
        "diabete_gestationnel",
        "infection",
        "souffrance_foetale",
        "travail_premature"
    ]
    
    FEATURE_NAMES = [
        "age_patient",
        "poids_patient",
        "temperature",
        "pression_arterielle_systolique",
        "pression_arterielle_diastolique",
        "frequence_foetale",
        "glycemie"
    ]
    
    def __init__(self, model_path: str = None, scaler_path: str = None):
        """
        Initialise le modèle CNN
        
        Args:
            model_path: Chemin vers le modèle .h5 sauvegardé
            scaler_path: Chemin vers le scaler .pkl
        """
        self.model = None
        self.scaler = None
        self.model_path = model_path
        self.scaler_path = scaler_path
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path, scaler_path)
        else:
            logger.warning("Aucun modèle trouvé, création d'un nouveau modèle")
            self.build_model()
    
    def build_model(self, input_shape: Tuple[int, int] = (7, 1)) -> None:
        """
        Construit l'architecture du CNN 1D
        
        Args:
            input_shape: Forme de l'entrée (nombre_features, 1)
        """
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=input_shape),
            
            # Conv1D layers
            layers.Conv1D(filters=32, kernel_size=2, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            
            layers.Conv1D(filters=64, kernel_size=2, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            
            # Global pooling
            layers.GlobalAveragePooling1D(),
            
            # Dense layers
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.2),
            
            # Output layer (6 classes)
            layers.Dense(len(self.CLASSES), activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        logger.info("Modèle CNN construit avec succès")
    
    def preprocess_input(self, parametres: Dict[str, float]) -> np.ndarray:
        """
        Prétraite les paramètres d'entrée
        
        Args:
            parametres: Dictionnaire des paramètres médicaux
            
        Returns:
            Array numpy normalisé et reshape
        """
        # Extraire les features dans le bon ordre
        features = np.array([
            parametres["age_patient"],
            parametres["poids_patient"],
            parametres["temperature"],
            parametres["pression_arterielle_systolique"],
            parametres["pression_arterielle_diastolique"],
            parametres["frequence_foetale"],
            parametres.get("glycemie", 5.0)  # Valeur par défaut si absente (5.0 mmol/L = normal)
        ]).reshape(1, -1)
        
        # Normaliser si scaler disponible
        if self.scaler is not None:
            features = self.scaler.transform(features)
        
        # Reshape pour CNN 1D: (batch, timesteps, features)
        features = features.reshape(1, 7, 1)
        
        return features
    
    def predict(self, parametres: Dict[str, float]) -> Tuple[str, float, Dict[str, float]]:
        """
        Prédit la classe et retourne les probabilités
        
        Args:
            parametres: Dictionnaire des paramètres médicaux
            
        Returns:
            Tuple (classe_predite, score_confiance, probabilites_dict)
        """
        if self.model is None:
            raise ValueError("Modèle non chargé")
        
        # Prétraiter
        X = self.preprocess_input(parametres)
        
        # Prédire
        predictions = self.model.predict(X, verbose=0)[0]
        
        # Classe avec la plus haute probabilité
        predicted_class_idx = np.argmax(predictions)
        predicted_class = self.CLASSES[predicted_class_idx]
        confidence_score = float(predictions[predicted_class_idx])
        
        # Toutes les probabilités
        probabilities = {
            class_name: float(prob)
            for class_name, prob in zip(self.CLASSES, predictions)
        }
        
        return predicted_class, confidence_score, probabilities
    
    def save_model(self, model_path: str, scaler_path: str = None) -> None:
        """
        Sauvegarde le modèle et le scaler
        
        Args:
            model_path: Chemin pour sauvegarder le modèle .h5
            scaler_path: Chemin pour sauvegarder le scaler .pkl
        """
        if self.model is not None:
            self.model.save(model_path)
            logger.info(f"Modèle sauvegardé: {model_path}")
        
        if self.scaler is not None and scaler_path:
            with open(scaler_path, 'wb') as f:
                pickle.dump(self.scaler, f)
            logger.info(f"Scaler sauvegardé: {scaler_path}")
    
    def load_model(self, model_path: str, scaler_path: str = None) -> None:
        """
        Charge le modèle et le scaler depuis les fichiers
        
        Args:
            model_path: Chemin du modèle .h5
            scaler_path: Chemin du scaler .pkl
        """
        try:
            self.model = keras.models.load_model(model_path)
            logger.info(f"Modèle chargé: {model_path}")
            
            if scaler_path and os.path.exists(scaler_path):
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
                logger.info(f"Scaler chargé: {scaler_path}")
        except Exception as e:
            logger.error(f"Erreur lors du chargement du modèle: {e}")
            raise
    
    def get_model_info(self) -> Dict:
        """Retourne les informations du modèle"""
        if self.model is None:
            return {"status": "not_loaded"}
        
        return {
            "status": "loaded",
            "classes": self.CLASSES,
            "num_classes": len(self.CLASSES),
            "features": self.FEATURE_NAMES,
            "num_features": len(self.FEATURE_NAMES),
            "model_params": self.model.count_params() if self.model else 0
        }

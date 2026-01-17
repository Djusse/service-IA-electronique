"""
Script d'entraînement du modèle CNN pour le diagnostic de grossesse
Utilise le dataset synthétique ou un dataset CSV externe
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow import keras
import pickle
import os
import logging

from app.models.cnn_model import PregnancyCNNModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_data_from_csv(csv_path: str) -> tuple:
    """
    Charge les données depuis un fichier CSV
    
    Args:
        csv_path: Chemin vers le fichier CSV
        
    Returns:
        Tuple (X, y) - features et labels
    """
    logger.info(f"Chargement des données depuis {csv_path}...")
    
    df = pd.read_csv(csv_path)
    logger.info(f"Dataset chargé: {len(df)} échantillons")
    
    # Features (ordre important - doit correspondre à FEATURE_NAMES dans cnn_model.py)
    feature_columns = [
        'age_patient',
        'poids_patient',
        'temperature',
        'pression_arterielle_systolique',
        'pression_arterielle_diastolique',
        'frequence_foetale',
        'glycemie'
    ]
    
    X = df[feature_columns].values
    
    # Labels
    label_mapping = {
        'normal': 0,
        'pre_eclampsie': 1,
        'diabete_gestationnel': 2,
        'infection': 3,
        'souffrance_foetale': 4,
        'travail_premature': 5
    }
    
    y = df['classe'].map(label_mapping).values
    
    logger.info(f"Features: {X.shape}, Labels: {y.shape}")
    logger.info(f"Distribution des classes:")
    for classe, idx in label_mapping.items():
        count = np.sum(y == idx)
        logger.info(f"  {classe}: {count} ({count/len(y)*100:.1f}%)")
    
    return X, y


def generate_synthetic_data(n_samples: int = 3000) -> tuple:
    """
    Génère des données synthétiques pour l'entraînement avec âge maternel
    
    Args:
        n_samples: Nombre d'échantillons à générer
        
    Returns:
        Tuple (X, y) - features et labels
    """
    logger.info(f"Génération de {n_samples} échantillons synthétiques...")
    
    data = []
    labels = []
    
    # Nombre d'échantillons par classe (équilibré)
    samples_per_class = n_samples // 6
    
    # Classe 0: Normal
    for _ in range(samples_per_class):
        data.append([
            np.random.randint(22, 34),    # âge: 22-34 ans (optimal)
            np.random.normal(68, 8),      # poids: 60-76 kg
            np.random.normal(37.0, 0.3),  # température: 36.7-37.3°C
            np.random.normal(115, 10),    # PA systolique: 105-125
            np.random.normal(75, 8),      # PA diastolique: 67-83
            np.random.normal(140, 10),    # fréquence fœtale: 130-150
            np.random.normal(5.0, 0.8)    # glycémie normale (4.2-5.8)
        ])
        labels.append(0)
    
    # Classe 1: Pré-éclampsie (hypertension + âge à risque)
    for _ in range(samples_per_class):
        # Âge à risque: adolescente ou > 35 ans
        age = np.random.choice([
            np.random.randint(16, 20),
            np.random.randint(35, 45)
        ])
        data.append([
            age,
            np.random.normal(75, 10),     # poids légèrement élevé
            np.random.normal(37.1, 0.3),  # température normale
            np.random.normal(155, 15),    # PA systolique élevée: 140-170
            np.random.normal(100, 10),    # PA diastolique élevée: 90-110
            np.random.normal(145, 12),    # fréquence fœtale normale/élevée
            np.random.normal(5.2, 1.0)    # glycémie normale/haute
        ])
        labels.append(1)
    
    # Classe 2: Diabète gestationnel (surpoids + âge > 30 + GLYCÉMIE ÉLEVÉE)
    for _ in range(samples_per_class):
        data.append([
            np.random.randint(30, 45),    # âge > 30 ans facteur de risque
            np.random.normal(90, 12),     # poids élevé: 78-102 kg
            np.random.normal(37.0, 0.3),  # température normale
            np.random.normal(125, 12),    # PA légèrement élevée
            np.random.normal(82, 10),     # PA diastolique normale/élevée
            np.random.normal(142, 10),    # fréquence fœtale normale
            np.random.normal(9.5, 2.0)    # GLYCÉMIE ÉLEVÉE (> 7.5)
        ])
        labels.append(2)
    
    # Classe 3: Infection (fièvre)
    for _ in range(samples_per_class):
        data.append([
            np.random.randint(18, 40),    # âge variable
            np.random.normal(67, 8),      # poids normal
            np.random.normal(38.5, 0.5),  # température élevée: 38-39°C
            np.random.normal(118, 12),    # PA normale/légèrement élevée
            np.random.normal(78, 10),     # PA diastolique normale
            np.random.normal(165, 15),    # fréquence fœtale élevée (réaction)
            np.random.normal(5.5, 1.2)    # glycémie parfois perturbée infection
        ])
        labels.append(3)
    
    # Classe 4: Souffrance fœtale (fréquence anormale + parfois âge extrême)
    for _ in range(samples_per_class):
        # 50% bradycardie, 50% tachycardie
        if np.random.random() < 0.5:
            freq = np.random.normal(95, 10)   # bradycardie: 85-105
        else:
            freq = np.random.normal(180, 10)  # tachycardie: 170-190
        
        # Âge parfois à risque
        age = np.random.choice([
            np.random.randint(20, 35),
            np.random.randint(38, 48)
        ], p=[0.6, 0.4])
        
        data.append([
            age,
            np.random.normal(68, 8),      # poids normal
            np.random.normal(37.0, 0.3),  # température normale
            np.random.normal(115, 12),    # PA normale
            np.random.normal(75, 10),     # PA diastolique normale
            freq,                         # fréquence fœtale anormale
            np.random.normal(5.0, 1.0)    # glycémie normale
        ])
        labels.append(4)
    
    # Classe 5: Travail prématuré (âge extrême + hypotension)
    for _ in range(samples_per_class):
        # Âge à risque: très jeune ou très âgée
        age = np.random.choice([
            np.random.randint(14, 19),
            np.random.randint(40, 48)
        ])
        data.append([
            age,
            np.random.normal(60, 8),      # poids normal/faible
            np.random.normal(37.3, 0.4),  # température légèrement élevée
            np.random.normal(92, 10),     # PA systolique basse: 82-102
            np.random.normal(60, 8),      # PA diastolique basse: 52-68
            np.random.normal(160, 15),    # fréquence fœtale élevée
            np.random.normal(5.0, 1.0)    # glycémie normale
        ])
        labels.append(5)
    
    X = np.array(data)
    y = np.array(labels)
    
    # Mélanger les données
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]
    
    logger.info(f"Données générées: {X.shape}, Labels: {y.shape}")
    return X, y


def train_model(data_source: str = "csv", save_path: str = "trained_models"):
    """
    Entraîne le modèle CNN
    
    Args:
        data_source: "csv" pour utiliser le dataset CSV, "synthetic" pour générer
        save_path: Répertoire pour sauvegarder le modèle
    """
    # Créer le répertoire si nécessaire
    os.makedirs(save_path, exist_ok=True)
    
    # Charger ou générer les données
    if data_source == "csv":
        csv_path = "data/final_real_dataset.csv"
        if os.path.exists(csv_path):
            X, y = load_data_from_csv(csv_path)
        else:
            logger.warning(f"Fichier {csv_path} non trouvé, génération de données synthétiques...")
            X, y = generate_synthetic_data(n_samples=3000)
    else:
        X, y = generate_synthetic_data(n_samples=3000)
    
    # Split train/validation/test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    logger.info(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    
    # Normalisation
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Reshape pour CNN 1D: (samples, timesteps, features) - 6 features maintenant
    n_features = X_train.shape[1]
    X_train_cnn = X_train_scaled.reshape(-1, n_features, 1)
    X_val_cnn = X_val_scaled.reshape(-1, n_features, 1)
    X_test_cnn = X_test_scaled.reshape(-1, n_features, 1)
    
    # One-hot encoding des labels
    y_train_cat = keras.utils.to_categorical(y_train, num_classes=6)
    y_val_cat = keras.utils.to_categorical(y_val, num_classes=6)
    y_test_cat = keras.utils.to_categorical(y_test, num_classes=6)
    
    # Créer et construire le modèle
    model_wrapper = PregnancyCNNModel()
    model_wrapper.build_model(input_shape=(n_features, 1))
    model_wrapper.scaler = scaler
    
    logger.info(f"Architecture du modèle: input_shape=({n_features}, 1)")
    logger.info("Début de l'entraînement...")
    
    # Callbacks
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True
    )
    
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6
    )
    
    # Entraînement
    history = model_wrapper.model.fit(
        X_train_cnn, y_train_cat,
        validation_data=(X_val_cnn, y_val_cat),
        epochs=100,
        batch_size=32,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    # Évaluation sur le test set
    test_loss, test_accuracy = model_wrapper.model.evaluate(X_test_cnn, y_test_cat, verbose=0)
    logger.info(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")
    
    # Sauvegarder le modèle et le scaler
    model_path = os.path.join(save_path, "cnn_pregnancy_model.h5")
    scaler_path = os.path.join(save_path, "scaler.pkl")
    
    model_wrapper.save_model(model_path, scaler_path)
    logger.info(f"✅ Modèle sauvegardé: {model_path}")
    logger.info(f"✅ Scaler sauvegardé: {scaler_path}")
    
    # Afficher quelques prédictions de test
    logger.info("\n=== Exemples de prédictions ===")
    for i in range(min(10, len(X_test))):
        test_params = {
            "age_patient": int(X_test[i, 0]),
            "poids_patient": float(X_test[i, 1]),
            "temperature": float(X_test[i, 2]),
            "pression_arterielle_systolique": int(X_test[i, 3]),
            "pression_arterielle_diastolique": int(X_test[i, 4]),
            "frequence_foetale": int(X_test[i, 5]),
            "glycemie": float(X_test[i, 6])
        }
        
        predicted_class, confidence, _ = model_wrapper.predict(test_params)
        true_class = PregnancyCNNModel.CLASSES[y_test[i]]
        
        status = "✅" if predicted_class == true_class else "❌"
        logger.info(f"{status} Âge:{test_params['age_patient']:2d} | Vrai: {true_class:20s} | Prédit: {predicted_class:20s} | Confiance: {confidence:.2%}")
    
    return history, test_accuracy


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Entraînement du modèle CNN")
    parser.add_argument("--source", choices=["csv", "synthetic"], default="csv",
                        help="Source des données: 'csv' ou 'synthetic'")
    args = parser.parse_args()
    
    logger.info("🚀 Démarrage de l'entraînement du modèle CNN...")
    logger.info(f"📊 Source des données: {args.source}")
    
    history, accuracy = train_model(data_source=args.source)
    logger.info(f"✅ Entraînement terminé! Précision finale: {accuracy:.2%}")

"""
Script pour générer un dataset synthétique réaliste pour l'entraînement
Basé sur les plages physiologiques médicales pour la grossesse
"""
import pandas as pd
import numpy as np
from typing import Tuple
import os

# Seed pour reproductibilité
np.random.seed(42)

def generate_normal_case() -> dict:
    """Génère un cas de grossesse normale"""
    return {
        'age_patient': np.random.randint(20, 35),
        'poids_patient': np.random.uniform(55, 80),
        'temperature': np.random.uniform(36.5, 37.2),
        'pression_arterielle_systolique': np.random.randint(100, 130),
        'pression_arterielle_diastolique': np.random.randint(60, 80),
        'frequence_foetale': np.random.randint(120, 155),
        'classe': 'normal'
    }

def generate_pre_eclampsia_case() -> dict:
    """Génère un cas de pré-éclampsie"""
    age = np.random.choice([
        np.random.randint(16, 20),  # Adolescente
        np.random.randint(35, 45)   # Âge avancé
    ])
    return {
        'age_patient': age,
        'poids_patient': np.random.uniform(70, 100),
        'temperature': np.random.uniform(36.8, 37.5),
        'pression_arterielle_systolique': np.random.randint(140, 180),
        'pression_arterielle_diastolique': np.random.randint(90, 115),
        'frequence_foetale': np.random.randint(130, 165),
        'classe': 'pre_eclampsie'
    }

def generate_gestational_diabetes_case() -> dict:
    """Génère un cas de diabète gestationnel"""
    return {
        'age_patient': np.random.randint(30, 45),
        'poids_patient': np.random.uniform(85, 120),
        'temperature': np.random.uniform(36.5, 37.3),
        'pression_arterielle_systolique': np.random.randint(110, 145),
        'pression_arterielle_diastolique': np.random.randint(70, 90),
        'frequence_foetale': np.random.randint(125, 160),
        'classe': 'diabete_gestationnel'
    }

def generate_infection_case() -> dict:
    """Génère un cas d'infection"""
    return {
        'age_patient': np.random.randint(18, 40),
        'poids_patient': np.random.uniform(50, 85),
        'temperature': np.random.uniform(38.0, 40.0),  # Fièvre
        'pression_arterielle_systolique': np.random.randint(90, 130),
        'pression_arterielle_diastolique': np.random.randint(55, 85),
        'frequence_foetale': np.random.randint(160, 190),  # Tachycardie
        'classe': 'infection'
    }

def generate_fetal_distress_case() -> dict:
    """Génère un cas de souffrance fœtale"""
    # Fréquence fœtale anormale (bradycardie ou tachycardie)
    freq = np.random.choice([
        np.random.randint(70, 110),   # Bradycardie
        np.random.randint(165, 200)   # Tachycardie
    ])
    return {
        'age_patient': np.random.randint(18, 42),
        'poids_patient': np.random.uniform(55, 90),
        'temperature': np.random.uniform(36.5, 37.8),
        'pression_arterielle_systolique': np.random.randint(100, 150),
        'pression_arterielle_diastolique': np.random.randint(60, 95),
        'frequence_foetale': freq,
        'classe': 'souffrance_foetale'
    }

def generate_preterm_labor_case() -> dict:
    """Génère un cas de travail prématuré"""
    age = np.random.choice([
        np.random.randint(14, 18),   # Adolescente
        np.random.randint(40, 48)    # Âge très avancé
    ])
    return {
        'age_patient': age,
        'poids_patient': np.random.uniform(45, 70),
        'temperature': np.random.uniform(36.8, 38.5),
        'pression_arterielle_systolique': np.random.randint(85, 120),
        'pression_arterielle_diastolique': np.random.randint(50, 75),
        'frequence_foetale': np.random.randint(140, 175),
        'classe': 'travail_premature'
    }

def generate_dataset(n_samples: int = 3000) -> pd.DataFrame:
    """
    Génère un dataset complet équilibré
    
    Args:
        n_samples: Nombre total d'échantillons
    
    Returns:
        DataFrame avec tous les cas
    """
    generators = [
        (generate_normal_case, 0.30),          # 30% normal
        (generate_pre_eclampsia_case, 0.18),   # 18% pré-éclampsie
        (generate_gestational_diabetes_case, 0.15),  # 15% diabète
        (generate_infection_case, 0.12),       # 12% infection
        (generate_fetal_distress_case, 0.13),  # 13% souffrance fœtale
        (generate_preterm_labor_case, 0.12),   # 12% travail prématuré
    ]
    
    data = []
    
    for generator, proportion in generators:
        n = int(n_samples * proportion)
        for _ in range(n):
            case = generator()
            # Ajouter du bruit réaliste
            case['poids_patient'] = round(case['poids_patient'], 1)
            case['temperature'] = round(case['temperature'], 1)
            data.append(case)
    
    # Mélanger les données
    df = pd.DataFrame(data)
    df = df.sample(frac=1).reset_index(drop=True)
    
    return df

def add_noise_variations(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute des variations réalistes pour complexifier les données"""
    df_noisy = df.copy()
    
    # Ajouter du bruit gaussien léger
    noise_cols = ['poids_patient', 'temperature', 'pression_arterielle_systolique', 
                  'pression_arterielle_diastolique', 'frequence_foetale']
    
    for col in noise_cols:
        if col in ['poids_patient']:
            noise = np.random.normal(0, 2, len(df))
        elif col == 'temperature':
            noise = np.random.normal(0, 0.15, len(df))
        elif 'pression' in col:
            noise = np.random.normal(0, 3, len(df))
        else:
            noise = np.random.normal(0, 5, len(df))
        
        df_noisy[col] = df_noisy[col] + noise
    
    # Assurer les limites physiologiques
    df_noisy['age_patient'] = df_noisy['age_patient'].clip(12, 55)
    df_noisy['poids_patient'] = df_noisy['poids_patient'].clip(40, 150).round(1)
    df_noisy['temperature'] = df_noisy['temperature'].clip(35.0, 41.0).round(1)
    df_noisy['pression_arterielle_systolique'] = df_noisy['pression_arterielle_systolique'].clip(70, 200).astype(int)
    df_noisy['pression_arterielle_diastolique'] = df_noisy['pression_arterielle_diastolique'].clip(40, 130).astype(int)
    df_noisy['frequence_foetale'] = df_noisy['frequence_foetale'].clip(60, 210).astype(int)
    
    return df_noisy


if __name__ == "__main__":
    print("🏥 Génération du dataset synthétique pour le diagnostic de grossesse")
    print("=" * 60)
    
    # Créer le dossier data s'il n'existe pas
    os.makedirs("data", exist_ok=True)
    
    # Générer le dataset
    print("\n📊 Génération de 3000 échantillons...")
    df = generate_dataset(3000)
    
    # Ajouter du bruit pour plus de réalisme
    print("🔧 Ajout de variations réalistes...")
    df = add_noise_variations(df)
    
    # Statistiques
    print("\n📈 Distribution des classes:")
    print(df['classe'].value_counts())
    
    print("\n📊 Statistiques descriptives:")
    print(df.describe())
    
    # Sauvegarder
    output_path = "data/maternal_health_synthetic.csv"
    df.to_csv(output_path, index=False)
    print(f"\n✅ Dataset sauvegardé: {output_path}")
    print(f"   - {len(df)} échantillons")
    print(f"   - {len(df.columns)} colonnes")
    
    # Créer aussi un petit dataset de test
    df_test = generate_dataset(500)
    df_test = add_noise_variations(df_test)
    test_path = "data/maternal_health_test.csv"
    df_test.to_csv(test_path, index=False)
    print(f"✅ Dataset de test sauvegardé: {test_path}")

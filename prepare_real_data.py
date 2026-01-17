
import pandas as pd
import numpy as np
import logging
import os

# Configuration du logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Chemins des fichiers (adaptés à la structure du projet)
BASE_DIR = "../" # Remonte à la racine electronique/
MATERNAL_DATA_PATH = os.path.join(BASE_DIR, "Maternal Health Risk Data Set.csv")
FETAL_DATA_PATH = os.path.join(BASE_DIR, "fetal_health.csv")
OUTPUT_PATH = "data/final_real_dataset.csv"

def load_and_clean_maternal_data():
    """Charge et nettoie le dataset maternel"""
    logger.info("Chargement du dataset Maternel...")
    try:
        df = pd.read_csv(MATERNAL_DATA_PATH)
    except FileNotFoundError:
        logger.error(f"Fichier non trouvé: {MATERNAL_DATA_PATH}")
        return None

    # Renommage des colonnes pour correspondre à notre standard
    df = df.rename(columns={
        'Age': 'age_patient',
        'SystolicBP': 'pression_arterielle_systolique',
        'DiastolicBP': 'pression_arterielle_diastolique',
        'BS': 'glycemie',
        'BodyTemp': 'temperature',
        'HeartRate': 'frequence_cardio_mat' # On ne l'utilisera pas comme freq foetale
    })

    # Conversion Fahrenheit -> Celsius
    # Mais attention ! Certaines données semblent déjà être en Celsius ou mixtes
    # On assume que si T > 50, c'est du Fahrenheit
    df['temperature'] = df['temperature'].apply(lambda t: (t - 32) * 5/9 if t > 50 else t)
    
    # Arrondir la température
    df['temperature'] = df['temperature'].round(1)

    # Simulation de données manquantes : Poids et Fréquence Fœtale (absents de ce dataset)
    # On utilise des moyennes réalistes avec un peu de bruit
    np.random.seed(42)
    df['poids_patient'] = np.random.normal(70, 10, size=len(df)).round(1)
    df['frequence_foetale'] = np.random.normal(140, 10, size=len(df)).astype(int) # Normale par défaut

    return df

def infer_maternal_labels(df):
    """Applique les règles médicales pour déduire la classe précise"""
    logger.info("Inférence des labels maternels...")
    
    conditions = [
        # 1. Diabète Gestationnel : Glycémie élevée (> 7.0 mmol/L ou > 126 mg/dL)
        # Note: Le dataset semble utiliser mmol/L (valeurs autour de 6-15)
        (df['glycemie'] > 7.5), 
        
        # 2. Pré-éclampsie : Hypertension sévère
        ((df['pression_arterielle_systolique'] >= 140) | (df['pression_arterielle_diastolique'] >= 90)),
        
        # 3. Infection : Fièvre (> 38°C)
        (df['temperature'] > 37.8),
        
        # 4. Travail Prématuré : (Difficile à déduire, on utilise l'âge extrême comme proxy partiel + random pour l'exemple)
        ((df['age_patient'] < 16) | (df['age_patient'] > 45))
    ]
    
    choices = ['diabete_gestationnel', 'pre_eclampsie', 'infection', 'travail_premature']
    
    # Par défaut, on garde 'normal'
    df['classe'] = np.select(conditions, choices, default='normal')
    
    # Si le dataset d'origine dit "low risk", on force 'normal' pour être sûr
    # (Sauf si fièvre avérée, car "low risk" peut avoir une petite infection)
    mask_low_risk = (df['RiskLevel'] == 'low risk') & (df['classe'] != 'infection')
    df.loc[mask_low_risk, 'classe'] = 'normal'

    return df

def load_and_transform_fetal_data():
    """Charge et transforme le dataset fœtal pour extraire les cas de souffrance"""
    logger.info("Chargement du dataset Fœtal...")
    try:
        df = pd.read_csv(FETAL_DATA_PATH)
    except FileNotFoundError:
        logger.error(f"Fichier non trouvé: {FETAL_DATA_PATH}")
        return None

    # On ne garde que les cas pathologiques (fetal_health = 3.0) pour la classe "souffrance_foetale"
    # fetal_health: 1=Normal, 2=Suspect, 3=Pathological
    pathological_df = df[df['fetal_health'] == 3.0].copy()
    
    # On prend aussi un peu de "Suspect" (2.0) pour enrichir
    suspect_df = df[df['fetal_health'] == 2.0].sample(n=100, random_state=42).copy()
    
    df_fetal = pd.concat([pathological_df, suspect_df])
    
    # Mapping des colonnes
    # 'baseline value' est la FCF de base
    df_fetal = df_fetal.rename(columns={'baseline value': 'frequence_foetale'})
    
    # Simulation des données maternelles manquantes (absentes du dataset CTG)
    n = len(df_fetal)
    df_fetal['age_patient'] = np.random.randint(18, 40, size=n)
    df_fetal['poids_patient'] = np.random.normal(75, 12, size=n).round(1)
    df_fetal['temperature'] = np.random.normal(37.0, 0.4, size=n).round(1)
    df_fetal['pression_arterielle_systolique'] = np.random.normal(120, 15, size=n).astype(int)
    df_fetal['pression_arterielle_diastolique'] = np.random.normal(80, 10, size=n).astype(int)
    df_fetal['glycemie'] = np.random.normal(5.0, 1.0, size=n).round(1) # Glycémie normale
    
    df_fetal['classe'] = 'souffrance_foetale'
    
    # On ne garde que les colonnes nécessaires
    cols = ['age_patient', 'poids_patient', 'temperature', 'pression_arterielle_systolique', 
            'pression_arterielle_diastolique', 'frequence_foetale', 'glycemie', 'classe']
            
    return df_fetal[cols]

def main():
    logger.info("=== Début de la préparation des données ===")
    
    # 1. Traitement Maternel
    df_mat = load_and_clean_maternal_data()
    if df_mat is None: return
    
    df_mat = infer_maternal_labels(df_mat)
    
    # Sélection des colonnes finales
    final_cols = ['age_patient', 'poids_patient', 'temperature', 'pression_arterielle_systolique', 
                  'pression_arterielle_diastolique', 'frequence_foetale', 'glycemie', 'classe']
    
    df_mat_final = df_mat[final_cols]
    
    logger.info(f"Données maternelles traitées : {len(df_mat_final)} lignes")
    logger.info(f"Distribution provisoire : \n{df_mat_final['classe'].value_counts()}")

    # 2. Traitement Fœtal
    df_fetal_final = load_and_transform_fetal_data()
    if df_fetal_final is None: return
    
    logger.info(f"Données fœtales traitées : {len(df_fetal_final)} lignes")

    # 3. Fusion
    final_df = pd.concat([df_mat_final, df_fetal_final], ignore_index=True)
    
    # Mélange
    final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # 4. Sauvegarde
    os.makedirs("data", exist_ok=True)
    final_df.to_csv(OUTPUT_PATH, index=False)
    
    logger.info(f"=== Terminé ! Dataset sauvegardé : {OUTPUT_PATH} ===")
    logger.info(f"Taille totale : {len(final_df)} échantillons")
    logger.info("Distribution finale des classes :")
    print(final_df['classe'].value_counts())

if __name__ == "__main__":
    main()

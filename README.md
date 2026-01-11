# AI Diagnostic Service

Service d'IA explicable pour le diagnostic médical de grossesse.

## 🚀 Démarrage rapide

### Installation

```bash
# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# Installer les dépendances
pip install -r requirements.txt

# Copier le fichier de configuration
cp .env.example .env
```

### Lancement du service

```bash
# Mode développement
python -m uvicorn app.main:app --reload --port 5000

# Ou directement
python app/main.py
```

Le service sera accessible sur `http://localhost:5000`

### Documentation API

Une fois le service lancé, accédez à :

- Swagger UI : `http://localhost:5000/docs`
- ReDoc : `http://localhost:5000/redoc`

## 📊 Endpoints principaux

### POST /predict

Génère un diagnostic IA avec explication

**Requête :**

```json
{
  "parametres": {
    "poids_patient": 68.5,
    "temperature": 37.1,
    "pression_arterielle_systolique": 118,
    "pression_arterielle_diastolique": 75,
    "frequence_foetale": 145
  },
  "include_explanation": true
}
```

**Réponse :**

```json
{
  "classe_predite": "normal",
  "score_confiance": 0.92,
  "probabilites": {
    "normal": 0.92,
    "pre_eclampsie": 0.03,
    ...
  },
  "explication": {
    "parametres_influents": [
      {
        "nom": "pression_arterielle_systolique",
        "valeur": 118,
        "shap_value": 0.15,
        "impact": "positif"
      }
    ],
    "methode": "SHAP",
    "base_value": 0.5
  },
  "recommandations": [...]
}
```

### GET /health

Vérification de l'état du service

### GET /model/info

Informations sur le modèle chargé

## 🧠 Architecture

- **Modèle** : CNN 1D avec 6 classes de diagnostic
- **Explicabilité** : SHAP (SHapley Additive exPlanations)
- **Règles cliniques** : Validation et recommandations basées sur les guidelines médicales

## 🔧 Configuration

Variables d'environnement (`.env`) :

- `MODEL_PATH` : Chemin vers le modèle .h5
- `SCALER_PATH` : Chemin vers le scaler .pkl
- `API_PORT` : Port du service (défaut: 5000)
- `DEBUG` : Mode debug (True/False)

## 🐳 Docker

```bash
# Build
docker build -t ai-diagnostic-service .

# Run
docker run -p 5000:5000 ai-diagnostic-service
```

## 📝 Notes

⚠️ **Important** : Ce système est un outil d'aide à la décision. Le médecin garde la responsabilité finale du diagnostic.

## 🧪 Tests

```bash
pytest tests/
```

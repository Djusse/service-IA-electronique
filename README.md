# 🚀 AI Service MaterniCare - Guide de Compilation et d'Installation

Ce module fournit un service d'IA explicable pour le diagnostic médical de grossesse, intégré à l'application MaterniCare. Il est basé sur **FastAPI**, **TensorFlow** et **SHAP**.

---

## 🛠️ Guide d'Installation Rapide

### 1. Prérequis

- **Python 3.9+**
- **pip** (gestionnaire de paquets Python)
- **Virtualenv** (recommandé)

### 2. Installation de l'Environnement

1. Clonez le projet et accédez au dossier :

   ```bash
   cd ai-service
   ```

2. Créez un environnement virtuel :

   ```bash
   python -m venv venv
   ```

3. Activez l'environnement :
   - **Linux/macOS** : `source venv/bin/activate`
   - **Windows** : `venv\Scripts\activate`
4. Installez les dépendances :

   ```bash
   pip install -r requirements.txt
   ```

### 3. Configuration

Copiez le fichier d'exemple et configurez vos variables (port, chemins des modèles) :

```bash
cp .env.example .env
```

### 4. Lancement du Service

Lancer le serveur en mode développement (auto-reload) :

```bash
python -m uvicorn app.main:app --reload --port 5000
```

Le service sera accessible sur `http://localhost:5000`.

### 5. Documentation API

Une fois lancé, accédez à la documentation interactive :

- **Swagger UI** : [http://localhost:5000/docs](http://localhost:5000/docs)
- **ReDoc** : [http://localhost:5000/redoc](http://localhost:5000/redoc)

---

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

"""
Application FastAPI principale
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging
import os
from dotenv import load_dotenv

from app.schemas.request import DiagnosticRequest
from app.schemas.response import DiagnosticResponse, HealthCheckResponse
from app.services.prediction import PredictionService
from app import __version__

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Charger les variables d'environnement
load_dotenv()

# Service de prédiction global
prediction_service: PredictionService = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gestion du cycle de vie de l'application"""
    global prediction_service
    
    # Startup
    logger.info("Démarrage du service IA...")
    
    model_path = os.getenv("MODEL_PATH", "trained_models/cnn_pregnancy_model.h5")
    scaler_path = os.getenv("SCALER_PATH", "trained_models/scaler.pkl")
    
    # Initialiser le service de prédiction
    prediction_service = PredictionService(model_path, scaler_path)
    
    if prediction_service.is_ready():
        logger.info("✅ Service IA prêt")
    else:
        logger.warning("⚠️ Modèle non chargé - utilisation du modèle par défaut")
    
    yield
    
    # Shutdown
    logger.info("Arrêt du service IA...")


# Créer l'application FastAPI
app = FastAPI(
    title="AI Diagnostic Service",
    description="Système d'aide au diagnostic par IA explicable pour le suivi de grossesse",
    version=__version__,
    lifespan=lifespan
)

# Configuration CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En production, spécifier les origines autorisées
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Health"])
async def root():
    """Endpoint racine"""
    return {
        "service": "AI Diagnostic Service",
        "version": __version__,
        "status": "running"
    }


@app.get("/health", response_model=HealthCheckResponse, tags=["Health"])
async def health_check():
    """Vérification de l'état du service"""
    is_ready = prediction_service.is_ready() if prediction_service else False
    
    return HealthCheckResponse(
        status="healthy" if is_ready else "unhealthy",
        model_loaded=is_ready,
        version=__version__
    )


@app.get("/model/info", tags=["Model"])
async def model_info():
    """Informations sur le modèle"""
    if prediction_service is None:
        raise HTTPException(status_code=503, detail="Service non initialisé")
    
    return prediction_service.get_model_info()


@app.post("/predict", response_model=DiagnosticResponse, tags=["Prediction"])
async def predict_diagnosis(request: DiagnosticRequest):
    """
    Génère un diagnostic IA avec explication
    
    Args:
        request: Requête contenant les paramètres médicaux
        
    Returns:
        Diagnostic avec classe prédite, confiance, explications et recommandations
    """
    if prediction_service is None:
        raise HTTPException(status_code=503, detail="Service non initialisé")
    
    if not prediction_service.is_ready():
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    
    try:
        # Convertir les paramètres en dictionnaire
        parametres_dict = request.parametres.model_dump()
        
        # Générer la prédiction
        response = prediction_service.predict(
            parametres=parametres_dict,
            include_explanation=request.include_explanation
        )
        
        logger.info(f"Prédiction générée: {response.classe_predite}")
        return response
        
    except ValueError as e:
        logger.error(f"Erreur de validation: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Erreur lors de la prédiction: {e}")
        raise HTTPException(status_code=500, detail="Erreur interne du serveur")


@app.post("/explain", tags=["Prediction"])
async def explain_only(request: DiagnosticRequest):
    """
    Génère uniquement l'explication pour des paramètres donnés
    
    Args:
        request: Requête contenant les paramètres médicaux
        
    Returns:
        Explication SHAP uniquement
    """
    if prediction_service is None or not prediction_service.is_ready():
        raise HTTPException(status_code=503, detail="Service non disponible")
    
    try:
        parametres_dict = request.parametres.model_dump()
        response = prediction_service.predict(
            parametres=parametres_dict,
            include_explanation=True
        )
        
        return {
            "classe_predite": response.classe_predite,
            "explication": response.explication
        }
        
    except Exception as e:
        logger.error(f"Erreur lors de l'explication: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", 5000))
    debug = os.getenv("DEBUG", "True").lower() == "true"
    
    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        reload=debug,
        log_level="info"
    )

# Installation TensorFlow en cours

## Statut actuel

L'installation des dépendances Python est en cours.

**Problème** : TensorFlow (475 MB) se télécharge très lentement (~38 KB/s)
**Temps estimé** : ~3h30

## Options disponibles

### Option 1 : Attendre (Recommandé)

- Laisser l'installation se terminer
- TensorFlow sera en cache pour les prochaines fois
- Modèle complet avec toutes les fonctionnalités

### Option 2 : Version légère

```bash
# Annuler l'installation actuelle (Ctrl+C)
# Modifier requirements.txt :
# tensorflow==2.15.0 → tensorflow-cpu==2.15.0
pip install tensorflow-cpu
```

### Option 3 : Modèle simplifié

- Utiliser scikit-learn au lieu de TensorFlow
- Plus rapide à installer
- Moins précis mais fonctionnel pour la démo

### Option 4 : Installation manuelle

```bash
# Dans un autre terminal
cd ai-service
source venv/bin/activate
pip install --upgrade pip
pip install tensorflow
```

## Commande en cours

```bash
cd /home/delta/DD/Projets 4Gi/electronique/ai-service
source venv/bin/activate && pip install -r requirements.txt
```

**PID de la commande** : Vérifier avec `ps aux | grep pip`

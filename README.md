# PANK Thesis Project - Cellular Level Analysis Pipeline

Pipeline complet d'analyse cellulaire pour le diagnostic et pronostic pathologique sur images H&E.

## Vue d'ensemble

Ce pipeline traite automatiquement les lames histologiques entières à travers 6 étapes principales :

1. **Segmentation tissulaire** (TRIDENT) - Identification des régions tissulaires
2. **Détection cellulaire** (StarDist) - Détection des cellules individuelles
3. **Extraction de tuiles** - Extraction de patches 224x224 centrés sur chaque cellule
4. **Extraction de features** (UNI2-h) - Génération d'embeddings 1536D
5. **Clustering** (UMAP + K-means) - Regroupement des cellules similaires
6. **Visualisation** - Génération de graphiques et rapports

## Installation

### Prérequis système
- Linux/Unix avec Python 3.8+
- QuPath 0.5.1+ installé
- GPU NVIDIA avec CUDA (recommandé)
- Token HuggingFace

### Installation rapide
```bash
git clone <repository-url>
cd THESIS_PANK_DEV
pip install -r requirements_feature_extraction.txt

# GPU optionnel (40-100x plus rapide pour clustering)
./install_gpu_acceleration.sh
```

### Test de l'installation
```bash
./validate_unified_pipeline.sh -p ../QuPath_MP_PDAC100 -v
```

## Guide d'usage

### 1. Préparation des données

#### Option A : Projet QuPath existant
```bash
# Votre projet QuPath doit être dans : ../QuPath_MP_PDAC100/
ls ../QuPath_MP_PDAC100/  # Vérifier la présence du projet
```

#### Option B : Création nouveau projet
```bash
# Ouvrir QuPath et exécuter :
# 00_create_project.groovy --args /path/to/your/images
```

### 2. Segmentation tissulaire (optionnel)

**Seulement si pas déjà fait avec TRIDENT**

```bash
# Segmentation avec TRIDENT
python run_trident_segmentation.py \
    --qupath_project ../QuPath_MP_PDAC100 \
    --trident_output_dir ./trident_output \
    --trident_script_path /path/to/trident/run_batch_of_slides.py

# Import des résultats dans QuPath
./run_pipeline_00a_import_trident_geojson.sh -p ../QuPath_MP_PDAC100
```

### 3. Détection cellulaire et extraction de tuiles

```bash
# Processus unifié (détection + extraction)
./run_pipeline_01_unified_stardist.sh -p ../QuPath_MP_PDAC100
```

**Résultat** : Cellules détectées + tuiles 224x224 dans `output/tiles/QuPath_MP_PDAC100/`

### 4. Extraction de features

```bash
# Extraction avec UNI2-h (nécessite token HuggingFace)
./run_pipeline_03.sh \
    -p ../QuPath_MP_PDAC100 \
    -o features_output \
    -t $HUGGING_FACE_TOKEN \
    --optimized
```

**Résultat** : Features 1536D par slide dans `output/features/QuPath_MP_PDAC100/`

### 5. Clustering analysis (PRINCIPAL)

```bash
# Pipeline GPU automatisé complet
./run_pipeline_05_clustering_analysis.sh

# Ou par étapes :
./run_pipeline_05_clustering_analysis.sh --setup-only    # Setup environnement
./run_pipeline_05_clustering_analysis.sh --test-gpu      # Test GPU
./run_pipeline_05_clustering_analysis.sh --run-only      # Analyse seulement
```

**Résultat** : Analyse complète dans `output/clustering_results_phase1/`

### 6. Contrôle qualité (optionnel)

```bash
# Export thumbnails QC
./run_pipeline_01_unified_qc_export.sh -p ../QuPath_MP_PDAC100

# Upload vers Google Drive
python generate_drive_token.py --credentials_file drive_credentials.json
./run_pipeline_01_unified_qc_export.sh -p ../QuPath_MP_PDAC100 -u
```

## Commande pipeline complète

Pour traiter un projet de A à Z :

```bash
#!/bin/bash
PROJECT="../QuPath_MP_PDAC100"
TOKEN="your_hf_token"

# 1. Détection cellulaire + tuiles
./run_pipeline_01_unified_stardist.sh -p $PROJECT

# 2. Extraction features
./run_pipeline_03.sh -p $PROJECT -t $TOKEN --optimized

# 3. Clustering analysis 
./run_pipeline_05_clustering_analysis.sh

# 4. QC (optionnel)
./run_pipeline_01_unified_qc_export.sh -p $PROJECT
```

## Performance attendue

| Configuration | Temps clustering | Mémoire | Dataset |
|---------------|------------------|---------|---------|
| **GPU + cuML** | **5-15 min** | 8-16 GB | 240 slides |
| **CPU MiniBatch** | 30-60 min | 32-64 GB | 240 slides |
| **CPU Standard** | 4-8 heures | 64-128 GB | 240 slides |

## Structure des résultats

```
output/
├── tiles/QuPath_MP_PDAC100/              # Tuiles cellulaires 224x224
├── features/QuPath_MP_PDAC100/           # Features UNI2-h par slide
├── clustering_results_phase1/            # Analyse clustering principale
│   ├── final_results.csv                 # Assignations cellules → clusters
│   ├── umap_3d_clusters.png             # Visualisation 3D
│   ├── cluster_distribution.png          # Distribution des clusters
│   └── analysis_summary.json            # Résumé de l'analyse
└── qc_thumbnails/                        # Images contrôle qualité
```

## Dépannage

### GPU non disponible
```bash
./install_gpu_acceleration.sh
python -c "from cuml.cluster import KMeans; print('GPU OK')"
```

### QuPath non trouvé
```bash
export QUPATH_06_PATH="/path/to/QuPath"
# ou utiliser -q dans les scripts
```

### Mémoire insuffisante
```bash
# Le script ajuste automatiquement selon la mémoire disponible
./run_pipeline_05_clustering_analysis.sh
```

### Fichiers features manquants
```bash
# Vérifier
ls output/features/QuPath_MP_PDAC100/
# Relancer extraction si nécessaire
./run_pipeline_03.sh -p ../QuPath_MP_PDAC100 --optimized
```

## Variables d'environnement

```bash
# Obligatoire
export HUGGING_FACE_TOKEN="your_token"

# Optionnel
export QUPATH_06_PATH="/path/to/QuPath"
export OUTPUT_DIR="/custom/output/path"
```

## Scripts principaux

| Script | Usage | Description |
|--------|-------|-------------|
| `run_pipeline_01_unified_stardist.sh` | Détection cellulaire | StarDist + extraction tuiles |
| `run_pipeline_03.sh` | Features | Extraction UNI2-h |
| `run_pipeline_05_clustering_analysis.sh` | **Clustering** | **Analyse principale** |
| `validate_unified_pipeline.sh` | Test | Validation installation |

## Logs et monitoring

- Tous les logs dans `logs/`
- Monitoring mémoire en temps réel
- Progression détaillée pour chaque étape
- Validation GPU automatique

## Contact et support

- **Email** : mpelloux1@chu-grenoble.fr
- **Logs** : Consulter `logs/` en cas de problème
- **Status** : Projet optimisé pour datasets 240+ slides

---

**Copyright (c) 2024 Maxence PELLOUX - PANK Thesis Project**

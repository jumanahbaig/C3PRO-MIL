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
- **OS** : Linux/Unix avec Python 3.8+
- **QuPath** : Version 0.5.1+ installée et accessible
- **GPU** : NVIDIA avec CUDA 11.8+ (OBLIGATOIRE pour 240+ slides)
- **RAM** : Minimum 64GB (recommandé 128GB+ pour 240 slides)
- **Token** : HuggingFace avec accès UNI2-h
- **Outils** : screen/tmux pour sessions longues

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

**Prérequis** :
- QuPath 0.5.1+ installé et accessible dans PATH
- Projet QuPath préparé avec images importées
- Accès en écriture au répertoire output/

**Usage complet** :
```bash
# Méthode 1: Script shell automatisé (RECOMMANDÉ)
./run_pipeline_01_unified_stardist.sh -p ../QuPath_MP_PDAC100

# Méthode 2: Étapes séparées
# 2a. Détection cellulaire seulement
./run_pipeline_01_unified_stardist.sh -p ../QuPath_MP_PDAC100 --cell-detection-only

# 2b. Extraction tuiles seulement (après détection)
./run_pipeline_02_batch_tiling.sh -p ../QuPath_MP_PDAC100

# Vérification des résultats
ls output/tiles/QuPath_MP_PDAC100/  # Doit contenir un dossier par slide
```

**Temps d'exécution** : 2-8 heures pour 240 slides selon CPU
**Résultat** : Cellules détectées + tuiles 224x224 dans `output/tiles/QuPath_MP_PDAC100/`

### 4. Extraction de features

**Prérequis** :
- Token HuggingFace valide avec accès UNI2-h
- Tuiles 224x224 générées (étape 3 terminée)
- GPU recommandé (10x plus rapide)
- Session screen/tmux pour long traitement

**Setup environnement** :
```bash
# Variable obligatoire
export HUGGING_FACE_TOKEN="your_hf_token_here"

# Session screen pour 240 slides (RECOMMANDÉ)
screen -S feature_extraction
```

**Usage complet** :
```bash
# Méthode 1: Optimisée GPU (RECOMMANDÉ pour 240 slides)
./run_pipeline_03.sh \
    -p ../QuPath_MP_PDAC100 \
    -o features_output \
    -t $HUGGING_FACE_TOKEN \
    --optimized

# Méthode 2: CPU fallback
./run_pipeline_03.sh \
    -p ../QuPath_MP_PDAC100 \
    -t $HUGGING_FACE_TOKEN

# Vérification des résultats
ls output/features/QuPath_MP_PDAC100/*.csv  # Un fichier par slide
wc -l output/features/QuPath_MP_PDAC100/*.csv  # Nombre de cellules par slide
```

**Temps d'exécution** : 
- GPU : 4-8 heures pour 240 slides
- CPU : 12-24 heures pour 240 slides

**Résultat** : Features 1536D par slide dans `output/features/QuPath_MP_PDAC100/`

### 5. Clustering analysis (PRINCIPAL) 🚀

**Prérequis OBLIGATOIRES** :
- ✅ GPU NVIDIA avec CUDA 11.8+ (RTX 6000+ recommandé)
- ✅ 64GB+ RAM système disponible
- ✅ Features CSV générées (étape 4 terminée)
- ✅ Conda/Mamba installé
- ✅ Session screen/tmux (OBLIGATOIRE pour 240 slides)

**Setup environnement GPU (première fois)** :
```bash
# 1. Validation prérequis
./run_pipeline_05_clustering_analysis.sh --validate-only

# 2. Installation environnement GPU (gpu_mandatory_k40)
./run_pipeline_05_clustering_analysis.sh --setup-only

# 3. Test complet GPU
./run_pipeline_05_clustering_analysis.sh --test-gpu
```

**Usage pour 240 slides** :
```bash
# OBLIGATOIRE: Session screen pour 30-60min de traitement
screen -S clustering_240slides

# Activation environnement
conda activate gpu_mandatory_k40

# Lancement analyse complète
./run_pipeline_05_clustering_analysis.sh --run-only

# Ou pipeline complet (setup + run)
./run_pipeline_05_clustering_analysis.sh

# Détacher session: Ctrl+A puis D
# Rattacher: screen -r clustering_240slides
```

**Options avancées** :
```bash
# Setup seulement (première fois)
./run_pipeline_05_clustering_analysis.sh --setup-only

# Test GPU performance
./run_pipeline_05_clustering_analysis.sh --test-gpu

# Réinstallation forcée environnement
./run_pipeline_05_clustering_analysis.sh --force-reinstall

# Validation uniquement
./run_pipeline_05_clustering_analysis.sh --validate-only
```

**Performance GPU attendue (240 slides)** :
- ⚡ **UMAP** : 29-35s pour 2M cellules (GPU cuML)
- ⚡ **K-means** : 1-3s pour clustering k=40 (GPU cuML)  
- 📊 **Total** : 30-45 minutes (vs 6+ heures CPU)
- 💾 **Mémoire** : 80-150GB pic

**Résultat** : Analyse complète dans `output/clustering_results_phase1/`

### 6. Contrôle qualité (optionnel)

**Prérequis** :
- Détection cellulaire terminée (étape 3)
- Optionnel : Credentials Google Drive pour upload automatique
- QuPath accessible pour export thumbnails

**Setup Google Drive (optionnel)** :
```bash
# 1. Setup credentials (première fois)
python generate_drive_token.py --credentials_file drive_credentials.json

# 2. Test connection
python upload_qc_thumbnails_to_drive.py --test-only
```

**Usage complet** :
```bash
# QC basique (export thumbnails localement)
./run_pipeline_01_unified_qc_export.sh -p ../QuPath_MP_PDAC100

# QC avec upload Google Drive automatique
./run_pipeline_01_unified_qc_export.sh -p ../QuPath_MP_PDAC100 -u

# Export QC seulement sans détection
./run_pipeline_00b_qc_thumbnail_export.sh -p ../QuPath_MP_PDAC100

# Vérification résultats QC
ls output/qc_thumbnails/  # Thumbnails locaux
```

**Résultat** : Thumbnails QC dans `output/qc_thumbnails/` + optionnel upload Drive

## Pipeline 240 slides - Guide complet 🎯

### Configuration serveur recommandée
- **GPU** : NVIDIA RTX 6000 Ada (49GB VRAM) ou équivalent
- **RAM** : 128GB+ système 
- **Storage** : SAN/NFS pour accès rapide aux données
- **Environnement** : Linux avec CUDA 11.8+

### Workflow complet 240 slides

**1. Setup initial (une seule fois)**
```bash
# Variables d'environnement
export HUGGING_FACE_TOKEN="your_hf_token_here"
export PROJECT="../QuPath_MP_PDAC240"  # Votre projet 240 slides

# Validation GPU
./run_pipeline_05_clustering_analysis.sh --validate-only

# Setup environnement GPU  
./run_pipeline_05_clustering_analysis.sh --setup-only
```

**2. Pipeline étapes 1-4 (préparation données)**
```bash
# Session screen pour étapes longues
screen -S pipeline_prep_240

# 1. Détection cellulaire + extraction tuiles (2-8h)
./run_pipeline_01_unified_stardist.sh -p $PROJECT

# 2. Extraction features UNI2-h (4-8h avec GPU)
./run_pipeline_03.sh -p $PROJECT -t $HUGGING_FACE_TOKEN --optimized

# Détacher: Ctrl+A puis D
```

**3. Clustering final (étape 5) - SESSION SÉPARÉE**
```bash
# NOUVELLE session screen pour clustering
screen -S clustering_240_final

# Activation environnement GPU
conda activate gpu_mandatory_k40

# Test GPU final
./run_pipeline_05_clustering_analysis.sh --test-gpu

# LANCEMENT ANALYSE 240 SLIDES (30-45 min)
./run_pipeline_05_clustering_analysis.sh --run-only

# Détacher: Ctrl+A puis D
# Monitoring: screen -r clustering_240_final
```

**4. Vérification résultats**
```bash
# Vérifier completion
ls output/clustering_results_phase1/final_results.csv
wc -l output/clustering_results_phase1/final_results.csv

# Résultats principaux
ls output/clustering_results_phase1/
# ├── final_results.csv          # Assignations cellules → clusters  
# ├── umap_3d_clusters.png       # Visualisation 3D
# ├── cluster_distribution.png   # Distribution clusters
# └── analysis_summary.json      # Métadonnées analyse
```

## Commande pipeline complète (version courte)

Pour traiter un projet de A à Z :

```bash
#!/bin/bash
PROJECT="../QuPath_MP_PDAC100"
TOKEN="your_hf_token"

# Setup environnement (première fois)
./run_pipeline_05_clustering_analysis.sh --setup-only

# 1. Détection cellulaire + tuiles
./run_pipeline_01_unified_stardist.sh -p $PROJECT

# 2. Extraction features
./run_pipeline_03.sh -p $PROJECT -t $TOKEN --optimized

# 3. Clustering analysis (dans screen!)
screen -S clustering
conda activate gpu_mandatory_k40
./run_pipeline_05_clustering_analysis.sh --run-only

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

## Checklist avant lancement 240 slides ✅

```bash
# 1. Validation GPU 
./run_pipeline_05_clustering_analysis.sh --validate-only
# ✅ Attendu: "ALL GPU REQUIREMENTS SATISFIED"

# 2. Test performance GPU
./run_pipeline_05_clustering_analysis.sh --test-gpu  
# ✅ Attendu: "★★★ EXCELLENT - Ready for 240 slides!"

# 3. Vérifier données features
ls output/features/QuPath_MP_PDAC240/*.csv | wc -l
# ✅ Attendu: 240 fichiers CSV

# 4. Espace disque
df -h output/
# ✅ Attendu: 50GB+ libres pour résultats

# 5. Environnement conda
conda activate gpu_mandatory_k40
python -c "from cuml.cluster import KMeans; print('GPU Ready!')"
# ✅ Attendu: "GPU Ready!" sans erreur

# 6. Session screen active
screen -S clustering_240_final
# ✅ Prêt pour lancement!
```

## Monitoring en temps réel

### Commandes utiles pendant le run
```bash
# Monitoring GPU
watch -n 5 nvidia-smi

# Monitoring mémoire  
watch -n 5 'free -h && ps aux --sort=-%mem | head -10'

# Monitoring progression (dans autre terminal)
tail -f logs/gpu_mandatory_clustering_*.log

# Taille résultats en cours
watch -n 30 'du -sh output/clustering_results_phase1/'
```

### Temps estimés 240 slides
- **Chargement features** : 15-25 min
- **UMAP (2M échantillon)** : 30-60 sec ⚡
- **K-means GPU (k=40)** : 2-5 sec ⚡  
- **Visualisations** : 5-10 min
- **TOTAL** : 25-40 minutes

## Dépannage

### GPU non disponible
```bash
# Installation RAPIDS cuML
./install_gpu_acceleration.sh
# Ou forcer réinstallation
./run_pipeline_05_clustering_analysis.sh --force-reinstall

# Test GPU
python -c "from cuml.cluster import KMeans; print('GPU OK')"
```

### QuPath non trouvé
```bash
export QUPATH_06_PATH="/Applications/QuPath-0.5.1.app/Contents/MacOS/QuPath"
# ou utiliser -q dans les scripts
./run_pipeline_01_unified_stardist.sh -p $PROJECT -q /path/to/QuPath
```

### Mémoire insuffisante
```bash
# Le script s'adapte automatiquement, mais vérifier:
free -h  # Minimum 64GB disponible
# Pour 240 slides: recommandé 128GB+ RAM
```

### Session screen déconnectée
```bash
# Lister sessions actives
screen -ls

# Reconnecter session clustering
screen -r clustering_240_final

# Si session hanging
screen -D -R clustering_240_final
```

### Fichiers features manquants/corrompus
```bash
# Vérifier intégrité
ls output/features/QuPath_MP_PDAC240/*.csv | wc -l  # Doit = 240
wc -l output/features/QuPath_MP_PDAC240/*.csv | tail -1  # Total cellules

# Relancer extraction si nécessaire
./run_pipeline_03.sh -p ../QuPath_MP_PDAC240 -t $HUGGING_FACE_TOKEN --optimized
```

### Clustering bloqué/lent
```bash
# Vérifier utilisation GPU (doit être >80%)
nvidia-smi

# Si CPU utilisé au lieu de GPU:
conda activate gpu_mandatory_k40
./run_pipeline_05_clustering_analysis.sh --test-gpu
```

## Variables d'environnement

### Obligatoires pour 240 slides
```bash
# Token HuggingFace (étape 4 - features)
export HUGGING_FACE_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxxx"

# Projet QuPath 240 slides
export PROJECT_PATH="../QuPath_MP_PDAC240"
```

### Optionnelles (avec defaults)
```bash
# QuPath installation custom
export QUPATH_06_PATH="/Applications/QuPath-0.5.1.app/Contents/MacOS/QuPath"

# Répertoire output custom (default: ./output)
export OUTPUT_DIR="/mnt/san_storage/PANK_RESULTS"

# Conda environnement GPU (default: gpu_mandatory_k40)
export GPU_ENV_NAME="gpu_mandatory_k40"

# Session screen personnalisée (default: clustering_240_final)
export SCREEN_SESSION="pank_clustering_full"
```

### Configuration serveur (exemple trinsrv2)
```bash
# Variables pour 240 slides sur trinsrv2
export HUGGING_FACE_TOKEN="hf_xxxxxxxxxxxxx"
export PROJECT_PATH="../QuPath_MP_PDAC240"  
export OUTPUT_DIR="/mnt/san/PANK_240_RESULTS"
export CUDA_VISIBLE_DEVICES=0  # RTX 6000 Ada

# Ajout au .bashrc pour persistance
echo 'export HUGGING_FACE_TOKEN="hf_xxxxx"' >> ~/.bashrc
source ~/.bashrc
```

## Scripts principaux et prérequis

| Script | Prérequis | Temps estimé | Description |
|--------|-----------|--------------|-------------|
| `run_pipeline_01_unified_stardist.sh` | QuPath 0.5.1+, projet QuPath | 2-8h | StarDist + extraction tuiles |
| `run_pipeline_03.sh` | Tuiles 224x224, token HF | 4-8h (GPU) | Extraction UNI2-h features |
| `run_pipeline_05_clustering_analysis.sh` | **GPU NVIDIA**, conda, features CSV | **30-45min** | **Clustering k=40** |
| `run_pipeline_00a_import_trident_geojson.sh` | Résultats TRIDENT | 30min | Import segmentation |
| `run_pipeline_00b_qc_thumbnail_export.sh` | QuPath accessible | 1h | Export QC seulement |
| `validate_unified_pipeline.sh` | - | 5min | Validation installation |

### Scripts utilitaires
| Script | Usage | Description |
|--------|-------|-------------|
| `test_gpu_config.py` | Test GPU | Validation cuML GPU |
| `test_gpu_performance_cherry_picked.py` | Benchmark | Test performance 5.4M cellules |
| `generate_drive_token.py` | Setup Drive | Configuration Google Drive |
| `install_gpu_acceleration.sh` | Setup GPU | Installation RAPIDS cuML |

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

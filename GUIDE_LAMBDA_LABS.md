# Guide Lambda Labs - Clustering GPU

Guide complet pour exécuter votre clustering GPU sur Lambda Labs avec votre fichier .npz existant.

## 🎯 Résumé rapide

Vous avez un fichier `.npz` avec vos features combinées et vous voulez faire du clustering GPU sur Lambda Labs. Ce guide vous explique comment :

1. Créer une instance GPU Lambda Labs
2. Uploader vos fichiers et configurer l'environnement 
3. Exécuter le clustering avec accélération GPU
4. Récupérer les résultats

**Temps estimé**: 30-45 minutes (setup + clustering)  
**Coût estimé**: $2-5 selon l'instance choisie

---

## 📋 Prérequis

- [ ] Fichier `.npz` avec vos features combinées  
- [ ] Compte Lambda Labs (https://lambdalabs.com/)
- [ ] Crédits sur votre compte Lambda Labs

---

## 🚀 Étape 1: Créer l'instance Lambda Labs

### 1.1 Connexion et sélection d'instance

1. **Connectez-vous** à https://cloud.lambdalabs.com/
2. **Cliquez** sur "Launch instance"
3. **Sélectionnez** une instance GPU recommandée :

**Recommandations par taille de dataset :**

| Dataset | Instance | GPU | Prix/h | Temps clustering |
|---------|----------|-----|--------|------------------|
| < 5M cells | 1x A10 | A10 (24GB) | ~$0.75 | 10-15 min |
| 5-20M cells | 1x A100 | A100 (40GB) | ~$1.10 | 15-25 min |
| > 20M cells | 1x A100 (80GB) | A100 (80GB) | ~$1.85 | 20-30 min |

### 1.2 Configuration de l'instance

4. **Instance type**: Sélectionnez selon le tableau ci-dessus
5. **Region**: Choisissez la plus proche (US East recommandé)
6. **SSH Key**: Ajoutez votre clé SSH publique ou créez-en une nouvelle
7. **Storage**: Minimum 50GB (ajustez selon la taille de votre .npz)
8. **Cliquez** "Launch instance"

⏱️ **Attendre 2-3 minutes** que l'instance soit prête

---

## 📤 Étape 2: Upload des fichiers

### 2.1 Connexion SSH

Une fois l'instance prête, récupérez l'IP et connectez-vous :

```bash
# Remplacez YOUR_IP par l'IP de votre instance
ssh ubuntu@YOUR_IP
```

### 2.2 Upload des fichiers de code

**Option A: Upload direct avec scp**
```bash
# Depuis votre machine locale
scp lambda_labs_clustering.py ubuntu@YOUR_IP:~/
scp lambda_setup.sh ubuntu@YOUR_IP:~/
scp requirements_lambda.txt ubuntu@YOUR_IP:~/
```

**Option B: Clone depuis GitHub (si vous avez pushé)**
```bash
# Sur l'instance Lambda Labs
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
```

### 2.3 Upload du fichier .npz

```bash
# Upload votre fichier .npz (peut prendre du temps selon la taille)
scp your_combined_features.npz ubuntu@YOUR_IP:~/

# Vérifiez que le fichier est bien uploadé
ssh ubuntu@YOUR_IP "ls -lh *.npz"
```

💡 **Astuce**: Pour des gros fichiers (>1GB), utilisez `rsync` avec reprise :
```bash
rsync -avz --progress your_combined_features.npz ubuntu@YOUR_IP:~/
```

---

## ⚙️ Étape 3: Configuration de l'environnement

### 3.1 Setup automatique

```bash
# Sur l'instance Lambda Labs
chmod +x lambda_setup.sh
./lambda_setup.sh
```

Cette commande va :
- ✅ Vérifier le GPU
- ✅ Installer Miniconda
- ✅ Créer l'environnement `gpu_clustering`
- ✅ Installer cuML, cuPy et toutes les dépendances
- ✅ Tester l'accélération GPU

⏱️ **Durée**: 10-15 minutes

### 3.2 Activation de l'environnement

```bash
# Activer l'environnement GPU
source activate_gpu_env.sh
```

Vous devriez voir :
```
✅ GPU clustering environment activated
🚀 Ready to run: python lambda_labs_clustering.py --npz-file your_file.npz
```

---

## 🔬 Étape 4: Exécution du clustering

### 4.1 Test rapide (optionnel)

```bash
# Test que tout fonctionne
python -c "import cuml; print('✅ GPU ready!')"
```

### 4.2 Lancement du clustering

```bash
# Remplacez 'your_file.npz' par le nom de votre fichier
python lambda_labs_clustering.py --npz-file combined_features.npz --k 40
```

**Paramètres disponibles :**
```bash
python lambda_labs_clustering.py \
    --npz-file combined_features.npz \
    --k 40 \
    --output-dir my_results \
    --max-umap-samples 2000000 \
    --skip-viz  # Pour accélérer si pas besoin de visualisations
```

### 4.3 Monitoring en temps réel

Le script affiche le progrès en temps réel :

```
🚀 LAMBDA LABS GPU CLUSTERING
======================================
NPZ file: combined_features.npz
Number of clusters: 40
Output directory: lambda_clustering_results
Max UMAP samples: 2,000,000
======================================

🔍 Validating GPU setup...
   ✅ GPU: NVIDIA A100-SXM4-40GB, 40960 MiB
   🧪 Testing GPU clustering...
   ✅ GPU clustering test successful: 5 clusters

📂 Loading data from combined_features.npz
✅ Data loaded successfully in 2.3s
   📊 Shape: (15234567, 1024)
   📊 Total cells: 15,234,567
   📊 Features: 1024
   📊 Data size: 15.6 GB

🔄 UMAP Dimensionality Reduction (GPU)
   📊 Sampling 2,000,000 cells from 15,234,567 total
   🚀 Running GPU UMAP...
   ✅ UMAP completed in 180.5s (3.0min)

🔄 GPU K-means Clustering (k=40)
   🚀 Running GPU K-means...
   ✅ Clustering completed in 45.2s
   📊 Silhouette score: 0.742
```

⏱️ **Temps total attendu**: 15-30 minutes selon votre dataset

---

## 📥 Étape 5: Récupération des résultats

### 5.1 Vérification des résultats

```bash
# Voir les fichiers générés
ls -lh lambda_clustering_results/
```

Vous devriez voir :
- `clustering_results.csv` - Résultats complets avec assignation des clusters
- `umap_embedding.csv` - Coordonnées UMAP 3D
- `cluster_centers.csv` - Centres des clusters
- `clustering_metadata.json` - Métadonnées et métriques
- `umap_3d_clusters.png` - Visualisation 3D
- `cluster_distribution.png` - Distribution des tailles de clusters

### 5.2 Download des résultats

```bash
# Depuis votre machine locale
scp -r ubuntu@YOUR_IP:~/lambda_clustering_results/ ./

# Ou juste les fichiers principaux
scp ubuntu@YOUR_IP:~/lambda_clustering_results/clustering_results.csv ./
scp ubuntu@YOUR_IP:~/lambda_clustering_results/*.png ./
```

### 5.3 Inspection rapide

```bash
# Sur l'instance, inspection rapide
head lambda_clustering_results/clustering_results.csv
cat lambda_clustering_results/clustering_metadata.json
```

---

## 🛑 Étape 6: Arrêt de l'instance

⚠️ **IMPORTANT**: N'oubliez pas d'arrêter votre instance pour éviter les frais !

1. **Récupérez tous vos résultats**
2. **Sur le dashboard Lambda Labs**, cliquez "Terminate instance"
3. **Confirmez** la terminaison

💰 **Estimation des coûts** (exemple avec A100 40GB à $1.10/h) :
- Setup : 15 min = $0.28
- Clustering : 25 min = $0.46  
- **Total** : ~$0.75

---

## 📊 Analyse des résultats

### Structure des fichiers de sortie

**`clustering_results.csv`**
```csv
slide_name,tile_filename,cell_index,cluster,umap_x,umap_y,umap_z
Cancer100,cell_10000_22120_025127.jpg,0,15,-2.34,1.87,0.92
Cancer100,cell_10001_22121_025128.jpg,1,15,-2.35,1.86,0.91
...
```

**`clustering_metadata.json`**
```json
{
  "timestamp": "2024-01-15 14:30:22",
  "total_cells": 15234567,
  "cells_clustered": 2000000,
  "n_clusters": 40,
  "silhouette_score": 0.742,
  "clustering_time": 45.2,
  "gpu_acceleration": "cuML"
}
```

### Interprétation des métriques

- **Silhouette Score** : 0.7+ = excellent, 0.5-0.7 = bon, <0.5 = revoir les paramètres
- **Cluster Distribution** : Vérifiez qu'aucun cluster n'est trop dominant (>30%)
- **UMAP Visualization** : Les clusters doivent être visuellement séparés

---

## 🔧 Dépannage

### Problèmes courants

**1. "GPU validation failed"**
```bash
# Vérifiez que vous êtes sur une instance GPU
nvidia-smi
# Si pas de GPU, relancez une instance GPU
```

**2. "cuML not available"**
```bash
# Réinstallez cuML
source ~/miniconda/bin/activate gpu_clustering
mamba install -c rapidsai cuml=22.12 cupy -y
```

**3. "Out of memory"**
```bash
# Réduisez le nombre d'échantillons pour UMAP
python lambda_labs_clustering.py --npz-file your_file.npz --max-umap-samples 1000000
```

**4. Upload très lent**
```bash
# Compressez votre .npz si pas déjà fait
python -c "
import numpy as np
data = np.load('your_file.npz')
np.savez_compressed('your_file_compressed.npz', **data)
"
```

### Support

- **Documentation Lambda Labs**: https://docs.lambdalabs.com/
- **RAPIDS cuML**: https://docs.rapids.ai/api/cuml/stable/
- **Issues du code**: Créez un issue sur votre repo GitHub

---

## 🎯 Récapitulatif des commandes

```bash
# 1. Connexion
ssh ubuntu@YOUR_IP

# 2. Setup (une seule fois)
chmod +x lambda_setup.sh && ./lambda_setup.sh

# 3. Activation environnement
source activate_gpu_env.sh

# 4. Clustering
python lambda_labs_clustering.py --npz-file your_file.npz --k 40

# 5. Download résultats (depuis votre machine)
scp -r ubuntu@YOUR_IP:~/lambda_clustering_results/ ./

# 6. Arrêt instance (dashboard web)
```

---

## 💡 Conseils d'optimisation

### Performance

- **Instance A100** : Meilleur rapport qualité/prix pour datasets moyens/gros
- **Sampling UMAP** : 2M samples = bon compromis vitesse/qualité  
- **Skip visualizations** : Utilisez `--skip-viz` pour gagner du temps

### Coûts

- **Monitoring** : Surveillez le temps d'exécution en temps réel
- **Préparation** : Ayez tout prêt avant de lancer l'instance
- **Arrêt automatique** : Configurez un arrêt automatique après X heures

### Qualité

- **Test avec échantillon** : Testez d'abord avec `--max-umap-samples 100000`
- **Multiple k** : Testez différentes valeurs de k (30, 40, 50)
- **Validation croisée** : Comparez les métriques entre différents runs

Bonne chance avec votre clustering ! 🚀 
# Lambda Labs GPU Clustering - Guide Rapide

## 🎯 TL;DR - 5 étapes pour faire du clustering GPU

1. **Créer instance** Lambda Labs (A100 40GB recommandé)
2. **Upload fichiers** : `./upload_to_lambda.sh YOUR_IP your_file.npz`  
3. **Setup environnement** : `./lambda_setup.sh`
4. **Tester** : `python quick_test.py --npz-file your_file.npz`
5. **Clustering** : `python lambda_labs_clustering.py --npz-file your_file.npz`

**Temps total** : ~30-45 min | **Coût estimé** : $2-5

---

## 📋 Fichiers créés

| Fichier | Description |
|---------|-------------|
| `lambda_labs_clustering.py` | Script principal de clustering GPU |
| `lambda_setup.sh` | Setup automatique de l'environnement |
| `quick_test.py` | Test de validation avant clustering |
| `upload_to_lambda.sh` | Upload automatique vers Lambda Labs |
| `requirements_lambda.txt` | Dependencies Python |
| `GUIDE_LAMBDA_LABS.md` | Guide détaillé complet |

---

## ⚡ Workflow rapide

### Étape 1 : Créer instance Lambda Labs
- Aller sur https://cloud.lambdalabs.com/
- Choisir **1x A100 (40GB)** pour la plupart des cas
- Ajouter votre clé SSH
- Lancer l'instance

### Étape 2 : Upload
```bash
# Upload tous les fichiers + votre .npz
chmod +x upload_to_lambda.sh
./upload_to_lambda.sh YOUR_LAMBDA_IP your_combined_features.npz
```

### Étape 3 : Setup (une seule fois)
```bash
# Se connecter et setup
ssh ubuntu@YOUR_LAMBDA_IP
./lambda_setup.sh  # ~10-15 minutes
```

### Étape 4 : Test (optionnel mais recommandé)
```bash
python quick_test.py --npz-file your_file.npz
```

### Étape 5 : Clustering
```bash
source activate_gpu_env.sh
python lambda_labs_clustering.py --npz-file your_file.npz --k 40
```

### Étape 6 : Récupérer résultats
```bash
# Depuis votre machine locale
scp -r ubuntu@YOUR_LAMBDA_IP:~/lambda_clustering_results/ ./
```

### Étape 7 : Arrêter instance ⚠️
- Dashboard Lambda Labs → "Terminate instance"

---

## 📊 Choix d'instance par taille de dataset

| Cells | Instance | GPU | Prix/h | Temps |
|-------|----------|-----|--------|-------|
| < 5M  | 1x A10   | 24GB | $0.75  | 15min |
| 5-20M | 1x A100  | 40GB | $1.10  | 25min |
| > 20M | 1x A100  | 80GB | $1.85  | 40min |

---

## 🔧 Résolution problèmes courants

**"GPU validation failed"**
```bash
nvidia-smi  # Vérifier GPU disponible
```

**"cuML not available"**  
```bash
source ~/miniconda/bin/activate gpu_clustering
mamba install -c rapidsai cuml=22.12 cupy -y
```

**"Out of memory"**
```bash
python lambda_labs_clustering.py --npz-file your_file.npz --max-umap-samples 1000000
```

**Upload lent**
```bash
# Compresser d'abord
python -c "import numpy as np; data=np.load('file.npz'); np.savez_compressed('file_comp.npz', **data)"
```

---

## 📁 Résultats générés

- `clustering_results.csv` - Assignations des clusters avec métadonnées
- `umap_embedding.csv` - Coordonnées UMAP 3D  
- `cluster_centers.csv` - Centres des clusters
- `clustering_metadata.json` - Métriques et paramètres
- `*.png` - Visualisations

---

## 💡 Conseils

### Performance
- **A100 40GB** = meilleur rapport qualité/prix  
- **2M samples** pour UMAP = bon compromis vitesse/qualité
- `--skip-viz` pour accélérer

### Sécurité  
- Utilisez `screen` ou `tmux` pour les longs processus
- Sauvegardez vos résultats avant de terminer l'instance
- **N'oubliez jamais d'arrêter l'instance !**

---

## 🆘 Support

- **Guide détaillé** : `GUIDE_LAMBDA_LABS.md`
- **Test setup** : `python quick_test.py`
- **Lambda Labs** : https://docs.lambdalabs.com/
- **RAPIDS cuML** : https://docs.rapids.ai/

---

## 🚀 Commandes finales

```bash
# 1. Upload tout
./upload_to_lambda.sh YOUR_IP your_file.npz

# 2. Setup + clustering (sur l'instance)
ssh ubuntu@YOUR_IP
./lambda_setup.sh
source activate_gpu_env.sh  
python lambda_labs_clustering.py --npz-file your_file.npz

# 3. Download résultats (local)
scp -r ubuntu@YOUR_IP:~/lambda_clustering_results/ ./
```

**C'est tout !** 🎉 
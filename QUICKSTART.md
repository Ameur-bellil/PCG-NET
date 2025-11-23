cd /home/amer/Work/PCG-NET
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py --model cnn2d --epochs 50 --use_class_weights# Guide de Démarrage Rapide - PCG-NET
## Classification des Sons du Cœur par Réseaux de Neurones

---

## 🚀 Installation Rapide

### Étape 1: Créer l'environnement virtuel
```bash
cd /home/amer/Work/PCG-NET
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
```

### Étape 2: Installer les dépendances
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 📂 Vérification du Dataset

Votre dataset doit être organisé comme suit:
```
heart_sound/
├── train/
│   ├── healthy/    (fichiers .wav)
│   └── unhealthy/  (fichiers .wav)
└── val/
    ├── healthy/    (fichiers .wav)
    └── unhealthy/  (fichiers .wav)
```

---

## 🎯 Entraînement - 3 Méthodes

### Méthode 1: Script Interactif (✨ Recommandé)
```bash
./train.sh
```
Le script vous guidera à travers les options d'entraînement.

### Méthode 2: Ligne de Commande

**CNN 2D (Recommandé pour débuter)**
```bash
python main.py --model cnn2d --feature_type mel_spectrogram --epochs 50 --use_class_weights
```

**CRNN (Capture les dépendances temporelles)**
```bash
python main.py --model crnn --feature_type mel_spectrogram --epochs 50 --use_class_weights
```

**ResNet (Meilleure précision)**
```bash
python main.py --model resnet --feature_type mel_spectrogram --epochs 50 --use_class_weights --learning_rate 0.0005
```

**Avec MFCC au lieu de Mel Spectrogram**
```bash
python main.py --model cnn2d --feature_type mfcc --epochs 50 --use_class_weights
```

### Méthode 3: Notebook Jupyter
```bash
jupyter notebook analysis.ipynb
```

---

## 🔮 Prédiction sur Nouveau Fichier

```bash
python predict.py \
    --audio_file heart_sound/val/healthy/a0007.wav \
    --model_path results/cnn2d_YYYYMMDD_HHMMSS/best_model.pth \
    --model_type cnn2d \
    --feature_type mel_spectrogram
```

---

## 📊 Comparaison des Modèles

Après avoir entraîné plusieurs modèles:
```bash
python compare_models.py --results_dir results
```

---

## 📁 Structure des Résultats

Après entraînement, les résultats se trouvent dans `results/MODEL_TIMESTAMP/`:

```
results/cnn2d_20250123_145030/
├── best_model.pth           # Modèle sauvegardé
├── training_history.json    # Historique complet
├── training_history.png     # Graphiques d'entraînement
├── metrics.json             # Métriques de validation
├── confusion_matrix.png     # Matrice de confusion
├── roc_curve.png           # Courbe ROC
└── config.json             # Configuration utilisée
```

---

## ⚙️ Arguments Disponibles

| Argument | Options | Défaut | Description |
|----------|---------|--------|-------------|
| `--model` | cnn2d, cnn1d, crnn, resnet | cnn2d | Architecture du modèle |
| `--feature_type` | mfcc, mel_spectrogram, combined | mel_spectrogram | Type de features |
| `--batch_size` | entier | 32 | Taille des batchs |
| `--epochs` | entier | 50 | Nombre d'époques |
| `--learning_rate` | float | 0.001 | Taux d'apprentissage |
| `--patience` | entier | 10 | Patience pour early stopping |
| `--use_class_weights` | flag | False | Gestion du déséquilibre |
| `--num_workers` | entier | 4 | Workers pour chargement |

---

## 🎓 Workflow Complet Recommandé

### 1. Exploration du Dataset
```bash
jupyter notebook analysis.ipynb  # Sections 1-4
```

### 2. Test Rapide (5 epochs)
```bash
python main.py --model cnn2d --epochs 5
```

### 3. Entraînement Complet de Plusieurs Modèles
```bash
# CNN 2D
python main.py --model cnn2d --epochs 50 --use_class_weights

# CRNN
python main.py --model crnn --epochs 50 --use_class_weights

# ResNet
python main.py --model resnet --epochs 50 --use_class_weights --learning_rate 0.0005
```

### 4. Comparaison et Analyse
```bash
python compare_models.py
jupyter notebook analysis.ipynb  # Section 8
```

---

## 🛠️ Dépannage

### Problème: Out of Memory (GPU)
**Solution:** Réduire batch_size
```bash
python main.py --model cnn2d --batch_size 16
```

### Problème: Entraînement trop lent
**Solution:** Réduire num_workers
```bash
python main.py --model cnn2d --num_workers 2
```

### Problème: Overfitting
**Solution:** Augmenter patience pour early stopping
```bash
python main.py --model cnn2d --patience 15
```

### Problème: Dataset déséquilibré
**Solution:** Toujours utiliser class weights
```bash
python main.py --model cnn2d --use_class_weights
```

---

## 💡 Conseils pour Meilleurs Résultats

1. ✅ **Toujours utiliser** `--use_class_weights` si le dataset est déséquilibré
2. ✅ **Commencer avec** CNN 2D et mel_spectrogram (configuration la plus stable)
3. ✅ **Utiliser patience=10-15** pour éviter le surapprentissage
4. ✅ **Tester différents learning rates**: 0.001, 0.0005, 0.0001
5. ✅ **Entraîner plusieurs modèles** et comparer les performances

---

## 📝 Checklist pour Rapport/Projet

- [ ] Entraîner au moins 3 modèles différents
- [ ] Générer tous les graphiques (history, confusion matrix, ROC)
- [ ] Comparer les performances avec `compare_models.py`
- [ ] Documenter les hyperparamètres utilisés dans le rapport
- [ ] Analyser les erreurs (faux positifs/négatifs)
- [ ] Exécuter le notebook d'analyse complet
- [ ] Sauvegarder tous les résultats et graphiques
- [ ] Tester la prédiction sur de nouveaux fichiers

---

## 📈 Métriques Importantes pour le Rapport

**Focus sur:**
- **F1-Score** → Le plus important pour données déséquilibrées
- **Sensitivity (Sensibilité)** → Ne pas manquer les cas anormaux (critique en médical!)
- **Specificity (Spécificité)** → Éviter les fausses alarmes
- **ROC-AUC** → Performance globale du modèle

**Pourquoi c'est important:**
- En médical, manquer un cas anormal (faible sensibilité) peut être dangereux
- Trop de fausses alarmes (faible spécificité) perd la confiance des utilisateurs
- F1-Score équilibre precision et recall pour données déséquilibrées

---

## 🎯 Exemples d'Utilisation Avancée

### Entraînement avec tous les paramètres personnalisés
```bash
python main.py \
    --model cnn2d \
    --feature_type mel_spectrogram \
    --batch_size 64 \
    --epochs 100 \
    --learning_rate 0.0001 \
    --patience 15 \
    --use_class_weights \
    --num_workers 4
```

### Test rapide pour debugging
```bash
python main.py --model cnn2d --epochs 2 --batch_size 8
```

### Entraînement avec features combinées
```bash
python main.py --model crnn --feature_type combined --epochs 50
```

---

## 📚 Documentation Complète

- **README.md** → Documentation complète et détaillée
- **analysis.ipynb** → Notebook avec exemples et visualisations
- **Docstrings dans le code** → Chaque fonction est documentée
- **`python SCRIPT.py --help`** → Aide pour chaque script

---

## 🎬 Commandes Essentielles Résumées

```bash
# Installation
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Entraînement rapide
./train.sh

# Entraînement manuel
python main.py --model cnn2d --epochs 50 --use_class_weights

# Prédiction
python predict.py --audio_file FILE.wav --model_path results/.../best_model.pth --model_type cnn2d

# Comparaison
python compare_models.py

# Analyse
jupyter notebook analysis.ipynb
```

---

## 🎉 C'est Parti!

Vous êtes maintenant prêt à entraîner vos modèles de classification des sons cardiaques!

**Première commande recommandée:**
```bash
python main.py --model cnn2d --epochs 50 --use_class_weights
```

**Questions?** Consultez le README.md pour plus de détails.


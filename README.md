# PCG-NET: Classification des Sons du Cœur par Réseaux de Neurones

Projet de classification automatique des sons cardiaques (phonocardiogrammes - PCG) en sons **normaux** ou **anormaux** utilisant le deep learning.

## 📋 Table des Matières

- [Aperçu](#aperçu)
- [Fonctionnalités](#fonctionnalités)
- [Installation](#installation)
- [Structure du Projet](#structure-du-projet)
- [Utilisation](#utilisation)
- [Modèles Disponibles](#modèles-disponibles)
- [Résultats](#résultats)
- [Architecture Technique](#architecture-technique)

## 🎯 Aperçu

Ce projet implémente un système complet de classification des sons cardiaques comprenant:
- Prétraitement des signaux audio
- Extraction de caractéristiques (MFCC, spectrogrammes Mel)
- Plusieurs architectures de réseaux de neurones (CNN 2D, CNN 1D, CRNN, ResNet)
- Évaluation complète avec métriques cliniques

## ✨ Fonctionnalités

### Fonctions Principales
- ✅ Importation et chargement des sons cardiaques
- ✅ Prétraitement (filtrage passe-bande, normalisation)
- ✅ Extraction de features (MFCC, Mel spectrogrammes, features spectrales)
- ✅ Entraînement de modèles de deep learning
- ✅ Classification binaire (Normal/Anormal)
- ✅ Évaluation avec métriques cliniques

### Fonctions Secondaires
- 📊 Visualisation des signaux et features
- 💾 Sauvegarde automatique des meilleurs modèles
- 📈 Génération de rapports et graphiques
- 🔍 Interface de prédiction pour nouveaux sons

## 🚀 Installation

### Prérequis
- Python 3.8+
- CUDA (optionnel, pour GPU)

### Installation des dépendances

```bash
# Créer un environnement virtuel (recommandé)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# Installer les dépendances
pip install -r requirements.txt
```

## 📁 Structure du Projet

```
PCG-NET/
├── heart_sound/           # Dataset
│   ├── train/
│   │   ├── healthy/       # Sons sains (entraînement)
│   │   └── unhealthy/     # Sons anormaux (entraînement)
│   └── val/
│       ├── healthy/       # Sons sains (validation)
│       └── unhealthy/     # Sons anormaux (validation)
├── models/                # Modèles entraînés (généré)
├── results/               # Résultats et graphiques (généré)
├── config.py              # Configuration globale
├── preprocessing.py       # Prétraitement audio
├── dataset.py             # Chargement des données
├── models.py              # Architectures des modèles
├── trainer.py             # Entraînement et évaluation
├── main.py                # Script principal d'entraînement
├── predict.py             # Script de prédiction
├── visualization.py       # Utilitaires de visualisation
├── analysis.ipynb         # Notebook d'analyse
└── requirements.txt       # Dépendances
```

## 💻 Utilisation

### 1. Entraînement d'un Modèle

#### Entraînement basique (CNN 2D avec Mel Spectrogrammes)
```bash
python main.py --model cnn2d --feature_type mel_spectrogram --epochs 50 --batch_size 32
```

#### Entraînement avec poids de classes (pour dataset déséquilibré)
```bash
python main.py --model cnn2d --use_class_weights --epochs 50
```

#### Entraînement avec CRNN
```bash
python main.py --model crnn --feature_type mel_spectrogram --epochs 50 --learning_rate 0.0005
```

#### Tous les arguments disponibles:
```bash
python main.py --help
```

Options principales:
- `--model`: Architecture du modèle (`cnn2d`, `cnn1d`, `crnn`, `resnet`)
- `--feature_type`: Type de features (`mfcc`, `mel_spectrogram`, `combined`)
- `--batch_size`: Taille des batchs (défaut: 32)
- `--epochs`: Nombre d'époques (défaut: 50)
- `--learning_rate`: Taux d'apprentissage (défaut: 0.001)
- `--patience`: Patience pour early stopping (défaut: 10)
- `--use_class_weights`: Utiliser des poids de classes

### 2. Prédiction sur un Nouveau Fichier

```bash
python predict.py \
    --audio_file heart_sound/val/healthy/a0007.wav \
    --model_path models/best_model.pth \
    --model_type cnn2d \
    --feature_type mel_spectrogram
```

### 3. Analyse avec Jupyter Notebook

```bash
jupyter notebook analysis.ipynb
```

Le notebook contient:
- Exploration du dataset
- Visualisation des signaux
- Comparaison des classes
- Analyse des features
- Exemples d'entraînement et d'évaluation

## 🧠 Modèles Disponibles

### 1. CNN 2D
- Convolutions 2D sur spectrogrammes
- Idéal pour Mel spectrogrammes
- Architecture: 4 blocs convolutionnels + GAP + FC
- ~500K paramètres

### 2. CNN 1D
- Convolutions 1D sur séquences temporelles
- Adapté aux signaux bruts ou MFCC
- Architecture: 4 couches convolutionnelles + GAP + FC
- ~400K paramètres

### 3. CRNN (CNN + LSTM)
- Combinaison CNN pour features + LSTM pour séquences
- Capture les dépendances temporelles longues
- Bidirectionnel LSTM
- ~600K paramètres

### 4. ResNet
- Architecture résiduelle type ResNet
- Plus profonde avec skip connections
- Meilleure convergence
- ~2M paramètres

## 📊 Résultats

Les résultats d'entraînement incluent:

### Métriques d'Évaluation
- ✅ **Accuracy**: Précision globale
- ✅ **Precision**: Précision par classe
- ✅ **Recall/Sensitivity**: Rappel/Sensibilité
- ✅ **Specificity**: Spécificité
- ✅ **F1-Score**: Score F1
- ✅ **ROC-AUC**: Aire sous la courbe ROC

### Visualisations Générées
- 📈 Courbes d'entraînement (Loss/Accuracy)
- 📊 Matrice de confusion
- 📉 Courbe ROC
- 🎵 Spectrogrammes et features

### Structure des Résultats
```
results/
└── cnn2d_20231123_145030/
    ├── best_model.pth           # Meilleur modèle
    ├── training_history.json    # Historique d'entraînement
    ├── training_history.png     # Graphiques d'entraînement
    ├── metrics.json             # Métriques finales
    ├── confusion_matrix.png     # Matrice de confusion
    ├── roc_curve.png            # Courbe ROC
    └── config.json              # Configuration utilisée
```

## 🏗️ Architecture Technique

### Pipeline de Traitement

```
Audio WAV → Prétraitement → Extraction Features → Modèle → Classification
     ↓              ↓                ↓                ↓           ↓
  22050 Hz    Filtrage         MFCC/Mel Spec    CNN/CRNN    Normal/Anormal
             Normalisation      (128x216)
```

### Prétraitement
1. **Chargement**: Librosa (22050 Hz, 5 secondes)
2. **Filtrage**: Passe-bande (25-400 Hz) - fréquences cardiaques
3. **Normalisation**: Amplitude [-1, 1]
4. **Padding/Truncation**: Longueur fixe

### Extraction de Features
- **MFCC**: 40 coefficients + delta + delta-delta
- **Mel Spectrogram**: 128 bandes mel
- **Features spectrales**: Centroid, Rolloff, Contrast
- **Chroma**: 12 bins chromatiques

### Entraînement
- **Loss**: Cross-Entropy (avec poids optionnels)
- **Optimizer**: Adam
- **Learning Rate Scheduling**: ReduceLROnPlateau
- **Early Stopping**: Patience configurable
- **Data Augmentation**: À implémenter

## 📈 Méthodes d'Évaluation

Le système utilise des métriques standard et cliniques:

| Métrique | Description | Importance Clinique |
|----------|-------------|---------------------|
| **Accuracy** | Précision globale | Générale |
| **Sensitivity** | Vrais positifs détectés | ⭐⭐⭐ Critique (ne pas manquer de cas anormaux) |
| **Specificity** | Vrais négatifs détectés | ⭐⭐ Important (éviter fausses alarmes) |
| **F1-Score** | Équilibre Precision/Recall | ⭐⭐⭐ Critique pour données déséquilibrées |
| **ROC-AUC** | Performance globale du classifieur | ⭐⭐ Évaluation comparative |

## 🎓 Utilisation Académique

### Pour un Rapport/Présentation

1. **Exécuter l'analyse complète**:
```bash
# Entraîner plusieurs modèles
python main.py --model cnn2d --epochs 50 --use_class_weights
python main.py --model crnn --epochs 50 --use_class_weights
python main.py --model resnet --epochs 50 --use_class_weights
```

2. **Générer les visualisations** via le notebook `analysis.ipynb`

3. **Compiler les résultats** depuis le dossier `results/`

### Livrables Inclus
- ✅ Code Python complet et commenté
- ✅ Notebook Jupyter d'analyse
- ✅ Modèles entraînés (.pth)
- ✅ Rapports automatiques (JSON)
- ✅ Visualisations (PNG haute résolution)

## 🔧 Configuration Avancée

Modifier `config.py` pour ajuster:
- Taux d'échantillonnage
- Durée des segments
- Paramètres MFCC/Mel
- Batch size, epochs, learning rate
- Chemins des données

## 📝 Citations

Si vous utilisez ce code pour vos recherches, veuillez citer:

```
PCG-NET: Heart Sound Classification using Deep Learning
[Votre Nom], 2025
```

## 📄 Licence

Ce projet est à usage éducatif et académique.

## 🤝 Contribution

Améliorations possibles:
- [ ] Data augmentation (pitch shift, time stretch, noise)
- [ ] Transfer learning avec modèles pré-entraînés
- [ ] Ensemble learning
- [ ] Interface Streamlit/Gradio
- [ ] Support multi-classes (différents types d'anomalies)
- [ ] API REST pour déploiement

## 📞 Support

Pour questions ou problèmes, ouvrir une issue sur le repository.

---

**Note**: Ce projet utilise des données PhysioNet/Heart Sound Dataset. Assurez-vous de respecter les conditions d'utilisation des données.


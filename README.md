# PCG-NET: Classification des Sons du Cœur par RNN (Réseau de Neurones Récurrent)

Projet de classification automatique des sons cardiaques (phonocardiogrammes - PCG) en sons **normaux** ou **anormaux** utilisant un Réseau de Neurones Récurrent (RNN).

> **⚠️ Note Importante**: Ce projet utilise **un modèle RNN** pour la classification. Les autres architectures (CNN2D, CNN1D, CRNN, ResNet) ont été retirées pour se concentrer sur l'apprentissage des réseaux de neurones récurrents.

---

## 📋 Table des Matières

- [Aperçu](#-aperçu)
- [Installation Rapide](#-installation-rapide)
- [Utilisation](#-utilisation)
- [Architecture RNN](#-architecture-rnn)
- [Structure du Projet](#-structure-du-projet)
- [Résultats et Métriques](#-résultats-et-métriques)
- [Guide Avancé](#-guide-avancé)
- [Dépannage](#-dépannage)

---

## 🎯 Aperçu

Ce projet implémente un système complet de classification des sons cardiaques comprenant:
- ✅ Prétraitement des signaux audio (filtrage, normalisation)
- ✅ Extraction de caractéristiques (MFCC, spectrogrammes Mel)
- ✅ **Architecture RNN bidirectionnelle** pour capturer les dépendances temporelles
- ✅ Évaluation complète avec métriques cliniques
- ✅ Visualisations automatiques (courbes, matrices, ROC)
- ✅ Interface de prédiction pour nouveaux sons

### Pourquoi un RNN ?

Les RNN (Recurrent Neural Networks) sont particulièrement adaptés aux sons cardiaques car:
- 🔄 Capturent les **dépendances temporelles** dans les séquences audio
- 🎵 Traitent naturellement les **données séquentielles** (sons)
- 🔁 Version **bidirectionnelle** → contexte avant ET après
- 💡 Architecture plus simple que les CNN hybrides

---

## 🚀 Installation Rapide

### Prérequis
- Python 3.8+
- CUDA (optionnel, pour GPU)

### Étape 1: Créer l'environnement virtuel
```bash
cd /home/amer/Work/PCG-NET
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows
```

### Étape 2: Installer les dépendances
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Étape 3: Vérifier le dataset
Votre dataset doit être organisé comme suit:
```
heart_sound/
├── train/
│   ├── healthy/    (fichiers .wav des sons sains)
│   └── unhealthy/  (fichiers .wav des sons anormaux)
└── val/
    ├── healthy/    (fichiers .wav des sons sains)
    └── unhealthy/  (fichiers .wav des sons anormaux)
```

---

## 💻 Utilisation

### 🎯 Entraînement du Modèle

#### Méthode 1: Script Interactif (✨ Recommandé pour débutants)
```bash
chmod +x train.sh
./train.sh
```
Le script vous guidera à travers les options d'entraînement.

#### Méthode 2: Ligne de Commande

**Entraînement standard (Recommandé)**
```bash
python main.py --epochs 50 --use_class_weights
```

**Avec MFCC au lieu de Mel Spectrogram**
```bash
python main.py --feature_type mfcc --epochs 50 --use_class_weights
```

**Entraînement rapide pour test**
```bash
python main.py --epochs 10 --batch_size 16
```

**Entraînement personnalisé**
```bash
python main.py \
    --feature_type mel_spectrogram \
    --batch_size 64 \
    --epochs 100 \
    --learning_rate 0.0001 \
    --patience 15 \
    --use_class_weights \
    --num_workers 4
```

#### Méthode 3: Notebook Jupyter
```bash
jupyter notebook analysis.ipynb
```

### 🔮 Prédiction sur Nouveau Fichier

```bash
python predict.py \
    --audio_file heart_sound/val/healthy/a0007.wav \
    --model_path results/rnn_20251124_145030/best_model.pth \
    --model_type rnn \
    --feature_type mel_spectrogram
```

### ⚙️ Arguments Disponibles

| Argument | Options | Défaut | Description |
|----------|---------|--------|-------------|
| `--feature_type` | mfcc, mel_spectrogram, combined | mel_spectrogram | Type de features à extraire |
| `--batch_size` | entier | 32 | Taille des batchs |
| `--epochs` | entier | 50 | Nombre d'époques d'entraînement |
| `--learning_rate` | float | 0.001 | Taux d'apprentissage |
| `--patience` | entier | 10 | Patience pour early stopping |
| `--use_class_weights` | flag | False | Utiliser des poids de classes (recommandé!) |
| `--num_workers` | entier | 4 | Workers pour chargement parallèle |

**Aide complète:**
```bash
python main.py --help
```

---

## 🧠 Architecture RNN

### Spécifications du Modèle

```
Input (Spectrogram/MFCC)
    ↓
RNN Bidirectionnel (2 couches)
  • Hidden Size: 128
  • Dropout: 0.5
  • Activation: tanh
    ↓
Dernière sortie temporelle
    ↓
Fully Connected (128 → 64)
    ↓
Dropout (0.5)
    ↓
Fully Connected (64 → 2)
    ↓
Softmax → [Healthy, Unhealthy]
```

### Paramètres par Défaut

- **Type:** RNN Vanilla (pas LSTM/GRU)
- **Hidden Size:** 128 neurones
- **Nombre de couches:** 2
- **Bidirectionnel:** Oui (traite la séquence dans les deux sens)
- **Dropout:** 0.5 (régularisation)
- **Activation:** tanh (activation standard RNN)
- **Sortie:** 2 classes (healthy/unhealthy)

### Gestion des Entrées

Le RNN accepte automatiquement différents formats:
- **4D** (batch, channels, freq, time) → Spectrogrammes Mel
- **3D** (batch, channels, time) → Séquences MFCC

### Personnalisation dans `config.py`

```python
# RNN specific parameters
RNN_HIDDEN_SIZE = 128      # Taille des couches cachées (64, 128, 256)
RNN_NUM_LAYERS = 2         # Nombre de couches (1, 2, 3, 4)
RNN_DROPOUT = 0.5          # Dropout (0.3, 0.5, 0.7)
RNN_BIDIRECTIONAL = True   # Bidirectionnel (True/False)
```

Après modification, réentraînez:
```bash
python main.py --epochs 50 --use_class_weights
```

---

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
├── results/               # Résultats d'entraînement (généré)
├── models/                # Modèles sauvegardés (généré)
├── __pycache__/           # Cache Python
│
├── config.py              # ⚙️ Configuration globale (RNN parameters)
├── models.py              # 🧠 Architecture RNN
├── trainer.py             # 🎓 Entraînement et évaluation
├── dataset.py             # 📊 Chargement des données
├── preprocessing.py       # 🔧 Prétraitement audio
├── main.py                # 🚀 Script principal d'entraînement
├── predict.py             # 🔮 Script de prédiction
├── visualization.py       # 📈 Visualisations
├── utils.py               # 🛠️ Utilitaires
│
├── train.sh               # 📜 Script d'entraînement interactif
├── analysis.ipynb         # 📓 Notebook d'analyse
├── requirements.txt       # 📦 Dépendances Python
└── README.md              # 📖 Ce fichier
```

### Résultats Générés

Après entraînement, les résultats se trouvent dans `results/rnn_TIMESTAMP/`:

```
results/rnn_20251124_145030/
├── best_model.pth           # ✅ Meilleur modèle RNN sauvegardé
├── training_history.json    # 📊 Historique complet (loss, acc par epoch)
├── training_history.png     # 📈 Graphiques d'entraînement
├── metrics.json             # 🎯 Métriques de validation
├── confusion_matrix.png     # 📊 Matrice de confusion
├── roc_curve.png           # 📉 Courbe ROC
└── config.json             # ⚙️ Configuration utilisée
```

---

## 📊 Résultats et Métriques

### Pipeline de Traitement

```
Audio WAV (22050 Hz, 5s)
    ↓
Prétraitement
  • Filtrage passe-bande (25-400 Hz)
  • Normalisation [-1, 1]
    ↓
Extraction Features
  • Mel Spectrogram (128 bandes)
  • ou MFCC (40 coefficients)
    ↓
RNN Bidirectionnel
  • 2 couches, hidden=128
  • Capture dépendances temporelles
    ↓
Classification
  • Healthy / Unhealthy
```

### Métriques d'Évaluation

Le système utilise des métriques standard et cliniques:

| Métrique | Description | Importance Clinique |
|----------|-------------|---------------------|
| **Accuracy** | Précision globale | ⭐ Générale |
| **Precision** | Précision par classe | ⭐⭐ Important |
| **Recall/Sensitivity** | Vrais positifs détectés | ⭐⭐⭐ **CRITIQUE** (ne pas manquer de cas anormaux) |
| **Specificity** | Vrais négatifs détectés | ⭐⭐ Important (éviter fausses alarmes) |
| **F1-Score** | Équilibre Precision/Recall | ⭐⭐⭐ **CRITIQUE** pour données déséquilibrées |
| **ROC-AUC** | Aire sous la courbe ROC | ⭐⭐ Évaluation comparative |

### Pourquoi ces métriques sont importantes ?

**En contexte médical:**
- ❗ **Sensitivity élevée** → Ne pas manquer un cas anormal (peut être dangereux!)
- ⚠️ **Specificity élevée** → Éviter les fausses alarmes (perte de confiance)
- ⚖️ **F1-Score** → Équilibre les deux pour datasets déséquilibrés

**Visualisations Générées:**
- 📈 Courbes d'entraînement (Loss/Accuracy par epoch)
- 📊 Matrice de confusion (TP, TN, FP, FN)
- 📉 Courbe ROC (performance du classifieur)
- 🎵 Spectrogrammes et features audio

---

## 🎓 Guide Avancé

### Workflow Complet Recommandé

#### 1. Exploration du Dataset
```bash
jupyter notebook analysis.ipynb  # Sections 1-4: exploration
```

#### 2. Test Rapide (validation du code)
```bash
python main.py --epochs 5
```

#### 3. Entraînement Complet
```bash
python main.py --epochs 50 --use_class_weights
```

#### 4. Analyse des Résultats
```bash
jupyter notebook analysis.ipynb  # Section 8: évaluation
```

### Expérimentation avec Hyperparamètres

**Test de différents learning rates:**
```bash
python main.py --learning_rate 0.001 --epochs 50 --use_class_weights
python main.py --learning_rate 0.0005 --epochs 50 --use_class_weights
python main.py --learning_rate 0.0001 --epochs 50 --use_class_weights
```

**Test de différents batch sizes:**
```bash
python main.py --batch_size 16 --epochs 50 --use_class_weights
python main.py --batch_size 32 --epochs 50 --use_class_weights
python main.py --batch_size 64 --epochs 50 --use_class_weights
```

**Test de différentes features:**
```bash
python main.py --feature_type mel_spectrogram --epochs 50 --use_class_weights
python main.py --feature_type mfcc --epochs 50 --use_class_weights
python main.py --feature_type combined --epochs 50 --use_class_weights
```

### Modification de l'Architecture RNN

Éditez `config.py` pour ajuster:

```python
# Test 1: RNN plus simple
RNN_HIDDEN_SIZE = 64
RNN_NUM_LAYERS = 1

# Test 2: Configuration standard (défaut)
RNN_HIDDEN_SIZE = 128
RNN_NUM_LAYERS = 2

# Test 3: RNN plus complexe
RNN_HIDDEN_SIZE = 256
RNN_NUM_LAYERS = 3
```

### Conseils pour Meilleurs Résultats

1. ✅ **Toujours utiliser** `--use_class_weights` si le dataset est déséquilibré
2. ✅ **Commencer avec** mel_spectrogram (plus stable que MFCC)
3. ✅ **Patience = 10-15** évite le surapprentissage (early stopping)
4. ✅ **Tester plusieurs learning rates** (0.001, 0.0005, 0.0001)
5. ✅ **Surveiller les courbes** d'entraînement (overfitting?)
6. ✅ **Focus sur F1-Score et Sensitivity** pour application médicale

---

## 🛠️ Dépannage

### Problème: Out of Memory (GPU)
**Symptôme:** `RuntimeError: CUDA out of memory`
**Solution:** Réduire batch_size
```bash
python main.py --batch_size 16  # ou 8
```

### Problème: Entraînement trop lent
**Symptôme:** Chargement de données lent
**Solution:** Réduire num_workers
```bash
python main.py --num_workers 2  # ou 0
```

### Problème: Overfitting
**Symptôme:** Train acc élevée mais val acc faible
**Solution:** 
```bash
# Augmenter patience
python main.py --patience 15

# Ou modifier dropout dans config.py
RNN_DROPOUT = 0.7  # augmenter dropout
```

### Problème: Underfitting
**Symptôme:** Train acc et val acc toutes deux faibles
**Solution:**
```bash
# Plus d'epochs
python main.py --epochs 100

# Ou augmenter la capacité du modèle dans config.py
RNN_HIDDEN_SIZE = 256
RNN_NUM_LAYERS = 3
```

### Problème: Dataset déséquilibré
**Symptôme:** Modèle prédit toujours la même classe
**Solution:** Toujours utiliser class weights
```bash
python main.py --use_class_weights
```

### Problème: Gradient vanishing
**Symptôme:** Loss ne diminue pas
**Solution:** Considérer LSTM/GRU au lieu de RNN vanilla
```python
# Dans models.py, remplacer nn.RNN par:
self.rnn = nn.LSTM(...)  # ou nn.GRU(...)
```

---

## 📝 Checklist pour Rapport/Projet Académique

### Avant de commencer
- [ ] Environnement virtuel créé et activé
- [ ] Dépendances installées (`pip install -r requirements.txt`)
- [ ] Dataset correctement organisé (train/val, healthy/unhealthy)
- [ ] Exploration du dataset (statistiques, exemples)

### Expérimentation
- [ ] Entraîner le modèle RNN avec configuration de base
- [ ] Tester différents hyperparamètres (LR, batch size, epochs)
- [ ] Tester différentes features (MFCC vs Mel Spectrogram)
- [ ] Comparer les résultats et sélectionner le meilleur modèle
- [ ] Utiliser class weights pour gérer le déséquilibre

### Résultats
- [ ] Générer tous les graphiques (history, confusion matrix, ROC)
- [ ] Sauvegarder les métriques (accuracy, precision, recall, F1, AUC)
- [ ] Analyser les erreurs (faux positifs/négatifs)
- [ ] Tester la prédiction sur de nouveaux fichiers

### Documentation
- [ ] Documenter les hyperparamètres testés
- [ ] Expliquer le choix du meilleur modèle
- [ ] Inclure les visualisations dans le rapport
- [ ] Discuter les limites et améliorations possibles
- [ ] Exécuter le notebook d'analyse complet

### Livrables
- [ ] Code source complet et commenté
- [ ] Modèle entraîné (.pth)
- [ ] Graphiques et visualisations (PNG haute résolution)
- [ ] Rapport avec résultats et analyse
- [ ] README avec instructions d'utilisation

---

## 🎯 Exemples de Commandes Rapides

```bash
# Installation complète
python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt

# Entraînement rapide (test)
python main.py --epochs 10 --batch_size 16

# Entraînement standard (recommandé)
python main.py --epochs 50 --use_class_weights

# Entraînement optimisé
python main.py --epochs 100 --batch_size 64 --learning_rate 0.0001 --patience 15 --use_class_weights

# Prédiction
python predict.py --audio_file heart_sound/val/healthy/a0007.wav --model_path results/rnn_*/best_model.pth --model_type rnn

# Analyse
jupyter notebook analysis.ipynb

# Aide
python main.py --help
```

---

## 🔧 Configuration Avancée

### Fichier `config.py`

Paramètres modifiables:

```python
# Audio parameters
SAMPLE_RATE = 22050        # Taux d'échantillonnage
DURATION = 5               # Durée des segments (secondes)

# Feature extraction
N_MFCC = 40               # Nombre de coefficients MFCC
N_MELS = 128              # Nombre de bandes Mel
N_FFT = 2048              # Taille FFT
HOP_LENGTH = 512          # Hop length pour STFT

# Model parameters
BATCH_SIZE = 32           # Taille des batchs
EPOCHS = 50               # Nombre d'époques
LEARNING_RATE = 0.001     # Taux d'apprentissage
EARLY_STOPPING_PATIENCE = 10  # Patience early stopping

# RNN specific
RNN_HIDDEN_SIZE = 128     # Taille couches cachées
RNN_NUM_LAYERS = 2        # Nombre de couches
RNN_DROPOUT = 0.5         # Dropout
RNN_BIDIRECTIONAL = True  # Bidirectionnel
```

---

## 🤝 Améliorations Futures Possibles

### Améliorations du Modèle
- [ ] Remplacer RNN vanilla par LSTM ou GRU (meilleur gradient flow)
- [ ] Ajouter un mécanisme d'attention (focus sur temps importants)
- [ ] Tester différentes architectures (hidden size, layers)
- [ ] Implémenter ensemble learning (moyenne de plusieurs modèles)

### Améliorations des Données
- [ ] Data augmentation (pitch shift, time stretch, noise)
- [ ] Augmenter la taille du dataset
- [ ] Équilibrer les classes (sursampling/downsampling)
- [ ] Features engineering avancées

### Améliorations Système
- [ ] Interface Streamlit/Gradio pour démo
- [ ] API REST pour déploiement
- [ ] Support multi-classes (différents types d'anomalies)
- [ ] Export ONNX pour production
- [ ] Optimisation pour edge devices

---

## 📚 Ressources et Références

### Dataset
- **PhysioNet/Heart Sound Database** 
- Source: https://www.kaggle.com/datasets/swapnilpanda/heart-sound-database

### Documentation Technique
- **PyTorch RNN**: https://pytorch.org/docs/stable/generated/torch.nn.RNN.html
- **Librosa**: https://librosa.org/doc/latest/index.html
- **Scikit-learn Metrics**: https://scikit-learn.org/stable/modules/model_evaluation.html

### Articles Scientifiques
- Classification of Heart Sound Using RNN
- Deep Learning for Heart Sound Analysis
- PCG Signal Processing Techniques

---

## 📄 Licence

Ce projet est à usage éducatif et académique.

---

## 📞 Support

Pour questions ou problèmes:
- Consulter ce README
- Vérifier les messages d'erreur dans le terminal
- Tester avec un petit nombre d'epochs d'abord (`--epochs 5`)
- Utiliser le notebook `analysis.ipynb` pour debugging

---

## 🎉 Commencez Maintenant!

**Première commande recommandée:**
```bash
python main.py --epochs 50 --use_class_weights
```

Bonne chance avec votre projet de classification des sons cardiaques! 🫀🎵

---

**Dernière mise à jour:** 24 novembre 2025  
**Version:** RNN-Only v1.0

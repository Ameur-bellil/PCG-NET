# Heart Sound Classification Pipeline

This project implements a deep learning pipeline for classifying heart sounds as healthy or unhealthy using Bidirectional LSTM networks.

## Project Structure

```
PCG-NET/
├── config.py                 # Configuration parameters
├── data_loader.py           # Data loading and preprocessing
├── model.py                 # Model architecture definition
├── train.py                 # Training pipeline
├── predict.py               # Inference pipeline
├── evaluate.py              # Evaluation utilities
├── visualize.py             # Audio visualization tools
├── requirements.txt         # Python dependencies
├── heart_sound/            # Dataset directory
│   ├── train/
│   │   ├── healthy/
│   │   └── unhealthy/
│   └── val/
│       ├── healthy/
│       └── unhealthy/
└── venv/                   # Virtual environment
```

## Setup

### 1. Activate Virtual Environment

```bash
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

```bash
python train.py
```

This will:
- Load and preprocess the audio data
- Extract MFCC features
- Train the Bidirectional LSTM model
- Save the best model to `best_model.keras`

### Making Predictions

```bash
python predict.py <audio_file_path>
```

Example:
```bash
python predict.py heart_sound/train/healthy/a0007.wav
```

### Evaluating the Model

```bash
python evaluate.py
```

This generates:
- Classification report
- Confusion matrix
- ROC curve
- Training history plots

### Visualizing Audio

```bash
python visualize.py <audio_file_path>
```

Example:
```bash
python visualize.py heart_sound/train/healthy/a0007.wav
```

This creates:
- Waveform plot
- Frequency spectrum
- Spectrogram
- MFCC visualization

## Model Architecture

- **Input**: MFCC features (25 coefficients)
- **Architecture**:
  - Bidirectional LSTM (128 units)
  - Dense layers (128, 64, 32, 32, 32)
  - Dropout layers (0.4)
  - Output layer (2 units, sigmoid activation)
- **Loss**: Binary Focal Crossentropy
- **Optimizer**: Adamax
- **Metrics**: AUC, Precision, Recall

## Configuration

Edit `config.py` to modify:
- Dataset paths
- Audio processing parameters
- Model training parameters
- Class weights

## Features

- MFCC feature extraction
- Class imbalance handling
- Early stopping and model checkpointing
- Comprehensive evaluation metrics
- Audio visualization tools
- Modular pipeline design

## Requirements

- Python 3.7+
- TensorFlow 2.x
- librosa
- scikit-learn
- numpy
- pandas
- matplotlib
- seaborn

## License

This project is for educational and research purposes.


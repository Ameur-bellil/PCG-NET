"""
Configuration file for heart sound classification project - RNN ONLY
"""
import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'heart_sound')
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
VAL_DIR = os.path.join(DATA_DIR, 'val')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

# Create directories if they don't exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Audio parameters
SAMPLE_RATE = 22050
DURATION = 5  # seconds
MAX_LENGTH = SAMPLE_RATE * DURATION

# Feature extraction parameters
N_MFCC = 40
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128

# Model parameters - RNN ONLY
MODEL_NAME = 'rnn'  # Only RNN is supported
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 10

# RNN specific parameters
RNN_HIDDEN_SIZE = 128
RNN_NUM_LAYERS = 2
RNN_DROPOUT = 0.5
RNN_BIDIRECTIONAL = True

# Classes
CLASSES = ['healthy', 'unhealthy']
NUM_CLASSES = len(CLASSES)

# Device
DEVICE = 'cuda'  # will be set dynamically in code

"""
Data loading and preprocessing utilities for heart sound classification
"""

import os
import fnmatch
import numpy as np
import librosa
from config import SAMPLE_RATE, MAX_SOUND_CLIP_DURATION, N_MFCC


def load_file_data(folder, file_names, duration=MAX_SOUND_CLIP_DURATION, sr=SAMPLE_RATE, augment=False, augment_factor=2):
    """
    Load audio files and extract MFCC features
    
    Args:
        folder: Directory path containing audio files
        file_names: List of file names to load
        duration: Maximum duration in seconds
        sr: Sample rate for audio loading
        augment: Whether to apply data augmentation
        augment_factor: Number of augmented versions per file (if augment=True)

    Returns:
        List of MFCC features for each audio file
    """
    input_length = sr * duration
    data = []
    
    for file_name in file_names:
        try:
            sound_file = folder + file_name
            
            # Load with librosa
            X, sr = librosa.load(sound_file, sr=sr, duration=duration, res_type='kaiser_fast') 
            dur = librosa.get_duration(y=X, sr=sr)
            
            # Pad audio if too short
            if round(dur) < duration:
                X = librosa.util.fix_length(data=X, size=input_length)
            
            # Original audio
            mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sr, n_mfcc=N_MFCC).T, axis=0)
            feature = np.array(mfccs).reshape([-1, 1])
            data.append(feature)

            # Data augmentation (if enabled)
            if augment:
                from data_augmentation import augment_audio

                for i in range(augment_factor):
                    # Apply random augmentation
                    X_aug = augment_audio(X.copy(), sr, augmentation_type='random')

                    # Ensure consistent length
                    if len(X_aug) < input_length:
                        X_aug = librosa.util.fix_length(data=X_aug, size=input_length)
                    elif len(X_aug) > input_length:
                        X_aug = X_aug[:input_length]

                    # Extract MFCC from augmented audio
                    mfccs_aug = np.mean(librosa.feature.mfcc(y=X_aug, sr=sr, n_mfcc=N_MFCC).T, axis=0)
                    feature_aug = np.array(mfccs_aug).reshape([-1, 1])
                    data.append(feature_aug)

        except Exception as e:
            print(f"Error encountered while parsing file: {file_name} | {str(e)}")
            continue  # skip to next file if error

    return data


def load_dataset(train_healthy_path, train_unhealthy_path, 
                 val_healthy_path, val_unhealthy_path,
                 augment_unhealthy=True, augment_factor=3):
    """
    Load complete dataset with training and validation splits
    
    Args:
        train_healthy_path: Path to training healthy samples
        train_unhealthy_path: Path to training unhealthy samples
        val_healthy_path: Path to validation healthy samples
        val_unhealthy_path: Path to validation unhealthy samples
        augment_unhealthy: Whether to augment unhealthy samples (minority class)
        augment_factor: Number of augmented versions per unhealthy file

    Returns:
        Tuple of (x_train, y_train, x_val, y_val)
    """
    print("Loading training data...")
    
    # Load training healthy (no augmentation for majority class)
    healthy_files = fnmatch.filter(os.listdir(train_healthy_path), '*.wav')
    healthy_sounds = load_file_data(
        folder=train_healthy_path, 
        file_names=healthy_files, 
        duration=MAX_SOUND_CLIP_DURATION,
        augment=False  # No augmentation for healthy
    )
    healthy_labels = [0 for _ in healthy_sounds]

    # Load training unhealthy WITH AUGMENTATION (minority class)
    unhealthy_files = fnmatch.filter(os.listdir(train_unhealthy_path), '*.wav')

    if augment_unhealthy:
        print(f"🔊 Applying data augmentation to unhealthy samples...")
        print(f"   Each unhealthy file will generate {augment_factor + 1} samples (1 original + {augment_factor} augmented)")

    unhealthy_sounds = load_file_data(
        folder=train_unhealthy_path,
        file_names=unhealthy_files, 
        duration=MAX_SOUND_CLIP_DURATION,
        augment=augment_unhealthy,
        augment_factor=augment_factor
    )
    unhealthy_labels = [1 for _ in unhealthy_sounds]
    
    if augment_unhealthy:
        original_count = len(unhealthy_files)
        augmented_count = len(unhealthy_sounds)
        print(f"✅ Unhealthy samples: {original_count} → {augmented_count} (x{augmented_count/original_count:.1f} increase)")

    print("Loading validation data...")
    
    # Load validation data (NO augmentation)
    val_healthy_files = fnmatch.filter(os.listdir(val_healthy_path), '*.wav')
    val_healthy_sounds = load_file_data(
        folder=val_healthy_path,
        file_names=val_healthy_files, 
        duration=MAX_SOUND_CLIP_DURATION,
        augment=False
    )
    val_healthy_labels = [0 for _ in val_healthy_sounds]
    
    val_unhealthy_files = fnmatch.filter(os.listdir(val_unhealthy_path), '*.wav')
    val_unhealthy_sounds = load_file_data(
        folder=val_unhealthy_path,
        file_names=val_unhealthy_files, 
        duration=MAX_SOUND_CLIP_DURATION,
        augment=False
    )
    val_unhealthy_labels = [1 for _ in val_unhealthy_sounds]
    
    # Concatenate data
    x_train = np.concatenate((healthy_sounds, unhealthy_sounds))
    y_train = np.concatenate((healthy_labels, unhealthy_labels))
    
    x_val = np.concatenate((val_healthy_sounds, val_unhealthy_sounds))
    y_val = np.concatenate((val_healthy_labels, val_unhealthy_labels))
    
    print(f"Training samples: {len(y_train)} (Healthy: {len(healthy_labels)}, Unhealthy: {len(unhealthy_labels)})")
    print(f"Validation samples: {len(y_val)} (Healthy: {len(val_healthy_labels)}, Unhealthy: {len(val_unhealthy_labels)})")

    # Calculate class balance
    train_unhealthy_ratio = len(unhealthy_labels) / len(y_train) * 100
    print(f"📊 Training set balance: {train_unhealthy_ratio:.1f}% unhealthy (improved from ~20%)")

    return x_train, y_train, x_val, y_val

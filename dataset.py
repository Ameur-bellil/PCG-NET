"""
Dataset class for heart sound classification
"""
import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from preprocessing import AudioPreprocessor, FeatureExtractor
from tqdm import tqdm


class HeartSoundDataset(Dataset):
    """PyTorch Dataset for heart sound classification"""

    def __init__(self, data_dir, feature_type='mel_spectrogram', sample_rate=22050,
                 duration=5, n_mfcc=40, n_mels=128, transform=None, cache_features=True):
        """
        Args:
            data_dir: Directory containing 'healthy' and 'unhealthy' subdirectories
            feature_type: Type of features to extract ('mfcc', 'mel_spectrogram', 'combined')
            cache_features: Whether to cache extracted features in memory
        """
        self.data_dir = data_dir
        self.feature_type = feature_type
        self.transform = transform
        self.cache_features = cache_features

        # Initialize preprocessor and feature extractor
        self.preprocessor = AudioPreprocessor(sample_rate=sample_rate, duration=duration)
        self.feature_extractor = FeatureExtractor(
            sample_rate=sample_rate,
            n_mfcc=n_mfcc,
            n_mels=n_mels
        )

        # Load file paths and labels
        self.file_paths = []
        self.labels = []
        self._load_file_list()

        # Cache for features
        self.feature_cache = {} if cache_features else None

    def _load_file_list(self):
        """Load all audio file paths and their labels"""
        for label_idx, class_name in enumerate(['healthy', 'unhealthy']):
            class_dir = os.path.join(self.data_dir, class_name)
            if not os.path.exists(class_dir):
                print(f"Warning: Directory {class_dir} does not exist")
                continue

            for file_name in os.listdir(class_dir):
                if file_name.endswith('.wav'):
                    file_path = os.path.join(class_dir, file_name)
                    self.file_paths.append(file_path)
                    self.labels.append(label_idx)

        print(f"Loaded {len(self.file_paths)} files from {self.data_dir}")
        print(f"Class distribution - Healthy: {self.labels.count(0)}, Unhealthy: {self.labels.count(1)}")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        label = self.labels[idx]

        # Check cache first
        if self.cache_features and idx in self.feature_cache:
            features = self.feature_cache[idx]
        else:
            # Preprocess audio
            audio = self.preprocessor.preprocess(file_path)
            if audio is None:
                # Return zeros if audio loading failed
                features = np.zeros((128, 216))  # Default shape
            else:
                # Extract features
                features = self.feature_extractor.extract_all_features(audio, self.feature_type)

            # Cache if enabled
            if self.cache_features:
                self.feature_cache[idx] = features

        # Convert to tensor
        features = torch.FloatTensor(features)

        # Add channel dimension if needed (for CNN)
        if len(features.shape) == 2:
            features = features.unsqueeze(0)  # (1, freq, time)

        # Apply transforms if any
        if self.transform:
            features = self.transform(features)

        label = torch.LongTensor([label])[0]

        return features, label


def get_data_loaders(train_dir, val_dir, batch_size=32, feature_type='mel_spectrogram',
                     sample_rate=22050, duration=5, num_workers=4):
    """
    Create train and validation data loaders

    Returns:
        train_loader, val_loader
    """
    # Create datasets
    train_dataset = HeartSoundDataset(
        train_dir,
        feature_type=feature_type,
        sample_rate=sample_rate,
        duration=duration,
        cache_features=True
    )

    val_dataset = HeartSoundDataset(
        val_dir,
        feature_type=feature_type,
        sample_rate=sample_rate,
        duration=duration,
        cache_features=True
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader


def calculate_class_weights(dataset):
    """Calculate class weights for imbalanced dataset"""
    labels = dataset.labels
    class_counts = [labels.count(0), labels.count(1)]
    total = len(labels)
    weights = [total / (2 * count) for count in class_counts]
    return torch.FloatTensor(weights)


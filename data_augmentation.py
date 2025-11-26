"""
Data Augmentation for Audio Signals
Specifically designed for heart sound classification to improve minority class (unhealthy)
"""

import numpy as np
import librosa


def time_stretch(audio, rate=1.0):
    """
    Stretch or compress audio in time without changing pitch
    
    Args:
        audio: Audio signal
        rate: Stretch factor (>1 = slower, <1 = faster)
    
    Returns:
        Time-stretched audio
    """
    return librosa.effects.time_stretch(audio, rate=rate)


def pitch_shift(audio, sr, n_steps=0):
    """
    Shift pitch of audio without changing tempo
    
    Args:
        audio: Audio signal
        sr: Sample rate
        n_steps: Number of semitones to shift (positive = higher, negative = lower)
    
    Returns:
        Pitch-shifted audio
    """
    return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)


def add_noise(audio, noise_factor=0.005):
    """
    Add random Gaussian noise to audio
    
    Args:
        audio: Audio signal
        noise_factor: Amount of noise (standard deviation)
    
    Returns:
        Audio with added noise
    """
    noise = np.random.randn(len(audio))
    augmented = audio + noise_factor * noise
    return augmented.astype(audio.dtype)


def time_shift(audio, shift_max=0.2):
    """
    Shift audio in time (circular shift)
    
    Args:
        audio: Audio signal
        shift_max: Maximum shift as fraction of total length
    
    Returns:
        Time-shifted audio
    """
    shift = np.random.randint(int(len(audio) * -shift_max), int(len(audio) * shift_max))
    return np.roll(audio, shift)


def change_volume(audio, factor=1.0):
    """
    Change volume of audio
    
    Args:
        audio: Audio signal
        factor: Volume multiplication factor
    
    Returns:
        Volume-adjusted audio
    """
    return audio * factor


def augment_audio(audio, sr, augmentation_type='random'):
    """
    Apply random augmentation to audio signal
    
    Args:
        audio: Audio signal
        sr: Sample rate
        augmentation_type: Type of augmentation or 'random'
    
    Returns:
        Augmented audio
    """
    if augmentation_type == 'random':
        augmentation_type = np.random.choice([
            'time_stretch', 'pitch_shift', 'noise', 'time_shift', 'volume', 'none'
        ])
    
    if augmentation_type == 'time_stretch':
        rate = np.random.uniform(0.9, 1.1)  # ±10% speed
        return time_stretch(audio, rate=rate)
    
    elif augmentation_type == 'pitch_shift':
        n_steps = np.random.randint(-2, 3)  # ±2 semitones
        return pitch_shift(audio, sr, n_steps=n_steps)
    
    elif augmentation_type == 'noise':
        noise_factor = np.random.uniform(0.003, 0.008)
        return add_noise(audio, noise_factor=noise_factor)
    
    elif augmentation_type == 'time_shift':
        return time_shift(audio, shift_max=0.2)
    
    elif augmentation_type == 'volume':
        factor = np.random.uniform(0.8, 1.2)  # ±20% volume
        return change_volume(audio, factor=factor)
    
    else:  # 'none'
        return audio


def augment_audio_multiple(audio, sr, n_augmentations=3):
    """
    Create multiple augmented versions of audio
    
    Args:
        audio: Audio signal
        sr: Sample rate
        n_augmentations: Number of augmented versions to create
    
    Returns:
        List of augmented audio signals (including original)
    """
    augmented_samples = [audio]  # Keep original
    
    for _ in range(n_augmentations):
        aug_audio = augment_audio(audio.copy(), sr, augmentation_type='random')
        augmented_samples.append(aug_audio)
    
    return augmented_samples


# Predefined augmentation strategies for heart sounds
AUGMENTATION_STRATEGIES = {
    'light': {
        'time_stretch': {'rate_range': (0.95, 1.05)},
        'noise': {'factor_range': (0.002, 0.005)},
        'volume': {'factor_range': (0.9, 1.1)}
    },
    'medium': {
        'time_stretch': {'rate_range': (0.9, 1.1)},
        'pitch_shift': {'steps_range': (-1, 2)},
        'noise': {'factor_range': (0.003, 0.008)},
        'time_shift': {'shift_max': 0.15},
        'volume': {'factor_range': (0.8, 1.2)}
    },
    'aggressive': {
        'time_stretch': {'rate_range': (0.85, 1.15)},
        'pitch_shift': {'steps_range': (-2, 3)},
        'noise': {'factor_range': (0.005, 0.012)},
        'time_shift': {'shift_max': 0.25},
        'volume': {'factor_range': (0.7, 1.3)}
    }
}


if __name__ == "__main__":
    print("Audio Data Augmentation Module")
    print("=" * 50)
    print("\nAvailable augmentation techniques:")
    print("  1. Time Stretch  - Change speed without pitch")
    print("  2. Pitch Shift   - Change pitch without speed")
    print("  3. Add Noise     - Add Gaussian noise")
    print("  4. Time Shift    - Circular shift in time")
    print("  5. Volume Change - Adjust amplitude")
    print("\nUsage:")
    print("  from data_augmentation import augment_audio")
    print("  augmented = augment_audio(audio, sr, 'random')")


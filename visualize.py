"""
Visualization utilities for audio analysis
"""

import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

from config import SAMPLE_RATE, HOP_LENGTH, N_FFT, N_MFCC


def plot_waveform(audio_path, duration=10):
    """
    Plot waveform of audio file
    
    Args:
        audio_path: Path to audio file
        duration: Duration to load in seconds
    """
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, duration=duration)
    
    plt.figure(figsize=(20, 5))
    librosa.display.waveshow(y, sr=sr)
    plt.xlabel("Time")
    plt.ylabel("Amplitude")
    plt.title(f"Waveform - {audio_path}")
    plt.tight_layout()
    plt.savefig('waveform.png')
    plt.close()
    print("Waveform saved to: waveform.png")


def plot_frequency_spectrum(audio_path, duration=10):
    """
    Plot frequency spectrum using FFT
    
    Args:
        audio_path: Path to audio file
        duration: Duration to load in seconds
    """
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, duration=duration)
    
    fft = np.fft.fft(y)
    magnitude = np.abs(fft)
    frequency = np.linspace(0, sr, len(magnitude))
    
    # Plot only first half (positive frequencies)
    half_freq = frequency[:int(len(frequency)/2)]
    half_magnitude = magnitude[:int(len(frequency)/2)]
    
    plt.figure(figsize=(12, 8))
    plt.plot(half_freq, half_magnitude)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.title(f"Frequency Spectrum - {audio_path}")
    plt.tight_layout()
    plt.savefig('frequency_spectrum.png')
    plt.close()
    print("Frequency spectrum saved to: frequency_spectrum.png")


def plot_spectrogram(audio_path, duration=10):
    """
    Plot spectrogram using STFT
    
    Args:
        audio_path: Path to audio file
        duration: Duration to load in seconds
    """
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, duration=duration)
    
    # Perform STFT
    stft = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)
    spectrogram = np.abs(stft)
    log_spectrogram = librosa.amplitude_to_db(spectrogram)
    
    # Display spectrogram
    plt.figure(figsize=(20, 5))
    librosa.display.specshow(log_spectrogram, sr=sr, hop_length=HOP_LENGTH)
    plt.xlabel("Time")
    plt.ylabel("Frequency")
    plt.colorbar(format='%+2.0f dB')
    plt.set_cmap("YlOrBr")
    plt.title(f"Spectrogram - {audio_path}")
    plt.tight_layout()
    plt.savefig('spectrogram.png')
    plt.close()
    print("Spectrogram saved to: spectrogram.png")


def plot_mfcc(audio_path, duration=10):
    """
    Plot MFCC features
    
    Args:
        audio_path: Path to audio file
        duration: Duration to load in seconds
    """
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, duration=duration)
    
    # Extract MFCCs
    mfccs = librosa.feature.mfcc(
        y=y, 
        sr=sr, 
        n_fft=N_FFT, 
        hop_length=HOP_LENGTH, 
        n_mfcc=N_MFCC
    )
    
    # Display MFCCs
    plt.figure(figsize=(20, 5))
    librosa.display.specshow(
        mfccs, 
        sr=sr, 
        hop_length=HOP_LENGTH, 
        x_axis="time", 
        cmap="YlOrBr"
    )
    plt.colorbar(label="Amplitude")
    plt.xlabel("Time")
    plt.ylabel("MFCC coefficients")
    plt.title(f"MFCCs - {audio_path}")
    plt.tight_layout()
    plt.savefig('mfcc.png')
    plt.close()
    print("MFCC plot saved to: mfcc.png")


def visualize_audio(audio_path):
    """
    Create all visualizations for an audio file
    
    Args:
        audio_path: Path to audio file
    """
    print(f"Visualizing: {audio_path}")
    print("-" * 60)
    
    plot_waveform(audio_path)
    plot_frequency_spectrum(audio_path)
    plot_spectrogram(audio_path)
    plot_mfcc(audio_path)
    
    print("-" * 60)
    print("All visualizations created successfully!")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python visualize.py <audio_file_path>")
        print("Example: python visualize.py heart_sound/train/healthy/a0007.wav")
    else:
        visualize_audio(sys.argv[1])


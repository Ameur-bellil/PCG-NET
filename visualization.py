"""
Visualization utilities for heart sound analysis
"""
import matplotlib.pyplot as plt
import librosa
import librosa.display
import numpy as np
import seaborn as sns
from preprocessing import AudioPreprocessor, FeatureExtractor
import config


def plot_waveform(audio, sample_rate, title='Waveform', save_path=None):
    """Plot audio waveform"""
    plt.figure(figsize=(14, 4))
    time = np.arange(len(audio)) / sample_rate
    plt.plot(time, audio, linewidth=0.5)
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    plt.close()


def plot_spectrogram(audio, sample_rate, title='Spectrogram', save_path=None):
    """Plot spectrogram"""
    plt.figure(figsize=(14, 6))

    # Compute spectrogram
    D = librosa.stft(audio)
    D_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

    librosa.display.specshow(D_db, sr=sample_rate, x_axis='time', y_axis='hz')
    plt.colorbar(format='%+2.0f dB')
    plt.title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    plt.close()


def plot_mel_spectrogram(audio, sample_rate, n_mels=128, title='Mel Spectrogram', save_path=None):
    """Plot mel spectrogram"""
    plt.figure(figsize=(14, 6))

    # Compute mel spectrogram
    mel_spec = librosa.feature.melspectrogram(y=audio, sr=sample_rate, n_mels=n_mels)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    librosa.display.specshow(mel_spec_db, sr=sample_rate, x_axis='time', y_axis='mel')
    plt.colorbar(format='%+2.0f dB')
    plt.title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    plt.close()


def plot_mfcc(audio, sample_rate, n_mfcc=40, title='MFCC', save_path=None):
    """Plot MFCC features"""
    plt.figure(figsize=(14, 6))

    # Compute MFCC
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=n_mfcc)

    librosa.display.specshow(mfcc, sr=sample_rate, x_axis='time')
    plt.colorbar()
    plt.title(title)
    plt.ylabel('MFCC Coefficients')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    plt.close()


def plot_audio_analysis(file_path, save_dir=None):
    """Complete audio analysis with multiple visualizations"""
    # Load and preprocess
    preprocessor = AudioPreprocessor(
        sample_rate=config.SAMPLE_RATE,
        duration=config.DURATION
    )

    audio_raw, sr = librosa.load(file_path, sr=config.SAMPLE_RATE, duration=config.DURATION)
    audio_processed = preprocessor.preprocess(file_path)

    # Create figure with subplots
    fig, axes = plt.subplots(4, 2, figsize=(18, 16))

    # Row 1: Raw waveform
    time_raw = np.arange(len(audio_raw)) / sr
    axes[0, 0].plot(time_raw, audio_raw, linewidth=0.5)
    axes[0, 0].set_title('Raw Waveform')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('Amplitude')
    axes[0, 0].grid(True, alpha=0.3)

    # Row 1: Processed waveform
    time_proc = np.arange(len(audio_processed)) / sr
    axes[0, 1].plot(time_proc, audio_processed, linewidth=0.5, color='orange')
    axes[0, 1].set_title('Processed Waveform (Filtered & Normalized)')
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('Amplitude')
    axes[0, 1].grid(True, alpha=0.3)

    # Row 2: Raw spectrogram
    D_raw = librosa.stft(audio_raw)
    D_raw_db = librosa.amplitude_to_db(np.abs(D_raw), ref=np.max)
    img1 = librosa.display.specshow(D_raw_db, sr=sr, x_axis='time', y_axis='hz', ax=axes[1, 0])
    axes[1, 0].set_title('Raw Spectrogram')
    fig.colorbar(img1, ax=axes[1, 0], format='%+2.0f dB')

    # Row 2: Processed spectrogram
    D_proc = librosa.stft(audio_processed)
    D_proc_db = librosa.amplitude_to_db(np.abs(D_proc), ref=np.max)
    img2 = librosa.display.specshow(D_proc_db, sr=sr, x_axis='time', y_axis='hz', ax=axes[1, 1])
    axes[1, 1].set_title('Processed Spectrogram')
    fig.colorbar(img2, ax=axes[1, 1], format='%+2.0f dB')

    # Row 3: Mel spectrogram
    mel_spec = librosa.feature.melspectrogram(y=audio_processed, sr=sr, n_mels=config.N_MELS)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    img3 = librosa.display.specshow(mel_spec_db, sr=sr, x_axis='time', y_axis='mel', ax=axes[2, 0])
    axes[2, 0].set_title('Mel Spectrogram')
    fig.colorbar(img3, ax=axes[2, 0], format='%+2.0f dB')

    # Row 3: MFCC
    mfcc = librosa.feature.mfcc(y=audio_processed, sr=sr, n_mfcc=config.N_MFCC)
    img4 = librosa.display.specshow(mfcc, sr=sr, x_axis='time', ax=axes[2, 1])
    axes[2, 1].set_title('MFCC Features')
    axes[2, 1].set_ylabel('MFCC Coefficients')
    fig.colorbar(img4, ax=axes[2, 1])

    # Row 4: Spectral features
    spectral_centroid = librosa.feature.spectral_centroid(y=audio_processed, sr=sr)[0]
    spectral_rolloff = librosa.feature.spectral_rolloff(y=audio_processed, sr=sr)[0]
    frames = range(len(spectral_centroid))
    t = librosa.frames_to_time(frames, sr=sr)

    axes[3, 0].plot(t, spectral_centroid, label='Spectral Centroid')
    axes[3, 0].plot(t, spectral_rolloff, label='Spectral Rolloff', alpha=0.7)
    axes[3, 0].set_title('Spectral Features')
    axes[3, 0].set_xlabel('Time (s)')
    axes[3, 0].set_ylabel('Hz')
    axes[3, 0].legend()
    axes[3, 0].grid(True, alpha=0.3)

    # Row 4: Chroma
    chroma = librosa.feature.chroma_stft(y=audio_processed, sr=sr)
    img5 = librosa.display.specshow(chroma, sr=sr, x_axis='time', y_axis='chroma', ax=axes[3, 1])
    axes[3, 1].set_title('Chromagram')
    fig.colorbar(img5, ax=axes[3, 1])

    plt.tight_layout()

    if save_dir:
        import os
        os.makedirs(save_dir, exist_ok=True)
        filename = os.path.basename(file_path).replace('.wav', '_analysis.png')
        save_path = os.path.join(save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Analysis plot saved to {save_path}")
    else:
        plt.show()

    plt.close()


def compare_healthy_unhealthy(healthy_file, unhealthy_file, save_path=None):
    """Compare healthy vs unhealthy heart sound features"""
    preprocessor = AudioPreprocessor()
    feature_extractor = FeatureExtractor()

    # Load and process both files
    audio_healthy = preprocessor.preprocess(healthy_file)
    audio_unhealthy = preprocessor.preprocess(unhealthy_file)

    # Create comparison plot
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))

    # Waveforms
    axes[0, 0].plot(audio_healthy, linewidth=0.5, color='green')
    axes[0, 0].set_title('Healthy - Waveform')
    axes[0, 0].set_ylabel('Amplitude')
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(audio_unhealthy, linewidth=0.5, color='red')
    axes[0, 1].set_title('Unhealthy - Waveform')
    axes[0, 1].set_ylabel('Amplitude')
    axes[0, 1].grid(True, alpha=0.3)

    # Mel Spectrograms
    mel_healthy = feature_extractor.extract_mel_spectrogram(audio_healthy)
    mel_unhealthy = feature_extractor.extract_mel_spectrogram(audio_unhealthy)

    img1 = axes[1, 0].imshow(mel_healthy, aspect='auto', origin='lower', cmap='viridis')
    axes[1, 0].set_title('Healthy - Mel Spectrogram')
    axes[1, 0].set_ylabel('Mel Frequency')
    fig.colorbar(img1, ax=axes[1, 0])

    img2 = axes[1, 1].imshow(mel_unhealthy, aspect='auto', origin='lower', cmap='viridis')
    axes[1, 1].set_title('Unhealthy - Mel Spectrogram')
    axes[1, 1].set_ylabel('Mel Frequency')
    fig.colorbar(img2, ax=axes[1, 1])

    # MFCCs
    mfcc_healthy = feature_extractor.extract_mfcc(audio_healthy)
    mfcc_unhealthy = feature_extractor.extract_mfcc(audio_unhealthy)

    img3 = axes[2, 0].imshow(mfcc_healthy[:40], aspect='auto', origin='lower', cmap='coolwarm')
    axes[2, 0].set_title('Healthy - MFCC')
    axes[2, 0].set_ylabel('MFCC Coefficients')
    axes[2, 0].set_xlabel('Time Frames')
    fig.colorbar(img3, ax=axes[2, 0])

    img4 = axes[2, 1].imshow(mfcc_unhealthy[:40], aspect='auto', origin='lower', cmap='coolwarm')
    axes[2, 1].set_title('Unhealthy - MFCC')
    axes[2, 1].set_ylabel('MFCC Coefficients')
    axes[2, 1].set_xlabel('Time Frames')
    fig.colorbar(img4, ax=axes[2, 1])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to {save_path}")
    else:
        plt.show()

    plt.close()


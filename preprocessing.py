"""
Audio preprocessing and feature extraction for heart sounds
"""
import numpy as np
import librosa
import librosa.display
from scipy import signal
import warnings
warnings.filterwarnings('ignore')


class AudioPreprocessor:
    """Preprocess audio files for heart sound classification"""

    def __init__(self, sample_rate=22050, duration=5):
        self.sample_rate = sample_rate
        self.duration = duration
        self.max_length = sample_rate * duration

    def load_audio(self, file_path):
        """Load audio file and normalize"""
        try:
            audio, sr = librosa.load(file_path, sr=self.sample_rate, duration=self.duration)
            return audio, sr
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return None, None

    def apply_bandpass_filter(self, audio, lowcut=25, highcut=400):
        """Apply bandpass filter to remove noise"""
        nyquist = 0.5 * self.sample_rate
        low = lowcut / nyquist
        high = highcut / nyquist
        b, a = signal.butter(5, [low, high], btype='band')
        filtered = signal.filtfilt(b, a, audio)
        # Remove any NaN or Inf values that may result from filtering
        filtered = np.nan_to_num(filtered, nan=0.0, posinf=0.0, neginf=0.0)
        return filtered

    def normalize_audio(self, audio):
        """Normalize audio to [-1, 1]"""
        # Remove NaN and Inf values
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)

        if np.max(np.abs(audio)) > 0:
            return audio / np.max(np.abs(audio))
        return audio

    def pad_or_truncate(self, audio):
        """Pad or truncate audio to fixed length"""
        if len(audio) > self.max_length:
            audio = audio[:self.max_length]
        elif len(audio) < self.max_length:
            audio = np.pad(audio, (0, self.max_length - len(audio)), mode='constant')
        return audio

    def preprocess(self, file_path):
        """Complete preprocessing pipeline"""
        # Load audio
        audio, sr = self.load_audio(file_path)
        if audio is None:
            return None

        # Apply bandpass filter
        audio = self.apply_bandpass_filter(audio)

        # Normalize
        audio = self.normalize_audio(audio)

        # Pad or truncate
        audio = self.pad_or_truncate(audio)

        return audio


class FeatureExtractor:
    """Extract features from preprocessed audio"""

    def __init__(self, sample_rate=22050, n_mfcc=40, n_fft=2048, hop_length=512, n_mels=128):
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels

    def extract_mfcc(self, audio):
        """Extract MFCC features"""
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        # Add delta and delta-delta
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

        # Concatenate all features
        features = np.concatenate([mfcc, mfcc_delta, mfcc_delta2], axis=0)
        return features

    def extract_mel_spectrogram(self, audio):
        """Extract mel spectrogram"""
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels
        )
        # Convert to log scale (dB)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db

    def extract_spectral_features(self, audio):
        """Extract spectral features (centroid, rolloff, contrast)"""
        spectral_centroid = librosa.feature.spectral_centroid(
            y=audio, sr=self.sample_rate, n_fft=self.n_fft, hop_length=self.hop_length
        )
        spectral_rolloff = librosa.feature.spectral_rolloff(
            y=audio, sr=self.sample_rate, n_fft=self.n_fft, hop_length=self.hop_length
        )
        spectral_contrast = librosa.feature.spectral_contrast(
            y=audio, sr=self.sample_rate, n_fft=self.n_fft, hop_length=self.hop_length
        )

        features = np.concatenate([
            spectral_centroid,
            spectral_rolloff,
            spectral_contrast
        ], axis=0)
        return features

    def extract_chroma(self, audio):
        """Extract chroma features"""
        chroma = librosa.feature.chroma_stft(
            y=audio, sr=self.sample_rate, n_fft=self.n_fft, hop_length=self.hop_length
        )
        return chroma

    def extract_all_features(self, audio, feature_type='mfcc'):
        """Extract all features based on type"""
        if feature_type == 'mfcc':
            return self.extract_mfcc(audio)
        elif feature_type == 'mel_spectrogram':
            return self.extract_mel_spectrogram(audio)
        elif feature_type == 'combined':
            mfcc = self.extract_mfcc(audio)
            spectral = self.extract_spectral_features(audio)
            chroma = self.extract_chroma(audio)
            # Pad to same length if needed
            max_len = max(mfcc.shape[1], spectral.shape[1], chroma.shape[1])
            mfcc = np.pad(mfcc, ((0, 0), (0, max_len - mfcc.shape[1])), mode='constant')
            spectral = np.pad(spectral, ((0, 0), (0, max_len - spectral.shape[1])), mode='constant')
            chroma = np.pad(chroma, ((0, 0), (0, max_len - chroma.shape[1])), mode='constant')
            return np.concatenate([mfcc, spectral, chroma], axis=0)
        else:
            return self.extract_mfcc(audio)

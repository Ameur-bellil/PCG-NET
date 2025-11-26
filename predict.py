"""
Inference pipeline for heart sound classification
"""

import numpy as np
import librosa
from keras.models import load_model

from config import (
    SAMPLE_RATE, MAX_SOUND_CLIP_DURATION,
    N_MFCC, MODEL_PATH, THRESHOLD, CLASSES
)


def preprocess_audio(audio_path, duration=MAX_SOUND_CLIP_DURATION, sr=SAMPLE_RATE):
    """
    Preprocess a single audio file for prediction

    Args:
        audio_path: Path to audio file
        duration: Maximum duration in seconds
        sr: Sample rate

    Returns:
        MFCC features ready for model prediction
    """
    input_length = sr * duration

    try:
        # Load audio file
        X, sr = librosa.load(audio_path, sr=sr, duration=duration, res_type='kaiser_fast')
        dur = librosa.get_duration(y=X, sr=sr)

        # Pad audio if too short
        if round(dur) < duration:
            X = librosa.util.fix_length(data=X, size=input_length)

        # Extract MFCC features
        mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sr, n_mfcc=N_MFCC).T, axis=0)
        feature = np.array(mfccs).reshape([-1, 1])

        # Add batch dimension
        feature = np.expand_dims(feature, axis=0)

        return feature

    except Exception as e:
        print(f"Error processing audio file: {str(e)}")
        return None


def predict(model, audio_path, threshold=THRESHOLD):
    """
    Predict heart sound classification for a single audio file

    Args:
        model: Trained Keras model
        audio_path: Path to audio file
        threshold: Classification threshold

    Returns:
        Dictionary with prediction results
    """
    # Preprocess audio
    features = preprocess_audio(audio_path)

    if features is None:
        return None

    # Make prediction
    predictions = model.predict(features, verbose=0)
    probability = predictions[0][1]  # Probability for unhealthy class

    # Apply threshold
    predicted_class = 1 if probability >= threshold else 0
    predicted_label = CLASSES[predicted_class]

    confidence = probability if predicted_class == 1 else 1 - probability

    return {
        'predicted_class': predicted_class,
        'predicted_label': predicted_label,
        'confidence': confidence,
        'probabilities': {
            'healthy': predictions[0][0],
            'unhealthy': predictions[0][1]
        }
    }


def predict_batch(model, audio_paths, threshold=THRESHOLD):
    """
    Predict classifications for multiple audio files

    Args:
        model: Trained Keras model
        audio_paths: List of audio file paths
        threshold: Classification threshold

    Returns:
        List of prediction results
    """
    results = []

    for audio_path in audio_paths:
        print(f"Processing: {audio_path}")
        result = predict(model, audio_path, threshold)

        if result:
            results.append({
                'file': audio_path,
                **result
            })

    return results


def main():
    """Main inference pipeline"""
    import sys

    print("=" * 60)
    print("Heart Sound Classification Inference")
    print("=" * 60)

    # Load model
    print(f"\nLoading model from: {MODEL_PATH}")
    try:
        model = load_model(MODEL_PATH)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        print("Please train the model first using train.py")
        return

    # Check command line arguments
    if len(sys.argv) < 2:
        print("\nUsage: python predict.py <audio_file_path>")
        print("Example: python predict.py heart_sound/train/healthy/a0007.wav")
        return

    audio_path = sys.argv[1]

    # Make prediction
    print(f"\nPredicting for: {audio_path}")
    result = predict(model, audio_path)

    if result:
        print("\n" + "=" * 60)
        print("PREDICTION RESULTS")
        print("=" * 60)
        print(f"Predicted Class: {result['predicted_label'].upper()}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"\nProbabilities:")
        print(f"  Healthy:   {result['probabilities']['healthy']:.4f}")
        print(f"  Unhealthy: {result['probabilities']['unhealthy']:.4f}")
        print("=" * 60)
    else:
        print("Prediction failed!")


if __name__ == "__main__":
    main()

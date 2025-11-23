"""
Prediction script for heart sound classification
"""
import torch
import argparse
import os
import numpy as np
from preprocessing import AudioPreprocessor, FeatureExtractor
from models import get_model
import config


def predict_single_file(model, file_path, device, feature_type='mel_spectrogram'):
    """Predict class for a single audio file"""

    # Preprocess audio
    preprocessor = AudioPreprocessor(
        sample_rate=config.SAMPLE_RATE,
        duration=config.DURATION
    )
    audio = preprocessor.preprocess(file_path)

    if audio is None:
        return None, None

    # Extract features
    feature_extractor = FeatureExtractor(
        sample_rate=config.SAMPLE_RATE,
        n_mfcc=config.N_MFCC,
        n_mels=config.N_MELS
    )
    features = feature_extractor.extract_all_features(audio, feature_type)

    # Convert to tensor and add batch and channel dimensions
    features = torch.FloatTensor(features).unsqueeze(0).unsqueeze(0)
    features = features.to(device)

    # Predict
    model.eval()
    with torch.no_grad():
        outputs = model(features)
        probs = torch.softmax(outputs, dim=1)
        predicted_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0, predicted_class].item()

    return predicted_class, confidence


def main():
    parser = argparse.ArgumentParser(description='Predict heart sound classification')
    parser.add_argument('--audio_file', type=str, required=True,
                       help='Path to audio file')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--model_type', type=str, default='cnn2d',
                       choices=['cnn2d', 'cnn1d', 'crnn', 'resnet'],
                       help='Model architecture')
    parser.add_argument('--feature_type', type=str, default='mel_spectrogram',
                       choices=['mfcc', 'mel_spectrogram', 'combined'],
                       help='Type of features to extract')

    args = parser.parse_args()

    # Check if file exists
    if not os.path.exists(args.audio_file):
        print(f"Error: Audio file not found: {args.audio_file}")
        return

    if not os.path.exists(args.model_path):
        print(f"Error: Model file not found: {args.model_path}")
        return

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    print(f"Loading model from {args.model_path}...")
    model = get_model(args.model_type, num_classes=config.NUM_CLASSES)
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    print("✓ Model loaded successfully")

    # Predict
    print(f"\nAnalyzing audio file: {args.audio_file}")
    predicted_class, confidence = predict_single_file(
        model, args.audio_file, device, args.feature_type
    )

    if predicted_class is None:
        print("Error: Could not process audio file")
        return

    # Display results
    class_names = ['Healthy', 'Unhealthy']
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)
    print(f"Predicted Class: {class_names[predicted_class]}")
    print(f"Confidence: {confidence*100:.2f}%")
    print("="*60)

    # Print probabilities for both classes
    print("\nClass Probabilities:")
    print(f"  Healthy:   {(1-confidence)*100 if predicted_class == 1 else confidence*100:.2f}%")
    print(f"  Unhealthy: {confidence*100 if predicted_class == 1 else (1-confidence)*100:.2f}%")


if __name__ == '__main__':
    main()


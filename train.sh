#!/bin/bash
# Quick training script for different models

echo "=========================================="
echo "PCG-NET Training Script"
echo "=========================================="
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies if needed
if [ ! -f "venv/.installed" ]; then
    echo "Installing dependencies..."
    pip install -r requirements.txt
    touch venv/.installed
fi

echo ""
echo "Choose a model to train:"
echo "1) CNN 2D (Default - Recommended)"
echo "2) CNN 1D"
echo "3) CRNN (CNN + LSTM)"
echo "4) ResNet"
echo ""
read -p "Enter choice (1-4): " choice

case $choice in
    1)
        MODEL="cnn2d"
        ;;
    2)
        MODEL="cnn1d"
        ;;
    3)
        MODEL="crnn"
        ;;
    4)
        MODEL="resnet"
        ;;
    *)
        echo "Invalid choice. Using CNN 2D."
        MODEL="cnn2d"
        ;;
esac

echo ""
read -p "Use class weights for imbalanced data? (y/n, default=y): " weights
WEIGHTS_FLAG=""
if [ "$weights" != "n" ]; then
    WEIGHTS_FLAG="--use_class_weights"
fi

echo ""
read -p "Number of epochs (default=50): " epochs
EPOCHS=${epochs:-50}

echo ""
read -p "Batch size (default=32): " batch_size
BATCH_SIZE=${batch_size:-32}

echo ""
echo "=========================================="
echo "Training Configuration:"
echo "Model: $MODEL"
echo "Epochs: $EPOCHS"
echo "Batch Size: $BATCH_SIZE"
echo "Class Weights: $([ -n "$WEIGHTS_FLAG" ] && echo 'Yes' || echo 'No')"
echo "=========================================="
echo ""

# Run training
python main.py \
    --model $MODEL \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    $WEIGHTS_FLAG

echo ""
echo "=========================================="
echo "Training completed!"
echo "Check the 'results' directory for outputs."
echo "=========================================="


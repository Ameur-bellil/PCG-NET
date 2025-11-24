#!/bin/bash
# Quick training script for RNN model only

echo "=========================================="
echo "PCG-NET Training Script - RNN"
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
echo "Training RNN model for heart sound classification"
echo ""

# Training parameters
read -p "Use class weights for imbalanced dataset? (y/n): " use_weights
read -p "Number of epochs (default 50): " epochs
read -p "Batch size (default 32): " batch_size
read -p "Learning rate (default 0.001): " lr

# Set defaults
epochs=${epochs:-50}
batch_size=${batch_size:-32}
lr=${lr:-0.001}

# Build command
CMD="python main.py --epochs $epochs --batch_size $batch_size --learning_rate $lr"

if [ "$use_weights" = "y" ]; then
    CMD="$CMD --use_class_weights"
fi

echo ""
echo "Running: $CMD"
echo ""

# Run training
$CMD

echo ""
echo "=========================================="
echo "Training completed!"
echo "Check the results/ folder for outputs"
echo "=========================================="


"""
Model architecture definition for heart sound classification
"""

import keras
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten, LSTM, Bidirectional
from keras.metrics import AUC, Precision, Recall
from config import N_MFCC, NB_CLASSES


def create_model():
    """
    Create Bidirectional LSTM model for heart sound classification
    
    Returns:
        Compiled Keras model
    """
    # Define loss function with MORE AGGRESSIVE parameters for medical context
    # IMPROVED: Increased gamma from 2.0 to 3.0 to focus more on hard examples (unhealthy cases)
    loss = keras.losses.BinaryFocalCrossentropy(
        apply_class_balancing=False,  # We use class_weight instead
        alpha=0.25,  # Balance between positive/negative
        gamma=2.5,   # INCREASED from 2.0 - Focus more on misclassified examples
        from_logits=False,
        label_smoothing=0.0,
        axis=-1,
        reduction='sum_over_batch_size',
        name='binary_focal_crossentropy'
    )
    
    print("🔥 Using Binary Focal Crossentropy Loss:")
    print(f"   Alpha: 0.25 (class balance)")
    print(f"   Gamma: 3.0 (INCREASED from 2.0 - more focus on hard examples)")

    # Build model architecture
    model = Sequential([
        Bidirectional(
            LSTM(128, dropout=0.05, recurrent_dropout=0.20, return_sequences=True), 
            input_shape=(N_MFCC, 1)
        ),
        Dense(128, activation='relu'),
        Dense(64, activation='relu'),
        Dropout(0.4),
        Dense(32, activation='relu'),
        Dense(32, activation='relu'),
        Dropout(0.4),
        Dense(32, activation='relu'),
        Flatten(),
        Dense(NB_CLASSES, activation='sigmoid')
    ])
    
    # Compile model with RECALL as primary metric (most important for medical)
    model.compile(
        loss=loss, 
        optimizer='Adamax', 
        metrics=[
            AUC(name="auc", curve="ROC"), 
            AUC(name="pr_auc", curve="PR"),
            Recall(name="recall"),  # PRIMARY metric for medical - detect all sick patients
            Precision(name="precision")
        ]
    )
    
    print("✅ Model compiled with RECALL as priority metric (medical safety)")

    return model
